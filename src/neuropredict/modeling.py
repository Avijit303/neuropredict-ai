"""Leakage-aware model pipelines and reproducible experiment runner."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.base import clone
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    precision_score,
    precision_recall_fscore_support,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.inspection import permutation_importance
from scipy import sparse

from .data import Task, validate_dataset


@dataclass
class ExperimentResult:
    """Container returned by run_experiment."""

    summary: pd.DataFrame
    models: dict[str, dict[str, Any]]
    best_model_name: str
    best_model: Pipeline
    feature_importance: pd.DataFrame
    task: Task
    target: str
    random_state: int
    test_size: float
    selection_metric: str
    notes: list[str]
    dataset_fingerprint: str
    row_count: int
    feature_count: int
    target_profile: dict[str, Any]


_MAX_HIST_DENSE_CELLS = 15_000_000


def _to_dense(matrix: Any) -> Any:
    return matrix.toarray() if sparse.issparse(matrix) else matrix


def _dataset_fingerprint(X: pd.DataFrame, y: pd.Series) -> str:
    """Create a stable fingerprint for the validated modelling data."""
    frame = X.copy()
    frame["__target__"] = y
    digest = hashlib.sha256()
    digest.update("\x1f".join(map(str, frame.columns)).encode("utf-8"))
    digest.update("\x1f".join(map(str, frame.dtypes)).encode("utf-8"))
    digest.update(pd.util.hash_pandas_object(frame, index=True).values.tobytes())
    return digest.hexdigest()


def _target_profile(y: pd.Series, task: Task) -> dict[str, Any]:
    if task == "classification":
        return {
            "type": "classification",
            "class_counts": {
                str(label): int(count) for label, count in y.value_counts().items()
            },
        }
    summary = y.describe()
    return {
        "type": "regression",
        "count": int(summary["count"]),
        "mean": float(summary["mean"]),
        "std": float(summary["std"]) if pd.notna(summary["std"]) else 0.0,
        "min": float(summary["min"]),
        "median": float(y.median()),
        "max": float(summary["max"]),
    }


def _hist_gradient_is_feasible(X: pd.DataFrame) -> bool:
    numeric = X.select_dtypes(include=["number", "bool"]).columns
    categorical = [column for column in X.columns if column not in numeric]
    encoded_features = len(numeric) + sum(
        int(X[column].nunique(dropna=True)) for column in categorical
    )
    return len(X) * encoded_features <= _MAX_HIST_DENSE_CELLS


def _build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical = [col for col in X.columns if col not in numeric]

    transformers = []
    if numeric:
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("numeric", numeric_pipeline, numeric))

    if categorical:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        transformers.append(("categorical", categorical_pipeline, categorical))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def _candidate_models(task: Task, random_state: int, X: pd.DataFrame) -> dict[str, Any]:
    models: dict[str, Any]
    if task == "classification":
        models = {
            "Logistic Regression": LogisticRegression(
                max_iter=1500, class_weight="balanced", random_state=random_state
            ),
            "Random Forest": RandomForestClassifier(
                n_estimators=180,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                random_state=random_state,
                n_jobs=-1,
            ),
            "Extra Trees": ExtraTreesClassifier(
                n_estimators=180,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=random_state,
                n_jobs=-1,
            ),
        }
    else:
        models = {
            "Ridge Regression": Ridge(alpha=1.0),
            "Random Forest": RandomForestRegressor(
                n_estimators=180, min_samples_leaf=2, random_state=random_state, n_jobs=-1
            ),
            "Extra Trees": ExtraTreesRegressor(
                n_estimators=180, min_samples_leaf=2, random_state=random_state, n_jobs=-1
            ),
        }

    if _hist_gradient_is_feasible(X):
        if task == "classification":
            models["Hist Gradient Boosting"] = HistGradientBoostingClassifier(
                learning_rate=0.08,
                max_iter=220,
                max_leaf_nodes=31,
                l2_regularization=1.0,
                random_state=random_state,
            )
        else:
            models["Hist Gradient Boosting"] = HistGradientBoostingRegressor(
                learning_rate=0.08,
                max_iter=220,
                max_leaf_nodes=31,
                l2_regularization=1.0,
                random_state=random_state,
            )
    return models


def _safe_cv(
    estimator: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    task: Task,
    requested_folds: int,
    random_state: int,
    selection_metric: str,
) -> tuple[float | None, float | None, int]:
    if task == "classification":
        min_class_count = int(y_train.value_counts().min())
        folds = min(requested_folds, min_class_count)
        scoring = selection_metric
        if folds < 2:
            return None, None, 0
        from sklearn.model_selection import StratifiedKFold
        splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state)
    else:
        folds = min(requested_folds, len(y_train))
        scoring = "r2"
        if folds < 2:
            return None, None, 0
        from sklearn.model_selection import KFold
        splitter = KFold(n_splits=folds, shuffle=True, random_state=random_state)

    scores = cross_val_score(
        estimator, X_train, y_train, cv=splitter, scoring=scoring, n_jobs=None,
        error_score="raise"
    )
    return float(np.mean(scores)), float(np.std(scores)), folds


def run_experiment(
    frame: pd.DataFrame,
    target: str,
    task: Task = "classification",
    test_size: float = 0.2,
    random_state: int = 42,
    cv_folds: int = 5,
    selection_metric: str | None = None,
) -> ExperimentResult:
    """Train and compare baseline models using a held-out test set.

    Preprocessing is fitted inside each pipeline and therefore only learns from
    the relevant training fold. The hold-out test set is not used for model fit
    or cross-validation.
    """
    if not 0.1 <= test_size <= 0.4:
        raise ValueError("test_size must be between 0.10 and 0.40.")
    if cv_folds < 2 or cv_folds > 10:
        raise ValueError("cv_folds must be between 2 and 10.")
    if selection_metric is None:
        selection_metric = "balanced_accuracy" if task == "classification" else "r2"
    allowed_metrics = (
        {"balanced_accuracy", "f1_weighted"}
        if task == "classification"
        else {"r2"}
    )
    if selection_metric not in allowed_metrics:
        raise ValueError(
            f"selection_metric for {task} must be one of: "
            + ", ".join(sorted(allowed_metrics))
        )

    X, y = validate_dataset(frame, target, task)
    dataset_fingerprint = _dataset_fingerprint(X, y)
    target_profile = _target_profile(y, task)
    stratify = None
    if task == "classification":
        counts = y.value_counts()
        if counts.min() < 2:
            raise ValueError("Each class needs at least two rows for a stratified hold-out split.")
        stratify = y

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify
    )
    if task == "classification" and int(y_train.value_counts().min()) < 2:
        raise ValueError(
            "Each class needs at least two training examples after the hold-out split "
            "to run cross-validation. Add more examples or adjust the test proportion."
        )

    preprocessor = _build_preprocessor(X_train)
    candidates = _candidate_models(task, random_state, X_train)
    notes = []
    if "Hist Gradient Boosting" not in candidates:
        notes.append(
            "Hist Gradient Boosting was skipped because one-hot encoded features "
            "would exceed the safe dense-memory limit."
        )
    models: dict[str, dict[str, Any]] = {}
    rows = []

    for name, estimator in candidates.items():
        steps = [("preprocessor", clone(preprocessor))]
        if name == "Hist Gradient Boosting":
            steps.append(
                ("densify", FunctionTransformer(_to_dense, accept_sparse=True))
            )
        steps.append(("model", estimator))
        pipeline = Pipeline(
            steps=steps
        )
        cv_mean, cv_std, actual_folds = _safe_cv(
            pipeline, X_train, y_train, task, cv_folds, random_state, selection_metric
        )
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        if task == "classification":
            metrics = {
                "accuracy": float(accuracy_score(y_test, predictions)),
                "balanced_accuracy": float(balanced_accuracy_score(y_test, predictions)),
                "precision_weighted": float(precision_score(y_test, predictions, average="weighted", zero_division=0)),
                "recall_weighted": float(recall_score(y_test, predictions, average="weighted", zero_division=0)),
                "f1_weighted": float(f1_score(y_test, predictions, average="weighted", zero_division=0)),
            }
            if hasattr(pipeline, "predict_proba"):
                probabilities = pipeline.predict_proba(X_test)
                try:
                    metrics["log_loss"] = float(log_loss(y_test, probabilities, labels=pipeline.classes_))
                except ValueError:
                    metrics["log_loss"] = None
            else:
                probabilities = None
            if len(pipeline.classes_) == 2 and probabilities is not None:
                metrics["roc_auc"] = float(roc_auc_score(y_test, probabilities[:, 1]))
            else:
                metrics["roc_auc"] = None
            metrics["confusion_matrix"] = confusion_matrix(
                y_test, predictions, labels=pipeline.classes_
            ).tolist()
            metrics["class_labels"] = [str(label) for label in pipeline.classes_]
            class_precision, class_recall, class_f1, class_support = (
                precision_recall_fscore_support(
                    y_test,
                    predictions,
                    average=None,
                    labels=pipeline.classes_,
                    zero_division=0,
                )
            )
            metrics["per_class_metrics"] = [
                {
                    "class": str(label),
                    "precision": float(class_precision[index]),
                    "recall": float(class_recall[index]),
                    "f1": float(class_f1[index]),
                    "support": int(class_support[index]),
                }
                for index, label in enumerate(pipeline.classes_)
            ]
        else:
            metrics = {
                "mae": float(mean_absolute_error(y_test, predictions)),
                "median_absolute_error": float(median_absolute_error(y_test, predictions)),
                "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
                "r2": float(r2_score(y_test, predictions)),
            }
            probabilities = None

        metrics["cv_score_mean"] = cv_mean
        metrics["cv_score_std"] = cv_std
        metrics["cv_folds"] = actual_folds

        models[name] = {
            "estimator": pipeline,
            "metrics": metrics,
            "y_test": y_test,
            "predictions": predictions,
            "probabilities": probabilities,
        }
        row = {
            "model": name,
            **{
                key: value
                for key, value in metrics.items()
                if key not in ("confusion_matrix", "class_labels", "per_class_metrics")
            },
        }
        rows.append(row)

    # Select the baseline using cross-validation on the training partition only.
    # The held-out test scores are reported for final evaluation, not model selection.
    summary = pd.DataFrame(rows).sort_values("cv_score_mean", ascending=False).reset_index(drop=True)
    best_model_name = str(summary.iloc[0]["model"])
    best_model = models[best_model_name]["estimator"]

    scoring = selection_metric
    importance = permutation_importance(
        best_model,
        X_test,
        y_test,
        n_repeats=5,
        random_state=random_state,
        scoring=scoring,
        n_jobs=None,
    )
    feature_importance = pd.DataFrame({
        "feature": X_test.columns,
        "importance_mean": importance.importances_mean,
        "importance_std": importance.importances_std,
    }).sort_values("importance_mean", ascending=False).reset_index(drop=True)

    return ExperimentResult(
        summary=summary,
        models=models,
        best_model_name=best_model_name,
        best_model=best_model,
        feature_importance=feature_importance,
        task=task,
        target=target,
        random_state=random_state,
        test_size=test_size,
        selection_metric=selection_metric,
        notes=notes,
        dataset_fingerprint=dataset_fingerprint,
        row_count=len(X),
        feature_count=X.shape[1],
        target_profile=target_profile,
    )

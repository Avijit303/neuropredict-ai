"""Leakage-aware model pipelines and reproducible experiment runner."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.base import clone
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.inspection import permutation_importance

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


def _candidate_models(task: Task, random_state: int) -> dict[str, Any]:
    if task == "classification":
        return {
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
    return {
        "Ridge Regression": Ridge(alpha=1.0),
        "Random Forest": RandomForestRegressor(
            n_estimators=180, min_samples_leaf=2, random_state=random_state, n_jobs=-1
        ),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=180, min_samples_leaf=2, random_state=random_state, n_jobs=-1
        ),
    }


def _classification_metrics(y_true: pd.Series, y_pred: np.ndarray, estimator: Pipeline) -> dict:
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }
    classes = np.asarray(estimator.classes_)
    if len(classes) == 2 and hasattr(estimator, "predict_proba"):
        try:
            probabilities = estimator.predict_proba(estimator._neuropredict_X_test)
            metrics["roc_auc"] = float(roc_auc_score(y_true, probabilities[:, 1]))
        except (ValueError, AttributeError):
            pass
    return metrics


def _safe_cv(
    estimator: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    task: Task,
    requested_folds: int,
    random_state: int,
) -> tuple[float | None, float | None, int]:
    if task == "classification":
        min_class_count = int(y_train.value_counts().min())
        folds = min(requested_folds, min_class_count)
        scoring = "f1_weighted"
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

    X, y = validate_dataset(frame, target, task)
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
    candidates = _candidate_models(task, random_state)
    models: dict[str, dict[str, Any]] = {}
    rows = []

    for name, estimator in candidates.items():
        pipeline = Pipeline(
            steps=[("preprocessor", clone(preprocessor)), ("model", estimator)]
        )
        cv_mean, cv_std, actual_folds = _safe_cv(
            pipeline, X_train, y_train, task, cv_folds, random_state
        )
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        if task == "classification":
            metrics = {
                "accuracy": float(accuracy_score(y_test, predictions)),
                "precision_weighted": float(precision_score(y_test, predictions, average="weighted", zero_division=0)),
                "recall_weighted": float(recall_score(y_test, predictions, average="weighted", zero_division=0)),
                "f1_weighted": float(f1_score(y_test, predictions, average="weighted", zero_division=0)),
            }
            if len(pipeline.classes_) == 2 and hasattr(pipeline, "predict_proba"):
                probabilities = pipeline.predict_proba(X_test)[:, 1]
                metrics["roc_auc"] = float(roc_auc_score(y_test, probabilities))
            else:
                probabilities = None
            metrics["confusion_matrix"] = confusion_matrix(
                y_test, predictions, labels=pipeline.classes_
            ).tolist()
            metrics["class_labels"] = [str(label) for label in pipeline.classes_]
            primary = metrics["f1_weighted"]
        else:
            metrics = {
                "mae": float(mean_absolute_error(y_test, predictions)),
                "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
                "r2": float(r2_score(y_test, predictions)),
            }
            probabilities = None
            primary = metrics["r2"]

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
        row = {"model": name, **{k: v for k, v in metrics.items() if k not in ("confusion_matrix", "class_labels")}}
        rows.append(row)

    # Select the baseline using cross-validation on the training partition only.
    # The held-out test scores are reported for final evaluation, not model selection.
    summary = pd.DataFrame(rows).sort_values("cv_score_mean", ascending=False).reset_index(drop=True)
    best_model_name = str(summary.iloc[0]["model"])
    best_model = models[best_model_name]["estimator"]

    scoring = "f1_weighted" if task == "classification" else "r2"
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
    )

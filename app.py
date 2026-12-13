from __future__ import annotations

import io
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from neuropredict.modeling import run_experiment

ROOT = Path(__file__).parent
LOGO_PATH = ROOT / "assets" / "neuropredict-brainwave-logo.png"


def _experiment_signature(
    frame: pd.DataFrame,
    source: str,
    target: str,
    task: str,
    selection_metric: str,
    test_size: float,
    seed: int,
    folds: int,
) -> tuple:
    data_hash = hashlib.sha256(
        pd.util.hash_pandas_object(frame, index=True).values.tobytes()
    ).hexdigest()
    return (source, data_hash, target, task, selection_metric, test_size, seed, folds)


st.set_page_config(
    page_title="NeuroPredict AI | Research Workbench",
    page_icon="assets/neuropredict-mark.svg",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
  :root { --gold: #f5b82e; --panel: #101a2a; --line: #263750; --muted: #9daac0; }
  .stApp { background: radial-gradient(circle at 75% 0%, #14213a 0, #080d18 38%); }
  [data-testid="stHeader"] { background: rgba(8,13,24,.85); }
  [data-testid="stSidebar"] { background: #0c1423; border-right: 1px solid var(--line); }
  .hero { padding: .55rem 0 1rem; }
  [data-testid="stImage"] { width: fit-content; padding: .45rem; background: #f3f6fb; border: 1px solid var(--line); border-radius: 14px; }
  .eyebrow { color: var(--gold); text-transform: uppercase; letter-spacing: .19em; font-size: .72rem; font-weight: 800; }
  .hero h1 { color: #f3f6fb; font-size: clamp(2rem,4vw,3.2rem); line-height: 1.05; margin: .35rem 0; }
  .hero h1 span { color: var(--gold); }
  .sub { color: var(--muted); font-size: 1rem; max-width: 820px; }
  div[data-testid="stMetric"] { background: var(--panel); border: 1px solid var(--line); padding: 1rem; border-radius: 12px; }
  div[data-testid="stMetricLabel"] { color: var(--muted); }
  .note { color: var(--muted); font-size: .82rem; }
  .footer-contact { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 1rem; margin: .8rem 0 1.5rem; padding: 1rem 1.2rem; color: #dce5f2; background: linear-gradient(120deg, rgba(20,33,58,.9), rgba(16,26,42,.75)); border: 1px solid var(--line); border-radius: 14px; }
  .footer-byline { display: grid; gap: .2rem; }
  .footer-label { color: var(--muted); font-size: .68rem; font-weight: 800; letter-spacing: .14em; text-transform: uppercase; }
  .footer-links { display: flex; flex-wrap: wrap; gap: .55rem; }
  .footer-contact a { display: inline-flex; align-items: center; gap: .4rem; padding: .48rem .75rem; color: #f3f6fb; text-decoration: none; background: rgba(8,13,24,.55); border: 1px solid var(--line); border-radius: 999px; font-size: .88rem; transition: border-color .2s ease, transform .2s ease; }
  .footer-contact a:hover { border-color: var(--gold); transform: translateY(-1px); }
  .footer-contact a span { color: var(--gold); }
  .stButton>button[kind="primary"] { background: var(--gold); color: #10131a; border: 0; font-weight: 800; }
  [data-testid="stTabs"] [role="tab"] { font-weight: 700; }
</style>
""", unsafe_allow_html=True)

logo_column, hero_column = st.columns([1.2, 4.8], vertical_alignment="center")
with logo_column:
    st.image(str(LOGO_PATH), width=250, caption=None)
with hero_column:
    st.markdown("""
    <div class="hero">
      <div class="eyebrow">Reproducible ML Research Workbench · 2.0</div>
      <h1>Research <span>Workbench</span></h1>
      <p class="sub">Profile your data, compare up to four robust baseline pipelines, interpret the strongest model, and generate research-ready predictions.</p>
    </div>
    """, unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## Experiment setup")
    st.caption("Configure a reproducible research run.")
    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    sample_choice = st.selectbox(
        "Example dataset",
        ["Equipment failure (classification)", "Solar output (regression)"],
        disabled=uploaded is not None,
    )
    task_label = st.selectbox(
        "Prediction task",
        ["Classification", "Regression"],
        index=1 if sample_choice == "Solar output (regression)" else 0,
    )
    task = task_label.lower()
    if task == "classification":
        selection_metric = st.selectbox(
            "Model selection metric",
            ["balanced_accuracy", "f1_weighted"],
            format_func=lambda value: {
                "balanced_accuracy": "Balanced accuracy (recommended for imbalanced classes)",
                "f1_weighted": "Weighted F1",
            }[value],
            help="The best model is chosen using cross-validation on training data only.",
        )
    else:
        selection_metric = "r2"
        st.caption("Model selection metric: R²")
    test_size = st.slider("Hold-out proportion", 0.10, 0.40, 0.20, 0.05)
    seed = st.number_input("Random seed", 0, 999999, 42, 1)
    folds = st.slider("Cross-validation folds", 2, 10, 5)
    st.markdown("---")
    st.markdown("**Leakage safeguards**")
    st.caption("Preprocessing is fitted inside each pipeline. Only the training partition is used for model selection.")

try:
    if uploaded is not None:
        data = pd.read_csv(uploaded)
        source_label = uploaded.name
    elif sample_choice == "Solar output (regression)":
        data = pd.read_csv(ROOT / "data" / "sample_solar_output.csv")
        source_label = "Built-in synthetic solar-output dataset"
    else:
        data = pd.read_csv(ROOT / "data" / "sample_equipment_failure.csv")
        source_label = "Built-in synthetic equipment-failure dataset"
except Exception as exc:
    st.error(f"Could not read the dataset: {exc}")
    st.stop()

if "failure_within_7d" in data.columns:
    default_target = "failure_within_7d"
elif "solar_output_kw" in data.columns:
    default_target = "solar_output_kw"
else:
    default_target = data.columns[-1]

target_index = list(data.columns).index(default_target)
target = st.selectbox("Target column", list(data.columns), index=target_index)
current_signature = _experiment_signature(
    data,
    source_label,
    target,
    task,
    selection_metric,
    float(test_size),
    int(seed),
    int(folds),
)
result = st.session_state.get("experiment_result")
result_is_current = (
    result is not None
    and st.session_state.get("experiment_signature") == current_signature
)

missing_count = int(data.isna().sum().sum())
duplicate_count = int(data.duplicated().sum())
usable_features = [c for c in data.columns if c != target]

overview, experiment, predict, history_tab = st.tabs(
    ["Data overview", "Experiment", "Predict", "Run history"]
)

with overview:
    metric_columns = st.columns(5)
    metric_columns[0].metric("Rows", f"{len(data):,}")
    metric_columns[1].metric("Features", f"{len(usable_features):,}")
    metric_columns[2].metric("Missing cells", f"{missing_count:,}")
    metric_columns[3].metric("Duplicate rows", f"{duplicate_count:,}")
    metric_columns[4].metric("Data source", "Uploaded CSV" if uploaded is not None else "Example data")

    preview_left, preview_right = st.columns([1.55, 1])
    with preview_left:
        st.markdown("#### Data preview")
        st.dataframe(data.head(15), use_container_width=True, hide_index=True)
    with preview_right:
        st.markdown("#### Target profile")
        target_series = data[target].dropna()
        if task == "classification":
            counts = target_series.astype(str).value_counts().head(12)
            fig, ax = plt.subplots(figsize=(5, 3.4))
            ax.barh(counts.index[::-1].astype(str), counts.values[::-1], color="#f5b82e")
            ax.set_xlabel("Rows")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        else:
            numeric_target = pd.to_numeric(target_series, errors="coerce").dropna()
            fig, ax = plt.subplots(figsize=(5, 3.4))
            ax.hist(numeric_target, bins=min(20, max(5, len(numeric_target) // 8)), color="#f5b82e", edgecolor="#080d18")
            ax.set_xlabel(target)
            ax.set_ylabel("Frequency")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    st.markdown("#### Column quality")
    quality = pd.DataFrame({
        "column": data.columns,
        "type": [str(dtype) for dtype in data.dtypes],
        "missing_pct": (data.isna().mean() * 100).round(2).values,
        "unique": [int(data[c].nunique(dropna=True)) for c in data.columns],
    })
    st.dataframe(quality, use_container_width=True, hide_index=True)
    target_missing = int(data[target].isna().sum())
    constant_columns = [
        column for column in usable_features
        if data[column].nunique(dropna=True) <= 1
    ]
    if target_missing:
        st.warning(
            f"{target_missing:,} rows have a missing target and will be excluded from training."
        )
    if constant_columns:
        st.info(
            "Constant or empty feature columns are excluded automatically: "
            + ", ".join(map(str, constant_columns[:10]))
        )
    st.markdown("#### Recommended workflow")
    st.markdown(
        "1. Confirm the target and data quality above.  "
        "2. Choose classification for categories or regression for numeric outcomes.  "
        "3. Compare models on the training data, then inspect the untouched hold-out results.  "
        "4. Validate externally before operational use."
    )

with experiment:
    if task == "classification":
        st.caption(f"Target classes: {data[target].nunique(dropna=True)}")
    else:
        st.caption("The target is coerced to numeric values; non-numeric rows are excluded.")

    run = st.button("Run model comparison", type="primary", use_container_width=True)
    if run:
        with st.spinner("Training available pipelines, cross-validating, and evaluating the hold-out set..."):
            try:
                result = run_experiment(
                    frame=data,
                    target=target,
                    task=task,
                    test_size=float(test_size),
                    random_state=int(seed),
                    cv_folds=int(folds),
                    selection_metric=selection_metric,
                )
                st.session_state["experiment_result"] = result
                st.session_state["experiment_signature"] = current_signature
                st.session_state["experiment_source"] = source_label
                st.session_state["experiment_data"] = data
                history = st.session_state.setdefault("experiment_history", [])
                history.insert(0, {
                    "run_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "source": source_label,
                    "target": target,
                    "task": task,
                    "selected_model": result.best_model_name,
                    "selection_metric": result.selection_metric,
                    "cv_mean": result.models[result.best_model_name]["metrics"]["cv_score_mean"],
                    "test_size": float(test_size),
                    "seed": int(seed),
                    "cv_folds": int(folds),
                })
                del history[20:]
            except Exception as exc:
                st.error(f"Experiment could not be completed: {exc}")

    result = st.session_state.get("experiment_result")
    result_is_current = (
        result is not None
        and st.session_state.get("experiment_signature") == current_signature
    )
    result_notes = getattr(result, "notes", []) if result_is_current else []
    if result is not None and not result_is_current and not run:
        st.warning("The dataset or experiment settings changed. Run a new comparison before using or exporting these results.")
    elif result_is_current:
        best_metrics = result.models[result.best_model_name]["metrics"]
        st.markdown("### Model comparison")
        st.success(
            f"Selected {result.best_model_name} using cross-validated "
            f"{result.selection_metric.replace('_', ' ')} on training data"
        )
        comparison = result.summary.rename(columns={
            "cv_score_mean": f"cv_{result.selection_metric}_mean",
            "cv_score_std": f"cv_{result.selection_metric}_std",
        })
        st.dataframe(comparison.style.format(precision=4), use_container_width=True, hide_index=True)
        for note in result_notes:
            st.info(note)
        st.caption(
            f"Target: {result.target} · Seed: {result.random_state} · "
            f"Hold-out: {result.test_size:.0%} · CV folds: {best_metrics['cv_folds']}"
        )

        if result.task == "classification":
            if best_metrics["accuracy"] - best_metrics["balanced_accuracy"] >= 0.15:
                st.warning(
                    "Accuracy is much higher than balanced accuracy. The model may perform "
                    "unevenly across classes; review per-class recall before drawing conclusions."
                )
            metric_cols = st.columns(5)
            for col, key, label in zip(
                metric_cols,
                ["accuracy", "balanced_accuracy", "precision_weighted", "recall_weighted", "f1_weighted"],
                ["Accuracy", "Balanced accuracy", "Precision", "Recall", "Weighted F1"],
            ):
                col.metric(label, f"{best_metrics[key]:.3f}")

            detail_cols = st.columns(2)
            with detail_cols[0]:
                cm = best_metrics["confusion_matrix"]
                labels = best_metrics["class_labels"]
                fig, ax = plt.subplots(figsize=(5.5, 4))
                ax.imshow(cm, cmap="Blues")
                ax.set_title("Hold-out confusion matrix")
                ax.set_xlabel("Predicted")
                ax.set_ylabel("Actual")
                ax.set_xticks(range(len(labels)), labels=labels, rotation=30, ha="right")
                ax.set_yticks(range(len(labels)), labels=labels)
                for i in range(len(cm)):
                    for j in range(len(cm[i])):
                        ax.text(j, i, cm[i][j], ha="center", va="center", color="#111827")
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
            with detail_cols[1]:
                probabilities = result.models[result.best_model_name]["probabilities"]
                if len(labels) == 2 and probabilities is not None:
                    from sklearn.metrics import roc_curve
                    y_test = result.models[result.best_model_name]["y_test"]
                    positive = result.best_model.classes_[1]
                    y_binary = (y_test == positive).astype(int)
                    fpr, tpr, _ = roc_curve(y_binary, probabilities[:, 1])
                    fig, ax = plt.subplots(figsize=(5.5, 4))
                    ax.plot(fpr, tpr, color="#f5b82e", lw=2)
                    ax.plot([0, 1], [0, 1], ":", color="#8fa0bb")
                    ax.set_title("Binary ROC curve")
                    ax.set_xlabel("False positive rate")
                    ax.set_ylabel("True positive rate")
                    ax.grid(alpha=.15)
                    fig.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)
                else:
                    st.info("ROC-AUC is reported for binary classification models only.")
                if best_metrics.get("roc_auc") is not None:
                    st.metric("ROC-AUC", f"{best_metrics['roc_auc']:.3f}")
                if best_metrics.get("log_loss") is not None:
                    st.metric("Log loss", f"{best_metrics['log_loss']:.3f}")
            st.markdown("#### Per-class performance")
            st.dataframe(
                pd.DataFrame(best_metrics["per_class_metrics"]).style.format(
                    {"precision": "{:.3f}", "recall": "{:.3f}", "f1": "{:.3f}"}
                ),
                use_container_width=True,
                hide_index=True,
            )
        else:
            metric_cols = st.columns(4)
            for col, key, label in zip(
                metric_cols,
                ["mae", "median_absolute_error", "rmse", "r2"],
                ["MAE", "Median absolute error", "RMSE", "R²"],
            ):
                col.metric(label, f"{best_metrics[key]:.3f}")
            predictions = result.models[result.best_model_name]["predictions"]
            y_test = result.models[result.best_model_name]["y_test"]
            residuals = y_test.to_numpy() - predictions
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.scatter(predictions, residuals, s=18, alpha=.65, color="#f5b82e")
            ax.axhline(0, color="#8fa0bb", linestyle="--")
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Residual")
            ax.set_title("Residual diagnostics")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        st.markdown("### Feature reliance")
        importance = result.feature_importance.head(15).sort_values("importance_mean")
        fig, ax = plt.subplots(figsize=(9, max(3.5, len(importance) * .34)))
        ax.barh(
            importance["feature"].astype(str),
            importance["importance_mean"],
            xerr=importance["importance_std"],
            color="#f5b82e",
        )
        ax.set_xlabel("Hold-out score decrease after shuffling")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Permutation importance indicates model reliance, not causality.")

        st.markdown("### Export")
        model_buffer = io.BytesIO()
        joblib.dump(result.best_model, model_buffer)
        model_buffer.seek(0)
        report = {
            "project": "NeuroPredict AI",
            "version": "2.0.0",
            "task": result.task,
            "target": result.target,
            "best_model": result.best_model_name,
            "selection_metric": result.selection_metric,
            "random_state": result.random_state,
            "test_size": result.test_size,
            "metrics": best_metrics,
            "notes": result_notes,
            "source": st.session_state.get("experiment_source", "uploaded CSV"),
            "caution": "Research baseline; external validation is required before operational use.",
        }
        export_cols = st.columns(3)
        export_cols[0].download_button("Fitted model", model_buffer, "neuropredict_best_model.joblib", "application/octet-stream", use_container_width=True)
        export_cols[1].download_button("Experiment JSON", json.dumps(report, indent=2, default=str), "neuropredict_experiment_report.json", "application/json", use_container_width=True)
        export_cols[2].download_button("Model comparison", result.summary.to_csv(index=False), "neuropredict_model_comparison.csv", "text/csv", use_container_width=True)

        heldout = pd.DataFrame({
            "actual": result.models[result.best_model_name]["y_test"].to_numpy(),
            "predicted": result.models[result.best_model_name]["predictions"],
        }, index=result.models[result.best_model_name]["y_test"].index)
        heldout.index.name = "row_index"
        heldout_data = heldout.reset_index().to_csv(index=False)
        st.download_button(
            "Download hold-out predictions",
            heldout_data,
            "neuropredict_holdout_predictions.csv",
            "text/csv",
        )
    else:
        st.info("Run the experiment to populate model metrics, plots, interpretation, and exports.")

with predict:
    result = st.session_state.get("experiment_result")
    if result is None:
        st.info("Train a model in the Experiment tab before making predictions.")
    elif not result_is_current:
        st.warning("The active model does not match the current dataset or settings. Run a fresh comparison first.")
    else:
        frame = st.session_state.get("experiment_data", data)
        feature_columns = list(result.best_model.feature_names_in_)
        st.markdown("### Interactive prediction")
        st.caption("Enter a row using representative values. Class probabilities are model scores and may not be calibrated.")
        inputs = {}
        form_cols = st.columns(2)
        for index, column in enumerate(feature_columns):
            series = frame[column]
            with form_cols[index % 2]:
                if pd.api.types.is_numeric_dtype(series):
                    default = float(series.dropna().median()) if series.dropna().shape[0] else 0.0
                    inputs[column] = st.number_input(column, value=default)
                else:
                    choices = series.dropna().astype(str).value_counts().head(100).index.tolist()
                    selected = st.selectbox(column, choices) if choices else ""
                    inputs[column] = selected
        if st.button("Generate prediction", type="primary", use_container_width=True):
            input_frame = pd.DataFrame([inputs])
            prediction = result.best_model.predict(input_frame)[0]
            if result.task == "classification":
                st.markdown("#### Predicted class")
                st.success(str(prediction))
                if hasattr(result.best_model, "predict_proba"):
                    probabilities = result.best_model.predict_proba(input_frame)[0]
                    probability_frame = pd.DataFrame({
                        "class": [str(v) for v in result.best_model.classes_],
                        "probability": probabilities,
                    }).sort_values("probability", ascending=False)
                    st.dataframe(probability_frame.style.format({"probability": "{:.3f}"}), use_container_width=True, hide_index=True)
            else:
                st.markdown("#### Predicted value")
                st.metric(result.target, f"{float(prediction):.4f}")

        st.markdown("---")
        st.markdown("### Batch prediction")
        st.caption("Upload a CSV with the model's feature columns. Extra columns are ignored; required columns must be present.")
        batch_upload = st.file_uploader(
            "Upload rows to score",
            type=["csv"],
            key="batch_prediction_upload",
        )
        if batch_upload is not None:
            try:
                batch_frame = pd.read_csv(batch_upload)
                missing_features = [name for name in feature_columns if name not in batch_frame.columns]
                if missing_features:
                    st.error("Missing required features: " + ", ".join(map(str, missing_features)))
                else:
                    extra_features = [name for name in batch_frame.columns if name not in feature_columns]
                    if extra_features:
                        st.info("Ignoring extra columns: " + ", ".join(map(str, extra_features[:10])))
                    st.write(f"{len(batch_frame):,} rows ready for scoring.")
                    if st.button("Score batch", type="primary"):
                        model_input = batch_frame.loc[:, feature_columns]
                        predictions = result.best_model.predict(model_input)
                        scored = batch_frame.copy()
                        if result.task == "classification":
                            scored["predicted_class"] = predictions
                            if hasattr(result.best_model, "predict_proba"):
                                probabilities = result.best_model.predict_proba(model_input)
                                for index, class_name in enumerate(result.best_model.classes_):
                                    scored[f"probability_{class_name}"] = probabilities[:, index]
                                scored["top_probability"] = probabilities.max(axis=1)
                        else:
                            scored["predicted_value"] = predictions
                        st.dataframe(scored.head(100), use_container_width=True, hide_index=True)
                        st.download_button(
                            "Download scored CSV",
                            scored.to_csv(index=False),
                            "neuropredict_batch_predictions.csv",
                            "text/csv",
                            use_container_width=True,
                        )
            except Exception as exc:
                st.error(f"Batch prediction could not be completed: {exc}")

with history_tab:
    st.markdown("### Experiment history")
    history = st.session_state.get("experiment_history", [])
    if history:
        history_frame = pd.DataFrame(history)
        st.dataframe(history_frame, use_container_width=True, hide_index=True)
        st.download_button(
            "Download run history",
            history_frame.to_csv(index=False),
            "neuropredict_run_history.csv",
            "text/csv",
        )
        if st.button("Clear run history"):
            st.session_state["experiment_history"] = []
            st.rerun()
    else:
        st.info("Completed runs will be recorded here for this browser session.")

st.markdown("---")
st.markdown(
    '<p class="note">NeuroPredict AI is a research prototype. Included sample data are synthetic; '
    'results require external validation and must not be used as sole evidence for high-impact decisions.</p>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="footer-contact">'
    '<div class="footer-byline"><span class="footer-label">Built by</span>'
    '<strong>Avijit Saha Apu</strong></div>'
    '<div class="footer-links">'
    '<a href="https://github.com/Avijit303" target="_blank" rel="noopener noreferrer">GitHub <span>@Avijit303</span> ↗</a>'
    '<a href="mailto:apusahaavijit@gmail.com">Email <span>apusahaavijit@gmail.com</span></a>'
    '</div>'
    '</div>',
    unsafe_allow_html=True,
)

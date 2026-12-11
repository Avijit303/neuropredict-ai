from __future__ import annotations

import io
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import joblib

from neuropredict.modeling import run_experiment

ROOT = Path(__file__).parent
SAMPLE_PATH = ROOT / "data" / "sample_equipment_failure.csv"

st.set_page_config(
    page_title="NeuroPredict AI | Research Workbench",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
  .stApp { background: #080d18; }
  [data-testid="stHeader"] { background: rgba(8,13,24,.85); }
  [data-testid="stSidebar"] { background: #0c1423; border-right: 1px solid #24334a; }
  .hero { padding: 1.1rem 0 .8rem; }
  .eyebrow { color: #f5b82e; text-transform: uppercase; letter-spacing: .19em; font-size: .72rem; font-weight: 800; }
  .hero h1 { color: #f3f6fb; font-size: clamp(2rem,4vw,3.3rem); line-height: 1.1; margin: .35rem 0; }
  .hero h1 span { color: #f5b82e; }
  .sub { color: #aab6ca; font-size: 1rem; max-width: 760px; }
  div[data-testid="stMetric"] { background: #101b2c; border: 1px solid #263750; padding: 1rem; border-radius: 10px; }
  div[data-testid="stMetricLabel"] { color: #aab6ca; }
  .note { color: #aab6ca; font-size: .82rem; }
  .stButton>button[kind="primary"] { background: #f5b82e; color: #10131a; border: 0; font-weight: 800; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <div class="eyebrow">Research Workbench · Version 1.0</div>
  <h1>NeuroPredict <span>AI</span></h1>
  <p class="sub">A reproducible machine-learning workspace for predictive modelling, model comparison, evaluation, and feature analysis.</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## 🧠 Experiment setup")
    st.caption("Configure a reproducible experiment.")
    uploaded = st.file_uploader("Upload a CSV dataset", type=["csv"])
    sample_choice = st.selectbox(
        "Built-in example dataset",
        ["Equipment failure (classification)", "Solar output (regression)"],
        disabled=uploaded is not None,
    )
    task_label = st.selectbox(
        "Prediction task",
        ["Classification", "Regression"],
        index=1 if sample_choice == "Solar output (regression)" else 0,
    )
    task = task_label.lower()
    test_size = st.slider("Test-set proportion", 0.10, 0.40, 0.20, 0.05)
    seed = st.number_input("Random seed", min_value=0, max_value=999999, value=42, step=1)
    folds = st.slider("Cross-validation folds", 2, 10, 5)
    st.markdown("---")
    st.markdown("**Research safeguards**")
    st.caption("Preprocessing is fitted inside each model pipeline. Cross-validation uses training data only. The hold-out test set is reserved for final evaluation.")

try:
    if uploaded is not None:
        data = pd.read_csv(uploaded)
        source_label = uploaded.name
    else:
        if sample_choice == "Solar output (regression)":
            data = pd.read_csv(ROOT / "data" / "sample_solar_output.csv")
            source_label = "Built-in synthetic solar-output dataset"
        else:
            data = pd.read_csv(SAMPLE_PATH)
            source_label = "Built-in synthetic equipment-failure dataset"
except Exception as exc:
    st.error(f"Could not read the dataset: {exc}")
    st.stop()

st.markdown("### 01 · Dataset overview")
left, right = st.columns([1.3, 1])
with left:
    st.dataframe(data.head(12), use_container_width=True, hide_index=True)
with right:
    st.metric("Rows", f"{len(data):,}")
    st.metric("Columns", f"{len(data.columns):,}")
    st.caption(f"Data source: {source_label}")
    st.caption(f"Missing cells: {int(data.isna().sum().sum()):,}")

if "failure_within_7d" in data.columns:
    default_target = "failure_within_7d"
elif "solar_output_kw" in data.columns:
    default_target = "solar_output_kw"
else:
    default_target = data.columns[-1]
target_index = list(data.columns).index(default_target)
target = st.selectbox("02 · Select target column", list(data.columns), index=target_index)

if task == "classification":
    st.caption(f"Target classes: {data[target].nunique(dropna=True)}")
else:
    st.caption("Regression target values must be numeric.")

run = st.button("▶ Run model comparison", type="primary", use_container_width=True)

if run:
    with st.spinner("Training pipelines, running cross-validation, and evaluating the hold-out set..."):
        try:
            result = run_experiment(
                frame=data,
                target=target,
                task=task,
                test_size=float(test_size),
                random_state=int(seed),
                cv_folds=int(folds),
            )
            st.session_state["experiment_result"] = result
            st.session_state["experiment_source"] = source_label
        except Exception as exc:
            st.error(f"Experiment could not be completed: {exc}")

result = st.session_state.get("experiment_result")
if result is not None:
    st.markdown("---")
    st.markdown("### 03 · Model comparison")
    st.caption(f"Best baseline: {result.best_model_name} · Target: {result.target} · Seed: {result.random_state}")
    st.dataframe(
        result.summary.style.format(precision=4),
        use_container_width=True,
        hide_index=True,
    )

    best_metrics = result.models[result.best_model_name]["metrics"]
    if result.task == "classification":
        metric_cols = st.columns(4)
        metric_cols[0].metric("Accuracy", f"{best_metrics['accuracy']:.3f}")
        metric_cols[1].metric("Weighted precision", f"{best_metrics['precision_weighted']:.3f}")
        metric_cols[2].metric("Weighted recall", f"{best_metrics['recall_weighted']:.3f}")
        metric_cols[3].metric("Weighted F1", f"{best_metrics['f1_weighted']:.3f}")
        if "roc_auc" in best_metrics:
            st.metric("ROC-AUC", f"{best_metrics['roc_auc']:.3f}")
        cm = best_metrics["confusion_matrix"]
        labels = best_metrics["class_labels"]
        fig, ax = plt.subplots(figsize=(5.5, 4))
        image = ax.imshow(cm, cmap="Blues")
        ax.set_title("Hold-out confusion matrix")
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")
        ax.set_xticks(range(len(labels)), labels=labels, rotation=30, ha="right")
        ax.set_yticks(range(len(labels)), labels=labels)
        for i in range(len(cm)):
            for j in range(len(cm[i])):
                ax.text(j, i, cm[i][j], ha="center", va="center", color="#111827")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    else:
        metric_cols = st.columns(3)
        metric_cols[0].metric("MAE", f"{best_metrics['mae']:.3f}")
        metric_cols[1].metric("RMSE", f"{best_metrics['rmse']:.3f}")
        metric_cols[2].metric("R²", f"{best_metrics['r2']:.3f}")

    st.markdown("### 04 · Feature importance")
    st.caption("Permutation importance measures the change in hold-out score after shuffling one feature. It indicates model reliance, not causation.")
    importance = result.feature_importance.head(15).sort_values("importance_mean")
    fig, ax = plt.subplots(figsize=(9, max(3.5, len(importance) * .34)))
    ax.barh(importance["feature"].astype(str), importance["importance_mean"], xerr=importance["importance_std"])
    ax.set_xlabel("Mean score decrease")
    ax.set_title("Permutation feature importance")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("### 05 · Export research artifacts")
    model_buffer = io.BytesIO()
    joblib.dump(result.best_model, model_buffer)
    model_buffer.seek(0)
    report = {
        "project": "NeuroPredict AI",
        "version": "1.0.0",
        "task": result.task,
        "target": result.target,
        "best_model": result.best_model_name,
        "random_state": result.random_state,
        "test_size": result.test_size,
        "metrics": best_metrics,
        "source": st.session_state.get("experiment_source", "uploaded CSV"),
        "caution": "Research baseline; external validation is required before operational use."
    }
    export_cols = st.columns(3)
    export_cols[0].download_button(
        "Download fitted model",
        data=model_buffer,
        file_name="neuropredict_best_model.joblib",
        mime="application/octet-stream",
        use_container_width=True,
    )
    export_cols[1].download_button(
        "Download experiment JSON",
        data=json.dumps(report, indent=2, default=str),
        file_name="neuropredict_experiment_report.json",
        mime="application/json",
        use_container_width=True,
    )
    export_cols[2].download_button(
        "Download model comparison",
        data=result.summary.to_csv(index=False),
        file_name="neuropredict_model_comparison.csv",
        mime="text/csv",
        use_container_width=True,
    )
else:
    st.info("Choose your target and settings, then run the model comparison to see evaluation results.")
    st.markdown("""
    **Included baseline models**
    - Classification: Logistic Regression, Random Forest, Extra Trees
    - Regression: Ridge Regression, Random Forest, Extra Trees

    **Built-in example:** a synthetic equipment-failure dataset with numeric and categorical features.
    """)

st.markdown("---")
st.markdown(
    '<p class="note">NeuroPredict AI is an educational research prototype. Its sample data are synthetic. '
    'Model scores are not evidence of real-world performance, and feature importance does not establish causality.</p>',
    unsafe_allow_html=True,
)

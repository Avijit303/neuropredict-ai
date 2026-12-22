from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
LOGO_PATH = ROOT / "assets" / "neuropredict-brainwave-logo.png"

st.set_page_config(
    page_title="NeuroPredict AI | Research, without guesswork",
    page_icon="assets/neuropredict-mark.svg",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
  .stApp { background: radial-gradient(circle at 75% 0%, #14213a 0, #080d18 42%); }
  [data-testid="stHeader"] { background: rgba(8,13,24,.85); }
  [data-testid="stSidebar"] { background: #0c1423; border-right: 1px solid #263750; }
  .hero { padding: 3.5rem 0 2.5rem; }
  .eyebrow { color: #f5b82e; text-transform: uppercase; letter-spacing: .2em; font-size: .75rem; font-weight: 800; }
  .hero h1 { color: #f3f6fb; font-size: clamp(2.8rem, 7vw, 6rem); line-height: .98; margin: .55rem 0 1.1rem; max-width: 900px; }
  .hero h1 span { color: #f5b82e; }
  .hero p { color: #b7c3d6; font-size: 1.18rem; line-height: 1.65; max-width: 720px; }
  .card { height: 100%; padding: 1.35rem; background: rgba(16,26,42,.78); border: 1px solid #263750; border-radius: 16px; }
  .card h3 { color: #f3f6fb; margin: .1rem 0 .55rem; }
  .card p { color: #9daac0; line-height: 1.55; margin: 0; }
  .step { padding: 1rem 1.1rem; border-left: 3px solid #f5b82e; background: rgba(16,26,42,.58); border-radius: 0 12px 12px 0; }
  .step strong { color: #f3f6fb; }
  .step span { color: #9daac0; }
  .trust { padding: 1.2rem 1.4rem; color: #dce5f2; background: linear-gradient(120deg, rgba(20,33,58,.92), rgba(16,26,42,.72)); border: 1px solid #263750; border-radius: 16px; }
  .muted { color: #9daac0; }
</style>
""",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.image(str(LOGO_PATH), width=180)
    st.markdown("### NeuroPredict AI")
    st.caption("Reproducible predictive analytics for tabular data.")
    st.page_link("app.py", label="Open research workbench", icon=":material/science:")

hero_left, hero_right = st.columns([1.5, 1], vertical_alignment="center")
with hero_left:
    st.markdown(
        """
        <div class="hero">
          <div class="eyebrow">Evidence-first machine learning</div>
          <h1>Turn tabular data into <span>defensible evidence.</span></h1>
          <p>Inspect your dataset, compare leakage-aware baseline pipelines, evaluate on untouched data, and export a reproducible experiment record.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.page_link("app.py", label="Start an experiment  →", icon=":material/arrow_forward:")
with hero_right:
    st.image(str(LOGO_PATH), width=330)

st.markdown("### A clearer path from CSV to conclusion")
cards = st.columns(3)
for column, title, body in zip(
    cards,
    ["Understand the data", "Compare real baselines", "Preserve the evidence"],
    [
        "Profile missingness, duplicates, target balance, and column quality before training.",
        "Use preprocessing pipelines, cross-validation, and a reserved hold-out set instead of one unverified score.",
        "Export the fitted model, metrics, feature reliance, schema, and dataset fingerprint for later review.",
    ],
):
    with column:
        st.markdown(f'<div class="card"><h3>{title}</h3><p>{body}</p></div>', unsafe_allow_html=True)

st.markdown("### Built-in datasets")
dataset_columns = st.columns(2)
datasets = [
    ("Equipment failure", "data/sample_equipment_failure.csv", "Classification"),
    ("Solar output", "data/sample_solar_output.csv", "Regression"),
]
for column, (name, relative_path, task) in zip(dataset_columns, datasets):
    path = ROOT / relative_path
    data = pd.read_csv(path)
    with column:
        st.markdown(
            f'<div class="step"><strong>{name}</strong><br><span>{task} · {len(data):,} rows · {len(data.columns) - 1} features</span></div>',
            unsafe_allow_html=True,
        )

st.markdown("### Research workflow")
workflow = st.columns(4)
for column, number, title, detail in zip(
    workflow,
    ["01", "02", "03", "04"],
    ["Inspect", "Train", "Evaluate", "Export"],
    [
        "Check quality and target shape.",
        "Compare candidate pipelines with cross-validation.",
        "Review hold-out metrics and diagnostics.",
        "Save a model and an auditable report.",
    ],
):
    with column:
        st.markdown(
            f'<div class="step"><strong>{number} · {title}</strong><br><span>{detail}</span></div>',
            unsafe_allow_html=True,
        )

st.markdown(
    """
    <div class="trust">
      <strong>Designed for honest results</strong><br>
      <span class="muted">The included datasets are synthetic demonstrations. External validation is required before operational or high-impact use.</span>
    </div>
    """,
    unsafe_allow_html=True,
)

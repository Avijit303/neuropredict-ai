"""Model and experiment artifact export helpers."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib

from .modeling import ExperimentResult


def save_experiment(result: ExperimentResult, output_dir: str | Path = "artifacts") -> Path:
    """Save the best fitted pipeline and a JSON experiment summary."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    model_path = output / "best_model.joblib"
    joblib.dump(result.best_model, model_path)

    best_metrics = result.models[result.best_model_name]["metrics"]
    feature_columns = list(result.best_model.feature_names_in_)
    metadata: dict[str, Any] = {
        "project": "NeuroPredict AI",
        "version": "2.0.0",
        "task": result.task,
        "target": result.target,
        "best_model": result.best_model_name,
        "selection_metric": result.selection_metric,
        "random_state": result.random_state,
        "test_size": result.test_size,
        "dataset_fingerprint": result.dataset_fingerprint,
        "row_count": result.row_count,
        "feature_count": result.feature_count,
        "target_profile": result.target_profile,
        "metrics": best_metrics,
        "notes": result.notes,
        "feature_columns": feature_columns,
        "model_file": model_path.name,
        "note": "Research baseline. Validate on representative external data before operational use.",
    }
    (output / "experiment_report.json").write_text(
        json.dumps(metadata, indent=2, default=_json_default), encoding="utf-8"
    )
    result.feature_importance.to_csv(output / "feature_importance.csv", index=False)
    result.summary.to_csv(output / "model_comparison.csv", index=False)
    return model_path


def _json_default(value: Any):
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")

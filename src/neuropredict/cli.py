"""Command-line entry point for reproducible experiments."""
from __future__ import annotations

import argparse
from pathlib import Path

from .artifacts import save_experiment
from .data import load_dataset
from .modeling import run_experiment


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a reproducible NeuroPredict AI tabular ML experiment."
    )
    parser.add_argument("--data", default="data/sample_equipment_failure.csv", help="Path to input CSV.")
    parser.add_argument("--target", default="failure_within_7d", help="Target column name.")
    parser.add_argument("--task", choices=["classification", "regression"], default="classification")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument(
        "--selection-metric",
        choices=["balanced_accuracy", "f1_weighted", "r2"],
        default=None,
        help="Metric used for cross-validation model selection (defaults to balanced accuracy or R² by task).",
    )
    parser.add_argument("--output", default="artifacts", help="Output directory for model and reports.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    frame = load_dataset(args.data)
    result = run_experiment(
        frame=frame,
        target=args.target,
        task=args.task,
        test_size=args.test_size,
        random_state=args.seed,
        cv_folds=args.cv_folds,
        selection_metric=args.selection_metric,
    )
    model_path = save_experiment(result, args.output)
    print("\nNeuroPredict AI — experiment complete")
    print(result.summary.to_string(index=False))
    print(f"\nBest model: {result.best_model_name}")
    print(f"Saved model: {Path(model_path).resolve()}")
    print(f"Reports: {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()

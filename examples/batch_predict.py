"""Example: load an exported model and score a new CSV file."""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch predictions with a NeuroPredict AI model.")
    parser.add_argument("--model", default="artifacts/best_model.joblib")
    parser.add_argument("--input", required=True, help="CSV containing feature columns.")
    parser.add_argument("--output", default="predictions.csv")
    args = parser.parse_args()

    model = joblib.load(args.model)
    features = pd.read_csv(args.input)
    predictions = model.predict(features)
    result = features.copy()
    result["prediction"] = predictions
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)
        if probabilities.shape[1] == 2:
            result["positive_class_probability"] = probabilities[:, 1]
    result.to_csv(args.output, index=False)
    print(f"Saved predictions to {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()

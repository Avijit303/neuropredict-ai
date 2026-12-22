"""Validation helpers for scoring data with exported models."""
from __future__ import annotations

from typing import Any

import pandas as pd


def prepare_prediction_frame(model: Any, frame: pd.DataFrame) -> pd.DataFrame:
    """Validate and order feature columns expected by a fitted model.

    Extra columns are ignored deliberately so callers can pass source records
    that still contain identifiers or the original target column.
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Prediction input must be a pandas DataFrame.")
    if frame.empty:
        raise ValueError("Prediction input contains no rows.")
    if frame.columns.duplicated().any():
        duplicates = frame.columns[frame.columns.duplicated()].tolist()
        raise ValueError(f"Prediction input contains duplicate columns: {duplicates}.")

    expected = getattr(model, "feature_names_in_", None)
    if expected is None:
        raise ValueError("The exported model does not expose its training feature schema.")
    expected_columns = list(expected)
    missing = [column for column in expected_columns if column not in frame.columns]
    if missing:
        raise ValueError("Prediction input is missing required features: " + ", ".join(map(str, missing)))
    return frame.loc[:, expected_columns].copy()

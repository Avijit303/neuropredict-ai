"""Dataset loading and validation utilities."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import pandas as pd

Task = Literal["classification", "regression"]


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load a CSV dataset and return a DataFrame."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    if path.suffix.lower() != ".csv":
        raise ValueError("Only CSV files are supported in this release.")
    frame = pd.read_csv(path)
    if frame.empty:
        raise ValueError("The dataset is empty.")
    return frame


def validate_dataset(
    frame: pd.DataFrame,
    target: str,
    task: Task,
) -> tuple[pd.DataFrame, pd.Series]:
    """Validate a modelling dataset and separate features from target.

    Rows with a missing target are removed. Feature missing values are handled
    inside each model pipeline to avoid leakage across train/test partitions.
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame.")
    if frame.empty:
        raise ValueError("The dataset is empty.")
    if target not in frame.columns:
        raise ValueError(f"Target column '{target}' was not found.")
    if len(frame.columns) < 2:
        raise ValueError("At least one feature column and one target column are required.")
    if task not in ("classification", "regression"):
        raise ValueError("task must be 'classification' or 'regression'.")

    clean = frame.dropna(subset=[target]).copy()
    if len(clean) < 20:
        raise ValueError("At least 20 rows with a non-missing target are required.")

    y = clean[target]
    X = clean.drop(columns=[target])
    X = X.dropna(axis=1, how="all")

    if X.shape[1] == 0:
        raise ValueError("No usable feature columns remain after removing empty columns.")

    # Remove columns that have only one observed value; they cannot help a model.
    constant_columns = [col for col in X.columns if X[col].nunique(dropna=True) <= 1]
    if constant_columns:
        X = X.drop(columns=constant_columns)

    if X.shape[1] == 0:
        raise ValueError("All feature columns are constant or empty.")

    if task == "classification":
        if y.nunique() < 2:
            raise ValueError("Classification requires at least two target classes.")
        if y.nunique() > 30:
            raise ValueError("This research edition supports up to 30 target classes.")
    else:
        y = pd.to_numeric(y, errors="coerce")
        valid = y.notna()
        X = X.loc[valid].copy()
        y = y.loc[valid]
        if len(y) < 20:
            raise ValueError("Regression requires at least 20 numeric target values.")
        if y.nunique() < 2:
            raise ValueError("Regression requires at least two distinct target values.")

    return X, y

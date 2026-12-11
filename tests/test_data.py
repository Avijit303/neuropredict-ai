import pandas as pd
import pytest

from neuropredict.data import validate_dataset


def test_validate_classification_removes_missing_target():
    frame = pd.DataFrame({
        "temperature": list(range(50, 72)),
        "kind": ["A", "B"] * 11,
        "target": [0, 1] * 10 + [None, 1],
    })
    X, y = validate_dataset(frame, "target", "classification")
    assert len(X) == len(y) == 21
    assert "target" not in X.columns


def test_validate_rejects_unknown_target():
    frame = pd.DataFrame({"x": range(25), "y": [0, 1] * 12 + [0]})
    with pytest.raises(ValueError, match="not found"):
        validate_dataset(frame, "missing", "classification")

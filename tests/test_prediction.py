import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from neuropredict.prediction import prepare_prediction_frame


def _model():
    model = LogisticRegression().fit(
        pd.DataFrame({"first": [0, 1, 0, 1], "second": [1, 1, 0, 0]}),
        [0, 1, 0, 1],
    )
    return model


def test_prepare_prediction_frame_orders_features_and_ignores_extra_columns():
    prepared = prepare_prediction_frame(
        _model(),
        pd.DataFrame({"extra": [9], "second": [1], "first": [0]}),
    )
    assert list(prepared.columns) == ["first", "second"]


def test_prepare_prediction_frame_rejects_missing_features():
    with pytest.raises(ValueError, match="missing required features"):
        prepare_prediction_frame(_model(), pd.DataFrame({"first": [0]}))


def test_prepare_prediction_frame_rejects_duplicate_columns():
    with pytest.raises(ValueError, match="duplicate columns"):
        prepare_prediction_frame(
            _model(),
            pd.DataFrame([[0, 1, 2]], columns=["first", "first", "second"]),
        )

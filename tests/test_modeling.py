import numpy as np
import pandas as pd
import pytest

from neuropredict.modeling import _hist_gradient_is_feasible, run_experiment


def test_classification_experiment_runs():
    rng = np.random.default_rng(7)
    n = 180
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    category = rng.choice(["north", "south"], size=n)
    probability = 1 / (1 + np.exp(-(-0.6 + 1.4 * x1 - 0.8 * x2)))
    y = rng.binomial(1, probability)
    frame = pd.DataFrame({"x1": x1, "x2": x2, "category": category, "target": y})

    result = run_experiment(frame, "target", "classification", test_size=0.2, random_state=11, cv_folds=3)
    assert len(result.summary) == 4
    assert result.best_model_name in result.models
    assert 0 <= result.models[result.best_model_name]["metrics"]["accuracy"] <= 1
    assert "balanced_accuracy" in result.models[result.best_model_name]["metrics"]
    assert result.selection_metric == "balanced_accuracy"
    assert len(result.models[result.best_model_name]["metrics"]["per_class_metrics"]) == 2
    assert "Hist Gradient Boosting" in result.models
    assert not result.feature_importance.empty
    assert len(result.dataset_fingerprint) == 64
    assert result.row_count == n
    assert result.feature_count == 3
    assert result.target_profile["class_counts"] == {"0": int((y == 0).sum()), "1": int((y == 1).sum())}


def test_regression_experiment_runs():
    rng = np.random.default_rng(12)
    x = rng.normal(size=120)
    frame = pd.DataFrame({"x": x, "category": rng.choice(["a", "b"], 120), "target": 2.5 * x + rng.normal(0, .2, 120)})
    result = run_experiment(frame, "target", "regression", random_state=2, cv_folds=3)
    assert len(result.summary) == 4
    assert "rmse" in result.models[result.best_model_name]["metrics"]
    assert "median_absolute_error" in result.models[result.best_model_name]["metrics"]
    assert result.selection_metric == "r2"
    assert "Hist Gradient Boosting" in result.models
    assert result.target_profile["type"] == "regression"
    assert result.target_profile["count"] == 120


def test_rejects_selection_metric_for_wrong_task():
    with pytest.raises(ValueError, match="selection_metric for regression"):
        run_experiment(
            pd.DataFrame(),
            "target",
            task="regression",
            selection_metric="f1_weighted",
        )


def test_skips_dense_gradient_boosting_for_high_cardinality_data():
    frame = pd.DataFrame({"identifier": [f"item-{index}" for index in range(4000)]})
    assert not _hist_gradient_is_feasible(frame)

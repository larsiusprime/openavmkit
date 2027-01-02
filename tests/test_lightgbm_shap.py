"""LightGBM's SHAP charts show the same contributions as its files, and they add up to the prediction."""
import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from openavmkit.shap_analysis import _calc_shap, _lightgbm_shap, _shap_explain
from openavmkit.utilities.modeling import LightGBMModel, TreeBasedCategoricalData


@pytest.mark.parametrize("kind", ["numbers", "missing", "categories"])
def test_the_chart_adds_up_to_the_prediction_and_matches_the_files(kind):
    """SHAP's own method keeps split points in single precision, so a value next to one could go down the wrong side.

    Here every home's ``lag`` is next to the split: 1,000,000.04 or 1,000,000.05. Single precision moves it past both, to 1,000,000.0625.
    """
    rng = np.random.default_rng(0)
    n = 300
    high = rng.random(n) < 0.5
    X = pd.DataFrame({"lag": np.where(high, 1_000_000.05, 1_000_000.04), "size": rng.uniform(800, 4000, n)})
    y = np.where(high, 500_000.0, 100_000.0) + 50 * X["size"]
    cats = []
    if kind == "missing":
        X.loc[:50, "size"] = np.nan
        y = y.fillna(0)
    if kind == "categories":
        X["zone"] = pd.Series(rng.choice(["R1", "R2"], n)).astype("category")
        y += 80_000 * (X["zone"] == "R2")
        cats = ["zone"]
    cat_data = TreeBasedCategoricalData.from_training_data(X, cats)
    params = {"objective": "regression", "verbose": -1, "seed": 0, "num_threads": 1}
    booster = lgb.train(params, lgb.Dataset(cat_data.apply(X), y), num_boost_round=20)
    model = LightGBMModel(booster, cat_data)
    predicted = booster.predict(cat_data.apply(X))
    assert predicted[high].mean() - predicted[~high].mean() > 200_000  # the model does split there

    chart = _calc_shap(model, X, X)
    np.testing.assert_allclose(chart.values.sum(axis=1) + chart.base_values, predicted, rtol=1e-6)
    assert chart.data.shape == X.shape and np.issubdtype(chart.data.dtype, np.number)

    files = _shap_explain("lightgbm", _lightgbm_shap(model, X), X, cat_data=cat_data)
    np.testing.assert_array_equal(chart.values, files.values)
    assert chart.feature_names == files.feature_names == list(X.columns)

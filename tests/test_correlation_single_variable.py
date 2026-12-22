"""calc_correlations with only one variable left to score, as on a vacant-land group where every building field
is zero and is dropped first.

The overlap ("clarity") part of the score divided by the number of *other* variables. With one variable that is
zero, so every score was NaN, the first pass stopped before recording its table, and "initial" came back as None;
_calc_variable_recommendations then failed with "'NoneType' object is not subscriptable"."""

from types import SimpleNamespace

import numpy as np
import pandas as pd

from openavmkit.model_runner import _calc_variable_recommendations
from openavmkit.utilities.stats import calc_correlations


def _vacant_land():
    rng = np.random.default_rng(0)
    n = 24
    land = rng.uniform(4_000, 120_000, n)
    price = land * rng.uniform(2, 40, n)
    # The building field is zero on every parcel, so it is dropped before scoring and only land is left.
    return pd.DataFrame({"sale_price": price, "land_area_sqft": land, "bldg_area_finished_sqft": 0.0})


def test_one_variable_still_gets_both_tables():
    out = calc_correlations(_vacant_land(), 0.1)
    assert out["bad_vars"] == ["bldg_area_finished_sqft"]
    for state in ("initial", "final"):
        table = out[state]
        assert table is not None
        assert list(table["variable"]) == ["land_area_sqft"]


def test_nothing_to_overlap_with_means_full_clarity():
    """With no other variable, the score is the correlation with the target alone."""
    x = _vacant_land()
    out = calc_correlations(x, 0.1)
    row = out["final"].iloc[0]
    assert row["corr_clarity"] == 1.0
    assert np.isclose(row["corr_score"], abs(x["sale_price"].corr(x["land_area_sqft"])))


def test_recommendations_with_a_report_take_one_variable():
    """The path that failed: the correlation tables written into the variable report."""
    from openavmkit.reports import MarkdownReport

    df = _calc_variable_recommendations(
        ds=SimpleNamespace(one_hot_descendants={}),
        settings={},
        rep_results={},
        correlation_results=calc_correlations(_vacant_land(), 0.1),
        enr_results=None,
        r2_values_results=None,
        p_values_results=None,
        t_values_results=None,
        vif_results=None,
        report=MarkdownReport("variables"),
    )
    assert list(df["variable"]) == ["land_area_sqft"]

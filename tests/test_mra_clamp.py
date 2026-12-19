"""`clamp`: MRA and Multi-MRA cap each variable at the range seen in training before predicting.

A parcel far outside every sale (a building 70 times bigger than any that sold, or a land
area typed in the wrong unit) was valued by extending the fitted line past its data. In a log
model that grows exponentially: values around $10^15 to $10^18 on real county data, which the
median ensemble shipped whenever MRA and Multi-MRA both blew up.
"""
import numpy as np
import pandas as pd

from openavmkit.modeling import DataSplit, run_mra, run_multi_mra


def _split():
    n = 20
    keys = [str(i) for i in range(n)]
    df = pd.DataFrame({
        "key": keys,
        "key_sale": keys,
        "bldg_area_finished_sqft": np.array([1000, 1500, 2000, 2500, 3000] * 4, float),
        "land_area_sqft": np.array([10000, 20000, 30000, 40000, 50000] * 4, float),
        "location_A": np.array([1, 0] * 10, float),
        "neighborhood": ["n1", "n2"] * 10,
        "model_group": ["a"] * n,
    })
    df["sale_price"] = 20.0 * df["bldg_area_finished_sqft"] + 1.5 * df["land_area_sqft"] + 10000.0
    df["valid_sale"] = True
    df["vacant_sale"] = False
    df["is_vacant"] = False
    df["valid_for_ratio_study"] = True
    df["sale_date"] = pd.to_datetime("2025-01-01")
    df["sale_age_days"] = 0
    ind_vars = ["bldg_area_finished_sqft", "land_area_sqft", "location_A"]

    universe = df[["key", "is_vacant", "neighborhood"] + ind_vars].copy()
    extra = pd.DataFrame({
        "key": ["big", "edge"],
        "is_vacant": [False, False],
        "neighborhood": ["n1", "n1"],
        # "big" is 70x the largest sale; "edge" is the largest sale's size, all else the same
        "bldg_area_finished_sqft": [210000.0, 3000.0],
        "land_area_sqft": [30000.0, 30000.0],
        "location_A": [1.0, 1.0],
    })
    universe = pd.concat([universe, extra], ignore_index=True)
    test_keys = [str(i) for i in range(6)]
    train_keys = [k for k in keys if k not in test_keys]
    return DataSplit("", df, universe, "a", {}, "sale_price", "sale_price",
                     ind_vars, ["neighborhood"], {}, test_keys, train_keys)


def _by_key(res):
    return dict(zip(res.ds.df_universe["key"], np.asarray(res.pred_univ, dtype=float)))


def test_mra_off_by_default_extrapolates_and_on_caps(tmp_path):
    off = _by_key(run_mra(_split(), intercept=True, log=True))
    on = _by_key(run_mra(_split(), intercept=True, log=True, clamp=True))

    assert off["big"] > 1e15  # the failure: the line extended 70x past the data, in log space
    assert on["big"] == on["edge"]  # capped at the largest size it was fit on
    for k in map(str, range(20)):  # every parcel inside the range: values unchanged
        assert np.isclose(on[k], off[k])


def test_multi_mra_caps_too(tmp_path):
    def run(clamp):
        return _by_key(run_multi_mra(_split(), str(tmp_path), ["neighborhood"], optimize_vars=False,
                                     intercept=True, log=True, clamp=clamp))

    off, on = run(False), run(True)
    assert off["big"] > 1e15
    assert on["big"] == on["edge"]
    for k in map(str, range(20)):
        assert np.isclose(on[k], off[k])

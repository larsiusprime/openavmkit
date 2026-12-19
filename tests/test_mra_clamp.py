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


def test_multi_mra_caps_each_location_at_its_own_sales(tmp_path):
    """A location's regression is only good inside that location's sales: a parcel inside the range of all
    the sales but far outside its own location's (a condo's allocated land area, say) was valued by a
    steep local line, at about $10^31 on a county's data."""
    n = 40
    keys = [str(i) for i in range(n)]
    small = np.array([1000, 1100, 1200, 1300, 1400, 1500] * 4)[:20].astype(float)
    big = np.array([2500, 2600, 2700, 2800, 2900, 3000] * 4)[:20].astype(float)
    df = pd.DataFrame({
        "key": keys,
        "key_sale": keys,
        "bldg_area_finished_sqft": np.concatenate([small, big]),
        "land_area_sqft": np.tile([10000.0, 20000.0, 30000.0, 40000.0], 10),
        "neighborhood": ["n1"] * 20 + ["n2"] * 20,
        "model_group": ["a"] * n,
    })
    # n1's price rises steeply with size, n2's gently
    slope = np.where(df["neighborhood"] == "n1", 400.0, 20.0)
    df["sale_price"] = slope * df["bldg_area_finished_sqft"] + 1.5 * df["land_area_sqft"] + 10000.0
    df["valid_sale"] = True
    df["vacant_sale"] = False
    df["is_vacant"] = False
    df["valid_for_ratio_study"] = True
    df["sale_date"] = pd.to_datetime("2025-01-01")
    df["sale_age_days"] = 0
    ind_vars = ["bldg_area_finished_sqft", "land_area_sqft"]
    universe = df[["key", "is_vacant", "neighborhood"] + ind_vars].copy()
    extra = pd.DataFrame({
        "key": ["out", "edge"],
        "is_vacant": [False, False],
        "neighborhood": ["n1", "n1"],
        # "out" is inside every sale's range (3,000) but twice n1's largest (1,500)
        "bldg_area_finished_sqft": [3000.0, 1500.0],
        "land_area_sqft": [20000.0, 20000.0],
    })
    universe = pd.concat([universe, extra], ignore_index=True)
    test_keys = [str(i) for i in range(0, n, 7)]
    train_keys = [k for k in keys if k not in test_keys]

    def run(clamp):
        ds = DataSplit("", df, universe, "a", {}, "sale_price", "sale_price",
                       ind_vars, ["neighborhood"], {}, test_keys, train_keys)
        return _by_key(run_multi_mra(ds, str(tmp_path), ["neighborhood"], optimize_vars=False,
                                     intercept=True, log=True, clamp=clamp))

    off, on = run(False), run(True)
    assert on["out"] == on["edge"]  # capped at n1's own largest sale
    assert off["out"] > 2 * on["out"]
    for k in keys:
        assert np.isclose(on[k], off[k])


def test_predictions_stay_inside_the_sale_prices_it_was_fit_on(tmp_path):
    """Capping each variable can't stop an unusual mix of in-range values: here no sale has both a big
    building and a big lot, so a parcel with both comes out at about 5 times every sale. With clamp, no
    prediction goes past twice the highest sale price the model was fit on (or below half the lowest)."""
    from openavmkit.modeling import _with_clamp_column

    n = 20
    keys = [str(i) for i in range(n)]
    area = np.array([1000, 1500, 2000, 2500, 3000] * 4, float)
    df = pd.DataFrame({
        "key": keys,
        "key_sale": keys,
        "bldg_area_finished_sqft": area,
        "land_area_sqft": 60000.0 - 18 * area,  # the bigger the building, the smaller the lot
        "neighborhood": ["n1", "n2"] * 10,
        "model_group": ["a"] * n,
    })
    noise = np.random.default_rng(0).normal(0, 0.01, n)
    df["sale_price"] = np.exp(11 + 0.0008 * df["bldg_area_finished_sqft"] + 0.00005 * df["land_area_sqft"] + noise)
    for c, val in {"valid_sale": True, "vacant_sale": False, "is_vacant": False, "valid_for_ratio_study": True,
                   "sale_age_days": 0}.items():
        df[c] = val
    df["sale_date"] = pd.to_datetime("2025-01-01")
    ind_vars = ["bldg_area_finished_sqft", "land_area_sqft"]
    universe = pd.concat([
        df[["key", "is_vacant", "neighborhood"] + ind_vars],
        pd.DataFrame({"key": ["both"], "is_vacant": [False], "neighborhood": ["n1"],
                      "bldg_area_finished_sqft": [3000.0], "land_area_sqft": [42000.0]}),
    ], ignore_index=True)
    test_keys, train_keys = keys[:4], keys[4:]
    ceiling = 2 * df.loc[df.key.isin(train_keys), "sale_price"].max()

    def ds():
        return DataSplit("", df, universe, "a", {}, "sale_price", "sale_price",
                         ind_vars, ["neighborhood"], {}, test_keys, train_keys)

    for run in (lambda c: run_mra(ds(), intercept=True, log=True, clamp=c),
                lambda c: run_multi_mra(ds(), str(tmp_path), ["neighborhood"], optimize_vars=False,
                                        intercept=True, log=True, clamp=c)):
        off, on = _by_key(run(False)), _by_key(run(True))
        assert off["both"] > 1.5 * ceiling
        assert np.isclose(on["both"], ceiling)
        for k in keys:  # every sale's parcel: inside the range, unchanged
            assert np.isclose(on[k], off[k])

    # The contributions file says what the cap took off, so it still adds up.
    c = pd.DataFrame({"intercept": [10.0, 10.0], "x": [1.0, 5.0]})
    c["contribution_sum"] = c.sum(axis=1)
    c = _with_clamp_column(c, (9.0, 12.0))
    assert c["clamp"].tolist() == [0.0, -3.0] and c["contribution_sum"].tolist() == [11.0, 12.0]

"""`clamp`: a model can be kept inside the data it was fit on, whatever its engine.

With `"clamp": true` on a model's entry, each variable is capped at the range seen in training
before predicting, and each prediction is kept between half the lowest and twice the highest sale
price the model was fit on. MRA and Multi-MRA, which extrapolate worst, add their own steps on top.

A parcel far outside every sale (a building 70 times bigger than any that sold, or a land
area typed in the wrong unit) was valued by extending the fitted line past its data. In a log
model that grows exponentially: values around $10^15 to $10^18 on real county data, which the
median ensemble shipped whenever MRA and Multi-MRA both blew up.
"""
import numpy as np
import pandas as pd

from openavmkit.modeling import DataSplit, SingleModelResults, run_mra, run_multi_mra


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


def test_multi_mra_caps_each_location_near_its_own_sales(tmp_path):
    """A location's regression is only good in and around that location's sales (it gets room for one more
    width of their range at each end): a parcel inside the range of all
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
        "key": ["out", "edge", "near"],
        "is_vacant": [False, False, False],
        "neighborhood": ["n1", "n1", "n1"],
        # n1's sales run from 1,000 to 1,500, so its line is used up to 2,000. "out" is past that, though
        # inside the range of all the sales (3,000)
        "bldg_area_finished_sqft": [3000.0, 2000.0, 1900.0],
        "land_area_sqft": [20000.0, 20000.0, 20000.0],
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
    assert np.isclose(on["out"], on["edge"])
    assert off["out"] > 1.5 * on["out"]
    assert np.isclose(on["near"], off["near"])  # past n1's sales, but not by much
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


def _univ_by_key(ds, X):
    return X.set_axis(ds.df_universe["key"].to_numpy(), axis=0)


def test_split_caps_each_variable_at_the_training_range_for_any_model():
    """The variable caps are applied when the data is split, which every engine does, so they hold for
    any model that predicts from the variable tables, not only the linear ones."""
    off = _split()
    on = _split()
    on.clamp = True
    on.split()

    x_off, x_on = _univ_by_key(off, off.X_univ), _univ_by_key(on, on.X_univ)
    assert x_off.loc["big", "bldg_area_finished_sqft"] == 210000.0
    assert x_on.loc["big", "bldg_area_finished_sqft"] == 3000.0  # the largest size it was fit on
    assert x_on.loc["big", "land_area_sqft"] == 30000.0  # already inside the range: unchanged
    pd.testing.assert_frame_equal(on.X_train, off.X_train)  # what it's fit on doesn't change

    # An engine copies and re-splits its data: the setting goes with it.
    again = on.copy()
    again.split()
    assert _univ_by_key(again, again.X_univ).loc["big", "bldg_area_finished_sqft"] == 3000.0


def test_split_leaves_yes_no_variables_alone():
    """A 0/1 variable can't be extrapolated, and capping one that is always 0 in training would quietly
    turn a category the model never saw into the one it did."""
    ds = _split()
    ds.df_sales["flag"] = 0.0
    ds.df_universe["flag"] = 0.0
    ds.df_universe.loc[ds.df_universe["key"] == "big", "flag"] = 1.0
    ds.ind_vars = ds.ind_vars + ["flag"]
    ds.clamp = True
    ds.split()
    assert _univ_by_key(ds, ds.X_univ).loc["big", "flag"] == 1.0


def test_any_models_values_stay_inside_the_sale_prices_it_was_fit_on():
    """However a model got its values (a tree model below zero, any model far past its sales), with
    clamp they're kept between half the lowest and twice the highest sale price it was fit on."""
    def results(clamp):
        ds = _split()
        ds.clamp = clamp
        ds.split()
        lo, hi = float(ds.y_train.min()), float(ds.y_train.max())
        mid = (lo + hi) / 2
        keys = ds.df_universe["key"].to_numpy()
        y_univ = np.where(keys == "big", 1e18, np.where(keys == "edge", -5.0, mid))
        res = SingleModelResults(ds, "prediction", "he_id", "any", "any", None,
                                 np.full(len(ds.df_test), mid), np.full(len(ds.df_sales), mid), y_univ)
        return _by_key(res), lo, hi, mid

    off, *_ = results(False)
    on, lo, hi, mid = results(True)
    assert off["big"] == 1e18 and off["edge"] == -5.0
    assert on["big"] == 2 * hi and on["edge"] == lo / 2
    assert all(on[k] == mid for k in map(str, range(20)))


def test_run_one_model_reads_clamp_for_any_engine(tmp_path):
    """The setting is read from any model's entry. MRA is capped; LightGBM, which can't go past its
    sales anyway, comes out the same. Afterwards the split no longer carries it, so later steps that
    copy it for other predictions (land values, ensembles) aren't capped at the sale prices."""
    from openavmkit.model_runner import run_one_model

    base = _split()
    ind_vars = ["bldg_area_finished_sqft", "land_area_sqft", "location_A"]

    def run(engine, clamp):
        entries = {"default": {"ind_vars": ind_vars},
                   engine: {"model": engine, "clamp": clamp, "log": engine == "mra", "n_trials": 2}}
        r = run_one_model(base.df_sales.copy(), base.df_universe.copy(), False, "a", engine, entries, {},
                          "sale_price", "sale_price", None, ["neighborhood"], str(tmp_path), False, False,
                          False, test_keys=list(base.test_keys), train_keys=list(base.train_keys))
        assert r.ds.clamp is False
        return _by_key(r)

    ceiling = 2 * base.y_train.max()
    off, on = run("mra", False), run("mra", True)
    assert off["big"] > 1e15
    assert on["big"] <= ceiling * (1 + 1e-9)

    off, on = run("lightgbm", False), run("lightgbm", True)
    assert all(np.isclose(on[k], off[k]) for k in off)


def _run_one(entries, name, tmp_path, df_sales=None, df_universe=None, save_results=False, settings=None):
    from openavmkit.model_runner import run_one_model

    base = _split()
    return run_one_model(
        base.df_sales.copy() if df_sales is None else df_sales,
        base.df_universe.copy() if df_universe is None else df_universe,
        False, "a", name, entries, settings or {}, "sale_price", "sale_price", None, ["neighborhood"],
        str(tmp_path), False, False, save_results,
        test_keys=list(base.test_keys), train_keys=list(base.train_keys))


_IND_VARS = ["bldg_area_finished_sqft", "land_area_sqft", "location_A"]


def test_clamp_in_the_default_entry_reaches_models_that_do_not_set_it(tmp_path):
    ceiling = 2 * _split().y_train.max() * (1 + 1e-9)
    default = {"ind_vars": _IND_VARS, "clamp": True}
    inherits = _by_key(_run_one({"default": default, "mra": {"log": True}}, "mra", tmp_path))
    assert inherits["big"] <= ceiling
    # an entry's own setting wins
    opts_out = _by_key(_run_one({"default": default, "mra": {"log": True, "clamp": False}}, "mra", tmp_path))
    assert opts_out["big"] > 1e15


def test_reported_values_are_never_clamped(tmp_path):
    """The assessor's values are compared with the models', so they have to stay the roll's: capping them
    made a $9,000,000 parcel $145,000."""
    base = _split()
    sales, univ = base.df_sales.copy(), base.df_universe.copy()
    sales["assr_market_value"] = sales["sale_price"]
    univ["assr_market_value"] = 9_000_000.0
    on = {"clamp": True}
    for name, entries in {
        "assessor": {"default": {"ind_vars": _IND_VARS, **on}},
        "roll": {"default": {"ind_vars": _IND_VARS},
                 "roll": {"model": "pass_through", "field": "assr_market_value", **on}},
    }.items():
        r = _run_one(entries, name, tmp_path, sales.copy(), univ.copy())
        assert np.allclose(np.asarray(r.pred_univ, dtype=float), 9_000_000.0)
        assert "clamped_value" not in r.df_universe


def _clamped(res):
    return res.df_universe.set_index("key")[["clamped_variables", "clamped_value"]]


def test_capped_parcels_are_marked(tmp_path):
    entries = {"default": {"ind_vars": _IND_VARS}}
    for engine in ("mra", "multi_mra", "lightgbm"):
        entries[engine] = {"clamp": True, "n_trials": 2, "locations": ["neighborhood"], "optimize_vars": False}
        marks = _clamped(_run_one(entries, engine, tmp_path))
        assert marks.loc["big", "clamped_variables"] == "bldg_area_finished_sqft", engine
        assert marks.loc["edge", "clamped_variables"] == "" and not marks.loc["edge", "clamped_value"], engine
        assert marks["clamped_variables"].ne("").sum() == 1, engine

    entries["mra"] = {}
    assert "clamped_variables" not in _run_one(entries, "mra", tmp_path).df_universe


def test_a_capped_value_is_marked():
    """Both ways: capped by the results (any engine), and by MRA itself before that."""
    from openavmkit.modeling import _cap_prediction

    ds = _split()
    ds.clamp = True
    ds.split()
    n = len(ds.df_universe)
    pred = np.full(n, float(ds.y_train.median()))
    pred[-1], pred[0] = 1e18, -5.0
    res = SingleModelResults(
        ds, "prediction", "he_id", "fake", "fake", None,
        np.full(len(ds.df_test), 1e5), np.full(len(ds.df_sales), 1e5), pred)
    marks = res.df_universe["clamped_value"].to_numpy()
    assert marks[-1] and marks[0] and marks.sum() == 2

    ds.split()
    assert ds.clamped.get("universe", {}).keys() == {"bldg_area_finished_sqft"}  # a new split starts afresh
    _cap_prediction(np.array([1.0] * (n - 1) + [99.0]), (0.5, 2.0), ds, "universe")
    _cap_prediction(np.ones(n), (0.5, 2.0), ds, "universe")
    assert ds.clamped["universe"]["(value)"].tolist() == [False] * (n - 1) + [True]


def test_multi_mra_marks_a_parcel_capped_at_its_location(tmp_path):
    """Inside the range of all the sales, outside its own location's."""
    ds = _split()
    for df in (ds.df_sales, ds.df_universe):
        big = df["neighborhood"].eq("n2")
        df.loc[big, "bldg_area_finished_sqft"] = df.loc[big, "bldg_area_finished_sqft"] + 5000.0
    ds.df_universe.loc[ds.df_universe["key"].eq("edge"), "bldg_area_finished_sqft"] = 7000.0
    ds.split()
    res = run_multi_mra(ds, str(tmp_path), ["neighborhood"], optimize_vars=False, clamp=True, min_sample_size=5)
    assert _clamped(res).loc["edge", "clamped_variables"] == "bldg_area_finished_sqft"


def test_written_predictions_say_what_was_capped(tmp_path, capsys):
    from openavmkit.model_runner import _assemble_model_results, _print_clamped

    r = _run_one({"default": {"ind_vars": _IND_VARS}, "mra": {"clamp": True}}, "mra", tmp_path)
    for df in (r.df_sales, r.df_test):
        df["sale_price_time_adj"] = df["sale_price"]
    r.df_universe["sale_price_time_adj"] = np.nan
    dfs = _assemble_model_results(r, {})
    for name in ("universe", "sales", "test"):
        assert {"clamped_variables", "clamped_value"} <= set(dfs[name].columns)
    _print_clamped(r)
    assert "1 of 22 parcels capped in mra (1 on a variable" in capsys.readouterr().out

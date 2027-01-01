"""What ``clamp`` does to the odd parcels a real roll has, against their true values.

A made-up county where every parcel's true value is known. Some parcels have a wrong record (the truth is an
ordinary house); others are real but unlike any sale. ``clamp`` should rescue the first kind and not ruin the
second. Where it does harm, the test says so: those are the trade-offs behind its defaults, and the guidance in
docs/docs/advanced_settings.md.

"Off by" is how many times too high or too low a value is: 1.25 is 25% too high, or as much too low."""

import functools
import tempfile

import numpy as np
import pandas as pd
import pytest

from openavmkit.model_runner import run_one_model

IND_VARS = ["bldg_area_finished_sqft", "land_area_sqft", "quality", "age"]
HOODS = {"oak": 1.0, "elm": 0.8, "hill": 1.6, "small": 0.7, "condo": 0.9}


def _true_value(d):
    """Land is worth less per square foot the more of it there is; buildings very nearly in proportion."""
    bldg = 190 * d["bldg_area_finished_sqft"] ** 0.97 * (1 + 0.12 * (d["quality"] - 3)) * np.exp(-0.006 * d["age"])
    return (bldg + 900 * d["land_area_sqft"] ** 0.45) * d["neighborhood"].map(HOODS)


def _homes(rng, n, hood=None, **fields):
    d = pd.DataFrame({
        "neighborhood": rng.choice(["oak", "elm", "hill"], n) if hood is None else hood,
        "bldg_area_finished_sqft": np.exp(rng.normal(7.5, 0.33, n)).clip(700, 5500),
        "land_area_sqft": np.exp(rng.normal(9.1, 0.45, n)).clip(2500, 45000),
        "quality": rng.choice([1.0, 2.0, 3.0, 4.0, 5.0], n, p=[0.05, 0.2, 0.5, 0.2, 0.05]),
        "age": rng.uniform(1, 110, n),
    })
    return d.assign(**fields)


def _county(seed):
    rng = np.random.default_rng(seed)
    k = 10
    sold = pd.concat([
        _homes(rng, 340),
        _homes(rng, 40, "small", bldg_area_finished_sqft=rng.uniform(750, 1400, 40)),
        _homes(rng, 40, "condo", bldg_area_finished_sqft=rng.uniform(800, 1500, 40),
               land_area_sqft=rng.uniform(1200, 1500, 40), age=rng.uniform(5, 25, 40)),
    ]).sample(frac=1, random_state=seed)
    biggest = sold["bldg_area_finished_sqft"].max()
    groups = {"sold": sold, "ordinary": _homes(rng, 300)}
    # wrong records: valued from the record, judged against the true house
    wrong = {"typo: land x100": ("land_area_sqft", lambda v: v * 100),
             "typo: building x10": ("bldg_area_finished_sqft", lambda v: v * 10),
             "typo: year built 0": ("age", lambda v: 2026.0)}
    for what in wrong:
        groups[what] = _homes(rng, k, "oak")
    # real parcels
    groups["real: house 1.3x the biggest sale"] = _homes(rng, k, "oak", bldg_area_finished_sqft=biggest * 1.3)
    groups["real: house 2.5x the biggest sale"] = _homes(rng, k, "oak", bldg_area_finished_sqft=biggest * 2.5)
    groups["real: campus, 20x the biggest sale"] = _homes(rng, k, "oak", bldg_area_finished_sqft=biggest * 20)
    groups["real: ordinary house among small ones"] = _homes(
        rng, k, "small", bldg_area_finished_sqft=rng.uniform(1900, 2400, k))
    groups["real: condo with a big land share"] = _homes(
        rng, k, "condo", bldg_area_finished_sqft=rng.uniform(800, 1500, k),
        land_area_sqft=rng.uniform(5000, 20000, k), age=rng.uniform(5, 25, k))

    frames = []
    for what, d in groups.items():
        d = d.assign(what=what, true=_true_value(d))
        if what in wrong:
            field, mistake = wrong[what]
            d[field] = mistake(d[field])
        frames.append(d)
    univ = pd.concat(frames, ignore_index=True)
    univ["key"] = [str(i) for i in range(len(univ))]
    univ["model_group"], univ["is_vacant"] = "a", False
    sales = univ.iloc[:len(sold)].copy()
    sales["key_sale"] = sales["key"]
    sales["sale_price"] = sales["true"] * np.exp(rng.normal(0, 0.1, len(sales)))
    sales["valid_sale"], sales["vacant_sale"], sales["valid_for_ratio_study"] = True, False, True
    sales["sale_date"], sales["sale_age_days"] = pd.Timestamp("2025-01-01"), 0
    return sales, univ


@functools.lru_cache(maxsize=None)
def _values(engine, log=False, clamp=None):
    """Every parcel's value in three counties. ``clamp`` None leaves it out of the settings."""
    entry = {"model": engine, "log": log, "n_trials": 2, "locations": ["neighborhood"]}
    if clamp is not None:
        entry["clamp"] = clamp
    ind_vars = IND_VARS + ([] if engine == "multi_mra" else ["neighborhood"])
    out = []
    for seed in range(3):
        sales, univ = _county(seed)
        keys = list(sales["key_sale"])
        with tempfile.TemporaryDirectory() as path:
            r = run_one_model(
                sales, univ, False, "a", "m", {"default": {"ind_vars": ind_vars}, "m": entry}, {}, "sale_price",
                "sale_price", None, ["neighborhood"], path, False, False, False,
                test_keys=keys[:50], train_keys=keys[50:])
        out.append(r.df_universe)
    return pd.concat(out, ignore_index=True)


def _off_by(df, what):
    """How far off a kind of parcel typically is (the median), as a factor."""
    d = df[df["what"].eq(what)]
    return float(np.exp(np.abs(np.log((d["prediction"] / d["true"]).clip(lower=1e-3))).median()))


def _ratio(df, what):
    d = df[df["what"].eq(what)]
    return float((d["prediction"] / d["true"]).median())


TYPOS = ["typo: land x100", "typo: building x10", "typo: year built 0"]
LOG_MODELS = [("mra", True), ("multi_mra", True)]
LINEAR_MODELS = [("mra", False), ("multi_mra", False)]


@pytest.mark.parametrize("engine, log", LOG_MODELS + LINEAR_MODELS)
@pytest.mark.parametrize("what", TYPOS)
def test_a_wrong_record_no_longer_gives_an_absurd_value(engine, log, what):
    off, on = _off_by(_values(engine, log, False), what), _off_by(_values(engine, log, True), what)
    assert off > 5
    assert on < 3.5


@pytest.mark.parametrize("engine, log", LOG_MODELS + LINEAR_MODELS)
def test_ordinary_parcels_keep_their_values(engine, log):
    off, on = _values(engine, log, False), _values(engine, log, True)
    both = off["what"].eq("ordinary")
    change = (on["prediction"] / off["prediction"] - 1).abs()[both]
    assert change.median() < 1e-9 and (change > 0.01).mean() < 0.1
    assert _off_by(on, "ordinary") <= _off_by(off, "ordinary") + 0.01


@pytest.mark.parametrize("engine, log", LOG_MODELS)
def test_a_log_model_values_real_big_houses_better_with_it(engine, log):
    """Why it's on by default for them: even 1.3x the biggest sale, a log model is already far too high."""
    off, on = _values(engine, log, False), _values(engine, log, True)
    for what in ("real: house 1.3x the biggest sale", "real: house 2.5x the biggest sale"):
        assert _ratio(off, what) > 1.3
        assert _off_by(on, what) < _off_by(off, what)


@pytest.mark.parametrize("engine, log", LINEAR_MODELS)
def test_a_linear_model_values_real_big_houses_worse_with_it(engine, log):
    """Why it's off by default for them: a straight line is a fair guide to a big house, where value goes with size."""
    off, on = _values(engine, log, False), _values(engine, log, True)
    assert _off_by(off, "real: house 2.5x the biggest sale") < 1.3
    assert _ratio(on, "real: house 2.5x the biggest sale") < 0.6


@pytest.mark.parametrize("engine, log", LOG_MODELS + LINEAR_MODELS)
def test_a_campus_is_capped_far_too_low_and_marked(engine, log):
    """Nothing here can value it from house sales, so it has to be easy to find."""
    on = _values(engine, log, True)
    campus = on[on["what"].eq("real: campus, 20x the biggest sale")]
    assert _ratio(on, "real: campus, 20x the biggest sale") < 0.2
    assert campus["clamped_variables"].str.contains("bldg_area_finished_sqft").all()


@pytest.mark.parametrize("log", [True, False])
def test_an_ordinary_house_among_small_ones_is_not_cut_down(log):
    """Capped at exactly its location's sales, it was about 30% low."""
    on = _values("multi_mra", log, True)
    assert _ratio(on, "real: ordinary house among small ones") > 0.85
    assert _off_by(on, "real: ordinary house among small ones") < 1.25


@pytest.mark.parametrize("log", [True, False])
def test_a_location_s_steep_line_does_not_run_away(log):
    """Every condo sold has about the same share of the land, so the slope on it is noise."""
    off, on = _values("multi_mra", log, False), _values("multi_mra", log, True)
    assert _off_by(off, "real: condo with a big land share") > 2
    assert _off_by(on, "real: condo with a big land share") < 1.6


def test_lightgbm_is_the_same_either_way():
    """It can't go past its sales, so big houses are as low with it or without."""
    off, on = _values("lightgbm", False, False), _values("lightgbm", False, True)
    assert np.allclose(on["prediction"], off["prediction"])
    assert _ratio(off, "real: house 2.5x the biggest sale") < 0.6


@pytest.mark.parametrize("engine, log, default", [
    ("mra", True, True), ("multi_mra", True, True), ("mra", False, False), ("multi_mra", False, False),
    ("lightgbm", False, False), ("lightgbm", True, False),  # lightgbm doesn't read `log`
])
def test_it_is_on_by_default_for_log_models_only(engine, log, default):
    unset = _values(engine, log)
    assert ("clamped_value" in unset) == default
    assert np.allclose(unset["prediction"], _values(engine, log, default)["prediction"])

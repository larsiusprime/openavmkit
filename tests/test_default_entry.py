"""A model's entry takes every setting it omits from the "default" entry (docs/models_reference.md § 1.3)."""

import numpy as np
import pandas as pd
import pytest

import openavmkit.model_runner as mr

IND_VARS = ["bldg_area_finished_sqft", "land_area_sqft"]


class _Ran(Exception):
    """Stops the run once the engine has been called."""


@pytest.fixture
def run(monkeypatch, tmp_path):
    """Run one model up to its engine, and return the arguments and split the engine got."""

    def _run(name, entries, engine):
        got = {}

        def fake(ds, *args, **kwargs):
            got.update(kwargs, ds=ds, args=args)
            raise _Ran

        monkeypatch.setattr(mr, f"run_{engine}", fake)
        n = 20
        keys = [str(i) for i in range(n)]
        df = pd.DataFrame({
            "key": keys,
            "key_sale": keys,
            "bldg_area_finished_sqft": np.linspace(1000, 3000, n),
            "land_area_sqft": np.linspace(5000, 9000, n)[::-1],
            "neighborhood": ["n1", "n2"] * 10,
            "ward": ["w1", "w2"] * 10,
            "model_group": "a",
            "sale_price": np.linspace(1e5, 3e5, n),
            "valid_sale": True,
            "vacant_sale": False,
            "is_vacant": False,
            "valid_for_ratio_study": True,
            "sale_date": pd.Timestamp("2025-01-01"),
            "sale_age_days": 0,
        })
        with pytest.raises(_Ran):
            mr.run_one_model(
                df, df.copy(), False, "a", name, entries, {}, "sale_price", "sale_price", None, ["neighborhood"],
                str(tmp_path), False, False, False, test_keys=keys[:4], train_keys=keys[4:],
            )
        return got

    return _run


def test_trials_come_from_the_default_entry(run):
    default = {"n_trials": 7, "ind_vars": IND_VARS}
    assert run("lightgbm", {"default": default, "lightgbm": {}}, "lightgbm")["n_trials"] == 7
    assert run("lightgbm", {"default": default, "lightgbm": {"n_trials": 9}}, "lightgbm")["n_trials"] == 9
    assert run("lightgbm", {"default": {"ind_vars": IND_VARS}, "lightgbm": {}}, "lightgbm")["n_trials"] == 50
    # with no entry of its own, a model already used the default's
    assert run("lightgbm", {"default": default}, "lightgbm")["n_trials"] == 7


def test_every_other_setting_does_too(run):
    default = {"ind_vars": IND_VARS, "log": True, "intercept": False, "optimize_vars": True, "locations": ["ward"],
               "interactions": {"fields": {"neighborhood": "land_area_sqft"}}}
    got = run("multi_mra", {"default": default, "multi_mra": {}}, "multi_mra")
    assert got["log"] is True and got["intercept"] is False and got["optimize_vars"] is True
    assert got["args"][1] == ["ward"]
    assert got["ds"].interactions == {"neighborhood": "land_area_sqft"}
    # the model's own setting wins, false included
    got = run("multi_mra", {"default": default, "multi_mra": {"log": False, "locations": ["neighborhood"]}}, "multi_mra")
    assert got["log"] is False and got["args"][1] == ["neighborhood"]


def test_an_engine_is_never_taken_from_the_default_entry(run):
    """An entry with no "model" is named after its engine, whatever the default's is."""
    default = {"model": "mra", "n_trials": 7, "ind_vars": IND_VARS}
    assert run("lightgbm", {"default": default, "lightgbm": {}}, "lightgbm")["n_trials"] == 7

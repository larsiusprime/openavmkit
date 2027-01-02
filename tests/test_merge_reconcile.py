"""data.process.reconcile applies to the universe merge and the sales merge alike, so a rule meant for one of them
has to sit out the other."""

import numpy as np
import pandas as pd
import pytest

from openavmkit.data import _merge_dict_of_dfs


def _frames():
    return {
        "master": pd.DataFrame({"key": ["a", "b", "c"], "bldg_year_built": [1950.0, np.nan, np.nan]}),
        "resi": pd.DataFrame({"key": ["a", "b"], "bldg_year_built": [1999.0, 1975.0]}),
        "sales": pd.DataFrame({"key": ["a"], "key_sale": ["a-1"], "sale_price": [100000.0]}),
    }


def _settings(rule):
    return {"data": {"process": {"reconcile": rule}}}


RULE = _settings({"bldg_year_built": ["resi"]})


def test_reconcile_fills_the_first_source_from_the_second():
    out = _merge_dict_of_dfs(_frames(), ["master", "resi"], RULE, required_key="key").set_index("key")
    assert out["bldg_year_built"]["a"] == 1950.0  # the first source's own value is kept
    assert out["bldg_year_built"]["b"] == 1975.0
    assert np.isnan(out["bldg_year_built"]["c"])
    assert "bldg_year_built_resi" not in out


def test_a_universe_rule_leaves_a_sales_merge_without_the_field_alone():
    out = _merge_dict_of_dfs(_frames(), ["sales"], RULE, required_key="key_sale")
    assert out["sale_price"].tolist() == [100000.0]
    assert "bldg_year_built" not in out


def test_a_universe_rule_leaves_a_sales_merge_without_the_source_alone():
    # The sales have the field (the building as sold), but not the source the rule names
    frames = _frames()
    frames["sales"]["bldg_year_built"] = [1948.0]
    out = _merge_dict_of_dfs(frames, ["sales"], RULE, required_key="key_sale")
    assert out["bldg_year_built"].tolist() == [1948.0]


def test_a_rule_can_name_the_first_source():
    # It keeps the field's own name, so there's no second column for it to fill from
    rule = _settings({"bldg_year_built": ["master", "resi"]})
    out = _merge_dict_of_dfs(_frames(), ["master", "resi"], rule, required_key="key").set_index("key")
    assert out["bldg_year_built"]["b"] == 1975.0


def test_a_field_no_dataframe_has_is_still_an_error():
    with pytest.raises(ValueError, match="bldg_year_bilt"):
        _merge_dict_of_dfs(_frames(), ["sales"], _settings({"bldg_year_bilt": ["resi"]}), required_key="key_sale")


def test_a_source_that_was_never_loaded_is_an_error_that_names_it():
    with pytest.raises(ValueError, match="rezi"):
        _merge_dict_of_dfs(_frames(), ["master", "resi"], _settings({"bldg_year_built": ["rezi"]}), required_key="key")

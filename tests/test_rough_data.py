"""Rough data and settings that used to stop a run with an error that didn't explain itself."""

import numpy as np
import pandas as pd
import pytest

from openavmkit.data import enrich_time, process_data
from openavmkit.utilities.format import dig2_fancy_format, fancy_format
from openavmkit.utilities.stats import _fancy_format

SETTINGS = {"modeling": {"metadata": {"valuation_date": "2026-01-01"}}}


def test_sale_age_of_a_sale_from_the_1700s():
    # 2026 minus 1700 is more nanoseconds than an int64 holds
    df = pd.DataFrame({"sale_date": ["1700-01-01", "2025-12-31", "2026-01-02", None]})
    out = enrich_time(df, {"sale_date": "%Y-%m-%d"}, SETTINGS)
    assert out["sale_age_days"].tolist()[:3] == [119069, 1, -1]
    assert pd.isna(out["sale_age_days"][3])
    assert out["sale_age_days"].dtype == "Int64"


@pytest.mark.parametrize("empty", ["universe", "sales"])
def test_an_empty_merge_list_is_named_in_the_error(empty):
    merge = {"universe": ["parcels"], "sales": ["sales"]}
    merge[empty] = []
    frames = {
        "parcels": pd.DataFrame({"key": ["a"]}),
        "sales": pd.DataFrame({"key": ["a"], "key_sale": ["a-1"], "valid_sale": [True], "vacant_sale": [False]}),
    }
    with pytest.raises(ValueError, match=f"data.process.merge.{empty}"):
        process_data(frames, {"data": {"process": {"merge": merge}}})


@pytest.mark.parametrize("fmt", [fancy_format, dig2_fancy_format, _fancy_format])
def test_infinity_prints_on_a_windows_console(fmt):
    # An older Windows console's encoding has no infinity sign, so printing one raised UnicodeEncodeError
    assert fmt(np.inf).encode("cp1252") == b"inf"
    assert fmt(-np.inf).encode("cp1252") == b"-inf"

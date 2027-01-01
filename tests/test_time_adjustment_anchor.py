"""Time adjustment brings sale prices to the valuation date (modeling.metadata.valuation_date): a sale on that day
is left as it is, earlier sales are brought forward, later sales are brought back. With no valuation date set,
it's January 1 of this year, as in the rest of OpenAVMKit."""

import numpy as np
import pandas as pd

from openavmkit.time_adjustment import apply_time_adjustment
from openavmkit.utilities.settings import get_valuation_date


def _write(tmp_path, text):
    path = tmp_path / "ta.csv"
    path.write_text(text, encoding="utf-8")
    return str(path)


def _settings(path=None, valuation_date=None):
    s = {"modeling": {"model_groups": {"a": {}}}}
    if valuation_date is not None:
        s["modeling"]["metadata"] = {"valuation_date": valuation_date}
    if path is not None:
        s["data"] = {"process": {"time_adjustment": {"from_file": {"a": path}}}}
    return s


def _sales(days):
    days = pd.to_datetime(days)
    return pd.DataFrame(
        {
            "key_sale": [f"s{i}" for i in range(len(days))],
            "model_group": "a",
            "sale_date": days,
            "sale_price": 100_000.0,
        }
    )


# A price index rising 10% a year from 2022-01-01 to 2024-01-01: 100, 110, 120.
INDEX = "period,index\n2022,100\n2023,110\n2024,120\n"


def _factors(out):
    return (out.set_index("key_sale")["sale_price_time_adj"] / 100_000).to_dict()


def test_prices_are_brought_to_the_valuation_date(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    settings = _settings(_write(tmp_path, INDEX), valuation_date="2023-01-01")
    f = _factors(apply_time_adjustment(_sales(["2022-01-01", "2023-01-01", "2024-01-01"]), settings))
    assert np.isclose(f["s0"], 110 / 100)  # brought forward to the valuation date
    assert np.isclose(f["s1"], 1.0)  # sold on the valuation date: unchanged
    assert np.isclose(f["s2"], 110 / 120)  # sold after it: brought back


def test_the_written_schedule_is_based_at_the_valuation_date(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    settings = _settings(_write(tmp_path, INDEX), valuation_date="2023-01-01")
    apply_time_adjustment(_sales(["2022-06-01", "2023-06-01"]), settings)
    sched = pd.read_csv(tmp_path / "out" / "time_adjustment" / "a" / "time_adjustment_schedule.csv")
    on_the_day = sched.set_index("period").loc["2023-01-01"]
    assert np.isclose(on_the_day["correction_factor"], 1.0) and np.isclose(on_the_day["end_indexed"], 1.0)


def test_a_valuation_date_past_the_last_sale_is_held_flat(tmp_path, monkeypatch):
    # No trend is carried past what the index says: the last day's level stands for the valuation date.
    monkeypatch.chdir(tmp_path)
    settings = _settings(_write(tmp_path, INDEX), valuation_date="2025-06-30")
    f = _factors(apply_time_adjustment(_sales(["2022-01-01", "2024-01-01"]), settings))
    assert np.isclose(f["s0"], 120 / 100) and np.isclose(f["s1"], 1.0)


def test_a_valuation_date_before_the_first_sale_is_held_flat(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    settings = _settings(_write(tmp_path, INDEX), valuation_date="2020-01-01")
    f = _factors(apply_time_adjustment(_sales(["2022-01-01", "2024-01-01"]), settings))
    assert np.isclose(f["s0"], 1.0) and np.isclose(f["s1"], 100 / 120)


def test_without_a_valuation_date_it_is_january_1_of_this_year(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    year = get_valuation_date({}).year
    index = f"period,index\n{year - 1},100\n{year},110\n{year + 1},120\n"
    f = _factors(
        apply_time_adjustment(
            _sales([f"{year - 1}-01-01", f"{year}-01-01", f"{year + 1}-01-01"]), _settings(_write(tmp_path, index))
        )
    )
    assert np.isclose(f["s0"], 110 / 100) and np.isclose(f["s1"], 1.0) and np.isclose(f["s2"], 110 / 120)


def test_without_a_valuation_date_older_sales_go_to_the_last_day(tmp_path, monkeypatch):
    # They all sold before January 1 of this year, so the last day's level stands for it.
    monkeypatch.chdir(tmp_path)
    settings = _settings(_write(tmp_path, INDEX))
    f = _factors(apply_time_adjustment(_sales(["2022-01-01", "2024-01-01"]), settings))
    assert np.isclose(f["s0"], 120 / 100) and np.isclose(f["s1"], 1.0)


def _rising_sales(n=36):
    # Monthly sales from 2023-01-15, each 2% dearer per square foot than the last.
    rows = []
    for i in range(n):
        d = pd.Timestamp("2023-01-15") + pd.DateOffset(months=i)
        q = (d.month - 1) // 3 + 1
        rows.append(
            {
                "key_sale": f"s{i}",
                "model_group": "a",
                "sale_date": d,
                "sale_year": d.year,
                "sale_month": d.month,
                "sale_year_month": f"{d.year:04d}-{d.month:02d}",
                "sale_quarter": q,
                "sale_year_quarter": f"{d.year:04d}Q{q}",
                "sale_price": 100_000.0 * 1.02**i,
                "bldg_area_finished_sqft": 1500.0,
                "land_area_sqft": 5000.0,
                "vacant_sale": False,
                "valid_sale": True,
            }
        )
    return pd.DataFrame(rows)


def test_an_index_worked_out_from_the_sales_is_based_at_the_valuation_date(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    df = _rising_sales()
    settings = _settings(valuation_date="2024-07-01")
    out = apply_time_adjustment(df, settings, period="Q").set_index("key_sale")
    factor = out["sale_price_time_adj"] / out["sale_price"]
    sold = out["sale_date"].astype(str)
    # Sales before the valuation date are brought forward, sales after it brought back.
    assert (factor[sold < "2024-07-01"] > 1).all()
    assert (factor[sold > "2024-07-01"] < 1).all()
    sched = pd.read_csv(tmp_path / "out" / "time_adjustment" / "a" / "time_adjustment_schedule.csv")
    assert np.isclose(sched.set_index("period").loc["2024-07-01", "correction_factor"], 1.0)

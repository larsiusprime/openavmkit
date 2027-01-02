"""What a run does when the Census data can't be had (data.process.enrich.census)."""
import geopandas as gpd
import pandas as pd
import pytest
import requests
from shapely.geometry import box

import openavmkit.utilities.census as census
from openavmkit.data import SalesUniversePair, _enrich_data
from openavmkit.utilities.census import CensusCredentials, CensusService, CensusUnavailable

KEY = "secret123"
COLUMNS = ["median_income", "median_g_rent", "median_c_rent", "total_population", "census_tract", "census_block_group"]
FIGURES = [{
    "NAME": "bg", "B19013_001E": 50000.0, "B01003_001E": 900.0, "B25064_001E": 1000.0, "B25058_001E": 800.0,
    "state": "37", "county": "081", "tract": "010100", "block group": "1",
}]


def _shapes(**changes):
    properties = {"STATE": "37", "COUNTY": "081", "TRACT": "010100", "BLKGRP": "1", **changes}
    return {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": properties, "geometry": box(-80, 36, -79, 37).__geo_interface__}
    ]}


class _Answer:
    def __init__(self, body, status=200):
        self.body, self.status_code = body, status

    def json(self):
        return self.body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} for url: https://api.census.gov/data?key={KEY}")


@pytest.fixture
def servers(monkeypatch, tmp_path):
    """Stand-ins for the two Census servers. Each takes its answers in turn, and repeats the last; an exception is raised."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CENSUS_API_KEY", KEY)
    state = {"figures": [FIGURES], "shapes": [_Answer(_shapes())], "calls": [], "waits": []}

    def answer(name):
        state["calls"].append(name)
        queue = state[name]
        out = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(out, Exception):
            raise out
        return out

    monkeypatch.setattr("census.core.ACS5Client.state_county_blockgroup", lambda *a, **k: answer("figures"))
    monkeypatch.setattr(census.requests, "get", lambda *a, **k: answer("shapes"))
    monkeypatch.setattr(census.time, "sleep", state["waits"].append)
    return state


def _run(**settings):
    parcels = gpd.GeoDataFrame({"key": ["a", "b"]}, geometry=[box(-79.6, 36.4, -79.599, 36.401), box(-79.5, 36.5, -79.499, 36.501)], crs="EPSG:4326")
    sales = pd.DataFrame({"key": ["a"], "key_sale": ["a1"], "sale_price": [1.0]})
    s_census = {"enabled": True, "fips": "37081", **settings}
    sup = SalesUniversePair(universe=pd.DataFrame({"key": ["a", "b"]}), sales=sales)
    return _enrich_data(sup, {"census": s_census}, {"geo_parcels": parcels}, {"data": {"process": {"enrich": {"census": s_census}}}}).universe


def _down():
    return requests.ConnectionError(f"no route to https://api.census.gov/data?key={KEY}")


def test_the_columns_are_added_and_reused(servers):
    assert set(COLUMNS) <= set(_run().columns)
    servers["figures"] = [_down()]
    # the cached data serves, and a setting that only says what to do on failure doesn't throw it away
    out = _run(optional=True, skip_without_key=True)
    assert out["median_income"].tolist() == [50000.0, 50000.0]
    assert servers["calls"] == ["figures", "shapes"]


@pytest.mark.parametrize("server", ["figures", "shapes"])
def test_a_download_that_fails_once_is_tried_again(servers, server):
    servers[server].insert(0, _down())
    assert _run()["median_income"].notna().all()
    assert servers["waits"] == [10.0]
    assert servers["calls"].count(server) == 2
    assert len(servers["calls"]) == 3  # the other one isn't downloaded again


def test_shapes_server_that_answers_ok_with_an_error_is_tried_again(servers):
    servers["shapes"].insert(0, _Answer({"error": {"code": 500, "message": "busy"}}))
    assert _run()["median_income"].notna().all()


def test_a_run_stops_when_the_servers_stay_down_and_hides_the_key(servers, capsys):
    servers["figures"] = [_down()]
    with pytest.raises(CensusUnavailable, match="after 4 tries") as e:
        _run(skip_without_key=True)  # there is a key, so this one doesn't apply
    assert servers["waits"] == [10.0, 20.0, 40.0]
    assert '"optional": true' in str(e.value) and '"enabled": false' in str(e.value)
    assert KEY not in str(e.value) + str(e.value.__cause__) + capsys.readouterr().out
    assert e.value.__cause__.__suppress_context__  # the original error, key included, stays out of the traceback


def test_an_optional_run_goes_on_and_says_so_at_the_end(servers, capsys):
    servers["shapes"] = [_Answer({}, 503)]
    out = _run(optional=True)
    assert len(out) == 2 and not set(COLUMNS) & set(out.columns)
    printed = capsys.readouterr().out
    assert "no Census data" in printed.splitlines()[-1]
    assert printed.count("no Census data") == 2  # when it happens, and again at the end


def test_a_mistake_isnt_tried_again(servers):
    servers["figures"] = [census.APIKeyError("<html>")]
    with pytest.raises(CensusUnavailable, match="doesn't accept your CENSUS_API_KEY"):
        _run()
    servers["figures"] = [[]]
    with pytest.raises(CensusUnavailable, match="no figures for county 37081"):
        _run()
    servers["figures"] = [FIGURES]
    servers["shapes"] = [_Answer(_shapes(TRACT="999999"))]
    with pytest.raises(CensusUnavailable, match="none of the block group shapes"):
        _run()
    assert servers["waits"] == []


@pytest.mark.parametrize("key", [None, "", "  "])
def test_without_a_key_the_run_stops_unless_allowed(servers, monkeypatch, capsys, key):
    monkeypatch.delenv("CENSUS_API_KEY") if key is None else monkeypatch.setenv("CENSUS_API_KEY", key)
    with pytest.raises(CensusUnavailable, match="key_signup"):
        _run()
    for setting in ("skip_without_key", "optional"):
        assert "median_income" not in _run(**{setting: True})
        assert "no CENSUS_API_KEY" in capsys.readouterr().out
    assert servers["calls"] == []


@pytest.mark.parametrize("bad", [{"fips": None}, {"fips": ""}, {"fips": 37081}, {"fips": "3708"}, {"fips": "3708a"}, {"year": "2022"}])
def test_a_wrong_fips_or_year_is_an_error_even_if_optional(servers, bad):
    with pytest.raises(ValueError, match="census.(fips|year) has to be"):
        _run(optional=True, **bad)
    assert servers["calls"] == []


def test_turned_off_it_needs_no_key_or_fips(servers, monkeypatch):
    monkeypatch.delenv("CENSUS_API_KEY")
    assert "median_income" not in _run(enabled=False, fips=None)


def test_a_busy_server_is_told_from_a_wrong_request_and_every_request_has_a_time_limit(monkeypatch):
    seen = []

    def send(self, method, url, **kwargs):
        seen.append(kwargs["timeout"])
        return _Answer({}, status)

    monkeypatch.setattr(requests.Session, "request", send)
    session = CensusService(CensusCredentials(KEY)).census_client.session
    for status in (429, 500, 503):
        with pytest.raises(requests.HTTPError):
            session.get("https://api.census.gov")
    for status in (200, 204, 400):
        assert session.get("https://api.census.gov").status_code == status
    assert set(seen) == {census.CENSUS_TIMEOUT}


@pytest.mark.parametrize("locality", ["us-nc-guilford", "us-va-petersburgcity"])
def test_the_examples_run_without_a_key(locality):
    from openavmkit.examples import _EXAMPLES
    from openavmkit.utilities.text import read_text
    import json
    s = json.loads(read_text(_EXAMPLES / locality / "settings.json"))["data"]["process"]["enrich"]["census"]
    assert s["enabled"] and s["skip_without_key"] and "optional" not in s

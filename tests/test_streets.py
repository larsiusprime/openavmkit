"""Street frontage (data.process.enrich.streets), from a small OpenStreetMap network."""
import json
import os

import geopandas as gpd
import osmnx as ox
import pyproj
import pytest
from shapely.geometry import box

import openavmkit.data as data

UTM = 32615
SIDE, GAP = 60.0, 10.0  # a square lot, and how far the street centerlines are from it


@pytest.fixture
def block(tmp_path, monkeypatch):
    """A lot with a street on each side: three two-way and one one-way."""
    monkeypatch.chdir(tmp_path)
    x, y = pyproj.Transformer.from_crs(4326, UTM, always_xy=True).transform(-92.99, 45.0)
    lot = gpd.GeoDataFrame({"key": ["a"]}, geometry=[box(x, y, x + SIDE, y + SIDE)], crs=UTM).to_crs(4326)
    lot["latitude"], lot["longitude"] = lot.geometry.iloc[0].centroid.y, lot.geometry.iloc[0].centroid.x

    to_deg = pyproj.Transformer.from_crs(UTM, 4326, always_xy=True).transform
    a, b, far = -GAP, SIDE + GAP, 100.0
    lines = {  # each runs well past the lot, and meets no other street
        "South": [(-far, a), (SIDE + far, a)], "North": [(-far, b), (SIDE + far, b)],
        "West": [(a, 0.1 - GAP / 2), (a, SIDE + GAP / 2)], "East": [(b, 0.1 - GAP / 2), (b, SIDE + GAP / 2)],
    }
    nodes, ways = [], []
    for name, points in lines.items():
        refs = []
        for px, py in points:
            lon, lat = to_deg(x + px, y + py)
            nodes.append(f'<node id="{len(nodes) + 1}" lat="{lat}" lon="{lon}"/>')
            refs.append(f'<nd ref="{len(nodes)}"/>')
        oneway = '<tag k="oneway" v="yes"/>' if name == "East" else ""
        ways.append(f'<way id="{len(ways) + 1}">{"".join(refs)}<tag k="highway" v="residential"/><tag k="name" v="{name}"/>{oneway}</way>')
    (tmp_path / "net.osm").write_text(f'<osm version="0.6">{"".join(nodes + ways)}</osm>')
    graph = ox.graph_from_xml(tmp_path / "net.osm", retain_all=True)
    assert graph.number_of_edges() == 7  # two for each two-way street
    monkeypatch.setattr(data, "osm_download_with_retries", lambda *a, **k: graph)
    return lot


SETTINGS = {"locality": {"units": "metric"}}


def test_two_way_streets_are_counted_once(block):
    out = data._enrich_df_streets(block, SETTINGS).iloc[0]
    got = {out[f"osm_road_name_{i}"]: out[f"frontage_m_{i}"] for i in range(1, 5)}
    assert got == pytest.approx(dict.fromkeys(["South", "North", "West", "East"], SIDE), abs=2)
    assert out["osm_total_frontage_m"] == pytest.approx(4 * SIDE, abs=4)
    assert out["depth_m_1"] == pytest.approx(SIDE, abs=2)


def test_a_cache_from_an_older_calculation_is_rebuilt(block):
    data._enrich_df_streets(block, SETTINGS)
    with open(data._STREETS_SIG_PATH) as f:
        signature = json.load(f)
    cached = data.pd.read_parquet(data._STREETS_CACHE_PATH)
    cached.assign(osm_total_frontage_m=999.0).to_parquet(data._STREETS_CACHE_PATH)
    assert data._enrich_df_streets(block, SETTINGS).iloc[0]["osm_total_frontage_m"] == 999.0  # same version: used as it is

    del signature["version"]  # as written before versions
    with open(data._STREETS_SIG_PATH, "w") as f:
        json.dump(signature, f)
    assert data._enrich_df_streets(block, SETTINGS).iloc[0]["osm_total_frontage_m"] == pytest.approx(4 * SIDE, abs=4)
    assert os.path.exists(data._STREETS_CACHE_PATH)

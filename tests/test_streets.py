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


def build(tmp_path, monkeypatch, lines):
    """A lot, and the streets round it. ``lines`` maps each name to its type, whether it is one-way,
    and its points in meters from the lot's corner. Streets with a point in common are joined there."""
    monkeypatch.chdir(tmp_path)
    x, y = pyproj.Transformer.from_crs(4326, UTM, always_xy=True).transform(-92.99, 45.0)
    lot = gpd.GeoDataFrame({"key": ["a"]}, geometry=[box(x, y, x + SIDE, y + SIDE)], crs=UTM).to_crs(4326)
    lot["latitude"], lot["longitude"] = lot.geometry.iloc[0].centroid.y, lot.geometry.iloc[0].centroid.x

    to_deg = pyproj.Transformer.from_crs(UTM, 4326, always_xy=True).transform
    ids, nodes, ways = {}, [], []
    for name, (kind, one_way, points) in lines.items():
        refs = []
        for point in points:
            if point not in ids:
                ids[point] = len(ids) + 1
                lon, lat = to_deg(x + point[0], y + point[1])
                nodes.append(f'<node id="{ids[point]}" lat="{lat}" lon="{lon}"/>')
            refs.append(f'<nd ref="{ids[point]}"/>')
        oneway = '<tag k="oneway" v="yes"/>' if one_way else ""
        ways.append(f'<way id="{len(ways) + 1}">{"".join(refs)}<tag k="highway" v="{kind}"/><tag k="name" v="{name}"/>{oneway}</way>')
    (tmp_path / "net.osm").write_text(f'<osm version="0.6">{"".join(nodes + ways)}</osm>')

    def download(bbox, network_type, custom_filter, simplify=True):  # as ox.graph_from_bbox, from the file
        return ox.graph_from_xml(tmp_path / "net.osm", retain_all=True, simplify=simplify)

    monkeypatch.setattr(data.ox, "graph_from_bbox", download)
    return lot


A, B, FAR = -GAP, SIDE + GAP, 100.0


@pytest.fixture
def block(tmp_path, monkeypatch):
    """A street on each side: three two-way and one one-way. None meets another."""
    return build(tmp_path, monkeypatch, {
        "South": ("residential", False, [(-FAR, A), (SIDE + FAR, A)]), "North": ("residential", False, [(-FAR, B), (SIDE + FAR, B)]),
        "West": ("residential", False, [(A, 0.1 - GAP / 2), (A, SIDE + GAP / 2)]), "East": ("residential", True, [(B, 0.1 - GAP / 2), (B, SIDE + GAP / 2)]),
    })


SETTINGS = {"locality": {"units": "metric"}}


def test_two_way_streets_are_counted_once(block):
    out = data._enrich_df_streets(block, SETTINGS).iloc[0]
    got = {out[f"osm_road_name_{i}"]: out[f"frontage_m_{i}"] for i in range(1, 5)}
    assert got == pytest.approx(dict.fromkeys(["South", "North", "West", "East"], SIDE), abs=2)
    assert out["osm_total_frontage_m"] == pytest.approx(4 * SIDE, abs=4)
    assert out["depth_m_1"] == pytest.approx(SIDE, abs=2)


def test_a_street_is_split_where_its_name_or_type_changes(tmp_path, monkeypatch):
    """South becomes another street 20 m along the lot, with no intersection there."""
    lot = build(tmp_path, monkeypatch, {
        "First": ("tertiary", False, [(-FAR, A), (20.0, A)]), "Second": ("residential", False, [(20.0, A), (SIDE + FAR, A)]),
        "North": ("residential", False, [(-FAR, B), (SIDE + FAR, B)]), "West": ("residential", False, [(A, 0.1 - GAP / 2), (A, SIDE + GAP / 2)]),
    })
    out = data._enrich_df_streets(lot, SETTINGS).iloc[0]
    got = {out[f"osm_road_name_{i}"]: (out[f"osm_road_type_{i}"], out[f"frontage_m_{i}"]) for i in range(1, 5)}
    assert got["First"] == ("tertiary", pytest.approx(20, abs=2)) and got["Second"] == ("residential", pytest.approx(40, abs=2))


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

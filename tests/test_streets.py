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


@pytest.mark.parametrize("downcasting_off", [True, False])  # modeling.py turns it off, for everything
def test_new_streets_have_the_same_types_as_cached_ones(block, downcasting_off):
    """Numbers left as objects made XGBoost fail, but only on the run that built the streets."""
    with data.pd.option_context("future.no_silent_downcasting", downcasting_off):
        new = data._enrich_df_streets(block, SETTINGS)
        cached = data._enrich_df_streets(block, SETTINGS)
    assert new.dtypes.astype(str).to_dict() == cached.dtypes.astype(str).to_dict()
    assert new["frontage_m_1"].dtype == new["osm_total_frontage_m"].dtype == new["osm_road_angle_1"].dtype == float


@pytest.mark.parametrize("moved, reused", [(7e-15, True), (1e-5, False)])
def test_a_cache_made_on_another_computer_is_used_but_not_one_for_other_parcels(block, moved, reused):
    """The same parcels' bounds can differ in the last digit from one computer to another."""
    data._enrich_df_streets(block, SETTINGS)
    with open(data._STREETS_SIG_PATH) as f:
        signature = json.load(f)
    signature["bounds"]["miny"] += moved
    with open(data._STREETS_SIG_PATH, "w") as f:
        json.dump(signature, f)
    data.pd.read_parquet(data._STREETS_CACHE_PATH).assign(osm_total_frontage_m=999.0).to_parquet(data._STREETS_CACHE_PATH)
    assert (data._enrich_df_streets(block, SETTINGS).iloc[0]["osm_total_frontage_m"] == 999.0) == reused


@pytest.mark.parametrize("units", ["imperial", "metric"])
@pytest.mark.parametrize("streets", [0, 1, 4])
def test_the_columns_do_not_depend_on_how_many_streets_there_are(tmp_path, monkeypatch, capsys, streets, units):
    far = 80.0  # out of reach, so that there is always a network
    sides = {
        "South": [(-FAR, A), (SIDE + FAR, A)], "North": [(-FAR, B), (SIDE + FAR, B)],
        "West": [(A, 0.1 - GAP / 2), (A, SIDE + GAP / 2)], "East": [(B, 0.1 - GAP / 2), (B, SIDE + GAP / 2)],
    }
    lines = dict(list(sides.items())[:streets]) | {"Far": [(-FAR, -far), (SIDE + FAR, -far)]}
    lot = build(tmp_path, monkeypatch, {k: ("residential", False, v) for k, v in lines.items()})
    settings = {"locality": {"units": units}, "data": {"process": {"enrich": {"streets": {"enabled": True}}}}}
    out = data.enrich_df_streets(lot, settings)
    assert ("No parcel is close enough" in capsys.readouterr().out) == (streets == 0)

    unit, per_m = ("ft", 3.28084) if units == "imperial" else ("m", 1.0)
    row = out.iloc[0]
    for i in range(1, 5):
        there = i <= streets
        assert row[f"frontage_{unit}_{i}"] == pytest.approx(SIDE * per_m if there else 0, abs=2 * per_m)
        assert (row[f"osm_road_type_{i}"], row[f"osm_road_name_{i}"] in sides) == (("residential", True) if there else ("UNKNOWN", False))
        assert {f"depth_{unit}_{i}", f"dist_to_road_{unit}_{i}", f"osm_road_face_{i}", f"osm_road_angle_{i}"} <= set(out)
    assert row[f"osm_total_frontage_{unit}"] == pytest.approx(streets * SIDE * per_m, abs=8 * per_m)
    # in feet for both: a 197 ft lot, 197 ft deep, is worth more than its frontage at the standard 100 ft depth
    assert row["land_area_somers_ft"] == pytest.approx(data.get_size_in_somers_units_ft(SIDE * 3.28084, SIDE * 3.28084) if streets else 0, abs=10)


WAY = {"South": ("primary", False, [(-FAR, A), (SIDE + FAR, A)])}


def front(lot, settings=SETTINGS, **more):
    out = data._enrich_df_streets(lot, settings, **more).iloc[0]
    return {out[f"osm_road_name_{i}"]: (out[f"osm_road_type_{i}"], out[f"frontage_m_{i}"], out[f"osm_road_face_{i}"]) for i in range(1, 5) if out[f"frontage_m_{i}"] > 0}


@pytest.mark.parametrize("gap", [6.0, 12.0])
def test_a_divided_road_is_counted_once(tmp_path, monkeypatch, gap):
    """Both halves are within reach of the lot. They meet nowhere, and run opposite ways."""
    near = [(SIDE + FAR, A), (-FAR, A)]
    far = [(-FAR, A - gap), (SIDE + FAR, A - gap)]
    # a way can't have the name of another in ``lines``, so give the halves theirs afterward
    lot = build(tmp_path, monkeypatch, {"Grand 1": ("primary", True, near), "Grand 2": ("primary", True, far)})
    text = (tmp_path / "net.osm").read_text()
    assert front(lot).keys() == {"Grand 1", "Grand 2"}  # two streets, if they have two names
    (tmp_path / "net.osm").write_text(text.replace("Grand 1", "Grand").replace("Grand 2", "Grand"))
    os.remove(data._STREETS_CACHE_PATH)
    assert front(lot) == {"Grand": ("primary", pytest.approx(SIDE, abs=2), "S")}


def test_a_street_that_changes_type_along_a_lot_keeps_all_its_frontage(tmp_path, monkeypatch):
    lot = build(tmp_path, monkeypatch, {"One": ("residential", False, [(-FAR, A), (20.0, A)]), "Two": ("tertiary", False, [(20.0, A), (SIDE + FAR, A)])})
    text = (tmp_path / "net.osm").read_text()
    (tmp_path / "net.osm").write_text(text.replace('"One"', '"Elm"').replace('"Two"', '"Elm"'))
    assert front(lot) == {"Elm": ("tertiary", pytest.approx(SIDE, abs=2), "S")}


def test_a_line_with_many_points_has_the_same_frontage(tmp_path, monkeypatch):
    """Curves are drawn with points close together. Points every 0.6 m used to count as a meter each."""
    points = [(-FAR + 0.6 * i, A) for i in range(int((SIDE + 2 * FAR) / 0.6) + 1)]
    lot = build(tmp_path, monkeypatch, {"South": ("primary", False, points)})
    assert front(lot)["South"][1] == pytest.approx(SIDE, abs=2)


@pytest.mark.parametrize("reach, found", [(8.0, False), (25.0, True), (60.0, True)])
def test_rays_are_as_long_as_asked(tmp_path, monkeypatch, reach, found):
    assert bool(front(build(tmp_path, monkeypatch, WAY), max_ray_length=reach)) == found


def test_a_lot_faces_its_street(block):
    assert {name: face for name, (_, _, face) in front(block).items()} == {"South": "S", "North": "N", "West": "W", "East": "E"}


def test_a_cache_in_other_units_is_not_used(block):
    front(block)
    out = data._enrich_df_streets(block, {"locality": {"units": "imperial"}})
    assert out["frontage_ft_1"].iloc[0] == pytest.approx(SIDE * 3.28084, abs=7)


def test_streets_are_ranked_by_type(tmp_path, monkeypatch):
    """Not by frontage, which is the same here. In OpenStreetMap, unclassified is a minor public road."""
    lot = build(tmp_path, monkeypatch, {
        "South": ("service", False, [(-FAR, A), (SIDE + FAR, A)]), "North": ("residential", False, [(-FAR, B), (SIDE + FAR, B)]),
        "West": ("unclassified", False, [(A, 0.1 - GAP / 2), (A, SIDE + GAP / 2)]), "East": ("tertiary", False, [(B, 0.1 - GAP / 2), (B, SIDE + GAP / 2)]),
    })
    assert [kind for kind, _, _ in front(lot).values()] == ["tertiary", "unclassified", "residential", "service"]

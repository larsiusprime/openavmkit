"""Tests for frontage along arbitrary shapes (``openavmkit.utilities.frontage``).

The scenes are drawn in meters in a UTM zone, so expected frontages can be read
straight off the coordinates. Ray casting samples the perimeter every ``spacing``
meters, so a frontage is exact to within about one spacing per corner.
"""
import geopandas as gpd
import pytest
from shapely.geometry import LineString, Polygon, box

from openavmkit.utilities.frontage import calc_shape_frontage

CRS = "EPSG:32617"
X0, Y0 = 400_000.0, 2_900_000.0


def _box(x0, y0, x1, y1):
    return box(X0 + x0, Y0 + y0, X0 + x1, Y0 + y1)


def _gdf(geoms, **cols):
    return gpd.GeoDataFrame(cols, geometry=geoms, crs=CRS)


def _parcels(named: dict):
    return _gdf(list(named.values()), key=list(named.keys()))


def _frontage(out, key="key"):
    return dict(zip(out[key], out["frontage"]))


# A 100 x 20 m canal running east-west, lots on both banks.
CANAL = _box(0, 0, 100, 20)


def test_lots_on_a_canal_get_their_width_and_back_lots_get_nothing():
    parcels = _parcels(
        {
            "north_a": _box(0, 20, 40, 50),
            "north_b": _box(40, 20, 100, 50),
            "south": _box(10, -30, 60, 0),
            "behind": _box(0, 50, 100, 80),  # behind the north lots
            "far": _box(0, -200, 100, -150),  # out of reach
        }
    )
    f = _frontage(calc_shape_frontage(parcels, _gdf([CANAL])))
    assert f["north_a"] == pytest.approx(40, abs=1.5)
    assert f["north_b"] == pytest.approx(60, abs=1.5)
    assert f["south"] == pytest.approx(50, abs=1.5)
    assert "behind" not in f
    assert "far" not in f


def test_gap_between_shore_and_lot_is_bridged_only_within_ray_length():
    parcels = _parcels({"near": _box(0, 30, 50, 60), "too_far": _box(50, 60, 100, 90)})
    out = calc_shape_frontage(parcels, _gdf([CANAL]), max_ray_length=25)
    f = _frontage(out)
    assert f["near"] == pytest.approx(50, abs=1.5)
    assert out.set_index("key").loc["near", "distance"] == pytest.approx(10, abs=0.01)
    assert "too_far" not in f


def test_lot_running_into_the_water_is_credited_and_blocks_nothing_else():
    # platted to the canal's centerline, as canal lots often are
    parcels = _parcels({"into_water": _box(20, 10, 60, 50), "neighbor": _box(60, 20, 100, 50)})
    out = calc_shape_frontage(parcels, _gdf([CANAL]))
    f = _frontage(out)
    assert f["into_water"] == pytest.approx(40, abs=1.5)
    assert f["neighbor"] == pytest.approx(40, abs=1.5)
    assert out.set_index("key").loc["into_water", "distance"] == 0


def test_parcel_that_is_the_water_does_not_swallow_the_frontage():
    # the canal itself is a parcel (a right-of-way, a submerged lot), wider than any strip
    parcels = _parcels({"canal_parcel": _box(-1, -1, 101, 21), "lot": _box(0, 21, 50, 50)})
    out = calc_shape_frontage(parcels, _gdf([CANAL]), through_depth=0)
    f = _frontage(out)
    assert f["lot"] == pytest.approx(50, abs=1.5)
    assert out.set_index("key").loc["lot", "through"] == 0  # it is not in the way
    assert f["canal_parcel"] == pytest.approx(240, abs=1.5)  # the shore lies within it

    # with the rule off, the water parcel is the first thing every ray meets
    f = _frontage(calc_shape_frontage(parcels, _gdf([CANAL]), max_overlap_frac=1.0, through_depth=0))
    assert "lot" not in f


def test_lots_behind_a_shore_strip_front_on_the_water_too():
    # a 5 m bank held in common runs along the north side of the canal
    parcels = _parcels(
        {
            "bank": _box(0, 20, 100, 25),
            "lot_a": _box(0, 25, 40, 60),
            "lot_b": _box(40, 25, 100, 60),
            "second_row": _box(0, 60, 100, 95),
            "south": _box(0, -40, 100, 0),  # deep, and on the water itself
            "behind_south": _box(0, -80, 100, -40),
        }
    )
    out = calc_shape_frontage(parcels, _gdf([CANAL])).set_index("key")
    assert out.loc["bank", "frontage"] == pytest.approx(100, abs=1.5)
    assert out.loc["lot_a", "frontage"] == pytest.approx(40, abs=1.5)
    assert out.loc["lot_b", "frontage"] == pytest.approx(60, abs=1.5)
    assert out.loc["lot_a", "through"] == out.loc["lot_a", "frontage"]
    assert out.loc["lot_a", "distance"] == pytest.approx(5, abs=0.01)
    assert out.loc["bank", "through"] == 0
    assert out.loc["south", "through"] == 0
    # only one parcel is seen through, and only a shallow one
    assert "second_row" not in out.index
    assert "behind_south" not in out.index

    # a bank deeper than the strips allowed for stops the ray
    assert "lot_a" not in calc_shape_frontage(parcels, _gdf([CANAL]), through_depth=3).set_index("key").index
    assert "lot_a" not in calc_shape_frontage(parcels, _gdf([CANAL]), through_depth=0).set_index("key").index


def test_seam_between_two_pieces_of_one_water_body_is_not_shore():
    # the same canal mapped as two polygons, with a lot facing the seam's line of fire
    pieces = _gdf([_box(0, 0, 50, 20), _box(50, 0, 100, 20)])
    whole = _gdf([CANAL])
    parcels = _parcels({"north": _box(0, 20, 100, 50), "end": _box(100, 0, 130, 20)})
    f_pieces = _frontage(calc_shape_frontage(parcels, pieces))
    f_whole = _frontage(calc_shape_frontage(parcels, whole))
    assert f_pieces["north"] == pytest.approx(f_whole["north"], abs=1.5)
    assert f_pieces["end"] == pytest.approx(20, abs=1.5)
    assert f_pieces["end"] == pytest.approx(f_whole["end"], abs=1.5)


def test_sliver_between_mismatched_pieces_is_closed():
    # 0.4 m of nothing between the two pieces: not land, just imprecise mapping
    pieces = _gdf([_box(0, 0, 50, 20), _box(50.4, 0, 100, 20)])
    parcels = _parcels({"north": _box(0, 20, 100, 50)})
    f = _frontage(calc_shape_frontage(parcels, pieces))
    assert f["north"] == pytest.approx(100, abs=2.5)


def test_island_lots_front_on_the_lake_around_them():
    lake = Polygon(
        _box(0, 0, 200, 200).exterior.coords,
        holes=[_box(80, 80, 120, 120).exterior.coords],
    )
    parcels = _parcels({"island": _box(80, 80, 120, 120), "shore": _box(-30, 50, 0, 150)})
    f = _frontage(calc_shape_frontage(parcels, _gdf([lake])))
    assert f["island"] == pytest.approx(160, abs=4)
    assert f["shore"] == pytest.approx(100, abs=1.5)


def test_line_shapes_cast_rays_to_both_sides():
    shoreline = LineString([(X0, Y0), (X0 + 100, Y0)])
    parcels = _parcels({"north": _box(0, 5, 60, 40), "south": _box(30, -40, 100, -5)})
    f = _frontage(calc_shape_frontage(parcels, _gdf([shoreline])))
    assert f["north"] == pytest.approx(60, abs=1.5)
    assert f["south"] == pytest.approx(70, abs=1.5)


def test_line_running_through_a_lot_counts_that_stretch_once():
    # the lot extends past the mapped shoreline, so rays to both sides start inside it
    shoreline = LineString([(X0, Y0), (X0 + 100, Y0)])
    parcels = _parcels({"astride": _box(0, -10, 60, 40)})
    f = _frontage(calc_shape_frontage(parcels, _gdf([shoreline])))
    assert f["astride"] == pytest.approx(60, abs=1.5)


def test_invalid_parcel_geometry_is_repaired_rather_than_fatal():
    bowtie = Polygon([(X0, Y0 + 20), (X0 + 40, Y0 + 50), (X0 + 40, Y0 + 20), (X0, Y0 + 50)])
    parcels = _parcels({"bowtie": bowtie, "north": _box(40, 20, 100, 50)})
    f = _frontage(calc_shape_frontage(parcels, _gdf([CANAL])))
    assert f["north"] == pytest.approx(60, abs=1.5)


def test_line_along_a_polygon_edge_is_not_counted_twice():
    edge = LineString([(X0, Y0 + 20), (X0 + 100, Y0 + 20)])
    parcels = _parcels({"north": _box(0, 20, 100, 50)})
    f = _frontage(calc_shape_frontage(parcels, _gdf([CANAL, edge])))
    assert f["north"] == pytest.approx(100, abs=1.5)


def test_group_fields_break_frontage_out_per_feature():
    shapes = _gdf(
        [_box(0, 0, 100, 20), _box(0, 60, 100, 80)],
        name=["south canal", "north canal"],
        kind=["canal", "canal"],
    )
    # a lot between two canals fronts on both
    parcels = _parcels({"between": _box(20, 20, 70, 60)})
    out = calc_shape_frontage(parcels, shapes, group_fields=["kind", "name"])
    assert list(out.columns) == ["key", "kind", "name", "frontage", "distance", "through", "shared"]
    by_name = dict(zip(out["name"], out["frontage"]))
    assert by_name["south canal"] == pytest.approx(50, abs=1.5)
    assert by_name["north canal"] == pytest.approx(50, abs=1.5)


def test_min_frontage_drops_clipped_corners():
    # a lot whose corner pokes 2 m along the bank
    parcels = _parcels({"corner": _box(98, 20, 130, 50), "real": _box(0, 20, 98, 50)})
    f = _frontage(calc_shape_frontage(parcels, _gdf([CANAL]), min_frontage=5))
    assert "corner" not in f
    assert "real" in f


def test_inputs_in_other_crs_and_custom_key_are_handled():
    parcels = _parcels({"north": _box(0, 20, 100, 50)}).rename(columns={"key": "pid"})
    out = calc_shape_frontage(
        parcels.to_crs("EPSG:4326"), _gdf([CANAL]).to_crs("EPSG:3857"), key="pid"
    )
    assert _frontage(out, "pid")["north"] == pytest.approx(100, abs=1.5)


def test_nothing_to_measure_returns_an_empty_frame():
    parcels = _parcels({"far": _box(0, 500, 10, 510)})
    out = calc_shape_frontage(parcels, _gdf([CANAL]))
    assert out.empty
    assert list(out.columns) == ["key", "frontage", "distance", "through", "shared"]
    assert calc_shape_frontage(parcels, _gdf([])).empty


# ---- the settings-driven enrichment (data.process.enrich.frontage) ----

from openavmkit.data import _enrich_df_frontage, enrich_df_frontage
from openavmkit.utilities.settings import (
    get_fields_boolean,
    get_fields_categorical,
    get_fields_land,
    get_fields_numeric,
    get_frontage_fields,
)

FT = 3.28084


def _water():
    return _gdf(
        [_box(0, 0, 100, 20), _box(0, 60, 100, 80), _box(300, 0, 400, 100)],
        NAME=["Able Canal", None, "Lake Lee"],
        KIND=["Canal", "Canal", "LAKE / POND"],
    )


def _lots():
    return _parcels(
        {
            "between": _box(20, 20, 70, 60),  # both canals
            "south": _box(0, -30, 100, 0),  # the named canal only
            "lakeside": _box(400, 0, 430, 100),
            "inland": _box(150, 150, 200, 200),
            "sliver": _box(100, -30, 150, 0),  # touches the canal at one corner
        }
    )


def _settings(entry, units="imperial"):
    return {
        "locality": {"units": units},
        "data": {"process": {"enrich": {"frontage": {"enabled": True, "waterfront": entry}}}},
    }


def test_enrichment_adds_total_per_type_flag_type_and_name():
    entry = {"source": "water", "type_field": "KIND", "name_field": "NAME"}
    s = _settings(entry)
    out = enrich_df_frontage(_lots(), _water(), "waterfront", s, entry).set_index("key")

    assert out.loc["between", "waterfront_frontage_ft"] == pytest.approx(100 * FT, abs=3 * FT)
    assert out.loc["between", "waterfront_canal_ft"] == pytest.approx(100 * FT, abs=3 * FT)
    assert out.loc["between", "waterfront_lake_pond_ft"] == 0
    assert out.loc["lakeside", "waterfront_lake_pond_ft"] == pytest.approx(100 * FT, abs=3 * FT)
    assert out.loc["lakeside", "waterfront_type"] == "lake_pond"
    assert out.loc["lakeside", "waterfront_name"] == "Lake Lee"
    assert out.loc["south", "waterfront_name"] == "Able Canal"

    assert out["is_waterfront"].to_dict() == {
        "between": True, "south": True, "lakeside": True, "inland": False, "sliver": False,
    }
    # parcels with no frontage get explicit values, not missing ones
    for key in ("inland", "sliver"):
        assert out.loc[key, "waterfront_frontage_ft"] == 0
        assert out.loc[key, "waterfront_canal_ft"] == 0
        assert out.loc[key, "waterfront_type"] == "NONE"
        assert out.loc[key, "waterfront_name"] == "NONE"
    assert not out.isna().any().any()


def test_enrichment_reports_meters_for_metric_localities_and_maps_types():
    entry = {"source": "water", "type_field": "KIND", "type_map": {"LAKE / POND": "lake"}}
    s = _settings(entry, units="metric")
    out = enrich_df_frontage(_lots(), _water(), "waterfront", s, entry).set_index("key")
    assert out.loc["lakeside", "waterfront_lake_m"] == pytest.approx(100, abs=3)
    assert "waterfront_name" not in out.columns


def test_plain_shapes_need_no_type_or_name():
    entry = {"source": "water"}
    out = enrich_df_frontage(_lots(), _water(), "water", _settings(entry), entry)
    new = sorted(set(out.columns) - {"key", "geometry"})
    assert new == ["is_water", "water_frontage_ft", "water_review"]


def test_settings_driven_enrichment_reads_the_users_own_shapes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    entry = {"source": "water", "type_field": "KIND", "name_field": "NAME"}
    s = _settings(entry)
    fs = s["data"]["process"]["enrich"]["frontage"]
    lots = _lots()

    first = _enrich_df_frontage(lots, fs, {"water": _water()}, s, use_cache=True)
    assert first.set_index("key").loc["south", "is_waterfront"]
    # a second run comes from the cache and matches
    again = _enrich_df_frontage(lots, fs, {"water": _water()}, s, use_cache=True)
    assert again.drop(columns="geometry").equals(first.drop(columns="geometry"))

    # disabled, or an entry switched off: nothing is added
    off = _enrich_df_frontage(lots, {**fs, "enabled": False}, {"water": _water()}, s)
    assert list(off.columns) == list(lots.columns)
    off = _enrich_df_frontage(lots, {"enabled": True, "waterfront": {**entry, "enabled": False}}, {}, s)
    assert list(off.columns) == list(lots.columns)


def test_misconfigured_entries_say_what_is_wrong():
    s = _settings({})
    for entry, dataframes, match in [
        ({"source": "nope"}, {}, "could not find a dataframe"),
        ({}, {}, 'either an "osm" or a "source"'),
        ({"source": "water", "type_field": "nope"}, {"water": _water()}, "do not have"),
    ]:
        with pytest.raises(ValueError, match=match):
            _enrich_df_frontage(_lots(), {"enabled": True, "waterfront": entry}, dataframes, s)


def test_frontage_fields_are_classified_as_land_without_listing_them():
    entry = {"source": "water", "type_field": "KIND", "name_field": "NAME"}
    s = _settings(entry)
    df = enrich_df_frontage(_lots(), _water(), "waterfront", s, entry)

    numeric = {"waterfront_frontage_ft", "waterfront_canal_ft", "waterfront_lake_pond_ft"}
    assert numeric <= set(get_fields_numeric(s, df))
    assert numeric <= set(get_fields_numeric(s, df, types=["land"]))
    assert not numeric & set(get_fields_numeric(s, df, types=["impr"]))
    assert {"waterfront_type", "waterfront_name"} <= set(get_fields_categorical(s, df))
    assert "is_waterfront" in get_fields_boolean(s, df)
    assert "waterfront_type" not in get_fields_numeric(s, df)

    land = get_fields_land(s, df)
    assert numeric <= set(land["numeric"])
    assert "is_waterfront" in land["boolean"]
    assert "waterfront_name" in land["categorical"]


# ---- lines with a known side, duplicates, per-shape ray lengths ----


def _line(*pts):
    return LineString([(X0 + x, Y0 + y) for x, y in pts])


def test_one_sided_lines_do_not_reach_across_a_narrow_channel():
    # a 20 m channel drawn as two banks, each with land on its left; the lots stand
    # 2 m back from the mapped banks, so a ray toward the water has nothing to stop it
    banks = _gdf([_line((0, 20), (100, 20)), _line((100, 0), (0, 0))])
    parcels = _parcels({"north": _box(0, 22, 100, 50), "south": _box(0, -30, 100, -2)})
    both = _frontage(calc_shape_frontage(parcels, banks))
    left = _frontage(calc_shape_frontage(parcels, banks, line_sides="left"))
    assert both["north"] == pytest.approx(200, abs=3)  # its own bank, and the far one
    assert left["north"] == pytest.approx(100, abs=1.5)
    assert left["south"] == pytest.approx(100, abs=1.5)
    with pytest.raises(ValueError, match="line_sides"):
        calc_shape_frontage(parcels, banks, line_sides="up")


def test_a_line_listed_twice_is_counted_once():
    shore = _line((0, 20), (40, 20), (100, 20))
    part = _line((40, 20), (100, 20))  # a second feature sharing a stretch
    parcels = _parcels({"north": _box(0, 20, 100, 50)})
    for sides in ("both", "left"):
        f = _frontage(calc_shape_frontage(parcels, _gdf([shore, shore, part]), line_sides=sides))
        assert f["north"] == pytest.approx(100, abs=1.5)


def test_ray_length_can_differ_per_shape():
    shapes = _gdf(
        [_line((0, 0), (100, 0)), _line((200, 0), (300, 0))],
        reach=[100.0, None],
    )
    # both lots sit 60 m back from their shore
    parcels = _parcels({"beach": _box(0, 60, 100, 90), "other": _box(200, 60, 300, 90)})
    f = _frontage(calc_shape_frontage(parcels, shapes, ray_length_field="reach"))
    assert f["beach"] == pytest.approx(100, abs=1.5)
    assert "other" not in f  # falls back to max_ray_length, which does not reach


# ---- telling ocean, bay and canal apart along a coastline ----

from openavmkit.utilities.frontage import build_waterfront_shapes, classify_coastline


def _coast():
    """A west-facing coast, 30 km long, drawn southward (land on the left, to the east).

    Cut into it are a canal 40 m wide and 2 km long, and a bay 3 km wide and 6 km deep.
    """
    return _line(
        (0, 30_000),
        (0, 22_000), (2_000, 22_000), (2_000, 21_960), (0, 21_960),  # canal
        (0, 15_000), (6_000, 15_000), (6_000, 12_000), (0, 12_000),  # bay
        (0, 0),
    )


def _type_at(pieces, x, y):
    from shapely.geometry import Point

    return pieces.loc[pieces.distance(Point(X0 + x, Y0 + y)).idxmin(), "type"]


def test_coastline_is_typed_by_how_open_the_water_is():
    pieces = classify_coastline(_gdf([_coast()]))
    assert set(pieces["type"]) == {"ocean", "bay", "canal"}
    assert _type_at(pieces, 0, 26_000) == "ocean"
    assert _type_at(pieces, 0, 5_000) == "ocean"
    assert _type_at(pieces, 1_000, 22_000) == "canal"  # north bank
    assert _type_at(pieces, 1_000, 21_960) == "canal"  # south bank
    assert _type_at(pieces, 3_000, 15_000) == "bay"  # side of the bay
    assert _type_at(pieces, 6_000, 13_500) == "bay"  # head of the bay, facing its mouth
    # the pieces are the coastline, cut up: nothing lost, nothing doubled
    assert pieces.length.sum() == pytest.approx(_coast().length, rel=1e-6)
    doubled = classify_coastline(_gdf([_coast(), _coast()]))
    assert len(doubled) == len(pieces)


def test_thresholds_move_the_lines_between_types():
    coast = _gdf([_coast()])
    narrow = classify_coastline(coast, canal_max_width=30)
    assert _type_at(narrow, 1_000, 22_000) == "bay"  # a 40 m canal is no longer a canal
    wide = classify_coastline(coast, canal_max_width=3_500)
    assert _type_at(wide, 3_000, 15_000) == "canal"  # and a 3 km bay now is one
    near = classify_coastline(coast, ocean_min_fetch=2_000)
    assert _type_at(near, 6_000, 13_500) == "ocean"  # 6 km of water passes for open sea


def test_islands_mapped_as_polygons_are_read_as_coastline():
    # a closed coastline way arrives as a polygon; land is inside it (counter-clockwise)
    island = Polygon([(X0, Y0), (X0 + 400, Y0), (X0 + 400, Y0 + 300), (X0, Y0 + 300)])
    pieces = classify_coastline(_gdf([island]))
    assert set(pieces["type"]) == {"ocean"}
    parcels = _parcels({"on_island": _box(0, 0, 200, 300)})
    f = _frontage(calc_shape_frontage(parcels, pieces, line_sides="left"))
    assert f["on_island"] == pytest.approx(200 + 300 + 200, abs=4)


def _osm_water():
    lake = _gdf(
        [_box(8_000, 20_000, 8_200, 20_200), _box(8_000, 21_000, 8_400, 21_020), _box(9_000, 0, 9_010, 10)],
        water=["lake", "canal", None],
        name=["lake_lee", "unnamed_frontage_water", None],
    )
    return lake


def test_waterfront_shapes_combine_coastline_inland_water_and_bay_names():
    bays = _gdf([_box(-500, 11_500, 6_500, 15_500), _box(-5_000, 24_000, 100, 28_000)], name=["big_bay", "open_bight"])
    shapes = build_waterfront_shapes(_gdf([_coast()]), _osm_water(), bays)
    assert list(shapes.columns) == ["type", "name", "ray_length", "sides", "review", "geometry", "share"]

    polys = shapes[shapes.geom_type == "Polygon"]
    assert sorted(polys["type"]) == ["canal", "lake"]  # the 100 m2 pond is too small
    assert polys.set_index("type").loc["lake", "name"] == "lake_lee"
    assert polys.set_index("type").loc["canal", "name"] is None  # a placeholder is no name

    lines = shapes[shapes.geom_type == "LineString"]
    assert _type_at(lines, 3_000, 15_000) == "bay"
    in_bay = lines[lines["name"] == "big_bay"]
    assert set(in_bay["type"]) == {"bay"}
    # open coast inside a mapped bay is that bay; elsewhere it is still ocean
    bight = lines[lines["name"] == "open_bight"]
    assert len(bight) > 0 and set(bight["type"]) == {"bay"}
    assert _type_at(lines, 0, 5_000) == "ocean"
    assert lines.loc[lines["type"] == "ocean", "ray_length"].eq(100).all()
    assert lines.loc[lines["type"] != "ocean", "ray_length"].isna().all()

    assert build_waterfront_shapes(None, None, None).empty


class _FakeOSM:
    """Stands in for the OpenStreetMap service: no network in tests."""

    def __init__(self, things):
        self.things = things
        self.asked = []

    def get_features(self, thing, bbox, settings, use_cache=True, gdf=None):
        self.asked.append((thing, settings["osm_tags"], bbox))
        return self.things.get(thing, gpd.GeoDataFrame())


def test_builtin_osm_waterfront_enrichment(tmp_path, monkeypatch):
    from openavmkit import data

    monkeypatch.chdir(tmp_path)
    osm = _FakeOSM(
        {
            "frontage_coastline": _gdf([_coast()]).to_crs("EPSG:4326"),
            "frontage_water": _osm_water().to_crs("EPSG:4326"),
            # a ditch mapped only as its centerline, and the centerline of the lake
            "frontage_waterways": _gdf(
                [_line((11_000, 8_000), (11_000, 9_000)), _line((8_050, 20_100), (8_150, 20_100))],
                waterway=["drain", "stream"],
            ).to_crs("EPSG:4326"),
        }
    )
    monkeypatch.setattr(data, "init_service_openstreetmap", lambda *a, **k: osm)

    parcels = _parcels(
        {
            "ditch_lot": _box(11_004, 8_500, 11_050, 8_530),
            "canal_lot": _box(1_000, 22_000, 1_030, 22_040),
            "beach_lot": _box(60, 5_000, 100, 5_050),  # 60 m of beach in front of it
            "bay_lot": _box(3_000, 15_000, 3_050, 15_040),
            "lake_lot": _box(8_200, 20_050, 8_240, 20_100),
            "inland": _box(12_000, 5_000, 12_050, 5_050),
        }
    )
    entry = {"osm": True}
    s = _settings(entry)
    fs = s["data"]["process"]["enrich"]["frontage"]
    out = _enrich_df_frontage(parcels, fs, {}, s, use_cache=True).set_index("key")

    assert out["osm_waterfront_type"].to_dict() == {
        "canal_lot": "canal", "beach_lot": "ocean", "bay_lot": "bay", "lake_lot": "lake", "inland": "NONE",
        "ditch_lot": "ditch",
    }
    assert out.loc["ditch_lot", "osm_waterfront_ditch_ft"] == pytest.approx(30 * FT, abs=3 * FT)
    # the lake's own centerline adds nothing to the lake lot
    assert out.loc["lake_lot", "osm_waterfront_frontage_ft"] == pytest.approx(50 * FT, abs=3 * FT)
    assert out.loc["canal_lot", "osm_waterfront_canal_ft"] == pytest.approx(30 * FT, abs=3 * FT)
    assert out.loc["beach_lot", "osm_waterfront_ocean_ft"] == pytest.approx(50 * FT, abs=3 * FT)
    assert out.loc["lake_lot", "osm_waterfront_name"] == "lake_lee"
    assert out.loc["bay_lot", "osm_waterfront_name"] == "UNNAMED"
    assert out["osm_is_waterfront"].sum() == 5
    # every type has its column, whether or not this place has that kind of water
    for t in ("ocean", "bay", "canal", "river", "lake", "ditch"):
        assert f"osm_waterfront_{t}_ft" in out.columns
    assert out["osm_waterfront_river_ft"].eq(0).all()

    # the coastline is fetched well beyond the parcels, to judge openness; inland water is not
    asked = {thing: bbox for thing, _, bbox in osm.asked}
    assert asked["frontage_coastline"][0] < asked["frontage_water"][0]
    assert {t for t, _, _ in osm.asked} == {
        "frontage_coastline", "frontage_water", "frontage_bays", "frontage_waterways",
    }

    # classified without being listed anywhere
    df = out.reset_index()
    assert "osm_waterfront_canal_ft" in get_fields_numeric(s, df)
    assert "osm_waterfront_type" in get_fields_categorical(s, df)
    assert "osm_is_waterfront" in get_fields_boolean(s, df)

    # a second run is served from the cache without asking OpenStreetMap again
    n = len(osm.asked)
    again = _enrich_df_frontage(parcels, fs, {}, s, use_cache=True)
    assert len(osm.asked) == n
    assert again["osm_is_waterfront"].sum() == 5


def test_other_osm_features_need_tags_and_empty_results_are_skipped(tmp_path, monkeypatch):
    from openavmkit import data

    monkeypatch.chdir(tmp_path)
    course = _gdf([_box(0, 0, 100, 100)], name=["pine_links"]).to_crs("EPSG:4326")
    osm = _FakeOSM({"frontage_golf_course": course})
    monkeypatch.setattr(data, "init_service_openstreetmap", lambda *a, **k: osm)
    parcels = _parcels({"on_course": _box(100, 0, 130, 100), "off": _box(500, 0, 530, 100)})
    s = _settings({})

    fs = {"enabled": True, "golf_course": {"osm": True, "osm_tags": {"leisure": ["golf_course"]}}}
    out = _enrich_df_frontage(parcels, fs, {}, s).set_index("key")
    assert out["osm_is_golf_course"].to_dict() == {"on_course": True, "off": False}
    assert out.loc["on_course", "osm_golf_course_name"] == "pine_links"

    with pytest.raises(ValueError, match="osm_tags"):
        _enrich_df_frontage(parcels, {"enabled": True, "golf_course": {"osm": True}}, {}, s)
    with pytest.raises(ValueError, match="pick one"):
        _enrich_df_frontage(parcels, {"enabled": True, "x": {"osm": True, "source": "y"}}, {}, s)

    # OpenStreetMap has nothing here: warn and add nothing, rather than fail the run
    fs = {"enabled": True, "waterfront": {"osm": True}}
    with pytest.warns(UserWarning, match="no water"):
        out = _enrich_df_frontage(parcels, fs, {}, s)
    assert list(out.columns) == list(parcels.columns)


def test_untagged_inland_water_is_typed_by_shape():
    water = _gdf(
        [
            _box(0, 0, 2_000, 30),  # long and thin, untagged
            _box(0, 1_000, 300, 1_200),  # compact, untagged
            _box(0, 2_000, 2_000, 2_030),  # long and thin, but tagged a reservoir
            _box(0, 3_000, 300, 3_200),  # compact, but tagged a canal
        ],
        water=[None, None, "reservoir", "canal"],
    )
    shapes = build_waterfront_shapes(None, water)
    assert list(shapes["type"]) == ["canal", "lake", "lake", "canal"]
    # the threshold is how many times longer than wide: 2000 / 30 is about 67
    assert build_waterfront_shapes(None, water, canal_min_aspect=100)["type"].iloc[0] == "lake"
    # with no `water` column at all, everything is untagged
    assert list(build_waterfront_shapes(None, water.drop(columns="water"))["type"]) == [
        "canal", "lake", "canal", "lake",
    ]


def test_branching_canals_are_thin_and_ragged_lakes_are_not():
    # a comb: a 1 km spine with ten 200 m fingers, all 20 m wide
    comb = _box(0, 0, 1_000, 20).union(
        gpd.GeoSeries([_box(100 * i, 20, 100 * i + 20, 220) for i in range(10)]).union_all()
    )
    # a 300 m lake whose shore zigzags enough to give it the perimeter of a canal
    teeth = [_box(10 * i, 300, 10 * i + 5, 500) for i in range(30)]
    ragged = _box(0, 0, 300, 300).union(gpd.GeoSeries(teeth).union_all())
    from shapely.affinity import translate

    water = _gdf([comb, translate(ragged, yoff=5_000)], water=[None, None])
    shapes = build_waterfront_shapes(None, water)
    assert list(shapes["type"]) == ["canal", "lake"]
    # the perimeter alone would have called the ragged lake a canal: worth a look
    assert shapes["review"].iloc[0] is None
    assert shapes["review"].iloc[1] == "untagged_shape"
    assert build_waterfront_shapes(None, water, canal_min_slenderness=0.1)["type"].iloc[1] == "canal"


def test_close_calls_are_marked_for_review():
    water = _gdf(
        [
            _box(0, 0, 2_000, 30),  # 67 times longer than wide: plainly a canal
            _box(0, 1_000, 600, 1_030),  # 20 times: just over the line
            _box(0, 2_000, 300, 2_200),  # plainly a lake
            _box(0, 3_000, 2_000, 3_030),  # tagged a reservoir, shaped like a canal
        ],
        water=[None, None, None, "reservoir"],
    )
    shapes = build_waterfront_shapes(None, water)
    assert list(shapes["type"]) == ["canal", "canal", "lake", "lake"]
    assert list(shapes["review"]) == [None, "untagged_shape", None, "tag_vs_shape"]

    # an inlet 120 m wide is a bay, but close to the 100 m that would make it a canal
    coast = _line((0, 30_000), (0, 22_000), (2_000, 22_000), (2_000, 21_880), (0, 21_880), (0, 0))
    pieces = build_waterfront_shapes(_gdf([coast]))
    bank = pieces.loc[pieces.distance(_box(1_000, 22_000, 1_001, 22_001)).idxmin()]
    assert (bank["type"], bank["review"]) == ("bay", "canal_width")
    open_coast = pieces.loc[pieces.distance(_box(0, 5_000, 1, 5_001)).idxmin()]
    assert (open_coast["type"], open_coast["review"]) == ("ocean", None)


def test_parcels_on_doubtful_or_mixed_shapes_are_marked_for_review():
    shapes = _gdf(
        [_box(0, 0, 100, 20), _box(200, 0, 300, 20), _box(400, 0, 500, 20), _box(500, 0, 600, 20)],
        kind=["canal", "canal", "canal", "lake"],
        doubt=[None, "check_me", None, None],
    )
    parcels = _parcels(
        {
            "sure": _box(0, 20, 100, 50),
            "doubtful": _box(200, 20, 300, 50),
            "mixed": _box(450, 20, 550, 50),
            "mostly_one": _box(410, -30, 520, 0),
            "dry": _box(0, 500, 100, 600),
        }
    )
    s = {"locality": {"units": "metric"}}
    config = {"type_field": "kind", "review_field": "doubt"}
    out = enrich_df_frontage(parcels, shapes, "water", s, config).set_index("key")
    assert out["water_review"].to_dict() == {
        "sure": "NONE",
        "doubtful": "check_me",
        "mixed": "mixed_types",
        "mostly_one": "NONE",
        "dry": "NONE",
    }
    assert "water_review" in get_frontage_fields(
        {"data": {"process": {"enrich": {"frontage": {"water": config}}}}}, out
    )["categorical"]
    # without a review field, mixed types are still reported
    out = enrich_df_frontage(parcels, shapes, "water", s, {"type_field": "kind"}).set_index("key")
    assert out["water_review"].to_dict()["mixed"] == "mixed_types"
    assert out["water_review"].to_dict()["doubtful"] == "NONE"


def test_osm_downloads_are_retried_only_when_the_server_is_at_fault(monkeypatch):
    import requests
    from osmnx._errors import InsufficientResponseError, ResponseStatusCodeError

    from openavmkit.utilities import openstreetmap as osm

    waits = []
    monkeypatch.setattr(osm.time, "sleep", waits.append)

    failures = [
        ResponseStatusCodeError("'overpass-api.de' responded: 502 Bad Gateway"),
        InsufficientResponseError("'overpass.example' responded: 200 OK <html>error</html>"),
        requests.exceptions.ConnectionError("reset"),
    ]

    def flaky():
        if failures:
            raise failures.pop(0)
        return "data"

    assert osm.osm_download_with_retries(flaky, "water") == "data"
    assert waits == [15, 30, 60]

    def empty():
        waits.append("called")
        raise InsufficientResponseError("No matching features. Check query location, tags, and log.")

    waits.clear()
    with pytest.raises(InsufficientResponseError):
        osm.osm_download_with_retries(empty)
    assert waits == ["called"]  # nothing there is an answer, not a failure

    def down():
        raise ResponseStatusCodeError("504 Gateway Timeout")

    waits.clear()
    with pytest.raises(ResponseStatusCodeError):
        osm.osm_download_with_retries(down, attempts=3, first_wait=1)
    assert waits == [1, 2]

    def bug():
        raise KeyError("not the server's fault")

    waits.clear()
    with pytest.raises(KeyError):
        osm.osm_download_with_retries(bug)
    assert waits == []


def test_parcels_reached_through_another_are_marked_for_review():
    parcels = _parcels({"bank": _box(0, 20, 100, 25), "lot": _box(0, 25, 100, 60), "south": _box(0, -40, 100, 0)})
    s = {"locality": {"units": "metric"}}
    out = enrich_df_frontage(parcels, _gdf([CANAL]), "water", s, {}).set_index("key")
    assert out["water_frontage_m"].to_dict() == pytest.approx({"bank": 100, "lot": 100, "south": 100}, abs=1.5)
    assert out["water_review"].to_dict() == {"bank": "NONE", "lot": "behind_parcel", "south": "NONE"}
    out = enrich_df_frontage(parcels, _gdf([CANAL]), "water", s, {"through_depth": 0}).set_index("key")
    assert not out.loc["lot", "is_water"]


def test_stacked_units_each_get_the_frontage_of_their_shared_footprint():
    footprint = _box(0, 20, 60, 50)
    parcels = _parcels({"floor_1": footprint, "floor_2": footprint, "floor_3": footprint, "next_door": _box(60, 20, 100, 50)})
    out = calc_shape_frontage(parcels, _gdf([CANAL]), through_depth=0).set_index("key")
    for unit in ("floor_1", "floor_2", "floor_3"):
        assert out.loc[unit, "frontage"] == pytest.approx(60, abs=1.5)
        assert out.loc[unit, "through"] == 0
    assert out.loc["next_door", "frontage"] == pytest.approx(40, abs=1.5)


def test_common_land_shares_only_the_frontage_its_shapes_allow():
    # common land with a canal on one side and a pond on the other, and a building in the middle
    pond = _box(0, 120, 100, 160)
    parcels = _parcels({"common": _box(0, 20, 100, 120), "unit": _box(40, 60, 60, 80)})
    shapes = _gdf([CANAL, pond], kind=["canal", "lake"], share=[True, False])
    out = calc_shape_frontage(parcels, shapes, group_fields=["kind"], share_field="share")
    out = out.set_index(["key", "kind"])["frontage"]
    assert out[("common", "canal")] == pytest.approx(100, abs=1.5)
    assert out[("common", "lake")] == pytest.approx(100, abs=1.5)
    assert out[("unit", "canal")] == pytest.approx(100, abs=1.5)
    assert ("unit", "lake") not in out.index

    # with only the pond to front on, the unit gets nothing
    out = calc_shape_frontage(parcels, shapes.iloc[[1]], group_fields=["kind"], share_field="share")
    assert set(out["key"]) == {"common"}
    # and without the column, everything is shared
    out = calc_shape_frontage(parcels, shapes, group_fields=["kind"])
    assert out.set_index(["key", "kind"]).loc[("unit", "lake"), "frontage"] == pytest.approx(100, abs=1.5)

    with pytest.raises(ValueError, match="share"):
        calc_shape_frontage(parcels, shapes, share_field="missing")


def test_waterfront_shapes_share_every_type_but_lake_by_default():
    water = _gdf([_box(0, 0, 100, 100), _box(200, 0, 1200, 20)], water=["lake", "canal"]).assign(natural="water")
    shapes = build_waterfront_shapes(None, water).set_index("type")
    assert shapes["share"].to_dict() == {"lake": False, "canal": True}
    shapes = build_waterfront_shapes(None, water, share_types=["lake"]).set_index("type")
    assert shapes["share"].to_dict() == {"lake": True, "canal": False}


def test_units_inside_common_land_are_reached_through_it():
    # a condominium: common land on the canal, two buildings inside it, one behind the other
    parcels = _parcels(
        {
            "common": _box(0, 20, 100, 120),
            "front_a": _box(10, 40, 40, 60),  # 20 m back from the shore, across the common land
            "front_b": _box(10, 40, 40, 60),  # stacked on front_a
            "back": _box(10, 80, 40, 100),
            "outside": _box(100, 40, 130, 60),  # beside the common land, not in it
        }
    )
    out = calc_shape_frontage(
        parcels, _gdf([CANAL]), through_depth=0, share_common_land=False
    ).set_index("key")
    assert out.loc["common", "frontage"] == pytest.approx(100, abs=1.5)
    for unit in ("front_a", "front_b"):
        assert out.loc[unit, "frontage"] == pytest.approx(30, abs=1.5)
        assert out.loc[unit, "distance"] == pytest.approx(20, abs=0.01)
        assert out.loc[unit, "through"] == 0  # common land is not in the way of its own units
    assert "back" not in out.index
    assert "outside" not in out.index

    # the building no ray reaches still shares in the frontage of the land it stands on
    out = calc_shape_frontage(parcels, _gdf([CANAL])).set_index("key")
    assert out.loc["back", "frontage"] == pytest.approx(100, abs=1.5)
    assert out.loc["back", "shared"] == out.loc["back", "frontage"]
    assert out.loc["front_a", "frontage"] == pytest.approx(30, abs=1.5)  # its own
    assert out.loc["front_a", "shared"] == 0
    assert "outside" not in out.index
    s = {"locality": {"units": "metric"}}
    review = enrich_df_frontage(parcels, _gdf([CANAL]), "water", s, {}).set_index("key")["water_review"]
    assert review.to_dict() == {
        "common": "NONE", "front_a": "NONE", "front_b": "NONE", "back": "common_land", "outside": "NONE",
    }

    # an ordinary lot of the same depth in front does block: it does not contain them
    lots = _parcels({"front_lot": _box(0, 20, 100, 40), "behind": _box(10, 40, 40, 60)})
    assert "behind" not in calc_shape_frontage(lots, _gdf([CANAL])).set_index("key").index


def test_waterway_centerlines_fill_in_where_no_banks_are_mapped():
    water = _gdf([_box(0, 0, 400, 30)], water=["canal"])
    ways = _gdf(
        [
            _line((-200, 15), (600, 15)),  # runs down the canal polygon and on beyond both ends
            _line((0, 500), (400, 500)),
            _line((0, 900), (400, 900)),
            _line((0, 1_300), (400, 1_300)),
            _line((0, 1_700), (400, 1_700)),
        ],
        waterway=["canal", "ditch", "stream", "ditch", "dam"],
        tunnel=[None, None, "no", "culvert", None],
        name=["Long Canal", None, "Mill Creek", None, None],
    )
    shapes = build_waterfront_shapes(None, water, None, ways)
    lines = shapes[shapes.geom_type.str.contains("Line")]
    # the culvert and the dam are not water to front on
    assert sorted(lines["type"]) == ["ditch", "ditch", "river"]
    assert set(lines["sides"]) == {"both"}
    assert lines.set_index("type").loc["river", "name"] == "Mill Creek"
    # of the canal's line, only what lies beyond its polygon is kept
    beyond = lines[lines["name"] == "Long Canal"].geometry.iloc[0]
    assert beyond.length == pytest.approx(400 - 2 * 10, abs=1)
    assert not beyond.intersects(_box(0, 0, 400, 30))

    # a ditch runs between two lots, and along the middle of a third
    parcels = _parcels(
        {"north": _box(0, 503, 100, 540), "south": _box(50, 460, 150, 497), "astride": _box(200, 480, 260, 520)}
    )
    out = calc_shape_frontage(
        parcels, shapes, group_fields=["type"], line_sides="left", line_sides_field="sides"
    ).set_index("key")
    assert out["type"].eq("ditch").all()
    assert out.loc["north", "frontage"] == pytest.approx(100, abs=1.5)
    assert out.loc["south", "frontage"] == pytest.approx(100, abs=1.5)
    assert out.loc["astride", "frontage"] == pytest.approx(60, abs=1.5)  # once, not twice

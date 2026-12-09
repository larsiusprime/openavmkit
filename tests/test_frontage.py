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
    # the canal itself is a parcel (a right-of-way, a submerged lot)
    parcels = _parcels({"canal_parcel": _box(-1, -1, 101, 21), "lot": _box(0, 21, 50, 50)})
    f = _frontage(calc_shape_frontage(parcels, _gdf([CANAL])))
    assert "canal_parcel" not in f
    assert f["lot"] == pytest.approx(50, abs=1.5)

    # with the rule off, the water parcel is the first thing every ray meets
    f = _frontage(calc_shape_frontage(parcels, _gdf([CANAL]), max_overlap_frac=1.0))
    assert "lot" not in f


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
    assert list(out.columns) == ["key", "kind", "name", "frontage", "distance"]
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
    assert list(out.columns) == ["key", "frontage", "distance"]
    assert calc_shape_frontage(parcels, _gdf([])).empty


# ---- the settings-driven enrichment (data.process.enrich.frontage) ----

from openavmkit.data import _enrich_df_frontage, enrich_df_frontage
from openavmkit.utilities.settings import (
    get_fields_boolean,
    get_fields_categorical,
    get_fields_land,
    get_fields_numeric,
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
    assert new == ["is_water", "water_frontage_ft"]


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

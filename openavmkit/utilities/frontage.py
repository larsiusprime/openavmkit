"""
Frontage of parcels along arbitrary shapes.

Generalizes the ray-casting idea behind the street frontage enrichment
(``data.process.enrich.streets``) from road centerlines to any set of shapes: a
water body, a coastline, a park, a golf course. Sample points are laid along each
shape's perimeter, a short ray is cast from each one away from the shape, and the
first parcel a ray meets is credited with that sample's share of the perimeter. A
parcel's frontage on the shape is the length of perimeter credited to it.

Because only the *first* parcel along a ray is credited, a parcel sitting behind
another one gets nothing, and a gap between the shape's edge and the parcel's edge
(a seawall, a beach, an imprecisely drawn shoreline) is bridged as long as it is
shorter than the ray.
"""

import geopandas as gpd
import numpy as np
import pandas as pd
import pyproj
import shapely
from shapely.geometry.polygon import orient
from shapely.strtree import STRtree

from openavmkit.utilities.geometry import get_crs_from_lat_lon

_POLYGON_TYPES = ["Polygon", "MultiPolygon"]
_LINE_TYPES = ["LineString", "MultiLineString", "LinearRing"]

# How far past a polygon's edge to probe when deciding whether that edge is shared
# with a neighboring shape (meters).
_EDGE_PROBE = 0.05
# Parcels a ray enters within this many meters of each other are entered at the same place.
_SAME_PLACE = 0.05
# A parcel lies inside another if this much of it does, and the other is this much bigger.
_HOST_MIN_INSIDE = 0.9
_HOST_MIN_RATIO = 1.5
# Frontage in meters below which a parcel is given that of the parcel containing it.
_OWN_FRONTAGE = 3.0


def calc_shape_frontage(
    parcels: gpd.GeoDataFrame,
    shapes: gpd.GeoDataFrame,
    key: str = "key",
    group_fields: list[str] | None = None,
    spacing: float = 1.0,
    max_ray_length: float = 25.0,
    min_frontage: float = 0.0,
    max_overlap_frac: float = 0.5,
    close_gaps: float = 0.5,
    line_sides: str = "both",
    ray_length_field: str | None = None,
    chunk_size: int = 250_000,
    through_depth: float = 15.0,
    share_common_land: bool = True,
    line_sides_field: str | None = None,
    share_field: str | None = None,
) -> pd.DataFrame:
    """Measure how much of each parcel fronts on a set of shapes.

    Polygon shapes cast rays outward from their perimeter (holes included, so an
    island's parcels front on the lake around it). Line shapes cast rays to both
    sides, unless ``line_sides`` says otherwise. Each ray credits the first parcel it
    meets, so a parcel behind another one gets no frontage, and a parcel the shape's
    edge runs through is credited directly.

    One parcel behind another does get frontage where the one in front is only a
    strip along the shore: a lake bank, a seawall or a beach held in common, with
    the lots that look onto the water lying just behind it. A ray that has entered its
    first parcel also credits the next, if it reaches it within ``through_depth``.

    Parcels that overlap are not in each other's way. Condominium units stacked on
    one footprint are all entered at the same place, and each is credited in full
    with the frontage of the footprint they share. A parcel that contains others (the
    common land of a condominium, with its units' footprints inside it) is credited
    itself, and does not stand between the shape and the parcels inside it. Parcels
    inside it that no ray reaches (a building set well back, or behind another) share
    in its frontage all the same, as its units share in the land: with
    ``share_common_land``, each is given the frontage of the parcel that contains it.

    Parameters
    ----------
    parcels : gpd.GeoDataFrame
        Parcels, with a ``key`` column and polygon geometry. Must have a CRS.
    shapes : gpd.GeoDataFrame
        The shapes to measure frontage along: polygons, lines, or both. Points are
        ignored. Must have a CRS.
    key : str, optional
        Name of the parcel key column. Default is "key".
    group_fields : list[str] or None, optional
        Columns of ``shapes`` to break frontage out by (a name, a type). The result
        has one row per parcel per distinct combination. With None, one row per parcel.
    spacing : float, optional
        Distance in meters between sample points along the perimeter. Default is 1.0.
    max_ray_length : float, optional
        Length in meters of each ray: the widest gap between a shape's edge and a
        parcel's edge that still counts as fronting. Default is 25.0.
    min_frontage : float, optional
        Frontage in meters below which a parcel's row is dropped, to discard corners
        that a ray or two merely clipped. Default is 0.0 (keep everything).
    max_overlap_frac : float, optional
        A parcel with more than this fraction of its area inside the polygon shapes is
        treated as part of the shape (a parcel that *is* the canal, a lot platted out
        into the lake): it is credited with the shore that lies within it, but rays
        pass through it to the parcels behind as if it were not there. Default is 0.5.
        Set to 1.0 to disable.
    close_gaps : float, optional
        Polygons closer together than about twice this many meters are treated as
        touching, so the sliver between two imperfectly matched pieces of the same
        water body is not mistaken for shore. Lines within this distance of a polygon
        are dropped as duplicates of its edge. Default is 0.5.
    line_sides : str, optional
        Which side of line shapes to cast rays to: "both" (the default), or "left" or
        "right" of the direction each line is drawn in. Use one side for lines that
        are drawn with a known side facing the parcels (an OpenStreetMap coastline has
        land on its left), so that a ray is not cast across a narrow channel onto the
        parcels of the far bank.
    ray_length_field : str or None, optional
        A column of ``shapes`` giving each shape its own ray length in meters, for
        when some shapes sit further from their parcels than others (an open beach
        against a seawalled canal). Shapes with no value use ``max_ray_length``.
    chunk_size : int, optional
        Number of rays to intersect at a time. Lower it to use less memory.
    through_depth : float, optional
        How deep, in meters along the ray, the first parcel a ray enters may be for
        the ray to carry on and credit the parcel behind it as well. Both are
        credited. Default is 15.0. Set to 0 for rays to stop at the first parcel.
    share_common_land : bool, optional
        Whether a parcel with no frontage of its own, lying inside a larger parcel
        that has some, is given that parcel's frontage. Default is True.
    line_sides_field : str or None, optional
        A column of ``shapes`` giving each line its own ``line_sides``, for shapes
        that mix lines drawn with a known side facing the parcels (a coastline) with
        lines that have parcels on both sides (the centerline of a ditch). Shapes
        with no value use ``line_sides``.
    share_field : str or None, optional
        A column of ``shapes`` saying, true or false, whether frontage on each shape
        is passed on by ``share_common_land``, for when that holds for some shapes
        and not others (the units of a building on the bay share its shore; the lots
        of a subdivision do not all front on its pond). Shapes with no value are
        shared.

    Returns
    -------
    pd.DataFrame
        One row per parcel (per group, if ``group_fields`` is given) that fronts on
        the shapes, with columns:

        - ``key`` (named as ``key``)
        - each of ``group_fields``
        - ``frontage``: meters of perimeter credited to the parcel
        - ``distance``: meters from the perimeter to the parcel at its closest ray
          (0 where the edge touches or runs through the parcel)
        - ``through``: how many of the meters of ``frontage`` were reached through
          another parcel
        - ``shared``: how many of the meters of ``frontage`` are not the parcel's
          own, but those of the parcel that contains it

        Parcels with no frontage are absent.
    """
    if line_sides not in ("both", "left", "right"):
        raise ValueError(f'line_sides must be "both", "left" or "right", not "{line_sides}".')
    group_fields = list(group_fields or [])
    out_cols = [key] + group_fields + ["frontage", "distance", "through", "shared"]
    empty = pd.DataFrame(columns=out_cols)

    if parcels is None or shapes is None or len(parcels) == 0 or len(shapes) == 0:
        return empty
    if parcels.crs is None or shapes.crs is None:
        raise ValueError("Both parcels and shapes need a CRS to measure frontage.")
    for field in group_fields:
        if field not in shapes.columns:
            raise ValueError(f'Shapes have no "{field}" column to group frontage by.')

    crs = _local_crs(parcels)

    par = parcels[[key, parcels.geometry.name]].copy()
    par = par[par.geometry.notna() & ~par.geometry.is_empty].to_crs(crs)
    par = par[par.geometry.area > 0].reset_index(drop=True)
    par = par.set_geometry(_make_valid(par.geometry.values), crs=crs)
    if len(par) == 0:
        return empty

    if ray_length_field is not None and ray_length_field not in shapes.columns:
        raise ValueError(f'Shapes have no "{ray_length_field}" column of ray lengths.')
    if line_sides_field is not None and line_sides_field not in shapes.columns:
        raise ValueError(f'Shapes have no "{line_sides_field}" column of line sides.')
    if share_field is not None and share_field not in shapes.columns:
        raise ValueError(f'Shapes have no "{share_field}" column of what to share.')
    extra = [
        f
        for f in dict.fromkeys((ray_length_field, line_sides_field, share_field))
        if f and f not in group_fields
    ]
    shp = shapes[group_fields + extra + [shapes.geometry.name]].copy()
    shp = shp[shp.geometry.notna() & ~shp.geometry.is_empty].to_crs(crs)
    shp["geometry_"] = _make_valid(shp.geometry.values)
    shp = shp.set_geometry("geometry_").explode(index_parts=False).reset_index(drop=True)

    polys = shp[shp.geometry.geom_type.isin(_POLYGON_TYPES)].reset_index(drop=True)
    lines = shp[shp.geometry.geom_type.isin(_LINE_TYPES)].reset_index(drop=True)
    if len(polys) == 0 and len(lines) == 0:
        return empty

    parcel_geoms = np.asarray(par.geometry.values)
    see_through = np.zeros(len(parcel_geoms), dtype=bool)
    union = None
    union_test = None
    if len(polys) > 0:
        union = shapely.union_all(polys.geometry.values)
        union_test = union
        if close_gaps > 0:
            union_test = shapely.buffer(union, close_gaps)
        shapely.prepare(union_test)
        see_through = _parcels_inside(parcel_geoms, polys.geometry.values, max_overlap_frac)

    parts = []
    if len(polys) > 0:
        parts.append(_polygon_samples(polys.geometry.values, spacing, union_test, close_gaps))
    if len(lines) > 0:
        sides = pd.Series(line_sides, index=lines.index, dtype=object)
        if line_sides_field is not None:
            given = lines[line_sides_field]
            sides = given.where(given.isin(["both", "left", "right"]), line_sides)
        for side in ("both", "left", "right"):
            which = np.flatnonzero(sides.values == side)
            if len(which) > 0:
                parts.append(
                    _line_samples(lines.geometry.values[which], spacing, union_test, which + len(polys), side)
                )
    # each part numbers its sample points from 0: make the numbers distinct overall
    offset = 0
    for part in parts:
        part["point"] = part["point"] + offset
        offset += len(part["point"])
    samples = {
        k: np.concatenate([p[k] for p in parts])
        for k in ("xy", "normal", "weight", "src", "point")
    }
    if len(samples["weight"]) == 0:
        return empty

    ray_length = max_ray_length
    if ray_length_field is not None:
        # polygons come first in `src`, lines after them (see _line_samples)
        lengths = pd.concat([polys[ray_length_field], lines[ray_length_field]], ignore_index=True)
        lengths = pd.to_numeric(lengths, errors="coerce").fillna(max_ray_length).values
        ray_length = lengths[samples["src"]]
    hosts = _parcel_hosts(parcel_geoms)
    hit_ray, hit_parcel, hit_dist, hit_through = _cast_rays(
        samples["xy"], samples["normal"], parcel_geoms, ray_length, chunk_size,
        through_depth, see_through, hosts,
    )
    if len(hit_ray) == 0:
        return empty

    df = pd.DataFrame(
        {
            "_parcel": hit_parcel,
            "_point": samples["point"][hit_ray],
            "_src": samples["src"][hit_ray],
            "frontage": samples["weight"][hit_ray],
            "distance": hit_dist,
        }
    )
    df["through"] = df["frontage"].where(hit_through, 0.0)
    df["_shareable"] = df["frontage"]
    if share_field is not None:
        # polygons come first in `src`, lines after them (see _line_samples)
        given = pd.concat([polys[share_field], lines[share_field]], ignore_index=True)
        kept_back = given.notna().values & ~given.fillna(True).astype(bool).values
        df["_shareable"] = df["frontage"].where(~kept_back[df["_src"].values], 0.0)
    # a line running through a parcel reaches it from both sides: count that stretch once
    df = df.sort_values("distance").drop_duplicates(["_point", "_parcel"])
    by = ["_parcel"]
    if group_fields:
        # polygons come first in `src`, lines after them (see _line_samples)
        attrs = pd.concat([polys[group_fields], lines[group_fields]], ignore_index=True)
        for field in group_fields:
            df[field] = attrs[field].values[df["_src"].values]
        by += group_fields
    agg = (
        df.groupby(by, dropna=False, sort=True)
        .agg(
            frontage=("frontage", "sum"),
            distance=("distance", "min"),
            through=("through", "sum"),
            _shareable=("_shareable", "sum"),
        )
        .reset_index()
    )
    agg["shared"] = 0.0
    if share_common_land and len(hosts) > 0:
        agg = _share_host_frontage(agg, hosts, shapely.area(parcel_geoms))
    agg[key] = par[key].values[agg["_parcel"].values]
    agg = agg[agg["frontage"] >= min_frontage]
    return agg[out_cols].reset_index(drop=True)


def _local_crs(gdf: gpd.GeoDataFrame) -> pyproj.CRS:
    """A conformal CRS in meters centered on the data, from its bounds."""
    minx, miny, maxx, maxy = gdf.total_bounds
    to_latlon = pyproj.Transformer.from_crs(gdf.crs, "EPSG:4326", always_xy=True)
    lon, lat = to_latlon.transform((minx + maxx) / 2, (miny + maxy) / 2)
    return get_crs_from_lat_lon(lat, lon, "conformal")


def _make_valid(geoms: np.ndarray) -> np.ndarray:
    geoms = np.array(geoms, dtype=object)
    bad = ~shapely.is_valid(geoms)
    if bad.any():
        geoms[bad] = shapely.make_valid(geoms[bad])
    return geoms


def _parcels_inside(
    parcel_geoms: np.ndarray, poly_geoms: np.ndarray, max_overlap_frac: float
) -> np.ndarray:
    """Which parcels lie mostly inside the polygons."""
    inside = np.zeros(len(parcel_geoms), dtype=bool)
    if max_overlap_frac >= 1.0:
        return inside
    # query with the (few, large) polygons so that it is they that get prepared: testing
    # every parcel against an unprepared county-sized polygon is far slower
    tree = STRtree(parcel_geoms)
    poly_i, par_i = tree.query(poly_geoms, predicate="intersects")
    if len(par_i) == 0:
        return inside
    inter = shapely.area(shapely.intersection(parcel_geoms[par_i], poly_geoms[poly_i]))
    covered = np.zeros(len(parcel_geoms))
    np.add.at(covered, par_i, inter)
    return covered > max_overlap_frac * shapely.area(parcel_geoms)


def _sample_vertices(geoms: np.ndarray, spacing: float, closed: bool) -> dict:
    """Lay sample points along lines or rings, with a tangent and a length for each.

    Each sample's ``weight`` is the stretch of line nearer to it than to its
    neighbors, so the weights of one geometry add up to its length.
    """
    dense = shapely.segmentize(geoms, spacing)
    xy, src = shapely.get_coordinates(dense, return_index=True)
    n = len(xy)
    if n == 0:
        return {"xy": xy, "tangent": xy, "weight": np.zeros(0), "src": src}

    idx = np.arange(n)
    is_start = np.r_[True, src[1:] != src[:-1]]
    is_end = np.r_[src[1:] != src[:-1], True]
    start_of = np.maximum.accumulate(np.where(is_start, idx, 0))
    end_of = np.minimum.accumulate(np.where(is_end, idx, n)[::-1])[::-1]

    prev_i = np.where(is_start, idx, idx - 1)
    next_i = np.where(is_end, idx, idx + 1)
    if closed:
        # a ring repeats its first point as its last: wrap past the repeat, and drop it below
        prev_i = np.where(is_start, end_of - 1, prev_i)
        next_i = np.where(is_end, start_of + 1, next_i)

    d_prev = np.hypot(*(xy - xy[prev_i]).T)
    d_next = np.hypot(*(xy[next_i] - xy).T)
    tangent = xy[next_i] - xy[prev_i]
    keep = np.hypot(*tangent.T) > 0
    if closed:
        keep &= ~is_end
    return {
        "xy": xy[keep],
        "tangent": tangent[keep],
        "weight": ((d_prev + d_next) / 2)[keep],
        "src": src[keep],
    }


def _unique_segments(
    line_geoms: np.ndarray, directed: bool, max_length: float | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Break lines into their straight segments, keeping one of any that coincide.

    The same line turns up twice in real data (a way listed twice, two features
    sharing a stretch), and each copy would otherwise be credited as frontage.
    Returns each segment's start, its end, and the index of the line it came from.
    With ``directed``, a segment and its reverse are different segments.
    """
    if max_length is not None:
        line_geoms = shapely.segmentize(line_geoms, max_length)
    xy, src = shapely.get_coordinates(line_geoms, return_index=True)
    joined = src[1:] == src[:-1]
    a, b, src = xy[:-1][joined], xy[1:][joined], src[:-1][joined]
    keep = np.hypot(*(b - a).T) > 0
    a, b, src = a[keep], b[keep], src[keep]
    ends = np.round(np.hstack([a, b]), 2)
    if not directed:
        flip = (ends[:, 0] > ends[:, 2]) | ((ends[:, 0] == ends[:, 2]) & (ends[:, 1] > ends[:, 3]))
        ends[flip] = ends[flip][:, [2, 3, 0, 1]]
    _, first = np.unique(ends, axis=0, return_index=True)
    first.sort()
    return a[first], b[first], src[first]


def _unit(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.hypot(*vectors.T)[:, None]


def _polygon_samples(
    poly_geoms: np.ndarray, spacing: float, union_test, close_gaps: float
) -> dict:
    """Sample polygon perimeters, with a normal pointing away from the polygon."""
    # exterior counter-clockwise and holes clockwise puts the polygon on the left of
    # every ring, so "away from it" is always to the right of the direction of travel
    oriented = np.array([orient(g, 1.0) for g in poly_geoms], dtype=object)
    rings, ring_src = shapely.get_rings(oriented, return_index=True)
    s = _sample_vertices(rings, spacing, closed=True)
    t = _unit(s["tangent"])
    normal = np.column_stack([t[:, 1], -t[:, 0]])
    src = ring_src[s["src"]]
    xy, weight = s["xy"], s["weight"]

    # An edge with another of the shapes on its far side is not perimeter: it is a seam
    # between two pieces of one body (OSM maps a long canal or river as several polygons).
    probe = xy + normal * (_EDGE_PROBE + 2 * close_gaps)
    exposed = ~shapely.contains_xy(union_test, probe[:, 0], probe[:, 1])
    return {
        "xy": xy[exposed],
        "normal": normal[exposed],
        "weight": weight[exposed],
        "src": src[exposed],
        "point": np.arange(int(exposed.sum())),
    }


def _line_samples(
    line_geoms: np.ndarray, spacing: float, union_test, src_ids: np.ndarray, sides: str = "both"
) -> dict:
    """Sample lines, once for each side asked for, skipping stretches a polygon already covers.

    ``src_ids`` is the id to report for each line. The two rays cast from one point
    share a ``point`` number, so that a parcel both of them reach is counted once.
    """
    a, b, seg_src = _unique_segments(line_geoms, directed=sides != "both")
    s = _sample_vertices(shapely.linestrings(np.stack([a, b], axis=1)), spacing, closed=False)
    xy, weight, src = s["xy"], s["weight"], np.asarray(src_ids)[seg_src[s["src"]]]
    t = _unit(s["tangent"]) if len(xy) else s["tangent"]
    if union_test is not None and len(xy):
        outside = ~shapely.contains_xy(union_test, xy[:, 0], xy[:, 1])
        xy, t, weight, src = xy[outside], t[outside], weight[outside], src[outside]
    left = np.column_stack([-t[:, 1], t[:, 0]])
    normals = {"both": [left, -left], "left": [left], "right": [-left]}[sides]
    n = len(normals)
    return {
        "xy": np.concatenate([xy] * n),
        "normal": np.concatenate(normals),
        "weight": np.concatenate([weight] * n),
        "src": np.concatenate([src] * n),
        "point": np.tile(np.arange(len(xy)), n),
    }


def _cast_rays(
    origins: np.ndarray,
    normals: np.ndarray,
    parcel_geoms: np.ndarray,
    max_ray_length: float | np.ndarray,
    chunk_size: int,
    through_depth: float = 0.0,
    see_through: np.ndarray | None = None,
    hosts: pd.DataFrame | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Find the parcels each ray reaches.

    A ray reaches a parcel if no other parcel stands in its way, or if just one does
    and the ray enters the parcel within ``through_depth`` of entering that one. Not
    in the way of a parcel are: parcels the ray enters at the same place as it (units
    stacked on one footprint), parcels that contain it (``hosts``: rows of ``parcel``
    and the ``host`` it lies inside), and parcels marked ``see_through``.

    Returns one entry per ray and parcel reached: the index of the ray, the index of
    the parcel, the distance from the ray's origin to where it enters the parcel, and
    whether it got there through another parcel.
    """
    n = len(origins)
    lengths = np.broadcast_to(np.asarray(max_ray_length, dtype=float), (n,))
    tree = STRtree(parcel_geoms)
    found = []

    for start in range(0, n, chunk_size):
        o = origins[start : start + chunk_size]
        ends = o + normals[start : start + chunk_size] * lengths[start : start + chunk_size, None]
        rays = shapely.linestrings(np.stack([o, ends], axis=1))
        ray_i, par_i = tree.query(rays, predicate="intersects")
        if len(ray_i) == 0:
            continue
        inter = shapely.intersection(rays[ray_i], parcel_geoms[par_i])
        # a ray can cross one parcel in several pieces, in any order: take the nearest point
        xy, pair = shapely.get_coordinates(inter, return_index=True)
        if len(xy) == 0:
            continue
        dist = np.hypot(*(xy - o[ray_i[pair]]).T)
        hits = pd.DataFrame({"ray": ray_i[pair], "parcel": par_i[pair], "dist": dist})
        hits = hits.groupby(["ray", "parcel"], as_index=False, sort=False)["dist"].min()
        hits = hits.sort_values(["ray", "dist", "parcel"], ignore_index=True)
        ray, d = hits["ray"].values, hits["dist"].values
        solid = np.ones(len(hits), dtype=bool)
        if see_through is not None:
            solid = ~see_through[hits["parcel"].values]

        # For each hit: how many solid parcels the ray entered before it, and the sum
        # of the distances at which it did. Parcels entered at the same place form one
        # step, and do not count as before one another.
        new_ray = np.r_[True, ray[1:] != ray[:-1]]
        new_step = new_ray | np.r_[True, np.diff(d) > _SAME_PLACE]
        step_start = np.flatnonzero(new_step)[np.cumsum(new_step) - 1]
        ray_start = np.flatnonzero(new_ray)[np.cumsum(new_ray) - 1]
        count = np.r_[0, np.cumsum(solid)]
        total = np.r_[0.0, np.cumsum(np.where(solid, d, 0.0))]
        in_way = count[step_start] - count[ray_start]
        in_way_dist = total[step_start] - total[ray_start]

        if hosts is not None and len(hosts) > 0:
            # take out of the way the parcels that contain this one
            hits["row"] = np.arange(len(hits))
            hits["solid"] = solid
            inner = hits[["ray", "parcel", "dist", "row"]].merge(hosts, on="parcel")
            inner = inner.merge(
                hits[["ray", "parcel", "dist", "solid"]].rename(
                    columns={"parcel": "host", "dist": "host_dist", "solid": "host_solid"}
                ),
                on=["ray", "host"],
            )
            inner = inner[inner["host_solid"] & (inner["host_dist"] < inner["dist"] - _SAME_PLACE)]
            np.subtract.at(in_way, inner["row"].values, 1)
            np.subtract.at(in_way_dist, inner["row"].values, inner["host_dist"].values)
            hits = hits.drop(columns=["row", "solid"])

        behind_one = (in_way == 1) & (through_depth > 0) & (d - in_way_dist <= through_depth)
        hits["through"] = in_way > 0
        hits = hits[(in_way == 0) | behind_one]
        hits["ray"] += start
        found.append(hits)

    if not found:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty, np.empty(0), np.empty(0, dtype=bool)
    hits = pd.concat(found, ignore_index=True)
    return hits["ray"].values, hits["parcel"].values, hits["dist"].values, hits["through"].values


def _share_host_frontage(agg: pd.DataFrame, hosts: pd.DataFrame, area: np.ndarray) -> pd.DataFrame:
    """Give parcels with no real frontage of their own that of the parcel they lie in:
    the smallest one that has some to share, where they lie in several."""
    total = agg.groupby("_parcel")[["frontage", "_shareable"]].sum()
    fronting = total.index[total["frontage"] >= _OWN_FRONTAGE]
    sharing = total.index[total["_shareable"] >= _OWN_FRONTAGE]
    pairs = hosts[hosts["host"].isin(sharing) & ~hosts["parcel"].isin(fronting)]
    if len(pairs) == 0:
        return agg
    pairs = pairs.assign(host_area=area[pairs["host"].values])
    pairs = pairs.sort_values("host_area").drop_duplicates("parcel")
    given = pairs[["parcel", "host"]].merge(agg[agg["_shareable"] > 0], left_on="host", right_on="_parcel")
    given["frontage"] = given["_shareable"]
    given["_parcel"] = given["parcel"]
    given["shared"] = given["frontage"]
    given["through"] = 0.0
    own = agg[~agg["_parcel"].isin(pairs["parcel"])]
    return pd.concat([own, given[agg.columns]], ignore_index=True)


def _parcel_hosts(parcel_geoms: np.ndarray) -> pd.DataFrame:
    """Which parcels lie inside which larger ones: a condominium's units inside its
    common land. Returns rows of ``parcel`` and ``host``, as indices."""
    area = shapely.area(parcel_geoms)
    tree = STRtree(parcel_geoms)
    inner, host = tree.query(shapely.point_on_surface(parcel_geoms), predicate="within")
    bigger = area[host] >= _HOST_MIN_RATIO * area[inner]
    inner, host = inner[bigger], host[bigger]
    if len(inner) > 0:
        shared = shapely.area(shapely.intersection(parcel_geoms[inner], parcel_geoms[host]))
        inside = shared >= _HOST_MIN_INSIDE * area[inner]
        inner, host = inner[inside], host[inside]
    return pd.DataFrame({"parcel": inner, "host": host})


_M_TO_FT = 3.28084

NO_FRONTAGE = "NONE"
UNNAMED = "UNNAMED"
NO_REVIEW = "NONE"
MIXED_TYPES = "mixed_types"
BEHIND_PARCEL = "behind_parcel"
COMMON_LAND = "common_land"


def summarize_shape_frontage(
    frontage: pd.DataFrame,
    stem: str,
    unit: str = "ft",
    types: list[str] | None = None,
    type_field: str | None = None,
    name_field: str | None = None,
    min_frontage: float = 3.0,
    key: str = "key",
    review_field: str | None = None,
    review_share: float = 0.5,
    mixed_share: float = 1 / 3,
) -> pd.DataFrame:
    """Turn the output of :func:`calc_shape_frontage` into one row of columns per parcel.

    Parameters
    ----------
    frontage : pd.DataFrame
        Output of :func:`calc_shape_frontage`, grouped by ``type_field`` and/or
        ``name_field`` if those are given.
    stem : str
        What to call the columns: see Returns.
    unit : str, optional
        "ft" or "m": the unit to report frontage in. Default is "ft".
    types : list[str] or None, optional
        Every type that should get a column, whether or not any parcel fronts on it.
    type_field : str or None, optional
        Column of ``frontage`` holding each feature's type.
    name_field : str or None, optional
        Column of ``frontage`` holding each feature's name.
    min_frontage : float, optional
        Total frontage in meters below which a parcel is treated as not fronting at
        all. Default is 3.0.
    key : str, optional
        Name of the parcel key column. Default is "key".
    review_field : str or None, optional
        Column of ``frontage`` saying why a feature's type is in doubt, missing where
        it is not.
    review_share : float, optional
        Share of a parcel's frontage on its main type that must come from doubtful
        features for the parcel to be marked for review. Default is 0.5.
    mixed_share : float, optional
        Share of a parcel's frontage that a second type must have for the parcel to be
        marked for review as fronting on mixed types. Default is 1/3.

    Returns
    -------
    pd.DataFrame
        One row per fronting parcel, with columns:

        - ``key``
        - ``<stem>_frontage_<unit>``: total frontage
        - ``<stem>_<type>_<unit>``: frontage on each type (with ``type_field``)
        - ``<stem>_type``: the type the parcel has the most frontage on (with ``type_field``)
        - ``<stem>_name``: the name of the feature the parcel has the most frontage on
          (with ``name_field``)
        - ``<stem>_review``: why the parcel deserves a second look, or "NONE":
          "common_land" if at least ``review_share`` of its frontage is that of
          the parcel containing it, else "behind_parcel" if as much was reached
          through another parcel, else the reason given by the doubtful features it
          mostly fronts on, else "mixed_types".
    """
    mult = _M_TO_FT if unit == "ft" else 1.0
    col_total = f"{stem}_frontage_{unit}"
    df = frontage.copy()

    total = df.groupby(key)["frontage"].sum()
    total = total[total >= min_frontage]
    df = df[df[key].isin(total.index)]
    out = pd.DataFrame({col_total: total * mult})

    if type_field is not None:
        by_type = df.groupby([key, type_field])["frontage"].sum()
        wide = by_type.unstack(type_field)
        for t in sorted(set(types or []) | set(wide.columns)):
            col = wide[t] if t in wide.columns else 0.0
            out[f"{stem}_{t}_{unit}"] = col
            out[f"{stem}_{t}_{unit}"] = out[f"{stem}_{t}_{unit}"].fillna(0.0) * mult
        top = by_type.reset_index().sort_values("frontage", ascending=False)
        out[f"{stem}_type"] = top.drop_duplicates(key).set_index(key)[type_field]

    review = pd.Series(NO_REVIEW, index=out.index, dtype=object)
    main = df
    if type_field is not None:
        per_parcel = by_type.groupby(level=0)
        second = per_parcel.sum() - per_parcel.max()
        mixed = second.reindex(out.index).fillna(0.0) >= mixed_share * total.reindex(out.index)
        review[mixed.values] = MIXED_TYPES
        main = df[df[type_field].values == out[f"{stem}_type"].reindex(df[key]).values]
    if review_field is not None:
        main_total = main.groupby(key)["frontage"].sum()
        doubt = main[main[review_field].notna()]
        flagged = doubt.groupby(key)["frontage"].sum()
        flagged = flagged[flagged >= review_share * main_total.reindex(flagged.index)]
        by_reason = doubt.groupby([key, review_field])["frontage"].sum().reset_index()
        reason = (
            by_reason.sort_values("frontage", ascending=False)
            .drop_duplicates(key)
            .set_index(key)[review_field]
        )
        review[flagged.index] = reason.reindex(flagged.index).values
    if "through" in df.columns:
        through = df.groupby(key)["through"].sum().reindex(out.index).fillna(0.0)
        review[(through >= review_share * total.reindex(out.index)).values] = BEHIND_PARCEL
    if "shared" in df.columns:
        shared = df.groupby(key)["shared"].sum().reindex(out.index).fillna(0.0)
        review[(shared >= review_share * total.reindex(out.index)).values] = COMMON_LAND
    out[f"{stem}_review"] = review

    if name_field is not None:
        df[name_field] = df[name_field].fillna(UNNAMED)
        by_name = df.groupby([key, name_field])["frontage"].sum().reset_index()
        top = by_name.sort_values("frontage", ascending=False)
        out[f"{stem}_name"] = top.drop_duplicates(key).set_index(key)[name_field]

    return out.rename_axis(key).reset_index()


OCEAN = "ocean"
BAY = "bay"
CANAL = "canal"

# Directions, in degrees off the seaward normal, in which openness is probed.
_FAN = np.radians([-60, -40, -20, 0, 20, 40, 60])
_FAN_CENTER = [2, 3, 4]
_OPEN_RUN = 10


def classify_coastline(
    coastline: gpd.GeoDataFrame,
    canal_max_width: float = 100.0,
    ocean_min_fetch: float = 20_000.0,
    ocean_share: float = 0.5,
    segment_length: float = 20.0,
    crs: pyproj.CRS | None = None,
) -> gpd.GeoDataFrame:
    """Cut a coastline into short pieces and say what kind of water each one faces.

    A coastline separates land from tidal water, but says nothing about *which* water:
    the open sea, a sheltered bay, or a canal dredged in from it are all the same line.
    They are told apart here by how open the water in front of each piece is. From each
    piece a fan of rays is cast seaward, and each ray is followed until it meets land
    (another stretch of coastline):

    - **canal**: the far shore straight ahead is no more than ``canal_max_width`` away.
    - **ocean**: at least ``ocean_share`` of the rays travel ``ocean_min_fetch`` without
      meeting land. A ray that leaves the extent of the coastline counts as not meeting
      land, so the coastline should extend ``ocean_min_fetch`` beyond the area of
      interest, or enclosed water near its edge will look open.
    - **bay**: everything else: bays, sounds, harbors, tidal rivers wider than a canal.

    Parameters
    ----------
    coastline : gpd.GeoDataFrame
        Coastline, drawn in the OpenStreetMap convention: land on the left of the
        direction of travel, water on the right. Closed ways that were turned into
        polygons (islands) are read as their outlines.
    canal_max_width : float, optional
        Widest water, in meters, that is still a canal. Default is 100.
    ocean_min_fetch : float, optional
        Distance in meters a ray must travel over open water for it to count as facing
        the open sea. Default is 20,000.
    ocean_share : float, optional
        Share of a piece's rays that must be open for the piece to be ocean. Default is 0.5.
    segment_length : float, optional
        Longest piece to cut the coastline into, in meters. Default is 20.
    crs : pyproj.CRS or None, optional
        Projected CRS in meters to work in. Default is a local one for the coastline.

    Returns
    -------
    gpd.GeoDataFrame
        One row per piece of coastline, in ``crs``, each a two-point line drawn in the
        coastline's own direction (land on the left), with columns ``type`` ("ocean",
        "bay" or "canal"), ``width`` (meters of water straight ahead; infinite
        where no land was met) and ``open_share`` (the share of rays that were open;
        missing for canals, which are not looked at that far).
    """
    crs = crs or _local_crs(coastline)
    geoms = np.asarray(coastline.geometry.to_crs(crs).values)
    geoms = geoms[~(shapely.is_missing(geoms) | shapely.is_empty(geoms))]
    is_area = np.isin(shapely.get_type_id(geoms), [3, 6])
    geoms[is_area] = shapely.boundary(geoms[is_area])
    geoms = shapely.get_parts(geoms)
    geoms = geoms[np.isin(shapely.get_type_id(geoms), [1, 2])]
    if len(geoms) == 0:
        return gpd.GeoDataFrame({"type": [], "width": [], "open_share": []}, geometry=[], crs=crs)

    a, b, src = _unique_segments(geoms, directed=True, max_length=segment_length)
    pieces = shapely.linestrings(np.stack([a, b], axis=1))
    n = len(pieces)

    t = _unit(b - a)
    seaward = np.column_stack([t[:, 1], -t[:, 0]])
    # start just off the line, so a ray does not meet the piece it starts from
    origins = (a + b) / 2 + seaward * 1.0

    def probe(which: np.ndarray, angles: np.ndarray, reaches: list[float]) -> np.ndarray:
        """Distance to land along each angle of the fan, for the pieces asked for."""
        k = len(angles)
        cos, sin = np.cos(angles), np.sin(angles)
        sea = seaward[which]
        dirs = np.stack(
            [sea[:, 0, None] * cos - sea[:, 1, None] * sin, sea[:, 0, None] * sin + sea[:, 1, None] * cos],
            axis=2,
        ).reshape(len(which) * k, 2)
        ray_origins = np.repeat(origins[which], k, axis=0)
        dist = np.full(len(which) * k, np.inf)
        todo = np.arange(len(which) * k)
        # only rays that find nothing are cast again, further
        for reach in reaches:
            if len(todo) == 0:
                break
            ray, _, d, _ = _cast_rays(ray_origins[todo], dirs[todo], pieces, reach, 50_000)
            dist[todo[ray]] = d
            todo = np.delete(todo, ray)
        return dist.reshape(len(which), k)

    # Most of a developed coast's length is narrow water, which a short look straight
    # ahead settles.
    near = min(3 * canal_max_width, ocean_min_fetch)
    width = np.median(probe(np.arange(n), _FAN[_FAN_CENTER], [near]), axis=1)
    kind = np.full(n, BAY, dtype=object)
    is_canal = width <= canal_max_width
    kind[is_canal] = CANAL

    # Wide water changes character slowly, and looking far is costly: look from one
    # piece in each run of `_OPEN_RUN` consecutive pieces and let it speak for the run.
    wide = np.flatnonzero(~is_canal)
    open_share = np.full(n, np.nan)
    if len(wide) > 0:
        new_run = np.r_[True, (src[wide][1:] != src[wide][:-1]) | (np.diff(wide) != 1)]
        run = np.cumsum(new_run) - 1
        pos = np.arange(len(wide)) - np.flatnonzero(new_run)[run]
        block = run * (len(wide) + 1) + pos // _OPEN_RUN
        _, block_id, block_size = np.unique(block, return_inverse=True, return_counts=True)
        block_start = np.r_[0, np.cumsum(block_size)[:-1]]
        spokes = wide[block_start + block_size // 2]
        reaches = sorted({min(3000.0, ocean_min_fetch), ocean_min_fetch})
        dist = probe(spokes, _FAN, reaches)
        share = np.mean(dist >= ocean_min_fetch, axis=1)
        open_share[wide] = share[block_id]
        kind[wide[(share >= ocean_share)[block_id]]] = OCEAN
        far = np.median(dist[:, _FAN_CENTER], axis=1)[block_id]
        width[wide] = np.where(np.isinf(width[wide]), far, width[wide])
    return gpd.GeoDataFrame(
        {"type": kind, "width": width, "open_share": open_share}, geometry=pieces, crs=crs
    )


RIVER = "river"
LAKE = "lake"
DITCH = "ditch"
WATERFRONT_TYPES = [OCEAN, BAY, CANAL, RIVER, LAKE, DITCH]

# What OpenStreetMap's `waterway=*` tag on a line maps to, where the line is all there
# is: no water polygon and no coastline along it. Water too narrow for anyone to have
# mapped its banks is a ditch, whatever it is called.
_OSM_WATERWAY_TYPES = {
    "canal": DITCH,
    "ditch": DITCH,
    "drain": DITCH,
    "river": RIVER,
    "stream": RIVER,
    "tidal_channel": RIVER,
}
# How far from a water polygon a waterway's line is still that polygon's own centerline.
_WATERWAY_POLYGON_MARGIN = 10.0

# What OpenStreetMap's `water=*` tag on a `natural=water` polygon maps to; anything
# else (lake, pond, reservoir, lagoon, basin, or no tag at all) is a lake.
# How far either side of a threshold, as a factor, a measurement leaves the type in doubt.
_REVIEW_BAND = 1.5
# The same for the share of open rays, which moves in steps of 1/7.
_REVIEW_SHARE_BAND = 0.15

REVIEW_CANAL_WIDTH = "canal_width"
REVIEW_OPENNESS = "openness"
REVIEW_BAY_POLYGON = "bay_polygon"
REVIEW_SHAPE = "untagged_shape"
REVIEW_TAG = "tag_vs_shape"

_OSM_WATER_TYPES = {
    "canal": CANAL,
    "ditch": DITCH,
    "drain": DITCH,
    "river": RIVER,
    "stream": RIVER,
    "oxbow": RIVER,
    "rapids": RIVER,
}


def build_waterfront_shapes(
    coastline: gpd.GeoDataFrame | None,
    water: gpd.GeoDataFrame | None = None,
    bays: gpd.GeoDataFrame | None = None,
    waterways: gpd.GeoDataFrame | None = None,
    canal_max_width: float = 100.0,
    ocean_min_fetch: float = 20_000.0,
    ocean_share: float = 0.5,
    min_area: float = 500.0,
    ocean_ray_length: float = 100.0,
    canal_min_aspect: float = 15.0,
    canal_min_slenderness: float = 8.0,
    waterway_ray_length: float = 30.0,
    share_types: list[str] | None = None,
    crs: pyproj.CRS | None = None,
) -> gpd.GeoDataFrame:
    """Assemble OpenStreetMap water features into typed shapes to measure frontage along.

    Tidal water has no polygon of its own in OpenStreetMap, only the coastline that
    bounds it, so the two halves are handled differently:

    - The **coastline** is cut into pieces typed "ocean", "bay" or "canal" by how open
      the water in front of each is: see :func:`classify_coastline`.
    - **Inland water** polygons (``natural=water``) are typed by their ``water`` tag:
      "canal", "river", or else "lake". Many have no ``water`` tag at all, and those
      are typed by shape: long and thin is a "canal", anything else a "lake". Two
      measures of thinness must agree (``canal_min_aspect`` and
      ``canal_min_slenderness``), neither of which is fooled by a canal that branches.

    - **Waterways** (``waterway=*`` lines) are the centerlines of water, and most of
      them run down the middle of water already found above. Where one does not,
      nobody has mapped the banks: the water is narrow, and the line is all there
      is. Those stretches are kept: "ditch" for canals, ditches and drains, "river"
      for rivers and streams. Culverts and other tunnels are left out.

    Every shape whose type was a close call says so in its ``review`` column:

    - "canal_width": coastline whose water is within a factor of 1.5 of
      ``canal_max_width``, so canal or bay.
    - "openness": coastline whose share of open rays is within 0.15 of
      ``ocean_share``, so ocean or bay.
    - "bay_polygon": coastline open enough to be ocean, but inside a mapped bay.
    - "untagged_shape": inland water with no ``water`` tag whose two measures of
      thinness disagree, or either of which is within a factor of 1.5 of its
      threshold, so canal or lake.
    - "tag_vs_shape": inland water tagged as a lake of some kind that is as long and
      thin as a canal. It stays a lake.

    Parameters
    ----------
    coastline : gpd.GeoDataFrame or None
        ``natural=coastline`` ways.
    water : gpd.GeoDataFrame or None, optional
        ``natural=water`` features. Only polygons of at least ``min_area`` are used.
    bays : gpd.GeoDataFrame or None, optional
        ``natural=bay`` / ``natural=strait`` features. Coastline inside one of their
        polygons takes its name, and is a bay even if open enough to pass for ocean.
        A canal stays a canal.
    waterways : gpd.GeoDataFrame or None, optional
        ``waterway=*`` lines. Only the stretches more than a few meters outside the
        water polygons, and more than half of ``canal_max_width`` from the coastline,
        are used.
    canal_max_width, ocean_min_fetch, ocean_share : float, optional
        Passed to :func:`classify_coastline`.
    min_area : float, optional
        Smallest inland water polygon to use, in square meters. Default is 500.
    ocean_ray_length : float, optional
        Ray length in meters for "ocean" coastline, written to the ``ray_length``
        column. An open coast usually has a beach between the mapped waterline and the
        first parcel, wider than the gap a canal or bay shore has. Default is 100.
    canal_min_aspect : float, optional
        How many times longer than it is wide an inland water polygon with no
        ``water`` tag must be to be a canal rather than a lake. Length and width are
        those of the rectangle with the polygon's area and perimeter, so a branching
        canal system counts by its total length. Default is 15.
    canal_min_slenderness : float, optional
        The second test such a polygon must pass to be a canal: its area divided by the
        square of its widest point (the diameter of the largest circle that fits inside
        it) must be at least this. A lake with a ragged shore has a long perimeter
        but a wide middle, and fails. Default is 8.
    waterway_ray_length : float, optional
        Ray length in meters for waterways, measured from their centerline, so it has
        to cover half the water's width as well as its bank. Default is 30.
    share_types : list of str or None, optional
        The types whose frontage a parcel passes on to the parcels inside it (see
        ``share_common_land`` of :func:`calc_shape_frontage`), written to the
        ``share`` column. Default is every type but "lake": the units of a building
        on the Gulf or a canal are waterfront, but the common land of a subdivision
        with a pond in it would make every one of its lots lakefront.
    crs : pyproj.CRS or None, optional
        Projected CRS in meters for the result. Default is a local one.

    Returns
    -------
    gpd.GeoDataFrame
        Shapes in ``crs`` with columns ``type`` (one of ``WATERFRONT_TYPES``), ``name``
        (missing where unnamed), ``ray_length`` (missing where the default will do),
        ``sides`` (for lines), ``share`` (whether the type is one of ``share_types``)
        and ``review`` (why the type is in doubt; missing where it is not). Coastline pieces are lines with land on their left and ``sides``
        "left"; waterways are lines with ``sides`` "both"; inland water is polygons.
        Measure them with ``line_sides_field="sides"`` and ``share_field="share"``.
    """
    if share_types is None:
        share_types = [t for t in WATERFRONT_TYPES if t != LAKE]
    frames = [f for f in (coastline, water, bays, waterways) if f is not None and len(f) > 0]
    if crs is None and frames:
        crs = _local_crs(frames[0])
    parts = []

    if coastline is not None and len(coastline) > 0:
        coast = classify_coastline(
            coastline, canal_max_width, ocean_min_fetch, ocean_share, crs=crs
        )
        coast["name"] = None
        width, share = coast["width"].values, coast["open_share"].values
        review = np.full(len(coast), None, dtype=object)
        review[np.abs(share - ocean_share) < _REVIEW_SHARE_BAND] = REVIEW_OPENNESS
        near_canal = (width >= canal_max_width / _REVIEW_BAND) & (width <= canal_max_width * _REVIEW_BAND)
        review[near_canal] = REVIEW_CANAL_WIDTH
        bay_polys = _polygons_only(bays, crs)
        if len(coast) > 0 and len(bay_polys) > 0:
            # which bay is the water just off this piece in?
            a, b = (shapely.get_point(coast.geometry.values, i) for i in (0, 1))
            a, b = shapely.get_coordinates(a), shapely.get_coordinates(b)
            t = _unit(b - a)
            off = (a + b) / 2 + np.column_stack([t[:, 1], -t[:, 0]]) * 5.0
            tree = STRtree(bay_polys.geometry.values)
            pt_i, bay_i = tree.query(shapely.points(off), predicate="within")
            # the smallest bay containing the point is the most specific name
            order = np.argsort(-shapely.area(bay_polys.geometry.values[bay_i]), kind="stable")
            names = np.full(len(coast), None, dtype=object)
            names[pt_i[order]] = _names(bay_polys).values[bay_i[order]]
            in_bay = np.zeros(len(coast), dtype=bool)
            in_bay[pt_i] = True
            coast["name"] = names
            overridden = in_bay & coast["type"].eq(OCEAN).values
            coast.loc[overridden, "type"] = BAY
            review[overridden] = REVIEW_BAY_POLYGON
        coast["review"] = review
        coast["ray_length"] = np.where(coast["type"].eq(OCEAN), ocean_ray_length, np.nan)
        coast["sides"] = "left"
        parts.append(coast[["type", "name", "ray_length", "sides", "review", "geometry"]])

    water_polys = _polygons_only(water, crs)
    if len(water_polys) > 0:
        water_polys = water_polys[water_polys.geometry.area >= min_area]
        tag = water_polys["water"] if "water" in water_polys.columns else pd.Series(index=water_polys.index, dtype=object)
        kind = tag.map(_OSM_WATER_TYPES).astype(object)
        kind = kind.where(kind.notna(), LAKE)
        geoms = water_polys.geometry.values
        # the rectangle with this area and perimeter: its sides are the polygon's
        # typical width and its length along that width
        area, perimeter = shapely.area(geoms), shapely.length(geoms)
        width = (perimeter - np.sqrt(np.maximum(perimeter**2 - 16 * area, 0))) / 4
        aspect = area / np.maximum(width, 1e-9) ** 2 / canal_min_aspect
        widest = 2 * shapely.length(shapely.maximum_inscribed_circle(geoms, tolerance=1.0))
        slender = area / np.maximum(widest, 1e-9) ** 2 / canal_min_slenderness
        elongated = (aspect >= 1) & (slender >= 1)
        untagged = tag.isna().values
        kind = kind.where(~(untagged & elongated), CANAL)

        def close(ratio: np.ndarray) -> np.ndarray:
            return (ratio >= 1 / _REVIEW_BAND) & (ratio < _REVIEW_BAND)

        review = np.full(len(water_polys), None, dtype=object)
        doubtful = close(aspect) | close(slender) | ((aspect >= 1) != (slender >= 1))
        review[untagged & doubtful] = REVIEW_SHAPE
        review[~untagged & elongated & kind.eq(LAKE).values] = REVIEW_TAG
        inland = gpd.GeoDataFrame(
            {"type": kind.values, "name": _names(water_polys).values, "review": review},
            geometry=water_polys.geometry.values,
            crs=crs,
        )
        parts.append(inland)

    if waterways is not None and len(waterways) > 0:
        ways = waterways[waterways.geometry.geom_type.isin(_LINE_TYPES)].to_crs(crs)
        kind = ways["waterway"].map(_OSM_WATERWAY_TYPES) if "waterway" in ways.columns else None
        if kind is not None and "tunnel" in ways.columns:
            kind = kind.where(ways["tunnel"].isna() | ways["tunnel"].astype(str).eq("no"))
        if kind is not None and kind.notna().any():
            ways, kind = ways[kind.notna().values], kind[kind.notna()]
            geoms = np.asarray(ways.geometry.values)
            # leave out what is already there as water with banks
            taken = [
                shapely.buffer(g, r)
                for g, r in (
                    (water_polys.geometry.values if len(water_polys) > 0 else [], _WATERWAY_POLYGON_MARGIN),
                    (parts[0].geometry.values if coastline is not None and len(coastline) > 0 else [], canal_max_width / 2 + _WATERWAY_POLYGON_MARGIN),
                )
                if len(g) > 0
            ]
            if taken:
                geoms = shapely.difference(geoms, shapely.union_all(np.concatenate(taken)))
            lines = gpd.GeoDataFrame(
                {
                    "type": kind.values,
                    "name": _names(ways).values,
                    "ray_length": waterway_ray_length,
                    "sides": "both",
                },
                geometry=geoms,
                crs=crs,
            )
            parts.append(lines[~lines.geometry.is_empty])

    if not parts:
        return gpd.GeoDataFrame(
            {"type": [], "name": [], "ray_length": [], "sides": [], "share": [], "review": []},
            geometry=[],
            crs=crs,
        )
    out = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), geometry="geometry", crs=crs)
    out["share"] = out["type"].isin(share_types)
    return out


def _polygons_only(gdf: gpd.GeoDataFrame | None, crs) -> gpd.GeoDataFrame:
    if gdf is None or len(gdf) == 0:
        return gpd.GeoDataFrame(geometry=[], crs=crs)
    out = gdf[gdf.geometry.geom_type.isin(_POLYGON_TYPES)].to_crs(crs).reset_index(drop=True)
    return out.set_geometry(_make_valid(out.geometry.values), crs=crs)


def _names(gdf: gpd.GeoDataFrame) -> pd.Series:
    """Feature names, missing where there is none (or only a placeholder for none)."""
    if "name" not in gdf.columns:
        return pd.Series(None, index=gdf.index, dtype=object)
    names = gdf["name"].astype(object)
    blank = names.isna() | names.astype(str).str.startswith("unnamed_") | names.astype(str).str.strip().eq("")
    return names.where(~blank, None)

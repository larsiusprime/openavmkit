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
    chunk_size: int = 250_000,
) -> pd.DataFrame:
    """Measure how much of each parcel fronts on a set of shapes.

    Polygon shapes cast rays outward from their perimeter (holes included, so an
    island's parcels front on the lake around it). Line shapes cast rays to both
    sides. Each ray credits the first parcel it meets, so a parcel behind another one
    gets no frontage, and a parcel the shape's edge runs through is credited directly.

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
        treated as part of the shape (a parcel that *is* the canal, a submerged lot)
        rather than as fronting on it: it gets no frontage and rays pass through it to
        the parcels behind. Default is 0.5. Set to 1.0 to disable.
    close_gaps : float, optional
        Polygons closer together than about twice this many meters are treated as
        touching, so the sliver between two imperfectly matched pieces of the same
        water body is not mistaken for shore. Lines within this distance of a polygon
        are dropped as duplicates of its edge. Default is 0.5.
    chunk_size : int, optional
        Number of rays to intersect at a time. Lower it to use less memory.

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

        Parcels with no frontage are absent.
    """
    group_fields = list(group_fields or [])
    out_cols = [key] + group_fields + ["frontage", "distance"]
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

    shp = shapes[group_fields + [shapes.geometry.name]].copy()
    shp = shp[shp.geometry.notna() & ~shp.geometry.is_empty].to_crs(crs)
    shp["geometry_"] = _make_valid(shp.geometry.values)
    shp = shp.set_geometry("geometry_").explode(index_parts=False).reset_index(drop=True)

    polys = shp[shp.geometry.geom_type.isin(_POLYGON_TYPES)].reset_index(drop=True)
    lines = shp[shp.geometry.geom_type.isin(_LINE_TYPES)].reset_index(drop=True)
    if len(polys) == 0 and len(lines) == 0:
        return empty

    parcel_geoms = np.asarray(par.geometry.values)
    union = None
    union_test = None
    if len(polys) > 0:
        union = shapely.union_all(polys.geometry.values)
        union_test = union
        if close_gaps > 0:
            union_test = shapely.buffer(union, close_gaps)
        shapely.prepare(union_test)
        parcel_geoms = _drop_parcels_inside(
            parcel_geoms, polys.geometry.values, max_overlap_frac
        )

    parts = []
    if len(polys) > 0:
        parts.append(_polygon_samples(polys.geometry.values, spacing, union_test, close_gaps))
    if len(lines) > 0:
        parts.append(_line_samples(lines.geometry.values, spacing, union_test, len(polys)))
    samples = {
        k: np.concatenate([p[k] for p in parts]) for k in ("xy", "normal", "weight", "src")
    }
    # the two rays cast from one point on a line share an id; polygon samples get their own
    n_poly = len(parts[0]["weight"]) if len(polys) > 0 else 0
    n_line = (len(samples["weight"]) - n_poly) // 2
    samples["point"] = np.r_[np.arange(n_poly), np.tile(np.arange(n_line), 2) + n_poly]
    if len(samples["weight"]) == 0:
        return empty

    hit_parcel, hit_dist = _cast_rays(
        samples["xy"], samples["normal"], parcel_geoms, max_ray_length, chunk_size
    )
    hit = hit_parcel >= 0
    if not hit.any():
        return empty

    df = pd.DataFrame(
        {
            "_parcel": hit_parcel[hit],
            "_point": samples["point"][hit],
            "_src": samples["src"][hit],
            "frontage": samples["weight"][hit],
            "distance": hit_dist[hit],
        }
    )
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
        .agg(frontage=("frontage", "sum"), distance=("distance", "min"))
        .reset_index()
    )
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


def _drop_parcels_inside(
    parcel_geoms: np.ndarray, poly_geoms: np.ndarray, max_overlap_frac: float
) -> np.ndarray:
    """Blank out parcels that lie mostly inside the polygons, so rays ignore them."""
    if max_overlap_frac >= 1.0:
        return parcel_geoms
    # query with the (few, large) polygons so that it is they that get prepared: testing
    # every parcel against an unprepared county-sized polygon is far slower
    tree = STRtree(parcel_geoms)
    poly_i, par_i = tree.query(poly_geoms, predicate="intersects")
    if len(par_i) == 0:
        return parcel_geoms
    inter = shapely.area(shapely.intersection(parcel_geoms[par_i], poly_geoms[poly_i]))
    covered = np.zeros(len(parcel_geoms))
    np.add.at(covered, par_i, inter)
    inside = covered > max_overlap_frac * shapely.area(parcel_geoms)
    if not inside.any():
        return parcel_geoms
    parcel_geoms = np.array(parcel_geoms, dtype=object)
    parcel_geoms[inside] = None
    return parcel_geoms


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
    }


def _line_samples(
    line_geoms: np.ndarray, spacing: float, union_test, src_offset: int
) -> dict:
    """Sample lines, once for each side, skipping stretches a polygon already covers."""
    s = _sample_vertices(line_geoms, spacing, closed=False)
    xy, weight, src = s["xy"], s["weight"], s["src"] + src_offset
    t = _unit(s["tangent"]) if len(xy) else s["tangent"]
    if union_test is not None and len(xy):
        outside = ~shapely.contains_xy(union_test, xy[:, 0], xy[:, 1])
        xy, t, weight, src = xy[outside], t[outside], weight[outside], src[outside]
    left = np.column_stack([-t[:, 1], t[:, 0]])
    return {
        "xy": np.concatenate([xy, xy]),
        "normal": np.concatenate([left, -left]),
        "weight": np.concatenate([weight, weight]),
        "src": np.concatenate([src, src]),
    }


def _cast_rays(
    origins: np.ndarray,
    normals: np.ndarray,
    parcel_geoms: np.ndarray,
    max_ray_length: float,
    chunk_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Find the first parcel along each ray.

    Returns the index of the parcel hit by each ray (-1 for none) and the distance
    from the ray's origin to it.
    """
    n = len(origins)
    hit_parcel = np.full(n, -1, dtype=np.int64)
    hit_dist = np.full(n, np.nan)
    tree = STRtree(parcel_geoms)

    for start in range(0, n, chunk_size):
        o = origins[start : start + chunk_size]
        ends = o + normals[start : start + chunk_size] * max_ray_length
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
        first = hits.sort_values(["ray", "dist", "parcel"]).drop_duplicates("ray")
        hit_parcel[start + first["ray"].values] = first["parcel"].values
        hit_dist[start + first["ray"].values] = first["dist"].values

    return hit_parcel, hit_dist


_M_TO_FT = 3.28084

NO_FRONTAGE = "NONE"
UNNAMED = "UNNAMED"


def summarize_shape_frontage(
    frontage: pd.DataFrame,
    stem: str,
    unit: str = "ft",
    types: list[str] | None = None,
    type_field: str | None = None,
    name_field: str | None = None,
    min_frontage: float = 3.0,
    key: str = "key",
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

    if name_field is not None:
        df[name_field] = df[name_field].fillna(UNNAMED)
        by_name = df.groupby([key, name_field])["frontage"].sum().reset_index()
        top = by_name.sort_values("frontage", ascending=False)
        out[f"{stem}_name"] = top.drop_duplicates(key).set_index(key)[name_field]

    return out.rename_axis(key).reset_index()

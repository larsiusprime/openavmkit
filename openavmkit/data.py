"""
Core data loading, processing, and enrichment.

Defines :class:`SalesUniversePair` (the central data structure used throughout
OpenAVMKit), loads tabular and geospatial files described in
``settings.json``, performs spatial joins, and orchestrates the enrichment
pipeline (basic geometry, Census, distances/proximity, OpenStreetMap streets,
spatial lag, spatial inference, building permits, Overture footprints).

A :class:`SalesUniversePair` (or ``sup``) bundles two DataFrames:

- **universe** — every parcel in the jurisdiction, regardless of whether it
  has sold. Carries current characteristics.
- **sales** — only parcels with valid sales in the study period. Carries
  characteristics as they were *at the time of sale*.

Most public functions take or return a ``sup``.

See Also
--------
openavmkit.pipeline : High-level wrappers for the loading and enrichment
    steps used by the notebooks.
openavmkit.cleaning : Operates on the ``sup`` after data is loaded.
"""
import gc
import json
import math
import os
import re
from datetime import date

import tempfile
import zipfile
import shutil

from pathlib import Path
from pandas.api.types import is_categorical_dtype

from dataclasses import dataclass
from datetime import datetime
from typing import Literal, Tuple

import shapely

from shapely.geometry import Point
from osmnx import settings
from joblib import Parallel, delayed

import osmnx as ox

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import geopandas as gpd

from scipy.spatial._ckdtree import cKDTree
from shapely.geometry import Polygon
from shapely.geometry import LineString
from shapely.ops import unary_union
import warnings
import traceback
import importlib.util

from shapely.strtree import STRtree
from sklearn.model_selection import train_test_split, StratifiedGroupKFold, GroupKFold

from openavmkit.calculations import (
    _crawl_calc_dict_for_fields,
    perform_calculations,
    perform_tweaks,
)
from openavmkit.filters import resolve_filter, select_filter
from openavmkit.utilities.somers import get_size_in_somers_units_ft
from openavmkit.utilities.text import read_text, resolve_encoding
from openavmkit import progress
from openavmkit.utilities.cache import get_cached_df, write_cached_df
from openavmkit.utilities.sales_scrutiny import SALE_PARCEL_COUNT, count_parcels_per_deed
from openavmkit.utilities.data import (
    combine_dfs,
    div_series_z_safe,
    merge_and_stomp_dfs,
    fill_from_df
)
from openavmkit.utilities.geometry import (
    get_crs,
    clean_geometry,
    identify_irregular_parcels,
    geolocate_point_to_polygon,
    ensure_geometries,
    is_likely_epsg4326,
    detect_crs_from_parquet
)
from openavmkit.utilities.settings import (
    get_fields_categorical,
    get_fields_boolean,
    get_fields_numeric,
    get_model_group_ids,
    get_fields_date,
    get_long_distance_unit,
    get_valuation_date,
    get_center,
    get_dupes,
    get_short_distance_unit,
    get_frontage_stem,
    get_frontage_flag,
    area_unit,
    _get_sales,
    _simulate_removed_buildings,
    get_time_adjustment_instructions,
)

from openavmkit.utilities.census import (
    CensusUnavailable,
    get_creds_from_env_census,
    init_service_census,
    match_to_census_blockgroups,
    null_jam_values,
)
from openavmkit.utilities.openstreetmap import (
    init_service_openstreetmap,
    osm_download_with_retries,
)
from openavmkit.utilities.frontage import (
    calc_shape_frontage,
    summarize_shape_frontage,
    build_waterfront_shapes,
    NO_FRONTAGE,
    WATERFRONT_TYPES,
)
from openavmkit.utilities.overture import init_service_overture
from openavmkit.utilities.dem import init_service_dem, bbox_in_usgs_coverage, pad_bbox
from openavmkit.inference import perform_spatial_inference
from openavmkit.utilities.timing import TimingData
from pyproj import CRS


def log_mem(stage):
    pass
    # mem_mb = process.memory_info().rss / 1024**2
    # logging.info(f"{stage}: {mem_mb:.1f} MB")


@dataclass
class SalesUniversePair:
    """A container for the sales and universe DataFrames, many functions operate on this
    data structure. This data structure is necessary because the sales and universe
    DataFrames are often used together and need to be passed around together. The sales
    represent transactions and any known data at the time of the transaction, while the
    universe represents the current state of all parcels. The sales dataframe specifically
    allows for duplicate primary parcel transaction keys, since an individual parcel may
    have sold multiple times. The universe dataframe forbids duplicate primary parcel keys.

    Attributes
    ----------
    sales : pd.DataFrame
        DataFrame containing sales data.
    universe : pd.DataFrame
        DataFrame containing universe (parcel) data.
    """

    sales: pd.DataFrame
    universe: pd.DataFrame

    def __getitem__(self, key):
        return getattr(self, key)

    def copy(self):
        """Create a copy of the SalesUniversePair object.

        Returns
        -------
        SalesUniversePair
            A new SalesUniversePair object with copied DataFrames.
        """
        return SalesUniversePair(self.sales.copy(), self.universe.copy())

    def set(self, key: str, value: pd.DataFrame):
        """Set the sales or universe DataFrame.

        Attributes
        ----------
        key : str
            Either "sales" or "universe".
        value : pd.DataFrame
            The new DataFrame to set for the specified key.

        Raises
        ------
        ValueError
            If an invalid key is provided
        """
        if key == "sales":
            self.sales = value
        elif key == "universe":
            self.universe = value
        else:
            raise ValueError(f"Invalid key: {key}")
    
    
    def limit_sales_to_keys(self, new_sale_keys: list[str]):
        """
        Update the sales DataFrame to only those that match a key in `new_sale_keys`
        
        Parameters
        ----------
        new_sale_keys : list[str]
            List of sale keys to filter to
        """
        
        s = self.sales.copy()
        s = s[s["key_sale"].isin(new_sale_keys)]
        self.sales = s
    
    
    def update_sales(self, new_sales: pd.DataFrame, allow_remove_rows: bool):
        """
        Update the sales DataFrame with new information as an overlay without redundancy.

        This function lets you push updates to "sales" while keeping it as an "overlay" that
        doesn't contain any redundant information.

        - First we note what fields were in sales last time.
        - Then we note what sales are in universe but were not in sales.
        - Finally, we determine the new fields generated in new_sales that are not in the
          previous sales or in the universe.
        - A modified version of df_sales is created with only two changes:
          - Reduced to the correct selection of keys.
          - Addition of the newly generated fields.

        Parameters
        ----------
        new_sales : pd.DataFrame
            New sales DataFrame with updates.
        allow_remove_rows : bool
            If True, allows the update to remove rows from sales. If False, preserves all
            original rows.
        """

        old_fields = self.sales.columns.values
        univ_fields = [
            field for field in self.universe.columns.values if field not in old_fields
        ]
        new_fields = [
            field
            for field in new_sales.columns.values
            if field not in old_fields and field not in univ_fields
        ]

        old_sales = self.sales.copy()
        return_keys = new_sales["key_sale"].values
        if not allow_remove_rows and len(return_keys) > len(old_sales):
            raise ValueError(
                "The new sales DataFrame contains more keys than the old sales DataFrame. update_sales() may only be used to shrink the dataframe or keep it the same size. Use set() if you intend to replace the sales dataframe."
            )

        if allow_remove_rows:
            old_sales = old_sales[old_sales["key_sale"].isin(return_keys)].reset_index(
                drop=True
            )
        reconciled = combine_dfs(
            old_sales,
            new_sales[["key_sale"] + new_fields].copy().reset_index(drop=True),
            index="key_sale",
        )
        self.sales = reconciled


SUPKey = Literal["sales", "universe"]


def get_hydrated_sales_from_sup(sup: SalesUniversePair):
    """
    Merge the sales and universe DataFrames to "hydrate" the sales data.

    The sales data represents transactions and any known data at the time of the transaction,
    while the universe data represents the current state of all parcels. When we merge the
    two sets, the sales data overrides any existing data in the universe data. This is useful
    for creating a "hydrated" sales DataFrame that contains all the information available at
    the time of the sale (it is assumed that any difference between the current state of the
    parcel and the state at the time of the sale is accounted for in the sales data).

    If the merged DataFrame contains a "geometry" column and the original sales did not,
    the result is converted to a GeoDataFrame.

    Parameters
    ----------
    sup : SalesUniversePair
        SalesUniversePair containing sales and universe DataFrames.

    Returns
    -------
    pd.DataFrame or gpd.GeoDataFrame
        The merged (hydrated) sales DataFrame.
    """

    df_sales = sup["sales"]
    df_univ = sup["universe"].copy()
    df_univ = df_univ[df_univ["key"].isin(df_sales["key"].values)].reset_index(
        drop=True
    )
    df_merged = merge_and_stomp_dfs(df_sales, df_univ, df2_stomps=False)

    if "geometry" in df_merged.columns and "geometry" not in df_sales.columns:
        # convert df_merged to geodataframe:
        df_merged = gpd.GeoDataFrame(df_merged, geometry="geometry")

    return df_merged


def enrich_time(df: pd.DataFrame, time_formats: dict, settings: dict) -> pd.DataFrame:
    """
    Enrich the DataFrame by converting specified time fields to datetime and deriving additional fields.

    For each key in time_formats, converts the column to datetime. Then, if a field with
    the prefix "sale" exists, enriches the DataFrame with additional time fields (e.g.,
    "sale_year", "sale_month", "sale_age_days").

    Parameters
    ----------
    df : pandas.DataFrame
        Input DataFrame.
    time_formats : dict
        Dictionary mapping field names to datetime formats.
    settings : dict
        Settings dictionary.

    Returns
    -------
    pandas.DataFrame
        DataFrame with enriched time fields.
    """

    for key in time_formats:
        time_format = time_formats[key]
        if key in df:
            df[key] = pd.to_datetime(df[key], format=time_format, errors="coerce")

    for prefix in ["sale"]:
        do_enrich = False
        for col in df.columns.values:
            if f"{prefix}_" in col:
                do_enrich = True
                break
        if do_enrich:
            df = _enrich_time_field(
                df, prefix, add_year_month=True, add_year_quarter=True
            )
            if prefix == "sale":
                df = _enrich_sale_age_days(df, settings)

    return df


def get_sale_field(settings: dict, df: pd.DataFrame = None) -> str:
    """
    Determine the appropriate sale price field ("sale_price" or "sale_price_time_adj")
    based on time adjustment settings.

    Parameters
    ----------
    settings : dict
        Settings dictionary.
    df : pandas.DataFrame, optional
        Optional DataFrame to check field existence.

    Returns
    -------
    str
        Field name to be used for sale price.
    """

    ta = get_time_adjustment_instructions(settings)
    use = ta.get("use", True)
    if use:
        sale_field = "sale_price_time_adj"
    else:
        sale_field = "sale_price"
    # When time adjustment is on but the caller's frame does not carry the adjusted
    # column, fall back to the raw price rather than naming a column that isn't there.
    if df is not None:
        if sale_field == "sale_price_time_adj" and "sale_price_time_adj" not in df.columns:
            return "sale_price"
    return sale_field


def get_vacant_sales(
    df_in: pd.DataFrame, settings: dict, invert: bool = False
) -> pd.DataFrame:
    """
    Filter the sales DataFrame to return only vacant (unimproved) sales.

    Parameters
    ----------
    df_in : pandas.DataFrame
        Input DataFrame.
    settings : dict
        Settings dictionary.
    invert : bool, optional
        If True, return non-vacant (improved) sales.

    Returns
    -------
    pandas.DataFrame
        DataFrame with an added `is_vacant` column.
    """

    df = df_in.copy()
    df = _boolify_column_in_df(df, "vacant_sale", "na_false")
    idx_vacant_sale = df["vacant_sale"].eq(True)
    if invert:
        idx_vacant_sale = ~idx_vacant_sale
    df_vacant_sales = df[idx_vacant_sale].copy()
    return df_vacant_sales


def get_vacant(
    df_in: pd.DataFrame, settings: dict, invert: bool = False
) -> pd.DataFrame:
    """
    Filter the DataFrame based on the 'is_vacant' column.

    Parameters
    ----------
    df_in : pandas.DataFrame
        Input DataFrame.
    settings : dict
        Settings dictionary.
    invert : bool, optional
        If True, return non-vacant rows.

    Returns
    -------
    pandas.DataFrame
        DataFrame filtered by the `is_vacant` flag.

    Raises
    ------
    ValueError
        If the `is_vacant` column is not boolean.
    """

    df = df_in.copy()
    is_vacant_dtype = df["is_vacant"].dtype
    if is_vacant_dtype != bool:
        raise ValueError(
            f"The 'is_vacant' column must be a boolean type (found: {is_vacant_dtype})"
        )
    idx_vacant = df["is_vacant"].eq(True)
    if invert:
        idx_vacant = ~idx_vacant
    df_vacant = df[idx_vacant].copy()
    return df_vacant


def get_report_locations(settings: dict, df: pd.DataFrame = None) -> list[str]:
    """
    Retrieve report location fields from settings.

    These are location fields that will be used in report breakdowns, such as for ratio studies.

    Parameters
    ----------
    settings : dict
        Settings dictionary.
    df : pandas.DataFrame, optional
        Optional DataFrame to filter available locations.

    Returns
    -------
    list[str]
        List of report location field names.
    """

    locations = (
        settings.get("field_classification", {})
        .get("important", {})
        .get("report_locations", [])
    )
    if df is not None:
        locations = [loc for loc in locations if loc in df]
    return locations


def get_important_fields(settings: dict, df: pd.DataFrame = None) -> list[str]:
    """
    Retrieve important field names from settings.

    Parameters
    ----------
    settings : dict
        Settings dictionary.
    df : pandas.DataFrame, optional
        Optional DataFrame to filter fields.

    Returns
    -------
    list[str]
        List of important field names.
    """

    imp = settings.get("field_classification", {}).get("important", {})
    fields = imp.get("fields", {})
    list_fields = []
    if df is not None:
        for field in fields:
            other_name = fields[field]
            if other_name in df:
                list_fields.append(other_name)
    return list_fields


def get_important_field(
    settings: dict, field_name: str, df: pd.DataFrame = None
) -> str | None:
    """
    Retrieve the important field name for a given field alias from settings.

    Parameters
    ----------
    settings : dict
        Settings dictionary.
    field_name : str
        Identifier for the field.
    df : pandas.DataFrame, optional
        Optional DataFrame to check field existence.

    Returns
    -------
    str or None
        The mapped field name if found, else None.
    """

    imp = settings.get("field_classification", {}).get("important", {})
    other_name = imp.get("fields", {}).get(field_name, None)
    if df is not None:
        if other_name is not None and other_name in df:
            return other_name
        else:
            return None
    return other_name


def get_field_classifications(settings: dict) -> dict:
    """
    Retrieve a mapping of field names to their classifications (land, improvement or other)
    as well as their types (numeric, categorical, or boolean).

    Parameters
    ----------
    settings : dict
        Settings dictionary.

    Returns
    -------
    dict
        Dictionary mapping field names to type and class.
    """

    field_map = {}
    for ftype in ["land", "impr", "other"]:
        nums = get_fields_numeric(
            settings, df=None, include_boolean=False, types=[ftype]
        )
        cats = get_fields_categorical(
            settings, df=None, include_boolean=False, types=[ftype]
        )
        bools = get_fields_boolean(settings, df=None, types=[ftype])
        for field in nums:
            field_map[field] = {"type": ftype, "class": "numeric"}
        for field in cats:
            field_map[field] = {"type": ftype, "class": "categorical"}
        for field in bools:
            field_map[field] = {"type": ftype, "class": "boolean"}
    return field_map


def get_dtypes_from_settings(settings: dict) -> dict:
    """
    Generate a dictionary mapping fields to their designated data types based on settings.

    Parameters
    ----------
    settings : dict
        Settings dictionary.

    Returns
    -------
    dict
        Dictionary of field names to data type strings.
    """

    cats = get_fields_categorical(settings, include_boolean=False)
    bools = get_fields_boolean(settings)
    nums = get_fields_numeric(settings, include_boolean=False)
    dtypes = {}
    for c in cats:
        dtypes[c] = "string"
    for b in bools:
        dtypes[b] = "bool"
    for n in nums:
        dtypes[n] = "Float64"
    return dtypes


def process_data(
    dataframes: dict[str, pd.DataFrame], settings: dict, verbose: bool = False
) -> SalesUniversePair:
    """
    Process raw dataframes according to settings and return a SalesUniversePair.

    Parameters
    ----------
    dataframes : dict[str, pd.DataFrame]
        Dictionary mapping keys to DataFrames.
    settings : dict
        Settings dictionary.
    verbose : bool, optional
        If True, prints progress information.

    Returns
    -------
    SalesUniversePair
        A SalesUniversePair containing processed sales and universe data.

    Raises
    ------
    ValueError
        If required merge instructions or columns are missing.
    """

    # Condo resolution (opt-in): borrow building geometry for geometry-less condo units,
    # assign condo_group, and allocate per-unit land size -- BEFORE the universe merge /
    # geometry attach. No-op unless data.process.condos.enabled is set.
    from openavmkit.condos import resolve_condos
    dataframes = resolve_condos(dataframes, settings, verbose=verbose)

    s_data = settings.get("data", {})
    s_process = s_data.get("process", {})
    s_merge = s_process.get("merge", {})

    merge_univ: list | None = s_merge.get("universe", None)
    merge_sales: list | None = s_merge.get("sales", None)

    if merge_univ is None:
        raise ValueError(
            'No "universe" merge instructions found. data.process.merge must have exactly two keys: "universe", and "sales"'
        )
    if merge_sales is None:
        raise ValueError(
            'No "sales" merge instructions found. data.process.merge must have exactly two keys: "universe", and "sales"'
        )

    if len(merge_univ) == 0:
        raise ValueError(
            "data.process.merge.universe is empty. It must name at least one loaded dataframe of parcels."
        )
    if len(merge_sales) == 0:
        raise ValueError(
            "data.process.merge.sales is empty. It must name at least one loaded dataframe of sales: OpenAVMKit "
            "needs sales to work from. If your jurisdiction doesn't publish sale prices, you'll need another source."
        )

    df_univ = _merge_dict_of_dfs(dataframes, merge_univ, settings, required_key="key")
    from openavmkit.condos import apply_deferred_land_share, apply_inherited_fields
    df_univ = apply_deferred_land_share(df_univ, settings, verbose=verbose)
    df_univ = apply_inherited_fields(df_univ, settings, verbose=verbose)
    df_sales = _merge_dict_of_dfs(
        dataframes, merge_sales, settings, required_key="key_sale"
    )

    # Count how many parcels each deed covered BEFORE invalid sales are filtered out below.
    # A multi-parcel ("bulk") deed whose other rows are invalid would otherwise leave one
    # "orphan" row carrying the whole bundle's price, with no sibling left for the
    # duplicate-based sales-scrutiny heuristics to match against. run_heuristics flags any
    # sale with a count > 1 (see openavmkit/utilities/sales_scrutiny.py).
    s_scrutiny = settings.get("analysis", {}).get("sales_scrutiny", {})
    parcel_counts = count_parcels_per_deed(
        df_sales, s_scrutiny.get("deed_id"), s_scrutiny.get("jurisdiction")
    )
    if parcel_counts is not None:
        df_sales[SALE_PARCEL_COUNT] = parcel_counts

    if "valid_sale" not in df_sales:
        raise ValueError("The 'valid_sale' column is required in the sales data. If you don't have anything to go on, you can just create that column and fill it with an assumption (i.e. all are valid), but ideally you should look for some kind of validation criteria for your sales.")
    if "vacant_sale" not in df_sales:
        raise ValueError("The 'vacant_sale' column is required in the sales data. If you don't have anything to go on, you can just create that column and fill it with an assumption (i.e. match vacant status in the universe), but ideally you should look for some kind of sales metadata on this.")
    # Print number and percentage of valid sales
    valid_count = df_sales["valid_sale"].sum()
    total_count = len(df_sales)
    valid_percent = (valid_count / total_count * 100) if total_count > 0 else 0
    print(f"Valid sales: {valid_count} ({valid_percent:.1f}% of {total_count} total)")
    df_sales = df_sales[df_sales["valid_sale"].eq(True)].copy().reset_index(drop=True)

    sup: SalesUniversePair = SalesUniversePair(universe=df_univ, sales=df_sales)
    
    sup = _enrich_data(
        sup, s_process.get("enrich", {}), dataframes, settings, verbose=verbose
    )

    dupe_univ: dict | None = s_process.get("dupes", {}).get("universe", None)
    dupe_sales: dict | None = s_process.get("dupes", {}).get("sales", None)
    if dupe_univ:
        sup.set(
            "universe",
            _handle_duplicated_rows(sup.universe, dupe_univ, verbose=verbose),
        )
    if dupe_sales:
        sup.set(
            "sales", _handle_duplicated_rows(sup.sales, dupe_sales, verbose=verbose)
        )

    return sup


def enrich_df_streets(
    df_in: gpd.GeoDataFrame,
    settings: dict,
    spacing: float = 1.0,  # in meters
    max_ray_length: float = 25.0,  # meters to shoot rays
    network_buffer: float = 500.0,  # buffer for street network
    verbose: bool = False,
) -> gpd.GeoDataFrame:
    """Enrich a GeoDataFrame with street network data.

    This function enriches the input GeoDataFrame with street network data by calculating
    frontage, depth, distance to street, and many other related metrics, for every road vs.
    every parcel in the GeoDataFrame, using OpenStreetMap data.

    WARNING: This function can be VERY computationally and memory intensive for large datasets
    and may take a long time to run.

    We definitely need to work on its performance or make it easier to split into smaller chunks.

    Parameters
    ----------
    df_in : gpd.GeoDataFrame
        Input GeoDataFrame containing parcels.
    settings : dict
        Settings dictionary containing configuration for the enrichment.
    spacing : float, optional
        Spacing in meters for ray casting to calculate distances to streets. Default is 1.0.
    max_ray_length : float, optional
        Maximum length of rays to shoot for distance calculations, in meters. Default is 25.0.
    network_buffer : float, optional
        Buffer around the street network to consider for distance calculations, in meters.
        Default is 500.0.
    verbose : bool, optional
        If True, prints progress information. Default is False.

    Returns
    -------
    gpd.GeoDataFrame
        Enriched GeoDataFrame with additional columns for street-related metrics.
    """
    e_streets = settings.get("data",{}).get("process", {}).get("enrich", {}).get("streets", {})
    do_streets = e_streets.get("enabled", False)
    
    if do_streets:
        df_out = _enrich_df_streets(
            df_in, settings, spacing, max_ray_length, network_buffer, verbose
        )

        # add somers unit land size normalization using frontage & depth, in feet whatever the locality's unit
        unit = get_short_distance_unit(settings)
        to_ft = 1.0 if unit == "ft" else 3.28084
        df_out["land_area_somers_ft"] = get_size_in_somers_units_ft(
            df_out[f"frontage_{unit}_1"] * to_ft, df_out[f"depth_{unit}_1"] * to_ft
        )
    else:
        df_out = df_in
        if verbose:
            print(f"Street enrichment disabled. To enable it, add `data.process.enrich.streets.enabled = true` to your settings file.")

    return df_out


def enrich_sup_spatial_lag(
    sup: SalesUniversePair, 
    settings: dict, 
    verbose: bool = False
) -> SalesUniversePair:
    """Enrich the sales and universe DataFrames with spatial lag features.

    This function calculates "spatial lag", that is, the spatially-weighted
    average, of the sale price and other fields, based on nearest neighbors.

    For sales, the spatial lag is calculated based on the training set of sales.
    For non-sale characteristics, the spatial lag is calculated based on the
    universe parcels.

    Parameters
    ----------
    sup : SalesUniversePair
        SalesUniversePair containing sales and universe DataFrames.
    settings : dict
        Settings dictionary.
    verbose : bool, optional
        If True, prints progress information.

    Returns
    -------
    SalesUniversePair
        Enriched SalesUniversePair with spatial lag features.
    """
    
    mg_ids = get_model_group_ids(settings)
    
    df_sales = sup.sales
    df_universe = sup.universe
    
    # For each model group, calculate its spatial lag surface(s)
    for mg in mg_ids:
        sup_mg = _enrich_sup_spatial_lag_for_model_group(
            sup,
            settings,
            mg,
            verbose
        )
        if sup_mg is None:
            continue
        # For each spatial lag surface, copy it back to the master SalesUniversePair
        sl_cols = [field for field in sup_mg.universe.columns if field.startswith("spatial_lag_")]
        for col in sl_cols:
            # Only fill in values that haven't been set already
            if col in sup_mg.sales:
                df_sales = fill_from_df(df_sales, sup_mg.sales, "key_sale", col)
            if col in sup_mg.universe:
                df_universe = fill_from_df(df_universe, sup_mg.universe, "key", col)
    
    sup.sales = df_sales
    sup.universe = df_universe
    
    return sup


def _spatial_lag_kernel(
    source_coords: np.ndarray,
    source_values: np.ndarray,
    target_coords: np.ndarray,
    k: int,
    d_scale: float,
):
    """Gaussian-kernel spatial lag of ``source_values`` evaluated at ``target_coords``.

    For each target point: the weighted average of the ``k`` nearest source points, where
    the weight is ``exp(-d^2 / 2*sigma^2)`` and ``sigma`` is the mean distance to those k
    neighbors (so the kernel adapts to local sale density), normalized to sum to 1. Also
    returns a fixed-bandwidth confidence in [0, 1], comparing the neighbors' inverse-square
    "information mass" against what k neighbors at ``d_scale`` would supply.

    Returns ``(lag, confidence)``, both 1-D arrays of length ``len(target_coords)``. Targets
    with no usable geometry come back as NaN lag / 0 confidence, for the caller to fill.
    Asking for more neighbors than there are sources is fine: ``k`` is clamped to what is
    available.
    """
    target_coords = np.asarray(target_coords, dtype=float)
    lag = np.full(len(target_coords), np.nan)
    conf = np.zeros(len(target_coords))

    # cKDTree.query rejects non-finite query points outright. A parcel with no geometry
    # simply has no spatial lag, so hold those rows out and let the caller fill them.
    ok = np.isfinite(target_coords).all(axis=1)
    if not ok.any():
        return lag, conf

    k_eff = int(min(len(source_coords), k))
    tree = cKDTree(source_coords)
    distances, indices = tree.query(target_coords[ok], k=k_eff)

    # Ensure that distances and indices are 2D arrays (if k==1, reshape them)
    if k_eff == 1:
        distances = np.asarray(distances)[:, None]
        indices = np.asarray(indices)[:, None]

    # For each target, sigma is the mean distance to its k neighbors.
    sigma = distances.mean(axis=1, keepdims=True)
    sigma[sigma == 0] = np.finfo(float).eps  # Avoid division by zero

    weights = np.exp(-(distances**2) / (2 * sigma**2))
    weights_norm = weights / weights.sum(axis=1, keepdims=True)

    neighbor_values = np.asarray(source_values)[indices]
    lag[ok] = (np.asarray(weights_norm) * np.asarray(neighbor_values)).sum(axis=1)

    # Confidence: raw inverse-square information mass against a fixed bandwidth.
    distances_safe = distances.copy()
    distances_safe[distances_safe == 0] = np.finfo(float).eps  # protect division by 0
    info_mass = (1.0 / distances_safe**2).sum(axis=1)  # sum of 1/d^2
    conf[ok] = np.clip(1.0 - (k_eff / d_scale**2) / info_mass, 0.0, 1.0)

    return lag, conf


# The sale-price lags, by the names `data.process.enrich.spatial_lag.sales` takes (free of the price field's name,
# so they read the same with or without time adjustment): the price, and per area of building, per area of land, and
# for vacant land.
SPATIAL_LAG_SALES = ("price", "price_impr", "price_land", "price_vacant")


def spatial_lag_plan(s_sl: dict) -> tuple[bool, set[str]]:
    """Whether `spatial_lag.only` is set, and which sale-price lags to compute.

    Without ``only`` every sale-price lag is computed, as always, and ``sales`` is ignored. With ``only: true``,
    exactly those named in ``sales`` (none when it's absent); an unknown name is an error, listing the four.
    """
    only = bool(s_sl.get("only", False))
    sales = s_sl.get("sales")
    if sales is not None:
        unknown = [x for x in sales if x not in SPATIAL_LAG_SALES]
        if unknown:
            raise ValueError(
                f"data.process.enrich.spatial_lag.sales: unknown {unknown}. Use any of {list(SPATIAL_LAG_SALES)}."
            )
    if not only:
        return False, set(SPATIAL_LAG_SALES)
    return True, set(sales or [])


def _enrich_sup_spatial_lag_for_model_group(
    sup: SalesUniversePair, 
    settings: dict, 
    model_group: str,
    verbose: bool = False
) -> SalesUniversePair:
    
    unit = area_unit(settings)
    s_sl = (
        settings.get("data", {})
        .get("process", {})
        .get("enrich", {})
        .get("spatial_lag", {})
    )
    
    s_mgs = s_sl.get("model_groups", {})
    if model_group not in s_mgs:
        warnings.warn(f"Could not find model entry \"{model_group}\" in process.enrich.spatial_lag.model_groups, skipping...")
        return None
    
    entry = s_mgs.get(model_group)
    sample_from_mgs = entry.get("sample_from", [])
    if len(sample_from_mgs) == 0:
        raise ValueError(f"'process.enrich.spatial_lag.model_groups.{model_group}' does not specify \"sample_from\"! Provide an explicit list of model groups you are sampling from. A safe default is just the same model group.")
    
    BANDWIDTH_MILES = 0.5  # distance at which confidence --> 0
    METRES_PER_MILE = 1609.344
    D_SCALE = BANDWIDTH_MILES * METRES_PER_MILE

    df_sales = sup.sales.copy()
    df_universe = sup.universe.copy()

    df_hydrated = get_hydrated_sales_from_sup(sup)
    train_keys, test_keys = get_train_test_keys(df_hydrated, settings)
    
    # only WRITE TO the given model group
    df_hydrated_mg = df_hydrated[df_hydrated["model_group"].eq(model_group)]
    df_sales = df_sales[df_sales["key_sale"].isin(df_hydrated_mg["key_sale"].values)]
    df_universe = df_universe[df_universe["model_group"].eq(model_group)]
    
    # only SAMPLE FROM the designated source model groups
    df_hydrated = df_hydrated[df_hydrated["model_group"].isin(sample_from_mgs)]
    
    sale_field = get_sale_field(settings)
    sale_field_vacant = f"{sale_field}_vacant"

    per_land_field = f"{sale_field}_land_{unit}"
    per_impr_field = f"{sale_field}_impr_{unit}"

    if per_land_field not in df_hydrated:
        df_hydrated[per_land_field] = div_series_z_safe(
            df_hydrated[sale_field], df_hydrated[f"land_area_{unit}"]
        )
    if per_impr_field not in df_hydrated:
        df_hydrated[per_impr_field] = div_series_z_safe(
            df_hydrated[sale_field], df_hydrated[f"bldg_area_finished_{unit}"]
        )
    if sale_field_vacant not in df_hydrated:
        df_hydrated[sale_field_vacant] = None
        df_hydrated[sale_field_vacant] = df_hydrated[sale_field].where(
            df_hydrated[f"bldg_area_finished_{unit}"].le(0)
            & df_hydrated[f"land_area_{unit}"].gt(0)
        )

    value_fields = [sale_field, sale_field_vacant, per_land_field, per_impr_field]
    # `only: true`: just the sale-price lags `sales` names.
    _, wanted = spatial_lag_plan(s_sl)
    by_name = {
        "price": sale_field,
        "price_vacant": sale_field_vacant,
        "price_land": per_land_field,
        "price_impr": per_impr_field,
    }
    value_fields = [f for f in value_fields if any(by_name[n] == f for n in wanted)]

    # Fold assignments, when this model group runs under cross-validation. The sales-side
    # spatial lag is built out-of-fold from these; see the loop below.
    fold_data = _read_fold_keys(model_group)
    key_to_fold = None
    univ_fold = None
    fold_ids = []
    if fold_data is not None and fold_data["n_folds"] > 1:
        key_to_fold = fold_data["key_to_fold"]
        univ_fold = df_universe["key"].astype(str).map(key_to_fold)
        fold_ids = sorted(set(key_to_fold.values()))

    # Projected universe centroids are the query targets for every value field. Compute
    # them once, lazily -- some value fields bail out before they are needed.
    _univ_coords = {}

    def _get_universe_coords():
        if not _univ_coords:
            crs = get_crs(df_universe, "equal_distance")
            proj = df_universe.to_crs(crs)
            _univ_coords["crs"] = crs
            _univ_coords["coords"] = np.vstack(
                [proj.geometry.centroid.x.values, proj.geometry.centroid.y.values]
            ).T
        return _univ_coords["coords"], _univ_coords["crs"]

    for value_field in value_fields:

        if value_field == sale_field:
            df_sub = df_hydrated.loc[df_hydrated["valid_sale"].eq(True)].copy()
        elif (value_field == sale_field_vacant) or (value_field == per_land_field):
            df_sub = df_hydrated.loc[
                df_hydrated["valid_sale"].eq(True)
                & df_hydrated["vacant_sale"].eq(True)
                & df_hydrated[f"land_area_{unit}"].gt(0)
            ].copy()
        elif value_field == per_impr_field:
            df_sub = df_hydrated.loc[
                df_hydrated["valid_sale"].eq(True)
                & df_hydrated[f"bldg_area_finished_{unit}"].gt(0)
            ].copy()
        else:
            raise ValueError(f"Unknown value field: {value_field}")

        if df_sub.empty:
            df_universe[f"spatial_lag_{value_field}"] = 0
            df_sales[f"spatial_lag_{value_field}"] = 0
            continue
        
        df_sub = df_sub[~pd.isna(df_sub["latitude"]) & ~pd.isna(df_sub["longitude"])]

        # Choose the number of nearest neighbors to use
        k = s_sl.get("sale_price", 5)  # adjust this number as needed

        df_sub_train = df_sub.loc[df_sub["key_sale"].isin(train_keys)].copy()

        if len(df_sub_train) <= (k + 1):
            # Not enough training sales to build a surface. Write zeros rather than leaving
            # the column off entirely: a missing column is a KeyError deep inside the model
            # runner, which takes down every other model group with it.
            warnings.warn(
                f"Spatial lag for '{value_field}' in model group '{model_group}': only "
                f"{len(df_sub_train)} training sales (need > {k + 1}); writing zeros."
            )
            df_universe[f"spatial_lag_{value_field}"] = 0
            df_sales[f"spatial_lag_{value_field}"] = 0
            continue

        universe_coords, crs_equal_distance = _get_universe_coords()

        # Get the coordinates for the sales training parcels
        df_sub_train_proj = df_sub_train.to_crs(crs_equal_distance)
        sales_coords_train = np.vstack(
            [
                df_sub_train_proj.centroid.geometry.x.values,
                df_sub_train_proj.centroid.geometry.y.values,
            ]
        ).T
        sales_values_train = df_sub_train[value_field].values
        median_value = df_sub_train[value_field].median()

        # Baseline surface, built from every training sale. This is what the UNIVERSE
        # (shipped values) sees, and what the post-valuation sales see -- neither is ever a
        # CV holdout, so there is nothing to leak.
        lag_univ, conf_univ = _spatial_lag_kernel(
            sales_coords_train, sales_values_train, universe_coords, k, D_SCALE
        )

        # Surface the SALES rows see. Under cross-validation every trainable sale is a
        # holdout in exactly one fold, and the baseline surface above would hand its parcel
        # a neighbor at distance zero -- its own sale price, which then dominates the
        # Gaussian kernel. So each fold's parcels get their own surface, rebuilt from the
        # sales OUTSIDE that fold. Folds are parcel-grouped, so dropping a fold's parcels
        # drops every sale of theirs at once. With no folds.csv (legacy single-split mode)
        # this is a no-op and the sales rows keep the baseline surface, as before.
        lag_sales, conf_sales = lag_univ, conf_univ
        if univ_fold is not None:
            lag_sales, conf_sales = lag_univ.copy(), conf_univ.copy()
            src_fold = df_sub_train["key"].astype(str).map(key_to_fold)
            for f in fold_ids:
                target_mask = (univ_fold == f).values
                if not target_mask.any():
                    continue
                src_mask = src_fold.ne(f).values
                if src_mask.sum() <= (k + 1):
                    # Too little left outside this fold to build an honest surface. Leave
                    # these NaN so they fall through to the median fill below, rather than
                    # silently keeping the leaky baseline value.
                    lag_sales[target_mask] = np.nan
                    conf_sales[target_mask] = 0.0
                    continue
                lag_f, conf_f = _spatial_lag_kernel(
                    sales_coords_train[src_mask],
                    sales_values_train[src_mask],
                    universe_coords[target_mask],
                    k,
                    D_SCALE,
                )
                lag_sales[target_mask] = lag_f
                conf_sales[target_mask] = conf_f

        col = f"spatial_lag_{value_field}"
        col_conf = f"{col}_confidence"

        # Add the spatial lag as a new column, filling NaNs with the median of the
        # original field
        df_universe[col] = pd.Series(lag_univ, index=df_universe.index).fillna(
            median_value
        )
        df_universe[col_conf] = conf_univ

        # Add the new fields to sales, from the out-of-fold surface. Mapped by parcel key
        # rather than merged, so that re-running on an already-enriched frame overwrites
        # the columns instead of spawning _x/_y duplicates -- and so a duplicated universe
        # key can't silently fan a sale out into several rows.
        univ_keys = pd.Index(df_universe["key"].astype(str))
        first = ~univ_keys.duplicated()
        sales_keys = df_sales["key"].astype(str)
        df_sales[col] = (
            sales_keys.map(pd.Series(lag_sales[first], index=univ_keys[first]))
            .fillna(median_value)
            .values
        )
        df_sales[col_conf] = (
            sales_keys.map(pd.Series(conf_sales[first], index=univ_keys[first]))
            .fillna(0.0)
            .values
        )

    df_test = df_sales.loc[df_sales["key_sale"].isin(test_keys)].copy()
    
    # we pass in the original sup.universe so we can re-select model groups properly within this function
    df_universe_enriched = _enrich_universe_spatial_lag(
        sup.universe,
        df_test,
        model_group=model_group,
        sample_from_mgs=sample_from_mgs,
        settings=settings
    )
    
    # we merge back all new spatial lag fields back into the universe
    sl_fields = [field for field in df_universe_enriched.columns if field.startswith("spatial_lag_")]
    for field in sl_fields:
        df_universe = fill_from_df(df_universe, df_universe_enriched, "key", field)
    
    # we return a new sup containing our modified sales & universe
    sup = SalesUniversePair(df_sales, df_universe)
    return sup


def get_train_test_keys(df_in: pd.DataFrame, settings: dict):
    """Get the training and testing keys for the sales DataFrame.

    This function gets the train/test keys for each model group defined in the settings,
    combines them into a single mask for the sales DataFrame, and returns the keys for
    training and testing as numpy arrays.

    Parameters
    ----------
    df_in : pd.DataFrame
        Input DataFrame containing sales data.
    settings : dict
        Settings dictionary

    Returns
    -------
    tuple
        A tuple containing two numpy arrays: keys_train and keys_test.
        - keys_train: keys for training set
        - keys_test: keys for testing set
    """

    model_group_ids = get_model_group_ids(settings, df_in)

    # an empty mask the same size as the input DataFrame
    mask_train = pd.Series(np.zeros(len(df_in), dtype=bool), index=df_in.index)
    mask_test = pd.Series(np.zeros(len(df_in), dtype=bool), index=df_in.index)

    for model_group in model_group_ids:
        # Read the split keys for the model group
        test_keys, train_keys = read_split_keys(model_group)

        # Filter the DataFrame based on the keys
        mask_test |= df_in["key_sale"].isin(test_keys)
        mask_train |= df_in["key_sale"].isin(train_keys)

    keys_test = df_in.loc[mask_test, "key_sale"].values
    keys_train = df_in.loc[mask_train, "key_sale"].values

    return keys_train, keys_test


def get_train_test_masks(df_in: pd.DataFrame, settings: dict):
    """Get the training and testing masks for the sales DataFrame.

    This function gets the train/test masks for each model group defined in the settings,
    combines them into a single mask for the sales DataFrame, and returns the masks as pandas Series

    Parameters
    ----------
    df_in : pd.DataFrame
        Input DataFrame containing sales data.
    settings : dict
        Settings dictionary

    Returns
    -------
    tuple
        A tuple containing two pandas Series: mask_train and mask_test.
        - mask_train: boolean mask for training set
        - mask_test: boolean mask for testing set
    """
    model_group_ids = get_model_group_ids(settings, df_in)

    # an empty mask the same size as the input DataFrame
    mask_train = pd.Series(np.zeros(len(df_in), dtype=bool), index=df_in.index)
    mask_test = pd.Series(np.zeros(len(df_in), dtype=bool), index=df_in.index)

    for model_group in model_group_ids:
        # Read the split keys for the model group
        test_keys, train_keys = read_split_keys(model_group)

        # Filter the DataFrame based on the keys
        mask_test |= df_in["key_sale"].isin(test_keys)
        mask_train |= df_in["key_sale"].isin(train_keys)

    return mask_train, mask_test


#######################################
# PRIVATE
#######################################


def _enrich_data(
    sup: SalesUniversePair,
    s_enrich: dict,
    dataframes: dict[str, pd.DataFrame],
    settings: dict,
    verbose: bool = False,
) -> SalesUniversePair:
    """
    Enrich both sales and universe data based on enrichment instructions.

    Applies enrichment operations (e.g., spatial and basic enrichment) to both the
    "sales" and "universe" DataFrames.

    Parameters
    ----------
    sup : SalesUniversePair
        The SalesUniversePair containing sales and universe data.
    s_enrich : dict
        Enrichment instructions.
    dataframes : dict[str, pd.DataFrame]
        Dictionary of additional DataFrames.
    settings : dict
        Settings dictionary.
    verbose : bool, optional
        If True, prints progress information.

    Returns
    -------
    SalesUniversePair
        Enriched SalesUniversePair.
    """

    if verbose:
        print(f"Enriching data...")

    df_sales = sup.sales
    df_univ = sup.universe
    census_missing = None

    if s_enrich is not None:

        # do spatial joins on user data
        df_univ = _enrich_df_spatial_joins(
            df_univ, s_enrich, dataframes, settings, verbose=verbose
        )

        # add building footprints
        df_univ = _enrich_df_overture(
            df_univ, s_enrich, dataframes, settings, verbose=verbose
        )

        # add lat/lon/rectangularity etc.
        df_univ = _basic_geo_enrichment(df_univ, s_enrich, settings, verbose=verbose)
        
        # handle Census enrichment for universe if enabled
        if "census" in s_enrich:
            try:
                df_univ = _enrich_df_census(
                    df_univ, s_enrich.get("census", {}), verbose=verbose
                )
            except CensusUnavailable as e:
                census_missing = _census_or_stop(e, s_enrich["census"])

        # handle distance enrichment for universe if enabled
        if "distances" in s_enrich:
            df_univ = _enrich_df_distances(
                df_univ,
                s_enrich.get("distances", {}),
                dataframes,
                verbose=verbose,
                use_cache=True,
            )

        # handle frontage along shapes (waterfront etc.) for universe if enabled
        if "frontage" in s_enrich:
            df_univ = _enrich_df_frontage(
                df_univ,
                s_enrich.get("frontage", {}),
                dataframes,
                settings,
                verbose=verbose,
                use_cache=True,
            )

        # handle USGS 3DEP DEM enrichment for universe if enabled
        if "dem" in s_enrich:
            df_univ = _enrich_df_dem(
                df_univ,
                s_enrich.get("dem", {}),
                settings,
                verbose=verbose,
                use_cache=True,
            )

        if "permits" in s_enrich:
            df_univ = _enrich_permits(
                df_univ, s_enrich, dataframes, settings, is_sales=False, verbose=verbose
            )
            df_sales = _enrich_permits(
                df_sales, s_enrich, dataframes, settings, is_sales=True, verbose=verbose
            )

        # fill in missing data based on geospatial patterns (should happen after all other enrichments have been done)
        if "infer" in s_enrich:
            df_univ = _enrich_spatial_inference(
                df_univ, s_enrich, dataframes, settings, verbose=verbose
            )

    # User calcs apply at the VERY end of enrichment, after all automatic enrichments have been applied
    if s_enrich is not None:
        df_univ = _enrich_df_basic(
            df_univ,
            s_enrich,
            dataframes,
            settings,
            is_sales=False,
            verbose=verbose,
        )
        
        df_sales = _enrich_df_basic(
            df_sales,
            s_enrich,
            dataframes,
            settings,
            is_sales=True,
            verbose=verbose
        )

    # Enforce vacant status
    df_univ = _enrich_vacant(df_univ, settings, "universe")
    df_sales = _enrich_vacant(df_sales, settings, "sales")

    sup.set("universe", df_univ)
    sup.set("sales", df_sales)

    if census_missing is not None:
        print(f"\n⚠️ {census_missing}")

    return sup


def _stamp_census_regions(
    df: pd.DataFrame | gpd.GeoDataFrame, geoid_col: str = "std_geoid"
) -> pd.DataFrame | gpd.GeoDataFrame:
    """Derive census region location fields from the block-group GEOID.

    The Census enrichment builds a 12-digit standardized GEOID
    (state(2) + county(3) + tract(6) + block group(1)) purely as a spatial-join key.
    This stamps two location columns derived from it:

    - ``census_block_group``: the full 12-digit block-group GEOID.
    - ``census_tract``: the 11-digit tract GEOID (state + county + tract).

    These are the only census geographies that vary within a single locality (one
    state+county FIPS); county/state are constant and finer/orthogonal geographies are
    not present in the fetched data. Both names are already classified as categorical
    locations in the settings template and defined in the data dictionary, so once
    stamped they are auto-discovered by spatial lag, area stats, ratio-study breakdowns,
    and equity studies.

    Non-clobbering: a column that is already present (e.g. supplied from another source)
    is left untouched. ``NaN`` GEOIDs (parcels with no matching block group) propagate as
    ``NaN``.

    Parameters
    ----------
    df : pandas.DataFrame or geopandas.GeoDataFrame
        DataFrame containing the block-group GEOID column.
    geoid_col : str, optional
        Name of the GEOID column. Defaults to "std_geoid".

    Returns
    -------
    pandas.DataFrame or geopandas.GeoDataFrame
        The DataFrame with ``census_tract`` / ``census_block_group`` stamped where absent.
    """
    if geoid_col not in df.columns:
        return df
    geoid = df[geoid_col].astype("string")
    if "census_block_group" not in df.columns:
        df["census_block_group"] = geoid  # full 12-digit block-group GEOID
    if "census_tract" not in df.columns:
        df["census_tract"] = geoid.str[:11]  # state + county + tract
    return df


def _census_or_stop(error: CensusUnavailable, census_settings: dict) -> str:
    """Stop the run because the Census data is missing or, if the settings allow that, say so and return a reminder."""
    path = "data.process.enrich.census"
    if census_settings.get("optional", False) or (error.no_key and census_settings.get("skip_without_key", False)):
        reminder = (
            f"This run has no Census data (incomes, rents, population, and the census tract and block group it adds): {error}. "
            "Models that list those fields leave them out, so values can differ from a run that has them."
        )
        print(f"⚠️ {reminder}")  # printed, since warnings can be switched off without anyone meaning to
        return reminder
    if error.no_key:
        fix = "Get a free key at https://api.census.gov/data/key_signup.html and add CENSUS_API_KEY=your_key to your .env file"
    else:
        fix = "Run this again later if the Census servers are down"
    raise CensusUnavailable(
        f"Census data is turned on, but {error}.\n"
        f"- {fix}.\n"
        f'- Or set "enabled": false in {path} to leave Census data out.\n'
        f'- Or set "optional": true in {path} to go on without it whenever it can\'t be had. Values can then differ from run to run.',
        no_key=error.no_key,
    ) from error


def _enrich_df_census(
    df_in: pd.DataFrame | gpd.GeoDataFrame, census_settings: dict, verbose: bool = False
) -> pd.DataFrame | gpd.GeoDataFrame:
    """Enrich a DataFrame with Census data by performing a spatial join with Census block
    groups.

    Raises CensusUnavailable if the data can't be had, and ValueError for a mistake in the settings.
    """
    if not census_settings.get("enabled", False):
        if verbose:
            print("Census enrichment disabled, skipping...")
        return df_in

    if verbose:
        print("Enriching with Census data...")

    fips_code = census_settings.get("fips")
    if not isinstance(fips_code, str) or not re.fullmatch(r"[0-9]{5}", fips_code):
        raise ValueError(
            "data.process.enrich.census.fips has to be the county's 5-digit FIPS code (state and county), in quotes, "
            f'such as "37081". It is {"missing" if fips_code is None else repr(fips_code)}.'
        )
    year = census_settings.get("year", 2022)
    if type(year) is not int:
        raise ValueError(f"data.process.enrich.census.year has to be a whole number, such as 2022. It is {year!r}.")

    # Whether the run may go on without the data doesn't change the data
    signature = {k: v for k, v in census_settings.items() if k not in ("optional", "skip_without_key")}
    df_out = get_cached_df(df_in, "census", "key", signature)
    if df_out is not None:
        if verbose:
            print("--> found cached data")
        return df_out

    df = df_in.copy()

    if not isinstance(df, gpd.GeoDataFrame):
        raise CensusUnavailable("the parcels have no geometry to match to block groups")

    creds = get_creds_from_env_census()
    if creds is None:
        raise CensusUnavailable("there is no CENSUS_API_KEY in the environment or the .env file", no_key=True)
    census_service = init_service_census(creds)

    if verbose:
        print("Getting Census Data...")

    progress.report("census", message="Downloading census figures and block groups", sub=0.0, part="census")
    census_data, census_boundaries = census_service.get_census_data_with_boundaries(
        fips_code=fips_code, year=year, census_settings=census_settings
    )

    field_map = census_service.get_census_map(census_settings)
    census_cols_to_keep = ["std_geoid"] + [field_map[key] for key in field_map]

    # Filter to columns that actually exist on the boundaries
    census_cols_to_keep = [
        col for col in census_cols_to_keep if col in census_boundaries.columns
    ]

    progress.report("census", message="Finding each parcel's block group", sub=0.7, part="census")
    census_boundaries_subset = census_boundaries[
        ["geometry"] + census_cols_to_keep
    ].copy()

    # Every ACS code for a figure it doesn't give (-666666666, -999999999, ...) as missing: only the first
    # was caught, so the others went in as a real, hugely negative income or rent.
    census_boundaries_subset = null_jam_values(
        census_boundaries_subset, [c for c in census_cols_to_keep if c != "std_geoid"]
    )

    if verbose:
        print("Performing spatial join with Census Data...")

    df = match_to_census_blockgroups(
        gdf=df,
        census_gdf=census_boundaries_subset,
        join_type="left",
        nearest_m=float(census_settings.get("nearest_m", 0) or 0),
    )
    if census_settings.get("stamp_regions", True):
        df = _stamp_census_regions(df)
    df = df.drop(columns="std_geoid", errors="ignore")

    write_cached_df(df_in, df, "census", "key", signature)

    return df


def _enrich_df_dem(
    df_in: pd.DataFrame | gpd.GeoDataFrame,
    dem_settings: dict,
    settings: dict,
    verbose: bool = False,
    use_cache: bool = True,
) -> pd.DataFrame | gpd.GeoDataFrame:
    """Enrich a DataFrame with USGS 3DEP DEM-derived per-parcel stats.

    Adds three columns to the universe:

    - ``elevation_mean_<unit>``  – mean elevation in the locality's length unit
    - ``elevation_stdev_<unit>`` – within-parcel std-dev of elevation ("bumpiness")
    - ``slope_mean_deg``         – mean slope of the parcel in degrees

    Where ``<unit>`` is ``ft`` for imperial localities and ``m`` for metric.
    Behavior:

    - Returns the input unchanged if ``dem.enabled`` is False.
    - Returns the input unchanged (with a warning) if the parcel bbox falls
      outside USGS 3DEP coverage (CONUS, AK, HI, PR).
    """
    if not dem_settings.get("enabled", False):
        if verbose:
            print("DEM enrichment disabled, skipping...")
        return df_in

    if verbose:
        print("Enriching with USGS 3DEP DEM data...")

    if use_cache:
        df_out = get_cached_df(df_in, "dem/all", "key", dem_settings)
        if df_out is not None:
            if verbose:
                print("--> found cached data")
            return df_out

    # DEM enrichment relies on optional geospatial-raster packages that are not
    # imported until they're actually used (deep inside DEMService). A stale
    # environment that hasn't been synced to requirements.txt would otherwise
    # fail with an opaque "No module named ..." swallowed by the catch-all below.
    # Check up front and tell the user exactly how to fix it.
    missing_deps = [
        pkg for pkg in ("rasterio", "seamless_3dep")
        if importlib.util.find_spec(pkg) is None
    ]
    if missing_deps:
        warnings.warn(
            "DEM enrichment is enabled but required package(s) are not installed: "
            f"{', '.join(missing_deps)}. No elevation/slope columns will be added. "
            "Your environment is likely out of date; run "
            "`pip install -r requirements.txt` (or `pip install rasterio seamless-3dep`) "
            "and re-run this step. Skipping DEM enrichment."
        )
        return df_in

    if not isinstance(df_in, gpd.GeoDataFrame):
        warnings.warn(
            "DEM enrichment needs parcel geometry, but the universe is a plain "
            "DataFrame, not a GeoDataFrame. Make sure your parcels source "
            "(data.load.geo_parcels) loads geometry. Skipping DEM enrichment."
        )
        return df_in

    df = df_in.copy()

    # Move to WGS84 for the USGS query bbox
    original_crs = df.crs
    if original_crs is None:
        if is_likely_epsg4326(df):
            df.set_crs(epsg=4326, inplace=True)
        else:
            warnings.warn(
                "DEM enrichment: parcel GeoDataFrame has no CRS set and the "
                "coordinates don't look like EPSG:4326, so the USGS query bbox "
                "can't be computed. Set a CRS on your parcels source (e.g. "
                "reproject to a known EPSG in preprocessing). Skipping DEM enrichment."
            )
            return df_in
    df_wgs84 = df if df.crs.equals(CRS.from_epsg(4326)) else df.to_crs(epsg=4326)

    west, south, east, north = df_wgs84.total_bounds
    bbox = (float(west), float(south), float(east), float(north))

    if not bbox_in_usgs_coverage(bbox):
        warnings.warn(
            f"DEM enrichment: parcel bbox {bbox} is outside USGS 3DEP coverage "
            "(only CONUS, AK, HI, and PR are covered). If this locality is "
            "genuinely outside that footprint, set data.process.enrich.dem.enabled "
            "to false to silence this. Skipping DEM enrichment."
        )
        return df_in

    resolution_m = int(dem_settings.get("resolution_m", 10))
    # A margin round the parcels: reprojecting to UTM leaves empty cells along the edges, and a cell's slope needs
    # its neighbours, so parcels on the outer edge got no slope (and, right on it, no elevation).
    bbox = pad_bbox(bbox, max(8 * resolution_m, 100))

    try:
        service = init_service_dem(dem_settings)
        progress.report("elevation", message="Downloading elevation tiles", sub=0.0, part="elevation")
        dem_path = service.get_dem_for_bbox(bbox, resolution_m=resolution_m, verbose=verbose)
        progress.report("elevation", message="Projecting the elevation", sub=0.5, part="elevation")
        utm_dem_path = service.reproject_to_utm(dem_path, bbox, verbose=verbose)
        progress.report("elevation", message="Working out slopes", sub=0.6, part="elevation")
        slope_path = service.compute_slope_raster(utm_dem_path, verbose=verbose)
        progress.report("elevation", message="Elevation and slope for each parcel", sub=0.75, part="elevation")
        stats = service.compute_parcel_stats(df_wgs84, utm_dem_path, slope_path, verbose=verbose)
    except Exception as e:
        warnings.warn(
            f"DEM enrichment failed and was skipped: {e}. No elevation/slope "
            "columns were added. This is usually a transient network error "
            "fetching USGS 3DEP tiles — re-run to retry. Re-run with verbose=True "
            "for the full traceback."
        )
        if verbose:
            print(f"Traceback: {traceback.format_exc()}")
        return df_in

    # Unit conversion: native stats are meters; convert to locality short-distance unit.
    unit = get_short_distance_unit(settings)
    if unit == "ft":
        stats[f"elevation_mean_ft"] = stats["elevation_mean_m"] * 3.28084
        stats[f"elevation_stdev_ft"] = stats["elevation_stdev_m"] * 3.28084
        stats = stats.drop(columns=["elevation_mean_m", "elevation_stdev_m"])

    df_merged = df.copy()
    for col in stats.columns:
        df_merged[col] = stats[col].values

    write_cached_df(df_in, df_merged, "dem/all", "key", dem_settings)
    return df_merged


def _collapse_features_by_name(gdf: gpd.GeoDataFrame, name_field: str = "name") -> gpd.GeoDataFrame:
    """Collapse features that share a name into a single (multi)polygon.

    OSM frequently returns one real-world feature as several elements (a multipolygon
    relation plus its member ways, or a course split into parts), all carrying the same
    name. Left alone, each becomes its own ``store_top`` distance column with an identical
    id -- producing duplicate columns that corrupt downstream caching. Dissolving same-named
    features to their union yields one feature per name and computes distance to the nearest
    part, so no information is lost. Features without a usable name are left untouched.
    """
    if gdf is None or len(gdf) == 0 or name_field not in gdf.columns:
        return gdf
    if not gdf[name_field].duplicated().any():
        return gdf
    named = gdf[gdf[name_field].notna()].copy()
    unnamed = gdf[gdf[name_field].isna()].copy()
    # union geometry per name; keep the first row's other attributes
    dissolved = named.dissolve(by=name_field, aggfunc="first").reset_index()
    if len(unnamed) > 0:
        dissolved = gpd.GeoDataFrame(
            pd.concat([dissolved, unnamed], ignore_index=True),
            geometry="geometry", crs=gdf.crs,
        )
    return dissolved


class _SourceDistanceError(ValueError):
    """A distance feature from the user's own file failed: raised, not just warned about."""


def _enrich_df_distances(
    df_in: pd.DataFrame | gpd.GeoDataFrame,
    dist_settings: dict,
    dataframes: dict[str, pd.DataFrame],
    verbose: bool = False,
    use_cache: bool = False,
) -> pd.DataFrame | gpd.GeoDataFrame:
    """Enrich a DataFrame with OpenStreetMap data by calculating distances to all
    features.
    """

    if verbose:
        print("Enriching with OpenStreetMap data...")

    if use_cache:
        df_out = get_cached_df(df_in, "osm/all", "key", dist_settings)
        if df_out is not None:
            if verbose:
                print("--> found cached data")
            return df_out

    df = df_in.copy()

    try:
        if not dist_settings.get("enabled", False):
            if verbose:
                print("OpenStreetMap enrichment disabled, skipping all OSM features")
            return df

        # Initialize OpenStreetMap service
        osm_service = init_service_openstreetmap(dist_settings)

        # Convert DataFrame to GeoDataFrame if it isn't already
        if not isinstance(df, gpd.GeoDataFrame):
            warnings.warn(
                "DataFrame is not a GeoDataFrame, skipping OpenStreetMap enrichment"
            )
            return df

        # Ensure the GeoDataFrame is in WGS84 (EPSG:4326) before getting bounds
        original_crs = df.crs

        if original_crs is None:
            warnings.warn("GeoDataFrame has no CRS set, attempting to infer EPSG:4326")
            if is_likely_epsg4326(df):
                df.set_crs(epsg=4326, inplace=True)
            else:
                raise ValueError("Cannot determine CRS of input GeoDataFrame")
        elif not original_crs.equals(CRS.from_epsg(4326)):
            df = df.to_crs(epsg=4326)

        if "latitude" not in df or "longitude" not in df:
            raise ValueError(
                "DataFrame must contain 'latitude' and 'longitude' columns for OpenStreetMap enrichment"
            )

        north = df["latitude"].max()
        south = df["latitude"].min()
        east = df["longitude"].max()
        west = df["longitude"].min()

        bbox = [west, south, east, north]

        def get_feature(thing: str, _bbox: Tuple[float, float, float, float], s: dict, _use_cache: bool = True):
            use_osm = s.get("osm", False)
            source = s.get("source", None)
            if use_osm:
                return osm_service.get_features(thing, _bbox, s, _use_cache)
            elif source:
                df = None
                if source in dataframes:
                    df = dataframes[source]
                    if df is not None:
                        if "geometry" not in df.columns:
                            raise ValueError(f"Distance entry ({thing}) source dataframe with id \"{source}\" has no geometry!")
                if df is None:
                    raise ValueError(f"Could not find dataframe with id \"{source}\" matching distance entry ({thing}.source={source})")
                return osm_service.get_features(thing, _bbox, s, _use_cache, df)
            else:
                raise ValueError(f"Distance entry ({thing}) must have either \"osm\" or \"source\" field!")

        default_configs = {
            "coastline": {
                "verbose_label": "coastline",
                "store_top": False,
                "error_method": "warn",
                "sort_field": "length",
                "type_field": "natural",
                "tags": {"natural": "coastline"},
            },
            "water_bodies": {
                "verbose_label": "water bodies",
                "store_top": True,
                "error_method": "print",  # print error message with traceback
                "sort_field": "area",  # field to sort by for top features
                "type_field": "water",  # field containing feature type for unnamed features
            },
            "transportation": {
                "verbose_label": "transportation networks",
                "store_top": False,  # no top features for transportation
                "error_method": "warn",  # use warnings.warn
                "sort_field": "length",
                "type_field": "highway",
            },
            "educational": {
                "verbose_label": "educational institutions",
                "store_top": True,
                "error_method": "warn",
                "sort_field": "area",
                "type_field": "amenity",
            },
            "parks": {
                "verbose_label": "parks",
                "store_top": True,
                "error_method": "warn",
                "sort_field": "area",
                "type_field": "leisure",
            },
            "golf_courses": {
                "verbose_label": "golf courses",
                "store_top": True,
                "error_method": "warn",
                "sort_field": "area",
                "type_field": "leisure",
            },
        }

        features_config = {}

        for key in dist_settings:
            if key == "enabled":
                continue
            features_config[key] = dist_settings[key]

        # Project parcels to the equal-distance CRS ONCE and reuse across every feature
        # and named-feature distance call below, instead of re-projecting all parcels on
        # each call (the dominant cost when many features / store_top are configured).
        crs_eq = get_crs(df, "equal_distance")
        parcels_proj = df[["key", "geometry"]].to_crs(crs_eq)

        # Loop through each feature configuration:
        n_features = sum(1 for c in features_config.values() if c.get("enabled", True))
        done_features = 0
        for feature, config in features_config.items():
            # Check if feature is enabled in the osm_settings
            if config.get("enabled", True):
                # A checkpoint between features: progress, and where the caller can skip distances.
                label = config.get("verbose_label", feature).replace("_", " ")
                progress.report(
                    "distances",
                    message=f"{label[:1].upper()}{label[1:]} ({done_features + 1} of {n_features})",
                    sub=done_features / max(1, n_features),
                    part="distances",
                )
                done_features += 1

                default_config = default_configs.get(feature, {})
                for key in default_config:
                    if key not in config:
                        config[key] = default_config[key]

                if verbose:
                    print(f"--> Getting {feature}...")
                try:
                    # Call the designated getter function
                    is_osm = config.get("osm", False)
                    result = get_feature(
                        thing=feature,
                        _bbox=bbox,
                        s=config,
                        _use_cache=use_cache
                    )
                    if verbose:
                        if result.empty:
                            print(f"    No {config.get('verbose_label', feature)} found")
                        else:
                            print(f"--> Found {len(result)} {config.get('verbose_label',feature)}")
                            pd.set_option("display.max_columns", None)
                            pd.set_option("display.max_rows", None)
                            pd.set_option("display.width", 1000)

                    if not result.empty:
                        # Get distance settings from distances configuration
                        feature_id = f"osm_{feature}" if is_osm else feature
                        max_distance = config.get("max_distance", None)
                        unit = config.get("unit", "km")

                        if verbose:
                            print(f"\nDistance settings for {feature_id}:")
                            print(f"max_distance: {max_distance}")
                            print(f"unit: {unit}")
                            print()

                        # Calculate distances to all features
                        df = _do_perform_distance_calculations_osm(
                            df, result, feature_id, max_distance=max_distance, unit=unit,
                            parcels_proj=parcels_proj,
                        )

                        # If store_top is enabled, calculate distances to top features
                        if config.get("store_top", False) and config.get("top_n", 0) > 0:
                            # Collapse same-named features (OSM often returns one feature as
                            # several same-named elements) so each named feature yields exactly
                            # one distance column rather than duplicate columns.
                            feats = _collapse_features_by_name(result, "name")
                            # Get top features based on configured sort field
                            sort_field = config.get("sort_field")
                            if sort_field in feats.columns:
                                top_features = feats.nlargest(
                                    config["top_n"], sort_field
                                )
                            else:
                                # Fallback to first numeric column or just take first N
                                numeric_cols = feats.select_dtypes(
                                    include=[np.number]
                                ).columns
                                if len(numeric_cols) > 0:
                                    top_features = feats.nlargest(
                                        config.get("top_n", 1), numeric_cols[0]
                                    )
                                else:
                                    top_features = feats.head(
                                        config.get("top_n", 1)
                                    )

                            # Calculate distances to each top feature
                            seen_feature_ids = set()
                            for idx, top_feature in top_features.iterrows():
                                # Try to get name, fallback to type + index if no name
                                feature_name = None
                                if "name" in top_feature and pd.notna(
                                    top_feature["name"]
                                ):
                                    feature_name = str(top_feature["name"])
                                else:
                                    # Use type field if available
                                    type_field = config.get("type_field")
                                    if type_field in top_feature and pd.notna(
                                        top_feature[type_field]
                                    ):
                                        feature_type = str(top_feature[type_field])
                                        feature_name = f"{feature_type}_{idx}"
                                    else:
                                        feature_name = f"feature_{idx}"

                                # Clean the feature name
                                feature_name = _clean_series(pd.Series([feature_name]))[
                                    0
                                ]

                                # Belt-and-suspenders on top of _collapse_features_by_name:
                                # never emit the same feature column twice (e.g. if two raw
                                # names clean to the same slug).
                                col_id = f"{feature_id}_{feature_name}"
                                if col_id in seen_feature_ids:
                                    continue
                                seen_feature_ids.add(col_id)

                                # Create single-feature GeoDataFrame
                                feature_gdf = gpd.GeoDataFrame(
                                    geometry=[top_feature.geometry], crs=result.crs
                                )

                                # Calculate distance to this top feature using same distance settings
                                df = _do_perform_distance_calculations_osm(
                                    df,
                                    feature_gdf,
                                    col_id,
                                    max_distance=max_distance,
                                    unit=unit,
                                    parcels_proj=parcels_proj,
                                )

                except Exception as e:
                    err_msg = f"Failed to get {config.get('verbose_label', feature)}: {str(e)}"
                    if config.get("source") and not config.get("osm", False):
                        # The user's own file: stop and say why, rather than leave the feature out.
                        raise _SourceDistanceError(err_msg) from e
                    if config.get("error_method", None) == "warn":
                        warnings.warn(err_msg)
                    else:
                        print("ERROR " + err_msg)
                        print("Traceback: " + traceback.format_exc())

        write_cached_df(df_in, df, "osm/all", "key", dist_settings)

        return df

    except _SourceDistanceError:
        raise
    except Exception as e:
        warnings.warn(f"Failed to enrich with OpenStreetMap data: {str(e)}")
        return df


_FRONTAGE_PARAMS = [
    "spacing",
    "max_ray_length",
    "max_overlap_frac",
    "close_gaps",
    "line_sides",
    "ray_length_field",
    "through_depth",
    "share_common_land",
    "line_sides_field",
    "share_field",
]

# Options of the built-in OpenStreetMap waterfront entry, passed to build_waterfront_shapes
_WATERFRONT_PARAMS = [
    "canal_max_width",
    "ocean_min_fetch",
    "ocean_share",
    "min_area",
    "ocean_ray_length",
    "canal_min_aspect",
    "canal_min_slenderness",
    "waterway_ray_length",
    "share_types",
]


def enrich_df_frontage(
    df_in: gpd.GeoDataFrame,
    shapes: gpd.GeoDataFrame,
    feature: str,
    settings: dict,
    config: dict | None = None,
    verbose: bool = False,
) -> gpd.GeoDataFrame:
    """Tag every parcel with how much frontage it has on a set of shapes.

    Rays are cast outward from the perimeter of the shapes (or to both sides of line
    shapes), and each ray credits the first parcel it meets, so only parcels that
    actually face the shape get frontage: see
    :func:`openavmkit.utilities.frontage.calc_shape_frontage`.

    Parameters
    ----------
    df_in : gpd.GeoDataFrame
        Parcels, with a ``key`` column.
    shapes : gpd.GeoDataFrame
        The shapes to measure frontage along: polygons, lines, or both.
    feature : str
        An id for these shapes, which names the output columns ("waterfront", say).
    settings : dict
        Settings dictionary. Decides the unit (feet or meters) of the output.
    config : dict or None, optional
        Options, the same as one entry of ``data.process.enrich.frontage`` in the
        settings: ``type_field``, ``type_map``, ``name_field``, ``review_field``,
        ``review_share``, ``mixed_share``, ``min_frontage``, ``spacing``, ``max_ray_length``, ``max_overlap_frac``, ``close_gaps``,
        ``line_sides``, ``through_depth``, ``share_common_land``, ``share_field``. Lengths are in meters.
    verbose : bool, optional
        If True, prints progress information. Default is False.

    Returns
    -------
    gpd.GeoDataFrame
        The parcels with these columns added, where ``<stem>`` is ``feature`` (or
        ``osm_<feature>`` if ``config`` says the shapes are from OpenStreetMap):

        - ``<stem>_frontage_<unit>``: total frontage, 0 for parcels with none
        - ``is_<feature>`` (``osm_is_<feature>``): whether the parcel fronts on the shapes
        - ``<stem>_<type>_<unit>``: frontage on each type of shape (with ``type_field``)
        - ``<stem>_type``: the type the parcel has most frontage on (with ``type_field``)
        - ``<stem>_name``: the name of the shape the parcel has most frontage on (with
          ``name_field``)
        - ``<stem>_review``: why the parcel deserves a second look, or "NONE"
    """
    config = config or {}
    stem = get_frontage_stem(feature, config)
    col_flag = get_frontage_flag(feature, config)
    unit = get_short_distance_unit(settings) or "ft"
    type_field = config.get("type_field")
    name_field = config.get("name_field")
    review_field = config.get("review_field")
    min_frontage = config.get("min_frontage", 3.0)

    for field in (type_field, name_field, review_field):
        if field is not None and field not in shapes.columns:
            raise ValueError(
                f'Frontage entry "{feature}" names a field "{field}" that its shapes '
                f"do not have. They have: {[c for c in shapes.columns if c != 'geometry']}"
            )

    shp = shapes
    types = None
    if type_field is not None:
        shp = shapes.copy()
        raw = shp[type_field]
        type_map = config.get("type_map")
        if type_map:
            raw = raw.map(lambda v: type_map.get(v, type_map.get(str(v), v)))
        slugs = _clean_series(raw.fillna("other"))
        shp[type_field] = slugs.where(slugs.ne(""), "other")
        types = sorted(set(shp[type_field].unique()) | set(config.get("types", [])))

    group_fields = [f for f in (type_field, name_field, review_field) if f is not None]
    if review_field is not None:
        if shp is shapes:
            shp = shapes.copy()
        reason = shp[review_field].astype(object)
        blank = reason.isna() | reason.astype(str).str.strip().isin(["", "False", "0"])
        shp[review_field] = reason.astype(str).where(~blank, None)
    params = {k: config[k] for k in _FRONTAGE_PARAMS if k in config}
    if verbose:
        print(f"--> Casting rays from {len(shp)} {feature} shapes...")
    long = calc_shape_frontage(df_in, shp, group_fields=group_fields, **params)
    wide = summarize_shape_frontage(
        long,
        stem,
        unit=unit,
        types=types,
        type_field=type_field,
        name_field=name_field,
        min_frontage=min_frontage,
        review_field=review_field,
        review_share=config.get("review_share", 0.5),
        mixed_share=config.get("mixed_share", 1 / 3),
    )
    if verbose:
        print(f"    {len(wide)} parcels front on {feature}")

    # every expected column is present even when nothing fronts, so the schema is stable
    col_total = f"{stem}_frontage_{unit}"
    numeric = [col_total] + [f"{stem}_{t}_{unit}" for t in (types or [])]
    text = (
        [f"{stem}_type"] * (type_field is not None)
        + [f"{stem}_name"] * (name_field is not None)
        + [f"{stem}_review"]
    )
    for col in numeric:
        if col not in wide.columns:
            wide[col] = 0.0
    for col in text:
        if col not in wide.columns:
            wide[col] = NO_FRONTAGE

    new_cols = [c for c in wide.columns if c != "key"] + [col_flag]
    clash = [c for c in new_cols if c in df_in.columns]
    if clash:
        raise ValueError(
            f'Frontage entry "{feature}" would overwrite existing columns {clash}. '
            f"Give the entry a different id."
        )

    df_out = df_in.merge(wide, on="key", how="left")
    for col in numeric:
        df_out[col] = df_out[col].fillna(0.0)
    for col in text:
        df_out[col] = df_out[col].astype("object").fillna(NO_FRONTAGE).astype(str)
    df_out[col_flag] = df_out[col_total].gt(0)
    return df_out


def _enrich_df_frontage(
    df_in: pd.DataFrame | gpd.GeoDataFrame,
    frontage_settings: dict,
    dataframes: dict[str, pd.DataFrame],
    settings: dict,
    verbose: bool = False,
    use_cache: bool = False,
) -> pd.DataFrame | gpd.GeoDataFrame:
    """Enrich parcels with their frontage on each of the sets of shapes configured
    under ``data.process.enrich.frontage``.
    """
    if not frontage_settings.get("enabled", False):
        if verbose:
            print(
                "Frontage enrichment disabled. To enable it, add "
                "`data.process.enrich.frontage.enabled = true` to your settings file."
            )
        return df_in

    if not isinstance(df_in, gpd.GeoDataFrame):
        warnings.warn("DataFrame is not a GeoDataFrame, skipping frontage enrichment")
        return df_in

    entries = {
        k: v
        for k, v in frontage_settings.items()
        if isinstance(v, dict) and v.get("enabled", True)
    }

    df = df_in
    for i, (feature, config) in enumerate(entries.items()):
        progress.report(
            "frontage",
            message=f"{feature.replace('_', ' ').capitalize()} ({i + 1} of {len(entries)})",
            sub=i / max(1, len(entries)),
        )
        if verbose:
            print(f"Enriching with {feature} frontage...")

        stem = get_frontage_stem(feature, config)
        signature = {"config": config, "unit": get_short_distance_unit(settings)}
        is_osm = config.get("osm", False)
        shapes = None
        if not is_osm:
            # the user's own file can change under the same settings; OpenStreetMap
            # shapes are themselves cached by their settings, like the distances'
            shapes, config = _get_frontage_shapes(feature, config, dataframes, df)
            bounds = [round(float(b), 6) for b in shapes.total_bounds] if len(shapes) else []
            signature = {**signature, "shapes": len(shapes), "bounds": bounds}

        if use_cache:
            df_cached = get_cached_df(df, f"frontage/{stem}", "key", signature)
            if df_cached is not None:
                if verbose:
                    print("--> found cached data")
                df = df_cached
                continue

        if is_osm:
            shapes, config = _get_frontage_shapes(feature, config, dataframes, df)
            if shapes is None:
                continue

        df_new = enrich_df_frontage(df, shapes, feature, settings, config, verbose)
        if use_cache:
            write_cached_df(df, df_new, f"frontage/{stem}", "key", signature)
        df = df_new

    return df


def _get_frontage_shapes(
    feature: str,
    config: dict,
    dataframes: dict[str, pd.DataFrame],
    df: gpd.GeoDataFrame,
) -> tuple[gpd.GeoDataFrame | None, dict]:
    """Get the shapes for one frontage entry: the user's own file, or OpenStreetMap.

    Returns the shapes and the entry's settings, completed with whatever the shapes'
    origin implies. The shapes are None if OpenStreetMap had nothing to give.
    """
    source = config.get("source")
    if config.get("osm", False):
        if source:
            raise ValueError(
                f'Frontage entry "{feature}" has both "osm" and "source": pick one.'
            )
        return _get_frontage_shapes_osm(feature, config, df)
    if not source:
        raise ValueError(
            f'Frontage entry "{feature}" must have either an "osm" or a "source" field.'
        )
    shapes = dataframes.get(source)
    if shapes is None:
        raise ValueError(
            f'Frontage entry "{feature}": could not find a dataframe with id "{source}". '
            f"It must be loaded under data.load.{source}."
        )
    if not isinstance(shapes, gpd.GeoDataFrame) or shapes.geometry.name not in shapes:
        raise ValueError(
            f'Frontage entry "{feature}": dataframe "{source}" has no geometry.'
        )
    if shapes.crs is None:
        raise ValueError(
            f'Frontage entry "{feature}": dataframe "{source}" has no CRS.'
        )
    return shapes, config


def _get_frontage_shapes_osm(
    feature: str, config: dict, df: gpd.GeoDataFrame
) -> tuple[gpd.GeoDataFrame | None, dict]:
    """Fetch the shapes of a frontage entry from OpenStreetMap.

    The id "waterfront" is built in: coastline, inland water and bays, assembled into
    shapes typed ocean / bay / canal / river / lake. Any other id needs ``osm_tags``.
    """
    osm_service = init_service_openstreetmap()
    west, south, east, north = df.geometry.to_crs("EPSG:4326").total_bounds

    def fetch(thing: str, tags: dict, pad_m: float) -> gpd.GeoDataFrame:
        lat_pad = pad_m / 111_000
        lon_pad = pad_m / (111_000 * max(0.1, math.cos(math.radians((south + north) / 2))))
        bbox = (
            round(float(west - lon_pad), 5),
            round(float(south - lat_pad), 5),
            round(float(east + lon_pad), 5),
            round(float(north + lat_pad), 5),
        )
        # the whole request is the cache signature, so a different extent is a new fetch
        request = {"osm": True, "osm_tags": tags, "min_area": 0, "bbox": list(bbox)}
        return osm_service.get_features(thing, bbox, request, True)

    if feature != "waterfront":
        tags = config.get("osm_tags")
        if not tags:
            raise ValueError(
                f'Frontage entry "{feature}" is from OpenStreetMap but is not a built-in '
                f'feature ("waterfront"), so it needs "osm_tags" saying what to fetch.'
            )
        shapes = fetch(f"frontage_{feature}", tags, 100.0)
        if len(shapes) == 0:
            warnings.warn(f"OpenStreetMap returned no {feature} shapes; skipping its frontage.")
            return None, config
        config = {**config}
        if "name" in shapes.columns:
            config.setdefault("name_field", "name")
        return shapes, config

    params = {k: config[k] for k in _WATERFRONT_PARAMS if k in config}
    # openness is judged by how far a ray travels before meeting land, so the coastline
    # has to reach that far beyond the parcels
    reach = params.get("ocean_min_fetch", 20_000.0)
    coastline = fetch("frontage_coastline", {"natural": ["coastline"]}, reach)
    water = fetch("frontage_water", {"natural": ["water"]}, 100.0)
    bays = fetch("frontage_bays", {"natural": ["bay", "strait"]}, reach)
    waterways = fetch(
        "frontage_waterways",
        {"waterway": ["canal", "ditch", "drain", "river", "stream", "tidal_channel"]},
        100.0,
    )
    shapes = build_waterfront_shapes(coastline, water, bays, waterways, **params)
    if len(shapes) == 0:
        warnings.warn("OpenStreetMap returned no water for this area; skipping waterfront frontage.")
        return None, config
    config = {
        **config,
        "type_field": "type",
        "name_field": "name",
        "review_field": "review",
        "types": WATERFRONT_TYPES,
        "line_sides_field": "sides",
        "ray_length_field": "ray_length",
        "share_field": "share",
    }
    return shapes, config


_STREETS_CACHE_PATH = "in/osm/streets.parquet"
_STREETS_SIG_PATH = "in/osm/streets.signature.json"
# Raise this when the street calculation changes, so that older caches are rebuilt.
# 2: two-way streets are counted once (before, their frontage was doubled), and streets
#    are split where their name or type changes.
# 3: divided roads are counted once, streets that change type along a parcel are counted
#    whole, curves are measured by length, road_face is right, and unclassified roads rank
#    above residential and service roads.
_STREETS_VERSION = 3


def _read_streets_signature() -> dict | None:
    """Read the sidecar signature for the cached streets file, if there is one."""
    if not os.path.exists(_STREETS_SIG_PATH):
        return None
    try:
        return json.loads(read_text(_STREETS_SIG_PATH))
    except (json.JSONDecodeError, OSError):
        return None


def _same_streets_signature(cached: dict, current: dict) -> bool:
    """Whether a cached streets file's signature is for these parcels and settings.

    The bounds may differ by a rounding error: reprojecting the same parcels on another computer can change their last
    digit, and a file made elsewhere (such as an example's) would be rebuilt for nothing.
    """
    def rest(s):
        return {k: v for k, v in s.items() if k != "bounds"}

    a, b = cached.get("bounds"), current["bounds"]
    return (
        rest(cached) == rest(current)
        and isinstance(a, dict)
        and a.keys() == b.keys()
        and all(abs(a[k] - b[k]) <= 1e-7 for k in b)  # about a centimeter, in degrees
    )


def _write_streets_signature(signature: dict) -> None:
    """Record what parcel set the cached streets file was built from."""
    try:
        with open(_STREETS_SIG_PATH, "w", encoding="utf-8") as f:
            json.dump(signature, f)
    except OSError as e:
        warnings.warn(f"Could not write {_STREETS_SIG_PATH}: {e}")


# Street stubs that hold text rather than numbers. The pivot in _enrich_df_streets
# emits slots 1..4 per parcel, so any parcel fronting fewer than four roads gets
# missing values in the higher slots.
_STREET_TEXT_STUBS = ["road_name", "road_type", "road_face"]


def _fill_street_text_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Give the textual street columns an explicit UNKNOWN for absent road slots.

    _finish_df_streets already fills the numeric stubs (frontage / depth /
    dist_to_road) with 0.0, but left the textual ones missing. These fields are not
    in the settings' categorical list, so the residual fill in cleaning never reaches
    them either, and a later blanket string cast renders them as the literal text
    "None" -- a junk category that then flows into models and reports.
    """
    for stub in _STREET_TEXT_STUBS:
        for i in range(1, 5):
            for col in (f"{stub}_{i}", f"osm_{stub}_{i}"):
                if col in df.columns:
                    filled = df[col].astype("object")
                    # catch both real nulls and any that were already stringified
                    filled = filled.mask(filled.isin(["None", "nan", "NaN", "<NA>"]))
                    df[col] = filled.fillna("UNKNOWN").astype("str")
    return df


def _same_street_first(hits: pd.DataFrame, lines: np.ndarray, names: list) -> np.ndarray:
    """Whether each ray crosses its own street again on the way to the parcel it hits.

    ``hits`` has each ray's geometry, road_idx and distance to the parcel. ``lines`` and
    ``names`` are the streets by road_idx. One with no name (None) is only compared with itself.
    """
    out = np.zeros(len(hits), dtype=bool)
    idx = hits["road_idx"].to_numpy().astype(int)
    distance = hits["distance"].to_numpy()
    ends = shapely.get_coordinates(hits.geometry.values).reshape(-1, 2, 2)
    start, step = ends[:, 0], ends[:, 1] - ends[:, 0]
    step = step / np.hypot(step[:, 0], step[:, 1])[:, None]
    # from a meter out, so that a ray doesn't meet the line it starts on
    far = np.flatnonzero(distance > 1.0)
    paths = shapely.linestrings(
        np.stack([start[far] + step[far], start[far] + step[far] * distance[far, None]], axis=1)
    )
    ray, line = STRtree(lines).query(paths, predicate="intersects")
    codes = pd.factorize(pd.Series(names, dtype="object"))[0]  # -1 for None
    mine = idx[far[ray]]
    same = (mine == line) | ((codes[mine] == codes[line]) & (codes[mine] >= 0))
    out[far[ray[same]]] = True
    return out


def _enrich_df_streets(
    df_in: gpd.GeoDataFrame,
    settings: dict,
    spacing: float = 1.0,  # in meters
    max_ray_length: float = 25.0,  # meters to shoot rays
    network_buffer: float = 500.0,  # buffer for street network
    verbose: bool = False,
) -> gpd.GeoDataFrame:

    bounds = df_in.total_bounds

    signature = {
        "version": _STREETS_VERSION,
        "units": get_short_distance_unit(settings),
        "spacing": spacing,
        "max_ray_length": max_ray_length,
        "network_buffer": network_buffer,
        "rows": len(df_in),
        "bounds": {
            "minx": bounds[0],
            "miny": bounds[1],
            "maxx": bounds[2],
            "maxy": bounds[3],
        },
    }

    # The signature above is only worth computing if we actually check it: a cached
    # streets file built from a different parcel set (different row count or extent)
    # must not be merged in as if it matched.
    if os.path.exists(_STREETS_CACHE_PATH):
        cached_sig = _read_streets_signature()
        if cached_sig is not None and not _same_streets_signature(cached_sig, signature):
            if verbose:
                print(
                    f"--> {_STREETS_CACHE_PATH} does not match the current parcel set "
                    f"(signature mismatch); rebuilding streets."
                )
        else:
            df_streets = pd.read_parquet(_STREETS_CACHE_PATH)
            if "key" in df_streets:
                if cached_sig is None:
                    warnings.warn(
                        f"{_STREETS_CACHE_PATH} has no accompanying "
                        f"{_STREETS_SIG_PATH}, so it cannot be validated against the "
                        f"current parcel set. Using it as-is. Delete it to force a "
                        f"rebuild with a signature."
                    )
                df_out = df_in.copy()
                df_out = df_out.merge(df_streets, on="key", how="left")
                # Also normalise here, so caches written before this fix (and parcels
                # the cache has no row for) do not carry missing values forward.
                df_out = _fill_street_text_columns(df_out)
                if verbose:
                    print(
                        f"--> found streets in {_STREETS_CACHE_PATH}, loading from disk!"
                    )
                return df_out
    # ---- setup parcels ----

    t = TimingData()

    t.start("all")

    t.start("setup")

    df = df_in[["key", "geometry", "latitude", "longitude"]].copy()

    # drop invalid
    df = df[df.geometry.notna() & df.geometry.area.gt(0)]
    # project to equal-distance CRS
    crs_eq = get_crs(df, "conformal")
    df = df.to_crs(crs_eq)

    t.stop("setup")
    log_mem("setup")

    if verbose:
        print(f"T setup = {t.get('setup'):.0f}s")

    t.start("prepare")

    minx = df["longitude"].min()
    miny = df["latitude"].min()
    maxx = df["longitude"].max()
    maxy = df["latitude"].max()

    lat_buf = network_buffer / 111000
    lon_buf = network_buffer / (111000 * math.cos(math.radians((miny + maxy) / 2)))

    # DEBUG
    # lat_buf = 0
    # lon_buf = 0
    # pad_size = 0.25
    # size_x = maxx - minx
    # size_y = maxy - miny
    # minx += size_x * (pad_size)
    # miny += size_y * (pad_size)
    # maxx -= size_x * (pad_size)
    # maxy -= size_y * (pad_size)
    # DEBUG

    north, south = maxy + lat_buf, miny - lat_buf
    east, west = maxx + lon_buf, minx - lon_buf

    df = (
        df.loc[
            df["latitude"].ge(south)
            & df["latitude"].le(north)
            & df["longitude"].ge(west)
            & df["longitude"].le(east)
        ]
        .drop(columns=["latitude", "longitude"])
        .copy()
    )

    wanted = [
        "motorway",
        "trunk",
        "primary",
        "secondary",
        "tertiary",
        "residential",
        "service",
        "unclassified",
    ]
    highway_regex = "|".join(wanted)
    custom_filter = f'["highway"~"{highway_regex}"]'
    t.stop("prepare")
    log_mem("prepare")
    if verbose:
        print(f"T prepare = {t.get('prepare'):.0f}s")

    if verbose:
        print(f"Loading network within ({south},{west}) -> ({north},{east})")

    ox.settings.use_cache = True
    t.start("load street")
    G = osm_download_with_retries(
        lambda: ox.graph_from_bbox(
            bbox=(west, south, east, north), network_type="all", custom_filter=custom_filter, simplify=False
        ),
        "streets",
    )
    # Join the pieces of each street between intersections, but never across a change of
    # name or type. OSMnx would give the joined piece every name and type in no fixed
    # order, so all of it went to one of them, and not the same one on every run.
    G = ox.simplify_graph(G, edge_attrs_differ=["name", "highway"])
    t.stop("load street")
    log_mem("load street")
    if verbose:
        print(f"T load street = {t.get('load street'):.0f}s")

    t.start("edges")
    # A two-way street is in the graph once per direction, over the same ground. Keep
    # each stretch once, or its rays, and so its frontage, are counted twice.
    G = ox.convert.to_undirected(G)
    edges = ox.graph_to_gdfs(G, nodes=False, edges=True)[
        ["geometry", "name", "highway", "osmid"]
    ]
    G = None

    edges = (
        edges.explode(index_parts=False)
        .dropna(subset=["geometry"])
        .to_crs(crs_eq)
        .reset_index(drop=True)
    )

    # unwrap lists to single values to avoid ArrowTypeError
    edges["road_name"] = edges["name"].apply(
        lambda v: v[0] if isinstance(v, (list, tuple)) else v
    )
    edges["road_type"] = edges["highway"].apply(
        lambda v: v[0] if isinstance(v, (list, tuple)) else v
    )
    edges["road_idx"] = edges.index
    t.stop("edges")
    log_mem("edges")
    if verbose:
        print(f"T edges = {t.get('edges'):.0f}s")

    # what makes two edges the same street, for _same_street_first
    street_ids = edges["road_name"].where(edges["road_name"].notna(), None).tolist()
    street_lines = edges.geometry.values

    # fill missing road names with the OSM id field:
    edges["road_name"] = edges["road_name"].fillna(edges["osmid"])

    # flatten lists
    edges["road_name"] = edges["road_name"].apply(
        lambda v: v if isinstance(v, str) else str(v)
    )

    # ---- helper for single-edge rays ----
    def _rays_from_edge(geom, rid, rname, rtype, spacing=spacing, max_ray_length=max_ray_length):

        # A ray from the middle of each piece, up to `spacing` metres long. The ray stands
        # for the length of its piece: on a curve, pieces are shorter than `spacing`.
        dens = shapely.segmentize(geom, spacing)
        coords = list(dens.coords)

        _out = []
        for (x0, y0), (x1, y1) in zip(coords[:-1], coords[1:]):
            dx, dy = x1 - x0, y1 - y0
            norm = math.hypot(dx, dy)
            if norm == 0:
                continue
            _ox, _oy = (x0 + x1) / 2, (y0 + y1) / 2
            nx, ny = -dy / norm, dx / norm  # unit-normal

            for sign in (+1, -1):
                ex = _ox + sign * nx * max_ray_length
                ey = _oy + sign * ny * max_ray_length
                _out.append(
                    {
                        "road_idx": rid,
                        "road_name": rname,
                        "road_type": rtype,
                        "length": norm,
                        "geometry": LineString([(_ox, _oy), (ex, ey)]),
                        "angle": math.atan2(ey - _oy, ex - _ox),
                    }
                )
        return _out

    # ---- parallel ray generation ----
    args = list(zip(edges.geometry, edges.road_idx, edges.road_name, edges.road_type))
    edges = None

    t.start("rays_parallel")
    n_jobs = 8
    if verbose:
        print(f"Generating rays for {len(args)} edges with {n_jobs} jobs...")
    results = Parallel(n_jobs=n_jobs, backend="loky", verbose=10 if verbose else 0)(
        delayed(_rays_from_edge)(*a) for a in args
    )

    # flatten & continue exactly as before
    rays = [r for sub in results for r in sub]
    args = None

    rays_gdf = gpd.GeoDataFrame(rays, geometry="geometry", crs=crs_eq)
    rays = None

    rays_gdf = rays_gdf.drop(columns=["origin"], errors="ignore")
    rays_gdf["road_name"] = rays_gdf["road_name"].astype(str)
    rays_gdf["road_type"] = rays_gdf["road_type"].astype(str)

    # Create out/temp directory if it doesn't exist
    os.makedirs("out/temp", exist_ok=True)

    # DEBUG
    # rays_gdf.to_parquet(f"out/temp/rays.parquet", index=False)

    t.stop("rays_parallel")
    log_mem("rays_parallel")

    gc.collect()

    if verbose:
        print(f"--> T rays_parallel = {t.get('rays_parallel'):.0f}s")

    # ---- block by first parcel ----
    t.start("block")
    # spatial join rays -> parcels
    gdf = df[["key", "geometry"]].rename(columns={"geometry": "parcel_geom"})
    gdf = gpd.GeoDataFrame(gdf, geometry="parcel_geom", crs=crs_eq)

    # DEBUG
    # gdf.to_file(f"out/temp/gdf.gpkg", driver="GPKG")

    # Build spatial index on the rays
    tree = STRtree(list(rays_gdf.geometry.values))

    # now use `query` on the array of geometries
    # returns a 2×N array: [ray_idx_array, parcel_idx_array]
    pairs = tree.query(
        gdf.geometry.values, predicate="intersects"  # array of parcel_geom
    )
    tree = None
    gc.collect()

    parcel_idxs = pairs[0]  # indices into gdf
    ray_idxs = pairs[1]  # indices into rays_gdf
    pairs = None
    gc.collect()

    # 3) Select only those matching rows, preserving order
    parcels_sel = gdf.iloc[parcel_idxs].reset_index(drop=True)
    rays_sel = rays_gdf.iloc[ray_idxs].reset_index(drop=False)
    rays_sel = rays_sel.rename(columns={"index": "ray_id"})
    rays_gdf = None
    gc.collect()

    # 4) Combine into ray_par DataFrame
    ray_par = rays_sel.copy()
    ray_par["key"] = parcels_sel["key"]
    ray_par["parcel_geom"] = parcels_sel["parcel_geom"]
    parcel_sel = None
    rays_sel = None
    gc.collect()

    # drop self if occurs
    ray_par = ray_par[ray_par.road_idx.notna()]
    gc.collect()
    t.stop("block")

    log_mem("block")
    if verbose:
        print(f"T block = {t.get('block'):.0f}s")

    if ray_par.empty:
        print("No parcel is close enough to a street to front on it, so all street frontage is 0.")
        return _finish_df_streets(df_in.copy(), settings)

    t.start("dist")

    t.start("dist_0")
    # grab the raw Shapely geometries as simple arrays
    rays = ray_par.geometry.values
    parcels = ray_par.parcel_geom.values
    n = len(ray_par)

    t.stop("dist_0")
    log_mem("dist_0")
    if verbose:
        print(f"T dist_0 = {t.get('dist_0'):.0f}s")

    t.start("origins setup")
    # flat list of all coordinates (shape (total_pts, 2))
    coords = shapely.get_coordinates(rays)
    # get # of points in each LineString (shape (n_rays,))
    counts = shapely.get_num_coordinates(rays)
    # compute index of *first* point in each geometry
    offsets = np.empty_like(counts)
    offsets[0] = 0
    offsets[1:] = np.cumsum(counts)[:-1]
    # index directly into coords to get the origins array (shape (n_rays, 2))
    origins_all = coords[offsets]
    coords = None
    offsets = None
    gc.collect()
    t.stop("origins setup")

    log_mem("origins setup")
    if verbose:
        print(f"T origins setup = {t.get('origins setup'):.0f}s")

    t.start("intersect")

    chunk_size = 100_000
    segs_list = []
    i = 0

    for start in range(0, len(rays), chunk_size):
        end = start + chunk_size
        if verbose:
            perc = start / len(rays)
            print(f"--> {perc:5.2%}: chunk from {start} to {end}")

        segs_chunk = shapely.intersection(rays[start:end], parcels[start:end])

        segs_list.append(segs_chunk)
        segs_chunk = None

    rays = None
    parcels = None

    i += 1
    segs = np.concatenate(segs_list)
    segs_list = None
    gc.collect()
    t.stop("intersect")
    log_mem("intersect")
    if verbose:
        print(f"T intersect = {t.get('intersect'):.0f}s")

    t.start("coords_counts")
    coords = shapely.get_coordinates(segs)
    counts = shapely.get_num_coordinates(segs)
    offsets = np.empty_like(counts)
    offsets[0] = 0
    offsets[1:] = np.cumsum(counts)[:-1]
    t.stop("coords_counts")
    log_mem("coords_counts")
    if verbose:
        print(f"T coords_counts = {t.get('coords_counts'):.0f}s")

    t.start("entries")
    entries = coords[offsets]
    coors = None
    counts = None
    offsets = None
    t.stop("entries")
    log_mem("entries")
    if verbose:
        print(f"T entries = {t.get('entries'):.0f}s")

    t.start("distances")
    diffs = entries - origins_all
    distances = np.hypot(diffs[:, 0], diffs[:, 1])
    t.stop("distances")
    log_mem("distances")

    # stick it back on your GeoDataFrame
    ray_par["distance"] = distances
    diffs = None
    origins_all = None
    distances = None

    # keep only the closest-hit per ray
    first_hits = ray_par.loc[ray_par.groupby("ray_id")["distance"].idxmin()].copy()

    # A divided road is two lines. A ray that crosses the other one before it gets to the
    # parcel is dropped, or the parcel would be counted from both.
    first_hits = first_hits[~_same_street_first(first_hits, street_lines, street_ids)]

    # now 'first_hits' has at most one row per ray (the nearest parcel)
    first_hits = first_hits.drop(columns=["ray_id"])

    ray_par = first_hits
    first_hits = None
    gc.collect()

    t.stop("dist")
    log_mem("dist")

    if verbose:
        print(f"T dist = {t.get('dist'):.0f}s")

    # Fill road name with road_idx if none
    ray_par["road_name"] = ray_par["road_name"].fillna(
        f"Unknown Road, ID: " + ray_par["road_idx"].astype(str)
    )

    # ---- aggregate frontages ----
    t.start("agg")
    # Average directions as vectors: the average of just under and just over 180 degrees is
    # 180, not 0.
    ray_par["x"] = np.cos(ray_par["angle"]) * ray_par["length"]
    ray_par["y"] = np.sin(ray_par["angle"]) * ray_par["length"]
    agg = (
        ray_par.groupby(["key", "road_name", "road_type"])
        .agg(
            frontage=("length", "sum"),
            min_distance=("distance", "min"),
            x=("x", "sum"),
            y=("y", "sum"),
        )
        .reset_index()
    )
    ray_par = None

    t.stop("agg")
    log_mem("agg")
    if verbose:
        print(f"T agg = {t.get('agg'):.0f}s")

    # ---- rank, dedupe, slot & pivot up to 4 frontages ----
    t.start("pivot")

    # 1) assign type_rank once. In OpenStreetMap, "unclassified" is a minor public road,
    # just below tertiary, not one whose type is unknown. "service" includes alleys,
    # driveways and parking aisles.
    priority = {
        "motorway": 0,
        "trunk": 1,
        "primary": 2,
        "secondary": 3,
        "tertiary": 4,
        "unclassified": 5,
        "residential": 6,
        "service": 7,
    }
    agg["type_rank"] = agg["road_type"].map(priority).fillna(99).astype(int)

    # 2) one row per (key, road_name). A street can change type along a parcel: it gets the
    # highest type, and the frontage of all of it.
    agg = agg.sort_values(["key", "road_name", "type_rank"])
    agg = agg.groupby(["key", "road_name"], as_index=False).agg(
        road_type=("road_type", "first"),
        type_rank=("type_rank", "first"),
        frontage=("frontage", "sum"),
        min_distance=("min_distance", "min"),
        x=("x", "sum"),
        y=("y", "sum"),
    )
    agg["mean_angle"] = np.arctan2(agg.pop("y"), agg.pop("x"))

    # approximate depth via area/frontage
    areas = df[["key"]].copy()
    areas["area"] = df.geometry.area
    agg = agg.merge(areas, on="key", how="left")
    areas = None

    agg["depth"] = agg["area"] / agg["frontage"]

    # per key, aggregate the min distance and the max frontage:
    agg2 = (
        agg.groupby("key")
        .agg(
            hits=("min_distance", "count"),
            max_distance=("min_distance", "max"),
            med_frontage=("frontage", "median"),
        )
        .reset_index()
    )

    agg = agg.merge(agg2, on="key", how="left")
    agg2 = None

    ######## Remove spurious hits: #######
    # Heuristic:
    # - For any parcel with more than two street hits
    # - If this hit's distance is the maximum distance of all hits, and is more than 10 meters away
    # - If this hit's frontage is less than half the median frontage of all hits
    agg["spurious"] = False

    agg.loc[
        agg["hits"].gt(2)
        & agg["max_distance"].gt(10)
        & abs(agg["min_distance"] - agg["max_distance"]).lt(1e-6)
        & agg["frontage"].lt(agg["med_frontage"] / 2),
        "spurious",
    ] = True

    # drop spurious hits:
    agg = agg[agg["spurious"].eq(False)]

    agg = agg.drop(columns=["hits", "max_distance", "med_frontage"], errors="ignore")

    ######

    distance_score = 1.0 - (agg["min_distance"] / max_ray_length)
    agg["sort_score"] = agg["frontage"] * distance_score

    # 3) now sort by overall priority & distance, assign slots, cap at 4
    agg = agg.sort_values(
        ["key", "type_rank", "sort_score", "frontage", "min_distance"],
        ascending=[True, True, False, False, True],
    )
    agg["slot"] = agg.groupby("key").cumcount() + 1
    agg = agg[agg["slot"] <= 4]

    agg = agg.rename(
        columns={"mean_angle": "road_angle", "min_distance": "dist_to_road"}
    )

    # The way the parcel faces: back along the ray, toward the road. Angles run
    # counterclockwise from east, and each direction is centered on its own.
    directions = ["W", "SW", "S", "SE", "E", "NE", "N", "NW"]

    agg["road_face"] = agg["road_angle"].apply(
        lambda x: directions[round(x / (2 * math.pi) * 8) % 8]
    )

    # 4) pivot into the _1 … _4 columns
    final = agg.pivot(
        index="key",
        columns="slot",
        values=[
            "road_name",
            "frontage",
            "road_type",
            "road_angle",
            "road_face",
            "depth",
            "dist_to_road",
        ],
    )
    agg = None

    # 5) flatten the MultiIndex and drop any all‑null columns
    final.columns = [f"{field}_{i}" for field, i in final.columns]
    final = final.reset_index().dropna(axis=1, how="all")

    t.stop("pivot")
    log_mem("pivot")
    if verbose:
        print(f"T pivot = {t.get('pivot'):.0f}s")

    # ---- merge back and add directions ----
    t.start("merge")
    out = df_in.merge(final, on="key", how="left")
    # compute compass dir for each angle if needed...

    t.stop("merge")
    log_mem("merge")
    if verbose:
        print(f"T merge = {t.get('merge'):.0f}s")

    t.stop("all")
    log_mem("all")

    if verbose:
        print("***ALL TIMING***")
        print(t.print())
        print("****************")

    df_out = gpd.GeoDataFrame(out, geometry="geometry", crs=df_in.crs)
    df_out = _finish_df_streets(df_out, settings)

    # Eliminate a bunch of things I'm not using anymore:
    agg = None
    final = None
    out = None

    net_columns = [col for col in df_out if col not in df_in.columns]
    df_net_streets = df_out[["key"] + net_columns]

    os.makedirs("in/osm", exist_ok=True)

    df_net_streets.to_parquet(_STREETS_CACHE_PATH)
    # Record the parcel set this was built from so the read path can validate it
    _write_streets_signature(signature)

    return df_out


def _finish_df_streets(df: gpd.GeoDataFrame, settings: dict) -> gpd.GeoDataFrame:
    units = get_short_distance_unit(settings)

    if units == "ft":
        conversion_mult = 3.28084
        suffix = "_ft"
    else:
        conversion_mult = 1.0
        suffix = "_m"

    stubs = ["frontage", "depth", "dist_to_road"]

    # There is a slot only if some parcel has that many streets. Add the others, empty,
    # so that a small area has the same columns as a large one.
    for i in range(1, 5):
        for stub in [*stubs, "road_angle"]:
            if f"{stub}_{i}" not in df:
                df[f"{stub}_{i}"] = np.nan
            # the pivot that made these columns held text too, so it left the numbers as objects
            df[f"{stub}_{i}"] = pd.to_numeric(df[f"{stub}_{i}"])
        for stub in _STREET_TEXT_STUBS:
            if f"{stub}_{i}" not in df:
                df[f"{stub}_{i}"] = None

    for stub in stubs:
        for i in range(1, 5):
            col = f"{stub}_{i}"
            df[col] = df[col].fillna(0.0) * conversion_mult
            df.rename(columns={col: f"{stub}{suffix}_{i}"}, inplace=True)
            print(f"renaming FROM: ({col}) TO: ({stub}{suffix}_{i})")

    df[f"osm_total_frontage{suffix}"] = (
        df[f"frontage{suffix}_1"].fillna(0.0)
        + df[f"frontage{suffix}_2"].fillna(0.0)
        + df[f"frontage{suffix}_3"].fillna(0.0)
        + df[f"frontage{suffix}_4"].fillna(0.0)
    )

    for road_type in [
        "motorway",
        "trunk",
        "primary",
        "secondary",
        "tertiary",
        "residential",
        "service",
        "unclassified",
    ]:
        df[f"osm_frontage_{road_type}{suffix}"] = 0.0
        for i in range(1, 5):
            df[f"osm_frontage_{road_type}{suffix}"] += df[
                f"frontage{suffix}_{i}"
            ].where(df[f"road_type_{i}"] == road_type, 0.0)

    stubs_to_prefix = [
        "frontage",
        "road_name",
        "road_type",
        "road_face",
        "depth",
        "dist_to_road",
        "road_angle",
    ]

    renames = {}
    for stub in stubs_to_prefix:
        for i in range(1, 5):
            renames[f"{stub}_{i}"] = f"osm_{stub}_{i}"

    df = df.rename(columns=renames)

    # The numeric stubs above were filled with 0.0; give the textual ones the same
    # treatment so absent road slots carry UNKNOWN rather than a missing value.
    df = _fill_street_text_columns(df)

    return df


def _identify_parcels_with_holes(
    df: gpd.GeoDataFrame,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """
    Identify parcels with holes (interior rings) in their geometries.

    Parameters
    ----------
    df : geopandas.GeoDataFrame
        GeoDataFrame with parcel geometries.

    Returns
    -------
    tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]
        GeoDataFrame with parcels containing interior rings.
    """

    # Identify parcels with holes
    def has_holes(geom):
        if geom.is_valid:
            if geom.geom_type == "Polygon":
                return len(geom.interiors) > 0
            elif geom.geom_type == "MultiPolygon":
                return any(len(p.interiors) > 0 for p in geom.geoms)
        return False

    parcels_with_holes = df[df.geometry.apply(has_holes)]
    # Remove duplicates:
    parcels_with_holes = parcels_with_holes.drop_duplicates(subset="key")
    return parcels_with_holes


def _enrich_sale_age_days(df: pd.DataFrame, settings: dict) -> pd.DataFrame:
    """Enrich the DataFrame with a 'sale_age_days' column indicating the age in days since
    sale.
    """
    val_date = get_valuation_date(settings)
    # create a new field with dtype Int64
    df["sale_age_days"] = None
    df["sale_age_days"] = df["sale_age_days"].astype("Int64")
    sale_date_as_datetime = pd.to_datetime(
        df["sale_date"], format="%Y-%m-%d", errors="coerce"
    )
    
    if "assr_date" in df:
        df["assr_date_age_days"] = None
        df["assr_date_age_days"] = df["assr_date_age_days"].astype("Int64")
        sale_date_as_datetime = pd.to_datetime(
            df["sale_date"], format="%Y-%m-%d", errors="coerce"
        )
    
    # In seconds: in nanoseconds, the default, an age over 292 years overflows, and one sale
    # dated in the 1700s stopped the run.
    df.loc[~sale_date_as_datetime.isna(), "sale_age_days"] = (
        pd.Timestamp(val_date).as_unit("s") - sale_date_as_datetime.dt.as_unit("s")
    ).dt.days
    return df


def _enrich_year_built(df: pd.DataFrame, settings: dict, is_sales: bool = False):
    """Enrich the DataFrame with building age information based on year built."""
    val_date = get_valuation_date(settings)
    for prefix in ["bldg", "bldg_effective"]:
        col = f"{prefix}_year_built"
        if col in df:
            new_col = f"{prefix}_age_years"
            df = _do_enrich_year_built(df, col, new_col, val_date, is_sales)
    return df


def _do_enrich_year_built(
    df: pd.DataFrame, col: str, new_col: str, val_date: datetime, is_sales: bool = False
) -> pd.DataFrame:
    """Calculate building age and add it as a new column."""
    if not is_sales:
        val_year = val_date.year
        df[new_col] = val_year - df[col]

        # Avoid 2000+ year old buildings whose year built is 0
        df.loc[df[col].isna() | df[col].le(0), new_col] = 0
    else:
        df.loc[df["sale_year"].notna(), new_col] = df["sale_year"] - df[col]

        # Guard the year-built side too, exactly as the non-sales branch does: a
        # year_built of 0 (a common assessor placeholder) against a valid sale year
        # otherwise yields a ~2000-year-old building. A *missing* year built (or sale
        # year) stays blank instead, so hydration can fill the age from the universe:
        # a 0 there would read as a brand-new building and block that fill.
        df.loc[
            df["sale_year"].le(0) | df[col].le(0),
            new_col,
        ] = 0
    return df


def _enrich_time_field(
    df: pd.DataFrame,
    prefix: str,
    add_year_month: bool = True,
    add_year_quarter: bool = True,
) -> pd.DataFrame:
    """Enrich a DataFrame with time-related fields based on a prefix."""
    if f"{prefix}_date" not in df:
        # Check if we have _year, _month, and _day:
        if f"{prefix}_year" in df and f"{prefix}_month" in df and f"{prefix}_day" in df:
            date_str_series = (
                df[f"{prefix}_year"].astype(str).str.pad(4, fillchar="0")
                + "-"
                + df[f"{prefix}_month"].astype(str).str.pad(2, fillchar="0")
                + "-"
                + df[f"{prefix}_day"].astype(str).str.pad(2, fillchar="0")
            )
            df[f"{prefix}_date"] = pd.to_datetime(
                date_str_series, format="%Y-%m-%d", errors="coerce"
            )
        else:
            raise ValueError(
                f"The dataframe does not contain a '{prefix}_date' column."
            )
    df[f"{prefix}_date"] = pd.to_datetime(
        df[f"{prefix}_date"], format="%Y-%m-%d", errors="coerce"
    )
    df[f"{prefix}_year"] = df[f"{prefix}_date"].dt.year
    df[f"{prefix}_month"] = df[f"{prefix}_date"].dt.month
    df[f"{prefix}_day"] = df[f"{prefix}_date"].dt.day
    df[f"{prefix}_quarter"] = df[f"{prefix}_date"].dt.quarter
    if add_year_month:
        df[f"{prefix}_year_month"] = (
            df[f"{prefix}_date"].dt.to_period("M").astype("str")
        )
    if add_year_quarter:
        df[f"{prefix}_year_quarter"] = (
            df[f"{prefix}_date"].dt.to_period("Q").astype("str")
        )
    checks = ["_year", "_month", "_day", "_year_month", "_year_quarter"]
    for check in checks:
        if f"{prefix}{check}" in df:
            if f"{prefix}_date" in df:
                if check in ["_year", "_month", "_day"]:
                    date_value = None
                    if check == "_year":
                        date_value = df[f"{prefix}_date"].dt.year.astype("Int64")
                    elif check == "_month":
                        date_value = df[f"{prefix}_date"].dt.month.astype("Int64")
                    elif check == "_day":
                        date_value = df[f"{prefix}_date"].dt.day.astype("Int64")
                    if not df[f"{prefix}{check}"].astype("Int64").equals(date_value):
                        n_diff = (
                            df[f"{prefix}{check}"].astype("Int64").ne(date_value).sum()
                        )
                        if n_diff > 0:
                            raise ValueError(
                                f"Derived field '{prefix}{check}' does not match the date field '{prefix}_date' in {n_diff} rows."
                            )
                elif check in ["_year_month", "_year_quarter"]:
                    date_value = None
                    if check == "_year_month":
                        date_value = (
                            df[f"{prefix}_date"].dt.to_period("M").astype("str")
                        )
                    elif check == "_year_quarter":
                        date_value = (
                            df[f"{prefix}_date"].dt.to_period("Q").astype("str")
                        )
                    if not df[f"{prefix}{check}"].equals(date_value):
                        n_diff = df[f"{prefix}{check}"].ne(date_value).sum()
                        raise ValueError(
                            f"Derived field '{prefix}{check}' does not match the date field '{prefix}_date' in {n_diff} rows."
                        )
    return df


def _boolify_series(series: pd.Series, na_handling: str = None):
    """Convert a series with potential string representations of booleans into actual
    booleans.
    """
    # Convert to string and clean if needed
    if series.dtype in ["object", "string", "str"]:
        series = series.astype(str).str.lower().str.strip()
        series = series.replace(["true", "t", "1", "y", "yes"], 1)
        series = series.replace(["false", "f", "0", "n", "no"], 0)
        # Convert common string representations of missing values to NaN
        # "<na>" and "" are how missing text values read after astype(str) (pandas'
        # string dtype and CSV blanks); without them a blank became True.
        none_patterns = ["none", "nan", "null", "na", "n/a", "-", "unknown", "<na>", ""]
        series = series.replace(none_patterns, pd.NA)

    # Handle NA values before boolean conversion
    if na_handling == "true":
        series = series.fillna(True)
    elif na_handling == "false":
        series = series.fillna(False)
    else:
        series = series.fillna(False)

    # Convert to non-nullable boolean
    series = series.astype(bool)
    return series


def _boolify_column_in_df(df: pd.DataFrame, field: str, na_handling: str = None):
    """Convert a specified column in a DataFrame to boolean."""
    series = df[field]

    # Determine NA handling based on settings
    if na_handling == "na_false":
        na_handling = "false"
    elif na_handling == "na_true":
        na_handling = "true"
    elif na_handling is None:
        # Only worth saying when something is missing: a field made by a calc (a rule, or "every sale is valid")
        # has no blanks for the choice to apply to.
        if series.isna().any():
            warnings.warn(
                f"No NA handling specified for boolean field '{field}'. Defaulting to 'na_false'."
            )
        na_handling = "false"
    else:
        raise ValueError(
            f"Invalid na_handling value: {na_handling}. Expected 'na_true', 'na_false', or None."
        )

    series = _boolify_series(series, na_handling)
    df[field] = series
    return df


def _enrich_universe_spatial_lag(
    df_univ_in: pd.DataFrame,
    df_test: pd.DataFrame,
    model_group : str,
    sample_from_mgs : list[str],
    settings: dict
) -> pd.DataFrame:
    
    unit = area_unit(settings)
    df = df_univ_in.copy()

    s_sl = settings.get("data", {}).get("process", {}).get("enrich", {}).get("spatial_lag", {})

    only, _ = spatial_lag_plan(s_sl)
    extra_fields = s_sl.get("fields", {})
    # With `only: true` the derived inputs are worked out only when asked for.
    if "floor_area_ratio" not in df and (not only or "floor_area_ratio" in extra_fields):
        df["floor_area_ratio"] = div_series_z_safe(
            df[f"bldg_area_finished_{unit}"], df[f"land_area_{unit}"]
        )
    if "bedroom_density" not in df and "bldg_rooms_bed" in df and (not only or "bedroom_density" in extra_fields):
        df["bedroom_density"] = div_series_z_safe(
            df["bldg_rooms_bed"], df[f"land_area_{unit}"]
        )
    
    # only include samples not in the test set
    df_train_univ = df[~df["key"].isin(df_test["key"].values)].copy()
    # only sample from model groups explicitly listed
    df_train_univ = df_train_univ[df_train_univ["model_group"].isin(sample_from_mgs)]

    # only write to records in the model group:
    df = df[df["model_group"].eq(model_group)]

    # FAR, bedroom density, and big five:
    value_fields = {
        "floor_area_ratio": 5,
        "bedroom_density": 5,
        "bldg_age_years": 5,
        "bldg_effective_age_years": 5,
        f"bldg_area_finished_{unit}": 5,
        f"land_area_{unit}": 5,
        "bldg_quality_num": 5,
        "bldg_condition_num": 5,
    }

    if only:
        # `only: true`: exactly the fields listed, none of the defaults above.
        value_fields = {}
    for key in extra_fields:
        value_fields[key] = extra_fields[key]
    missing = [key for key in extra_fields if key not in df]
    if missing:
        warnings.warn(
            f"data.process.enrich.spatial_lag.fields: {missing} not in the data for model group "
            f"'{model_group}'; no spatial lag for them."
        )


    # Build a cKDTree from df_sales coordinates

    # we TRAIN on these coordinates -- coordinates that are NOT in the test set
    coords_train = df_train_univ[["latitude", "longitude"]].values
    tree = cKDTree(coords_train)

    # we PREDICT on these coordinates -- all the coordinates in the universe
    coords_all = df[["latitude", "longitude"]].values

    for value_field in value_fields:
        if value_field not in df:
            continue

        # Choose the number of nearest neighbors to use
        k = value_fields[value_field]

        if len(df_train_univ) <= k:
            # Not enough sample parcels to find k neighbors. cKDTree pads the result
            # with index == len(coords_train), so `parcel_values[indices]` below would
            # raise IndexError. Mirror the sale-price lag's handling: warn and write
            # zeros rather than omitting the column, because a missing column becomes a
            # KeyError deep inside the model runner and takes down every other model
            # group with it. A small model group is a fact about the jurisdiction, not
            # a configuration error -- see advanced_settings.md 4.8, which documents
            # this lag as skipped rather than fatal.
            warnings.warn(
                f"Spatial lag for '{value_field}' in model group '{model_group}': only "
                f"{len(df_train_univ)} sample parcels (need > {k}); writing zeros."
            )
            df[f"spatial_lag_{value_field}"] = 0
            continue

        # Query the tree: for each parcel in df_universe, find the k nearest parcels
        # distances: shape (n_universe, k); indices: corresponding indices in df_sales
        distances, indices = tree.query(coords_all, k=k)

        # Ensure that distances and indices are 2D arrays (if k==1, reshape them)
        if k == 1:
            distances = distances[:, None]
            indices = indices[:, None]

        # For each universe parcel, compute sigma as the mean distance to its k neighbors.
        sigma = distances.mean(axis=1, keepdims=True)

        # Handle zeros in sigma
        sigma[sigma == 0] = np.finfo(float).eps  # Avoid division by zero

        # Compute Gaussian kernel weights for all neighbors
        weights = np.exp(-(distances**2) / (2 * sigma**2))

        # Normalize the weights so that they sum to 1 for each parcel
        weights_norm = weights / weights.sum(axis=1, keepdims=True)

        # Get the values corresponding to the neighbor indices
        parcel_values = df_train_univ[value_field].values
        neighbor_values = parcel_values[indices]  # shape (n_universe, k)

        # Compute the weighted average (spatial lag) for each parcel in the universe
        spatial_lag = (np.asarray(weights_norm) * np.asarray(neighbor_values)).sum(
            axis=1
        )

        # Add the spatial lag as a new column
        df[f"spatial_lag_{value_field}"] = spatial_lag

        median_value = df[value_field].median()
        df[f"spatial_lag_{value_field}"] = df[f"spatial_lag_{value_field}"].fillna(
            median_value
        )

    return df


def _enrich_df_basic(
    df_in: pd.DataFrame,
    s_enrich_this: dict,
    dataframes: dict[str, pd.DataFrame],
    settings: dict,
    is_sales: bool = False,
    verbose: bool = False,
) -> pd.DataFrame:
    """Perform basic enrichment on a DataFrame including reference table joins,
    calculations, year built enrichment, and vacant status enrichment.
    """
    df = df_in.copy()

    supkey = "sales" if is_sales else "universe"
    
    for word in ["ref_tables", "calc", "tweak", "drop_fields"]:
        val = s_enrich_this.get(word)
        if val is None:
            continue
        if not isinstance(val, dict) or ("universe" not in val and "sales" not in val):
            warnings.warn(
                f"Found `{word}` @ `data.process.enrich.{word}` but it lacks `universe` and/or `sales` sub-keys. "
                f"Restructure as `data.process.enrich.{word}.universe: [...]` or `data.process.enrich.{word}.sales: [...]`. "
                f"Nothing will happen otherwise."
            )

    s_ref = s_enrich_this.get("ref_tables", {}).get(supkey, [])
    s_calc = s_enrich_this.get("calc", {}).get(supkey, {})
    s_tweak = s_enrich_this.get("tweak", {}).get(supkey, {})
    s_drop = s_enrich_this.get("drop_fields", {}).get(supkey, [])

    # reference tables:
    df = _perform_ref_tables(df, s_ref, dataframes, verbose=verbose)

    # calculations:
    df = perform_calculations(df, s_calc)

    # tweaks:
    df = perform_tweaks(df, s_tweak)

    # drop scratch fields:
    df = _drop_fields(df, s_drop)

    # enrich year built:
    df = _enrich_year_built(df, settings, is_sales)

    return df


def _finesse_columns(
    df_in: pd.DataFrame | gpd.GeoDataFrame, suffix_left: str, suffix_right: str
):
    """Combine columns with matching base names but different suffixes into a single
    column.
    """
    df = df_in.copy()
    cols_to_finesse = []
    for col in df.columns.values:
        if col.endswith(suffix_left):
            base_col = col[: -len(suffix_left)]
            if base_col not in cols_to_finesse:
                cols_to_finesse.append(base_col)
    for col in cols_to_finesse:
        col_spatial = f"{col}{suffix_left}"
        col_data = f"{col}{suffix_right}"
        if col_spatial in df and col_data in df:
            df[col] = df[col_spatial].combine_first(df[col_data])
            df = df.drop(columns=[col_spatial, col_data], errors="ignore")
    return df


def _enrich_vacant(df_in: pd.DataFrame, settings: dict, label:str = "") -> pd.DataFrame:
    """Enrich the DataFrame by determining vacant properties based on finished building
    area.
    """

    df = df_in.copy()
    unit = area_unit(settings)

    if f"bldg_area_finished_{unit}" in df_in:
        df["is_vacant"] = False

        df.loc[pd.isna(df[f"bldg_area_finished_{unit}"]), f"bldg_area_finished_{unit}"] = 0
        df.loc[df[f"bldg_area_finished_{unit}"].eq(0), "is_vacant"] = True

        idx_vacant = df["is_vacant"].eq(True)

        # Remove building characteristics from anything that is vacant:
        df = _simulate_removed_buildings(df, settings, idx_vacant)

    else:
        warnings.warn(f"You do not have a 'bldg_area_finished_sqft' field for df \"{label}\" -- you really should!")
        df = df_in

    return df


def _enrich_df_spatial_joins(
    df_in: pd.DataFrame,
    s_enrich_this: dict,
    dataframes: dict[str, pd.DataFrame],
    settings: dict,
    verbose: bool = False,
) -> gpd.GeoDataFrame:
    """Perform basic geometric enrichment on a DataFrame by adding spatial features."""

    df = df_in.copy()
    s_geom = s_enrich_this.get("geometry", [])

    gdf: gpd.GeoDataFrame

    # geometry
    gdf = _perform_spatial_joins(s_geom, dataframes, verbose=verbose)
    gdf = gdf[gdf["key"].isin(df["key"].values)]
    gdf = gdf.drop_duplicates(subset="key", keep="first")

    # Merge everything together:
    try_keys = ["key", "key2", "key3"]
    success = False
    gdf_merged: gpd.GeoDataFrame | None = None
    for key in try_keys:
        if key in gdf and key in df:
            if verbose:
                print(f'Using "{key}" to merge shapefiles onto df')
            n_dupes_gdf = gdf.duplicated(subset=key).sum()
            n_dupes_df = df.duplicated(subset=key).sum()
            if n_dupes_gdf > 0 or n_dupes_df > 0:
                raise ValueError(
                    f'Found {n_dupes_gdf} duplicate keys for key "{key}" in the geo_parcels dataframe, and {n_dupes_df} duplicate keys in the base dataframe. Cannot perform spatial join. De-duplicate your dataframes and try again.'
                )
            gdf_merged = gdf.merge(
                df, on=key, how="left", suffixes=("_spatial", "_data")
            )
            gdf_merged = _finesse_columns(gdf_merged, "_spatial", "_data")
            success = True

            # count the number of times "key" appears in gdf_merged.columns:
            n_key = 0
            for col in gdf_merged:
                if col == "key":
                    n_key += 1

            if n_key > 1:
                print(
                    f'A Found {n_key} columns with "{key}" in the name. This may be a problem.'
                )
                print(f"Columns = {gdf_merged.columns}")

            break
    if not success:
        raise ValueError(
            f"Could not find a common key between geo_parcels and base dataframe. Tried keys: {try_keys}"
        )

    # drop null keys
    gdf_merged = gdf_merged[gdf_merged["key"].notna()]

    return gdf_merged


def _enrich_df_overture(
    gdf_in: gpd.GeoDataFrame,
    s_enrich_this: dict,
    dataframes: dict[str, pd.DataFrame],
    settings: dict,
    verbose: bool = False,
) -> gpd.GeoDataFrame:
    
    unit = area_unit(settings)
    
    gdf_out = get_cached_df(gdf_in, "geom/overture", "key", s_enrich_this)
    if gdf_out is not None:
        if verbose:
            print("--> found cached data...")
        return gdf_out

    gdf = gdf_in.copy()

    s_overture = s_enrich_this.get("overture", {})
    # Enrich with Overture building data if enabled
    if s_overture.get("enabled", False):

        if verbose:
            print("Enriching with Overture building data...")

        # Initialize Overture service with the correct settings path
        overture_settings = {
            "overture": s_overture  # Pass the overture settings directly
        }
        overture_service = init_service_overture(overture_settings)

        # Get bounding box from data
        bbox = gdf.to_crs("EPSG:4326").total_bounds

        # Fetch building data
        progress.report("footprints", message="Downloading buildings", sub=0.0, part="footprints")
        buildings = overture_service.get_buildings(
            bbox, use_cache=s_overture.get("cache", True), unit=unit, verbose=verbose
        )
        progress.report("footprints", message="Matching buildings to parcels", sub=0.8, part="footprints")

        if not buildings.empty:
            # Calculate building footprints
            sq_unit = area_unit(settings)
            s_footprint = s_overture.get("footprint", {})
            footprint_units = s_footprint.get("units", None)
            if footprint_units is None:
                warnings.warn(
                    f"`process.enrich.overture.footprint.units` not specified, defaulting to '{unit}'"
                )
                footprint_units = unit
            footprint_field = s_footprint.get("field", None)
            if footprint_field is None:
                warnings.warn(
                    f"`process.enrich.overture.footprint.field` not specified, defaulting to 'bldg_area_footprint_{footprint_units}'"
                )
                footprint_field = f"bldg_area_footprint_{footprint_units}"
            
            # Calculate building height
            len_unit = get_short_distance_unit(settings)
            s_height = s_overture.get("height", {})
            height_units = s_height.get("units", None)
            if height_units is None:
                warnings.warn(
                    f"`process.enrich.overture.height.units` not specified, defaulting to {len_unit}'"
                )
                height_units = len_unit
            height_field = s_height.get("field", None)
            if height_field is None:
                warnings.warn(
                    f"`process.enrich.overture.height.field` not specified, defaulting to 'bldg_height_{len_unit}'"
                )
                height_field = f"bldg_height_{len_unit}"
            
            gdf = overture_service.calculate_building_stats(
                gdf, 
                buildings,
                footprint_units,
                footprint_field,
                height_units,
                height_field,
                verbose=verbose
            )
            
            
        elif verbose:
            print("--> No buildings found in the area")

        write_cached_df(gdf_in, gdf, "geom/overture", "key", s_enrich_this)

    return gdf


def _enrich_spatial_inference(
    gdf_in: gpd.GeoDataFrame,
    s_enrich_this: dict,
    dataframes: dict[str, pd.DataFrame],
    settings: dict,
    verbose: bool = False,
) -> gpd.GeoDataFrame:
    gdf = gdf_in.copy()
    s_infer = s_enrich_this.get("infer", {})
    gdf = perform_spatial_inference(gdf, s_infer, "key", verbose=verbose)
    return gdf


def _enrich_permits(
    df_in: pd.DataFrame,
    s_enrich_this: dict,
    dataframes: dict[str, pd.DataFrame],
    settings: dict,
    is_sales: bool,
    verbose: bool = False,
) -> pd.DataFrame:
    # is_sales is deliberately required, with no default: the sales and universe
    # processors expect different frames and ask their questions relative to different
    # dates, so silently defaulting one way sends the wrong frame to the wrong one.
    s_permits = s_enrich_this.get("permits", {})

    sources = s_permits.get("sources", [])
    # A missing, empty, or None sources list means there is nothing to enrich. Without
    # this guard the source loop never runs, df_all_permits stays None, and the
    # downstream processing raises a TypeError on it.
    if not sources:
        return df_in

    df = df_in.copy()

    fields = [
        "key",
        "date",
        "is_teardown",
        "is_renovation",
        "renovation_txt",
        "renovation_num",
    ]

    df_all_permits: pd.DataFrame | None = None

    for source in sources:
        df_permits = dataframes[source]
        if df_permits is None:
            raise ValueError(f"Teardown source '{source}' not found in dataframes.")
        the_fields = [field for field in fields if field in df_permits.columns]
        if "key" not in the_fields:
            raise ValueError(f"Permits source '{source}' does not contain 'key' field.")
        if "date" not in the_fields:
            raise ValueError(
                f"Permits source '{source}' does not contain 'date' field."
            )
        if not pd.api.types.is_datetime64_any_dtype(df_permits["date"]):
            raise ValueError(
                f"Permits source '{source}' 'date' column must be of datetime type."
            )
        df_permits = df_permits[the_fields]
        if df_all_permits is None:
            df_all_permits = df_permits
        else:
            df_all_permits = pd.concat([df_all_permits, df_permits], ignore_index=True)

    if is_sales:
        df = _process_permits_sales(
            df, df_all_permits, s_permits, settings, verbose=verbose
        )
    else:
        df = _process_permits_univ(
            df, df_all_permits, s_permits, settings, verbose=verbose
        )
    return df


def _enrich_polar_coordinates(
    gdf_in: gpd.GeoDataFrame, settings: dict, verbose: bool = False
) -> gpd.GeoDataFrame:
    gdf = gdf_in[["key", "geometry"]].copy()

    longitude, latitude = get_center(settings, gdf)
    # locality.center is in degrees (EPSG:4326). Without it, get_center gives the middle of the
    # parcels in their own coordinates. Either way, place the point in the coordinates it's in.
    center_crs = "EPSG:4326" if settings.get("locality", {}).get("center") else gdf_in.crs

    crs = get_crs(gdf, "equal_area")
    gdf = gdf.to_crs(crs)

    # convert longitude, latitude, to same point space as gdf:
    point = Point(longitude, latitude)
    single_point_gdf = gpd.GeoDataFrame({"geometry": [point]}, crs=center_crs)
    single_point_gdf = single_point_gdf.to_crs(crs)

    x_center = single_point_gdf.geometry.x.iloc[0]
    y_center = single_point_gdf.geometry.y.iloc[0]

    gdf["x_diff"] = gdf.geometry.centroid.x - x_center
    gdf["y_diff"] = gdf.geometry.centroid.y - y_center

    gdf["polar_radius"] = np.sqrt(gdf["x_diff"] ** 2 + gdf["y_diff"] ** 2)
    gdf["polar_angle"] = np.arctan2(gdf["y_diff"], gdf["x_diff"])
    gdf["polar_angle"] = np.degrees(gdf["polar_angle"])

    gdf_result = gdf_in.merge(
        gdf[["key", "polar_radius", "polar_angle"]], on="key", how="left"
    )
    return gdf_result


def _basic_geo_enrichment(
    gdf_in: gpd.GeoDataFrame, s_enrich: dict, settings: dict, verbose: bool = False
) -> gpd.GeoDataFrame:
    """Perform basic geometric enrichment on a GeoDataFrame by adding spatial features."""
    t = TimingData()
    
    unit = area_unit(settings)
    s_basic = s_enrich.get("basic", {})
    
    do_anything = s_basic.get("enabled", True)
    if not do_anything:
        if verbose:
            print("Skipping basic geo enrichment...")
        return gdf_in
    
    do_latlon = s_basic.get("latlon", True)
    do_area = s_basic.get("area", True)
    do_shape = s_basic.get("shape", True)
    do_polar = s_basic.get("polar", True)
    
    if verbose:
        print(f"Performing basic geometric enrichment...")

    gdf = gdf_in.copy()

    
    if do_latlon:
        t.start("latlon")
        gdf_latlon = gdf.to_crs(get_crs(gdf, "latlon"))
        with warnings.catch_warnings():
            # centroids in degrees are what's wanted here
            warnings.simplefilter("ignore", UserWarning)
            gdf["latitude"] = gdf_latlon.geometry.centroid.y
            gdf["longitude"] = gdf_latlon.geometry.centroid.x
        gdf["latitude_norm"] = (gdf["latitude"] - gdf["latitude"].min()) / (
            gdf["latitude"].max() - gdf["latitude"].min()
        )
        gdf["longitude_norm"] = (gdf["longitude"] - gdf["longitude"].min()) / (
            gdf["longitude"].max() - gdf["longitude"].min()
        )
        t.stop("latlon")
        
        if verbose:
            _t = t.get("latlon")
            print(f"--> added latitude/longitude...({_t:.2f}s)")
    else:
        if verbose:
            print(f"--> skipping latitude/longitude...")
    
    if do_area:
        t.start("area")
        gdf_area = gdf.to_crs(get_crs(gdf, "equal_area"))
        
        # we converted to a metric CRS, so we are in meters right now
        area_in_meters = gdf_area.geometry.area

        if unit == "sqft":
            gdf["land_area_gis_sqft"] = area_in_meters * 10.7639
        else:
            gdf["land_area_gis_sqm"] = area_in_meters

        if f"land_area_{unit}" not in gdf:
            gdf[f"land_area_{unit}"] = gdf[f"land_area_gis_{unit}"]
        else:
            gdf[f"land_area_given_{unit}"] = gdf[f"land_area_{unit}"]
        
            # Anywhere given land area is 0, negative, or NULL, use GIS area
            gdf[f"land_area_{unit}"] = gdf[f"land_area_{unit}"].combine_first(
                gdf[f"land_area_gis_{unit}"]
            )
            gdf[f"land_area_{unit}"] = np.round(
                gdf[f"land_area_{unit}"].combine_first(gdf[f"land_area_gis_{unit}"])
            ).astype(int)
            gdf.loc[
                gdf[f"land_area_given_{unit}"].le(0) | gdf[f"land_area_given_{unit}"].isna(),
                f"land_area_{unit}",
            ] = gdf[f"land_area_gis_{unit}"]

            # Calculate difference
            gdf[f"land_area_gis_delta_{unit}"] = gdf[f"land_area_gis_{unit}"] - gdf[f"land_area_{unit}"]
            gdf["land_area_gis_delta_percent"] = div_series_z_safe(
                gdf[f"land_area_gis_delta_{unit}"], gdf[f"land_area_{unit}"]
            )

        gdf[f"land_area_{unit}_log"] = np.where(
            gdf[f"land_area_{unit}"] > 0,
            np.log(gdf[f"land_area_{unit}"]),
            np.nan
        )

        t.stop("area")
    
        if verbose:
            _t = t.get("area")
            print(f"--> calculated GIS area of each parcel...({_t:.2f}s)")
    else:
        if verbose:
            print(f"--> skipping calculated area...")
    
    if do_shape:
        gdf = _calc_parcel_shape(gdf, verbose)
    else:
        if verbose:
            print(f"--> skipping calculated parcel shapes...")
    
    if do_polar:
        t.start("polar")
        gdf = _enrich_polar_coordinates(gdf, settings, verbose)
        t.stop("polar")
        if verbose:
            _t = t.get("polar")
            print(f"--> calculated polar coordinates...({_t:.2f}s)")
    else:
        if verbose:
            print(f"--> skipping polar coordinates...")
    
    parcels_with_no_land = gdf[f"land_area_{unit}"].isna().sum()
    if parcels_with_no_land > 0:
        raise ValueError(
            f"Found '{parcels_with_no_land}' parcels with no land area. This should not be able to happen as they should be backfilled with GIS land area. Please check your data."
        )

    write_cached_df(gdf_in, gdf, "geom/basic", "key")

    return gdf


def _calc_parcel_shape(
    gdf_in: gpd.GeoDataFrame, verbose: bool = False
) -> gpd.GeoDataFrame:
    """Compute additional geometric properties for a GeoDataFrame, such as rectangularity"""

    gdf = get_cached_df(gdf_in, "geom/stuff", "key")
    if gdf is not None:
        return gdf

    t = TimingData()
    t.start("rectangularity")
    gdf = gdf_in.copy()
    min_rotated_rects = gdf.geometry.apply(lambda geom: geom.minimum_rotated_rectangle)
    min_rotated_rects_area_delta = np.abs(min_rotated_rects.area - gdf.geometry.area)
    min_rotated_rects_area_delta_percent = div_series_z_safe(
        min_rotated_rects_area_delta, gdf.geometry.area
    )
    gdf["geom_rectangularity_num"] = 1.0 - min_rotated_rects_area_delta_percent
    coords = min_rotated_rects.apply(
        lambda rect: np.array(rect.exterior.coords[:-1])
    )  # Drop duplicate last point
    t.stop("rectangularity")
    if verbose:
        _t = t.get("rectangularity")
        print(f"--> calculated parcel rectangularity...({_t:.2f}s)")
    t.start("aspect_ratio")
    edge_lengths = coords.apply(
        lambda pts: np.sqrt(np.sum(np.diff(pts, axis=0) ** 2, axis=1))
    )
    dimensions = edge_lengths.apply(lambda lengths: np.sort(lengths)[:2])
    aspect_ratios = dimensions.apply(
        lambda dims: dims[1] / dims[0] if dims[0] != 0 else float("inf")
    )
    gdf["geom_aspect_ratio"] = aspect_ratios
    t.stop("aspect_ratio")
    if verbose:
        _t = t.get("aspect_ratio")
        print(f"--> calculated parcel aspect ratios...({_t:.2f}s)")
    gdf = identify_irregular_parcels(gdf, verbose)

    write_cached_df(gdf_in, gdf, "geom/stuff", "key")
    return gdf


def _perform_spatial_joins(
    s_geom: list, dataframes: dict[str, pd.DataFrame], verbose: bool = False
) -> gpd.GeoDataFrame:
    """Perform spatial joins based on a list of spatial join instructions.

    Strings in s_geom are interpreted as IDs of loaded shapefiles; dicts must contain an
    'id' and optionally a 'predicate' (default "contains_centroid").
    """
    if not isinstance(s_geom, list):
        s_geom = [s_geom]

    if "geo_parcels" not in dataframes:
        raise ValueError(
            "No 'geo_parcels' dataframe found in the dataframes. This layer is required, and it must contain parcel geometry."
        )

    gdf_parcels: gpd.GeoDataFrame = dataframes["geo_parcels"]
    gdf_merged = gdf_parcels.copy()
    
    if verbose:
        print(f"Performing spatial joins...")

    for geom in s_geom:
        if isinstance(geom, str):
            entry = {"id": str(geom), "predicate": "contains_centroid"}
        elif isinstance(geom, dict):
            entry = geom
        else:
            raise ValueError(f"Invalid geometry entry: {geom}")
        _id = entry.get("id")
        predicate = entry.get("predicate", "contains_centroid")
        if _id is None:
            raise ValueError("No 'id' found in geometry entry.")
        if verbose:
            if predicate != "contains_centroid":
                print(f"--> {_id} @ {predicate}")
            else:
                print(f"--> {_id}")
        gdf = dataframes[_id]
        fields_to_tag = entry.get("fields", None)
        if fields_to_tag is None:
            fields_to_tag = [field for field in gdf.columns if field != "geometry"]
        else:
            for field in fields_to_tag:
                if field not in gdf:
                    raise ValueError(
                        f"Field to tag '{field}' not found in geometry dataframe '{_id}'."
                    )
        gdf_merged = _perform_spatial_join(gdf_merged, gdf, predicate, fields_to_tag)

        n_keys = 0
        for col in gdf_merged.columns:
            if col == "key":
                n_keys += 1
        if n_keys > 1:
            print(
                f'Found {n_keys} columns with "key" in the name. This may be a problem.'
            )
            print(f"Columns = {gdf_merged.columns}")

    gdf_no_geometry = gdf_merged[gdf_merged["geometry"].isna()]
    if len(gdf_no_geometry) > 0:
        warnings.warn(
            f"Found {len(gdf_no_geometry)} parcels with no geometry. These parcels will be excluded from the analysis. You can find them in out/errors/"
        )
        os.makedirs("out/errors", exist_ok=True)
        gdf_no_geometry.to_parquet("out/errors/parcels_no_geometry.parquet")
        gdf_no_geometry.to_csv("out/errors/parcels_no_geometry.csv", index=False)
        gdf_no_geom_keys = gdf_no_geometry["key"].values
        with open("out/errors/parcels_no_geometry_keys.txt", "w", encoding="utf-8") as f:
            for key in gdf_no_geom_keys:
                f.write(f"{key}\n")
        gdf_merged = gdf_merged.dropna(subset=["geometry"])

    return gdf_merged


def _perform_spatial_join_contains_centroid(
    gdf: gpd.GeoDataFrame, gdf_overlay: gpd.GeoDataFrame
):
    """Perform a spatial join where the centroid of geometries in gdf is within
    gdf_overlay.
    """
    # Compute centroids of each parcel
    gdf["geometry_centroid"] = gdf.geometry.centroid

    # Use within predicate for spatial join
    gdf = gpd.sjoin(
        gdf.set_geometry("geometry_centroid"),
        gdf_overlay,
        how="left",
        predicate="within",
    )
    # remove extra columns like "index_right":
    gdf = gdf.drop(columns=["index_right"], errors="ignore")
    return gdf


def _perform_spatial_join(
    gdf_in: gpd.GeoDataFrame,
    gdf_overlay: gpd.GeoDataFrame,
    predicate: str,
    fields_to_tag: list[str],
):
    """Perform a spatial join between two GeoDataFrames using the specified predicate."""
    gdf = gdf_in.copy()
    
    if gdf.crs is None:
        if is_likely_epsg4326(gdf):
            gdf.set_crs(epsg=4326, inplace=True)
            warnings.warn("The geodataframe was missing a CRS, but it looks like it is probably EPSG 4326, so we set that automatically. Make sure this is what you want!")
        else:
            raise ValueError("The geodataframe is missing a CRS, and it didn't look like EPSG 4326, so we couldn't set that automatically. Your source file is likely corrupted or missing a CRS.")
        
    if gdf_overlay.crs is None:
        if is_likely_epsg4326(gdf_overlay):
            gdf_overlay.set_crs(epsg=4326, inplace=True)
            warnings.warn("The overlay geodataframe was missing a CRS, but it looks like it is probably EPSG 4326, so we set that automatically. Make sure this is what you want!")
        else:
            raise ValueError("The overlay geodataframe is missing a CRS, and it didn't look like EPSG 4326, so we couldn't set that automatically. Your source file is likely corrupted or missing a CRS.")
    
    gdf_overlay = gdf_overlay.to_crs(gdf.crs)
    if "__overlay_id__" in gdf_overlay:
        raise ValueError(
            "The overlay GeoDataFrame already contains a '__overlay_id__' column. This column is used internally by the spatial join function, and must not be present in the overlay GeoDataFrame."
        )
    gdf_overlay["__overlay_id__"] = range(len(gdf_overlay))
    # TODO: add more predicates as needed
    if predicate == "contains_centroid":
        gdf = _perform_spatial_join_contains_centroid(gdf, gdf_overlay)
    else:
        raise ValueError(f"Invalid spatial join predicate: {predicate}")
    gdf = gdf.drop(columns=fields_to_tag, errors="ignore")
    gdf = gdf.merge(
        gdf_overlay[["__overlay_id__"] + fields_to_tag], on="__overlay_id__", how="left"
    )
    gdf.set_geometry("geometry", inplace=True)
    gdf = gdf.drop(columns=["geometry_centroid", "__overlay_id__"], errors="ignore")
    return gdf


def _do_perform_distance_calculations(
    df_in: gpd.GeoDataFrame,
    gdf_in: gpd.GeoDataFrame,
    _id: str,
    max_distance: float = None,
    unit: str = "km",
) -> pd.DataFrame:
    """Perform a divide-by-zero-safe nearest neighbor spatial join to calculate
    distances.
    """
    unit_factors = {"m": 1, "km": 0.001, "mile": 0.000621371, "ft": 3.28084}
    if unit not in unit_factors:
        raise ValueError(f"Unsupported unit '{unit}'")
    crs = get_crs(df_in, "equal_distance")

    # check for duplicate keys:
    if df_in.duplicated(subset="key").sum() > 0:
        # caching won't work if there's duplicate keys, and there shouldn't be any duplicate keys here anyways
        raise ValueError(
            f"Duplicate keys found before distance calculation for '{_id}.' This should not happen."
        )

    # construct a unique cache signature
    signature = {
        "crs": crs.name,
        "_id": _id,
        "max_distance": max_distance,
        "unit": unit,
        "df_in_len": len(df_in),
        "gdf_in_len": len(gdf_in),
        "df_cols": sorted(df_in.columns.tolist()),
        "gdf_cols": sorted(gdf_in.columns.tolist()),
    }

    # check if we already have this distance calculation
    df_out = get_cached_df(df_in, f"osm/do_distance_{_id}", "key", signature)
    if df_out is not None:
        return df_out

    df_projected = df_in.to_crs(crs).copy()
    gdf_projected = gdf_in.to_crs(crs).copy()

    # Initialize dictionary to store new columns
    new_columns = {
        f"within_{_id}": pd.Series(False, index=df_projected.index),
        f"dist_to_{_id}": pd.Series(np.nan, index=df_projected.index),
    }

    if max_distance is not None:
        # Create buffer around features we're measuring distance to
        gdf_buffer = gdf_projected.copy()
        gdf_buffer.geometry = gdf_buffer.geometry.buffer(
            max_distance / unit_factors[unit]
        )

        # Find parcels that intersect with the buffer
        parcels_within = gpd.sjoin(
            df_projected, gdf_buffer, how="inner", predicate="intersects"
        )

        # Clean up any index_right column from the spatial join
        parcels_within = parcels_within.drop(columns=["index_right"], errors="ignore")

        # Only calculate distances for parcels within buffer
        if len(parcels_within) > 0:
            nearest = gpd.sjoin_nearest(
                parcels_within, gdf_projected, how="left", distance_col=f"dist_to_{_id}"
            )

            # Clean up any index_right column from the spatial join
            nearest = nearest.drop(columns=["index_right"], errors="ignore")

            # Keep only the columns we need
            nearest = nearest[["key", f"dist_to_{_id}"]]

            nearest[f"dist_to_{_id}"] *= unit_factors[unit]

            # Mark these parcels as within distance
            new_columns[f"within_{_id}"] = pd.Series(False, index=df_projected.index)
            new_columns[f"within_{_id}"].loc[
                df_projected["key"].isin(parcels_within["key"])
            ] = True

            # Handle duplicates in nearest
            if nearest.duplicated(subset="key").sum() > 0:
                nearest = nearest.sort_values(
                    by=["key", f"dist_to_{_id}"], ascending=[True, True]
                )
                nearest = nearest.drop_duplicates(subset="key")

            # Add distance column
            distances_series = pd.Series(nearest.set_index("key")[f"dist_to_{_id}"])
            new_columns[f"dist_to_{_id}"] = distances_series.reindex(
                df_projected["key"]
            ).values

    else:
        # If no max_distance specified, calculate for all parcels
        nearest = gpd.sjoin_nearest(
            df_projected, gdf_projected, how="left", distance_col=f"dist_to_{_id}"
        )

        # Clean up any index_right column from the spatial join
        nearest = nearest.drop(columns=["index_right"], errors="ignore")

        # Keep only the columns we need
        nearest = nearest[["key", f"dist_to_{_id}"]]

        nearest[f"dist_to_{_id}"] *= unit_factors[unit]

        # Handle duplicates in nearest
        if nearest.duplicated(subset="key").sum() > 0:
            nearest = nearest.sort_values(
                by=["key", f"dist_to_{_id}"], ascending=[True, True]
            )
            nearest = nearest.drop_duplicates(subset="key")

        # All parcels considered "within distance" when no max_distance specified
        new_columns[f"within_{_id}"] = pd.Series(True, index=df_projected.index)

        # Add distance column
        distances_series = pd.Series(nearest.set_index("key")[f"dist_to_{_id}"])
        new_columns[f"dist_to_{_id}"] = distances_series.reindex(
            df_projected["key"]
        ).values

    # Create new DataFrame with all new columns
    new_df = pd.DataFrame(new_columns, index=df_projected.index)

    # Combine original DataFrame with new columns using concat
    df_out = pd.concat([df_in, new_df], axis=1)

    # Calculate log versions of all columns
    for col in new_columns:
        if col in df_out and "dist_to_" in col:
            log_dist_to = col.replace("dist_to_", "log_dist_to_", 1)
            df_out[log_dist_to] = np.log(df_out[col])

    write_cached_df(df_in, df_out, f"osm/do_distance_{_id}", "key", signature)

    return df_out


def _do_perform_distance_calculations_osm(
    df_in: gpd.GeoDataFrame,
    gdf_in: gpd.GeoDataFrame,
    _id: str,
    max_distance: float = None,
    unit: str = "km",
    parcels_proj: gpd.GeoDataFrame = None,
) -> pd.DataFrame:
    """Nearest-neighbor distance + proximity for one OSM feature class.

    Produces ``dist_to_<id>`` (target unit; NaN beyond ``max_distance``), ``within_<id>``
    (bool), and ``proximity_to_<id>`` (``max(dist) - dist``; 0 beyond range).

    Two performance levers vs. the previous implementation, both behavior-preserving:

    1. **Buffer pre-filter** — when ``max_distance`` is set, only parcels intersecting the
       features buffered by ``max_distance`` can be in range, so the (expensive) nearest
       join runs on just those; everyone else gets ``proximity 0`` / ``within False``
       without a join. This is the same pattern the source-shapefile path uses, and is a
       big win for sparse features (rivers) and the per-named-feature ``store_top`` calls.
    2. **Reproject once** — pass ``parcels_proj`` (parcels already in the equal-distance
       CRS) and we skip re-projecting all parcels on every feature/named-feature call.
    """
    unit_factors = {"m": 1, "km": 0.001, "mile": 0.000621371, "ft": 3.28084}
    if unit not in unit_factors:
        raise ValueError(f"Unsupported unit '{unit}'")

    # Get appropriate CRS for distance calculations
    crs = get_crs(df_in, "equal_distance")

    # Check for duplicate keys
    if df_in.duplicated(subset="key").sum() > 0:
        raise ValueError(
            f"Duplicate keys found before distance calculation for '{_id}.' This should not happen."
        )

    max_distance_m = (max_distance / unit_factors[unit]) if max_distance is not None else None

    print(f"Calculating distance, id={_id}, max_distance={max_distance}, unit={unit}, max_distance (in meters)={max_distance_m}")

    # Construct cache signature ("v" bumped: pre-filter + reproject-once implementation)
    signature = {
        "v": 2,
        "crs": crs.name,
        "_id": _id,
        "max_distance": max_distance,
        "unit": unit,
        "df_in_len": len(df_in),
        "gdf_in_len": len(gdf_in),
        "df_cols": sorted(df_in.columns.tolist()),
        "gdf_cols": sorted(gdf_in.columns.tolist())
    }

    # Check cache
    df_out = get_cached_df(df_in, f"osm/do_distance_{_id}", "key", signature)
    if df_out is not None:
        return df_out

    # Parcels in the equal-distance CRS. Reuse the caller's pre-projected frame when given
    # (so we don't re-project all parcels once per feature / named-feature call).
    if parcels_proj is not None and parcels_proj.crs is not None and parcels_proj.crs == crs:
        df_projected = parcels_proj
    else:
        df_projected = df_in.to_crs(crs)
    gdf_projected = gdf_in.to_crs(crs)

    # distance in METERS, indexed like df_projected; NaN == beyond range / no match
    dist_m = pd.Series(np.nan, index=df_projected.index)
    within = pd.Series(False, index=df_projected.index)

    def _nearest_distances(parcels_subset):
        """Nearest-feature distance (m) per parcel, indexed by parcels_subset.index."""
        nn = gpd.sjoin_nearest(
            parcels_subset, gdf_projected, how="left", distance_col="__dist_m"
        ).drop(columns=["index_right"], errors="ignore")
        # sjoin_nearest emits one row per tie; keep the shortest distance per parcel
        if nn.index.has_duplicates:
            nn = nn.sort_values("__dist_m")
            nn = nn[~nn.index.duplicated(keep="first")]
        return nn["__dist_m"]

    if max_distance_m is not None:
        # Only parcels intersecting the features' max_distance buffer can be in range.
        buffered = gdf_projected[["geometry"]].copy()
        buffered["geometry"] = buffered.geometry.buffer(max_distance_m)
        in_range = gpd.sjoin(df_projected, buffered, how="inner", predicate="intersects")
        in_range_idx = in_range.index.unique()
        if len(in_range_idx) > 0:
            d = _nearest_distances(df_projected.loc[in_range_idx])
            dist_m.loc[d.index] = d
            within.loc[d.index] = True
    else:
        d = _nearest_distances(df_projected)
        dist_m.loc[d.index] = d
        within[:] = True

    # Convert to target unit; far/no-match parcels stay NaN -> proximity 0 (as before).
    dist_unit = dist_m * unit_factors[unit]
    max_finite = dist_unit.max()  # Series.max() skips NaN
    if pd.notna(max_finite):
        proximity = (max_finite - dist_unit).fillna(0.0)
    else:
        proximity = pd.Series(0.0, index=dist_unit.index)

    new_df = pd.DataFrame(
        {
            f"dist_to_{_id}": dist_unit,
            f"within_{_id}": within,
            f"proximity_to_{_id}": proximity,
        },
        index=df_projected.index,
    )

    # Combine with original DataFrame
    df_out = pd.concat([df_in, new_df], axis=1)

    # Cache results
    write_cached_df(df_in, df_out, f"osm/do_distance_{_id}", "key", signature)

    return df_out


def _perform_distance_calculations(
    df_in: gpd.GeoDataFrame,
    s_dist: list,
    dataframes: dict[str, pd.DataFrame],
    unit: str = "km",
    verbose: bool = False,
    cache_key: str = "geom/distance",
) -> gpd.GeoDataFrame:
    """Perform distance calculations based on enrichment instructions."""
    df = df_in.copy()
    if verbose:
        print(f"Performing distance calculations {cache_key}...")

    # Collect all distance calculations to apply at once
    all_distance_dfs = []

    # check for duplicate keys:
    if df_in.duplicated(subset="key").sum() > 0:
        # caching won't work if there's duplicate keys, and there shouldn't be any duplicate keys here anyways
        raise ValueError(
            f"Duplicate keys found before distance calculation. This should not happen."
        )

    signature = {
        "unit": unit,
        "crs": df_in.crs.name,
        "df_in_len": len(df_in),
        "df_cols": sorted(df_in.columns.tolist()),
        "s_dist": s_dist,
    }

    gdf_out = get_cached_df(df_in, cache_key, "key", signature)
    if gdf_out is not None:
        if verbose:
            print("--> found cached data...")
        return gdf_out

    for entry in s_dist:
        if isinstance(entry, str):
            entry = {"id": str(entry)}
        elif not isinstance(entry, dict):
            raise ValueError(f"Invalid distance entry: {entry}")

        _id = entry.get("id")

        source = entry.get("source", _id)

        max_distance = entry.get("max_distance")  # Get max_distance from settings
        entry_unit = entry.get("unit", unit)  # Allow overriding unit per feature

        if _id is None:
            raise ValueError("No 'id' found in distance entry.")
        if source not in dataframes:
            if verbose:
                print(
                    f"--> Skipping {_id} - not found in dataframes (likely disabled in settings)"
                )
            continue

        gdf = dataframes[source]
        field = entry.get("field", None)

        if verbose:
            print(f"--> {_id}")
            if max_distance is not None:
                print(f"    max_distance: {max_distance} {entry_unit}")

        if field is None:
            if verbose:
                print(f"--> {_id} field is None")

            # Calculate distances for this feature
            distance_df = _do_perform_distance_calculations(
                df, gdf, _id, max_distance, entry_unit
            )

            # Extract only the new columns
            new_cols = [col for col in distance_df.columns if col not in df.columns]

            all_distance_dfs.append(distance_df[new_cols])
            if verbose:
                print(f"--> {_id} done")
        else:
            if verbose:
                print(f"--> {_id} field is {field}")
            uniques = gdf[field].unique()
            for unique in uniques:
                if pd.isna(unique):
                    continue
                gdf_subset = gdf[gdf[field].eq(unique)]
                # Calculate distances for this subset
                distance_df = _do_perform_distance_calculations(
                    df, gdf_subset, f"{_id}_{unique}", max_distance, entry_unit
                )
                # Extract only the new columns
                new_cols = [col for col in distance_df.columns if col not in df.columns]

                all_distance_dfs.append(distance_df[new_cols])
            if verbose:
                print(f"--> {_id} done")

    # Apply all distance calculations at once
    if len(all_distance_dfs):
        # Combine all distance DataFrames
        combined_distances = pd.concat(all_distance_dfs, axis=1)
        # Combine with original DataFrame
        df = pd.concat([df, combined_distances], axis=1)

    new_cols = [col for col in df.columns if col not in df_in.columns]
    df_net_change = df[["key"] + new_cols].copy()
    # check for duplicate keys:

    if df_net_change.duplicated(subset="key").sum() > 0:
        raise ValueError(
            f"Duplicate keys found after distance calculation. This should not happen."
        )

    # save to cache:
    write_cached_df(df_in, df, cache_key, "key", signature)

    return df


def _perform_ref_tables(
    df_in: pd.DataFrame | gpd.GeoDataFrame,
    s_ref: list | dict,
    dataframes: dict[str, pd.DataFrame],
    verbose: bool = False,
) -> pd.DataFrame | gpd.GeoDataFrame:
    """Perform reference table joins to enrich the input DataFrame."""
    df = df_in.copy()
    if not isinstance(s_ref, list):
        s_ref = [s_ref]

    if verbose:
        print(f"Performing reference table joins...")

    for ref in s_ref:
        _id = ref.get("id", None)
        key_ref_table = ref.get("key_ref_table", None)
        key_target = ref.get("key_target", None)
        add_fields = ref.get("add_fields", None)
        if verbose:
            print(f"--> {_id}")
        if _id is None:
            raise ValueError("No 'id' found in ref table.")
        if key_ref_table is None:
            raise ValueError("No 'key_ref_table' found in ref table.")
        if key_target is None:
            raise ValueError("No 'key_target' found in ref table.")
        if add_fields is None:
            raise ValueError("No 'add_fields' found in ref table.")
        if not isinstance(add_fields, list):
            raise ValueError("The 'add_fields' field must be a list of strings.")
        if len(add_fields) == 0:
            raise ValueError("The 'add_fields' field must contain at least one string.")
        if _id not in dataframes:
            raise ValueError(f"Ref table '{_id}' not found in dataframes.")
        df_ref = dataframes[_id]
        if key_ref_table not in df_ref:
            raise ValueError(
                f"Key field '{key_ref_table}' not found in ref table '{_id}'."
            )
        if key_target not in df:
            print(f"Target field '{key_target}' not found in base dataframe")
            print(f"base df columns = {df.columns.values}")
            raise ValueError(f"Target field '{key_target}' not found in base dataframe")
        for field in add_fields:
            if field not in df_ref:
                raise ValueError(f"Field '{field}' not found in ref table '{_id}'.")
            if field in df_in:
                raise ValueError(f"Field '{field}' already exists in base dataframe.")
        df_ref = df_ref[[key_ref_table] + add_fields]
        if key_ref_table == key_target:
            df = df.merge(df_ref, on=key_target, how="left")
        else:
            df = df.merge(
                df_ref, left_on=key_target, right_on=key_ref_table, how="left"
            )
            df = df.drop(columns=[key_ref_table])
    return df


def _get_calc_cols(settings: dict, exclude_loaded_fields: bool = False) -> list[str]:
    """Retrieve a list of calculated columns based on settings."""
    s_load = settings.get("data", {}).get("load", {})
    cols_found = []
    cols_base = []
    for key in s_load:
        entry = s_load[key]
        cols = _do_get_calc_cols(entry)
        cols_found += cols
        if exclude_loaded_fields:
            entry_load = entry.get("load", {})
            for load_key in entry_load:
                cols_base.append(load_key)

    cols_found = list(set(cols_found) - set(cols_base))
    return cols_found


def _do_get_calc_cols(df_entry: dict) -> list[str]:
    """Extract column names referenced in a calculation dictionary."""
    e_calc = df_entry.get("calc", {})
    fields_in_calc = _crawl_calc_dict_for_fields(e_calc)
    return fields_in_calc


def _drop_fields(
    df_in: pd.DataFrame, fields: list, rename_map: dict = None
) -> pd.DataFrame:
    """Drop the columns named in a ``drop_fields`` block.

    Intended for scratch/intermediate columns that a ``calc`` block needs in order to
    compute something else, but which shouldn't survive into the modeling data. Missing
    fields are ignored, so the operation is idempotent and safe to re-run.

    Parameters
    ----------
    df_in : pandas.DataFrame
        Input DataFrame.
    fields : list
        List of column names to drop. Canonical (renamed) names are matched first; if a
        name isn't found, it is retried through ``rename_map`` as a source-column name.
        A name with ``*`` is a pattern (``fnmatch``), for columns named as they're made,
        such as the distances to each of the largest features: ``dist_to_osm_parks_*``.
    rename_map : dict, optional
        Optional mapping of original to renamed columns.

    Returns
    -------
    pandas.DataFrame
        DataFrame with the named columns removed.
    """
    if not isinstance(fields, list):
        warnings.warn(
            f"`drop_fields` must be a list of column names, found {type(fields)}. Nothing will be dropped."
        )
        return df_in
    import fnmatch

    to_drop = []
    for field in fields:
        if isinstance(field, str) and "*" in field:
            to_drop += [c for c in df_in.columns if isinstance(c, str) and fnmatch.fnmatchcase(c, field)]
        elif field in df_in.columns:
            to_drop.append(field)
        elif rename_map and rename_map.get(field) in df_in.columns:
            to_drop.append(rename_map[field])
    to_drop = list(dict.fromkeys(to_drop))
    if not to_drop:
        return df_in
    return df_in.drop(columns=to_drop)


def load_dataframe(
    entry: dict,
    settings: dict,
    verbose: bool = False,
    fields_cat: list = None,
    fields_bool: list = None,
    fields_num: list = None,
) -> pd.DataFrame | None:
    """Load a DataFrame from a file based on instructions and perform calculations and
    type adjustments.
    """
    filename = entry.get("filename", "")
    entry_key = entry.get("key", "")
    if filename == "":
        return None
    filename = f"in/{filename}"
    ext = str(filename).split(".")[-1].lower()
    layer = entry.get("layer")  # GeoPackage only: which layer to read (default: the first)
    # CSV only: the file's text encoding ("auto": worked out from the file; none: pandas' default, UTF-8).
    encoding = resolve_encoding(filename, entry.get("encoding")) if ext == "csv" else None

    column_names = snoop_column_names(filename, layer, encoding)

    e_load = entry.get("load", {})

    # Get all calc, tweak, and drop_fields operations in order they appear
    operation_order = []
    for key in entry:
        # Match any key containing calc, tweak, or drop_fields
        if "calc" in key:
            op_type = "calc"
        elif "tweak" in key:
            op_type = "tweak"
        elif "drop_fields" in key:
            op_type = "drop_fields"
        else:
            continue
        operation_order.append({"type": op_type, "operations": entry[key]})
    
    # Get all fields used in aggregation operations
    dupes = get_dupes(entry, None, "geometry" in column_names)
    
    agg = dupes.get("agg", {})
    
    agg_fields = []
    for agg_key in agg:
        agg_entry = agg[agg_key]
        agg_field = agg_entry.get("field", "")
        if agg_field != "" and agg_field not in agg_fields:
            agg_fields.append(agg_field)
    
    
    if verbose:
        print(f'Loading "{filename}"...')

    rename_map = {}
    dtype_map = {}
    extra_map = {}
    cols_to_load = []

    for rename_key in e_load:
        original = e_load[rename_key]
        original_key = None
        if isinstance(original, list):
            if len(original) > 0:
                original_key = original[0]
                cols_to_load += [original_key]
                rename_map[original_key] = rename_key
            if len(original) > 1:
                dtype_map[original_key] = original[1]
            if len(original) > 2:
                extra_map[rename_key] = original[2]
        elif isinstance(original, str):
            cols_to_load += [original]
            rename_map[original] = rename_key

    # Only include fields from calcs that exist in the source data
    fields_in_calc = []
    for operation in operation_order:
        if operation["type"] == "calc":
            fields_in_calc.extend(_crawl_calc_dict_for_fields(operation["operations"]))
    fields_in_calc = [f for f in fields_in_calc if f in column_names]
    cols_to_load += fields_in_calc
    
    # Only include fields from aggs that exist in the source data
    fields_in_agg = [f for f in agg_fields if f in column_names]
    cols_to_load += fields_in_agg
    
    # Keep the source file's column order so anything that falls back to "the first
    # column" (e.g. de-dupe keys) is deterministic; set() order varies between runs.
    wanted = set(cols_to_load)
    cols_to_load = [c for c in column_names if c in wanted] + sorted(wanted - set(column_names))
    
    is_geometry = False
    if "geometry" in column_names and "geometry" not in cols_to_load:
        cols_to_load.append("geometry")
        is_geometry = True
    if is_geometry:
        is_geometry = entry.get("geometry", is_geometry)
    
    if ext == "parquet" or ext == "geoparquet":
        try:
            df = gpd.read_parquet(filename, columns=cols_to_load)
            if "geometry" in df:
                crs, geom_col = detect_crs_from_parquet(filename, "geometry")
                df = ensure_geometries(df, geom_col=geom_col, crs=crs)
        except ValueError:
            df = pd.read_parquet(filename, columns=cols_to_load)
    elif ext == "csv":
        csv_dtype_map = {}
        for key in dtype_map:
            dtype_value = dtype_map[key]
            # Read dates and booleans as text; they are converted after loading (CSV
            # has no boolean type, and read_csv can't parse "Y"/"N" as bool itself).
            if dtype_value in ("datetime", "bool", "boolean"):
                dtype_value = "string"
            csv_dtype_map[key] = dtype_value
        df = pd.read_csv(filename, usecols=cols_to_load, dtype=csv_dtype_map, encoding=encoding)
    elif ext in GIS_EXTENSIONS:
        attrs = [c for c in cols_to_load if c != "geometry"]
        df = gpd.read_file(
            filename,
            layer=layer,
            columns=attrs,
            read_geometry="geometry" in cols_to_load,
            engine="pyogrio",
        )
        if "geometry" in df:
            df = ensure_geometries(df, geom_col="geometry", crs=df.crs)
    else:
        raise ValueError(f"Unsupported file extension: {ext}")
    
    # Enforce user's dtypes
    for col in df.columns:
        if col in dtype_map:
            target_dtype = dtype_map[col]
            if target_dtype == "bool" or target_dtype == "boolean":
                rename_key = rename_map.get(col, col)
                if rename_key in extra_map:
                    # if the user has specified a na_handling, we will manually boolify the column
                    na_handling = extra_map[rename_key]
                    df = _boolify_column_in_df(df, col, na_handling)
                else:
                    # otherwise, we use the exact dtype they specified with a warning and default to casting NA to false
                    warnings.warn(
                        f"Column '{col}' is being converted to boolean, but you didn't specify na_handling. All ambiguous values/NA's will be cast to false."
                    )
                    df[col] = df[col].astype(target_dtype)
                    df = _boolify_column_in_df(df, col, "na_false")
            elif target_dtype == "datetime":
                rename_key = rename_map.get(col, col)
                format_str = extra_map.get(rename_key)
                if rename_key in extra_map:
                    format_str = extra_map[rename_key]
                    try:
                        result = pd.to_datetime(df[col].astype(str), format=format_str)
                    except ValueError:
                        s = df[col].astype(str).replace({None: pd.NA, "None": pd.NA, "": pd.NA})
                        result = pd.to_datetime(s, format=format_str, errors="coerce", exact=True)
                    df[col] = result
                else:
                    warnings.warn(
                        f"Column '{col}' is being converted to datetime, but you didn't specify the format. Will attempt to auto-cast and coerce, which could be wrong!"
                    )
                    df[col] = pd.to_datetime(df[col].astype(str), errors="coerce")
            else:
                try:
                    df[col] = df[col].astype(target_dtype)
                except ValueError as e:
                    if target_dtype == "float":
                        # force lowercase since we've converting to float anyways
                        df[col] = df[col].astype(str).str.lower()
                        
                        # check for and clear various known problematic strings
                        for badvalue in ['', ' ', '<na>', 'none', 'null', 'na']:
                            df.loc[df[col].eq(badvalue), col] = None
                        
                        warnings.warn(f"Column {col} had values that could not be cast to float, suppressed them to null")
                        df[col] = df[col].astype(target_dtype, errors="ignore")
                    else:
                        raise ValueError(f"Error casting column {col} to dtype {dtype_map[col]}: {e}")
    
    # Rename columns
    df = df.rename(columns=rename_map)

    # Perform operations in order they appear in settings
    for operation in operation_order:
        op_type = operation["type"]
        if op_type == "calc":
            df = perform_calculations(df, operation["operations"], rename_map)
        elif op_type == "tweak":
            df = perform_tweaks(df, operation["operations"], rename_map)
        elif op_type == "drop_fields":
            df = _drop_fields(df, operation["operations"], rename_map)

    if fields_cat is None:
        fields_cat = get_fields_categorical(settings, include_boolean=False)
    if fields_bool is None:
        fields_bool = get_fields_boolean(settings)
    if fields_num is None:
        fields_num = get_fields_numeric(settings, include_boolean=False)

    for col in df.columns:
        if col in fields_cat:
            if "date" not in col:
                df[col] = df[col].astype("string")
        elif col in fields_bool or df[col].dtype == "boolean":
            na_handling = None
            if col in extra_map:
                na_handling = extra_map[col]
            df = _boolify_column_in_df(df, col, na_handling)
        elif col in fields_num:
            mask_non_numeric = ~df[col].apply(lambda x: isinstance(x, (int, float)))
            if mask_non_numeric.sum() > 0:
                df.loc[mask_non_numeric, col] = np.nan
            df[col] = df[col].astype("Float64")
    
    date_fields = get_fields_date(settings, df)
    time_format_map = {}
    for xkey in extra_map:
        if xkey in date_fields:
            time_format_map[xkey] = extra_map[xkey]

    for dkey in date_fields:
        if dkey not in time_format_map:
            example_value = df[~df[dkey].isna()][dkey].iloc[0]
            dtype = df[dkey].dtype
            
            if not (
                pd.api.types.is_datetime64_any_dtype(df[dkey].dtype) or
                pd.api.types.is_datetime64_dtype(df[dkey].dtype)
            ):
                raise ValueError(
                    f"Date field '{dkey}' does not have a time format specified. Example value from {dkey}: \"{example_value}\""
                )
            
            s = df[dkey]
            if s.dt.tz is not None:
                s = s.dt.tz_localize(None)  # strips tz, keeps wall time
            # As strings 'YYYY-MM-DD'
            ymd = s.dt.strftime('%Y-%m-%d')
            df[dkey] = pd.to_datetime(ymd, format="%Y-%m-%d", errors="coerce")
            
    df = enrich_time(df, time_format_map, settings)
    
    dupes = get_dupes(entry, df, is_geometry)
    
    # If it's a sales dataframe, and we're not deduplicating on key_sale, something is probably wrong:
    if "key_sale" in df.columns.values:
        subset = dupes.get("subset", [])
        if dupes is not None and "key_sale" not in subset:
            warnings.warn(
                f"df '{entry_key}' contains field 'key_sale', indicating it is likely a sales dataframe. However, it's de-dupe subset is {subset}, which does not contain 'key_sale'. This could result in improper de-duplication of sales transactions."
            )

    df = _handle_duplicated_rows(df, dupes)
    
    if is_geometry:
        gdf: gpd.GeoDataFrame = gpd.GeoDataFrame(df, geometry="geometry", crs=df.crs)
        
        pre_len = len(gdf)
        # Parcels and areas are polygons; a layer of only points or lines (schools, roads: distances)
        # keeps them.
        has_polygons = gdf.geometry.geom_type.isin(["Polygon", "MultiPolygon"]).any()
        gdf = clean_geometry(gdf, ensure_polygon=bool(has_polygons))
        post_len = len(gdf)
        
        perc_len = (pre_len-post_len)/pre_len
        if perc_len >= 0.25:
            warnings.warn(f"Dropped {perc_len:.0%} of rows from dataframe \"{entry_key}\" due to invalid/null geometry. If you don't care about geometry for this dataframe and want to retain all rows, then set '\"geometry\": false' in settings under this dataframe's 'data.load' entry")
        
        df = gdf
    
    drop = entry.get("drop", [])
    if len(drop) > 0:
        df = df.drop(columns=drop, errors="ignore")
    
    if verbose:
        print(f"--> rows = {len(df)}")
    
    return df


# GeoPackage and shapefile, read through GDAL (pyogrio). A shapefile's sidecar files
# (.shx, .dbf, .prj, ...) must sit next to the .shp in in/.
GIS_EXTENSIONS = ("gpkg", "shp", "geojson")


def snoop_column_names(filename: str, layer: str | None = None, encoding: str | None = None) -> list[str]:
    """Read a file's column names without loading its data.

    Parameters
    ----------
    filename : str
        A parquet, GeoParquet, CSV or GIS file (any of ``GIS_EXTENSIONS``).
    layer : str or None
        A GIS file's layer; None for its first.
    encoding : str or None
        A CSV's text encoding; None for pandas' default (UTF-8).

    Returns
    -------
    list[str]
        The column names, in the file's order. A GIS file's geometry, when it has one, is ``"geometry"``, last.

    Raises
    ------
    ValueError
        For a file of any other kind.
    """
    ext = str(filename).split(".")[-1].lower()
    if ext == "parquet" or ext == "geoparquet":
        parquet_file = pq.ParquetFile(filename)
        return parquet_file.schema.names
    elif ext == "csv":
        return pd.read_csv(filename, nrows=0, encoding=encoding).columns.tolist()
    elif ext in GIS_EXTENSIONS:
        import pyogrio

        info = pyogrio.read_info(filename, layer=layer)
        names = list(info["fields"])
        if info.get("geometry_type"):
            names.append("geometry")
        return names
    raise ValueError(f'Unsupported file extension: "{ext}"')


def _get_sort_by(container: dict, default_value=None):
    sort_by = container.get("sort_by")
    if sort_by is None:
        return default_value
    # Handle main deduplications:
    if not isinstance(sort_by, list):
        raise ValueError(
            "sort_by must be a list of string pairs of the form [<field_name>, <asc|desc>]"
        )
    if len(sort_by) == 2:
        if isinstance(sort_by[0], str) and isinstance(sort_by[1], str):
            sort_by = [sort_by]
    else:
        for entry in sort_by:
            if not isinstance(entry, list):
                raise ValueError(
                    f"sort_by must be a list of string pairs, but found a non-list entry: {entry}"
                )
            elif len(entry) != 2:
                raise ValueError(
                    f"sort_by entry has {len(entry)} members: {entry}"
                )
            elif not isinstance(entry[0], str) or not isinstance(entry[1], str):
                raise ValueError(
                    f"sort_by entry has non-string members: {entry}"
                )
    bys = [x[0] for x in sort_by]
    ascendings = [x[1] == "asc" for x in sort_by]
    return {
        "bys": bys,
        "ascendings": ascendings
    }


def _drop_exact_copies(df: pd.DataFrame, verbose: bool = False) -> pd.DataFrame:
    """Drop rows that match an earlier row in every column, geometry included."""
    comparable = {}
    for i, col in enumerate(df.columns):
        s = df.iloc[:, i]
        if isinstance(s.dtype, gpd.array.GeometryDtype):
            s = s.to_wkb()
        elif s.dtype == object:
            s = s.map(repr)  # lists and dicts can't be hashed
        comparable[i] = s
    is_copy = pd.DataFrame(comparable, index=df.index).duplicated()
    if verbose and is_copy.any():
        print(f"Dropped {is_copy.sum()} exact copies of other rows")
    return df[~is_copy].reset_index(drop=True)


def _handle_duplicated_rows(
    df_in: pd.DataFrame, dupes: str | dict, verbose: bool = False
) -> pd.DataFrame:
    """Handle duplicated rows in a DataFrame based on specified rules."""
    if dupes == "allow":
        return df_in
    # get_dupes() resolves the "allow" string to {"allow": True}; honor it here so a keyed
    # source declared dupes:"allow" keeps ALL rows instead of silently de-duping on key.
    if isinstance(dupes, dict) and dupes.get("allow"):
        return df_in
    # get_dupes() resolves a geometry layer with no key and no "dupes" to {"exact": True}
    if isinstance(dupes, dict) and dupes.get("exact"):
        return _drop_exact_copies(df_in, verbose=verbose)
    subset = dupes.get("subset", "key")
    if not isinstance(subset, list):
        subset = [subset]
    for key in subset:
        if key not in df_in:
            return df_in
    do_drop = dupes.get("drop", True)
    agg: dict | None = dupes.get("agg", None)
    num_dupes = df_in.duplicated(subset=subset).sum()
    orig_len = len(df_in)
    if num_dupes > 0:
        sort_by = _get_sort_by(dupes, {"bys":["key"],"asc":["asc"]})
        bys = sort_by.get("bys", [])
        ascendings = sort_by.get("ascendings", [])
        
        df = df_in.copy()
        if bys and ascendings:
            df = df.sort_values(by=bys, ascending=ascendings)
        if do_drop:
            if do_drop == "all":
                df = df.drop_duplicates(subset=subset, keep=False)
            else:
                df = df.drop_duplicates(subset=subset, keep="first")
            final_len = len(df)
            if verbose:
                print(
                    f"Dropped {orig_len - final_len} duplicate rows based on '{subset}'"
                )
        df_deduped = df.reset_index(drop=True)
        
        if agg is not None:
            
            df_agg : pd.DataFrame = None
            
            # Handle aggregations:
            for agg_key in agg:
                agg_entry = agg[agg_key]
                field = agg_entry.get("field")
                op = agg_entry.get("op")
                
                # Custom sort information per aggregation in case the user is relying on "first"/"last" agg
                agg_sort_by = _get_sort_by(agg_entry, sort_by)
                
                agg_bys = agg_sort_by.get("bys", [])
                agg_ascendings = agg_sort_by.get("ascendings", [])
                
                if field not in df_in:
                    raise ValueError(f"Field '{field}' not found in DataFrame.")
                
                if agg_bys and agg_ascendings:
                    df_sorted = df_in.sort_values(by=agg_bys, ascending=agg_ascendings)
                else:
                    df_sorted = df_in.copy()
                
                df_result = (
                    df_sorted.groupby(subset)
                    .agg({field: op})
                    .reset_index()
                    .rename(columns={field: agg_key})
                )
                if df_agg is None:
                    df_agg = df_result
                else:
                    df_agg = df_agg.merge(df_result, on=subset, how="outer")
            
            cols_in_common = [col for col in df_deduped if col in df_agg and col not in subset]
            if len(cols_in_common) > 0:
                df_deduped = df_deduped.drop(columns=cols_in_common)
                warnings.warn(f"{len(cols_in_common)} aggregated columns have names that conflict with existing base columns. The base columns have been dropped and overwritten by the aggregated columns.")
            
            # Merge the aggregated results back into the deduped base
            df_result = df_deduped.merge(df_agg, on=subset, how="left")
        else:
            df_result = df_deduped
    else:
        df_result = df_in
    
    the_key = "key_sale" if "key_sale" in df_result else "key"
    
    if the_key in df_result:
        df_final = df_result.sort_values(by=the_key, ascending=True)
    else:
        df_final = df_result
    
    df_final = df_final.reset_index(drop=True)
    
    return df_final


def _merge_dict_of_dfs(
    dataframes: dict[str, pd.DataFrame],
    merge_list: list,
    settings: dict,
    required_key="key",
) -> pd.DataFrame:
    """Merge multiple DataFrames according to merge instructions."""
    merges = []
    s_reconcile = settings.get("data", {}).get("process", {}).get("reconcile", {})

    # Generate instructions for merging, but don't merge just yet
    for entry in merge_list:
        df_id = None
        how = "left"
        on = required_key
        left_on = None
        right_on = None

        payload = {}

        if isinstance(entry, str):
            if entry not in dataframes:
                raise ValueError(f"Merge key '{entry}' not found in dataframes.")
            df_id = entry
        elif isinstance(entry, dict):
            df_id = entry.get("id", None)
            how = entry.get("how", how)
            on = entry.get("on", on)
            left_on = entry.get("left_on", left_on)
            right_on = entry.get("right_on", right_on)
            for key in entry:
                if key not in ["id", "df", "how", "on", "left_on", "right_on"]:
                    payload[key] = entry[key]
        if df_id is None:
            raise ValueError(
                "Merge entry must be either a string or a dictionary with an 'id' key."
            )
        if df_id not in dataframes:
            raise ValueError(f"Merge key '{df_id}' not found in dataframes.")

        payload["id"] = df_id
        payload["df"] = dataframes[df_id]
        payload["how"] = how
        payload["on"] = on
        payload["left_on"] = left_on
        payload["right_on"] = right_on

        merges.append(payload)

    df_merged: pd.DataFrame | None = None
    all_cols = []
    conflicts = {}
    all_suffixes = []

    # Generate suffixes and note conflicts, which we'll resolve further down
    for merge in merges:
        df_id = merge["id"]
        df = merge["df"]
        on = merge["on"]
        how = merge["how"]
        left_on = merge["left_on"]
        right_on = merge["right_on"]
        merge_keys = []
        if on is not None:
            merge_keys = [on] if not isinstance(on, list) else on
        if right_on is not None:
            merge_keys = right_on if isinstance(right_on, list) else [right_on]
        if how == "lat_long":
            merge_keys = ["latitude", "longitude"]

        suffixes = {}
        for col in df.columns.values:
            if col in merge_keys:
                continue
            if col not in all_cols:
                all_cols.append(col)
            else:
                if how != "append":
                    suffixed = f"{col}_{merge['id']}"
                    suffixes[col] = suffixed
                    if col not in conflicts:
                        conflicts[col] = []
                    conflicts[col].append(suffixed)
                    all_suffixes.append(suffixed)
        df = df.rename(columns=suffixes)
        merge["df"] = df

    # Perform the actual merges
    for merge in merges:
        _id = merge["id"]
        df = merge.get("df", None)
        how = merge.get("how", "left")
        on = merge.get("on", required_key)
        left_on = merge.get("left_on", None)
        right_on = merge.get("right_on", None)
        dupes = merge.get("dupes", None)

        if df_merged is None:
            df_merged = df
        elif how == "append":
            df_merged = pd.concat([df_merged, df], ignore_index=True)
        elif how == "lat_long":
            if not (
                isinstance(df_merged, gpd.GeoDataFrame) and "geometry" in df_merged
            ):
                raise ValueError(
                    "Cannot perform lat_long merge against a non-geodataframe. Make sure there is a geodataframe earlier in the merge chain."
                )
            if "latitude" not in df.columns and "longitude" not in df.columns:
                raise ValueError(
                    "Neither 'latitude' nor 'longitude' fields found in dataframe being merged with 'lat_long'"
                )
            if "latitude" not in df.columns:
                raise ValueError(
                    "No 'latitude' field found in dataframe being merged with 'lat_long'"
                )
            if "longitude" not in df.columns:
                raise ValueError(
                    "No 'longitude' field found in dataframe being merged with 'lat_long'"
                )
            # use geolocation to get the right keys
            parcel_id_field = on if on is not None else "key"
            df_with_key = geolocate_point_to_polygon(
                df_merged,
                df,
                lat_field="latitude",
                lon_field="longitude",
                parcel_id_field=parcel_id_field,
            )

            # de-duplicate
            dupe_rows = df_with_key[
                df_with_key.duplicated(subset=[parcel_id_field], keep=False)
            ]
            if len(dupe_rows) > 0:
                if dupes is None:
                    raise ValueError(
                        f"Found {len(dupe_rows)} duplicates in geolocation merge '{_id}' on field '{parcel_id_field}'. But, you have no 'dupes' policy to deal with them. If you're okay with duplicates (such as in a sales dataset), set dupes='allow' in the merge instructions."
                    )
                df_with_key = _handle_duplicated_rows(df_with_key, dupes, verbose=True)

            # merge the dataframes the conventional way
            df_merged = pd.merge(
                df_merged,
                df_with_key,
                how="left",
                on=parcel_id_field,
                suffixes=("", f"_{_id}"),
            )
        else:
            if left_on is not None and right_on is not None:
                # Verify that both columns exist before attempting merge
                if isinstance(left_on, list):
                    for col in left_on:
                        if col not in df_merged.columns:
                            raise ValueError(
                                f"Left merge column '{col}' not found in left dataframe. Available columns: {df_merged.columns.tolist()}"
                            )
                else:
                    if left_on not in df_merged.columns:
                        raise ValueError(
                            f"Left merge column '{left_on}' not found in left dataframe. Available columns: {df_merged.columns.tolist()}"
                        )

                if isinstance(right_on, list):
                    for col in right_on:
                        if col not in df.columns:
                            raise ValueError(
                                f"Right merge column '{col}' not found in right dataframe. Available columns: {df.columns.tolist()}"
                            )
                else:
                    if right_on not in df.columns:
                        raise ValueError(
                            f"Right merge column '{right_on}' not found in right dataframe. Available columns: {df.columns.tolist()}"
                        )

                df_merged = pd.merge(
                    df_merged,
                    df,
                    how=how,
                    left_on=left_on,
                    right_on=right_on,
                    suffixes=("", f"_{_id}"),
                )
            else:
                if on not in df_merged.columns:
                    raise ValueError(
                        f"Merge column '{on}' not found in left dataframe. Available columns: {df_merged.columns.tolist()}"
                    )
                if on not in df.columns:
                    raise ValueError(
                        f"Merge column '{on}' not found in right dataframe. Available columns: {df.columns.tolist()}"
                    )
                df_merged = pd.merge(
                    df_merged, df, how=how, on=on, suffixes=("", f"_{_id}")
                )

        # General case de-duplication
        if on in df_merged:
            dupe_rows = df_merged[df_merged.duplicated(subset=[on], keep=False)]
            if len(dupe_rows) > 0:
                if dupes is None:
                    raise ValueError(
                        f"Found {len(dupe_rows)} duplicates in geolocation merge id='{_id}' how='{how}' on='{on}'. But, you have no 'dupes' policy to deal with them. If you're okay with duplicates (such as in a sales dataset), set dupes='allow' in the merge instructions."
                    )
                df_merged = _handle_duplicated_rows(df_merged, dupes, verbose=True)

    # Reconcile conflicts
    for base_field in s_reconcile:
        df_ids = s_reconcile[base_field]
        # The rules are shared by the universe merge and the sales merge, so one meant for the other merge is
        # skipped here. A name that matches nothing that was loaded is a mistake in the settings.
        if not any(base_field in df.columns for df in dataframes.values()):
            raise ValueError(
                f"Reconciliation field '{base_field}' not found in any of the dataframes."
            )
        unknown = [df_id for df_id in df_ids if df_id not in dataframes]
        if unknown:
            raise ValueError(
                f"Reconciliation rule for '{base_field}' names dataframes that were not loaded: {unknown}"
            )
        if base_field not in all_cols:
            continue
        # Only a dataframe whose copy of the field was renamed has a column to fill from: not one outside this
        # merge, one without the field, or the first one, which keeps the field's own name.
        child_fields = [f"{base_field}_{df_id}" for df_id in df_ids]
        child_fields = [field for field in child_fields if field in conflicts.get(base_field, [])]
        if base_field in conflicts:
            old_child_fields = conflicts[base_field]
            old_child_fields = [
                field for field in old_child_fields if field not in child_fields
            ]
            child_fields = child_fields + old_child_fields
        conflicts[base_field] = child_fields
    for base_field in conflicts:
        if base_field not in df_merged:
            warnings.warn(
                f"Reconciliation field '{base_field}' not found in merged dataframe."
            )
            continue
        child_fields = conflicts[base_field]
        # One clashing frame is enough: its values fill the first frame's blanks (with ">1", a field that only
        # two frames carry kept the first frame's blanks and silently dropped the second's values).
        if len(child_fields) >= 1:
            # TODO: remove this when this becomes default pandas behavior
            old_value = pd.get_option("future.no_silent_downcasting")
            pd.set_option("future.no_silent_downcasting", True)

            df_merged[base_field] = df_merged[base_field].fillna(
                df_merged[child_fields[0]]
            )
            for i in range(1, len(child_fields)):
                df_merged[base_field] = df_merged[base_field].fillna(
                    df_merged[child_fields[i]]
                )
            df_merged = df_merged.drop(columns=child_fields)

            # TODO: remove this when this becomes default pandas behavior
            pd.set_option("future.no_silent_downcasting", old_value)

    # Remove columns used as INGREDIENTS in calculations, but which the user never intends to load directly
    calc_cols = _get_calc_cols(settings, exclude_loaded_fields=True)
    for col in df_merged.columns.values:
        if col in calc_cols:
            df_merged = df_merged.drop(columns=[col])

    # Final checks
    if required_key is not None and required_key not in df_merged:
        raise ValueError(
            f"No '{required_key}' field found in merged dataframe. This field is required. Keys found = {df_merged.columns.values}"
        )
    len_old = len(df_merged)
    df_merged = df_merged.dropna(subset=[required_key])
    len_new = len(df_merged)
    if len_new < len_old:
        warnings.warn(f"Dropped {len_old - len_new} rows due to missing primary key.")

    all_suffixes = [col for col in all_suffixes if col in df_merged]
    df_merged = df_merged.drop(columns=all_suffixes)

    # ensure a clean index:
    df_merged = df_merged.reset_index(drop=True)

    fields_bool = get_fields_boolean(settings)
    fields_num = get_fields_numeric(settings, include_boolean=False)
    fields_cat = get_fields_categorical(settings, include_boolean=False)

    # enforce types post-merge:
    for col in df_merged.columns:
        if col in fields_bool:
            df_merged = _boolify_column_in_df(df_merged, col, "na_false")
        elif col in fields_num:
            df_merged[col] = df_merged[col].astype("Float64")
        elif col in fields_cat:
            if "date" not in col:
                df_merged[col] = df_merged[col].astype("string")

    # drop null keys
    df_merged = df_merged.dropna(subset=[required_key])

    return df_merged


def _write_canonical_splits(sup: SalesUniversePair, settings: dict, verbose: bool=False):
    """Write canonical split keys for sales data to disk."""
    df_sales_in = sup.sales
    df_univ = sup.universe

    if verbose:
        print(f"Write canonical splits...")
        print(f"Sales in = {len(df_sales_in)}")
    
    df_sales = _get_sales(df_sales_in, settings, df_univ=df_univ)
    model_groups = get_model_group_ids(settings, df_sales)
    
    if verbose:
        print(f"Get sales= {len(df_sales)}")
    
    instructions = settings.get("modeling", {}).get("instructions", {})
    test_train_frac = instructions.get("test_train_frac", 0.8)
    random_seed = instructions.get("random_seed", 1337)
    n_folds = int(instructions.get("cv_folds", 5))
    for model_group in model_groups:
        _do_write_canonical_split(
            model_group, df_sales, settings, test_train_frac, random_seed, verbose,
            n_folds=n_folds,
        )


def compute_lookback_test_size(
    test_count: int,
    lb_size: int,
    nlb_size: int,
    floor: int | None = None,
    cap_ratio: float | None = None,
) -> int:
    """Decide how many test sales should come from the lookback period.

    Two constraints:
      - ``cap_ratio``: lookback's test-share is capped at this multiple of the
        non-lookback test-share. This is the upper bound — it prevents the lookback
        period from dominating the test set when other years are available.
      - ``floor``: never less than this many lookback sales in test (capped by what's
        actually available). The floor is a hard minimum: if cap_ratio would otherwise
        push us below floor, floor wins and cap is silently violated. The purpose of
        the floor is to guarantee enough lookback sales for a usable IAAO-style ratio
        study CI.

    The function returns as many lookback sales as cap_ratio and availability allow,
    bumped up to floor if needed. When ``cap_ratio`` is None or there are no
    non-lookback sales to compare against, the cap is disabled and the function falls
    back to ``min(test_count, lb_size)`` — i.e. fill the test set from lookback.
    """
    if test_count <= 0 or lb_size <= 0:
        return 0
    if cap_ratio is None or nlb_size == 0:
        cap_l = test_count  # cap disabled — let availability bind
    else:
        cap_l = int(cap_ratio * test_count * lb_size / (nlb_size + cap_ratio * lb_size))
    n = min(test_count, lb_size, cap_l)
    if floor is not None:
        n = max(n, min(floor, lb_size, test_count))
    return int(n)


def _resolve_strat_fields_improved(
    df: pd.DataFrame, settings: dict, user_override: list | None = None
) -> list[str]:
    """Resolve the stratification field list for improved sales.

    If ``user_override`` is None, defaults to the best-available age field and the
    finished-area field for the locality's area unit. ``sale_year`` is always appended.
    Fields not present in ``df`` are silently dropped.
    """
    if user_override is None:
        unit = area_unit(settings)
        age_field = (
            "bldg_effective_age_years"
            if "bldg_effective_age_years" in df.columns
            else "bldg_age_years"
        )
        area_field = f"bldg_area_finished_{unit}"
        fields = [age_field, area_field]
    else:
        fields = list(user_override)
    if "sale_year" not in fields:
        fields.append("sale_year")
    return [f for f in fields if f in df.columns]


def _build_strat_label(
    df: pd.DataFrame, fields: list[str], n_bins: int = 4
) -> pd.Series | None:
    """Combine multiple fields into a single string label for sklearn ``stratify``.

    Numeric continuous fields (those with more distinct values than ``n_bins``) are
    quantile-binned. Categorical and discrete-numeric fields are used as-is.
    Returns ``None`` if no fields are usable.
    """
    if not fields or len(df) == 0:
        return None
    parts = []
    for f in fields:
        if f not in df.columns:
            continue
        s = df[f]
        if pd.api.types.is_numeric_dtype(s) and s.nunique(dropna=True) > n_bins:
            try:
                binned = pd.qcut(s, q=n_bins, duplicates="drop", labels=False)
            except (ValueError, TypeError):
                parts.append(s.astype(str))
                continue
            parts.append(binned.fillna(-1).astype(int).astype(str))
        else:
            parts.append(s.astype(str))
    if not parts:
        return None
    label = parts[0]
    for p in parts[1:]:
        label = label + "_" + p
    return label


def _stratified_test_sample(
    df: pd.DataFrame,
    n_test: int,
    random_seed: int,
    strat_fields: list[str] | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sklearn-backed stratified split, with graceful degradation when strata are too thin.

    Returns ``(train_part, test_part)``. If ``n_test`` is 0 or there's nothing to draw
    from, returns the input as train and an empty test. If a stratum has fewer than
    2 samples, the most-granular field is dropped and stratification retried.
    """
    if n_test <= 0:
        return df, df.iloc[:0]
    if len(df) == 0:
        return df, df.iloc[:0]
    if n_test >= len(df):
        return df.iloc[:0], df

    fields = list(strat_fields) if strat_fields else []
    while True:
        strat = _build_strat_label(df, fields) if fields else None
        if strat is None or strat.value_counts().min() >= 2:
            try:
                return train_test_split(
                    df,
                    test_size=n_test,
                    stratify=strat,
                    random_state=random_seed,
                )
            except ValueError:
                pass
        if not fields:
            return train_test_split(df, test_size=n_test, random_state=random_seed)
        fields = fields[:-1]


def _three_tier_split(
    df: pd.DataFrame,
    test_count: int,
    look_back_days: int,
    floor: int | None,
    cap_ratio: float | None,
    strat_fields: list[str] | None,
    random_seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split one stratum (typically vacant or improved) into test/train using three tiers.

    Tier 1: all post-valuation sales go to test (no training leakage).
    Tier 2: sample from the lookback window using the floor/cap_ratio rule.
    Tier 3: fill any remaining test slots from pre-lookback sales, stratified.
    The training set is everything *not* in test, except post-valuation sales (which
    never train).
    """
    if len(df) == 0:
        return df.iloc[:0], df.iloc[:0]

    df_post = df[df["sale_age_days"].lt(0)]
    df_lb = df[
        df["sale_age_days"].le(look_back_days) & df["sale_age_days"].ge(0)
    ]
    df_pre = df[df["sale_age_days"].gt(look_back_days)]

    test_parts: list[pd.DataFrame] = []
    train_parts: list[pd.DataFrame] = []

    # Tier 1: post-val to test (no leakage)
    test_parts.append(df_post)
    remaining = max(0, test_count - len(df_post))

    # Tier 2: lookback (capped by floor/cap_ratio)
    n_lb = compute_lookback_test_size(
        remaining, len(df_lb), len(df_pre), floor, cap_ratio
    )
    lb_train, lb_test = _stratified_test_sample(df_lb, n_lb, random_seed, strat_fields)
    train_parts.append(lb_train)
    test_parts.append(lb_test)
    remaining = test_count - sum(len(p) for p in test_parts)

    # Tier 3: pre-lookback (random stratified fill)
    pre_train, pre_test = _stratified_test_sample(
        df_pre, remaining, random_seed, strat_fields
    )
    train_parts.append(pre_train)
    test_parts.append(pre_test)

    df_test = pd.concat(test_parts) if test_parts else df.iloc[:0]
    df_train = pd.concat(train_parts) if train_parts else df.iloc[:0]
    return df_test, df_train


def _perform_canonical_split(
    model_group: str,
    df_sales_in: pd.DataFrame,
    settings: dict,
    test_train_fraction: float = 0.8,
    random_seed: int = 1337,
    verbose : bool = False
):
    """Perform a canonical split of the sales DataFrame for a given model group into test
    and training sets.
    """

    # High level goals
    # 1. Split the sales data into a TRAINING and a TEST set
    # 2. Maintain uniformity of sample size across VACANT and IMPROVED sales
    # 3. TEST set details:
    #   - sales no older than the lookback period (typically one year, user-configurable)
    #   - favor post-valuation-date sales if available
    #   - aim to be 20% of total sales (user-configurable). Exception: if we have more post-valuation sales, use them all for test
    #   - if not enough sales in the post-valuation period to hit 20%, use lookback period sales to fill
    #   - if not enough sales in the lookback period to hit 20%, use all pre-valuation sales to fill
    #   - sample randomly whenever possible
    # 4. TRAINING set details:
    #   - whatever is not in the TEST set
    #   - never use post-valuation-date sales, even if there's some left over
    #   - aim to be 80% of total sales
    
    if verbose:
        print("")
        print(f"Making canonical test/train split for model group {model_group}...")
    
    rs = settings.get("analysis", {}).get("ratio_study", {})
    look_back_years = rs.get("look_back_years", 1)

    # Per-model-group window: this is where each group narrows to its own use_sales_from
    # (the cleaning/clip stages kept the widest floor). Falls back to the default/global
    # window when no per-group override is configured.
    from openavmkit.utilities.settings import resolve_use_sales_from
    use_sales_from_impr, use_sales_from_vacant = resolve_use_sales_from(settings, model_group=model_group)

    val_date = get_valuation_date(settings)

    # Look back N years BEFORE the valuation date
    look_back_date = val_date - pd.DateOffset(years=look_back_years)

    # Get that time in terms of days (positive = days before the valuation date)
    look_back_days = (val_date - look_back_date).days

    # Get our sales dataframe for this model group and split it into vacant and improved sales
    df = df_sales_in[df_sales_in["model_group"].eq(model_group)].copy()

    # Apply per-type ``use_sales_from`` thresholds. Improved and vacant sales
    # often need different cutoffs (e.g. tight 3-year ratio-study window on
    # improved, looser window on vacant when the W2 pool is thin).
    if use_sales_from_impr is not None or use_sales_from_vacant is not None:
        is_vac = df["vacant_sale"].fillna(False)
        keep = pd.Series(True, index=df.index)
        if use_sales_from_impr is not None:
            keep &= is_vac | df["sale_year"].ge(use_sales_from_impr)
        if use_sales_from_vacant is not None:
            keep &= ~is_vac | df["sale_year"].ge(use_sales_from_vacant)
        df = df[keep]
    
    df_v = get_vacant_sales(df, settings)
    df_i = df.drop(df_v.index)
    
    df_check = df[df["vacant_sale"].eq(True)]

    df_v_pre_val = df_v[
        df_v["sale_age_days"].ge(0)
    ]  # Positive sale_age_days indicates days BEFORE the valuation date
    df_i_pre_val = df_i[df_i["sale_age_days"].ge(0)]
    
    # Find sales that occurred on or after the look_back_date (i.e., within 1 year of the valuation date, but not after it)
    df_v_look_back = df_v[
        df_v["sale_age_days"].le(look_back_days) & (df_v["sale_age_days"].ge(0))
    ]
    df_i_look_back = df_i[
        df_i["sale_age_days"].le(look_back_days) & (df_i["sale_age_days"].ge(0))
    ]

    # Find sales that occurred AFTER the valuation date
    # These will also be candidates for the holdout set
    df_v_post_val = df_v[
        df_v["sale_age_days"].lt(0)
    ]  # Negative sale_age_days indicates days AFTER the valuation date
    df_i_post_val = df_i[df_i["sale_age_days"].lt(0)]
    
    count_v = len(df_v)
    count_i = len(df_i)
    count_pre_val_v = len(df_v_pre_val)
    count_pre_val_i = len(df_i_pre_val)
    count_post_val_v = len(df_v_post_val)
    count_post_val_i = len(df_i_post_val)
    count_look_back_v = len(df_v_look_back)
    count_look_back_i = len(df_i_look_back)

    if verbose:
        print("All:")
        print(f"--> Vacant  : {count_v}")
        print(f"--> Improved: {count_i}")
        print("Pre-valuation: ")
        print(f"--> Vacant  : {count_pre_val_v}")
        print(f"--> Improved: {count_pre_val_i}") 
        print(f"Post-valuation: ")
        print(f"--> Vacant    : {count_post_val_v}")
        print(f"--> Improved  : {count_post_val_v}")
        print(f"In look back period: ")
        print(f"--> Vacant    : {count_look_back_v}")
        print(f"--> Improved  : {count_look_back_i}")
        print("")

    test_share = 1.0 - test_train_fraction

    # How many test sales we need overall, and split between V and I to honor each stratum's share.
    test_set_count = int(np.ceil(len(df) * test_share))
    test_set_count_v = int(np.ceil(len(df_v) * test_share))
    test_set_count_i = test_set_count - test_set_count_v

    np.random.seed(random_seed)

    instr = settings.get("modeling", {}).get("instructions", {})
    # Defaults aim at a useful ratio-study holdout: floor=15 ensures enough lookback
    # sales in test for valid IAAO-style CIs; cap_ratio=2.0 prevents the lookback
    # period from being more than 2x overrepresented in test versus other years.
    # Set either to None to disable the constraint. The fill rule is "take as many
    # lookback sales as cap and availability allow, never below floor."
    cfg_floor = instr.get("test_lookback_floor", 15)
    cfg_cap_ratio = instr.get("test_lookback_cap_ratio", 2.0)
    cfg_strat_improved = instr.get("test_strat_fields_improved", None)

    # V gets stratified by sale_year only; I gets the resolved field list (defaults to
    # age + finished-area + sale_year).
    strat_fields_v = [f for f in ["sale_year"] if f in df_v.columns]
    strat_fields_i = _resolve_strat_fields_improved(df_i, settings, cfg_strat_improved)

    df_v_test, df_v_train = _three_tier_split(
        df_v,
        test_set_count_v,
        look_back_days,
        floor=cfg_floor,
        cap_ratio=cfg_cap_ratio,
        strat_fields=strat_fields_v,
        random_seed=random_seed,
    )
    df_i_test, df_i_train = _three_tier_split(
        df_i,
        test_set_count_i,
        look_back_days,
        floor=cfg_floor,
        cap_ratio=cfg_cap_ratio,
        strat_fields=strat_fields_i,
        random_seed=random_seed,
    )

    df_test = pd.concat([df_v_test, df_i_test]).reset_index(drop=True)
    df_train = pd.concat([df_v_train, df_i_train]).reset_index(drop=True)
    
    df_v_test_look_back = df_v_test[
        df_v_test["sale_age_days"].le(look_back_days) & 
        df_v_test["sale_age_days"].ge(0)
    ]
    
    df_i_test_look_back = df_i_test[
        df_i_test["sale_age_days"].le(look_back_days) & 
        df_i_test["sale_age_days"].ge(0)
    ]
    
    df_v_train_look_back = df_v_train[
        df_v_train["sale_age_days"].le(look_back_days) & 
        df_v_train["sale_age_days"].ge(0)
    ]
    
    df_i_train_look_back = df_i_train[
        df_i_train["sale_age_days"].le(look_back_days) & 
        df_i_train["sale_age_days"].ge(0)
    ]     
    
    if verbose:
        print(f"--> Test set       : {len(df_test)}")
        print(f"------> Vacant     : {len(df_v_test)}")
        print(f"------> Improved   : {len(df_i_test)}")
        print(f"----> In lookback")
        print(f"------> Vacant     : {len(df_v_test_look_back)}")
        print(f"------> Improved   : {len(df_i_test_look_back)}")
        
        print(f"--> Train set      : {len(df_train)}")
        print(f"------> Vacant     : {len(df_v_train)}")
        print(f"------> Improved   : {len(df_i_train)}")
        print(f"----> In lookback")
        print(f"-------> Vacant    : {len(df_v_train_look_back)}")
        print(f"-------> Improved  : {len(df_i_train_look_back)}")
    
        keys_v_test = len(df_v_test["key_sale"].unique())
        keys_i_test = len(df_i_test["key_sale"].unique())
        keys_v_train = len(df_v_train["key_sale"].unique())
        keys_i_train = len(df_i_train["key_sale"].unique())
        
        print(f"")
        print(f"Unique keys:")
        print(f"Test set:")
        print(f"--> Vacant  : {keys_v_test}")
        print(f"--> Improved: {keys_i_test}")
        print(f"Train set:")
        print(f"--> Vacant  : {keys_v_train}")
        print(f"--> Improved: {keys_i_train}")
        
    
    return df_test, df_train


def _assign_grouped_folds(
    df: pd.DataFrame,
    n_folds: int,
    random_seed: int,
    strat_fields: list[str] | None,
) -> pd.Series:
    """Assign each row of ``df`` to one of ``n_folds`` folds, grouped by parcel ``key``.

    All sales of a given parcel (``key``) land in the same fold — folding by ``key_sale``
    would let a repeat-sale parcel appear in both a fold's train and its holdout, an
    entity-level training leak (and the AVM's generalization target is the parcel, not the
    transaction). Folds are also stratified on ``strat_fields`` (via a combined label) for
    metric stability, but stratification is the negotiable part: when strata are too thin
    for ``StratifiedGroupKFold`` the most-granular field is dropped and it retries,
    ultimately degrading to plain ``GroupKFold``. Grouping is never dropped.

    Returns an integer fold-index Series aligned to ``df.index`` (values 0..n_splits-1).
    """
    folds = pd.Series(-1, index=df.index, dtype=int)
    if len(df) == 0:
        return folds

    groups = df["key"].astype(str).values
    n_groups = len(np.unique(groups))
    # Can't make more folds than we have parcels.
    n_splits = min(n_folds, n_groups)
    if n_splits < 2:
        folds[:] = 0
        return folds

    def _group_kfold():
        splitter = GroupKFold(n_splits=n_splits)
        for fold_idx, (_, holdout_pos) in enumerate(splitter.split(df, None, groups)):
            folds.iloc[holdout_pos] = fold_idx
        return folds

    fields = list(strat_fields) if strat_fields else []
    while True:
        label = _build_strat_label(df, fields) if fields else None
        if label is None:
            return _group_kfold()
        try:
            splitter = StratifiedGroupKFold(
                n_splits=n_splits, shuffle=True, random_state=random_seed
            )
            for fold_idx, (_, holdout_pos) in enumerate(
                splitter.split(df, label, groups)
            ):
                folds.iloc[holdout_pos] = fold_idx
            return folds
        except ValueError:
            # A stratum was too thin for this many splits — drop the most granular field
            # and retry. Grouping (the leakage guarantee) is preserved throughout.
            if not fields:
                return _group_kfold()
            fields = fields[:-1]


def _perform_canonical_folds(
    model_group: str,
    df_sales_in: pd.DataFrame,
    settings: dict,
    n_folds: int = 5,
    random_seed: int = 1337,
    verbose: bool = False,
) -> pd.DataFrame:
    """Assign parcel-grouped, stratified CV folds for one model group.

    Returns a DataFrame with columns ``key_sale``, ``key``, ``fold``, ``train_eligible``.
    Post-valuation sales (``sale_age_days < 0``) never train under any scenario, so they get
    ``train_eligible=False`` and ``fold=-1`` — they are covered in the holdout report via the
    full-refit (Phase 2) model, not via the fold models. The three-tier temporal balancing
    the single-split path uses is unnecessary here: every trainable sale lands in the holdout
    exactly once (100% coverage), so the "enough recent sales in test" floor is automatic.
    """
    if verbose:
        print(f"\nMaking canonical {n_folds}-fold CV split for model group {model_group}...")

    from openavmkit.utilities.settings import resolve_use_sales_from
    use_sales_from_impr, use_sales_from_vacant = resolve_use_sales_from(
        settings, model_group=model_group
    )

    df = df_sales_in[df_sales_in["model_group"].eq(model_group)].copy()
    df = _boolify_column_in_df(df, "vacant_sale", "na_false")

    # Apply per-type use_sales_from thresholds (mirrors _perform_canonical_split).
    if use_sales_from_impr is not None or use_sales_from_vacant is not None:
        is_vac = df["vacant_sale"].fillna(False)
        keep = pd.Series(True, index=df.index)
        if use_sales_from_impr is not None:
            keep &= is_vac | df["sale_year"].ge(use_sales_from_impr)
        if use_sales_from_vacant is not None:
            keep &= ~is_vac | df["sale_year"].ge(use_sales_from_vacant)
        df = df[keep]

    # Post-valuation sales never train.
    is_post_val = df["sale_age_days"].lt(0)
    df_trainable = df[~is_post_val].copy()
    df_post = df[is_post_val].copy()

    # Combined stratification label: vacancy flag + the improved strat fields (which append
    # sale_year). Folding V/I into one label (rather than splitting into separate V/I streams)
    # keeps a parcel that sold both vacant and improved from splitting across streams. Vacant
    # rows have null age/area — _build_strat_label bins those to -1.
    instr = settings.get("modeling", {}).get("instructions", {})
    strat_fields = ["vacant_sale"] + _resolve_strat_fields_improved(
        df_trainable, settings, instr.get("test_strat_fields_improved", None)
    )
    strat_fields = [f for f in strat_fields if f in df_trainable.columns]

    fold_idx = _assign_grouped_folds(df_trainable, n_folds, random_seed, strat_fields)

    # Diagnostic: repeat-sale parcels are exactly where parcel-grouping matters.
    if len(df_trainable) > 0 and verbose:
        per_parcel = df_trainable.groupby("key")["key_sale"].nunique()
        n_repeat = int((per_parcel > 1).sum())
        print(
            f"--> {len(df_trainable)} trainable sales across {len(per_parcel)} parcels; "
            f"{n_repeat} parcel(s) have >1 trainable sale "
            f"({'grouping is active' if n_repeat else 'grouping is a no-op'})."
        )

    out_trainable = pd.DataFrame({
        "key_sale": df_trainable["key_sale"].astype(str).values,
        "key": df_trainable["key"].astype(str).values,
        "fold": fold_idx.values,
        "train_eligible": True,
    })
    out_post = pd.DataFrame({
        "key_sale": df_post["key_sale"].astype(str).values,
        "key": df_post["key"].astype(str).values,
        "fold": -1,
        "train_eligible": False,
    })
    result = pd.concat([out_trainable, out_post], ignore_index=True)

    if verbose and len(out_trainable) > 0:
        counts = out_trainable["fold"].value_counts().sort_index()
        print(f"--> fold sizes (trainable): {counts.to_dict()}; post-val: {len(out_post)}")

    return result


def _read_provided_test_keys(filename: str) -> set:
    """Read a user-supplied set of test (holdout) sale keys from ``in/<filename>``.

    The file is a CSV; the ``key_sale`` column is used if present, otherwise the first
    column. Values are returned as a set of strings. See ``modeling.instructions.test_keys_file``.
    """
    path = f"in/{filename}"
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"modeling.instructions.test_keys_file is set but '{path}' was not found."
        )
    df = pd.read_csv(path)
    col = "key_sale" if "key_sale" in df.columns else df.columns[0]
    return set(df[col].astype(str))


def _do_write_canonical_split(
    model_group: str,
    df_sales_in: pd.DataFrame,
    settings: dict,
    test_train_fraction: float = 0.8,
    random_seed: int = 1337,
    verbose: bool = False,
    n_folds: int = 1,
):
    """Write the canonical split keys (train and test) for a given model group to disk.
    Also performs outlier detection on training data if enabled in settings.

    When ``n_folds > 1`` (and no user-provided ``test_keys_file``), writes parcel-grouped
    CV fold assignments to ``folds.csv`` instead of the single train/test split. The
    ``test_keys_file`` assessor path always uses the single split (it pins a specific
    holdout that CV would violate).
    """
    instr = settings.get("modeling", {}).get("instructions", {})
    test_keys_file = instr.get("test_keys_file")

    outpath = f"out/models/{model_group}/_data"
    os.makedirs(outpath, exist_ok=True)

    if n_folds and n_folds > 1 and not test_keys_file:
        folds_df = _perform_canonical_folds(
            model_group, df_sales_in, settings, n_folds, random_seed, verbose
        )
        folds_df.to_csv(f"{outpath}/folds.csv", index=False)
        return

    if test_keys_file:
        # The user supplied their own holdout. This is the "I am the assessor and I know
        # which sales were held out of my roll" case: the provided keys define the test
        # set so that both openavmkit and the assessor are scored on the same, genuinely
        # held-out sales. Training = everything else for this model group, minus
        # post-valuation sales (which never train, regardless of the split source).
        provided = _read_provided_test_keys(test_keys_file)
        mg_sales = df_sales_in[df_sales_in["model_group"].eq(model_group)]
        in_test = mg_sales["key_sale"].astype(str).isin(provided)
        is_post_val = mg_sales["sale_age_days"].lt(0)
        test_keys = mg_sales.loc[in_test, "key_sale"].values
        train_keys = mg_sales.loc[~in_test & ~is_post_val, "key_sale"].values
        if verbose:
            print(
                f"Using user-provided test keys from in/{test_keys_file}: "
                f"{len(test_keys)} test / {len(train_keys)} train for {model_group}"
            )
    else:
        # Get initial split
        df_test, df_train = _perform_canonical_split(
            model_group, df_sales_in, settings, test_train_fraction, random_seed, verbose
        )

        # Get initial keys
        train_keys = df_train["key_sale"].values
        test_keys = df_test["key_sale"].values

    # Create output directory and save keys
    outpath = f"out/models/{model_group}/_data"
    os.makedirs(outpath, exist_ok=True)
    pd.DataFrame({"key_sale": train_keys}).to_csv(
        f"{outpath}/train_keys.csv", index=False
    )
    pd.DataFrame({"key_sale": test_keys}).to_csv(
        f"{outpath}/test_keys.csv", index=False
    )



def read_split_keys(model_group: str):
    """Read the train and test split keys for a model group from disk.

    Parameters
    ----------
    model_group : str
        The model group, as named in ``out/models/``.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        ``(test_keys, train_keys)``: the ``key_sale`` of each sale in the test and the training set, as strings.

    In CV mode (`cv_folds > 1`) `_do_write_canonical_split` writes `folds.csv` instead of
    `train_keys.csv` / `test_keys.csv`, so we fall back to the fold file and collapse it to
    the same single split Phase 2 of `run_one_model_cv` uses: train = all trainable sales,
    test = post-valuation sales (which never train). Callers that need genuine per-fold
    membership must use `_read_fold_keys` directly — see `_enrich_sup_spatial_lag_for_model_group`,
    which builds its neighbor surface out-of-fold precisely because this collapsed split
    would otherwise let a fold's holdout sale feed its own spatial lag.

    Returns empty arrays (with a warning) when neither file exists — happens for
    model groups that have sales records but no `valid_sale=True` rows, so
    `_write_canonical_splits` skips them. Callers either union keys across
    model groups (where empty contributes nothing) or feed into the existing
    "< 15 sales" skip path in `run_one_model`.
    """
    path = f"out/models/{model_group}/_data"
    train_path = f"{path}/train_keys.csv"
    test_path = f"{path}/test_keys.csv"
    if not os.path.exists(train_path) or not os.path.exists(test_path):
        fold_data = _read_fold_keys(model_group)
        if fold_data is not None:
            train_keys = np.asarray(fold_data["train_all"], dtype=str)
            test_keys = np.asarray(fold_data["post_val"], dtype=str)
            return test_keys, train_keys
        warnings.warn(f"No split keys found for model group: {model_group} (returning empty)")
        return np.array([], dtype=str), np.array([], dtype=str)
    train_keys = pd.read_csv(train_path)["key_sale"].astype(str).values
    test_keys = pd.read_csv(test_path)["key_sale"].astype(str).values
    return test_keys, train_keys


def _read_fold_keys(model_group: str):
    """Read parcel-grouped CV fold assignments for a model group from disk.

    Returns ``None`` when no ``folds.csv`` exists (e.g. legacy single-split mode, or a model
    group skipped for lack of valid sales). Otherwise returns a dict:

      - ``n_folds``: number of folds actually assigned
      - ``folds``: list of ``(holdout_keys, train_keys)`` per fold, where ``train_keys`` are
        all trainable sales NOT in this fold's holdout (post-val already excluded)
      - ``train_all``: all trainable sale keys (post-val excluded) — Phase-2 training set
      - ``post_val``: post-valuation sale keys (never train; scored by the Phase-2 model)
      - ``key_to_fold``: parcel ``key`` -> fold index, for trainable parcels only. Folds are
        parcel-grouped, so this is well-defined. Used by out-of-fold feature engineering
        (see ``_enrich_sup_spatial_lag_for_model_group``).
    """
    path = f"out/models/{model_group}/_data/folds.csv"
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    df["key_sale"] = df["key_sale"].astype(str)
    # train_eligible may round-trip through CSV as bool or "True"/"False" string.
    te = df["train_eligible"]
    if te.dtype != bool:
        te = te.astype(str).str.strip().str.lower().isin(["true", "1"])
    trainable = df[te]
    post_val = df.loc[~te, "key_sale"].values
    train_all = trainable["key_sale"].values
    fold_ids = sorted(int(f) for f in trainable["fold"].unique())
    folds = []
    for f in fold_ids:
        holdout_keys = trainable.loc[trainable["fold"] == f, "key_sale"].values
        train_keys = trainable.loc[trainable["fold"] != f, "key_sale"].values
        folds.append((holdout_keys, train_keys))
    key_to_fold = dict(
        zip(trainable["key"].astype(str).values, trainable["fold"].astype(int).values)
    )
    return {
        "n_folds": len(fold_ids),
        "folds": folds,
        "train_all": train_all,
        "post_val": post_val,
        "key_to_fold": key_to_fold,
    }


def _tag_model_groups_sup(
    sup: SalesUniversePair, settings: dict, verbose: bool = False
):
    """Tag model groups for both sales and universe DataFrames based on settings.

    Hydrates sales data and assigns model groups to parcels and sales by applying filters
    from settings. Also prints summary statistics if verbose is True.
    """
    df_sales = sup["sales"].copy()
    df_univ = sup["universe"].copy()
    df_sales_hydrated = get_hydrated_sales_from_sup(sup)
    mg = settings.get("modeling", {}).get("model_groups", {})

    print(f"Len univ before = {len(df_univ)}")
    print(f"Len sales before = {len(df_sales)} after = {len(df_sales_hydrated)}")
    print(f"Overall")
    print(f"--> {len(df_univ):,} parcels")
    print(f"--> {len(df_sales):,} sales")

    df_univ["model_group"] = None
    df_sales_hydrated["model_group"] = None
    
    if not mg:
        raise ValueError("You must define at least one model group in settings.modeling.model_groups!")
    
    for mg_id in mg:
        # only apply model groups to parcels that don't already have one
        idx_no_model_group = df_univ["model_group"].isnull()
        entry = mg[mg_id]
        _filter = entry.get("filter", [])

        if len(_filter) == 0:
            raise ValueError(
                "No 'filter' entry found for model group '{mg_id}'. Check your spelling!"
            )

        univ_index = resolve_filter(df_univ, _filter)
        df_univ.loc[idx_no_model_group & univ_index, "model_group"] = mg_id

        idx_no_model_group = df_sales_hydrated["model_group"].isnull()
        sales_index = resolve_filter(df_sales_hydrated, _filter)
        df_sales_hydrated.loc[idx_no_model_group & sales_index, "model_group"] = mg_id

    os.makedirs("out/look", exist_ok=True)

    if not isinstance(df_univ, gpd.GeoDataFrame):
        df_univ = gpd.GeoDataFrame(df_univ, geometry="geometry")
    df_univ.to_parquet("out/look/tag-univ-0.parquet")

    if not isinstance(df_univ, gpd.GeoDataFrame):
        df_univ = gpd.GeoDataFrame(df_univ, geometry="geometry")
    df_univ.to_parquet("out/look/tag-univ-0.parquet", engine="pyarrow")
    old_model_group = df_univ[["key", "model_group"]]

    for mg_id in mg:
        entry = mg[mg_id]
        print(f"Assigning model group {mg_id}...")
        common_area = entry.get("common_area", False)
        print("common_area --> ", common_area)
        if not common_area:
            continue
        print(f"Assigning common areas for model group {mg_id}...")
        common_area_filters: list | None = None
        if isinstance(common_area, list):
            common_area_filters = common_area
        print(f"common area filters = {common_area_filters}")
        df_univ = _assign_modal_model_group_to_common_area(
            df_univ, mg_id, common_area_filters
        )

    df_univ.to_parquet("out/look/tag-univ-1.parquet", engine="pyarrow")
    index_changed = ~old_model_group["model_group"].eq(df_univ["model_group"])
    rows_changed = df_univ[index_changed]
    print(f" --> {len(rows_changed)} parcels had their model group changed.")

    # TODO: fix this
    # Update sales for any rows that changed due to common area assignment
    # df_sales = combine_dfs(df_sales, rows_changed, df2_stomps=True, index="key")

    for mg_id in mg:
        entry = mg[mg_id]
        name = entry.get("name", mg_id)
        _filter = entry.get("filter", [])
        univ_index = resolve_filter(df_univ, _filter)
        sales_index = resolve_filter(df_sales_hydrated, _filter)
        if verbose:
            valid_sales_index = sales_index & df_sales_hydrated["valid_sale"].eq(True)
            improved_sales_index = (
                sales_index
                & valid_sales_index
                & ~df_sales_hydrated["vacant_sale"].eq(True)
            )
            vacant_sales_index = (
                sales_index
                & valid_sales_index
                & df_sales_hydrated["vacant_sale"].eq(True)
            )
            print(f"{name}")
            print(f"--> {univ_index.sum():,} parcels")
            print(f"--> {valid_sales_index.sum():,} sales")
            print(f"----> {improved_sales_index.sum():,} improved sales")
            print(f"----> {vacant_sales_index.sum():,} vacant sales")
    df_univ.loc[df_univ["model_group"].isna(), "model_group"] = "UNKNOWN"
    sup.set("universe", df_univ)
    sup.set("sales", df_sales)
    return sup


def _assign_modal_model_group_to_common_area(
    df_univ_in: gpd.GeoDataFrame,
    model_group_id: str,
    common_area_filters: list | None = None,
) -> gpd.GeoDataFrame:
    """Assign the modal model_group of parcels inside an enveloping "COMMON AREA" parcel
    to that parcel.
    """
    df_univ = df_univ_in.copy()

    # Ensure geometry column is set
    if df_univ.geometry.name is None:
        raise ValueError("GeoDataFrame must have a geometry column.")

    # Reduce df_univ to ONLY those parcels that have holes in them:
    df = _identify_parcels_with_holes(df_univ)

    print(f" {len(df)} parcels with holes found.")
    df.to_parquet("out/look/common_area-0-holes.parquet", engine="pyarrow")
    df["has_holes"] = True

    if common_area_filters is not None:
        df_extra = select_filter(df_univ, common_area_filters).copy()
        df_extra["is_common_area"] = True
        print(f" {len(df_extra)} extra parcels found.")
        df = pd.concat([df, df_extra], ignore_index=True)
        # drop duplicate keys:
        df = df.drop_duplicates(subset="key")

    print(f" {len(df)} potential COMMON AREA parcels found.")
    df.to_parquet("out/look/common_area-1-common_area.parquet", engine="pyarrow")

    print(
        f"Assigning modal model_group to {len(df)}/{len(df_univ_in)} potential parcels..."
    )

    df["modal_tagged"] = None

    # Iterate over COMMON AREA parcels
    for idx, row in df.iterrows():
        # Get the envelope of the COMMON AREA parcel
        common_area_geom = row.geometry
        common_area_gs = gpd.GeoSeries([common_area_geom], crs=df.crs)
        common_area_envelope_geom = common_area_geom.envelope
        common_area_envelope_gs = gpd.GeoSeries([common_area_envelope_geom], crs=df.crs)

        geom = common_area_geom.buffer(0)
        if geom.geom_type == "Polygon":
            outer_polygon = Polygon(geom.exterior)
        elif geom.geom_type == "MultiPolygon":
            outer_polygons = [Polygon(poly.exterior) for poly in geom.geoms]
            outer_polygon = unary_union(outer_polygons)
        else:
            raise ValueError("Geometry must be a Polygon or MultiPolygon")
        # outer_polygon_gs = gpd.GeoSeries([outer_polygon], crs=df.crs)

        # Find parcels wholly inside the COMMON AREA envelope
        inside_parcels = df_univ_in[
            df_univ_in.geometry.within(common_area_envelope_geom)
        ].copy()

        # buffer 0 on inside parcel geometry
        inside_parcels["geometry"] = inside_parcels["geometry"].apply(
            lambda g: g.buffer(0)
        )

        count1 = len(inside_parcels)

        # Exclude the COMMON AREA parcel itself (if it is in df_univ)
        inside_parcels = inside_parcels[
            ~inside_parcels.geometry.apply(lambda g: g.equals(common_area_geom))
        ]
        count2 = len(inside_parcels)

        # Optionally use a tiny negative buffer to avoid boundary issues

        # Exclude parcels that are not wholly inside the COMMON AREA parcel (not just the envelope bounding box):
        if isinstance(outer_polygon, np.ndarray):
            if outer_polygon.size == 1:
                outer_polygon = outer_polygon[0]
            else:
                # If there are multiple elements, combine them into one geometry
                outer_polygon = unary_union(list(outer_polygon))
            print("outer_polygon type:", type(outer_polygon))
        inside_parcels = inside_parcels[
            inside_parcels.geometry.centroid.within(outer_polygon)
        ]
        count3 = len(inside_parcels)

        print(
            f" {idx} --> {count1} parcels inside the envelope, {count2} after excluding the COMMON AREA, {count3} after excluding those not wholly inside the COMMON AREA"
        )

        # If it's empty, continue:
        if inside_parcels.empty:
            continue

        # Check that at least one of the inside_parcels matches the target model_group_id, otherwise continue:
        if not inside_parcels["model_group"].eq(model_group_id).any():
            continue

        # Determine the modal model_group value
        modal_model_group = inside_parcels["model_group"].value_counts().index[0]
        if modal_model_group is not None and modal_model_group != "":
            print(
                f" {idx} --> modal model group = {modal_model_group} for {len(inside_parcels)} inside parcels"
            )
            # Apply the modal model_group to the COMMON AREA parcel
            df.at[idx, "model_group"] = modal_model_group
            df.at[idx, "modal_tagged"] = True
        else:
            print(
                f" {idx} --> XXX modal model group is {modal_model_group} for {len(inside_parcels)} inside parcels"
            )

    df.to_parquet("out/look/common_area-2-tagged.parquet", engine="pyarrow")
    df_return = df_univ_in.copy()
    # Update and return df_univ
    df_return = combine_dfs(
        df_return, df[["key", "model_group"]], df2_stomps=True, index="key"
    )
    df_return.to_parquet("out/look/common_area-3-return.parquet", engine="pyarrow")
    return df_return


def _clean_series(series: pd.Series) -> pd.Series:
    """Clean a pandas Series by converting to lowercase, replacing spaces with
    underscores, and removing special characters.
    """
    # Convert to string if not already
    series = series.astype(str)

    # Convert to lowercase
    series = series.str.lower()

    # Replace spaces and special characters with underscores
    series = series.str.replace(r"[^a-z0-9]", "_", regex=True)

    # Replace multiple underscores with single underscore
    series = series.str.replace(r"_+", "_", regex=True)

    # Remove leading/trailing underscores
    series = series.str.strip("_")

    return series


def _process_permits_univ(
    df_in: pd.DataFrame,
    df_permits: pd.DataFrame,
    s_permits: dict,
    settings: dict,
    verbose: bool = False,
):
    """Enrich the parcel universe with demolition and renovation permit history.

    This is the universe-frame counterpart to :func:`_process_permits_sales`. Where the
    sales version asks each question relative to a *sale date*, this version asks it
    relative to the *valuation date*: permits dated on or after the valuation date are
    ignored, because the universe describes what each parcel looks like as of that date.

    Adds the following columns to ``df_in``:

    - ``last_permit_was_teardown`` -- True if the parcel's most recent permit on or
      before the valuation date was a demolition permit.
    - ``demo_date`` -- the date of that demolition permit, NaT when the last permit was
      not a teardown or the parcel has no qualifying permits.
    - ``is_renovated``, ``reno_date``, ``days_to_reno``, ``renovation_num``,
      ``renovation_txt`` -- the most significant, then most recent, renovation on or
      before the valuation date.
    - ``bldg_effective_year_built`` -- only when ``calc_effective_age`` is set.

    ``days_to_reno`` is negative (renovation precedes the valuation date), matching the
    sales path's sign convention.
    """
    calc_effective_age = s_permits.get("calc_effective_age", False)
    valuation_date = get_valuation_date(settings)

    df_univ = df_in.copy()

    # We might have multiple permits per key. We have multiple questions to answer:

    # =========================================================================================#
    #                              Process teardown universe                                   #
    # =========================================================================================#

    # 1. Was the most recent permit for this parcel a demolition permit?
    if "is_teardown" in df_permits:
        df_u = df_in[["key"]].copy()

        df_permits_dated = df_permits.rename(columns={"date": "permit_date"})
        df_u = df_u.merge(df_permits_dated, on="key", how="left")
        df_u["valuation_date"] = valuation_date
        # Ignore permits dated on or after the valuation date -- as of the valuation
        # date they have not happened yet.
        df_u.loc[df_u["permit_date"].ge(df_u["valuation_date"]), "permit_date"] = pd.NaT
        # A row whose date was just voided must not contribute its teardown flag either,
        # or a parcel with only future permits would be judged on one of them.
        df_u.loc[pd.isna(df_u["permit_date"]), "is_teardown"] = False

        # we could have multiple hits, we need to de-duplicate.
        # most recent qualifying permit first (NaT sorts last), then keep it
        df_u = df_u.sort_values(by=["permit_date"], ascending=[False], na_position="last")
        df_u = df_u.drop_duplicates(subset=["key"], keep="first")

        df_u["last_permit_was_teardown"] = df_u["is_teardown"].eq(True)
        df_u = df_u.rename(columns={"permit_date": "demo_date"})
        # demo_date is only meaningful when that last permit actually was a teardown
        df_u.loc[~df_u["last_permit_was_teardown"], "demo_date"] = pd.NaT

        # Now we know, for each parcel, if its last permit was for a teardown, and when
        # it was torn down
        df_univ = df_univ.merge(
            df_u[["key", "last_permit_was_teardown", "demo_date"]], on="key", how="left"
        )
        df_univ["last_permit_was_teardown"] = (
            df_univ["last_permit_was_teardown"].fillna(False).astype(bool)
        )

        if verbose:
            n_teardown = int(df_univ["last_permit_was_teardown"].sum())
            print(f"Identified {n_teardown} parcels whose last permit was a teardown.")

    # =========================================================================================#
    #                              Process renovation universe                                 #
    # =========================================================================================#

    # 2. Do we have a renovation permit? When was the renovation date?
    if "is_renovation" in df_permits:

        if "renovation_num" not in df_permits:
            raise ValueError(
                "Missing field 'renovation_num' in df_permits. Cannot process renovation permits."
            )
        if "renovation_txt" not in df_permits:
            raise ValueError(
                "Missing field 'renovation_txt' in df_permits. Cannot process renovation permits."
            )

        df_renos = df_permits[df_permits["is_renovation"].eq(True)][
            ["key", "date", "renovation_num", "renovation_txt", "is_renovation"]
        ].copy()

        df_renos = df_renos.rename(
            columns={"date": "reno_date", "is_renovation": "is_renovated"}
        )

        df_u = df_in[["key"]].copy()
        df_u = df_u.merge(df_renos, on="key", how="left")
        df_u.loc[pd.isna(df_u["is_renovated"]), "is_renovated"] = False
        df_u["valuation_date"] = valuation_date
        df_u["days_to_reno"] = (df_u["reno_date"] - df_u["valuation_date"]).dt.days

        # Ignore renovations dated on or after the valuation date, and clear the rest of
        # that row's renovation data along with it
        df_u.loc[df_u["days_to_reno"].ge(0), "days_to_reno"] = np.nan
        df_u.loc[pd.isna(df_u["days_to_reno"]), "reno_date"] = None
        df_u.loc[pd.isna(df_u["days_to_reno"]), "renovation_num"] = np.nan
        df_u.loc[pd.isna(df_u["days_to_reno"]), "renovation_txt"] = None
        df_u.loc[pd.isna(df_u["days_to_reno"]), "is_renovated"] = False

        # Find the most significant renovation, and among those the most recent.
        # days_to_reno is negative here, so descending puts the closest to the
        # valuation date first -- same convention as the sales path.
        df_u = df_u.sort_values(
            by=["renovation_num", "days_to_reno"], ascending=[False, False]
        )
        df_u = df_u.drop_duplicates(subset=["key"], keep="first")

        # Merge the results back onto df_universe
        df_univ = df_univ.merge(
            df_u[
                [
                    "key",
                    "is_renovated",
                    "reno_date",
                    "days_to_reno",
                    "renovation_num",
                    "renovation_txt",
                ]
            ],
            on="key",
            how="left",
        )
        df_univ["is_renovated"] = df_univ["is_renovated"].fillna(False).astype(bool)

        if verbose:
            print(f"Identified {int(df_univ['is_renovated'].sum())} renovated parcels.")
            for num, label in ((3, "major"), (2, "medium"), (1, "minor")):
                n = int(df_univ["renovation_num"].eq(num).sum())
                print(f"--> {n} {label} renovations.")

    if calc_effective_age:
        if "renovation_num" not in df_univ:
            raise ValueError(
                "calc_effective_age requires renovation permits, but no 'is_renovation' "
                "field was found in the permits data."
            )
        if "bldg_year_built" not in df_univ:
            raise ValueError(
                "calc_effective_age requires a 'bldg_year_built' field on the universe."
            )

        # Calculate effective year built based on last major renovation
        if "bldg_effective_year_built" in df_univ:
            warnings.warn(
                "bldg_effective_year_built already exists in df_univ, overwriting it."
            )
        df_univ["bldg_effective_year_built"] = df_univ["bldg_year_built"]

        # Major renovations reset the date to the renovation year
        df_univ.loc[df_univ["renovation_num"].eq(3), "bldg_effective_year_built"] = (
            df_univ["reno_date"].dt.year
        )

        # TODO: Medium renovations reset the date partially, which requires knowing a
        # bunch of stuff. Minor renovations do not reset the date.

    return df_univ


def _process_permits_sales(
    df_in: pd.DataFrame,
    df_permits: pd.DataFrame,
    s_permits: dict,
    settings: dict,
    verbose: bool = False,
):
    df_sales = df_in.copy()

    calc_effective_age = s_permits.get("calc_effective_age", False)

    # We might have multiple permits per key. We have multiple questions to answer:

    # =========================================================================================#
    #                              Process teardown sales                                     #
    # =========================================================================================#

    # 1. Do we have a demolition permit? When was the demolition date?
    if "is_teardown" in df_permits:
        df_demos = df_permits[df_permits["is_teardown"].eq(True)][
            ["key", "date"]
        ].copy()

        df = df_sales[
            ["key", "key_sale", "sale_date", "valid_sale", "vacant_sale", "sale_price"]
        ].copy()

        # Label the teardown sales (sales torn down shortly AFTER the sale date)
        df_demos = df_demos.rename(columns={"date": "demo_date"})
        df = df.merge(df_demos, on="key", how="left")
        # days_to_demo = days from sale to demolition (positive = demo AFTER sale,
        # which is the buyer-purchases-then-demolishes pattern we want to flag).
        df["days_to_demo"] = (df["demo_date"] - df["sale_date"]).dt.days
        # Ignore demolitions that happened BEFORE the sale (negative or zero
        # days_to_demo) — those are sales of already-cleared lots, which Wake-style
        # data already labels as Land/vacant via the sale-type field.
        df.loc[df["days_to_demo"].le(0), "days_to_demo"] = np.nan

        # we could have multiple hits, we need to de-duplicate.
        # find the demo date closest to the sale for each SALE (a parcel can have several
        # sales, and only one before the demolition is the teardown sale)
        df = df.sort_values(by=["days_to_demo"], ascending=[True])
        df = df.drop_duplicates(subset=["key_sale"], keep="first")

        max_days_to_demo = s_permits.get("max_days_to_demo", 365)

        # Count it as a teardown if the demo date is within the max_days_to_demo
        df["is_teardown_sale"] = False
        df.loc[
            df["days_to_demo"].gt(0) & df["days_to_demo"].le(max_days_to_demo),
            "is_teardown_sale",
        ] = True

        # Merge the results back onto df_sales
        # Now we know, for each sale, if it's a likely teardown sale and when it was torn down
        df_sales = df_sales.merge(
            df[["key_sale", "is_teardown_sale", "demo_date", "days_to_demo"]],
            on="key_sale",
            how="left",
        )

        # Set is_vacant_sale to True for teardown sales
        df_sales.loc[df_sales["is_teardown_sale"].eq(True), "vacant_sale"] = True

        if verbose:
            teardown_sales = df[df["is_teardown_sale"]]
            print(f"Identified {len(teardown_sales)} teardown sales.")

    # =========================================================================================#
    #                              Process renovation sales                                   #
    # =========================================================================================#

    # 2. Do we have a renovation permit? When was the renovation date?
    if "is_renovation" in df_permits:

        if "renovation_num" not in df_permits:
            raise ValueError(
                "Missing field 'renovation_num' in df_permits. Cannot process renovation permits."
            )
        if "renovation_txt" not in df_permits:
            raise ValueError(
                "Missing field 'renovation_txt' in df_permits. Cannot process renovation permits."
            )

        df_renos = df_permits[df_permits["is_renovation"].eq(True)][
            ["key", "date", "renovation_num", "renovation_txt", "is_renovation"]
        ].copy()

        # Label sales with the most recent renovation data from BEFORE the sale date
        df_renos = df_renos.rename(
            columns={"date": "reno_date", "is_renovation": "is_renovated"}
        )
        df = df_in.merge(df_renos, on="key", how="left")
        df.loc[pd.isna(df["is_renovated"]), "is_renovated"] = False
        df["days_to_reno"] = (df["reno_date"] - df["sale_date"]).dt.days

        # Ignore renovations that happened AFTER the sale
        df.loc[df["days_to_reno"].ge(0), "days_to_reno"] = np.nan
        df.loc[pd.isna(df["days_to_reno"]), "reno_date"] = None
        df.loc[pd.isna(df["days_to_reno"]), "renovation_num"] = np.nan
        df.loc[pd.isna(df["days_to_reno"]), "renovation_txt"] = None
        df.loc[pd.isna(df["days_to_reno"]), "is_renovated"] = False

        # Find the most recent major renovation date:
        df = df.sort_values(
            by=["renovation_num", "days_to_reno"], ascending=[False, False]
        )

        df = df.drop_duplicates(subset=["key_sale"], keep="first")

        # Merge the results back onto df_sales, sale by sale
        df_sales = df_sales.merge(
            df[
                [
                    "key_sale",
                    "is_renovated",
                    "reno_date",
                    "days_to_reno",
                    "renovation_num",
                    "renovation_txt",
                ]
            ],
            on="key_sale",
            how="left",
        )

        if calc_effective_age and "bldg_year_built" not in df_sales:
            # The sales record usually carries no building fields: its sales take their
            # parcel's (the universe's effective year, worked out above) when hydrated.
            if verbose:
                print("No bldg_year_built on the sales: their effective year comes from the universe.")
        elif calc_effective_age:
            # Calculate effective year built based on last major renovation
            if "bldg_effective_year_built" in df_sales:
                warnings.warn(
                    "bldg_effective_year_built already exists in df_sales, overwriting it."
                )
                df_sales["bldg_effective_year_built"] = df_sales[
                    "bldg_effective_year_built"
                ]
            else:
                df_sales["bldg_effective_year_built"] = df_sales["bldg_year_built"]

            # Major renovations reset the date to the current year
            df_sales.loc[
                df_sales["renovation_num"].eq(3), "bldg_effective_year_built"
            ] = df_sales["reno_date"].dt.year

            # TODO: Medium renovations reset the date partially, which requires knowing a bunch of stuff

            # Minor renovations do not reset the date

        if verbose:
            renovations = df[df["is_renovated"]]
            renovations_3 = df[df["renovation_num"].eq(3)]
            renovations_2 = df[df["renovation_num"].eq(2)]
            renovations_1 = df[df["renovation_num"].eq(1)]
            print(f"Identified {len(renovations)} renovated sales.")
            print(f"--> {len(renovations_3)} major renovations.")
            print(f"--> {len(renovations_2)} medium renovations.")
            print(f"--> {len(renovations_1)} minor renovations.")

    return df_sales


def read_sales_univ(path: str):
    sales_path = f"{path}sales.parquet"
    univ_path = f"{path}universe.parquet"
    if not os.path.exists(sales_path):
        raise ValueError(f"{sales_path} does not exist!")
    if not os.path.exists(univ_path):
        raise ValueError(f"{univ_path} does not exist!")
    df_sales = pd.read_parquet(sales_path)
    df_univ = _read_univ_parquet(univ_path)
    return SalesUniversePair(df_sales, df_univ)


def read_predictions(model: str, model_group: str, pred_type: str):
    df : pd.DataFrame = None
    key = "key" if pred_type == "universe" else "key_sale"
    for thing in ["main"]:
        try:
            _df = pd.read_parquet(f"out/models/{model_group}/{thing}/{model}/pred_{pred_type}.parquet")
            _df = _df[[key, "prediction"]]
            if df is None:
                df = _df
            else:
                df = pd.concat([df,_df]).reset_index(drop=True)
        except FileNotFoundError as e:
            print(f"Error reading {model_group}/{model} : {e}")
    return df


def _read_univ_parquet(path: str):
    df = pd.read_parquet(path)
    if "geometry" in df:
        crs, geom_col = detect_crs_from_parquet(path, "geometry")
        gdf = ensure_geometries(df, geom_col=geom_col, crs=crs)
        if gdf.crs is None:
            raise ValueError("No CRS found in parquet metadata")
        return gdf
    return df

def get_sup_model_group(sup: SalesUniversePair, model_group: str):
    df = get_hydrated_sales_from_sup(sup)
    df = df[df["model_group"].eq(model_group)]
    keys = df["key_sale"].unique()
    df_sales = sup.sales[sup.sales["key_sale"].isin(keys)]
    df_univ = sup.universe[sup.universe["model_group"].eq(model_group)].copy()
    return SalesUniversePair(df_sales, df_univ)
    

def write_parquet(df, path):
    """
    Write data to a parquet file.
    
    Parameters
    ----------
    df : pd.DataFrame
        Data to be written
    path : str
        File path for saving the parquet.
    """
    
    if not path.endswith(".parquet"):
        raise ValueError("Path must end with .parquet!")
    
    # If it has a geometry column, write as GeoParquet
    if "geometry" in df.columns:
        # Ensure it's a GeoDataFrame
        gdf = df if isinstance(df, gpd.GeoDataFrame) else gpd.GeoDataFrame(df, geometry="geometry", crs=getattr(df, "crs", None))

        # You MUST have a CRS for it to be recorded in metadata
        if gdf.crs is None:
            raise ValueError(f"{path}: geometry has no CRS. Set it (e.g., gdf = gdf.set_crs('EPSG:4326')) before writing.")

        # GeoPandas writes WKB + GeoParquet metadata (including CRS)
        gdf.to_parquet(path, engine="pyarrow", index=False)
    else:
        # Regular table
        df.to_parquet(path, engine="pyarrow", index=False)


def write_gpkg(df, path):
    """
    Write data to a geopackage file.
    
    Parameters
    ----------
    df : pd.DataFrame
        Data to be written
    path : str
        File path for saving the geopackage.
    """
    if not path.endswith(".gpkg"):
        raise ValueError("Path must end with .gpkg!")
    
    # If it has a geometry column, write as GeoParquet
    if "geometry" in df.columns:
        # Ensure it's a GeoDataFrame
        gdf = df if isinstance(df, gpd.GeoDataFrame) else gpd.GeoDataFrame(df, geometry="geometry", crs=getattr(df, "crs", None))
       
        # You MUST have a CRS for it to be recorded in metadata
        if gdf.crs is None:
            raise ValueError(f"{path}: geometry has no CRS. Set it (e.g., gdf = gdf.set_crs('EPSG:4326')) before writing.")
        
        gdf.to_file(path, driver='GPKG', layer='name', mode='w')
    else:
        raise ValueError("cannot write to gpkg without geometry")


def write_shapefile(df, path):
    """
    Write data to a shapefile file.
    
    Parameters
    ----------
    df : pd.DataFrame
        Data to be written
    path : str
        File path for saving the shapefile.
    """
    
    if not path.endswith(".shp"):
        raise ValueError("Path must end with .shp!")
    
    # If it has a geometry column, write as GeoParquet
    if "geometry" in df.columns:
        # Ensure it's a GeoDataFrame
        gdf = df if isinstance(df, gpd.GeoDataFrame) else gpd.GeoDataFrame(df, geometry="geometry", crs=getattr(df, "crs", None))

        # You MUST have a CRS for it to be recorded in metadata
        if gdf.crs is None:
            raise ValueError(f"{path}: geometry has no CRS. Set it (e.g., gdf = gdf.set_crs('EPSG:4326')) before writing.")

        gdf.to_file(path)
    else:
        raise ValueError("cannot write to gpkg without geometry")


def write_zipped_shapefile(df, path: str) -> Path:
    """
    Write a zipped ESRI Shapefile. Produces a single {name}.shp.zip with the
    shapefile parts (name.shp, .shx, .dbf, .prj, .cpg, etc.) at the ZIP root.

    Parameters
    ----------
    df : pd.DataFrame or gpd.GeoDataFrame
        Data to be written (must include a 'geometry' column and a CRS).
    path : str
        Destination path ending with '.shp.zip' (e.g., 'out/roads.shp.zip').

    Returns
    -------
    pathlib.Path
        Path to the created .shp.zip
    """
    p = Path(path)

    # Require ".shp.zip" exactly, per your spec
    if p.suffixes[-2:] != [".shp", ".zip"]:
        raise ValueError("Path must end with .shp.zip (e.g., 'out/roads.shp.zip').")

    # layer name (strip .zip then .shp)
    layer = Path(p.stem).stem
    if not layer:
        raise ValueError("Could not derive layer name from path.")

    # Make sure parent directory exists
    p.parent.mkdir(parents=True, exist_ok=True)

    # Write shapefile into a temp dir, then zip and move atomically
    with tempfile.TemporaryDirectory() as tmpdir_str:
        tmpdir = Path(tmpdir_str)
        shp_path = tmpdir / f"{layer}.shp"

        # Reuse your existing function (validates geometry + CRS)
        write_shapefile(df, str(shp_path))

        # Common shapefile sidecar extensions we may need to include if present
        sidecars = {
            ".shp", ".shx", ".dbf", ".prj", ".cpg",
            ".qix", ".sbn", ".sbx", ".fbn", ".fbx",
            ".ain", ".aih", ".ixs", ".mxs", ".atx",
            ".xml", ".qpj"
        }

        tmp_zip = tmpdir / f"{layer}.shp.zip"
        with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for ext in sorted(sidecars):
                f = tmpdir / f"{layer}{ext}"
                if f.exists():
                    # Store with just the filename at the ZIP root
                    zf.write(f, arcname=f.name)

        # Move the finished ZIP to the destination (overwrites if exists)
        shutil.move(str(tmp_zip), str(p))

    return p

def write_csv(df, path: str) -> Path:
    """
    Write a DataFrame to a CSV file with UTF-8 encoding and no index.
    """
    df.to_csv(path, encoding='utf-8', index=False)


def filter_df_by_date_range(df, start_date, end_date):
    """
    Filter df to rows where 'sale_date' is between start_date and end_date (inclusive).
    - start_date/end_date may be 'YYYY-MM-DD' strings or date/datetime/Timestamp.
    - Time-of-day and time zones are ignored.
    - Rows with missing/unparseable 'sale_date' are dropped.
    """
    import pandas as pd
    from datetime import date, datetime, timedelta
    from pandas.api.types import is_datetime64tz_dtype

    def _as_date(x):
        # If already a date (but not datetime), keep it
        if isinstance(x, date) and not isinstance(x, datetime):
            return x
        # Otherwise parse and take the calendar date
        return pd.to_datetime(x).date()

    start_d = _as_date(start_date)
    end_d   = _as_date(end_date)
    if start_d > end_d:
        raise ValueError("start_date cannot be after end_date.")

    # Coerce to datetime; tolerate bad/missing → NaT
    s = pd.to_datetime(df["sale_date"], errors="coerce")

    # Strip timezone info if present, preserving local wall time
    if isinstance(s.dtype, pd.DatetimeTZDtype):
        s = s.dt.tz_localize(None)

    # Build inclusive range using an exclusive upper bound
    start_ts = pd.Timestamp(start_d)                       # 00:00:00 on start day
    end_excl = pd.Timestamp(end_d) + pd.Timedelta(days=1)  # first moment after end day

    # NaT values compare as False and will be dropped
    
    if is_categorical_dtype(s):
        s = pd.to_datetime(s.astype("object"), errors="coerce")  # categories are Timestamps already
    else:
        s = pd.to_datetime(s, errors="coerce")
    
    mask = s.ge(start_ts) & s.lt(end_excl)
    return df.loc[mask].copy()

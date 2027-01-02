"""
US Census API integration.

Wraps the ``census`` library to fetch ACS demographic and income data for
parcel locations, joining Census block-group geometries spatially with the
parcel universe. Requires a US Census API key — see the configuration docs
for setup. Activated via ``data.process.enrich.census`` in ``settings.json``.
"""
import os
import re
import time
from typing import Callable, Tuple, TypeVar
import pandas as pd
import geopandas as gpd
import requests
from census import Census
from census.core import APIKeyError
from openavmkit.utilities.geometry import get_crs


T = TypeVar("T")

CENSUS_ATTEMPTS = 4
CENSUS_FIRST_WAIT = 10.0  # seconds; each later wait is twice the one before
CENSUS_TIMEOUT = (30, 120)  # seconds to connect, and to wait for an answer


class CensusUnavailable(Exception):
    """The Census data couldn't be had. ``no_key`` is True if that's because there is no API key."""

    def __init__(self, message: str, no_key: bool = False):
        super().__init__(message)
        self.no_key = no_key


class _CensusSession(requests.Session):
    """Gives up on a server that doesn't answer, and raises when it's busy or broken (429, 5xx), which the ``census``
    package otherwise reports the same way as a mistake in the request."""

    def request(self, method, url, **kwargs):
        kwargs.setdefault("timeout", CENSUS_TIMEOUT)
        response = super().request(method, url, **kwargs)
        if response.status_code == 429 or response.status_code >= 500:
            response.raise_for_status()
        return response


class CensusCredentials:
    """Object for storing US Census API credentials

    Attributes
    ----------
    api_key : str
        API Key for the US Census
    """

    def __init__(self, api_key: str):
        """Initialize a CensusCredentials object

        api_key : str
            API Key for the US Census
        """
        self.api_key = api_key


class CensusService:
    """Provides functions for downloading data from the US Census

    Attributes
    ----------
    credentials: CensusCredentials
        Credentials for the US Census
    census_client : census.core.Census
        US Census API Client object

    """

    def __init__(self, credentials: CensusCredentials):
        """Initialize the CensusService object

        Parameters
        ----------
        credentials : CensusCredentials
            Credentials for the US Census
        """
        self.credentials = credentials
        self.census_client = Census(credentials.api_key, session=_CensusSession())

    def _download(self, download: Callable[[], T], what: str) -> T:
        """Run a download, waiting and trying again if the failure is the server's or the connection's.

        Raises CensusUnavailable, without the API key that the original error's URL may hold."""
        wait = CENSUS_FIRST_WAIT
        for attempt in range(1, CENSUS_ATTEMPTS + 1):
            try:
                return download()
            except Exception as e:
                if isinstance(e, APIKeyError):
                    raise CensusUnavailable("the Census doesn't accept your CENSUS_API_KEY: check it for typos") from None
                reason = " ".join(re.sub(r"<[^>]*>", " ", f"{type(e).__name__}: {e}").split())
                reason = reason.replace(self.credentials.api_key, "***")[:300]
                if attempt == CENSUS_ATTEMPTS or not isinstance(e, (requests.RequestException, ConnectionError, TimeoutError)):
                    tries = f" after {attempt} tries" if attempt > 1 else ""
                    raise CensusUnavailable(f"couldn't download the {what}{tries} ({reason})") from None
            print(f"Census download of the {what} failed (try {attempt} of {CENSUS_ATTEMPTS}): {reason}. Trying again in {wait:.0f}s...")
            time.sleep(wait)
            wait *= 2
    
    def get_census_tract_data(
        self, fips_code: str, year: int = 2022, census_settings: dict = None
    ) -> pd.DataFrame:
        """The same figures as get_census_data, for the county's tracts (a tract is a few block groups), keyed by the
        11-digit tract GEOID (``tract_geoid``). The ACS publishes a tract's figure where a block group's is withheld
        (too few households of the kind to estimate it), so it stands in for the block group's."""
        map = self.get_census_map(census_settings)
        fields = ["NAME"] + [key for key in map]
        data = self.census_client.acs5.state_county_tract(
            fields,
            state_fips=fips_code[:2],
            county_fips=fips_code[2:],
            tract="*",
            year=year,
        )
        df = pd.DataFrame(data).rename(columns=map)
        df["tract_geoid"] = df["state"] + df["county"] + df["tract"]
        return null_jam_values(df, list(map.values()))

    def get_census_map(self, census_settings: dict) -> dict:
        
        if census_settings is None:
            census_settings = {}
        
        return {
            "B19013_001E": "median_income",
            "B01003_001E": "total_population",
            "B25064_001E": "median_g_rent",
            "B25058_001E": "median_c_rent"
        }
    
    
    def get_census_data(
        self, 
        fips_code: str, 
        year: int = 2022,
        census_settings: dict = None
    ) -> pd.DataFrame:
        """Get Census demographic data for block groups in a given FIPS code.

        Parameters
        ----------
        fips_code : str
            5-digit FIPS code (state + county)
        year : int
            Census year to query (default: 2022)
        census_settings : dict
            Census settings

        Returns
        -------
        pd.DataFrame
            DataFrame containing Census demographic data

        Raises
        ------
        TypeError
            If fips_code is not a string or year is not an int
        ValueError
            If fips_code is not 5 digits
        """
        if not isinstance(fips_code, str):
            raise TypeError("fips_code must be a string")
        if not isinstance(year, int):
            raise TypeError("year must be an integer")
        if len(fips_code) != 5:
            raise ValueError("fips_code must be 5 digits (state + county)")

        # Split FIPS code into state and county
        state_fips = fips_code[:2]
        county_fips = fips_code[2:]

        map = self.get_census_map(census_settings)
        fields = ["NAME"] + [key for key in map]
        
        # Get block group data
        data = self.census_client.acs5.state_county_blockgroup(
            fields,
            state_fips=state_fips,
            county_fips=county_fips,
            blockgroup="*",  # All block groups
            year=year,
        )

        if not data:
            raise ValueError(f"the Census has no figures for county {fips_code} in {year}: check fips and year")

        # Convert to DataFrame
        df = pd.DataFrame(data)

        # Rename columns
        df = df.rename(
            columns=map
        )

        # Create GEOID for block groups (state+county+tract+block group)
        df["state_fips"] = df["state"]
        df["county_fips"] = df["county"]
        df["tract_fips"] = df["tract"]
        df["bg_fips"] = df["block group"]

        # Create standardized GEOID
        df["std_geoid"] = (
            df["state_fips"] + df["county_fips"] + df["tract_fips"] + df["bg_fips"]
        )

        return df

    def get_census_blockgroups_shapefile(self, fips_code: str) -> gpd.GeoDataFrame:
        """Get Census Block Group shapefiles for a given FIPS code from the Census TIGERweb service.

        Parameters
        ----------
        fips_code : str
            5-digit FIPS code (state + county)

        Returns
        -------
        gpd.GeoDataFrame
            GeoDataFrame containing Census Block Group boundaries

        Raises
        ------
        TypeError
            If fips_code is not a string
        ValueError
            If fips_code is not 5 digits
        requests.RequestException
            If API request fails
        """
        if not isinstance(fips_code, str):
            raise TypeError("fips_code must be a string")
        if len(fips_code) != 5:
            raise ValueError("fips_code must be 5 digits (state + county)")

        # TIGERweb REST API endpoint for block groups
        base_url = "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/Tracts_Blocks/MapServer/1/query"

        # Query parameters
        params = {
            "where": f"STATE='{fips_code[:2]}' AND COUNTY='{fips_code[2:]}'",
            "outFields": "*",
            "returnGeometry": "true",
            "f": "geojson",
            "outSR": "4326",  # WGS84
        }

        try:
            response = requests.get(base_url, params=params, timeout=CENSUS_TIMEOUT)
            response.raise_for_status()
            geojson_data = response.json()
            if "features" not in geojson_data:
                # an overloaded server answers "200 OK" with an error in place of the shapes
                raise requests.RequestException(str(geojson_data.get("error", "the answer holds no shapes")))

            # Convert to GeoDataFrame
            gdf = gpd.GeoDataFrame.from_features(geojson_data["features"])

            # Create standardized GEOID components
            gdf["state_fips"] = gdf["STATE"]
            gdf["county_fips"] = gdf["COUNTY"]
            gdf["tract_fips"] = gdf["TRACT"]
            gdf["bg_fips"] = gdf["BLKGRP"]

            # Create standardized GEOID
            gdf["std_geoid"] = (
                gdf["state_fips"]
                + gdf["county_fips"]
                + gdf["tract_fips"]
                + gdf["bg_fips"]
            )

            # Explicitly set the CRS to EPSG:4326 (WGS84)
            gdf.crs = "EPSG:4326"

            return gdf

        except requests.RequestException as e:
            raise requests.RequestException(
                f"Failed to fetch Census Block Group data: {str(e)}"
            )

    def get_census_data_with_boundaries(
        self, fips_code: str, year: int = 2022, census_settings : dict = None
    ) -> Tuple[pd.DataFrame, gpd.GeoDataFrame]:
        """Get both Census demographic data and boundary files for block groups in a
        FIPS code.

        Parameters
        ----------
        fips_code :str
            5-digit FIPS code (state + county)
        year : int
            Census year to query (default: 2022)
        census_settings : dict
            Census settings object
        Returns
        -------
        Tuple[pd.DataFrame, gpd.GeoDataFrame]:

            - Census demographic data DataFrame
            - Census Block Group boundaries GeoDataFrame

        Raises
        ------
        TypeError
            If inputs have wrong types
        ValueError
            If inputs have invalid values
        CensusUnavailable
            If a download fails, after trying again where that may help
        """
        # Get demographic data first
        census_data = self._download(
            lambda: self.get_census_data(fips_code, year, census_settings), "census figures"
        )
        census_data = null_jam_values(census_data, list(self.get_census_map(census_settings).values()))
        if (census_settings or {}).get("tract_fallback", False):
            # A block group's figure the ACS withholds: its tract's, where the tract has one.
            tracts = self._download(
                lambda: self.get_census_tract_data(fips_code, year, census_settings), "census tract figures"
            )
            census_data = fill_from_tracts(
                census_data, tracts, list(self.get_census_map(census_settings).values())
            )
        # Get the list of block groups we have data for
        valid_block_groups = census_data["std_geoid"].unique()

        # Get boundary files
        census_boundaries = self._download(
            lambda: self.get_census_blockgroups_shapefile(fips_code), "block group shapes"
        )
        # Filter boundaries to only include block groups we have data for
        census_boundaries = census_boundaries[
            census_boundaries["std_geoid"].isin(valid_block_groups)
        ]
        if census_boundaries.empty:
            raise CensusUnavailable(
                f"none of the block group shapes for county {fips_code} match the {year} figures: check fips and year"
            )

        # Merge demographic data with boundaries
        census_boundaries = census_boundaries.merge(
            census_data, on="std_geoid", how="left"
        )
        # Verify the merge
        missing_geoids = census_boundaries[census_boundaries.isna().any(axis=1)][
            "std_geoid"
        ].unique()
        if len(missing_geoids) > 0:
            print(
                f"\nWarning: Found {len(missing_geoids)} block groups with missing data"
            )
            print("First few missing GEOIDs:", missing_geoids[:5])

        return census_data, census_boundaries


# The ACS writes a figure it can't give as a large negative code: -666666666 (not computable: too few to estimate),
# -999999999, -888888888, -555555555, -333333333, -222222222 (each an annotation). Every one is far below any real
# figure (incomes, rents and counts are never negative).
ACS_JAM_BELOW = -100_000_000


def null_jam_values(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """The ACS's codes for a figure it doesn't give (every large negative value) as missing, in these columns."""
    df = df.copy()
    for col in columns:
        if col in df.columns:
            values = pd.to_numeric(df[col], errors="coerce")
            df[col] = values.mask(values <= ACS_JAM_BELOW)
    return df


def fill_from_tracts(
    bg: pd.DataFrame, tracts: pd.DataFrame, columns: list[str]
) -> pd.DataFrame:
    """Each block group's missing figure from its tract (the first 11 digits of its GEOID), where the tract has
    one. ``bg`` needs ``std_geoid``; ``tracts`` needs ``tract_geoid``."""
    bg = bg.copy()
    by_tract = tracts.set_index("tract_geoid")
    tract_of = bg["std_geoid"].astype(str).str[:11]
    for col in columns:
        if col in bg.columns and col in by_tract.columns:
            bg[col] = bg[col].fillna(tract_of.map(by_tract[col]))
    return bg


def match_to_census_blockgroups(
    gdf: gpd.GeoDataFrame,
    census_gdf: gpd.GeoDataFrame,
    join_type: str = "left",
    nearest_m: float = 0.0,
) -> gpd.GeoDataFrame:
    """Match each row in a GeoDataFrame to its corresponding Census Block Group using
    spatial join.

    Parameters
    ----------
    gdf : gpd.GeoDataFrame
        Input GeoDataFrame to match
    census_gdf : gpd.GeoDataFrame
        Census Block Group boundaries GeoDataFrame
    join_type : str
        Type of join to perform ('left', 'right', 'inner', 'outer')
    nearest_m : float
        A parcel whose centroid is in no block group (a gap or sliver between their shapes, or just past the
        county's edge) takes the nearest block group within this many meters. 0 (the default): it stays unmatched.

    Returns
    -------
    gpd.GeoDataFrame
        Input GeoDataFrame with Census Block Group data appended
    """
    if not isinstance(gdf, gpd.GeoDataFrame):
        raise TypeError("gdf must be a GeoDataFrame")
    if not isinstance(census_gdf, gpd.GeoDataFrame):
        raise TypeError("census_gdf must be a GeoDataFrame")
    if join_type not in ["left", "right", "inner", "outer"]:
        raise ValueError("join_type must be one of: 'left', 'right', 'inner', 'outer'")

    # Create a copy of the input GeoDataFrame to avoid modifying the original
    gdf_for_join = gdf.copy()
    
    if "geometry" not in gdf_for_join:
        raise ValueError("Input dataframe must have a 'geometry' column!")

    # If the data is in a geographic CRS (like WGS84/EPSG:4326),
    # reproject to a projected CRS before calculating centroids
    if gdf_for_join.crs.is_geographic:
        # Use the geometry utility to get an appropriate equal-area CRS based on the data
        projected_crs = get_crs(gdf_for_join, "equal_area")
        gdf_for_join = gdf_for_join.to_crs(projected_crs)
        census_gdf = census_gdf.to_crs(projected_crs)

    # Calculate centroids in the projected CRS
    gdf_for_join["centroid"] = gdf_for_join.geometry.centroid

    # Create a temporary GeoDataFrame with centroids for the spatial join
    centroid_gdf = gpd.GeoDataFrame(
        gdf_for_join.drop(columns=["geometry"]),
        geometry="centroid",
        crs=gdf_for_join.crs,
    )

    # Perform the spatial join
    census_gdf = census_gdf.to_crs(centroid_gdf.crs)

    # Measure the BLOCK GROUP polygons before the join. After it, `joined` carries the
    # left frame's geometry -- the centroid points -- whose area is always 0.0, so a
    # tie-break computed there degenerates to "whichever row the join happened to
    # emit first".
    census_gdf = census_gdf.copy()
    census_gdf["_census_area"] = census_gdf.geometry.area

    joined = centroid_gdf.sjoin(census_gdf, predicate="intersects", how=join_type)
    if "index_right" in joined:
        joined = joined.drop(columns="index_right")

    # If we have matches, process them
    if not joined.empty:
        # A centroid sitting on a shared boundary intersects more than one block
        # group; keep the smallest polygon, which is the tightest containing unit.
        #
        # The join emits one row per (parcel, block group) match, so a boundary
        # parcel appears more than once under the SAME index label. idxmin returns
        # index *labels*, and .loc on a duplicated label pulls back every row that
        # shares it -- which would defeat the whole de-duplication. Reset to a unique
        # positional index first, group by the original label, and select on that.
        # Unmatched rows (left join, no block group) carry a NaN area, which would
        # make idxmin yield NaN for their group, so push them to +inf: they are alone
        # in their group and must still be selected.
        orig_index = joined.index
        joined = joined.reset_index(drop=True)
        areas = joined["_census_area"].fillna(float("inf"))
        smallest_areas = areas.groupby(orig_index.to_numpy()).idxmin()
        joined = joined.loc[smallest_areas]
        joined.index = pd.Index(smallest_areas.index, name=orig_index.name)
        joined = joined.drop(columns="_census_area")

        if nearest_m > 0 and joined["std_geoid"].isna().any():
            # Centroids in no block group: the nearest one, if it's close (a gap between shapes, not another
            # county). The polygons are in a projected crs here, so the distance is in its units (meters).
            lost = joined["std_geoid"].isna()
            near = gpd.sjoin_nearest(
                joined.loc[lost, ["centroid"]].set_geometry("centroid"),
                census_gdf.drop(columns="_census_area"),
                how="left",
                max_distance=nearest_m,
            )
            near = near[~near.index.duplicated(keep="first")]
            for col in census_gdf.columns:
                if col in ("geometry", "_census_area") or col not in near.columns:
                    continue
                joined.loc[lost, col] = near[col].reindex(joined.index[lost]).values

        # Calculate and print percentage of records with valid census geoid
        valid_geoid_count = joined["std_geoid"].notna().sum()
        valid_percentage = (valid_geoid_count / len(gdf)) * 100
        print(
            f"Census block group matching: {valid_geoid_count} of {len(gdf)} records have valid census geoid ({valid_percentage:.2f}%)"
        )
        
        # restore the original geometry column
        joined = joined.merge(gdf[["key","geometry"]], on="key", how="left")
        joined = joined.set_geometry("geometry")
        joined = joined.drop(columns=["centroid"])

        return joined
    else:
        # No matches, so just return the original GeoDataFrame with census columns added (all NaN)
        census_columns = ["std_geoid", "median_income", "total_pop"]
        for col in census_columns:
            if col in census_gdf.columns:
                gdf[col] = None

        print(f"Census block group matching: 0 of {len(gdf)} records matched (0.00%)")
        return gdf


def init_service_census(credentials: CensusCredentials) -> CensusService:
    """Initialize a Census service with the provided credentials.

    Parameters
    ----------
    credentials : CensusCredentials
        Census API credentials

    Returns
    -------
    CensusService
        Initialized Census service

    Raises
    ------
    ValueError
        If credentials are invalid
    """
    if not isinstance(credentials, CensusCredentials):
        raise ValueError("Invalid credentials for Census service.")
    return CensusService(credentials)


def get_creds_from_env_census() -> CensusCredentials:
    """Get Census credentials from environment variables.

    Returns
    -------
    CensusCredentials
        Census API credentials, or None if CENSUS_API_KEY isn't set
    """
    api_key = (os.getenv("CENSUS_API_KEY") or "").strip()
    if not api_key:
        return None
    return CensusCredentials(api_key)

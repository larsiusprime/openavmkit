import os
import warnings
import numpy as np
import pandas as pd
from IPython.display import display

from openavmkit.data import _perform_canonical_split, _handle_duplicated_rows, _perform_ref_tables, _merge_dict_of_dfs, \
	_do_enrich_year_built, enrich_time, SalesUniversePair, get_hydrated_sales_from_sup, _enrich_permits, \
	compute_lookback_test_size, _resolve_strat_fields_improved, _build_strat_label, _stratified_test_sample, \
	_three_tier_split, _assign_grouped_folds, _perform_canonical_folds, _read_fold_keys, \
	_do_write_canonical_split, read_split_keys, _spatial_lag_kernel, \
	_enrich_sup_spatial_lag_for_model_group, _drop_fields, load_dataframe
from openavmkit.modeling import DataSplit
from openavmkit.utilities.assertions import dfs_are_equal, series_are_equal
from openavmkit.utilities.data import div_df_z_safe, merge_and_stomp_dfs, combine_dfs
from openavmkit.utilities.settings import get_valuation_date
from openavmkit.data import _boolify_series

def test_div_z_safe():
	print("")
	df = pd.DataFrame({
		"numerator": [1, 2, 3, 4, 5],
		"denominator": [0, 1, 2, 0, 4]
	})
	result = div_df_z_safe(df, "numerator", "denominator")
	assert result.isna().sum() == 2
	assert result.astype(str).eq(["<NA>","2.0","1.5","<NA>","1.25"]).all()


def test_split_keys():
	keys = [f"{i}" for i in range(10000)]

	df = pd.DataFrame(data={"key": keys})
	df["model_group"] = "residential_sf"
	df["valid_sale"] = False

	# Quick synthetic data:
	# - 10% of the data are sales
	# - 10% of the data are vacant

	df["valid_sale"] = False
	df["is_vacant"] = False
	df["vacant_sale"] = False
	df["bldg_area_finished_sqft"] = 0.0
	df["land_area_sqft"] = 0.0
	df["sale_price"] = 0.0
	df["sale_date"] = None
	df["sale_year"] = None
	df["sale_month"] = None
	df["sale_day"] = None

	#### START ANNOYING BLOCK ####

	# Set 10% of the rows to be valid sales
	df.loc[df["key"].astype(int) % 10 == 0, "valid_sale"] = True

	# Number numerically from 0 starting from the first
	df["sale_id"] = -1
	df.loc[df["valid_sale"].eq(True), "sale_id"] = df["valid_sale"].cumsum()

	df["non_sale_id"] = -1
	df["not_sale"] = df["valid_sale"].eq(False)
	df.loc[df["valid_sale"].eq(False), "non_sale_id"] = df["not_sale"].cumsum()

	# Set 10% of the sales to vacant:
	df.loc[df["sale_id"].astype(int) % 10 == 0, "is_vacant"] = True

	# Set 10% of the non-sales to vacant:
	df.loc[df["non_sale_id"].astype(int) % 10 == 0, "is_vacant"] = True

	#### END ANNOYING BLOCK ####

	df.loc[df["is_vacant"].eq(True) & df["valid_sale"].eq(True), "vacant_sale"] = True

	df["land_area_sqft"] = 10000.0
	df.loc[df["is_vacant"].eq(True), "bldg_area_finished_sqft"] = 0.0
	df.loc[df["is_vacant"].eq(False), "bldg_area_finished_sqft"] = 2000.0
	df["sale_price"] = df["valid_sale"] * ((df["bldg_area_finished_sqft"] * 80.0) + (df["land_area_sqft"] * 20.0))
	df["sale_date"] = None
	df.loc[df["valid_sale"].eq(True), "sale_date"] = "2023-01-01"
	df["sale_date"] = pd.to_datetime(df["sale_date"])
	df["key_sale"] = df["key"].astype(str) + "-" + df["sale_date"].astype(str)
	df["sale_year"] = None
	df["sale_month"] = None
	df["sale_day"] = None
	df["sale_age_days"] = None
	df.loc[df["valid_sale"].eq(True), "sale_year"] = df["sale_date"].dt.year
	df.loc[df["valid_sale"].eq(True), "sale_month"] = df["sale_date"].dt.month
	df.loc[df["valid_sale"].eq(True), "sale_day"] = df["sale_date"].dt.day
	df.loc[df["valid_sale"].eq(True), "sale_age_days"] = 0

	df_sales = df[df["valid_sale"].eq(True)].copy()

	df_test, df_train = _perform_canonical_split("residential_sf", df_sales,{}, test_train_fraction=0.8)

	test_keys = df_test["key_sale"].tolist()
	train_keys = df_train["key_sale"].tolist()

	count_vacant = len(df_sales[df_sales["is_vacant"].eq(True)])
	count_improved = len(df_sales[df_sales["is_vacant"].eq(False)])

	expected_train = len(df_sales) * 0.8
	expected_test = len(df_sales) * 0.2

	expected_train_vacant = count_vacant * 0.8
	expected_test_vacant = count_vacant * 0.2

	expected_train_improved = count_improved * 0.8
	expected_test_improved = count_improved * 0.2

	# Assert that the key splits are the expected lengths
	assert(len(test_keys) == expected_test)
	assert(len(train_keys) == expected_train)

	# Assert that test & train are the expected length
	assert(df_test.shape[0] + df_train.shape[0] == df_sales.shape[0])
	assert(df_test.shape[0] == expected_test)
	assert(df_train.shape[0] == expected_train)

	# Assert that the expected number of vacant & improved sales exist
	assert(df_test[df_test["is_vacant"].eq(True)].shape[0] == expected_test_vacant)
	assert(df_train[df_train["is_vacant"].eq(True)].shape[0] == expected_train_vacant)

	assert(df_test[df_test["is_vacant"].eq(False)].shape[0] == expected_test_improved)
	assert(df_train[df_train["is_vacant"].eq(False)].shape[0] == expected_train_improved)

	ds = DataSplit(
		name="",
		df_sales=df_sales,
		df_universe=df,
		model_group="residential_sf",
		settings={},
		dep_var="sale_price",
		dep_var_test="sale_price",
		ind_vars=["bldg_area_finished_sqft", "land_area_sqft"],
		categorical_vars=[],
		interactions={},
		test_keys=test_keys,
		train_keys=train_keys,
		vacant_only=False,
	)
	ds.split()

	ds_v = DataSplit(
		name="",
		df_sales=df_sales,
		df_universe=df,
		model_group="residential_sf",
		settings={},
		dep_var="sale_price",
		dep_var_test="sale_price",
		ind_vars=["bldg_area_finished_sqft", "land_area_sqft"],
		categorical_vars=[],
		interactions={},
		test_keys=test_keys,
		train_keys=train_keys,
		vacant_only=True,
	)
	ds_v.split()

	# Assert that both flavors of splits generated the expected lengths
	assert(ds.df_train.shape[0] == expected_train)
	assert(ds.df_test.shape[0] == expected_test)
	assert(ds_v.df_train.shape[0] == expected_train_vacant)
	assert(ds_v.df_test.shape[0] == expected_test_vacant)

	def a_equals_b(a: pd.DataFrame, b: pd.DataFrame):
		a_keys = a["key"].tolist()
		b_keys = b["key"].tolist()
		return set(a_keys) == set(b_keys)

	def a_is_subset_of_b(a: pd.DataFrame, b: pd.DataFrame):
		a_keys = a["key"].tolist()
		b_keys = b["key"].tolist()
		return set(a_keys).issubset(set(b_keys))
		result = set(a_keys).issubset(set(b_keys))
		return result

	def a_is_superset_of_b(a: pd.DataFrame, b: pd.DataFrame):
		a_keys = a["key"].tolist()
		b_keys = b["key"].tolist()
		return set(a_keys).issuperset(set(b_keys))

	# Assert that the test sets obey certain relationships:

	# ds_v.test is a strict subset of ds.test (vacant test sales only has sales also found in the vacant+improved test sales)
	assert a_is_subset_of_b(ds_v.df_test, ds.df_test)

	# ds.test is a strict superset of ds_v.test (vacant+improved test sales includes all sales found in vacant test sales)
	assert a_is_superset_of_b(ds.df_test, ds_v.df_test)

	# now intentionally screw up the data and assert the tests are FALSE (guard against broken tests yielding false positives)

	# find a key that is in ds_v and df_test:
	keys_in_ds_v = ds_v.df_test["key_sale"].tolist()
	keys_in_ds = ds.df_test["key_sale"].tolist()

	keys_in_both_ds_v_and_ds = list(set(keys_in_ds_v) & set(keys_in_ds))
	first_key_in_both_ds_v_and_ds = keys_in_both_ds_v_and_ds[0]
	second_key_in_both_ds_v_and_ds = keys_in_both_ds_v_and_ds[1]

	# remove a key from ds_v we know is in df_test:
	ds_v.df_test = ds_v.df_test[ds_v.df_test["key_sale"] != first_key_in_both_ds_v_and_ds]

	# remove a key from df_test we know is in ds_v:
	ds.df_test = ds.df_test[ds.df_test["key_sale"] != second_key_in_both_ds_v_and_ds]

	# All of these should return false now:
	assert a_is_subset_of_b(ds_v.df_test, ds.df_test) == False
	assert a_is_superset_of_b(ds.df_test, ds_v.df_test) == False


def test_duplicates():
	data = {
		"key": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "0", "0", "1", "2"],
		"sale_price": [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 100, 100, 200, 300],
	}
	df = pd.DataFrame(data=data)

	dupes = {
		"subset": "key",
		"sort_by": ["key", "asc"],
		"drop": True
	}

	data_expected = {
		"key": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10"],
		"sale_price": [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100],
	}
	df_expected = pd.DataFrame(data=data_expected)
	df_results = _handle_duplicated_rows(df, dupes)
	df_results = df_results.sort_values(by="key").reset_index(drop=True)
	df_expected = df_expected.sort_values(by="key").reset_index(drop=True)

	assert dfs_are_equal(df_results, df_expected, primary_key="key")

	data = {
		"key": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "0", "0", "1", "2"],
		"sale_price": [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 100, 100, 200, 300],
		"sale_year": [1990, 1991, 1992, 1993, 1994, 1995, 1996, 1997, 1998, 1999, 2000, 1992, 1996, 1993, 1999],
	}
	df = pd.DataFrame(data=data)

	dupes = {
		"subset": "key",
		"sort_by": [["key", "asc"], ["sale_year", "desc"]],
		"drop": True
	}

	data_expected = {
		"key": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10"],
		"sale_price": [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100],
		"sale_year": [1996, 1993, 1999, 1993, 1994, 1995, 1996, 1997, 1998, 1999, 2000],
	}

	df_expected = pd.DataFrame(data=data_expected)
	df_results = _handle_duplicated_rows(df, dupes)

	df_results = df_results.sort_values(by="key").reset_index(drop=True)
	df_expected = df_expected.sort_values(by="key").reset_index(drop=True)

	assert dfs_are_equal(df_results, df_expected, primary_key="key")


def test_dupes_allow_keeps_all_rows():
	# Regression: a keyed source declared dupes:"allow" must keep ALL rows, not silently
	# de-dupe on key. get_dupes() resolves "allow" -> {"allow": True}; _handle_duplicated_rows
	# must honor that. (Previously "allow" resolved to {} and was de-duped on the "key" default.)
	from openavmkit.utilities.settings import get_dupes

	# "allow" resolves to an explicit, distinct signal (not the {} no-dupes default)
	assert get_dupes({"dupes": "allow"}) == {"allow": True}
	# the no-dupes-specified default still means "de-dupe on key"
	assert get_dupes({}) == {}

	data = {
		"key": ["0", "0", "0", "1", "1", "2"],
		"date": ["a", "b", "c", "d", "e", "f"],
	}
	df = pd.DataFrame(data=data)

	# resolved-allow keeps every row even though 'key' has duplicates
	assert len(_handle_duplicated_rows(df, get_dupes({"dupes": "allow"}))) == 6
	# the raw string is also honored (defensive guard)
	assert len(_handle_duplicated_rows(df, "allow")) == 6
	# sanity: the default {} still de-dupes on key
	assert len(_handle_duplicated_rows(df, {})) == 3



def test_dupes_default_geometry_prefers_key():
	# Regression: a geometry layer loaded without a `dupes` setting used to be de-duped on
	# its first non-geometry column, whose position came from set() ordering. On a parcel
	# layer that could be e.g. a building-type column, silently dropping most parcels.
	import geopandas as gpd
	from shapely.geometry import Point
	from openavmkit.utilities.settings import get_dupes

	df = gpd.GeoDataFrame(
		{
			"bldg_type": ["A", "A", "B", "B"],
			"key": ["1", "2", "3", "4"],
			"geometry": [Point(0, 0), Point(1, 0), Point(2, 0), Point(3, 0)],
		},
		geometry="geometry",
	)
	dupes = get_dupes({}, df, is_geometry=True)
	assert dupes["subset"] == ["key"]
	assert len(_handle_duplicated_rows(df, dupes)) == 4

def _flood_zones():
	# 7 polygons in 3 zones; the last is an exact copy of the one before it
	import geopandas as gpd
	from shapely.geometry import box

	return gpd.GeoDataFrame(
		{"flood_zone": ["A", "A", "X", "X", "X", "AE", "AE"]},
		geometry=[box(i, 0, i + 1, 1) for i in (0, 1, 2, 3, 4, 5, 5)],
		crs="EPSG:4326",
	)


def test_dupes_default_overlay_layer_drops_only_exact_copies(recwarn):
	# Regression: with no `dupes` setting and no key, a layer was de-duped on its first column,
	# so flood zones kept one polygon per zone and most parcels fell outside all of them.
	from openavmkit.utilities.settings import get_dupes

	df = _flood_zones()
	got = _handle_duplicated_rows(df, get_dupes({}, df, is_geometry=True))
	assert got["flood_zone"].tolist() == ["A", "A", "X", "X", "X", "AE"]
	assert got.crs == df.crs
	assert not [w for w in recwarn if "dupes" in str(w.message)]


def test_dupes_default_overlay_layer_compares_every_column():
	# Two layers' worth of shapes in one place, or one zone in two places, aren't copies
	from openavmkit.utilities.settings import get_dupes

	df = _flood_zones()
	df["tags"] = [["a"], ["a"], [], [], [], ["b"], ["c"]]  # lists can't be hashed
	assert len(_handle_duplicated_rows(df, get_dupes({}, df, is_geometry=True))) == 7


def test_dupes_auto_overlay_layer_warns_how_many_shapes_it_drops():
	# An explicit "auto" still keeps one shape per value of the first column, but says so
	import pytest
	from openavmkit.utilities.settings import get_dupes

	df = _flood_zones()
	with pytest.warns(UserWarning, match="4 of 7"):
		dupes = get_dupes({"dupes": "auto"}, df, is_geometry=True)
	assert len(_handle_duplicated_rows(df, dupes)) == 3


def test_dupes_auto_overlay_layer_is_quiet_when_nothing_is_lost(recwarn):
	from openavmkit.utilities.settings import get_dupes

	df = _flood_zones().iloc[[0, 2, 5]]
	get_dupes({"dupes": "auto"}, df, is_geometry=True)
	assert not [w for w in recwarn if "dupes" in str(w.message)]


def test_ref_table():
	print("")

	data = {
		"key": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13"],
		"zoning": ["R1", "R1", "R2", "R2", "R3", "C1", "C1", "C2", "C2", "R1", "M1", "M2", "M3", "M1"]
	}
	df = pd.DataFrame(data=data)

	data_ref_table = {
		"zoning_id": ["R1", "R2", "R3", "C1", "C2", "M1", "M2", "M3"],
		"zoning_density": [1, 2, 3, 1, 2, 1, 2, 3],
		"zoning_code": ["residential", "residential", "residential", "commercial", "commercial", "mixed-use", "mixed-use", "mixed-use"],
		"zoning_class": ["R", "R", "R", "C", "C", "M", "M", "M"],
		"zoning_resi_allowed": [True, True, True, False, False, True, True, True],
		"zoning_comm_allowed": [False, False, False, True, True, True, True, True],
		"zoning_mixed_use": [False, False, False, False, False, True, True, True]
	}
	df_ref_table = pd.DataFrame(data=data_ref_table)

	ref_table = {
		"id": "ref_zoning",
		"key_ref_table": "zoning_id",
		"key_target": "zoning",
		"add_fields": ["zoning_density", "zoning_code", "zoning_class", "zoning_resi_allowed", "zoning_comm_allowed", "zoning_mixed_use"]
	}

	dataframes = {
		"ref_zoning": df_ref_table
	}

	data_expected = {
		"key": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13"],
		"zoning": ["R1", "R1", "R2", "R2", "R3", "C1", "C1", "C2", "C2", "R1", "M1", "M2", "M3", "M1"],
		"zoning_density": [1, 1, 2, 2, 3, 1, 1, 2, 2, 1, 1, 2, 3, 1],
		"zoning_code": ["residential", "residential", "residential", "residential", "residential", "commercial", "commercial", "commercial", "commercial", "residential", "mixed-use", "mixed-use", "mixed-use", "mixed-use"],
		"zoning_class": ["R", "R", "R", "R", "R", "C", "C", "C", "C", "R", "M", "M", "M", "M"],
		"zoning_resi_allowed": [True, True, True, True, True, False, False, False, False, True, True, True, True, True],
		"zoning_comm_allowed": [False, False, False, False, False, True, True, True, True, False, True, True, True, True],
		"zoning_mixed_use": [False, False, False, False, False, False, False, False, False, False, True, True, True, True]
	}
	df_expected = pd.DataFrame(data=data_expected)
	df_results = _perform_ref_tables(df, ref_table, dataframes)

	# Test the case where the keys are different
	assert dfs_are_equal(df_expected, df_results, primary_key="key")

	# Test the case where we do it in two lookups
	ref_tables = [
		{
			"id": "ref_zoning",
			"key_ref_table": "zoning_id",
			"key_target": "zoning",
			"add_fields": ["zoning_density", "zoning_code", "zoning_class"]
		},
		{
			"id": "ref_zoning",
			"key_ref_table": "zoning_id",
			"key_target": "zoning",
			"add_fields": ["zoning_resi_allowed", "zoning_comm_allowed", "zoning_mixed_use"]
		},
	]

	df_results = _perform_ref_tables(df, ref_tables, dataframes)

	assert dfs_are_equal(df_expected, df_results, primary_key="key")

	# Test the case where the keys are identical
	dataframes["ref_zoning"] = dataframes["ref_zoning"].rename(columns={"zoning_id": "zoning"})
	ref_table["key_ref_table"] = "zoning"

	df_results = _perform_ref_tables(df, ref_table, dataframes)

	assert dfs_are_equal(df_expected, df_results, primary_key="key")


def test_merge_conflicts():

	datas = {
		"a": {
			"key": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
			"fruit": ["apple", None, None, None, "elderberry", "fig", "grape", None, None, None],
		},
		"b": {
			"key": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
			"fruit": [None, "banana", "cherry", "date", None, None, None, None, None, None],
		},
		"c": {
			"key": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
			"fruit": [None, None, None, None, None, None, None, "honeydew", "kiwi", "lemon"],
		}
	}

	dfs = {}

	for data in datas:
		df = pd.DataFrame(data=datas[data])
		dfs[data] = df

	merged = _merge_dict_of_dfs(
		dataframes=dfs,
		merge_list=["a", "b", "c"],
		settings={}
	)
	expected = ["apple", "banana", "cherry", "date", "elderberry", "fig", "grape", "honeydew", "kiwi", "lemon"]
	assert merged["fruit"].tolist() == expected
	assert [c for c in merged.columns if c.startswith("fruit_")] == []

	# Two frames, one clash: the second still fills the first's blanks.
	merged = _merge_dict_of_dfs(dataframes={"a": dfs["a"], "b": dfs["b"]}, merge_list=["a", "b"], settings={})
	assert merged["fruit"].tolist()[:5] == ["apple", "banana", "cherry", "date", "elderberry"]


def test_enrich_year_built():
	data = {
		"key": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10"],
		"sale_date": [None, None, None, "2021-01-01", None, None, None, None, None, "2022-11-15", None],
		"valid_sale": [False, False, False, True, False, False, False, False, False, True, False],
		"sale_price": [None, None, None, 100000, None, None, None, None, None, 200000, None],
		"bldg_year_built": [1990, 1991, 1992, 1993, 1994, 1995, 1996, 1997, 1998, 1999, 2000]
	}

	df = pd.DataFrame(data=data)

	df_sales = df[df["valid_sale"].eq(True)].copy().reset_index(drop=True)
	df_univ = df.copy()

	val_date = pd.to_datetime("2025-01-01")

	expected_univ = {
		"key": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10"],
		"sale_date": [None, None, None, "2021-01-01", None, None, None, None, None, "2022-11-15", None],
		"valid_sale": [False, False, False, True, False, False, False, False, False, True, False],
		"sale_price": [None, None, None, 100000, None, None, None, None, None, 200000, None],
		"bldg_year_built": [1990, 1991, 1992, 1993, 1994, 1995, 1996, 1997, 1998, 1999, 2000],
		"sale_year": [None, None, None, "2021", None, None, None, None, None, "2022", None],
		"sale_month": [None, None, None, "1", None, None, None, None, None, "11", None],
		"sale_day": [None, None, None, "1", None, None, None, None, None, "15", None],
		"sale_quarter": [None, None, None, "1", None, None, None, None, None, "4", None],
		"sale_year_month": ["NaT", "NaT", "NaT", "2021-01", "NaT", "NaT", "NaT", "NaT", "NaT", "2022-11", "NaT"],
		"sale_year_quarter": ["NaT", "NaT", "NaT", "2021Q1", "NaT", "NaT", "NaT", "NaT", "NaT", "2022Q4", "NaT"],
		"sale_age_days": [None, None, None, 1461, None, None, None, None, None, 778, None],
		"bldg_age_years": [35, 34, 33, 32, 31, 30, 29, 28, 27, 26, 25]
	}

	expected_sales = {
		"key": ["3", "9"],
		"sale_date": ["2021-01-01", "2022-11-15"],
		"valid_sale": [True, True],
		"sale_price": [100000.0, 200000.0],
		"bldg_year_built": [1993, 1999],
		"sale_year": ["2021", "2022"],
		"sale_month": ["1", "11"],
		"sale_day": ["1", "15"],
		"sale_quarter": ["1", "4"],
		"sale_year_month": ["2021-01", "2022-11"],
		"sale_year_quarter": ["2021Q1", "2022Q4"],
		"sale_age_days": [1461, 778],
		"bldg_age_years": [28.0, 23.0]
	}

	time_formats = {"sale_date":"%Y-%m-%d"}

	test_settings = {
		"modeling":{
			"metadata":{
				"valuation_date": "2025-01-01"
			}
		}
	}

	df_univ = enrich_time(df_univ, time_formats, test_settings)
	df_sales = enrich_time(df_sales, time_formats, test_settings)

	df_univ = _do_enrich_year_built(df_univ, "bldg_year_built", "bldg_age_years", val_date, False)
	df_sales = _do_enrich_year_built(df_sales, "bldg_year_built", "bldg_age_years", val_date, True)

	df_univ_expected = pd.DataFrame(data=expected_univ)
	df_sales_expected = pd.DataFrame(data=expected_sales)

	for thing in ["sale_year", "sale_month", "sale_quarter", "sale_age_days"]:
		df_univ[thing] = df_univ[thing].astype("Int64").astype("string")
		df_sales[thing] = df_sales[thing].astype("Int64").astype("string")
		df_univ_expected[thing] = df_univ_expected[thing].astype("Int64").astype("string")
		df_sales_expected[thing] = df_sales_expected[thing].astype("Int64").astype("string")

	for thing in ["sale_date", "sale_year_month", "sale_year_quarter", "sale_age_days"]:
		df_univ[thing] = df_univ[thing].astype("string")
		df_sales[thing] = df_sales[thing].astype("string")
		df_univ_expected[thing] = df_univ_expected[thing].astype("string")
		df_sales_expected[thing] = df_sales_expected[thing].astype("string")

	assert dfs_are_equal(df_univ, df_univ_expected, primary_key="key")
	assert dfs_are_equal(df_sales, df_sales_expected, primary_key="key")


def test_get_sales_from_sup():
	data = {
		"key": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10"],
		"sale_date": [None, None, None, "2021-01-01", None, None, None, None, None, "2022-11-15", None],
		"valid_sale": [False, False, False, True, False, False, False, False, False, True, False],
		"sale_price": [None, None, None, 100000, None, None, None, None, None, 200000, None],
		"bldg_year_built": [1990, 1991, 1992, 1993, 1994, 1995, 1996, 1997, 1998, 1999, 2000],
		"bldg_quality_txt": ["average", "average", "average", "average", "average", "average", "average", "average", "average", "average", "average"],
		"land_class": ["R", "R", "R", "R", "R", "R", "R", "R", "R", "R", "R"],
	}

	df = pd.DataFrame(data=data)

	df_sales = df[df["valid_sale"].eq(True)].copy().reset_index(drop=True)
	df_sales = df_sales.drop(columns=["land_class"])
	df_sales["bldg_quality_txt"] = "good"

	df_univ = df.copy()

	sup = SalesUniversePair(sales=df_sales, universe=df_univ)

	df_sales_hydrated = get_hydrated_sales_from_sup(sup).reset_index(drop=True)

	data_expected = {
		"key": ["3", "9"],
		"sale_date": ["2021-01-01", "2022-11-15"],
		"valid_sale": [True, True],
		"sale_price": [100000.0, 200000.0],
		"bldg_year_built": [1993, 1999],
		"bldg_quality_txt": ["good", "good"],
		"land_class": ["R", "R"],
	}
	df_expected = pd.DataFrame(data=data_expected)

	assert dfs_are_equal(df_sales_hydrated, df_expected, primary_key="key")


def test_combine_dfs():
	data_1 = {
		"key": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
		"fruit": ["apple", "banana", "cherry", "date", "elderberry", None, None, None, None, None],
		"color": [None, "yellow", "red", "brown", "purple", "green", "purple", "green", "brown", "yellow"]
	}

	data_2 = {
		"key": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
		"fruit": ["APPLE", "BANANA", "CHERRY", "DATE", "ELDERBERRY", "FIG", "GRAPE", "HONEYDEW", "KIWI", "LEMON"],
		"color": ["RED", "YELLOW", "RED", "BROWN", "PURPLE", "GREEN", "PURPLE", "GREEN", "BROWN", "YELLOW"]
	}

	data_3 = {
		"key": ["0", "1", "2", "3"],
		"fruit": ["grape", "graper", "grapest", "graperlative"],
		"color": ["purple", "purpler", "purplest", "purplerlative"]
	}

	df1 = pd.DataFrame(data=data_1)
	df2 = pd.DataFrame(data=data_2)
	df3 = pd.DataFrame(data=data_3)

	expected_1 = {
		"key": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
		"fruit": ["apple", "banana", "cherry", "date", "elderberry", "FIG", "GRAPE", "HONEYDEW", "KIWI", "LEMON"],
		"color": ["RED", "yellow", "red", "brown", "purple", "green", "purple", "green", "brown", "yellow"]
	}
	expected_2 = {
		"key": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
		"fruit": ["APPLE", "BANANA", "CHERRY", "DATE", "ELDERBERRY", "FIG", "GRAPE", "HONEYDEW", "KIWI", "LEMON"],
		"color": ["RED", "YELLOW", "RED", "BROWN", "PURPLE", "GREEN", "PURPLE", "GREEN", "BROWN", "YELLOW"]
	}
	expected_3 = {
		"key": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
		"fruit": ["apple", "banana", "cherry", "date", "elderberry", None, None, None, None, None],
		"color": ["purple", "yellow", "red", "brown", "purple", "green", "purple", "green", "brown", "yellow"]
	}
	expected_4 = {
		"key": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
		"fruit": ["grape", "graper", "grapest", "graperlative", "elderberry", None, None, None, None, None],
		"color": ["purple", "purpler", "purplest", "purplerlative", "purple", "green", "purple", "green", "brown", "yellow"]
	}
	expected1 = pd.DataFrame(data=expected_1)
	expected2 = pd.DataFrame(data=expected_2)
	expected3 = pd.DataFrame(data=expected_3)
	expected4 = pd.DataFrame(data=expected_4)

	merged1 = combine_dfs(df1, df2, df2_stomps=False)
	merged2 = combine_dfs(df1, df2, df2_stomps=True)
	merged3 = combine_dfs(df1, df3, df2_stomps=False)
	merged4 = combine_dfs(df1, df3, df2_stomps=True)

	display(merged1)
	display(expected1)

	assert dfs_are_equal(merged1, expected1, primary_key="key")
	assert dfs_are_equal(merged2, expected2, primary_key="key")
	assert dfs_are_equal(merged3, expected3, primary_key="key")
	assert dfs_are_equal(merged4, expected4, primary_key="key")


def test_merge_and_stomp_dfs():
	data_1 = {
		"key": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
		"fruit": ["apple", "banana", "cherry", "date", "elderberry", None, None, None, None, None],
		"color": [None, "yellow", "red", "brown", "purple", "green", "purple", "green", "brown", "yellow"]
	}

	data_2 = {
		"key": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
		"fruit": ["APPLE", "BANANA", "CHERRY", "DATE", "ELDERBERRY", "FIG", "GRAPE", "HONEYDEW", "KIWI", "LEMON"],
		"color": ["RED", "YELLOW", "RED", "BROWN", "PURPLE", "GREEN", "PURPLE", "GREEN", "BROWN", "YELLOW"]
	}

	data_3 = {
		"key": ["0", "1", "2", "3"],
		"fruit": ["grape", "graper", "grapest", "graperlative"],
		"color": ["purple", "purpler", "purplest", "purplerlative"]
	}

	df1 = pd.DataFrame(data=data_1)
	df2 = pd.DataFrame(data=data_2)
	df3 = pd.DataFrame(data=data_3)

	expected_1 = {
		"key": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
		"fruit": ["apple", "banana", "cherry", "date", "elderberry", "FIG", "GRAPE", "HONEYDEW", "KIWI", "LEMON"],
		"color": ["RED", "yellow", "red", "brown", "purple", "green", "purple", "green", "brown", "yellow"]
	}
	expected_2 = {
		"key": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
		"fruit": ["APPLE", "BANANA", "CHERRY", "DATE", "ELDERBERRY", "FIG", "GRAPE", "HONEYDEW", "KIWI", "LEMON"],
		"color": ["RED", "YELLOW", "RED", "BROWN", "PURPLE", "GREEN", "PURPLE", "GREEN", "BROWN", "YELLOW"]
	}
	expected_3 = {
		"key": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
		"fruit": ["apple", "banana", "cherry", "date", "elderberry", None, None, None, None, None],
		"color": ["purple", "yellow", "red", "brown", "purple", "green", "purple", "green", "brown", "yellow"]
	}
	expected_4 = {
		"key": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
		"fruit": ["grape", "graper", "grapest", "graperlative", "elderberry", None, None, None, None, None],
		"color": ["purple", "purpler", "purplest", "purplerlative", "purple", "green", "purple", "green", "brown", "yellow"]
	}
	expected1 = pd.DataFrame(data=expected_1)
	expected2 = pd.DataFrame(data=expected_2)
	expected3 = pd.DataFrame(data=expected_3)
	expected4 = pd.DataFrame(data=expected_4)

	merged1 = merge_and_stomp_dfs(df1, df2, df2_stomps=False)
	merged2 = merge_and_stomp_dfs(df1, df2, df2_stomps=True)
	merged3 = merge_and_stomp_dfs(df1, df3, df2_stomps=False)
	merged4 = merge_and_stomp_dfs(df1, df3, df2_stomps=True)

	assert dfs_are_equal(merged1, expected1, primary_key="key")
	assert dfs_are_equal(merged2, expected2, primary_key="key")
	assert dfs_are_equal(merged3, expected3, primary_key="key")
	assert dfs_are_equal(merged4, expected4, primary_key="key")


def test_update_sales():
	sales = {
		"key": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
		"sale_price": [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000],
		"sale_price_time_adj": [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000],
		"sale_date": ["2025-01-01", "2025-01-01", "2025-01-01", "2025-01-01", "2025-01-01", "2025-01-01", "2025-01-01", "2025-01-01", "2025-01-01", "2025-01-01"],
		"key_sale": ["0---2025-01-01", "1---2025-01-01", "2---2025-01-01", "3---2025-01-01", "4---2025-01-01", "5---2025-01-01", "6---2025-01-01", "7---2025-01-01", "8---2025-01-01", "9---2025-01-01"],
		"suspicious": [True, True, True, False, False, False, False, False, False, False],
		"valid_sale": [True, True, True, True, True, True, True, True, True, True]
	}
	univ = {
		"key": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
		"bldg_area_finished_sqft": [1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000],
		"land_area_sqft": [10000, 20000, 30000, 40000, 50000, 60000, 70000, 80000, 90000, 100000]
	}
	df_sales = pd.DataFrame(sales)
	df_univ = pd.DataFrame(univ)

	sup = SalesUniversePair(
		sales=df_sales,
		universe=df_univ
	)

	df_sales = sup.sales.copy()

	df_sales.loc[df_sales["suspicious"].eq(True), "valid_sale"] = False
	df_sales = df_sales[df_sales["valid_sale"].eq(True)]

	num_valid_before = len(sup.sales[sup.sales["valid_sale"].eq(True)])
	len_before = len(sup.sales)

	sup.update_sales(df_sales, allow_remove_rows=True)

	num_valid_after = len(sup.sales[sup.sales["valid_sale"].eq(True)])
	len_after = len(sup.sales)

	assert num_valid_before == 10
	assert len_before == 10
	assert num_valid_after == 7
	assert len_after == 7


def test_street_text_columns_fill_absent_road_slots():
	"""Parcels fronting fewer than four roads must get UNKNOWN, not "None".

	The street pivot emits slots 1..4 per parcel. _finish_df_streets filled the
	numeric stubs (frontage / depth / dist_to_road) with 0.0 but left the textual
	ones missing, and since these fields are not in the settings' categorical list
	the residual fill in cleaning never reached them either -- so a later string
	cast rendered them as the literal text "None" and fed models a junk category.
	"""
	from openavmkit.data import _fill_street_text_columns

	df = pd.DataFrame({
		"key": ["a", "b", "c", "d"],
		"osm_road_name_1": ["Main St", None, np.nan, "None"],
		"osm_road_type_2": ["residential", None, "nan", "<NA>"],
		"osm_road_face_3": [None, None, None, None],
		"osm_frontage_ft_1": [1.0, 2.0, 3.0, 4.0],
	})
	out = _fill_street_text_columns(df.copy())

	# real values survive; every flavour of missing becomes UNKNOWN
	assert out["osm_road_name_1"].tolist() == ["Main St", "UNKNOWN", "UNKNOWN", "UNKNOWN"]
	assert out["osm_road_type_2"].tolist() == ["residential", "UNKNOWN", "UNKNOWN", "UNKNOWN"]
	assert out["osm_road_face_3"].tolist() == ["UNKNOWN"] * 4
	# numeric siblings are left alone
	assert out["osm_frontage_ft_1"].tolist() == [1.0, 2.0, 3.0, 4.0]
	# nothing junk-looking survives anywhere
	for col in out.columns:
		assert not out[col].astype(str).isin(["None", "nan", "NaN", "<NA>"]).any()


def test_street_text_fill_handles_pre_rename_columns():
	"""The helper runs both before and after the osm_ prefix rename."""
	from openavmkit.data import _fill_street_text_columns

	df = pd.DataFrame({"key": ["a"], "road_name_1": [None], "road_face_4": [None]})
	out = _fill_street_text_columns(df.copy())
	assert out["road_name_1"].tolist() == ["UNKNOWN"]
	assert out["road_face_4"].tolist() == ["UNKNOWN"]


def test_sale_age_guards_invalid_year_built():
	"""year_built of 0 with a valid sale year must not yield a ~2000-year-old building.

	The non-sales branch already guarded the year-built side; the sales branch only
	guarded sale_year, so the assessor placeholder 0 produced an age of ~2024.
	"""
	from datetime import datetime
	val_date = datetime(2025, 1, 1)

	df = pd.DataFrame({
		"key": ["ok", "zero", "null", "negative"],
		"bldg_year_built": [1990, 0, None, -1],
		"sale_year": [2020, 2020, 2020, 2020]
	})
	out = _do_enrich_year_built(df, "bldg_year_built", "bldg_age_years", val_date, True)
	# a missing year built stays blank so hydration can fill it from the universe
	ages = out.set_index("key")["bldg_age_years"]
	assert ages[["ok", "zero", "negative"]].tolist() == [30, 0, 0]
	assert pd.isna(ages["null"])
	assert out["bldg_age_years"].max() < 500


def test_get_sale_field_falls_back_when_adjusted_column_absent():
	"""With time adjustment on, naming a column the frame doesn't have is a KeyError
	waiting to happen; fall back to the raw sale price instead."""
	from openavmkit.data import get_sale_field
	settings = {"data": {"process": {"time_adjustment": {"use": True}}}}

	# no frame supplied -> unchanged behaviour, report the adjusted field
	assert get_sale_field(settings) == "sale_price_time_adj"
	# frame HAS the adjusted column -> use it
	df_with = pd.DataFrame({"sale_price": [1], "sale_price_time_adj": [1]})
	assert get_sale_field(settings, df_with) == "sale_price_time_adj"
	# frame LACKS it -> fall back rather than naming a missing column
	df_without = pd.DataFrame({"sale_price": [1]})
	assert get_sale_field(settings, df_without) == "sale_price"


def test_permits_teardown_sales():
	print("")

	sales = {
		"key": ["0", "1", "2", "3"],
		"valid_sale": [True, True, True, True],
		"vacant_sale": [False, False, False, False],
		"sale_price": [1, 1, 1, 1],
		"sale_date": [
			"2020-06-01",
			"2020-06-01",
			"2020-06-01",
			"2020-06-01"
		]
	}

	nan = float('nan')
	# A teardown sale = buyer purchases, then demolishes within max_days_to_demo (default 365).
	# Demos BEFORE the sale are sales of already-cleared lots and are not flagged.
	permits = {
		"key": ["0", "1", "2", "3", "3", "3"],
		"is_teardown": [True, True, True, True, True, True],
		"date": [
			              # One demo each for keys 0, 1, 2
			"2020-07-01", # IN-WINDOW:  1 month AFTER sale  -> teardown
			"2020-01-01", # BEFORE:     5 months BEFORE sale -> not a teardown (cleared lot)
			"2021-07-01", # OUT-WINDOW: 13 months AFTER sale -> not a teardown (too late)

			              # 3 demo dates for key 3 -- de-duplicate to the closest valid demo
			              # AFTER the sale, which is 2020-07-01 (30 days out).
			"2020-07-01", # in-window
			"2020-01-01", # before sale (ignored)
			"2021-07-01"  # too late
		]
	}
	expected = {
		"key": ["0", "1", "2", "3"],
		"valid_sale": [True, True, True, True],
		# is_teardown_sale=True flips vacant_sale to True (sale of effectively land-only)
		"vacant_sale": [True, False, False, True],
		"sale_price": [1, 1, 1, 1],
		"sale_date": ["2020-06-01", "2020-06-01", "2020-06-01", "2020-06-01"],
		"key_sale": ["0---2020-06-01", "1---2020-06-01", "2---2020-06-01", "3---2020-06-01"],
		"is_teardown_sale": [True, False, False, True],
		# demo_date is preserved for every key that had any matching permit, even if
		# the demo was before the sale (days_to_demo gets NaN'd, demo_date stays).
		"demo_date": ["2020-07-01", "2020-01-01", "2021-07-01", "2020-07-01"],
		"days_to_demo":[30.0, nan, 395.0, 30.0]
	}

	df_expected = pd.DataFrame(data=expected)

	df_sales = pd.DataFrame(data=sales)
	df_sales["key_sale"] = df_sales["key"] + "---" + df_sales["sale_date"]
	df_sales["sale_date"] = pd.to_datetime(df_sales["sale_date"], format="%Y-%m-%d")
	df_permits = pd.DataFrame(data=permits)
	df_permits["date"] = pd.to_datetime(df_permits["date"], format="%Y-%m-%d")

	settings = {
		"data":{
			"process":{
				"enrich":{
					"sales":{
						"permits":{
							"sources": ["permits"]
						}
					}
				}
			}
		}
	}
	s_enrich_sales = settings.get("data", {}).get("process", {}).get("enrich", {}).get("sales")
	dataframes = {"permits": df_permits}

	df_results = _enrich_permits(
		df_sales,
		s_enrich_sales,
		dataframes,
		settings,
		is_sales=True,
		verbose=True
	)

	assert dfs_are_equal(df_expected, df_results, allow_weak=True)


def test_permits_reno_sales():
	print("")

	sales = {
		"key": ["0", "1", "2", "3", "4"],
		"valid_sale": [True, True, True, True, True],
		"vacant_sale": [False, False, False, False, False],
		"sale_price": [1, 1, 1, 1, 1],
		"sale_date": [
			"2020-06-01",
			"2020-06-01",
			"2020-06-01",
			"2020-06-01",
			"2020-06-01",
		]
	}

	nan = float('nan')
	permits = {
		"key": ["0", "1", "2", "3", "3", "3", "4", "4", "4"],
		"is_renovation": [True, True, True, True, True, True, True, True, True],
		"renovation_num": [2, 3, 3, 1, 2, 3, 3, 2, 1],
		"renovation_txt": ["medium", "major", "major", "minor", "medium", "major", "major", "medium", "minor"],
		"date": [
			# reno dates for keys 1, 2, and 3
			"2020-05-01", # before the sale, picked
			"2020-07-01", # after the sale, dismissed
			"2010-06-01", # before the sale, picked

			# 3 reno dates, all for key 3 -- should de-duplicate and pick the last one (best one)
			"2020-05-01",
			"2020-05-10",
			"2020-05-20",

			# 4 reno dates, all for key 4 -- should de-duplicate and pick the first one (best one)
			"2020-05-01",
			"2020-06-01",
			"2020-07-01"
		]
	}
	expected = {
		"key": ["0", "1", "2", "3", "4"],
		"valid_sale": [True, True, True, True, True],
		"vacant_sale": [False, False, False, False, False],
		"sale_price": [1, 1, 1, 1, 1],
		"sale_date": ["2020-06-01", "2020-06-01", "2020-06-01", "2020-06-01", "2020-06-01"],
		"key_sale": ["0---2020-06-01", "1---2020-06-01", "2---2020-06-01", "3---2020-06-01", "4---2020-06-01"],
		"is_renovated": [True, False, True, True, True],
		"reno_date": ["2020-05-01", None, "2010-06-01", "2020-05-20", "2020-05-01"],
		"renovation_num": [2, None, 3, 3, 3],
		"renovation_txt": ["medium", None, "major", "major", "major"],
		"days_to_reno": [-31.0, None, -3653.0, -12.0, -31.0]
	}

	df_expected = pd.DataFrame(data=expected)
	df_expected["reno_date"] = pd.to_datetime(df_expected["reno_date"], format="%Y-%m-%d")

	df_sales = pd.DataFrame(data=sales)
	df_sales["key_sale"] = df_sales["key"] + "---" + df_sales["sale_date"]
	df_sales["sale_date"] = pd.to_datetime(df_sales["sale_date"], format="%Y-%m-%d")
	df_permits = pd.DataFrame(data=permits)
	df_permits["date"] = pd.to_datetime(df_permits["date"], format="%Y-%m-%d")

	settings = {
		"data":{
			"process":{
				"enrich":{
					"sales":{
						"permits":{
							"sources": ["permits"]
						}
					}
				}
			}
		}
	}
	s_enrich_sales = settings.get("data", {}).get("process", {}).get("enrich", {}).get("sales")
	dataframes = {"permits": df_permits}

	df_results = _enrich_permits(
		df_sales,
		s_enrich_sales,
		dataframes,
		settings,
		is_sales=True,
		verbose=True
	)

	assert dfs_are_equal(df_expected, df_results, allow_weak=True)


def _univ_permit_settings(calc_effective_age: bool = False):
	"""Settings for the universe permits path, with an explicit valuation date."""
	s_permits = {"sources": ["permits"]}
	if calc_effective_age:
		s_permits["calc_effective_age"] = True
	return {
		"modeling": {
			"metadata": {
				"valuation_date": "2020-06-01"
			}
		},
		"data": {
			"process": {
				"enrich": {
					"universe": {
						"permits": s_permits
					}
				}
			}
		}
	}


def test_permits_teardown_univ():
	print("")

	# The universe asks its questions relative to the VALUATION date (2020-06-01),
	# not a sale date: a permit dated on or after that date has not happened yet.
	univ = {
		"key": ["0", "1", "2", "3", "4"]
	}

	permits = {
		"key": ["0", "1", "2", "2", "3", "3"],
		"is_teardown": [True, True, False, True, True, False],
		"date": [
			"2020-01-01",  # key 0: only permit, a teardown before val date -> flagged

			"2020-07-01",  # key 1: teardown AFTER val date -> not yet happened, ignored

			# key 2: last qualifying permit (2020-05-01) is NOT a teardown
			"2020-05-01",  # most recent, not a teardown
			"2019-01-01",  # older teardown, superseded

			# key 3: last qualifying permit (2020-05-01) IS a teardown
			"2020-05-01",  # most recent, a teardown
			"2019-01-01",  # older, not a teardown
		]
		# key 4 has no permits at all
	}

	expected = {
		"key": ["0", "1", "2", "3", "4"],
		"last_permit_was_teardown": [True, False, False, True, False],
		# demo_date is only set when the last qualifying permit actually was a teardown
		"demo_date": ["2020-01-01", None, None, "2020-05-01", None]
	}

	df_expected = pd.DataFrame(data=expected)
	df_expected["demo_date"] = pd.to_datetime(df_expected["demo_date"], format="%Y-%m-%d")

	df_univ = pd.DataFrame(data=univ)
	df_permits = pd.DataFrame(data=permits)
	df_permits["date"] = pd.to_datetime(df_permits["date"], format="%Y-%m-%d")

	settings = _univ_permit_settings()
	s_enrich_univ = settings.get("data", {}).get("process", {}).get("enrich", {}).get("universe")

	df_results = _enrich_permits(
		df_univ,
		s_enrich_univ,
		{"permits": df_permits},
		settings,
		is_sales=False,
		verbose=True
	)

	assert dfs_are_equal(df_expected, df_results, allow_weak=True)


def test_permits_reno_univ():
	print("")

	univ = {
		"key": ["0", "1", "2", "3"]
	}

	nan = float('nan')
	permits = {
		"key": ["0", "1", "2", "2", "2"],
		"is_renovation": [True, True, True, True, True],
		"renovation_num": [2, 3, 1, 3, 3],
		"renovation_txt": ["medium", "major", "minor", "major", "major"],
		"date": [
			"2020-05-01",  # key 0: before val date -> picked

			"2020-07-01",  # key 1: AFTER val date -> dismissed

			# key 2: pick the most significant (num 3), then the most recent of those
			"2020-05-20",  # minor, more recent but less significant
			"2020-05-10",  # major, most recent major -> winner
			"2019-05-10",  # major, older
		]
		# key 3 has no permits at all
	}

	expected = {
		"key": ["0", "1", "2", "3"],
		"is_renovated": [True, False, True, False],
		"reno_date": ["2020-05-01", None, "2020-05-10", None],
		"days_to_reno": [-31.0, nan, -22.0, nan],
		"renovation_num": [2, nan, 3, nan],
		"renovation_txt": ["medium", None, "major", None]
	}

	df_expected = pd.DataFrame(data=expected)
	df_expected["reno_date"] = pd.to_datetime(df_expected["reno_date"], format="%Y-%m-%d")

	df_univ = pd.DataFrame(data=univ)
	df_permits = pd.DataFrame(data=permits)
	df_permits["date"] = pd.to_datetime(df_permits["date"], format="%Y-%m-%d")

	settings = _univ_permit_settings()
	s_enrich_univ = settings.get("data", {}).get("process", {}).get("enrich", {}).get("universe")

	df_results = _enrich_permits(
		df_univ,
		s_enrich_univ,
		{"permits": df_permits},
		settings,
		is_sales=False,
		verbose=True
	)

	assert dfs_are_equal(df_expected, df_results, allow_weak=True)


def test_permits_univ_calc_effective_age():
	print("")

	# Only a MAJOR renovation (renovation_num == 3) resets the effective year built.
	univ = {
		"key": ["0", "1", "2", "3"],
		"bldg_year_built": [1950, 1960, 1970, 1980]
	}

	permits = {
		"key": ["0", "1", "2"],
		"is_renovation": [True, True, True],
		"renovation_num": [3, 2, 1],
		"renovation_txt": ["major", "medium", "minor"],
		"date": ["2015-05-01", "2015-05-01", "2015-05-01"]
		# key 3 has no permits at all
	}

	df_univ = pd.DataFrame(data=univ)
	df_permits = pd.DataFrame(data=permits)
	df_permits["date"] = pd.to_datetime(df_permits["date"], format="%Y-%m-%d")

	settings = _univ_permit_settings(calc_effective_age=True)
	s_enrich_univ = settings.get("data", {}).get("process", {}).get("enrich", {}).get("universe")

	df_results = _enrich_permits(
		df_univ,
		s_enrich_univ,
		{"permits": df_permits},
		settings,
		is_sales=False,
		verbose=True
	)

	eff = df_results.set_index("key")["bldg_effective_year_built"]
	assert eff["0"] == 2015, "major renovation should reset effective year built"
	assert eff["1"] == 1960, "medium renovation should not reset effective year built"
	assert eff["2"] == 1970, "minor renovation should not reset effective year built"
	assert eff["3"] == 1980, "a parcel with no permits keeps its original year built"


def test_permits_univ_ignores_future_permits():
	print("")

	# A parcel whose ONLY permits post-date the valuation date must come back clean:
	# it must not inherit the teardown flag from a permit that has not happened yet.
	univ = {"key": ["0"]}
	permits = {
		"key": ["0", "0"],
		"is_teardown": [True, True],
		"date": ["2020-06-01", "2021-01-01"]  # on, and after, the valuation date
	}

	df_univ = pd.DataFrame(data=univ)
	df_permits = pd.DataFrame(data=permits)
	df_permits["date"] = pd.to_datetime(df_permits["date"], format="%Y-%m-%d")

	settings = _univ_permit_settings()
	s_enrich_univ = settings.get("data", {}).get("process", {}).get("enrich", {}).get("universe")

	df_results = _enrich_permits(
		df_univ, s_enrich_univ, {"permits": df_permits}, settings,
		is_sales=False, verbose=True
	)

	assert df_results["last_permit_was_teardown"].tolist() == [False]
	assert df_results["demo_date"].isna().all()


def test_permits_univ_reachable_through_enrich_data():
	print("")

	# The universe permits path is only useful if the pipeline actually calls it.
	# Drive the real _enrich_data entry point and confirm the universe frame comes
	# back carrying the permit columns, alongside the sales frame's own.
	import geopandas as gpd
	from shapely.geometry import Polygon
	from openavmkit.data import _enrich_data

	df_univ = pd.DataFrame({
		"key": ["0", "1"],
		"bldg_year_built": [1950, 1960]
	})
	df_sales = pd.DataFrame({
		"key": ["0", "1"],
		"key_sale": ["0---2020-06-01", "1---2020-06-01"],
		"sale_date": pd.to_datetime(["2020-06-01", "2020-06-01"]),
		"sale_price": [1, 1],
		"valid_sale": [True, True],
		"vacant_sale": [False, False]
	})
	df_permits = pd.DataFrame({
		"key": ["0", "1"],
		"is_teardown": [True, False],
		"date": pd.to_datetime(["2020-01-01", "2020-01-01"])
	})
	gdf_parcels = gpd.GeoDataFrame(
		{"key": ["0", "1"]},
		geometry=[
			Polygon([(0, 0), (0, 1), (1, 1), (1, 0)]),
			Polygon([(1, 0), (1, 1), (2, 1), (2, 0)])
		],
		crs="EPSG:4326"
	)

	settings = {"modeling": {"metadata": {"valuation_date": "2020-06-01"}}}
	# permits config lives at the top level of `enrich`, shared by both frames
	s_enrich = {"permits": {"sources": ["permits"]}}

	sup = SalesUniversePair(universe=df_univ, sales=df_sales)
	out = _enrich_data(
		sup,
		s_enrich,
		{"permits": df_permits, "geo_parcels": gdf_parcels},
		settings,
		verbose=True
	)

	# universe got the universe-flavoured columns...
	assert "last_permit_was_teardown" in out.universe.columns
	assert "demo_date" in out.universe.columns
	univ = out.universe.set_index("key")
	assert bool(univ.loc["0", "last_permit_was_teardown"]) is True
	assert bool(univ.loc["1", "last_permit_was_teardown"]) is False
	assert pd.isna(univ.loc["1", "demo_date"])

	# ...and sales still got the sales-flavoured ones
	assert "is_teardown_sale" in out.sales.columns
	assert "days_to_demo" in out.sales.columns


def test_permits_empty_sources_is_a_noop():
	print("")

	df_univ = pd.DataFrame({"key": ["0", "1"]})
	for s_permits in ({}, {"sources": []}, {"sources": None}):
		settings = {"data": {"process": {"enrich": {"universe": {"permits": s_permits}}}}}
		s_enrich_univ = settings["data"]["process"]["enrich"]["universe"]
		for is_sales in (True, False):
			df_results = _enrich_permits(
				df_univ, s_enrich_univ, {}, settings, is_sales=is_sales
			)
			assert dfs_are_equal(df_univ, df_results, allow_weak=True)


def test_boolify_series():

	bool_series = pd.Series([True, False, True, False, None])
	boolean_series = pd.Series([True, False, True, False, None]).astype("boolean")
	int_series = pd.Series([1, 0, 1, 0, None])
	mixed_series = pd.Series([1, 0, True, False, None])
	str_series_1 = pd.Series(["true", "false", "t", "f", ""])
	str_series_2 = pd.Series(["1", "0", "TRUE", "FALSE", "none"])
	str_series_3 = pd.Series(["T", "F", "y", "n", "unknown"])

	bool_series = _boolify_series(bool_series)
	boolean_series = _boolify_series(boolean_series)
	int_series = _boolify_series(int_series)
	mixed_series = _boolify_series(mixed_series)
	str_series_1 = _boolify_series(str_series_1)
	str_series_2 = _boolify_series(str_series_2)
	str_series_3 = _boolify_series(str_series_3)

	expected_series = pd.Series([True, False, True, False, False])

	series_are_equal(expected_series, bool_series)
	series_are_equal(expected_series, boolean_series)
	series_are_equal(expected_series, int_series)
	series_are_equal(expected_series, mixed_series)
	series_are_equal(expected_series, str_series_1)
	series_are_equal(expected_series, str_series_2)
	series_are_equal(expected_series, str_series_3)


# ---------------------------------------------------------------------------
# Tests for the new canonical-split helpers: 30/15/2x rule, three-tier split,
# stratification. Each test names the high-level behavior it pins down.
# ---------------------------------------------------------------------------


def test_lookback_size_defaults_preserve_legacy_fill():
	# With no constraints set, the function takes as many lookback sales as the test
	# set needs (capped by availability). This preserves the legacy behavior of
	# "fill the test set from lookback first."
	assert compute_lookback_test_size(test_count=53, lb_size=75, nlb_size=188) == 53
	assert compute_lookback_test_size(test_count=200, lb_size=75, nlb_size=188) == 75


def test_lookback_size_cap_limits_overrepresentation():
	# 2x cap: lookback share should not exceed 2x the non-lookback share.
	# With test=53, LB=75, NLB=188: cap = 2*53*75 / (188 + 2*75) = 23.5 -> 23
	n = compute_lookback_test_size(53, 75, 188, cap_ratio=2.0)
	assert n == 23

	# Verify the cap actually keeps overrepresentation at ≤ 2x:
	non_lb_test = 53 - n
	lb_share = n / 75
	nlb_share = non_lb_test / 188
	assert lb_share <= 2.0 * nlb_share + 1e-9


def test_lookback_size_petersburg_15_2x():
	# Petersburg shape (53, 75, 188) with floor=15, cap=2.0 → cap binds at 23.
	# Floor (15) is well below cap (23), so cap is what determines the result.
	n = compute_lookback_test_size(53, 75, 188, floor=15, cap_ratio=2.0)
	assert n == 23


def test_lookback_size_floor_wins_when_cap_would_go_too_low():
	# 20 lookback, 200 non-lb, test=44, floor=15, cap=2.0
	# cap_l = 2*44*20 / (200+40) = 7.3 -> 7  (would violate the 15 floor)
	# floor wins → returns 15 even though it violates 2x slightly. The floor is a
	# hard requirement for a usable ratio-study sample size.
	n = compute_lookback_test_size(44, 20, 200, floor=15, cap_ratio=2.0)
	assert n == 15


def test_lookback_size_thin_lookback_returns_all_available():
	# 10 lookback total. Even with floor=15, we can only return 10.
	n = compute_lookback_test_size(42, 10, 200, floor=15, cap_ratio=2.0)
	assert n == 10


def test_lookback_size_abundant_lookback_takes_more_than_typical_floor():
	# Big lookback (500), small non-lb (100), floor=15, cap=2.0.
	# cap_l = 2 * 120 * 500 / (100 + 1000) = 109.
	# We take as many as cap allows — 109 — well above any reasonable floor.
	# Floor is a *minimum*, not a ceiling; abundance is fine.
	n = compute_lookback_test_size(120, 500, 100, floor=15, cap_ratio=2.0)
	assert n == 109


def test_lookback_size_no_non_lookback_disables_cap():
	# When there are no non-lookback sales, the cap can't be meaningfully computed
	# (no other group to overrepresent against). The cap is disabled and the function
	# fills the test set from lookback up to the available count. This is the case
	# the legacy synthetic test_split_keys exercises.
	assert compute_lookback_test_size(180, 900, 0, floor=15, cap_ratio=2.0) == 180
	assert compute_lookback_test_size(20, 100, 0, floor=15, cap_ratio=2.0) == 20


def test_lookback_size_edge_cases():
	assert compute_lookback_test_size(0, 75, 188) == 0
	assert compute_lookback_test_size(53, 0, 188) == 0


def test_resolve_strat_fields_improved_defaults_prefer_effective_age():
	df = pd.DataFrame({
		"bldg_age_years": [10, 20, 30],
		"bldg_effective_age_years": [5, 15, 25],
		"bldg_area_finished_sqft": [1000, 2000, 3000],
		"sale_year": [2023, 2024, 2025],
	})
	settings = {"locality": {"units": "imperial"}}
	fields = _resolve_strat_fields_improved(df, settings, user_override=None)
	# Effective age preferred when present; sqft chosen for imperial units;
	# sale_year always appended.
	assert "bldg_effective_age_years" in fields
	assert "bldg_age_years" not in fields
	assert "bldg_area_finished_sqft" in fields
	assert "sale_year" in fields


def test_resolve_strat_fields_improved_falls_back_to_actual_age():
	df = pd.DataFrame({
		"bldg_age_years": [10, 20, 30],
		"bldg_area_finished_sqft": [1000, 2000, 3000],
		"sale_year": [2023, 2024, 2025],
	})
	settings = {"locality": {"units": "imperial"}}
	fields = _resolve_strat_fields_improved(df, settings, user_override=None)
	# No effective_age → fall back to actual age
	assert "bldg_age_years" in fields
	assert "bldg_effective_age_years" not in fields


def test_resolve_strat_fields_improved_user_override_respected():
	df = pd.DataFrame({
		"neighborhood": ["A", "B", "C"],
		"bldg_quality_num": [3, 4, 5],
		"sale_year": [2023, 2024, 2025],
	})
	settings = {}
	fields = _resolve_strat_fields_improved(df, settings,
		user_override=["neighborhood", "bldg_quality_num"])
	assert fields == ["neighborhood", "bldg_quality_num", "sale_year"]
	# Defaults (age, area) are NOT included when user overrides.
	assert "bldg_age_years" not in fields


def test_resolve_strat_fields_improved_drops_missing_columns():
	df = pd.DataFrame({"sale_year": [2023, 2024]})
	settings = {}
	fields = _resolve_strat_fields_improved(df, settings, user_override=None)
	# Defaults reference age and area which don't exist in this df → dropped.
	# sale_year survives.
	assert fields == ["sale_year"]


def test_build_strat_label_numeric_is_quantile_binned():
	df = pd.DataFrame({"x": list(range(100))})
	label = _build_strat_label(df, ["x"], n_bins=4)
	# 100 distinct values quantile-binned to 4 strata → 4 unique label values.
	assert label.nunique() == 4


def test_build_strat_label_categorical_preserved_as_is():
	df = pd.DataFrame({"cat": ["A", "B", "A", "C"]})
	label = _build_strat_label(df, ["cat"], n_bins=4)
	assert set(label.unique()) == {"A", "B", "C"}


def test_build_strat_label_combined_uses_cross_product():
	df = pd.DataFrame({
		"year": [2023, 2024, 2023, 2024],
		"cat": ["A", "A", "B", "B"],
	})
	label = _build_strat_label(df, ["year", "cat"], n_bins=4)
	# 2 years × 2 categories, all distinct combinations → 4 unique labels.
	assert label.nunique() == 4


def test_build_strat_label_empty_fields_returns_none():
	df = pd.DataFrame({"x": [1, 2, 3]})
	assert _build_strat_label(df, [], n_bins=4) is None
	assert _build_strat_label(df, ["nonexistent_field"], n_bins=4) is None


def test_stratified_test_sample_preserves_class_proportion():
	rng = np.random.RandomState(0)
	df = pd.DataFrame({
		"key_sale": [f"k{i}" for i in range(200)],
		"sale_year": [2023] * 100 + [2024] * 100,
	})
	train, test = _stratified_test_sample(df, n_test=40, random_seed=1337,
		strat_fields=["sale_year"])
	# Each year's representation in test should be proportional (20 each, ±1 from
	# sklearn's rounding).
	test_counts = test["sale_year"].value_counts()
	assert abs(test_counts.get(2023, 0) - 20) <= 1
	assert abs(test_counts.get(2024, 0) - 20) <= 1
	# And train+test = total
	assert len(train) + len(test) == len(df)
	assert len(test) == 40


def test_stratified_test_sample_falls_back_when_strata_too_thin():
	# Each combination of (year, cat) has only 1 sample — sklearn would raise.
	# Helper should drop fields and fall back gracefully.
	df = pd.DataFrame({
		"key_sale": [f"k{i}" for i in range(4)],
		"sale_year": [2023, 2024, 2025, 2026],
		"cat": ["A", "B", "C", "D"],
	})
	train, test = _stratified_test_sample(df, n_test=2, random_seed=1337,
		strat_fields=["sale_year", "cat"])
	assert len(test) == 2
	assert len(train) == 2


def test_three_tier_split_post_val_goes_to_test():
	# A jurisdiction where all sales are post-valuation: they should ALL go to test,
	# and the training set is empty (no leakage).
	df = pd.DataFrame({
		"key_sale": [f"k{i}" for i in range(10)],
		"sale_age_days": [-30] * 10,  # all post-val
		"sale_year": [2026] * 10,
		"vacant_sale": [False] * 10,
		"bldg_area_finished_sqft": [1500.0] * 10,
	})
	test, train = _three_tier_split(df, test_count=5, look_back_days=365,
		floor=15, cap_ratio=2.0,
		strat_fields=["sale_year"], random_seed=1337)
	# We never train on post-val sales; all 10 are reserved.
	assert len(train) == 0
	# Test got all 10 (even though we only asked for 5) — post-val takes priority
	# and is not down-sampled.
	assert len(test) == 10


def test_three_tier_split_cap_balances_train_share():
	# Petersburg-like: 117 pre-lookback (2023-24), 75 lookback (2025), test_count=53.
	# With cap=2.0, lookback contribution to test is limited; some 2025 sales go
	# to training where the model needs them.
	rng = np.random.RandomState(0)
	rows = []
	val_date = pd.Timestamp("2026-01-01")
	for yr, n in [(2023, 117), (2024, 71), (2025, 75)]:
		for i in range(n):
			sd = pd.Timestamp(f"{yr}-06-15")
			rows.append({
				"key_sale": f"{yr}-{i:04d}",
				"sale_age_days": (val_date - sd).days,
				"sale_year": yr,
				"vacant_sale": False,
				"bldg_area_finished_sqft": 1500.0,
			})
	df = pd.DataFrame(rows)
	test, train = _three_tier_split(df, test_count=53, look_back_days=365,
		floor=15, cap_ratio=2.0,
		strat_fields=["sale_year"], random_seed=1337)

	test_2025 = (test["sale_year"] == 2025).sum()
	train_2025 = (train["sale_year"] == 2025).sum()
	# At the 2x cap: 23 lookback → test, 52 lookback → train. The exact split is
	# determined by the cap math; we assert the cap is binding (23) and the floor
	# (15) is not binding for this shape.
	assert test_2025 == 23
	assert train_2025 == 52
	# 2025 is no longer 100% of test — older years contribute the remaining 30.
	assert len(test) == 53
	assert (test["sale_year"] < 2025).sum() == 30


def test_three_tier_split_legacy_default_fills_test_from_lookback():
	# With both constraints disabled (floor=None, cap_ratio=None), three-tier split
	# reproduces the old "lookback fills test first" behavior. For sf_suburban this
	# puts all 53 test slots into 2025.
	val_date = pd.Timestamp("2026-01-01")
	rows = []
	for yr, n in [(2023, 117), (2024, 71), (2025, 75)]:
		for i in range(n):
			sd = pd.Timestamp(f"{yr}-06-15")
			rows.append({
				"key_sale": f"{yr}-{i:04d}",
				"sale_age_days": (val_date - sd).days,
				"sale_year": yr,
				"vacant_sale": False,
				"bldg_area_finished_sqft": 1500.0,
			})
	df = pd.DataFrame(rows)
	test, train = _three_tier_split(df, test_count=53, look_back_days=365,
		floor=None, cap_ratio=None,
		strat_fields=["sale_year"], random_seed=1337)
	test_2025 = (test["sale_year"] == 2025).sum()
	# Legacy fill: all 53 test slots come from lookback.
	assert test_2025 == 53
	assert len(test) == 53


def test_canonical_split_petersburg_30_15_2x_end_to_end():
	# Builds a Petersburg-like sf_suburban dataset and verifies that the new
	# settings produce a temporally balanced split.
	val_date = pd.Timestamp("2026-01-01")
	rows = []
	for yr, n in [(2023, 117), (2024, 71), (2025, 75)]:
		for i in range(n):
			sd = pd.Timestamp(f"{yr}-06-15")
			rows.append({
				"key": f"{yr}-{i:04d}",
				"key_sale": f"{yr}-{i:04d}---{sd.date()}",
				"model_group": "sf",
				"valid_sale": True,
				"vacant_sale": False,
				"is_vacant": False,
				"sale_price": 200000.0,
				"sale_date": sd,
				"sale_year": yr,
				"sale_month": 6,
				"sale_day": 15,
				"sale_age_days": (val_date - sd).days,
				"bldg_area_finished_sqft": 1500.0,
				"land_area_sqft": 5000.0,
			})
	df = pd.DataFrame(rows)
	settings = {
		"modeling": {
			"metadata": {"valuation_date": "2026-01-01"},
			"instructions": {
				"test_lookback_floor": 15,
				"test_lookback_cap_ratio": 2.0,
			},
		},
		"analysis": {"ratio_study": {"look_back_years": 1}},
	}
	df_test, df_train = _perform_canonical_split("sf", df, settings,
		test_train_fraction=0.8)
	assert len(df_test) == 53
	assert len(df_train) == 210

	test_2025 = (df_test["sale_year"] == 2025).sum()
	train_2025 = (df_train["sale_year"] == 2025).sum()
	# The cap is the binding constraint; 23 lookback in test, 52 lookback in train.
	assert test_2025 == 23
	assert train_2025 == 52
	# 2025 share of training is now meaningful (~25%), not the ~10% from the
	# legacy fill.
	assert train_2025 / len(df_train) > 0.20


def test_canonical_split_default_applies_15_2x_rule():
	# The default constants (floor=15, cap_ratio=2.0) are baked into
	# _perform_canonical_split so jurisdictions get a sensible holdout shape without
	# having to opt in. With Petersburg-like proportions the cap is binding at 23.
	val_date = pd.Timestamp("2026-01-01")
	rows = []
	for yr, n in [(2023, 117), (2024, 71), (2025, 75)]:
		for i in range(n):
			sd = pd.Timestamp(f"{yr}-06-15")
			rows.append({
				"key": f"{yr}-{i:04d}",
				"key_sale": f"{yr}-{i:04d}---{sd.date()}",
				"model_group": "sf",
				"valid_sale": True,
				"vacant_sale": False,
				"is_vacant": False,
				"sale_price": 200000.0,
				"sale_date": sd,
				"sale_year": yr,
				"sale_month": 6,
				"sale_day": 15,
				"sale_age_days": (val_date - sd).days,
				"bldg_area_finished_sqft": 1500.0,
				"land_area_sqft": 5000.0,
			})
	df = pd.DataFrame(rows)
	# NO modeling.instructions block — defaults should apply.
	settings = {
		"modeling": {"metadata": {"valuation_date": "2026-01-01"}},
		"analysis": {"ratio_study": {"look_back_years": 1}},
	}
	df_test, df_train = _perform_canonical_split("sf", df, settings,
		test_train_fraction=0.8)
	# Default rule kicks in: 23 lookback (2025) test, 52 lookback train.
	test_2025 = (df_test["sale_year"] == 2025).sum()
	train_2025 = (df_train["sale_year"] == 2025).sum()
	assert test_2025 == 23
	assert train_2025 == 52


def test_canonical_split_explicit_none_disables_default_rule():
	# Setting all three knobs to None in settings explicitly opts out of the default
	# rule and restores the legacy "fill test from lookback first" behavior.
	val_date = pd.Timestamp("2026-01-01")
	rows = []
	for yr, n in [(2023, 117), (2024, 71), (2025, 75)]:
		for i in range(n):
			sd = pd.Timestamp(f"{yr}-06-15")
			rows.append({
				"key": f"{yr}-{i:04d}",
				"key_sale": f"{yr}-{i:04d}---{sd.date()}",
				"model_group": "sf",
				"valid_sale": True,
				"vacant_sale": False,
				"is_vacant": False,
				"sale_price": 200000.0,
				"sale_date": sd,
				"sale_year": yr,
				"sale_month": 6,
				"sale_day": 15,
				"sale_age_days": (val_date - sd).days,
				"bldg_area_finished_sqft": 1500.0,
				"land_area_sqft": 5000.0,
			})
	df = pd.DataFrame(rows)
	settings = {
		"modeling": {
			"metadata": {"valuation_date": "2026-01-01"},
			"instructions": {
				"test_lookback_floor": None,
				"test_lookback_cap_ratio": None,
			},
		},
		"analysis": {"ratio_study": {"look_back_years": 1}},
	}
	df_test, df_train = _perform_canonical_split("sf", df, settings,
		test_train_fraction=0.8)
	test_2025 = (df_test["sale_year"] == 2025).sum()
	train_2025 = (df_train["sale_year"] == 2025).sum()
	# Legacy fill: all 53 test slots come from lookback; only 22 of 75 lookback
	# sales remain for training.
	assert test_2025 == 53
	assert train_2025 == 22

# ---------------------------------------------------------------------------
# Parcel-grouped CV fold assignment (_assign_grouped_folds). The core guarantee
# these pin down: all sales of one parcel land in the SAME fold, so a repeat-sale
# parcel never appears in both a fold's train and its holdout (entity-level leak).
# ---------------------------------------------------------------------------

def test_assign_grouped_folds_keeps_parcel_in_one_fold():
	# 50 parcels, each sold twice (same key) → repeat-sale parcels everywhere.
	rows = []
	for p in range(50):
		for s in range(2):
			rows.append({"key": f"p{p}", "key_sale": f"p{p}-s{s}",
				"sale_year": 2024 + (p % 2)})
	df = pd.DataFrame(rows)
	folds = _assign_grouped_folds(df, n_folds=5, random_seed=1337,
		strat_fields=["sale_year"])
	df["fold"] = folds.values
	# The anti-leakage guarantee: every parcel's sales share exactly one fold.
	per_parcel_folds = df.groupby("key")["fold"].nunique()
	assert (per_parcel_folds == 1).all()
	# Full coverage: every fold used, no unassigned rows.
	assert set(df["fold"].unique()) == set(range(5))
	assert (df["fold"] >= 0).all()


def test_assign_grouped_folds_singletons_full_coverage():
	# All-singleton parcels → behaves like stratified k-fold: balanced, full coverage.
	df = pd.DataFrame({
		"key": [f"p{i}" for i in range(200)],
		"key_sale": [f"p{i}-s0" for i in range(200)],
		"sale_year": [2023] * 100 + [2024] * 100,
	})
	folds = _assign_grouped_folds(df, n_folds=5, random_seed=1337,
		strat_fields=["sale_year"])
	counts = pd.Series(folds.values).value_counts()
	assert set(counts.index) == set(range(5))
	assert counts.min() >= 30 and counts.max() <= 50  # ~40 each


def test_assign_grouped_folds_degrades_on_thin_strata():
	# Each (year, cat) combo is unique → StratifiedGroupKFold raises; must degrade
	# to a coarser label / GroupKFold rather than crash, and still cover everything.
	rows = [{"key": f"p{p}", "key_sale": f"p{p}-s0",
		"sale_year": 2020 + p, "cat": f"c{p}"} for p in range(20)]
	df = pd.DataFrame(rows)
	folds = _assign_grouped_folds(df, n_folds=5, random_seed=1337,
		strat_fields=["sale_year", "cat"])
	assert (folds >= 0).all()
	assert set(folds.unique()) == set(range(5))


def test_assign_grouped_folds_deterministic():
	df = pd.DataFrame({
		"key": [f"p{i % 40}" for i in range(120)],
		"key_sale": [f"s{i}" for i in range(120)],
		"sale_year": [2023 + (i % 3) for i in range(120)],
	})
	f1 = _assign_grouped_folds(df, 5, 1337, ["sale_year"])
	f2 = _assign_grouped_folds(df, 5, 1337, ["sale_year"])
	assert (f1.values == f2.values).all()


def _synth_cv_sales():
	"""Synthetic model-group sales: repeat-sale parcels + post-val sales."""
	rows = []
	# 80 single-sale parcels (trainable)
	for i in range(80):
		rows.append({"key": f"p{i}", "key_sale": f"p{i}-a",
			"sale_age_days": 100 + (i % 300), "sale_year": 2024 + (i % 2)})
	# 20 repeat-sale parcels, 2 trainable sales each (same key)
	for i in range(80, 100):
		for s in ("a", "b"):
			rows.append({"key": f"p{i}", "key_sale": f"p{i}-{s}",
				"sale_age_days": 120 + (i % 200), "sale_year": 2024 + (i % 2)})
	# 15 post-valuation sales (sale_age_days < 0) — never train
	for i in range(100, 115):
		rows.append({"key": f"p{i}", "key_sale": f"p{i}-a",
			"sale_age_days": -30, "sale_year": 2026})
	df = pd.DataFrame(rows)
	df["model_group"] = "res_sf"
	df["vacant_sale"] = False
	df["bldg_age_years"] = 20
	df["bldg_area_finished_sqft"] = 1800.0
	return df


def test_perform_canonical_folds_coverage_grouping_postval():
	df = _synth_cv_sales()
	out = _perform_canonical_folds("res_sf", df, {}, n_folds=5, random_seed=1337)
	# Every input sale is represented exactly once.
	assert len(out) == len(df)
	assert set(out["key_sale"]) == set(df["key_sale"].astype(str))
	# Post-val sales: never train, no fold.
	post = out[out["train_eligible"] != True]
	assert len(post) == 15
	assert (post["fold"] == -1).all()
	# Trainable sales: assigned to folds 0..4, full coverage.
	train = out[out["train_eligible"] == True]
	assert set(train["fold"].unique()) == set(range(5))
	# Grouping guarantee: no parcel key spans more than one fold.
	assert (train.groupby("key")["fold"].nunique() == 1).all()


def test_read_fold_keys_roundtrip(tmp_path, monkeypatch):
	monkeypatch.chdir(tmp_path)
	df = _synth_cv_sales()
	out = _perform_canonical_folds("res_sf", df, {}, n_folds=5, random_seed=1337)
	os.makedirs("out/models/res_sf/_data", exist_ok=True)
	out.to_csv("out/models/res_sf/_data/folds.csv", index=False)

	fd = _read_fold_keys("res_sf")
	assert fd is not None
	assert fd["n_folds"] == 5
	# train_all excludes post-val; post_val has the 15.
	assert len(fd["post_val"]) == 15
	trainable_keys = set(df[df["sale_age_days"] >= 0]["key_sale"].astype(str))
	assert set(fd["train_all"]) == trainable_keys
	# Per fold: holdout + train partition the trainable set, disjoint, and no parcel leaks.
	train_df = out[out["train_eligible"] == True].copy()
	key_of = dict(zip(train_df["key_sale"].astype(str), train_df["key"].astype(str)))
	for holdout_keys, train_keys in fd["folds"]:
		hset, tset = set(holdout_keys), set(train_keys)
		assert hset.isdisjoint(tset)
		assert hset | tset == trainable_keys
		# parcel of any held-out sale must not appear in the training keys
		holdout_parcels = {key_of[k] for k in hset}
		train_parcels = {key_of[k] for k in tset}
		assert holdout_parcels.isdisjoint(train_parcels)


def test_do_write_canonical_split_cv_mode_writes_folds(tmp_path, monkeypatch):
	# n_folds > 1 (CV mode) writes folds.csv and NOT the legacy single-split keys.
	monkeypatch.chdir(tmp_path)
	df = _synth_cv_sales()
	_do_write_canonical_split("res_sf", df, {}, random_seed=1337, n_folds=5)
	base = "out/models/res_sf/_data"
	assert os.path.exists(f"{base}/folds.csv")
	assert not os.path.exists(f"{base}/train_keys.csv")
	fd = _read_fold_keys("res_sf")
	assert fd is not None and fd["n_folds"] == 5
	assert len(fd["post_val"]) == 15


def _cb_fold_params(grow_policy, max_leaves=None, depth=6):
	"""A fold params.json in the shape `_tune_catboost` actually saves (optuna best_params).

	Mirrors out/models/<mg>/main/cv_fold<k>/catboost_params.json: only the keys the trial
	suggested, so `max_leaves` is present exactly when the trial picked Lossguide.
	"""
	d = {
		"iterations": 979,
		"learning_rate": 0.1396,
		"depth": depth,
		"border_count": 61,
		"random_strength": 5.979,
		"reg_lambda": 4.068,
		"bagging_temperature": 0.885,
		"grow_policy": grow_policy,
	}
	if max_leaves is not None:
		d["max_leaves"] = max_leaves
	return d


def _assert_catboost_accepts(params):
	"""Ask CatBoost itself whether the config is legal, rather than trusting our own rule.

	Mirrors the three steps `CatBoost._prepare_train_params` runs before training, which is
	where the real failure surfaced: synonym normalization (reg_lambda -> l2_leaf_reg), type
	cast, then the native validator.
	"""
	from catboost.core import _process_synonyms, _params_type_cast
	from catboost._catboost import _check_train_params
	p = dict(params)
	_process_synonyms(p)
	_check_train_params(_params_type_cast(p))


def test_aggregate_fold_params_drops_orphaned_max_leaves():
	from openavmkit.model_runner import _aggregate_fold_params
	# The us-nc-wake mobile_manufactured case: four Depthwise folds and one Lossguide fold.
	# Voting each key independently elected grow_policy=Depthwise but kept the lone
	# Lossguide fold's max_leaves, and CatBoost refuses to fit that combination at all.
	folds = [
		_cb_fold_params("Depthwise"),
		_cb_fold_params("Depthwise"),
		_cb_fold_params("Depthwise"),
		_cb_fold_params("Lossguide", max_leaves=69, depth=10),
		_cb_fold_params("Depthwise"),
	]
	agg = _aggregate_fold_params(folds)
	assert agg["grow_policy"] == "Depthwise"
	assert "max_leaves" not in agg
	_assert_catboost_accepts(agg)


def test_aggregate_fold_params_keeps_max_leaves_when_lossguide_wins():
	from openavmkit.model_runner import _aggregate_fold_params
	# The child is only dropped when its parent forbids it -- a Lossguide majority keeps it,
	# aggregated over just the folds that carried it.
	folds = [
		_cb_fold_params("Lossguide", max_leaves=64),
		_cb_fold_params("Lossguide", max_leaves=64),
		_cb_fold_params("Lossguide", max_leaves=80),
		_cb_fold_params("Depthwise"),
		_cb_fold_params("SymmetricTree"),
	]
	agg = _aggregate_fold_params(folds)
	assert agg["grow_policy"] == "Lossguide"
	# max_leaves is a discrete HP, so it takes the mode over the folds that carried it.
	assert agg["max_leaves"] == 64
	_assert_catboost_accepts(agg)


def test_aggregate_fold_params_is_always_a_valid_catboost_config():
	from openavmkit.model_runner import _aggregate_fold_params
	# Exhaustive over every way 5 folds can split across the three grow policies, checked
	# against CatBoost's own parameter validator. This is the guarantee that matters: the
	# aggregate must never be a config the engine rejects, whatever the folds voted.
	import itertools

	policies = ("SymmetricTree", "Depthwise", "Lossguide")
	for combo in itertools.product(policies, repeat=5):
		folds = [
			_cb_fold_params(gp, max_leaves=(31 + 10 * i) if gp == "Lossguide" else None)
			for i, gp in enumerate(combo)
		]
		agg = _aggregate_fold_params(folds)
		_assert_catboost_accepts(agg)
		# And the invariant behind it: max_leaves survives only alongside Lossguide.
		assert ("max_leaves" in agg) == (agg["grow_policy"] == "Lossguide"), combo


def test_aggregate_fold_params_median_continuous_mode_discrete():
	# Median for continuous HPs; mode for discrete/multimodal + categorical HPs.
	from openavmkit.model_runner import _aggregate_fold_params
	folds = [
		{"learning_rate": 0.02, "max_depth": 15, "subsample": 0.76, "grow_policy": "lossguide"},
		{"learning_rate": 0.03, "max_depth": 15, "subsample": 0.80, "grow_policy": "lossguide"},
		{"learning_rate": 0.05, "max_depth": 5,  "subsample": 0.70, "grow_policy": "depthwise"},
		{"learning_rate": 0.04, "max_depth": 15, "subsample": 0.90, "grow_policy": "lossguide"},
		{"learning_rate": 0.02, "max_depth": 5,  "subsample": 0.60, "grow_policy": "depthwise"},
	]
	agg = _aggregate_fold_params(folds)
	assert agg["max_depth"] == 15 and isinstance(agg["max_depth"], int)   # mode, int-preserved
	assert agg["grow_policy"] == "lossguide"                              # categorical mode
	assert abs(agg["learning_rate"] - 0.03) < 1e-9                        # continuous median
	# keys present in only some folds are aggregated over those folds
	agg2 = _aggregate_fold_params(folds + [{"max_leaves": 64, "max_depth": 5}])
	assert agg2["max_leaves"] == 64


# --------------------------------------------------------------------------------------
# Spatial lag: kernel, CV split fallback, and the out-of-fold guarantee
# --------------------------------------------------------------------------------------


def test_spatial_lag_kernel_matches_hand_computed_gaussian():
	# One target sitting exactly on source A, a second source 100m away.
	coords = np.array([[0.0, 0.0], [100.0, 0.0]])
	values = np.array([100_000.0, 300_000.0])
	lag, conf = _spatial_lag_kernel(coords, values, np.array([[0.0, 0.0]]), k=2, d_scale=800.0)
	# sigma = mean(0, 100) = 50 -> weights = [exp(0), exp(-100^2 / (2*50^2))] = [1, exp(-2)]
	w = np.array([1.0, np.exp(-2.0)])
	w = w / w.sum()
	assert abs(lag[0] - float((w * values).sum())) < 1e-9
	# Distance-zero neighbor means near-total confidence.
	assert conf[0] > 0.99


def test_spatial_lag_kernel_clamps_k_to_available_sources():
	# k=5 requested but only one source exists: clamp rather than crash.
	lag, conf = _spatial_lag_kernel(
		np.array([[0.0, 0.0]]),
		np.array([250_000.0]),
		np.array([[10.0, 0.0], [20.0, 0.0]]),
		k=5,
		d_scale=800.0,
	)
	assert lag.shape == (2,)
	assert np.allclose(lag, 250_000.0)


def test_spatial_lag_kernel_returns_nan_for_targets_without_geometry():
	# cKDTree rejects non-finite query points; those rows must come back NaN, not raise.
	coords = np.array([[0.0, 0.0], [10.0, 0.0]])
	values = np.array([100.0, 200.0])
	targets = np.array([[5.0, 0.0], [np.nan, np.nan]])
	lag, conf = _spatial_lag_kernel(coords, values, targets, k=2, d_scale=800.0)
	assert np.isfinite(lag[0])
	assert np.isnan(lag[1])
	assert conf[1] == 0.0


def test_read_split_keys_falls_back_to_cv_folds(tmp_path, monkeypatch):
	# CV mode writes only folds.csv. read_split_keys must collapse it to the same single
	# split Phase 2 uses instead of returning empty arrays (which silently blanked out
	# every sale-derived enrichment upstream of the model runner).
	monkeypatch.chdir(tmp_path)
	df = _synth_cv_sales()
	_do_write_canonical_split("res_sf", df, {}, random_seed=1337, n_folds=5)
	assert not os.path.exists("out/models/res_sf/_data/train_keys.csv")

	with warnings.catch_warnings(record=True) as caught:
		warnings.simplefilter("always")
		test_keys, train_keys = read_split_keys("res_sf")
	assert not [w for w in caught if "No split keys found" in str(w.message)]

	assert set(train_keys) == set(df[df["sale_age_days"] >= 0]["key_sale"].astype(str))
	assert set(test_keys) == set(df[df["sale_age_days"] < 0]["key_sale"].astype(str))


def test_read_split_keys_still_warns_when_nothing_on_disk(tmp_path, monkeypatch):
	monkeypatch.chdir(tmp_path)
	with warnings.catch_warnings(record=True) as caught:
		warnings.simplefilter("always")
		test_keys, train_keys = read_split_keys("res_sf")
	assert [w for w in caught if "No split keys found" in str(w.message)]
	assert len(test_keys) == 0 and len(train_keys) == 0


def _synth_spatial_sup():
	"""A 10x10 grid of parcels, one valid sale each, all in one model group.

	Sale prices are deliberately scattered (not spatially smooth) so that a parcel's own
	price is far from any neighborhood average -- which is what makes self-leak visible.
	"""
	import geopandas as gpd
	from shapely.geometry import Point

	n = 10
	rows = []
	for i in range(n):
		for j in range(n):
			idx = i * n + j
			rows.append({
				"key": f"p{idx}",
				"latitude": 35.0 + i * 0.005,
				"longitude": -78.0 + j * 0.005,
				"sale_price_time_adj": float(100_000 + (idx * 7919) % 900_000),
			})
	df = pd.DataFrame(rows)
	df["model_group"] = "res_sf"
	df["land_area_sqft"] = 8000.0
	df["bldg_area_finished_sqft"] = 1800.0
	df["bldg_age_years"] = 20.0

	univ = gpd.GeoDataFrame(
		df.drop(columns=["sale_price_time_adj"]).copy(),
		geometry=[Point(lon, lat) for lon, lat in zip(df["longitude"], df["latitude"])],
		crs="EPSG:4326",
	)
	sales = df[["key", "sale_price_time_adj"]].copy()
	sales["key_sale"] = sales["key"] + "-a"
	sales["sale_price"] = sales["sale_price_time_adj"]
	sales["valid_sale"] = True
	sales["vacant_sale"] = False
	sales["sale_age_days"] = 100
	sales["sale_year"] = 2024
	return SalesUniversePair(sales, univ)


_SPATIAL_SETTINGS = {
	"modeling": {
		"model_groups": {"res_sf": {}},
		"instructions": {"cv_folds": 5, "random_seed": 1337},
	},
	"data": {"process": {"enrich": {"spatial_lag": {"model_groups": {
		"res_sf": {"sample_from": ["res_sf"]}
	}}}}},
}


def test_spatial_lag_is_out_of_fold_for_sales_under_cv(tmp_path, monkeypatch):
	# Under CV the sales rows and the universe rows must see DIFFERENT surfaces: the
	# universe keeps the full-information one (it is never a holdout), the sales rows get
	# a per-fold one.
	monkeypatch.chdir(tmp_path)
	sup = _synth_spatial_sup()
	hydrated = get_hydrated_sales_from_sup(sup)
	_do_write_canonical_split("res_sf", hydrated, _SPATIAL_SETTINGS, random_seed=1337, n_folds=5)
	assert os.path.exists("out/models/res_sf/_data/folds.csv")

	out = _enrich_sup_spatial_lag_for_model_group(sup, _SPATIAL_SETTINGS, "res_sf")
	col = "spatial_lag_sale_price_time_adj"
	assert col in out.sales.columns
	assert col in out.universe.columns
	assert out.sales[col].notna().all()

	sales_lag = out.sales.set_index("key")[col]
	univ_lag = out.universe.set_index("key")[col]
	# Genuinely two distinct surfaces, not an accidental copy of one.
	assert (sales_lag != univ_lag.loc[sales_lag.index]).all()


def test_spatial_lag_sales_side_is_immune_to_own_sale_price(tmp_path, monkeypatch):
	# The leak this guards: the surface is queried at EVERY universe centroid, so a parcel
	# holding a training sale finds its own sale at distance 0 and the Gaussian kernel
	# hands back a large slice of its own price. Under CV that parcel is some fold's
	# holdout, so its own price must not reach its own feature. Perturbing one sale price
	# and re-running is the direct test of that.
	monkeypatch.chdir(tmp_path)
	sup = _synth_spatial_sup()
	hydrated = get_hydrated_sales_from_sup(sup)
	# Written once, so both runs below share an identical fold assignment.
	_do_write_canonical_split("res_sf", hydrated, _SPATIAL_SETTINGS, random_seed=1337, n_folds=5)

	col = "spatial_lag_sale_price_time_adj"
	base = _enrich_sup_spatial_lag_for_model_group(sup, _SPATIAL_SETTINGS, "res_sf")

	target = "p42"
	bumped = SalesUniversePair(sup.sales.copy(), sup.universe.copy())
	bumped.sales.loc[bumped.sales["key"].eq(target), "sale_price_time_adj"] *= 10.0
	after = _enrich_sup_spatial_lag_for_model_group(bumped, _SPATIAL_SETTINGS, "res_sf")

	b_sales = base.sales.set_index("key")[col]
	a_sales = after.sales.set_index("key")[col]
	b_univ = base.universe.set_index("key")[col]
	a_univ = after.universe.set_index("key")[col]

	fold_of = _read_fold_keys("res_sf")["key_to_fold"]
	same_fold = [k for k, f in fold_of.items() if f == fold_of[target]]
	other_fold = [k for k, f in fold_of.items() if f != fold_of[target]]
	assert len(same_fold) > 1 and len(other_fold) > 1

	# The target IS in the shipped surface -- so this perturbation would be visible if the
	# sales side shared it.
	assert a_univ[target] != b_univ[target]
	# ...but it never reaches its own feature.
	assert a_sales[target] == b_sales[target]
	# Nor any other parcel in its fold: folds are dropped whole, parcels intact.
	assert (a_sales.loc[same_fold] == b_sales.loc[same_fold]).all()
	# Other folds still learn from it -- cross-fold information is not thrown away.
	assert (a_sales.loc[other_fold] != b_sales.loc[other_fold]).any()


def test_spatial_lag_matches_legacy_single_split_when_no_folds(tmp_path, monkeypatch):
	# Without folds.csv the out-of-fold branch is a no-op: sales and universe share the
	# one baseline surface, exactly as the pre-CV code did.
	monkeypatch.chdir(tmp_path)
	sup = _synth_spatial_sup()
	hydrated = get_hydrated_sales_from_sup(sup)
	settings = {**_SPATIAL_SETTINGS}
	settings["modeling"] = {**settings["modeling"], "instructions": {"random_seed": 1337}}
	_do_write_canonical_split("res_sf", hydrated, settings, random_seed=1337, n_folds=1)
	assert os.path.exists("out/models/res_sf/_data/train_keys.csv")
	assert not os.path.exists("out/models/res_sf/_data/folds.csv")

	out = _enrich_sup_spatial_lag_for_model_group(sup, settings, "res_sf")
	col = "spatial_lag_sale_price_time_adj"
	sales_lag = out.sales.set_index("key")[col]
	univ_lag = out.universe.set_index("key")[col]
	assert np.allclose(sales_lag.values, univ_lag.loc[sales_lag.index].values)


def test_drop_fields_unit():
	# Scratch columns are removed; unknown names are ignored so the op is idempotent.
	df = pd.DataFrame({"a": [1], "b": [2], "scratch": [3], "SRC": [4]})

	assert list(_drop_fields(df, ["scratch"]).columns) == ["a", "b", "SRC"]
	assert list(_drop_fields(df, ["not_a_column"]).columns) == ["a", "b", "scratch", "SRC"]
	assert list(_drop_fields(df, []).columns) == ["a", "b", "scratch", "SRC"]

	# dropping twice is a no-op the second time
	once = _drop_fields(df, ["scratch"])
	assert list(_drop_fields(once, ["scratch"]).columns) == ["a", "b", "SRC"]

	# a name that only exists pre-rename is resolved through rename_map
	assert list(_drop_fields(df, ["canon"], {"canon": "SRC"}).columns) == ["a", "b", "scratch"]

	# the input frame is never mutated in place
	assert list(df.columns) == ["a", "b", "scratch", "SRC"]


def test_drop_fields_patterns():
	# A name with * drops every column it matches, such as the distances to each of the largest parks.
	df = pd.DataFrame({c: [1] for c in ["dist_to_osm_parks", "dist_to_osm_parks_central", "within_osm_parks", "dist_to_osm_parkside"]})
	out = _drop_fields(df, ["dist_to_osm_parks", "dist_to_osm_parks_*"])
	assert list(out.columns) == ["within_osm_parks", "dist_to_osm_parkside"]


def test_drop_fields_rejects_non_list():
	# A malformed block warns and changes nothing, rather than raising mid-load.
	df = pd.DataFrame({"a": [1], "scratch": [2]})
	with warnings.catch_warnings(record=True) as caught:
		warnings.simplefilter("always")
		out = _drop_fields(df, "scratch")
	assert len(caught) == 1
	assert "must be a list" in str(caught[0].message)
	assert list(out.columns) == ["a", "scratch"]


def test_drop_fields_runs_after_calc_in_load(tmp_path, monkeypatch):
	# A scratch column can be produced by calc, consumed by a later calc entry, and
	# still be dropped before the frame reaches the rest of the pipeline.
	monkeypatch.chdir(tmp_path)
	os.makedirs("in", exist_ok=True)
	with open("in/test.csv", "w") as f:
		f.write("REID,VCS\nR1,13RA17T\nR2,GOLF002\nR3,ANCRA01\n")

	entry = {
		"filename": "test.csv",
		"load": {"key": ["REID", "string"], "neighborhood": "VCS"},
		"calc": {
			"vcs_pre4": ["substr", "neighborhood", {"left": 0, "right": 4}],
			"vcs_area": [
				"where",
				["isin", "vcs_pre4", ["str:GOLF"]],
				"vcs_pre4",
				["substr", "neighborhood", {"left": 0, "right": 2}]
			]
		},
		"drop_fields": ["vcs_pre4"]
	}

	df = load_dataframe(entry, {}, verbose=False)

	assert "vcs_pre4" not in df.columns
	assert df["vcs_area"].tolist() == ["13", "GOLF", "AN"]
	assert df["neighborhood"].tolist() == ["13RA17T", "GOLF002", "ANCRA01"]


def test_drop_fields_absent_leaves_frame_untouched(tmp_path, monkeypatch):
	# Entries with no drop_fields key behave exactly as before.
	monkeypatch.chdir(tmp_path)
	os.makedirs("in", exist_ok=True)
	with open("in/test.csv", "w") as f:
		f.write("REID,VCS\nR1,13RA17T\n")

	entry = {
		"filename": "test.csv",
		"load": {"key": ["REID", "string"], "neighborhood": "VCS"},
		"calc": {"vcs_pre4": ["substr", "neighborhood", {"left": 0, "right": 4}]}
	}

	df = load_dataframe(entry, {}, verbose=False)
	assert "vcs_pre4" in df.columns


def test_permits_teardown_sales_sale_by_sale():
	"""A parcel sold twice, then demolished a month after the second sale: only that sale is the
	teardown (land) sale; the earlier one stays a sale of the house. Renovations likewise go to each
	sale by its own date. Effective age is skipped on sales that carry no year built."""
	sales = pd.DataFrame({
		"key": ["0", "0"],
		"key_sale": ["0---2016-03-01", "0---2020-06-01"],
		"valid_sale": [True, True],
		"vacant_sale": [False, False],
		"sale_price": [1, 1],
		"sale_date": pd.to_datetime(["2016-03-01", "2020-06-01"]),
	})
	permits = pd.DataFrame({
		"key": ["0", "0"],
		"date": pd.to_datetime(["2018-01-01", "2020-07-01"]),
		"is_teardown": [False, True],
		"is_renovation": [True, False],
		"renovation_num": [3, 0],
		"renovation_txt": ["ADDITION", "DEMOLITION"],
	})
	s_enrich = {"permits": {"sources": ["permits"], "calc_effective_age": True}}
	out = _enrich_permits(sales, s_enrich, {"permits": permits}, {}, is_sales=True, verbose=False)
	out = out.set_index("key_sale")
	assert len(out) == 2
	assert not out.loc["0---2016-03-01", "is_teardown_sale"]
	assert not out.loc["0---2016-03-01", "vacant_sale"]
	assert out.loc["0---2020-06-01", "is_teardown_sale"]
	assert out.loc["0---2020-06-01", "vacant_sale"]
	# The 2018 addition came after the first sale and before the second.
	assert not out.loc["0---2016-03-01", "is_renovated"]
	assert out.loc["0---2020-06-01", "is_renovated"]
	assert "bldg_effective_year_built" not in out


def test_boolify_warns_about_na_handling_only_when_something_is_missing():
	import warnings as w
	from openavmkit.data import _boolify_column_in_df

	with w.catch_warnings(record=True) as caught:
		w.simplefilter("always")
		out = _boolify_column_in_df(pd.DataFrame({"valid_sale": [True, True]}), "valid_sale")
	assert out["valid_sale"].tolist() == [True, True]
	assert not [c for c in caught if "NA handling" in str(c.message)]
	with w.catch_warnings(record=True) as caught:
		w.simplefilter("always")
		out = _boolify_column_in_df(pd.DataFrame({"vacant_sale": [True, None]}), "vacant_sale")
	assert out["vacant_sale"].tolist() == [True, False]
	assert [c for c in caught if "NA handling" in str(c.message)]


def test_enrich_year_built_sales_missing_year_built_stays_blank_for_hydration():
	# A sale with no year built of its own must keep a blank age, so hydration can
	# fill it from the universe; a 0 here would read as a brand-new building.
	df = pd.DataFrame({
		"key": ["a", "b", "c"],
		"sale_year": [2023, 2023, 2023],
		"bldg_year_built": [1950, np.nan, 0],
	})
	out = _do_enrich_year_built(df, "bldg_year_built", "bldg_age_years",
	                            pd.to_datetime("2025-01-01"), True)
	assert out.loc[0, "bldg_age_years"] == 73
	assert pd.isna(out.loc[1, "bldg_age_years"])
	assert out.loc[2, "bldg_age_years"] == 0

	univ = pd.DataFrame({"key": ["a", "b", "c"], "bldg_year_built": [1950, 1960, 0],
	                     "bldg_age_years": [75, 65, 0]})
	hyd = get_hydrated_sales_from_sup(SalesUniversePair(out.drop(columns="bldg_year_built"), univ))
	assert hyd.set_index("key").loc["b", "bldg_age_years"] == 65

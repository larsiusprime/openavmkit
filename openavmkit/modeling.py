"""
Predictive model training and prediction.

Defines the model classes and training/prediction routines that produce
property-value predictions across model groups. Supports MRA (linear
regression), GWR (geographically-weighted regression), tree-based models
(XGBoost, LightGBM, CatBoost), kernel regression, spatial-lag models,
and several "naive" baselines (Garbage, Average, NaiveArea, LocalArea,
GroundTruth, PassThrough) used for benchmarking.

Each model produces three standard outputs per subset (test/sales/universe):

- **Predictions** — the central output.
- **Params** (``params_<subset>.csv``) — per-feature parameters: regression
  coefficients for linear models, SHAP values normalized by value size for
  tree-based models. Conceptually, "what is each feature's per-unit effect
  on the prediction?"
- **Contributions** (``contributions_<subset>.csv``) — per-feature
  contributions: coefficients × values for linear models, raw SHAP
  contributions for tree-based models. Conceptually, "how much did each
  feature actually contribute to this row's prediction?"

When adding a new model, follow the existing ``write_*_params`` writer
pattern in this module so the new model emits both files.

See Also
--------
openavmkit.model_runner : Top-level orchestrator that calls into this module.
openavmkit.utilities.modeling : Underlying model class definitions.
openavmkit.shap_analysis : SHAP-based contribution computation.
"""
import hashlib
import json
import os
import pickle
import shap
from datetime import date
from numpy.linalg import LinAlgError
from joblib import Parallel, delayed
from typing import Union, Any, Dict

from pandas.core.dtypes.common import is_numeric_dtype

from scipy.spatial._ckdtree import cKDTree
from sklearn.preprocessing import OneHotEncoder
from pandas.api.types import is_categorical_dtype

import warnings
import numpy as np
import statsmodels.api as sm
import pandas as pd
import geopandas as gpd
import lightgbm as lgb
from sklearn.tree import DecisionTreeRegressor
from layeredcompmodel import LayeredCompBaggingModel as LCompModel
from lightgbm import Booster
from matplotlib import pyplot as plt
from matplotlib.colors import TwoSlopeNorm, Normalize, LogNorm
from matplotlib.ticker import FuncFormatter
from mgwr.gwr import GWR
from mgwr.gwr import _compute_betas_gwr, Kernel

from mgwr.sel_bw import Sel_BW
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
from statsmodels.nonparametric._kernel_base import EstimatorSettings
from statsmodels.nonparametric.kernel_regression import KernelReg
from statsmodels.regression.linear_model import RegressionResults

from openavmkit.shap_analysis import (
    make_shap_table,
    get_full_model_shaps,
    get_full_ngboost_shaps,
    get_full_layeredcomp_shaps,
    ngboost_internals_ok
)

from openavmkit.data import (
    _get_sales,
    _simulate_removed_buildings,
    _enrich_time_field,
    _enrich_sale_age_days,
    SalesUniversePair,
    get_hydrated_sales_from_sup,
    get_sale_field,
    get_train_test_keys,
    filter_df_by_date_range
)
from openavmkit.filters import select_filter
from openavmkit.ratio_study import RatioStudy
from openavmkit.vertical_equity_study import VerticalEquityStudy, get_vertical_equity_scores
from openavmkit.utilities.plotting import plot_scatterplot
from openavmkit.utilities.somers import (
    get_unit_ft,
    get_lot_value_ft,
    get_size_in_somers_units_ft,
    get_size_in_somers_units_m,
)
from openavmkit.utilities.format import fancy_format
from openavmkit.utilities.optional import catboost_module, ngboost_classes, xgboost_module
from openavmkit.utilities.modeling import (
    GarbageModel,
    AverageModel,
    NaiveAreaModel,
    LocalAreaModel,
    PassThroughModel,
    GWRModel,
    MRAModel,
    XGBoostModel,
    LightGBMModel,
    CatBoostModel,
    NGBoostModel,
    LayeredCompModel,
    MultiMRAModel,
    GroundTruthModel,
    SpatialLagModel,
    greedy_forward_loocv,
    TreeBasedCategoricalData
)
from openavmkit.utilities.data import (
    clean_column_names,
    div_series_z_safe,
    div_df_z_safe,
    calc_spatial_lag,
    area_unit
)
from openavmkit.utilities.settings import get_valuation_date, get_max_ratio_study_trim, get_look_back_dates, get_study_set_predictions
from openavmkit.utilities.stats import (
    quick_median_chd,
    calc_mse_r2_adj_r2,
    calc_prb,
    trim_outliers_mask,
)
from openavmkit.tuning import (
    _tune_lightgbm,
    _tune_xgboost,
    _tune_catboost,
    _tune_ngboost,
    _CATBOOST_FIXED_PARAMS,
    _study_fingerprint,
    _discard_stale_studies,
    _cleanup_study_files,
    _resolve_cv_inner,
)
from openavmkit.utilities.text import read_text
from openavmkit.utilities.timing import TimingData

pd.set_option("future.no_silent_downcasting", True)

# Sentinel fingerprint for CV production params that were derived by aggregating the per-fold
# tuned hyperparameters (median/mode) rather than by a fresh Optuna study. A params.json carrying
# this fingerprint is trusted by ``_get_params`` regardless of the search-context fingerprint,
# because it deliberately reuses the fold HPs to skip the production tune (see run_one_model_cv).
_CV_AGGREGATE_FINGERPRINT = "__CV_AGGREGATE__"

TreeBasedModel = Union[
    XGBoostModel,
    LightGBMModel,
    CatBoostModel,
    NGBoostModel
]

PredictionModel = Union[
    MRAModel,
    XGBoostModel,
    LightGBMModel,
    CatBoostModel,
    NGBoostModel,
    KernelReg,
    GarbageModel,
    AverageModel,
    NaiveAreaModel,
    LocalAreaModel,
    PassThroughModel,
    SpatialLagModel,
    GroundTruthModel,
    GWRModel,
    str,
    None,
]


class LandPredictionResults:

    def __init__(
        self,
        land_prediction_field: str,
        impr_prediction_field: str,
        total_prediction_field: str,
        dep_var: str,
        ind_vars: list[str],
        sup: SalesUniversePair,
        max_trim: float,
        unit: str
    ):
        
        necessary_fields = [
            land_prediction_field,
            impr_prediction_field,
            total_prediction_field,
            dep_var,
            "land_he_id",
            "impr_he_id",
            "he_id",
            "is_vacant",
            f"land_area_{unit}",
            f"bldg_area_finished_{unit}",
        ]

        use_sales_not_univ = False
        for field in necessary_fields:
            if field not in sup.universe:
                if "sale" not in field:
                    raise ValueError(
                        f"Necessary field '{field}' not found in universe DataFrame."
                    )

        df = get_hydrated_sales_from_sup(sup)

        for field in necessary_fields + [
            "valid_sale",
            "vacant_sale",
            "valid_for_land_ratio_study",
            "valid_for_ratio_study",
        ]:
            if field not in df:
                raise ValueError(
                    f"Necessary field '{field}' not found in sales DataFrame."
                )

        self.land_prediction_field = land_prediction_field
        self.impr_prediction_field = impr_prediction_field
        self.total_prediction_field = total_prediction_field

        df_univ = sup.universe.copy()

        df_univ["land_allocation"] = div_series_z_safe(
            df_univ[land_prediction_field], df_univ[total_prediction_field]
        )
        df_univ["impr_allocation"] = div_series_z_safe(
            df_univ[impr_prediction_field], df_univ[total_prediction_field]
        )

        # Phase 1: Accuracy
        if "sale" in dep_var:
            df = df[df["valid_for_land_ratio_study"].eq(True)].copy()
            land_predictions = df[land_prediction_field]
            sale_prices = df[dep_var]
        elif dep_var == "true_land_value":
            df = df_univ.copy()
            land_predictions = df[land_prediction_field]
            sale_prices = df[dep_var]
        else:
            raise ValueError(
                f"Unsupported dep_var '{dep_var}' for land prediction results."
            )

        self.land_ratio_study = RatioStudy(land_predictions, sale_prices, max_trim)
        mse, r2, adj_r2 = calc_mse_r2_adj_r2(
            land_predictions, sale_prices, len(ind_vars)
        )
        self.mse = mse
        self.rmse = np.sqrt(mse)
        self.r2 = r2
        self.adj_r2 = adj_r2
        self.prb, _, _ = calc_prb(land_predictions, sale_prices)

        # Phase 2: Consistency
        self.total_chd = quick_median_chd(df_univ, total_prediction_field, "he_id")
        self.land_chd = quick_median_chd(df_univ, land_prediction_field, "land_he_id")
        self.impr_chd = quick_median_chd(df_univ, impr_prediction_field, "impr_he_id")

        # Phase 3: Sanity

        # Hard rules
        count = len(df_univ)
        count_land_null = len(df_univ[df_univ[land_prediction_field].isna()])
        count_land_negative = len(df_univ[df_univ[land_prediction_field].lt(0)])
        count_land_invalid = len(
            df_univ[
                df_univ[land_prediction_field].lt(0)
                | df_univ[land_prediction_field].isna()
            ]
        )
        self.perc_land_null = count_land_null / count
        self.perc_land_negative = count_land_negative / count
        self.perc_land_invalid = count_land_invalid / count

        count_impr_null = len(df_univ[df_univ[impr_prediction_field].isna()])
        count_impr_negative = len(df_univ[df_univ[impr_prediction_field].lt(0)])
        count_impr_invalid = len(
            df_univ[
                df_univ[impr_prediction_field].lt(0)
                | df_univ[impr_prediction_field].isna()
            ]
        )
        self.perc_impr_null = count_impr_null / count
        self.perc_impr_negative = count_impr_negative / count
        self.perc_impr_invalid = count_impr_invalid / count

        count_dont_add_up = len(
            df_univ[
                (
                    df_univ[total_prediction_field]
                    - np.abs(
                        df_univ[land_prediction_field] + df_univ[impr_prediction_field]
                    )
                ).gt(1e-6)
            ]
        )
        count_land_overshoot = len(
            df_univ[df_univ[land_prediction_field].gt(df_univ[total_prediction_field])]
        )
        count_vacant_land_not_100 = len(
            df_univ[df_univ["is_vacant"].eq(True) & df_univ["land_allocation"].lt(1.0)]
        )
        self.perc_dont_add_up = count_dont_add_up / count
        self.perc_land_overshoot = count_land_overshoot / count
        self.perc_vacant_land_not_100 = count_vacant_land_not_100 / count

        # Soft rules
        count_improved_land_over_100 = len(
            df_univ[df_univ["is_vacant"].eq(False) & df_univ["land_allocation"].gt(1.0)]
        )
        self.perc_improved_land_over_100 = count_improved_land_over_100 / count

        self.utility_score = 0
        self.utility_score = land_utility_score(self)

        # Paired sales analysis tests:
        # Control for location:
        # - Land allocation inversely correlated with floor area ratio
        # - Land value / area decreases as total land size increases
        # - Land value increases as total land size increases
        # - Within location, control for one at a time: size/quality/condition:
        #   - Condition positively correlated with impr value
        #   - Quality positively correlated with impr value
        #   - Age *mostly* negatively correlated with impr value


class PredictionResults:
    """
    Container for prediction results and associated performance metrics.

    Attributes
    ----------
    dep_var : str
        The independent variable used for prediction.
    ind_vars : list[str]
        List of dependent variables.
    y : numpy.ndarray
        Ground truth values.
    y_pred : numpy.ndarray
        Predicted values.
    mse : float
        Mean squared error.
    rmse : float
        Root mean squared error.
    mape : float
        Mean absolute percent error.
    r2 : float
        R-squared.
    adj_r2 : float
        Adjusted R-squared.
    ratio_study : RatioStudy
        RatioStudy object.
    df : pd.DataFrame
        DataFrame corresponding to y and y_pred
    """

    def __init__(
        self, 
        dep_var: str, 
        ind_vars: list[str], 
        prediction_field: str, 
        df: pd.DataFrame,
        max_trim: float,
        is_land_predictions: bool = False
    ):
        """
        Initialize a PredictionResults instance.

        Converts the specified prediction column in the DataFrame to a NumPy array,
        computes performance metrics on the subset of data that is valid for ratio study,
        and stores the computed values.

        Parameters
        ----------
        dep_var : str
            The independent variable (e.g., sale price).
        ind_vars : list[str]
            List of dependent variable names.
        prediction_field : str
            Name of the field containing model predictions.
        df : pandas.DataFrame
            DataFrame on which predictions were computed.
        max_trim : float
            The maximum amount of records allowed to be trimmed in a ratio study
        is_land_predictions : bool
            Whether these predictions are for land or not
        """

        self.dep_var = dep_var
        self.ind_vars = ind_vars
        
        y = df[dep_var].to_numpy()
        
        df[dep_var] = pd.to_numeric(df[dep_var], errors="coerce")
        df[prediction_field] = pd.to_numeric(df[prediction_field], errors="coerce")
        
        valid_field = "valid_for_ratio_study"
        if is_land_predictions:
            valid_field = "valid_for_land_ratio_study"
            
        # select only values that are not NaN in either and are valid for ratio study:
        df_clean = df[
            df[valid_field] & 
            ~pd.isna(df[dep_var]) & 
            ~pd.isna(df[prediction_field])
        ]
        self.df = df_clean
        
        y = df_clean[dep_var].to_numpy()
        y_pred = df_clean[prediction_field].to_numpy()
        
        
        self.y = y
        self.y_pred = y_pred
        
        if len(y) > 0 and len(y_pred) > 0:
            self.mse = mean_squared_error(y, y_pred)
            self.rmse = np.sqrt(self.mse)
            self.mape = mean_absolute_percentage_error(y, y_pred)
            var_y = np.var(y)

            if var_y == 0:
                self.r2 = float("nan")  # R² undefined when variance is 0
                self.slope = float("nan")
            else:
                df = pd.DataFrame(data={"y": y, "y_pred": y_pred})
                ols_results = simple_ols(df, "y", "y_pred")
                self.r2 = ols_results["r2"]
                self.slope = ols_results["slope"]

            y_ratio = y_pred / y
            mask = trim_outliers_mask(y_ratio, max_trim)

            # Keep the mask and the rows it selects. y / y_pred are taken from df_clean
            # in order, so the mask indexes df_clean positionally. Statistics that need
            # the whole row rather than just the ratio -- the trimmed vertical-equity
            # score, for one -- can then be computed on the same trimmed set the other
            # _trim figures use, instead of silently reporting an untrimmed value.
            self.trim_mask = mask
            self.df_trim = self.df.iloc[np.flatnonzero(mask)]

            y_pred_trim = y_pred[mask]
            y_trim = y[mask]

            if len(y_trim) > 0 and len(y_pred_trim) > 0:
                self.mse_trim = mean_squared_error(y_trim, y_pred_trim)
                self.rmse_trim = np.sqrt(self.mse_trim)
                self.mape_trim = mean_absolute_percentage_error(y_trim, y_pred_trim)
                var_y_trim = np.var(y_trim)
                if var_y_trim == 0:
                    self.r2_trim = float("nan")
                    self.slope_trim = float("nan")
                else:
                    df = pd.DataFrame(data={"y": y_trim, "y_pred": y_pred_trim})
                    ols_results = simple_ols(df, "y", "y_pred")
                    self.r2_trim = ols_results["r2"]
                    self.slope_trim = ols_results["slope"]
            else:
                self.mse_trim = float("nan")
                self.rmse_trim = float("nan")
                self.mape_trim = float("nan")
                self.r2_trim = float("nan")
                self.slope_trim = float("nan")

            n_trim = len(y_pred_trim)
            k = len(ind_vars)

            divisor = n_trim - k - 1
            if divisor <= 0 or pd.isna(self.r2_trim):
                self.adj_r2_trim = float("nan")
            else:
                self.adj_r2_trim = 1 - ((1 - self.r2_trim) * (n_trim - 1) / divisor)

        else:
            self.mse = float("nan")
            self.rmse = float("nan")
            self.mape = float("nan")
            self.r2 = float("nan")
            self.adj_r2 = float("nan")
            self.slope = float("nan")
            self.mse_trim = float("nan")
            self.rmse_trim = float("nan")
            self.mape_trim = float("nan")
            self.r2_trim = float("nan")
            self.slope_trim = float("nan")
            self.adj_r2_trim = float("nan")
            self.trim_mask = np.zeros(0, dtype=bool)
            self.df_trim = self.df.iloc[:0]

        n = len(y_pred)
        k = len(ind_vars)
        divisor = n - k - 1
        if divisor <= 0 or pd.isna(self.r2):
            self.adj_r2 = float(
                "nan"
            )  # Adjusted R² undefined with insufficient df or undefined R²
        else:
            self.adj_r2 = 1 - ((1 - self.r2) * (n - 1) / divisor)

        self.ratio_study = RatioStudy(y_pred, y, max_trim)


# Sales-only fields that DataSplit SYNTHESIZES onto the universe, so that a model trained on sales
# can predict on parcels that never sold. The universe is scored as "every parcel sold on the
# valuation date": sale_date is set to that date and the time fields are derived from it, sale age
# collapses to the valuation date, and the validity/price flags take neutral values.
#
# These are legitimate independent variables even though the raw universe frame has no such columns,
# so anything validating ind_vars against the raw frame must consult this set — see
# `_validate_ind_vars_across_frames` in model_runner.py, which runs BEFORE DataSplit builds them.
_UNIV_SET_TO_ZERO = ["sale_age_days"]
_UNIV_SET_TO_FALSE = [
    "valid_sale",
    "vacant_sale",
    "valid_for_ratio_study",
    "valid_for_land_ratio_study",
]
_UNIV_SET_TO_NONE = ["ss_id", "sale_price", "sale_price_time_adj"]
# Set directly (sale_date) or derived from it by _enrich_time_field / _enrich_sale_age_days.
_UNIV_TIME_DERIVED = [
    "sale_date",
    "sale_year",
    "sale_month",
    "sale_day",
    "sale_quarter",
    "sale_year_month",
    "sale_year_quarter",
]

UNIVERSE_SYNTHESIZED_FIELDS = frozenset(
    _UNIV_SET_TO_ZERO + _UNIV_SET_TO_FALSE + _UNIV_SET_TO_NONE + _UNIV_TIME_DERIVED
)


class DataSplit:
    """
    Encapsulates the splitting of data into training, test, and other subsets.

    Handles all the internals and keeps things organized so you don't have to worry about it.

    Attributes
    ----------
    name : str
        Unique identifier for the model associated with this
    df_sales : pd.DataFrame
        Sales data after processing.
    df_universe : pd.DataFrame
        Universe (parcel) data after processing.
    df_train : pd.DataFrame
        Training subset of sales data.
    df_test : pd.DataFrame
        Test subset of sales data.
    X_train : pd.DataFrame
        Feature matrix for the training data.
    X_test : pd.DataFrame
        Feature matrix for the test data.
    X_univ : pd.DataFrame
        Feature matrix for the universe data.
    X_sales : pd.DataFrame
        Feature matrix for the sales data (includes test + train).
    y_train : np.ndarray
        Target array for training.
    y_test : np.ndarray
        Target array for testing.
    y_sales : np.ndarray
        Target array for sales.
    df_universe_orig : pd.DataFrame
        An unaltered copy of df_universe as of initialization
    df_sales_orig : pd.DataFrame
        An unaltered copy of df_sales as of initialization
    train_he_ids : np.ndarray
        Horizontal equity ids from the training set
    train_land_he_ids : np.ndarray
        Land horizontal equity ids from the training set
    train_impr_he_ids : np.ndarray
        Improvement horizontal equity ids from the training set
    model_group : str
        The model group this DataSplit is for
    dep_var : str
        The dependent variable (what you are trying to predict)
    dep_var_test : str
        The dependent variable for the test set (if different)
    ind_vars : list[str]
        The independent variables (the predictors)
    categorical_vars : list[str]
        Independent variables that are categorical (i.e., not numeric)
    interactions : dict
        Dictionary of interactions -- what fields should interact with what other fields
    one_hot_descendants : dict
        Object that maps one-hot encoded fields to the original field they descend from
    vacant_only : bool
        Whether this is a vacant-land-only data set
    days_field : str
        Name of the field that represents days since sale
    clamp : bool
        Whether to keep the model inside the data it was fit on (the ``clamp`` model setting):
        when True, ``split`` caps each variable in the test, sales and universe tables at the
        range seen in training, and ``SingleModelResults`` keeps each prediction between half
        the lowest and twice the highest training sale price.
    price_range : tuple[float, float] or None
        With ``clamp``, the range predictions are kept in, worked out from the training sale
        prices when the data is split (an engine may later replace ``y_train``, e.g. with its log).
    clamped : dict
        With ``clamp``, which rows were capped: table ("test", "sales" or "universe") -> what was
        capped (a variable, or ``_CLAMPED_VALUE`` for the prediction) -> a mask over its rows.
        ``SingleModelResults`` writes it out as columns.
    """

    counter: int = 0
    clamp: bool = False
    price_range: tuple[float, float] | None = None
    clamped: dict[str, dict[str, np.ndarray]] | None = None

    def __init__(
        self,
        name: str | None,
        df_sales: pd.DataFrame | None,
        df_universe: pd.DataFrame | None,
        model_group: str,
        settings: dict,
        dep_var: str,
        dep_var_test: str,
        ind_vars: list[str],
        categorical_vars: list[str],
        interactions: dict,
        test_keys: list[str],
        train_keys: list[str],
        vacant_only: bool = False,
        days_field: str = "sale_age_days",
        init: bool = True,
    ):
        """
        Initialize a DataSplit instance by processing and splitting sales and universe data.

        Performs several operations:

        - Saves unmodified copies of original data.
        - Adds missing columns to universe data.
        - Enriches time fields and calculates sale age.
        - Splits sales data into training and test sets.
        - Pre-sorts data (CV is shuffled k-fold).
        - Applies interactions if specified.

        Parameters
        ----------
        name : str or None
            Unique identifier for the model associated with this
        df_sales : pandas.DataFrame or None
            Sales DataFrame.
        df_universe : pandas.DataFrame or None
            Universe (parcel) DataFrame.
        model_group : str
            Model group identifier.
        settings : dict
            Settings dictionary.
        dep_var : str
            Dependent variable name.
        dep_var_test : str
            Dependent variable name for testing.
        ind_vars : list[str]
            List of independent variable names.
        categorical_vars : list[str]
            List of categorical variable names.
        interactions : dict
            Dictionary defining interactions between variables.
        test_keys : list[str]
            List of keys for the test set.
        train_keys : list[str]
            List of keys for the training set.
        vacant_only : bool, optional
            Whether to consider only vacant sales. Defaults to False.
        days_field : str, optional
            Field name for sale age in days. Defaults to "sale_age_days".
        init : bool, optional
            Whether to perform initialization. Defaults to True.

        Raises
        ------
        ValueError
            If required fields are missing.
        """

        if not init:
            return
        
        self.name = name

        self.settings = settings.copy()
        
        self.unit = area_unit(self.settings)

        # The working copy of the model group universe, that *will* be modified
        self.df_universe = df_universe.copy().reset_index(drop=True)

        # Set "sales" fields in the universe so that columns match
        set_to_zero = _UNIV_SET_TO_ZERO
        set_to_false = _UNIV_SET_TO_FALSE
        set_to_none = _UNIV_SET_TO_NONE

        for col in set_to_zero:
            self.df_universe[col] = 0
        for col in set_to_false:
            self.df_universe[col] = False
        for col in set_to_none:
            self.df_universe[col] = None

        # Set sale dates in the universe to match the valuation date
        val_date = get_valuation_date(settings)
        self.df_universe["sale_date"] = val_date
        self.df_universe = _enrich_time_field(self.df_universe, "sale")
        self.df_universe = _enrich_sale_age_days(self.df_universe, settings)

        self.df_sales = _get_sales(df_sales, settings, vacant_only).reset_index(
            drop=True
        )
        
        self._df_sales = self.df_sales.copy()

        self.test_keys = test_keys
        self.train_keys = train_keys

        self.train_sizes = np.zeros_like(train_keys)

        self.train_he_ids = np.zeros_like(train_keys)
        self.train_land_he_ids = np.zeros_like(train_keys)
        self.train_impr_he_ids = np.zeros_like(train_keys)

        self.df_test: pd.DataFrame | None = None
        self.df_train: pd.DataFrame | None = None

        # we also need to limit the sales set, but we can't do that AFTER we've split

        # sort for determinism
        self.df_universe.sort_values(by="key", ascending=False, inplace=True)

        if days_field in self.df_sales:
            self.df_sales.sort_values(by=days_field, ascending=False, inplace=True)
        else:
            raise ValueError(f"Field '{days_field}' not found in dataframe.")
        
        self.df_universe = self.df_universe.reset_index(drop=True)
        self.df_sales = self.df_sales.reset_index(drop=True)
        
        self.model_group = model_group
        self.dep_var = dep_var
        self.dep_var_test = dep_var_test
        self.ind_vars = ind_vars.copy()
        self.categorical_vars = list(dict.fromkeys(categorical_vars))  # unique: a field can be listed twice
        self.interactions = interactions.copy()
        self.one_hot_descendants = {}
        self.vacant_only = vacant_only
        self.days_field = days_field
        self.split()

    def is_land_predictions(self)->bool:
        return self.vacant_only

    def copy(self):
        """
        Return a deep copy of the DataSplit instance.

        Returns
        -------
        DataSplit
            A deep copy of the current DataSplit.
        """
        ds = DataSplit(
            None, None, None, "", {}, "", "", [], [], {}, [], [], False, "", init=False
        )
        # manually copy every field:
        ds.name = self.name
        ds.settings = self.settings.copy()
        ds.unit = self.unit
        ds.model_group = self.model_group
        ds.df_sales = self.df_sales.copy()
        ds.df_universe = self.df_universe.copy()
        ds._df_sales = self._df_sales.copy()
        ds.df_train = self.df_train.copy()
        ds.df_test = self.df_test.copy()
        ds.X_univ = self.X_univ.copy()
        ds.X_sales = self.X_sales.copy()
        ds.y_sales = self.y_sales.copy()
        ds.X_train = self.X_train.copy()
        ds.y_train = self.y_train.copy()
        ds.X_test = self.X_test.copy()
        ds.y_test = self.y_test.copy()
        ds.test_keys = self.test_keys.copy()
        ds.train_keys = self.train_keys.copy()
        ds.train_sizes = self.train_sizes.copy()
        ds.train_he_ids = self.train_he_ids.copy()
        ds.train_land_he_ids = self.train_land_he_ids.copy()
        ds.train_impr_he_ids = self.train_impr_he_ids.copy()
        ds.vacant_only = self.vacant_only
        ds.dep_var = self.dep_var
        ds.dep_var_test = self.dep_var_test
        ds.ind_vars = self.ind_vars.copy()
        ds.categorical_vars = self.categorical_vars.copy()
        ds.interactions = self.interactions.copy()
        ds.one_hot_descendants = self.one_hot_descendants.copy()
        ds.days_field = self.days_field
        ds.clamp = self.clamp
        ds.price_range = self.price_range
        ds.clamped = {t: dict(caps) for t, caps in (self.clamped or {}).items()}

        return ds

    def encode_categoricals_as_categories(
        self,
        unknown_token: str = "UNKNOWN"
    ):
        """
        Enforce train-defined categorical vocab, and sync all splits to it.

        Rules:
        - Categories are defined ONLY from df_train (after filling missings).
        - Any categorical value not found in TRAIN is replaced with UNKNOWN in
          df_test and df_universe (and df_sales as well, for consistency).
        - df_sales and df_universe (and df_test) are assigned the exact same
          pandas Categorical categories index as df_train, so codes are synced.

        Parameters
        ----------
        unknown_token : str
            Token used to replace values not seen in training, as well as NaN/None/NA
        
        Returns
        -------
        DataSplit
            Updated DataSplit instance.
        """
        if len(self.categorical_vars) == 0:
            return self

        ds = self.copy()

        if getattr(ds, "df_train", None) is None:
            raise ValueError("encode_categoricals_as_categories requires df_train to be present.")

        # Build train-defined categories (vocab) per column
        train_categories = {}

        for col in ds.categorical_vars:
            if col not in ds.df_train.columns:
                # If it isn't in train, we can't define vocab from train.
                continue
            if col == "key" or col == "key_sale":
                continue

            s_train = ds.df_train[col]
            
            # ensure we aren't stuck in Categorical fillna restrictions
            if pd.api.types.is_categorical_dtype(s_train):
                s_train = s_train.astype(object)

            s_train = s_train.fillna(unknown_token).astype(object) # block to avoid python strings
            s_train = s_train.map(lambda x: str(x))                # ensure python str, but stays object
            cats = pd.Index(pd.unique(s_train), dtype="object")    # force object categories
            
            # Ensure unknown token exists in the *category index*
            if unknown_token not in cats:
                cats = cats.append(pd.Index([unknown_token], dtype="object"))

            train_categories[col] = cats

            # Make train column a Categorical with these exact categories
            ds.df_train[col] = pd.Categorical(s_train, categories=cats)

        # Helper to coerce a df to train vocab, replacing unseen values with UNKNOWN
        def coerce_to_train_vocab(df) -> None:
            if df is None:
                return
            for col, cats in train_categories.items():
                if col not in df.columns:
                    continue
                
                # always ensure cats is object Index
                cats = pd.Index(cats, dtype="object")
                
                s = df[col]
                if pd.api.types.is_categorical_dtype(s):
                    s = s.astype(object)
                
                s = s.fillna(unknown_token).astype(object)
                s = s.map(lambda x: str(x))  # python str, stays object
                
                # Replace any value not in training categories with UNKNOWN
                s = s.where(s.isin(cats), other=unknown_token)
                
                df[col] = pd.Categorical(s, categories=cats)

        # Apply to other splits
        # TEST/SALES/UNIVERSE: obliterate unseen categories -> UNKNOWN
        coerce_to_train_vocab(getattr(ds, "df_test", None))
        coerce_to_train_vocab(getattr(ds, "df_universe", None))
        coerce_to_train_vocab(getattr(ds, "df_sales", None))

        return ds


    def reconcile_fields_with_foreign(self, foreign_ds):
        """Reconcile this DataSplit's fields with those of a provided reference DataSplit
        (foreign_ds).

        The function performs the following:

          1. One-hot encodes its own categorical columns using its existing encoding method.
          2. Reindexes each DataFrame (train, test, universe, sales)
             so that their columns exactly match the reference DataSplit's train columns.

        Parameters
        ----------
        foreign_ds : DataSplit
            The DataSplit instance whose fields should be matched (e.g., the model's ds).

        Returns
        -------
        DataSplit
            The updated self with reconciled columns.
        """

        # check if foreign is one hot descended by checking if descendents is an empty object
        if (
            foreign_ds.one_hot_descendants is None
            or len(foreign_ds.one_hot_descendants) == 0
        ):
            # if so nothing is to be done here
            return self

        # First, ensure that self is one-hot encoded.
        ds_encoded = self.encode_categoricals_with_one_hot()

        # Use the train split of the foreign DataSplit as the reference.
        reference_columns = foreign_ds.df_train.columns

        # Define a helper function to reindex a DataFrame split.
        def reindex_df(df):
            return df.reindex(columns=reference_columns, fill_value=0.0)

        # Reindex all splits in the local DataSplit so that their columns match the reference.
        ds_encoded.df_train = reindex_df(ds_encoded.df_train)
        ds_encoded.df_test = reindex_df(ds_encoded.df_test)
        ds_encoded.df_universe = reindex_df(ds_encoded.df_universe)
        ds_encoded.df_sales = reindex_df(ds_encoded.df_sales)

        # Update the independent variables metadata (if applicable)
        ds_encoded.ind_vars = [
            col for col in reference_columns if col in ds_encoded.ind_vars
        ]

        # Optionally, you might also update any other metadata such as one-hot descendants mapping.
        # For example, if you previously built a mapping from original categorical variables to one-hot encoded columns,
        # you can rebuild or adjust it here.

        # Build a mapping of original categorical variables to their one-hot encoded descendant columns.
        ds_encoded.one_hot_descendants = {
            col: [
                descendant
                for descendant in reference_columns
                if descendant.startswith(f"{col}_")
            ]
            for col in ds_encoded.categorical_vars
        }

        return ds_encoded

    def encode_categoricals_with_one_hot(self, exceptions: list[str] = None):
        """
        One-hot encode categorical variables in the DataSplit instance.

        Parameters
        ----------
        exceptions : list[str], optional
            List of categorical variables to exclude from encoding.

        Returns
        -------
        DataSplit
            A new DataSplit instance with one-hot encoded categorical variables.
        """

        # If no categorical variables to encode, return self
        if len(self.categorical_vars) == 0:
            return self

        ds = self.copy()

        # Identify the categorical variables that need encoding.
        # We restrict to those that appear in the independent variables.
        cat_vars = [col for col in ds.ind_vars if col in self.categorical_vars]
        cat_vars = [col for col in cat_vars if col not in (exceptions or [])]

        # Collect data from all splits where a categorical column is present.
        dataframes_for_union = []
        for df in [ds.df_universe, ds.df_sales, ds.df_train, ds.df_test]:
            present_cols = [col for col in cat_vars if col in df.columns]
            if present_cols:
                dataframes_for_union.append(df[present_cols])

        # Concatenate all categorical data for a full view of unique values.
        if dataframes_for_union:
            union_df = pd.concat(dataframes_for_union, axis=0)
        else:
            return ds  # Nothing to encode

        # Build a dictionary of union categories for each categorical variable.
        union_categories = {}
        for col in cat_vars:
            if col in union_df.columns:
                # If the column is of categorical type, ensure "missing" is a known category
                if hasattr(union_df[col].dtype, 'categories'):
                    if "missing" not in union_df[col].cat.categories:
                        current_col_series = union_df[col]
                        try:
                            current_col_series = current_col_series.cat.add_categories(
                                "missing"
                            )
                        except (
                            ValueError
                        ):  # "missing" might already exist due to concurrent modification or previous runs
                            if "missing" not in current_col_series.cat.categories:
                                raise  # Reraise if it genuinely failed to add and was not there
                        union_df[col] = current_col_series

                # Fill NaN with a string placeholder before getting unique categories
                filled_series = union_df[col].fillna("missing")
                filled_series = filled_series.infer_objects(copy=False)
                filled_series = filled_series.astype(str)
                union_categories[col] = sorted(filled_series.unique())
            else:
                # If col is not in union_df, it means it's all NaN or wasn't present.
                # We'll represent its only category as "missing".
                union_categories[col] = ["missing"]

        # Create the OneHotEncoder:
        # - The 'categories' parameter is provided as a list following the order in cat_vars.
        # - handle_unknown="ignore" ensures that any new category seen later is handled gracefully.
        # - drop='first' mimics drop_first=True in pd.get_dummies (avoid dummy-variable trap)
        encoder = OneHotEncoder(
            categories=[union_categories[col] for col in cat_vars],
            handle_unknown="ignore",
            drop="first",
            sparse_output=False,
        )

        # Prepare a DataFrame for fitting the encoder.
        # Ensure all categorical columns appear, even if some are missing from union_df.
        df_for_encoding = pd.DataFrame()
        for col in cat_vars:
            if col in union_df.columns:
                filled_series = union_df[col].fillna("missing")
                filled_series = filled_series.infer_objects(copy=False)
                df_for_encoding[col] = filled_series
            else:
                # If somehow missing, create column filled with our placeholder.
                df_for_encoding[col] = "missing"

        # Ensure all columns in df_for_encoding are of string type if they are categorical,
        # to prevent issues if a column was all NaN and became float before fillna.
        for col in cat_vars:
            if col in df_for_encoding.columns:
                df_for_encoding[col] = df_for_encoding[col].astype(str)

        # Fit the encoder on the union of the categorical data.
        encoder.fit(df_for_encoding)

        # Retrieve feature names generated by the encoder.
        try:
            onehot_feature_names = encoder.get_feature_names_out(cat_vars)
        except AttributeError:
            onehot_feature_names = encoder.get_feature_names(cat_vars)

        # Define a helper function to transform a DataFrame.
        def transform_df(df):
            df_tmp = df.copy()
            # Make sure all categorical columns are present for transformation.
            for col in cat_vars:
                if col not in df_tmp.columns:
                    df_tmp[col] = "missing"  # Use the same placeholder
                else:
                    # If the column is of categorical type, ensure "missing" is a known category
                    if pd.api.types.is_categorical_dtype(df_tmp[col].dtype):
                        if "missing" not in df_tmp[col].cat.categories:
                            # Assign back as add_categories may return a new Series
                            df_tmp[col] = df_tmp[col].cat.add_categories("missing")

                    filled_series = (
                        df_tmp[col].fillna("missing").infer_objects(copy=False)
                    )
                    df_tmp[col] = filled_series
                # Ensure the column is string type before transform
                df_tmp[col] = df_tmp[col].astype(str)

            # Subset to our categorical columns in the expected order.
            df_cats = df_tmp[cat_vars]
            if len(df_cats) > 0:
                # Transform using the fitted OneHotEncoder; result is a NumPy array.
                onehot_arr = encoder.transform(df_cats)
                # Create a DataFrame from the dummy array with proper column names.
                onehot_df = pd.DataFrame(
                    onehot_arr, columns=onehot_feature_names, index=df.index
                )
                # Drop the original categorical columns from the DataFrame.
                df_tmp = df_tmp.drop(columns=cat_vars, errors="ignore")
                # Concatenate the dummy DataFrame onto the non-categorical features.
                df_transformed = pd.concat([df_tmp, onehot_df], axis=1)
            else:
                df_transformed = df_tmp
            return df_transformed

        # Transform every split.
        ds.df_universe = transform_df(ds.df_universe)
        ds.df_sales = transform_df(ds.df_sales)
        ds.df_train = transform_df(ds.df_train)
        ds.df_test = transform_df(ds.df_test)

        # Clean column names.
        ds.df_universe = clean_column_names(ds.df_universe)
        ds.df_sales = clean_column_names(ds.df_sales)
        ds.df_train = clean_column_names(ds.df_train)
        ds.df_test = clean_column_names(ds.df_test)

        # Ensure that all data splits have the same columns and in the same order.
        # We use the training data columns as the reference.
        base_columns = ds.df_train.columns
        ds.df_universe = ds.df_universe.reindex(columns=base_columns, fill_value=0.0)
        ds.df_sales = ds.df_sales.reindex(columns=base_columns, fill_value=0.0)
        ds.df_test = ds.df_test.reindex(columns=base_columns, fill_value=0.0)

        # Here, we update ds.ind_vars to include only the columns present in df_train.
        ds.ind_vars = [
            col
            for col in base_columns
            if col in ds.ind_vars or col in onehot_feature_names
        ]

        # Build a mapping of original categorical variables to their one-hot encoded descendant columns.
        ds.one_hot_descendants = {
            orig: [col for col in onehot_feature_names if col.startswith(f"{orig}_")]
            for orig in cat_vars
        }

        return ds
    
    
    def split(self):
        """
        Split the sales DataFrame into training and test sets based on provided keys.

        Uses the `test_keys` and `train_keys` to partition the sales data. Also sorts the splits
        by the specified `days_field`.
        """

        test_keys = self.test_keys

        # separate df into train & test:

        # select the rows that are in the test_keys:
        self.df_test = self.df_sales[
            self.df_sales["key_sale"].astype(str).isin(test_keys)
        ].reset_index(drop=True)
        self.df_train = self.df_sales[
            ~self.df_sales["key_sale"].astype(str).isin(test_keys)
        ].reset_index(drop=True)

        # self.df_train = self.df_sales.drop(self.df_test.index)

        keys_in_df_test = self.df_test["key_sale"].astype(str).unique()
        keys_in_df_train = self.df_train["key_sale"].astype(str).unique()
        keys_in_df_sales = self.df_sales["key_sale"].astype(str).unique()
        # assert that the keys in keys_in_df_test are found in keys_in_df_sales:
        # assert that the union of keys_in_df_test and keys_in_df_train is equal to keys_in_df_sales:
        assert len(set(keys_in_df_test).union(set(keys_in_df_train))) == len(
            set(keys_in_df_sales)
        ), f"Union of keys in df_test and df_train is not equal to keys in df_sales: {set(keys_in_df_test).union(set(keys_in_df_train))} != {set(keys_in_df_sales)}"

        # assert that the keys in keys_in_df_test are not found in keys_in_df_train:
        assert (
            len(set(keys_in_df_test).intersection(set(keys_in_df_train))) == 0
        ), f"Keys in df_test are also found in df_train: {set(keys_in_df_test).intersection(set(keys_in_df_train))}"

        # assert that the keys in keys_in_df_train ARE found in keys_in_df_sales:
        assert (
            len(set(keys_in_df_train).difference(set(keys_in_df_sales))) == 0
        ), f"Keys in df_train are not found in df_sales: {set(keys_in_df_train).difference(set(keys_in_df_sales))}"

        # assert that the keys in keys_in_df_test ARE found in keys_in_df_sales:
        assert (
            len(set(keys_in_df_test).difference(set(keys_in_df_sales))) == 0
        ), f"Keys in df_sales are not found in df_test: {set(keys_in_df_test).difference(set(keys_in_df_sales))}"

        # sort again because sampling shuffles order:
        self.df_test.sort_values(by=self.days_field, ascending=False, inplace=True)
        self.df_train.sort_values(by=self.days_field, ascending=False, inplace=True)

        _df_univ = self.df_universe.copy()
        _df_sales = self.df_sales.copy()
        _df_train = self.df_train.copy()
        _df_test = self.df_test.copy()

        if self.interactions is not None and len(self.interactions) > 0:
            for parent_field, fill_field in self.interactions.items():
                target_fields = []
                if parent_field in self.one_hot_descendants:
                    target_fields = self.one_hot_descendants[parent_field].copy()
                if parent_field not in self.categorical_vars:
                    target_fields += parent_field
                for target_field in target_fields:
                    if target_field in _df_univ:
                        _df_univ[target_field] = (
                            _df_univ[target_field] * _df_univ[fill_field]
                        )
                    if target_field in _df_sales:
                        _df_sales[target_field] = (
                            _df_sales[target_field] * _df_sales[fill_field]
                        )
                    if target_field in _df_train:
                        _df_train[target_field] = (
                            _df_train[target_field] * _df_train[fill_field]
                        )
                    if target_field in _df_test:
                        _df_test[target_field] = (
                            _df_test[target_field] * _df_test[fill_field]
                        )

        ind_vars = [col for col in self.ind_vars if col in _df_univ.columns]
        self.X_univ = _df_univ[ind_vars]

        ind_vars = [col for col in self.ind_vars if col in _df_sales.columns]
        self.X_sales = _df_sales[ind_vars]
        self.y_sales = _df_sales[self.dep_var]
        
        ind_vars = [col for col in self.ind_vars if col in _df_train.columns]

        self.X_train = _df_train[ind_vars]
        self.y_train = _df_train[self.dep_var]

        idx_vacant = _df_train[f"bldg_area_finished_{self.unit}"] <= 0

        # set the train sizes to the building area for improved properties, and the land area for vacant properties
        _df_train["size"] = _df_train[f"bldg_area_finished_{self.unit}"]
        _df_train.loc[idx_vacant, "size"] = _df_train[f"land_area_{self.unit}"]
        self.train_sizes = _df_train["size"]

        # make sure it's a float64
        self.train_sizes = self.train_sizes.astype("float64")

        # set the cluster to the "he_id":
        if "he_id" in _df_train:
            self.train_he_ids = _df_train["he_id"]

        if "land_he_id" in _df_train:
            self.train_land_he_ids = _df_train["land_he_id"]

        if "impr_he_id" in _df_train:
            self.train_impr_he_ids = _df_train["impr_he_id"]

        # convert all Float64 to float64 in X_train:
        for col in self.X_train.columns:
            # if it's a Float64 or a boolean, convert it to float64
            try:
                if (
                    self.X_train[col].dtype == "Float64"
                    or self.X_train[col].dtype == "Int64"
                    or self.X_train[col].dtype == "boolean"
                    or self.X_train[col].dtype == "bool"
                ):
                    self.X_train = self.X_train.astype({col: "float64"})
            except AttributeError as e:
                raise AttributeError(f"Error converting column '{col}': {e}")

        ind_vars = [col for col in self.ind_vars if col in _df_test.columns]
        self.X_test = _df_test[ind_vars]
        self.y_test = _df_test[self.dep_var_test]
        
        # sanitize categoricals
        self.X_test = _sanitize_categoricals(self.X_test)
        self.X_train = _sanitize_categoricals(self.X_train)
        self.X_sales = _sanitize_categoricals(self.X_sales)
        self.X_univ = _sanitize_categoricals(self.X_univ)

        self.clamped = {}  # the tables are new, so nothing in them is capped yet
        if self.clamp:
            self.clamp_to_training_range()

    def clamp_to_training_range(self) -> None:
        """
        Cap each numeric variable in the test, sales and universe tables at the lowest and
        highest value it has in the training table (the ``clamp`` model setting).

        A parcel far outside every sale (a building bigger than any that sold, a land area in
        the wrong unit) is then valued as the most extreme sale like it, instead of by
        extending what the model learned past its data. Training rows are inside the range by
        definition, so what the model is fit on doesn't change. 0/1 variables are left alone.
        ``split`` calls this when ``clamp`` is set; calling it again changes nothing.

        Also records ``price_range``: half the lowest to twice the highest training sale price,
        which ``SingleModelResults`` keeps the model's predictions inside.
        """
        _clamp_to_training_range(self, _training_range(self.X_train))
        self.price_range = _target_range(self.y_train, log=False)

    def drop_all_nan_ind_vars(self, verbose: bool = False) -> list[str]:
        """
        Drop independent-variable columns that have no finite values (entirely
        NaN/inf) in the training matrix, consistently across X_train / X_test /
        X_sales / X_univ (and from ``ind_vars``).

        Such a column carries zero signal and makes linear models crash:
        statsmodels OLS raises ``MissingDataError("exog contains inf or nans")``
        on the first NaN/inf in the design matrix. The usual cause is a
        model-group-scoped feature — e.g. ``spatial_lag_*``, which is enriched for
        ``single_family`` only — being listed in a non-SF group's ind_vars, where
        it is 100% NaN. Rather than crash the whole run, drop the dead column and
        warn. Columns that are merely *partially* NaN are left alone (those signal
        a missing fill rule and must be fixed in ``data.process.fill``).

        Returns the list of dropped column names.
        """
        if self.X_train is None or self.X_train.shape[0] == 0 or self.X_train.shape[1] == 0:
            return []
        numeric = self.X_train.select_dtypes(include=[np.number])
        if numeric.shape[1] == 0:
            return []
        finite = numeric.replace([np.inf, -np.inf], np.nan).notna()
        dead = [col for col in numeric.columns if not bool(finite[col].any())]
        if not dead:
            return []
        warnings.warn(
            f"DataSplit '{self.name}' (model_group '{self.model_group}'): dropping "
            f"{len(dead)} independent variable(s) with no finite values in the training "
            f"set — they would crash linear models (exog contains nan) and carry no "
            f"signal: {dead}. This usually means a model-group-scoped feature "
            f"(e.g. spatial_lag, enriched for single_family only) is absent for this group.",
            stacklevel=2,
        )
        for attr in ("X_train", "X_test", "X_sales", "X_univ"):
            X = getattr(self, attr, None)
            if X is not None and X.shape[1] > 0:
                cols = [c for c in dead if c in X.columns]
                if cols:
                    setattr(self, attr, X.drop(columns=cols))
        self.ind_vars = [v for v in self.ind_vars if v not in dead]
        return dead

    def assert_ind_vars_are_finite(self, model_name: str) -> None:
        """Refuse to fit a linear model on a design matrix containing NaN or inf.

        Linear engines (``mra`` / ``multi_mra``) go through statsmodels OLS, which
        raises ``MissingDataError("exog contains inf or nans")`` naming neither the
        offending column nor the remedy. Filling the gaps here would be the wrong fix:
        a partially-populated ``ind_var`` means a fill rule is missing from
        ``data.process.fill``, and that is the user's data-preparation decision, not
        something the library should guess at. See
        :meth:`drop_all_nan_ind_vars`, which handles the genuinely signal-free case
        (a column with *no* finite values) and deliberately leaves partial gaps alone.

        So: fail, but say exactly which fields, how bad, and what to do about it.

        Parameters
        ----------
        model_name : str
            Engine name, used in the message (e.g. "mra", "multi_mra").

        Raises
        ------
        ValueError
            If any independent variable carries a non-finite value in any split.
        """
        offenders: dict[str, list[str]] = {}
        for attr in ("X_train", "X_test", "X_sales", "X_univ"):
            X = getattr(self, attr, None)
            if X is None or X.shape[0] == 0 or X.shape[1] == 0:
                continue
            numeric = X.select_dtypes(include=[np.number])
            if numeric.shape[1] == 0:
                continue
            bad = numeric.replace([np.inf, -np.inf], np.nan).isna().sum()
            bad = bad[bad > 0]
            for col, count in bad.items():
                offenders.setdefault(col, []).append(
                    f"{attr.replace('X_', '')}: {int(count):,}/{len(X):,}"
                )
        if not offenders:
            return

        detail = "\n".join(
            f"  - {col}  ({'; '.join(where)})"
            for col, where in sorted(offenders.items())
        )
        raise ValueError(
            f"{model_name}: cannot fit -- {len(offenders)} independent variable(s) "
            f"contain missing or infinite values:\n{detail}\n"
            f"Linear models (mra / multi_mra) go through statsmodels OLS, which cannot "
            f"fit a design matrix with NaN or inf. Tree engines (xgboost / lightgbm / "
            f"catboost) tolerate them, which is why this only surfaces here.\n"
            f"Fix: add a fill rule for each field above under "
            f"'data.process.fill' in settings.json (usually \"median\" for continuous "
            f"fields, \"zero\" for counts), then re-run the CLEAN stage (notebook 2) -- "
            f"fill runs there, so re-running only the modeling notebook will not pick "
            f"it up. See advanced_settings.md, 'data.process.fill'."
        )


def _as_float64_array(x) -> np.ndarray:
    """Coerce a predictions/target array or Series to a plain float64 numpy array.

    Pipeline frames use pandas nullable dtypes, so a model's ``y_train`` / predictions can come
    back as a nullable ``Float64`` / object Series, which breaks numpy ufuncs like ``np.log`` /
    ``np.exp`` ("'float' object has no callable log method"). The cleaned, index-free array is
    also what downstream ``df[field] = ...`` assignments expect (positional)."""
    return pd.to_numeric(pd.Series(x).reset_index(drop=True), errors="coerce").to_numpy(dtype="float64")


class SingleModelResults:
    """
    Container for results from a single prediction model.

    Attributes
    ----------
    ds : DataSplit
        The data split object used.
    df_universe : pd.DataFrame
        Universe DataFrame.
    df_test : pd.DataFrame
        Test DataFrame.
    df_sales : pd.DataFrame, optional
        Sales DataFrame.
    model_name : str
        Model name (unique identifier)
    model_engine : str
        Model engine ("xgboost", "mra", etc.)
    dep_var : str
        Independent variable name.
    ind_vars : list[str]
        Dependent variable names.
    model : PredictionModel
        The model used for prediction.
    pred_test : PredictionResults
        Results for the test set.
    pred_train : PredictionResults
        Results for the training set
    pred_sales : PredictionResults, optional
        Results for the sales set.
    pred_univ : Any
        Predictions for the universe (all parcels in the current scope, such as a model group).
    chd : float
        Calculated CHD value.
    utility_test : float
        Composite utility score for the test set, used for comparing models.
    utility_train : float
        Composite utility score for the training set, used for comparing models.
    is_land_predictions : bool
        Whether these results are land predictions or not.
    timing : TimingData
        Timing data for different phases of the model run.
    """

    def __init__(
        self,
        ds: DataSplit,
        field_prediction: str,
        field_horizontal_equity_id: str,
        model_name: str,
        model_engine: str,
        model: PredictionModel,
        y_pred_test: np.ndarray,
        y_pred_sales: np.ndarray | None,
        y_pred_univ: np.ndarray,
        timing: TimingData | None = None,
        verbose: bool = False,
        sale_filter: list = None
    ):
        """
        Initialize SingleModelResults by attaching predictions and computing performance metrics.

        Parameters
        ----------
        ds : DataSplit
            DataSplit object containing all necessary splits.
        field_prediction : str
            The field name for predictions.
        field_horizontal_equity_id : str
            The field name for the horizontal equity ID.
        model_name: str
            Model name (unique identifier)
        model_engine : str
            Model engine ("xboost", "mra", etc.)
        model : PredictionModel
            The model used.
        y_pred_test : numpy.ndarray
            Predictions on the test set.
        y_pred_sales : numpy.ndarray or None
            Predictions on the sales set.
        y_pred_univ : numpy.ndarray
            Predictions on the universe set.
        timing : TimingData, optional
            TimingData object.
        verbose : bool, optional
            Whether to print verbose output.
        sale_filter : list, optional
            Filter to apply to sales.
        """

        self.ds = ds

        price_range = getattr(ds, "price_range", None) if getattr(ds, "clamp", False) else None
        if price_range:
            # clamp: keep every prediction inside the sale prices the model was fit on, with room
            # (see _target_range). Whatever the engine: a linear model past its data, a tree model
            # below zero.
            y_pred_test = _cap_prediction(y_pred_test, price_range, ds, "test")
            y_pred_univ = _cap_prediction(y_pred_univ, price_range, ds, "universe")
            if y_pred_sales is not None:
                y_pred_sales = _cap_prediction(y_pred_sales, price_range, ds, "sales")

        self.is_land_predictions = ds.is_land_predictions()

        max_trim = get_max_ratio_study_trim(ds.settings, ds.model_group)

        df_univ = ds.df_universe.copy()
        df_sales = ds.df_sales.copy()
        df_test = ds.df_test.copy()

        self.field_prediction = field_prediction
        self.field_horizontal_equity_id = field_horizontal_equity_id

        df_univ[field_prediction] = y_pred_univ
        df_test[field_prediction] = y_pred_test

        if price_range:
            _add_clamped_columns(df_univ, ds, "universe")
            _add_clamped_columns(df_test, ds, "test")
            _add_clamped_columns(df_sales, ds, "sales")

        if sale_filter is not None:
            sales_before = len(df_sales)
            test_before = len(df_test)
            df_sales = select_filter(df_sales, sale_filter)
            df_test = select_filter(df_test, sale_filter)
            sales_after = len(df_sales)
            test_after = len(df_test)
            if verbose:
                print(f"{sales_after}/{sales_before} sales records passed filter")
                print(f"{test_after}/{test_before} test records passed filter")

        self.verbose = verbose
        self.sale_filter = sale_filter

        self.df_universe = df_univ
        self.df_test = df_test

        if y_pred_sales is not None:
            df_sales[field_prediction] = y_pred_sales
            self.df_sales = df_sales

        self.model_name = model_name
        self.model_engine = model_engine
        self.dep_var = ds.dep_var
        self.dep_var_test = ds.dep_var_test
        self.ind_vars = ds.ind_vars.copy()
        self.model = model

        if timing is None:
            timing = TimingData()
        timing.start("stats_test")
        self.pred_test = PredictionResults(
            self.dep_var_test, self.ind_vars, field_prediction, df_test, max_trim, self.is_land_predictions
        )
        self.df_test = self.pred_test.df.copy()
        timing.stop("stats_test")

        timing.start("stats_sales")

        self.pred_train = None
        self.pred_sales = None
        self.pred_sales_lookback = None

        if y_pred_sales is not None:
            self.pred_sales = PredictionResults(
                self.dep_var_test, self.ind_vars, field_prediction, df_sales, max_trim, self.is_land_predictions
            )
            self.df_sales = self.pred_sales.df.copy()

            # If we have predictions for sales, we also have predictions for the training subset
            df_train = df_sales.copy()
            if sale_filter is not None:
                train_before = len(df_train)
                df_train = select_filter(df_train, sale_filter)
                train_after = len(df_train)
                if verbose:
                    print(
                        f"{train_after}/{train_before} training records passed filter"
                    )

            df_train = df_train[df_train["key_sale"].isin(ds.train_keys)]
            self.pred_train = PredictionResults(
                self.dep_var_test, self.ind_vars, field_prediction, df_train, max_trim, self.is_land_predictions
            )
            self.df_train = self.pred_train.df
            
            # Get prediction results ONLY for the lookback period
            self._set_study_set(df_sales)
        
        timing.stop("stats_sales")

        timing.start("vertical_equity")
        self.ve_test = get_vertical_equity_scores(df_test, self.dep_var_test, field_prediction)
        # The trimmed counterpart, computed on the same rows the other _trim statistics
        # use. Reports that show a trimmed table need this; without it they can only
        # repeat the untrimmed score under a "trimmed" heading.
        self.ve_test_trim = get_vertical_equity_scores(
            self.pred_test.df_trim, self.dep_var_test, field_prediction
        )
        timing.stop("vertical_equity")

        self.pred_univ = y_pred_univ
        self._deal_with_log_and_area()

        timing.start("chd")
        the_fields = [field_prediction, field_horizontal_equity_id]
        the_fields = [field for field in the_fields if field in df_univ]
        df_univ_valid = df_univ[the_fields].copy()
        
        for col in df_univ_valid.columns:
            dtype = df_univ_valid[col].dtype

            # Explicit categoricals and pandas string dtype --> string
            if is_categorical_dtype(dtype) or str(dtype) == "string":
                df_univ_valid[col] = df_univ_valid[col].astype("string")

            # Heuristic for object columns
            elif dtype == "object":
                df_univ_valid[col] = _coerce_object_to_numeric_or_string(df_univ_valid[col])

        # TODO: This might need to be changed to be the $/area value rather than the total value
        if field_horizontal_equity_id in df_univ_valid:
            self.chd = quick_median_chd(
                df_univ_valid, field_prediction, field_horizontal_equity_id
            )
        else:
            self.chd = float("nan")
        timing.stop("chd")
        
        timing.start("utility")
        self.utility_test = self.pred_test.mape * 100
        if y_pred_sales is not None:
            self.utility_train = self.pred_train.mape * 100
            self.utility_sales_lookback = self.pred_sales_lookback.mape * 100
        else:
            self.utility_train = float("nan")
            self.utility_sales_lookback = float("nan")
        timing.stop("utility")
        self.timing = timing

    def _deal_with_log_and_area(self):
        # if it's a log model, we need to exponentiate the predictions
        if self.dep_var.startswith("log_"):
            self.pred_sales.y_pred = np.exp(self.pred_sales.y_pred)
            self.pred_univ = np.exp(self.pred_univ)
        if self.dep_var_test.startswith("log_"):
            self.pred_test.y_pred = np.exp(self.pred_test.y_pred)

        # if it's a area model, we need to further multiply the predictions by the size
        for suffix in ["_size", f"_land_{self.ds.unit}", f"_impr_{self.ds.unit}"]:
            if self.dep_var.endswith(suffix):
                self.pred_sales.y_pred = (
                    self.pred_sales.y_pred * self.ds.df_sales[suffix]
                )
                self.pred_univ = self.pred_univ * self.ds.df_universe[suffix]
            if self.dep_var_test.startswith("log_"):
                self.pred_test.y_pred = self.pred_test.y_pred * self.ds.df_test[suffix]

    def _set_study_set(self, df_sales: pd.DataFrame):
        """The study set: the sales in the look-back before the valuation date, with this model's
        predictions on them. By default its predictions on every sale (``df_sales``); with
        ``analysis.ratio_study.study_set_predictions: "holdout"``, its holdout predictions
        (``self.df_test``), so it's judged there on sales it never saw.
        """
        holdout = get_study_set_predictions(self.ds.settings) == "holdout"
        start_date, end_date = get_look_back_dates(self.ds.settings)
        df = filter_df_by_date_range(self.df_test if holdout else df_sales, start_date, end_date)
        max_trim = get_max_ratio_study_trim(self.ds.settings, self.ds.model_group)
        self.pred_sales_lookback = PredictionResults(
            self.dep_var_test, self.ind_vars, self.field_prediction, df, max_trim, self.is_land_predictions
        )
        self.df_sales_lookback = self.pred_sales_lookback.df
        self.ve_sales_lookback = get_vertical_equity_scores(
            self.df_sales_lookback, self.dep_var_test, self.field_prediction
        )
        self.ve_sales_lookback_trim = get_vertical_equity_scores(
            self.pred_sales_lookback.df_trim, self.dep_var_test, self.field_prediction
        )
        # The benchmark's utility on the study set: on the same predictions as its other figures there.
        self.utility_study = self.pred_sales_lookback.mape * 100 if holdout else None

    def override_test_predictions(self, df_test_full: pd.DataFrame):
        """Replace the holdout/test set with a full-coverage frame and recompute test-side stats.

        Used by nested cross-validation (:func:`openavmkit.model_runner.run_one_model_cv`): the
        fold models produce an out-of-fold prediction for every trainable sale (leakage-free w.r.t.
        both training and hyperparameter selection), and post-valuation sales get the full-refit
        model's prediction (also leakage-free — they never train). Stitched together, ``df_test_full``
        covers 100% of sales, so the reported holdout statistics carry the same n as the study set.

        ``df_test_full`` must carry the prediction in ``self.field_prediction`` in the SAME raw
        space the model emits (i.e. before any log back-transform), exactly as the ordinary
        ``__init__`` path stores it — the log back-transform is re-applied below, mirroring
        :meth:`_deal_with_log_and_area`, so CV holdout stats are on the same scale as the
        single-split pipeline for every ``dep_var_test`` (price-space is the no-op common case).
        """
        field = self.field_prediction
        max_trim = get_max_ratio_study_trim(self.ds.settings, self.ds.model_group)
        self.pred_test = PredictionResults(
            self.dep_var_test, self.ind_vars, field, df_test_full, max_trim,
            self.is_land_predictions,
        )
        self.df_test = self.pred_test.df.copy()
        self.ve_test = get_vertical_equity_scores(self.df_test, self.dep_var_test, field)
        # Recomputed from the rebuilt pred_test, or the trimmed score would still
        # describe the old (small, Phase-2) holdout rather than the OOF frame.
        self.ve_test_trim = get_vertical_equity_scores(
            self.pred_test.df_trim, self.dep_var_test, field
        )
        self.utility_test = self.pred_test.mape * 100
        # A study set on the holdout's predictions follows them to the full-coverage frame.
        if self.pred_sales_lookback is not None and get_study_set_predictions(self.ds.settings) == "holdout":
            self._set_study_set(self.df_test)
        # Match __init__ + _deal_with_log_and_area: ratio_study / mape / ve are computed on the raw
        # (pre-transform) predictions above; a log-target test var then exponentiates y_pred to
        # price space. (No-op for the usual price-space dep_var_test.)
        if self.dep_var_test.startswith("log_"):
            self.pred_test.y_pred = np.exp(self.pred_test.y_pred)

        # Keep the DataSplit's test frames consistent with this full-coverage holdout. The Phase-2
        # ds still carries its (small, throwaway) production holdout underneath; artifact writers
        # that align df_test with ds.X_test *by position* (multi_mra / mra contributions, SHAP)
        # would otherwise mismatch. Rebuild ds.{df_test,X_test,y_test} from the sales frames, which
        # are already mutually aligned and carry the right post-split feature columns.
        pos_by_key = {k: i for i, k in enumerate(self.ds.df_sales["key_sale"].astype(str))}
        pos = [pos_by_key[k] for k in self.df_test["key_sale"].astype(str) if k in pos_by_key]
        if len(pos) == len(self.df_test):
            self.ds.df_test = self.ds.df_sales.iloc[pos].reset_index(drop=True)
            self.ds.X_test = self.ds.X_sales.iloc[pos].reset_index(drop=True)
            self.ds.y_test = self.ds.y_sales.iloc[pos].reset_index(drop=True)

    def summary(self) -> str:
        """
        Generate a summary string of model performance.

        The summary includes model type, number of rows in test & universe sets, RMSE, R²,
        adjusted R², median ratio, COD, PRD, PRB, and CHD.

        Returns
        -------
        str
            Summary string.
        """

        str = ""
        str += f"Model name:   {self.model_name}\n"
        str += f"Model engine: {self.model_engine}\n"
        # Print the # of rows in test & all sales set
        # Print the MSE, RMSE, R2, and Adj R2 for test & all sales set
        str += f"-->Test set, rows: {len(self.pred_test.y)}\n"
        str += f"---->RMSE   : {self.pred_test.rmse:8.0f}\n"
        str += f"---->R2     : {self.pred_test.r2:8.4f}\n"
        str += f"---->Adj R2 : {self.pred_test.adj_r2:8.4f}\n"
        str += f"---->Slope  : {self.pred_test.slope:8.4f}\n"
        str += f"---->M.Ratio: {self.pred_test.ratio_study.median_ratio:8.4f}\n"
        str += f"---->COD    : {self.pred_test.ratio_study.cod:8.4f}\n"
        str += f"---->PRD    : {self.pred_test.ratio_study.prd:8.4f}\n"
        str += f"---->PRB    : {self.pred_test.ratio_study.prb:8.4f}\n"
        str += f"---->VEI    : {self.ve_test['vei']:8.4f}\n"
        str += f"\n"
        str += f"-->All sales set, rows: {len(self.pred_sales.y)}\n"
        str += f"---->RMSE   : {self.pred_sales_lookback.rmse:8.0f}\n"
        str += f"---->R2     : {self.pred_sales_lookback.r2:8.4f}\n"
        str += f"---->Adj R2 : {self.pred_sales_lookback.adj_r2:8.4f}\n"
        str += f"---->Slope  : {self.pred_sales_lookback.slope:8.4f}\n"
        str += f"---->M.Ratio: {self.pred_sales_lookback.ratio_study.median_ratio:8.4f}\n"
        str += f"---->COD    : {self.pred_sales_lookback.ratio_study.cod:8.4f}\n"
        str += f"---->PRD    : {self.pred_sales_lookback.ratio_study.prd:8.4f}\n"
        str += f"---->PRB    : {self.pred_sales_lookback.ratio_study.prb:8.4f}\n"
        str += f"---->VEI    : {self.ve_sales_lookback['vei']:8.4f}\n"
        str += f"---->CHD    : {self.chd:8.4f}\n"
        str += f"\n"
        return str


def _coerce_object_to_numeric_or_string(s: pd.Series,
                                        numeric_ratio_threshold: float = 0.95
                                        ) -> pd.Series:
    """
    If an object series is 'mostly' numeric (by ratio of values that can be parsed),
    return it as float; otherwise return it as string.
    """
    # Work only on non-null entries for the heuristic
    s_non_null = s.dropna()

    # If everything is null, just treat it as string to be safe
    if s_non_null.empty:
        return s.astype("string")

    # Try to parse as numeric
    numeric_non_null = pd.to_numeric(s_non_null, errors="coerce")

    # Fraction of non-null entries that successfully parse as numeric
    good = numeric_non_null.notna().sum()
    ratio = good / len(s_non_null)

    if ratio >= numeric_ratio_threshold:
        # Column is "basically numeric": convert full column to numeric
        # (this will keep NaNs/None as NaN)
        return pd.to_numeric(s, errors="coerce").astype(float)
    else:
        # Treat as categorical/string
        return s.astype("string")


def land_utility_score(land_results: LandPredictionResults) -> float:
    """Calculates a "land utility score", based on the following:

    1. Accuracy:

      - Land ratio study median ratio
      - Land ratio study untrimmed COD

    2. Consistency:

      - Land CHD
      - Impr CHD

    3. Sanity:

      - Null and negative predictions
      - Overshoot allocations (> 1.0)
      - Undershoot allocations (vacant land < 1.0)

    Parameters
    ----------
    land_results : LandPredictionResults

    Returns
    -------
    float
        The calculated land utility score

    """
    # Utility score is a composite score based on the following:
    # 1. Accuracy:
    #   - Land ratio study median ratio
    #   - Land ratio study untrimmed COD
    # 2. Consistency:
    #   - Land CHD
    #   - Impr CHD
    # 3. Sanity:
    #   - All the various sanity checks

    # Normalization values
    cod_base = 15
    chd_land_base = 15
    chd_impr_base = (
        30  # we're more tolerant of higher CHD values for improvement than for land
    )
    dist_ratio_base = 0.01

    # Weights
    weight_dist_ratio = 10.0
    weight_chd_land = 10.0
    weight_chd_impr = 10.0
    weight_sanity = 100.0

    weight_cod = 1.0
    weight_invalid = 2.0
    weight_overshoot = 10.0
    weight_undershoot = 1.0

    # penalize over-estimates; err on the side of under-estimates
    ratio_over_penalty = 2 if land_results.land_ratio_study.median_ratio < 1.05 else 1

    cod = land_results.land_ratio_study.cod
    dist_ratio = abs(1.0 - cod)

    # Normalize the scores around the base values
    cod_score = cod / cod_base
    dist_ratio_score = dist_ratio / dist_ratio_base
    chd_land_score = land_results.land_chd / chd_land_base
    chd_impr_score = land_results.impr_chd / chd_impr_base

    # Calculate weighted components
    weighted_cod_score = cod_score * weight_cod
    weighted_dist_ratio_score = (
        dist_ratio_score * weight_dist_ratio * ratio_over_penalty
    )

    weighted_chd_land_score = chd_land_score * weight_chd_land
    weighted_chd_impr_score = chd_impr_score * weight_chd_impr
    weighted_chd_score = weighted_chd_land_score + weighted_chd_impr_score

    # sanity
    perc_invalid = (
        (100 * land_results.perc_land_invalid)
        + (100 * land_results.perc_impr_invalid)
        + (100 * land_results.perc_dont_add_up)
    )
    perc_overshoot = 100 * land_results.perc_land_overshoot
    perc_undershoot = 100 * land_results.perc_vacant_land_not_100

    perc_invalid *= weight_invalid
    perc_overshoot *= weight_overshoot
    perc_undershoot *= weight_undershoot

    sanity_score = perc_invalid + perc_overshoot + perc_undershoot
    weighted_sanity_score = sanity_score * weight_sanity

    final_score = (
        weighted_dist_ratio_score
        + weighted_cod_score
        + weighted_chd_score
        + weighted_sanity_score
    )
    return final_score


def model_utility_score(
    model_results: SingleModelResults, test_set: bool = False
) -> float:
    """
    Compute a utility score for a model based on error, median ratio, COD, and CHD.

    Lower scores are better. This function is the weighted average of the following:
    median ratio distance from 1.0, COD, CHD. It also adds a penalty for suspiciously low
    COD values, to punish sales chasing.

    Parameters
    ----------
    model_results : SingleModelResults
        SingleModelResults object.
    test_set : bool, optional
        If True, compute the score using the test set results. Defaults to False.

    Returns
    -------
    float
        Computed utility score.
    """

    weight_dist_ratio = 1000.00
    weight_cod = 1.50
    weight_chd = 1.00
    weight_sales_chase = 7.5

    if test_set:
        pred = model_results.pred_test
    else:
        pred = model_results.pred_train

    cod = pred.ratio_study.cod
    chd = model_results.chd

    # Penalize over-estimates; err on the side of under-estimates
    ratio_over_penalty = 2 if pred.ratio_study.median_ratio < 1.05 else 1

    # calculate base score
    dist_ratio_score = (
        abs(1.0 - pred.ratio_study.median_ratio)
        * weight_dist_ratio
        * ratio_over_penalty
    )
    cod_score = cod * weight_cod
    chd_score = chd * weight_chd

    # penalize very low COD's with bad horizontal equity
    if cod == 0.0:
        cod = 1e-6
    sales_chase_score = ((1.0 / cod) * chd) * weight_sales_chase
    final_score = dist_ratio_score + cod_score + chd_score + sales_chase_score
    return final_score


def safe_predict(callable, X: Any, params: Dict[str, Any] = None) -> np.ndarray:
    """
    Safely obtain predictions from a callable model function.

    Returns an empty array if the input is empty.

    Parameters
    ----------
    callable : callable
        Prediction function.
    X : Any
        Input features.
    params : Dict[str, Any], optional
        Additional parameters for the callable.

    Returns
    -------
    numpy.ndarray
        Predicted values as a NumPy array.
    """

    if len(X) == 0:
        return np.array([])
    if params is None:
        params = {}
    return callable(X, **params)


def _training_range(X: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """Each numeric variable's lowest and highest value in a model's training data (not the
    intercept's constant column, and not a 0/1 variable: one can't be extrapolated, and capping
    one that is always 0 in training would turn a category the model never saw into one it did)."""
    num = X.select_dtypes("number")
    out = {}
    for c in num.columns:
        if c == "const":
            continue
        if num[c].dropna().isin([0, 1]).all():
            continue
        lo, hi = num[c].min(), num[c].max()
        if pd.notna(lo) and pd.notna(hi):
            out[c] = (float(lo), float(hi))
    return out


# How far past its own sales a location's regression may go, in widths of the range they span (never past the
# range of all the sales). At 0, an ordinary house where only small ones sold was valued as the largest of those,
# about 30% low. Without a limit, a slope fitted to a narrow range ran away (a condo's share of the land, where
# every unit sold has about the same). See tests/test_clamp_scenarios.py.
_CLAMP_LOCAL_ROOM = 1.0


def _with_local_room(bounds: dict[str, tuple[float, float]]) -> dict[str, tuple[float, float]]:
    """A location's ranges, each widened at both ends by ``_CLAMP_LOCAL_ROOM`` times its width."""
    return {c: (lo - _CLAMP_LOCAL_ROOM * (hi - lo), hi + _CLAMP_LOCAL_ROOM * (hi - lo)) for c, (lo, hi) in bounds.items()}


def _clip_to_range(X: pd.DataFrame, bounds: dict[str, tuple[float, float]]) -> pd.DataFrame:
    """X with each column that has a range capped at it (a copy)."""
    cols = [c for c in bounds if c in X.columns and pd.api.types.is_numeric_dtype(X[c])]
    X = X.copy()
    if cols:
        lo = pd.Series({c: bounds[c][0] for c in cols})
        hi = pd.Series({c: bounds[c][1] for c in cols})
        X[cols] = X[cols].astype(float).clip(lower=lo, upper=hi, axis=1)
    return X


def _clamp_to_training_range(
    ds: DataSplit, bounds: dict[str, tuple[float, float]] | None
) -> None:
    """Cap each variable in the test, sales and universe tables at the range the model was fit
    on, so a parcel far outside every sale (a building bigger than any that sold) isn't valued
    by extending the fitted line past its data; in a log model that grows exponentially. The
    capped tables replace the DataSplit's own, so the written contributions add up to the
    predictions."""
    if not bounds:
        return
    for name, table in (("X_test", "test"), ("X_sales", "sales"), ("X_univ", "universe")):
        X = getattr(ds, name, None)
        if X is not None:
            capped = _clip_to_range(X, bounds)
            _note_clamped_variables(ds, table, X, capped, bounds)
            setattr(ds, name, capped)


# The name a capped prediction goes by in ``DataSplit.clamped``, beside the capped variables' names.
_CLAMPED_VALUE = "(value)"
# The columns that say what ``clamp`` did to a parcel, in a model's predictions.
CLAMPED_FIELDS = ["clamped_variables", "clamped_value"]


def _note_clamped(ds: DataSplit, table: str, what: str, mask: np.ndarray) -> None:
    """Record the rows of a table where a variable, or the prediction, was capped. Adds to what's
    already recorded: a table can be capped more than once (the second time changes nothing)."""
    if not mask.any():
        return
    if ds.clamped is None:
        ds.clamped = {}
    caps = ds.clamped.setdefault(table, {})
    caps[what] = mask | caps[what] if what in caps else mask


def _note_clamped_variables(
    ds: DataSplit, table: str, before: pd.DataFrame, after: pd.DataFrame, variables, rows: np.ndarray | None = None
) -> None:
    """Record which variables were capped, and where. ``rows`` is a mask over the table, when
    ``before`` and ``after`` are only those rows of it."""
    for c in variables:
        if c not in before.columns or not pd.api.types.is_numeric_dtype(before[c]):
            continue
        old = before[c].to_numpy(dtype=float, na_value=np.nan)
        new = after[c].to_numpy(dtype=float, na_value=np.nan)
        mask = (old != new) & ~np.isnan(old)
        if rows is not None:
            whole = np.zeros(len(rows), dtype=bool)
            whole[rows] = mask
            mask = whole
        _note_clamped(ds, table, c, mask)


def _add_clamped_columns(df: pd.DataFrame, ds: DataSplit, table: str) -> None:
    """Add what ``clamp`` did to each row: ``clamped_variables``, the variables that were capped
    (comma-separated, blank if none), and ``clamped_value``, whether the prediction was."""
    caps = (ds.clamped or {}).get(table, {})
    names = np.full(len(df), "", dtype=object)
    for what, mask in caps.items():
        if what != _CLAMPED_VALUE:
            names[mask] = [f"{n}, {what}" if n else what for n in names[mask]]
    df["clamped_variables"] = names
    df["clamped_value"] = caps.get(_CLAMPED_VALUE, np.zeros(len(df), dtype=bool))


# How far past its sales a clamped model's value may go: from half the lowest sale price it was
# fit on to twice the highest. Enough room for a parcel a little better than every sale; far less
# than an extrapolation gone wrong (10^9 to 10^31 times the highest sale on county data).
_CLAMP_PRICE_ROOM = 2.0


def _target_range(y_fit, log: bool) -> tuple[float, float]:
    """The range a clamped model's predictions are kept in, in the space it was fit in: half the
    lowest target it was fit on to twice the highest (log price for a log model)."""
    y = _as_float64_array(y_fit)
    lo, hi = float(np.nanmin(y)), float(np.nanmax(y))
    if log:
        room = float(np.log(_CLAMP_PRICE_ROOM))
        return lo - room, hi + room
    return (lo / _CLAMP_PRICE_ROOM if lo > 0 else lo), (hi * _CLAMP_PRICE_ROOM if hi > 0 else hi)


def _cap_prediction(y, target_range: tuple[float, float] | None, ds: DataSplit, table: str):
    """Predictions kept inside the range of the sale prices the model was fit on, with room
    (``clamp``, ``_target_range``): capping each variable can't stop an unusual mix of in-range
    values adding up to an absurd value when a regression's coefficients are large and offset each
    other. The rows it caps are recorded in ``ds.clamped``."""
    if not target_range:
        return y
    y = _as_float64_array(y)
    _note_clamped(ds, table, _CLAMPED_VALUE, (y < target_range[0]) | (y > target_range[1]))
    return np.clip(y, target_range[0], target_range[1])


def _with_clamp_column(df_contrib: pd.DataFrame, target_range: tuple[float, float] | None) -> pd.DataFrame:
    """A capped prediction's contributions: a ``clamp`` column holding what the cap took off
    (or added), so ``contribution_sum`` still adds up to the prediction and shows where the cap
    applied."""
    if not target_range or "contribution_sum" not in df_contrib.columns:
        return df_contrib
    total = df_contrib["contribution_sum"]
    cap = total.clip(lower=target_range[0], upper=target_range[1]) - total
    df_contrib.insert(df_contrib.columns.get_loc("contribution_sum"), "clamp", cap)
    df_contrib["contribution_sum"] = total + cap
    return df_contrib


def predict_mra(
    ds: DataSplit, model: MRAModel, timing: TimingData, verbose: bool = False
) -> SingleModelResults:
    """
    Generate predictions using a Multiple Regression Analysis (MRA) model.

    Parameters
    ----------
    ds : DataSplit
        DataSplit object containing train/test/universe splits.
    model : MRAModel
        Fitted MRA model instance.
    timing : TimingData
        TimingData object for recording performance metrics.
    verbose : bool, optional
        If True, print verbose output. Defaults to False.

    Returns
    -------
    SingleModelResults
        Container with predictions and associated performance metrics.
    """
    fitted_model: RegressionResults = model.fitted_model

    # predict on test set:
    timing.start("predict_test")
    y_pred_test = safe_predict(fitted_model.predict, ds.X_test)
    timing.stop("predict_test")

    # predict on the sales set:
    timing.start("predict_sales")
    y_pred_sales = safe_predict(fitted_model.predict, ds.X_sales)
    timing.stop("predict_sales")

    # predict on the universe set:
    timing.start("predict_univ")
    y_pred_univ = safe_predict(fitted_model.predict, ds.X_univ)
    timing.stop("predict_univ")

    target_range = getattr(model, "target_range", None)
    y_pred_test = _cap_prediction(y_pred_test, target_range, ds, "test")
    y_pred_sales = _cap_prediction(y_pred_sales, target_range, ds, "sales")
    y_pred_univ = _cap_prediction(y_pred_univ, target_range, ds, "universe")

    # Log model: predictions are in log space — bring them back to price space here so the model's
    # output is always price-space and the rest of the pipeline stays log-agnostic.
    if getattr(model, "log", False):
        y_pred_test = np.exp(_as_float64_array(y_pred_test))
        y_pred_sales = np.exp(_as_float64_array(y_pred_sales))
        y_pred_univ = np.exp(_as_float64_array(y_pred_univ))

    timing.stop("total")

    model_name = ds.name
    model_engine = "mra"
    
    results = SingleModelResults(
        ds,
        "prediction",
        "he_id",
        model_name,
        model_engine,
        model,
        y_pred_test,
        y_pred_sales,
        y_pred_univ,
        timing=timing,
        verbose=verbose,
    )

    return results


def run_mra(
    ds: DataSplit,
    intercept: bool = True,
    verbose: bool = False,
    model: MRAModel | None = None,
    log: bool = False,
    clamp: bool = False,
) -> SingleModelResults:
    """
    Train an MRA model and return its prediction results.

    Parameters
    ----------
    ds : DataSplit
        DataSplit object.
    intercept : bool, optional
        Whether to include an intercept in the model. Defaults to True.
    verbose : bool, optional
        Whether to print verbose output. Defaults to False.
    model : MRAModel or None, optional
        Optional pre-trained MRAModel. Defaults to None.
    log : bool, optional
        If True, fit the regression on the natural log of the target and exponentiate the
        predictions back to price space (handled in ``predict_mra``). This keeps a linear model
        from extrapolating negative values for expensive/atypical parcels. The model's output is
        always in price space, so nothing downstream (metrics, ensemble) needs to know. Defaults
        to False.
    clamp : bool, optional
        If True, cap each variable at the range seen in training before predicting, so the
        model doesn't extrapolate past its data. Defaults to False.

    Returns
    -------
    SingleModelResults
        Prediction results from the MRA model.
    """
    timing = TimingData()

    timing.start("total")

    timing.start("setup")
    ds = ds.encode_categoricals_with_one_hot()
    if clamp and not ds.clamp:
        ds = ds.copy()  # don't change the caller's split
        ds.clamp = True
    ds.split()  # with clamp, capped at the training range

    # Drop any all-NaN feature columns before fitting, so an absent model-group-scoped
    # feature (e.g. spatial_lag on a non-single_family group) degrades to a warning
    # instead of MissingDataError("exog contains inf or nans").
    ds.drop_all_nan_ind_vars(verbose=verbose)

    if intercept:
        ds.X_train = sm.add_constant(ds.X_train, has_constant='add')
        ds.X_test = sm.add_constant(ds.X_test, has_constant='add')
        ds.X_sales = sm.add_constant(ds.X_sales, has_constant='add')
        ds.X_univ = sm.add_constant(ds.X_univ, has_constant='add')

    timing.stop("setup")

    timing.start("parameter_search")
    timing.stop("parameter_search")

    ds.X_train = ds.X_train.astype(float)
    ds.y_train = ds.y_train.astype(float)

    # Any remaining NaN/inf is a missing fill rule, not something to paper over.
    ds.assert_ind_vars_are_finite("mra")

    timing.start("train")
    if model is None:
        y_fit = ds.y_train
        if log:
            y_arr = _as_float64_array(ds.y_train)
            if not np.all(y_arr > 0):
                raise ValueError(
                    "run_mra(log=True) requires strictly positive targets, but found values "
                    "<= 0 (or NaN). Filter non-positive / invalid sales before log-modeling."
                )
            y_fit = pd.Series(np.log(y_arr), index=ds.y_train.index)
        linear_model = sm.OLS(y_fit, ds.X_train)
        fitted_model = linear_model.fit()
        target_range = _target_range(y_fit, log) if clamp else None
        model = MRAModel(fitted_model, intercept, log=log, target_range=target_range)
    timing.stop("train")

    return predict_mra(ds, model, timing, verbose)


def run_multi_mra(
    ds: DataSplit,
    outpath: str,
    location_fields: list[str],
    optimize_vars: bool = False,
    intercept: bool = True,
    verbose: bool = False,
    min_sample_size: int = 15,
    log: bool = False,
    clamp: bool = False,
) -> SingleModelResults:
    """
    Train a hierarchical Multi-MRA model and return its prediction results.

    Parameters
    ----------
    ds : DataSplit
        DataSplit object (sales/universe/splits should already be set up).
    outpath : str
        Path to write parameters out to
    location_fields : list[str]
        Ordered list of location field names, most specific -> least specific.
        These fields must exist in ds.df_train / ds.df_test / ds.df_universe.
    optimize_vars: bool, optional
        Whether to automatically trim the variable selection to the most optimal or not. Defaults to False.
    intercept : bool, optional
        Whether to include an intercept column in the regression. Defaults to True.
    verbose : bool, optional
        If True, print verbose output. Defaults to False.
    min_sample_size : int, optional
        Minimum number of observations required to fit a local OLS model
        for a specific (location_field, location_value) combination.
        Defaults to 15.
    log : bool, optional
        If True, fit on the natural log of the target (see ``run_mra``). Defaults to False.
    clamp : bool, optional
        If True, cap each variable at the range seen in training before predicting, so the
        model doesn't extrapolate past its data. Defaults to False.
    
    Returns
    -------
    SingleModelResults
        Prediction results from the Multi-MRA model.
    """

    ds_prepped, multi_model, timing = _run_multi_mra(
        ds,
        outpath,
        location_fields=location_fields,
        optimize_vars=optimize_vars,
        intercept=intercept,
        verbose=verbose,
        log=log,
        clamp=clamp,
    )
    return predict_multi_mra(ds_prepped, multi_model, timing, verbose=verbose)


def _run_multi_mra(
    ds: DataSplit,
    outpath: str,
    location_fields: list[str],
    optimize_vars: bool = True,
    intercept: bool = True,
    verbose: bool = False,
    log: bool = False,
    clamp: bool = False,
) -> tuple[DataSplit, MultiMRAModel, TimingData]:
    """
    Internal training routine for Multi-MRA.

    Returns the prepared DataSplit, a fitted MultiMRAModel, and the TimingData.
    """
    timing = TimingData()
    timing.start("total")

    # ------------------------------------------------------------------
    # Setup: encoding, splitting, intercept
    # ------------------------------------------------------------------
    timing.start("setup")

    # One-hot encode categoricals, but DO NOT encode the location fields
    # so that they remain available as raw columns for hierarchical sampling.
    # NOTE that this returns a new, separate DS object
    ds_prepped = ds.encode_categoricals_with_one_hot(exceptions=location_fields)
    if clamp and not ds_prepped.clamp:
        ds_prepped = ds_prepped.copy()  # don't change the caller's split
        ds_prepped.clamp = True

    # Re-split after encoding to refresh X_* and y_* (with clamp, capped at the training range)
    ds_prepped.split()

    # Drop any all-NaN feature columns before fitting (see run_mra) so an absent
    # model-group-scoped feature degrades to a warning rather than crashing OLS.
    ds_prepped.drop_all_nan_ind_vars(verbose=verbose)

    # Add intercept column (constant) consistently across all X matrices
    if intercept:
        ds_prepped.X_train = sm.add_constant(ds_prepped.X_train, has_constant="add")
        ds_prepped.X_test = sm.add_constant(ds_prepped.X_test, has_constant="add")
        ds_prepped.X_sales = sm.add_constant(ds_prepped.X_sales, has_constant="add")
        ds_prepped.X_univ = sm.add_constant(ds_prepped.X_univ, has_constant="add")

    # Ensure numeric dtypes
    ds_prepped.X_train = ds_prepped.X_train.astype(float)
    ds_prepped.y_train = ds_prepped.y_train.astype(float)

    # Any remaining NaN/inf is a missing fill rule, not something to paper over.
    # multi_mra fits one regression per location, so a few stray nulls would otherwise
    # surface as an opaque MissingDataError from whichever local fit hit them first.
    ds_prepped.assert_ind_vars_are_finite("multi_mra")

    # Log model: fit every regression (global + per-location) and the variable search on the log
    # of the target. Transform once here; predict_multi_mra exponentiates the predictions back to
    # price space, so the model's output stays price-space and downstream code is log-agnostic.
    if log:
        y_arr = _as_float64_array(ds_prepped.y_train)
        if not np.all(y_arr > 0):
            raise ValueError(
                "run_multi_mra(log=True) requires strictly positive targets, but found values "
                "<= 0 (or NaN). Filter non-positive / invalid sales before log-modeling."
            )
        ds_prepped.y_train = pd.Series(np.log(y_arr), index=ds_prepped.y_train.index)

    # Record the consistent feature order used for ALL regressions
    feature_names = list(ds_prepped.X_train.columns)
    
    df_train = ds_prepped.df_train
    
    X_train = ds_prepped.X_train
    y_train = ds_prepped.y_train

    # Alignment safety checks
    if len(df_train) != len(X_train):
        raise ValueError(
            f"[Multi-MRA] Length mismatch between df_train ({len(df_train)}) "
            f"and X_train ({len(X_train)})."
        )
    if not df_train.index.equals(X_train.index):
        raise ValueError(
            "[Multi-MRA] Index mismatch between df_train and X_train; "
            "cannot safely align local samples."
        )

    n_features = len(feature_names)
    timing.stop("setup")
    
    timing.start("parameter_search")
    
    # Optimize for best variables
    best_var_map = {}
    
    if optimize_vars:
        if verbose:
            print(f"Tuning Multi-MRA: searching for optimal variables. (Total variables = {n_features})...")

        model_name = ds.name

        if os.path.exists(f"{outpath}/{model_name}_vars.json"):
            best_var_map = json.loads(read_text(f"{outpath}/{model_name}_vars.json"))
            if verbose:
                print(f"--> using saved variables")

        if not best_var_map:
            for location_field in location_fields:
                if location_field not in df_train.columns:
                    continue

                field_map: Dict[str, list] = {}
                unique_locs = df_train[location_field].unique()

                if verbose:
                    print(
                        f"[Multi-MRA] Optimizing local OLS for field '{location_field}' "
                        f"with {len(unique_locs)} distinct values."
                    )

                i = 0
                for loc in unique_locs:
                    # Build mask for this specific location value
                    mask_loc = df_train[location_field].eq(loc)

                    # Safety: mask and X_train index alignment is guaranteed above
                    X_loc = X_train.loc[mask_loc, :]
                    y_loc = y_train.loc[mask_loc]

                    n_loc = len(X_loc)
                    min_n_loc = X_loc.shape[1] + 1
                    if n_loc < min_n_loc:
                        continue
                    if verbose:
                        print(f"--> {i/len(unique_locs):5.2%} -- {i:>6}/{len(unique_locs)} -- value = {loc}...")

                    try:
                        best_vars = greedy_forward_loocv(X_loc, y_loc).variables
                    except np.linalg.LinAlgError:
                        best_vars = []
                    field_map[str(loc)] = best_vars

                    i += 1

                # One entry per location field, recorded after its per-location search
                best_var_map[location_field] = field_map

            os.makedirs(outpath, exist_ok=True)
            if verbose:
                print(f"--> saving variables to \"{outpath}/{model_name}_vars.json\"")
            json.dump(best_var_map, open(f"{outpath}/{model_name}_vars.json", "w", encoding="utf-8"))

    timing.stop("parameter_search")

    # ------------------------------------------------------------------
    # Train: global regression + local regressions by location
    # ------------------------------------------------------------------
    timing.start("train")

    has_const = "const" in X_train

    # ------------------------
    # Global OLS (fallback)
    # ------------------------
    global_model = sm.OLS(y_train, X_train).fit()
    global_coef = global_model.params.reindex(feature_names, fill_value=0.0).to_numpy(dtype=float)

    if verbose:
        print(f"[Multi-MRA] Global OLS trained with {len(X_train)} observations.")
        print(f"[Multi-MRA] Number of features (including intercept if any): {len(feature_names)}")

    # ------------------------
    # Local OLS per location
    # ------------------------
    coef_map: Dict[str, Dict[Any, np.ndarray]] = {}
    local_bounds: dict[str, dict[str, dict[str, tuple[float, float]]]] = {}
    for location_field in location_fields:
        best_var_field = best_var_map.get(location_field, {})
        if location_field not in df_train.columns:
            if verbose:
                print(
                    f"[Multi-MRA] Warning: location field '{location_field}' not found in df_train; skipping."
                )
            continue

        field_map: Dict[Any, np.ndarray] = {}
        unique_locs = df_train[location_field].unique()

        if verbose:
            print(
                f"[Multi-MRA] Training local OLS for field '{location_field}' "
                f"with {len(unique_locs)} distinct values)."
            )
        
        for loc in unique_locs:
            best_vars_loc = best_var_field.get(str(loc), [])
            
            # Build mask for this specific location value
            mask_loc = df_train[location_field].eq(loc)

            # Subset of X_train with only the best variables
            best_vars_loc = list(best_vars_loc)
            if best_vars_loc:
                if has_const and "const" not in best_vars_loc:
                    best_vars_loc.append("const")
                X_best = X_train[best_vars_loc]
            else:
                X_best = X_train

            # Safety: mask and X_train index alignment is guaranteed above
            X_loc = X_best.loc[mask_loc, :]
            y_loc = y_train.loc[mask_loc]
            
            min_n_loc = X_loc.shape[1] + 1

            n_loc = len(X_loc)
            if n_loc < min_n_loc:
                # Not enough observations for a stable local regression
                continue

            # Fit local OLS; catch linear algebra issues
            try:
                local_model = sm.OLS(y_loc, X_loc).fit()
            except np.linalg.LinAlgError:
                # Singular / ill-conditioned; skip this loc
                continue

            # Align coefficients to the master feature ordering
            params = local_model.params.reindex(feature_names, fill_value=0.0)
            beta = params.to_numpy(dtype=float)

            # Store in field_map
            field_map[str(loc)] = beta
            if clamp:
                local_bounds.setdefault(location_field, {})[str(loc)] = _with_local_room(_training_range(X_loc))

        coef_map[location_field] = field_map

        if verbose:
            print(
                f"[Multi-MRA] Field '{location_field}': "
                f"trained local models for {len(field_map)} of {len(unique_locs)} locations."
            )

    timing.stop("train")
    timing.stop("total")

    multi_model = MultiMRAModel(
        coef_map=coef_map,
        global_coef=global_coef,
        feature_names=feature_names,
        intercept=intercept,
        location_fields=location_fields,
        log=log,
        local_bounds=local_bounds if clamp else None,
        target_range=_target_range(y_train, log) if clamp else None,
    )

    return ds_prepped, multi_model, timing



# ----------------------------------------------------------------------
# Prediction: predict_multi_mra
# ----------------------------------------------------------------------

def predict_multi_mra(
    ds: DataSplit,
    multi_model: MultiMRAModel,
    timing: TimingData,
    verbose: bool = False,
) -> SingleModelResults:
    """
    Generate predictions using a hierarchical Multi-MRA model.

    For each location field (most specific -> least specific), and for each
    location value, we apply the corresponding local OLS coefficients to all
    parcels in that location that have not yet been assigned a prediction.

    Any remaining parcels with no applicable local model fall back to the
    global OLS coefficients.

    Parameters
    ----------
    ds : DataSplit
        DataSplit containing train/test/sales/universe splits and features.
    multi_model : MultiMRAModel
        Fitted Multi-MRA model.
    timing : TimingData
        TimingData object tracking performance.
    verbose : bool, optional
        If True, print verbose output. Defaults to False.

    Returns
    -------
    SingleModelResults
        Container with predictions and performance metrics.
    """

    feature_names = multi_model.feature_names
    location_fields = multi_model.location_fields

    # Convenience reference to location -> coef maps
    coef_map = multi_model.coef_map
    global_coef = multi_model.global_coef
    local_bounds = getattr(multi_model, "local_bounds", None) or {}

    # ------------------------------------------------------------------
    # Helper: apply hierarchical painting for one split
    # ------------------------------------------------------------------
    def _predict_split(X_split: pd.DataFrame, y_split: pd.Series|np.ndarray|None, df_split: pd.DataFrame, split_name: str) -> tuple[np.ndarray, pd.DataFrame]:

        # NEW: ensure intercept column exists if the model was trained with one
        if "const" in feature_names and "const" not in X_split.columns:
            X_split = X_split.copy()
            X_split["const"] = 1.0

        # Safety checks: index and length alignment
        if len(X_split) != len(df_split):
            raise ValueError(
                f"[Multi-MRA] Length mismatch for split '{split_name}': "
                f"len(X_split)={len(X_split)} vs len(df_split)={len(df_split)}."
            )
        if not X_split.index.equals(df_split.index):
            raise ValueError(
                f"[Multi-MRA] Index mismatch for split '{split_name}'; "
                "X_split and df_split must have identical indices."
            )

        # Ensure all expected features are present
        missing_features = [f for f in feature_names if f not in X_split.columns and f != "const"]
        if missing_features:
            raise ValueError(
                f"[Multi-MRA] Split '{split_name}' is missing features required for prediction: "
                f"{missing_features}"
            )

        # Initialize prediction vector with NaN (meaning "not yet painted")
        y_pred = np.full(len(X_split), np.nan, dtype="float64")

        # Hierarchical painting: most specific -> least specific
        for location_field in location_fields:
            field_map = coef_map.get(location_field, {})
            if not field_map:
                # No local models for this field
                continue

            if location_field not in df_split.columns:
                # Location field not present in this split; skip
                continue

            loc_values = df_split[location_field].astype(str).to_numpy()

            if verbose:
                print(
                    f"[Multi-MRA] Split '{split_name}': "
                    f"painting using location field '{location_field}' "
                    f"({len(field_map)} trained locations)."
                )

            # For each trained location value, apply its coefficients
            for loc, beta in field_map.items():
                # Mask of rows that:
                #   - have not been predicted yet (y_pred is NaN), and
                #   - belong to this location value
                mask_unpainted = np.isnan(y_pred)
                if not mask_unpainted.any():
                    # Everything is already painted; we can stop early
                    break

                mask_loc = mask_unpainted & (loc_values == loc)
                if not mask_loc.any():
                    continue

                # Select the subset of X corresponding to this location
                X_loc = X_split.loc[mask_loc, feature_names]
                own = local_bounds.get(location_field, {}).get(loc)
                if own:
                    # clamp: a local regression is only good in and around its own location's sales
                    X_own = X_loc
                    X_loc = _clip_to_range(X_own, own)
                    _note_clamped_variables(ds, split_name, X_own, X_loc, own, rows=mask_loc)
                    capped = [c for c in own if c in X_loc.columns]
                    X_split[capped] = X_split[capped].astype(float)
                    X_split.loc[mask_loc, capped] = X_loc[capped]
                
                # Compute predictions: X_loc @ beta
                y_loc_pred = X_loc.to_numpy().dot(beta)
                
                # Select the subset of ground truth for this location
                if y_split is not None:
                    if isinstance(y_split, np.ndarray):
                        y_loc_true = y_split[mask_loc]
                    else:
                        y_loc_true = y_split.loc[mask_loc]
                
                # Assign to y_pred for these rows
                y_pred[mask_loc] = y_loc_pred

        # Global fallback for any remaining NaNs
        mask_global = np.isnan(y_pred)
        if mask_global.any():
            X_global = X_split.loc[mask_global, feature_names]
            y_pred[mask_global] = X_global.to_numpy().dot(global_coef)

        return y_pred, X_split

    # ------------------------------------------------------------------
    # Predict for each split
    # ------------------------------------------------------------------

    # TEST
    timing.start("predict_test")
    X_test = ds.X_test.copy()
    y_test = ds.y_test.copy()
    df_test = ds.df_test.copy()
    y_pred_test, X_test = _predict_split(X_test, y_test, df_test, split_name="test")
    timing.stop("predict_test")

    # SALES
    timing.start("predict_sales")
    X_sales = ds.X_sales.copy()
    y_sales = ds.y_sales.copy()
    df_sales = ds.df_sales.copy()
    y_pred_sales, X_sales = _predict_split(X_sales, y_sales, df_sales, split_name="sales")
    timing.stop("predict_sales")

    # UNIVERSE
    timing.start("predict_univ")
    X_univ = ds.X_univ.copy()
    df_univ = ds.df_universe.copy()
    y_pred_univ, X_univ = _predict_split(X_univ, None, df_univ, split_name="universe")
    timing.stop("predict_univ")

    target_range = getattr(multi_model, "target_range", None)
    y_pred_test = _cap_prediction(y_pred_test, target_range, ds, "test")
    y_pred_sales = _cap_prediction(y_pred_sales, target_range, ds, "sales")
    y_pred_univ = _cap_prediction(y_pred_univ, target_range, ds, "universe")

    if local_bounds:
        # The tables as each parcel was valued (capped near its location's range), so the written
        # contributions add up to the predictions.
        ds.X_test = X_test[ds.X_test.columns]
        ds.X_sales = X_sales[ds.X_sales.columns]
        ds.X_univ = X_univ[ds.X_univ.columns]

    # Log model: bring predictions back to price space (see _run_multi_mra). Keeps the model's
    # output price-space so the rest of the pipeline stays log-agnostic.
    if getattr(multi_model, "log", False):
        y_pred_test = np.exp(_as_float64_array(y_pred_test))
        y_pred_sales = np.exp(_as_float64_array(y_pred_sales))
        y_pred_univ = np.exp(_as_float64_array(y_pred_univ))

    timing.stop("total")

    # ------------------------------------------------------------------
    # Assemble SingleModelResults
    # ------------------------------------------------------------------
    model_name = ds.name
    model_engine = "multi_mra"

    results = SingleModelResults(
        ds,
        "prediction",
        "he_id",
        model_name,
        model_engine,
        multi_model,      # store the model object for later inspection if desired
        y_pred_test,
        y_pred_sales,
        y_pred_univ,
        timing,
        verbose=verbose,
    )

    return results



def predict_ground_truth(
    ds: DataSplit,
    ground_truth_model: GroundTruthModel,
    timing: TimingData,
    verbose: bool = False,
) -> SingleModelResults:
    """
    Generate predictions using a ground truth model.

    Uses the observed field (e.g., sale price) as the "prediction" and compares it against
    the ground truth field (e.g., true market value in a synthetic model).

    Parameters
    ----------
    ds : DataSplit
        DataSplit object containing train/test/universe splits.
    ground_truth_model : GroundTruthModel
        GroundTruthModel instance.
    timing : TimingData
        TimingData object for recording performance metrics.
    verbose : bool, optional
        If True, print verbose output. Defaults to False.

    Returns
    -------
    SingleModelResults
        Container with predictions and associated performance metrics.
    """

    observed_field = ground_truth_model.observed_field
    ground_truth_field = ground_truth_model.ground_truth_field

    model_name = "ground_truth"

    # predict on test set:
    timing.start("predict_test")
    y_pred_test = ds.df_test[observed_field].to_numpy()
    timing.stop("predict_test")

    # predict on the sales set:
    timing.start("predict_sales")
    y_pred_sales = ds.df_sales[observed_field].to_numpy()
    timing.stop("predict_sales")

    # predict on the universe set:
    timing.start("predict_univ")
    y_pred_univ = ds.df_universe[
        observed_field
    ].to_numpy()  # ds.X_univ[observed_field].to_numpy()
    timing.stop("predict_univ")

    timing.stop("total")

    ds = ds.copy()
    ds.dep_var = ground_truth_field
    ds.dep_var_test = ground_truth_field
    
    model_name = ds.name
    model_engine = "ground_truth"
    
    results = SingleModelResults(
        ds,
        "prediction",
        "he_id",
        model_name,
        model_engine,
        ground_truth_model,
        y_pred_test,
        y_pred_sales,
        y_pred_univ,
        timing,
        verbose=verbose,
    )

    return results


def predict_spatial_lag(
    ds: DataSplit, model: SpatialLagModel, timing: TimingData, verbose: bool = False
) -> SingleModelResults:
    """
    Generate predictions using a spatial lag model.

    Parameters
    ----------
    ds : DataSplit
        DataSplit object containing train/test/universe splits.
    model : SpatialLagModel
        SpatialLagModel instance.
    timing : TimingData
        TimingData object for recording performance metrics.
    verbose : bool, optional
        If True, prints verbose output. Defaults to False.

    Returns
    -------
    SingleModelResults
        Container with spatial lag predictions and associated performance metrics.
    """

    if model.per_area == False:
        field = ds.ind_vars[0]

        # predict on test set:
        timing.start("predict_test")
        y_pred_test = ds.X_test[field].to_numpy()
        timing.stop("predict_test")

        # predict on the sales set:
        timing.start("predict_sales")
        y_pred_sales = ds.X_sales[field].to_numpy()
        timing.stop("predict_sales")

        # predict on the universe set:
        timing.start("predict_univ")
        y_pred_univ = ds.X_univ[field].to_numpy()
        timing.stop("predict_univ")

    else:
        field_impr_area = ""
        field_land_area = ""
        for field in ds.ind_vars:
            if "spatial_lag" in field:
                if f"impr_{ds.unit}" in field:
                    field_impr_area = field
                if f"land_{ds.unit}" in field:
                    field_land_area = field
        if field_impr_area == "":
            raise ValueError(f"No field found for spatial lag with 'impr_{ds.unit}'")
        if field_land_area == "":
            raise ValueError(f"No field found for spatial lag with 'land_{ds.unit}'")

        if verbose:
            print(
                f"Spatial lag area model, impr={field_impr_area}, land={field_land_area}"
            )

        # predict on test set:
        timing.start("predict_test")
        idx_vacant_test = ds.X_test[f"bldg_area_finished_{ds.unit}"].le(0)
        if ds.vacant_only:
            y_pred_test = (
                ds.X_test[field_land_area].to_numpy()
                * ds.X_test[f"land_area_{ds.unit}"].to_numpy()
            )
        else:
            y_pred_test = (
                ds.X_test[field_impr_area].to_numpy()
                * ds.X_test[f"bldg_area_finished_{ds.unit}"].to_numpy()
            )
            y_pred_test[idx_vacant_test] = (
                ds.X_test[field_land_area].to_numpy()[idx_vacant_test]
                * ds.X_test[f"land_area_{ds.unit}"].to_numpy()[idx_vacant_test]
            )
        timing.stop("predict_test")

        # predict on the sales set:
        timing.start("predict_sales")
        idx_vacant_sales = ds.X_sales[f"bldg_area_finished_{ds.unit}"].le(0)
        if ds.vacant_only:
            y_pred_sales = (
                ds.X_sales[field_land_area].to_numpy()
                * ds.X_sales[f"land_area_{ds.unit}"].to_numpy()
            )
        else:
            y_pred_sales = (
                ds.X_sales[field_impr_area].to_numpy()
                * ds.X_sales[f"bldg_area_finished_{ds.unit}"].to_numpy()
            )
            y_pred_sales[idx_vacant_sales] = (
                ds.X_sales[field_land_area].to_numpy()[idx_vacant_sales]
                * ds.X_sales[f"land_area_{ds.unit}"].to_numpy()[idx_vacant_sales]
            )
        timing.stop("predict_sales")

        # predict on the universe set:
        timing.start("predict_univ")
        idx_vacant_univ = ds.X_univ[f"bldg_area_finished_{ds.unit}"].le(0)

        if ds.vacant_only:
            y_pred_univ = (
                ds.X_univ[field_land_area].to_numpy()
                * ds.X_univ[f"land_area_{ds.unit}"].to_numpy()
            )
        else:
            y_pred_univ = (
                ds.X_univ[field_impr_area].to_numpy()
                * ds.X_univ[f"bldg_area_finished_{ds.unit}"].to_numpy()
            )
            y_pred_univ[idx_vacant_univ] = (
                ds.X_univ[field_land_area].to_numpy()[idx_vacant_univ]
                * ds.X_univ[f"land_area_{ds.unit}"].to_numpy()[idx_vacant_univ]
            )
        timing.stop("predict_univ")

    timing.stop("total")

    model_engine = "spatial_lag"
    if model.per_area:
        model_engine = "spatial_lag_area"
    
    model_name = ds.name
    
    results = SingleModelResults(
        ds,
        "prediction",
        "he_id",
        model_name,
        model_engine,
        model,
        y_pred_test,
        y_pred_sales,
        y_pred_univ,
        timing,
        verbose=verbose,
    )

    return results


def predict_pass_through(
    ds: DataSplit, model: PassThroughModel, timing: TimingData, verbose: bool = False
) -> SingleModelResults:
    """
    Generate predictions using an assessor model.

    Uses the specified field from the assessor model to extract predictions directly from
    the input DataFrames.

    Parameters
    ----------
    ds : DataSplit
        DataSplit object containing train/test/universe splits.
    model : PassThroughModel
        PassThroughModel instance.
    timing : TimingData
        TimingData object for recording performance metrics.
    verbose : bool, optional
        If True, print verbose output. Defaults to False.

    Returns
    -------
    SingleModelResults
        Container with assessor model predictions and associated performance metrics.
    """

    field = model.field

    # predict on test set:
    timing.start("predict_test")
    y_pred_test = ds.X_test[field].to_numpy()
    timing.stop("predict_test")

    # predict on the sales set:
    timing.start("predict_sales")
    y_pred_sales = ds.X_sales[field].to_numpy()
    timing.stop("predict_sales")

    # predict on the universe set:
    timing.start("predict_univ")
    y_pred_univ = ds.X_univ[field].to_numpy()
    timing.stop("predict_univ")

    timing.stop("total")
    
    model_name = ds.name
    model_engine = model.engine
    
    results = SingleModelResults(
        ds,
        "prediction",
        "he_id",
        model_name,
        model_engine,
        model,
        y_pred_test,
        y_pred_sales,
        y_pred_univ,
        timing,
        verbose=verbose,
    )

    return results


def run_ground_truth(ds: DataSplit, verbose: bool = False) -> SingleModelResults:
    """
    Run a ground truth model by performing data splitting and returning predictions.

    Parameters
    ----------
    ds : DataSplit
        DataSplit object.
    verbose : bool, optional
        Whether to print verbose output. Defaults to False.

    Returns
    -------
    SingleModelResults
        Prediction results from the ground truth model.
    """

    timing = TimingData()

    timing.start("total")

    timing.start("setup")
    ds.split()
    timing.stop("setup")

    timing.start("parameter_search")
    timing.stop("parameter_search")

    timing.start("train")
    timing.stop("train")

    ground_truth_model = GroundTruthModel(
        observed_field=ds.dep_var, ground_truth_field=ds.ind_vars[0]
    )
    return predict_ground_truth(ds, ground_truth_model, timing, verbose)


def run_spatial_lag(
    ds: DataSplit, per_area: bool = False, verbose: bool = False
) -> SingleModelResults:
    """
    Run a spatial lag model by performing data splitting and returning predictions.

    Parameters
    ----------
    ds : DataSplit
        DataSplit object.
    per_area : bool, optional
        Whether to normalize the model by area size. Defaults to False.
    verbose : bool, optional
        If True, print verbose output. Defaults to False.

    Returns
    -------
    SingleModelResults
        Prediction results from the spatial lag model.
    """

    timing = TimingData()

    timing.start("total")

    timing.start("setup")
    ds.split()
    timing.stop("setup")

    timing.start("parameter_search")
    timing.stop("parameter_search")

    timing.start("train")
    timing.stop("train")

    model = SpatialLagModel(per_area=per_area)
    return predict_spatial_lag(ds, model, timing, verbose)


def run_pass_through(ds: DataSplit, model_engine: str, verbose: bool = False) -> SingleModelResults:
    """
    Run an assessor model by performing data splitting and returning predictions.

    Parameters
    ----------
    ds : DataSplit
        DataSplit object.
    model_engine : str
        Model engine ("assessor" or "pass_through")
    verbose : bool, optional
        If True, print verbose output. Defaults to False.

    Returns
    -------
    SingleModelResults
        Prediction results from the assessor model.
    """

    timing = TimingData()

    timing.start("total")

    timing.start("setup")
    ds.split()
    timing.stop("setup")

    timing.start("parameter_search")
    timing.stop("parameter_search")

    timing.start("train")
    timing.stop("train")

    model = PassThroughModel(ds.ind_vars[0], model_engine)
    return predict_pass_through(ds, model, timing, verbose)


def predict_kernel(
    ds: DataSplit, kr: KernelReg, timing: TimingData, verbose: bool = False
) -> SingleModelResults:
    """
    Generate predictions using a kernel regression model.

    Parameters
    ----------
    ds : DataSplit
        DataSplit object containing train/test/universe splits.
    kr : KernelReg
        KernelReg model instance.
    timing : TimingData
        TimingData object for recording performance metrics.
    verbose : bool, optional
        If True, print verbose output. Defaults to False.

    Returns
    -------
    SingleModelResults
        Prediction results from the kernel regression model.
    """

    u_test = ds.df_test["longitude"]
    v_test = ds.df_test["latitude"]

    u_sales = ds.df_sales["longitude"]
    v_sales = ds.df_sales["latitude"]

    u = ds.df_universe["longitude"]
    v = ds.df_universe["latitude"]

    vars_test = (u_test, v_test)
    for col in ds.X_test.columns:
        vars_test += (ds.X_test[col].to_numpy(),)

    vars_sales = (u_sales, v_sales)
    for col in ds.X_sales.columns:
        vars_sales += (ds.X_sales[col].to_numpy(),)

    vars_univ = (u, v)
    for col in ds.X_univ.columns:
        vars_univ += (ds.X_univ[col].to_numpy(),)

    X_test = np.column_stack(vars_test)
    X_sales = np.column_stack(vars_sales)
    X_univ = np.column_stack(vars_univ)

    if verbose:
        print(f"--> predicting on test set...")
    # Predict at original locations:
    timing.start("predict_test")
    y_pred_test = np.zeros(X_test.shape[0])
    if kr is not None:
        try:
            y_pred_test, _ = kr.fit(X_test)
        except LinAlgError as e:
            print(f"--> Error in kernel regression: {e}")
            y_pred_test = np.zeros(X_test.shape[0])
    timing.stop("predict_test")

    if verbose:
        print(f"--> predicting on sales set...")
    timing.start("predict_sales")
    y_pred_sales = np.zeros(X_sales.shape[0])
    if kr is not None:
        try:
            y_pred_sales, _ = kr.fit(X_sales)
        except LinAlgError as e:
            print(f"--> Error in kernel regression: {e}")
            y_pred_sales = np.zeros(X_sales.shape[0])
    timing.stop("predict_sales")

    if verbose:
        print(f"--> predicting on universe set...")
    timing.start("predict_univ")
    y_pred_univ = np.zeros(X_univ.shape[0])
    if kr is not None:
        try:
            y_pred_univ, _ = kr.fit(X_univ)
        except LinAlgError as e:
            print(f"--> Error in kernel regression: {e}")
            y_pred_univ = np.zeros(X_univ.shape[0])
    timing.stop("predict_univ")

    timing.stop("total")
    
    model_name = ds.name
    model_engine = "kernel"
    
    results = SingleModelResults(
        ds,
        "prediction",
        "he_id",
        model_name,
        model_engine,
        kr,
        y_pred_test,
        y_pred_sales,
        y_pred_univ,
        timing,
        verbose=verbose,
    )

    return results


def run_kernel(
    ds: DataSplit,
    outpath: str,
    save_params: bool = False,
    use_saved_params: bool = False,
    verbose: bool = False,
) -> SingleModelResults:
    """
    Run a kernel regression model by tuning its bandwidth and returning predictions.

    Parameters
    ----------
    ds : DataSplit
        DataSplit object.
    outpath : str
        Path to store output parameters.
    save_params : bool, optional
        Whether to save the tuned parameters. Defaults to False.
    use_saved_params : bool, optional
        Whether to load saved parameters. Defaults to False.
    verbose : bool, optional
        If True, print verbose output. Defaults to False.

    Returns
    -------
    SingleModelResults
        Prediction results from the kernel regression model.
    """

    timing = TimingData()

    timing.start("total")

    timing.start("setup")
    ds = ds.encode_categoricals_with_one_hot()
    ds.split()
    u_train = ds.df_train["longitude"]
    v_train = ds.df_train["latitude"]
    vars_train = (u_train, v_train)

    for col in ds.X_train.columns:

        # check if every value is the same:
        if ds.X_train[col].nunique() == 1:
            # add a very small amount of random noise
            # this is to prevent singular matrix errors in the Kernel regression
            ds.X_train[col] += np.random.normal(0, 1e-6, ds.X_train[col].shape)

        vars_train += (ds.X_train[col].to_numpy(),)

    X_train = np.column_stack(vars_train)
    y_train = ds.y_train.to_numpy()
    timing.stop("setup")

    timing.start("parameter_search")
    kernel_bw = None
    if use_saved_params:
        if os.path.exists(f"{outpath}/kernel_bw.pkl"):
            with open(f"{outpath}/kernel_bw.pkl", "rb") as f:
                kernel_bw = pickle.load(f)
                # if kernel_bw is not the same length as the number of variables:
                if len(kernel_bw) != X_train.shape[1]:
                    print(
                        f"-->saved bandwidth ({len(kernel_bw)} does not match the number of variables ({X_train.shape[1]}), regenerating..."
                    )
                    kernel_bw = None
            if verbose:
                print(f"--> using saved bandwidth: {kernel_bw}")
    if kernel_bw is None:
        kernel_bw = "cv_ls"
        if verbose:
            print(f"--> searching for optimal bandwidth...")
    timing.stop("parameter_search")

    timing.start("train")
    # TODO: can adjust this to handle categorical data better
    var_type = "c" * X_train.shape[1]
    defaults = EstimatorSettings(efficient=True)
    try:
        kr = KernelReg(
            endog=y_train,
            exog=X_train,
            var_type=var_type,
            bw=kernel_bw,
            defaults=defaults,
        )
        kernel_bw = kr.bw
        if save_params:
            os.makedirs(outpath, exist_ok=True)
            with open(f"{outpath}/kernel_bw.pkl", "wb") as f:
                pickle.dump(kernel_bw, f)
    except LinAlgError as e:
        print(f"--> Error in kernel regression: {e}")
        print("Kernel regression failed. Please check your data.")
        kr = None

    if verbose:
        print(f"--> optimal bandwidth = {kernel_bw}")
    timing.stop("train")

    return predict_kernel(ds, kr, timing, verbose)


def predict_gwr(
    ds: DataSplit,
    gwr_model: GWRModel,
    timing: TimingData,
    verbose: bool,
    intercept: bool = True,
) -> SingleModelResults:
    """
    Generate predictions using a Geographically Weighted Regression (GWR) model.

    Parameters
    ----------
    ds : DataSplit
        DataSplit object containing train/test/universe splits.
    gwr_model : GWRModel
        GWRModel instance containing training data and parameters.
    timing : TimingData
        TimingData object for recording performance metrics.
    verbose : bool
        If True, print verbose output.
    intercept : bool, optional
        Whether the model includes an intercept. Defaults to True.

    Returns
    -------
    SingleModelResults
        Prediction results from the GWR model.
    """

    timing.start("train")
    # You have to re-train GWR before each prediction, so we move training to the predict function
    gwr = GWR(
        gwr_model.coords_train, gwr_model.y_train, gwr_model.X_train, gwr_model.gwr_bw
    )
    gwr.fit()
    timing.stop("train")

    gwr_bw = gwr_model.gwr_bw
    coords_train = gwr_model.coords_train
    X_train = gwr_model.X_train
    y_train = gwr_model.y_train

    X_test = ds.X_test.values
    X_test = X_test.astype(np.float64)

    X_sales = ds.X_sales.values
    X_univ = ds.X_univ.values
    X_sales = X_sales.astype(np.float64)
    X_univ = X_univ.astype(np.float64)

    u_test = ds.df_test["longitude"]
    v_test = ds.df_test["latitude"]
    coords_test = list(zip(u_test, v_test))

    u_sales = ds.df_sales["longitude"]
    v_sales = ds.df_sales["latitude"]
    coords_sales = list(zip(u_sales, v_sales))

    u = ds.df_universe["longitude"]
    v = ds.df_universe["latitude"]
    coords_univ = list(zip(u, v))

    np_coords_test = np.array(coords_test)
    timing.start("predict_test")

    if len(np_coords_test) == 0 or len(X_test) == 0:
        gwr_result_test = None
        y_pred_test = np.array([])
        params_test = {}
    else:
        gwr_result_test = gwr.predict(np_coords_test, X_test)
        y_pred_test = gwr_result_test.predictions.flatten()
        params_test = gwr_result_test.params
    timing.stop("predict_test")

    timing.start("predict_sales")
    
    gwr_results_sales = _run_gwr_prediction(
        coords_sales,
        coords_train,
        X_sales,
        X_train,
        gwr_bw,
        y_train,
        intercept=intercept,
    )
    y_pred_sales = gwr_results_sales["y_pred"].flatten()
    params_sales = gwr_results_sales["params"]
    timing.stop("predict_sales")

    timing.start("predict_univ")
    gwr_results_univ = _run_gwr_prediction(
        coords_univ, coords_train, X_univ, X_train, gwr_bw, y_train, intercept=intercept
    )
    y_pred_univ = gwr_results_univ["y_pred"].flatten()
    params_univ = gwr_results_univ["params"]
    timing.stop("predict_univ")

    model_engine = "gwr"
    
    model_name = ds.name
    
    # Organize the parameters

    ## Generate column names, accounting for the intercept
    missing = [c for c in ds.ind_vars if c not in ds.X_train.columns]
    assert len(missing) == 0, f"Missing variables from dataframe: {missing}"
    cols = (["intercept"] + list(ds.ind_vars)) if intercept else list(ds.ind_vars)
    
    ## Get the key/key sale values to accompany each row
    test_list_key_sale = ds.df_test["key_sale"].values.tolist()
    test_list_key = ds.df_test["key"].values.tolist()
    sales_list_key_sale = ds.df_sales["key_sale"].values.tolist()
    sales_list_key = ds.df_sales["key"].values.tolist()
    univ_list_key = ds.df_universe["key"].values.tolist()

    ## Generate dataframes for each set of parameters, and add the keys
    df_params_test = pd.DataFrame(params_test, columns=cols)
    df_params_test.insert(0, "key_sale", test_list_key_sale)
    df_params_test.insert(1, "key", test_list_key)
    
    df_params_sales = pd.DataFrame(params_sales, columns=cols)
    df_params_sales.insert(0, "key_sale", sales_list_key_sale)
    df_params_sales.insert(1, "key", sales_list_key)
    
    df_params_univ = pd.DataFrame(params_univ, columns=cols)
    df_params_univ.insert(0, "key", univ_list_key)
    
    ## Stash these in the model object so they can be written out later
    gwr_model.params_sales = df_params_sales
    gwr_model.params_test = df_params_test
    gwr_model.params_univ = df_params_univ
    
    results = SingleModelResults(
        ds,
        "prediction",
        "he_id",
        model_name,
        model_engine,
        gwr_model,
        y_pred_test,
        y_pred_sales,
        y_pred_univ,
        timing,
    )
    timing.stop("total")

    return results


def run_gwr(
    ds: DataSplit,
    outpath: str,
    save_params: bool = False,
    use_saved_params: bool = False,
    verbose: bool = False
) -> SingleModelResults:
    """
    Run a GWR model by tuning its bandwidth and generating predictions.

    Parameters
    ----------
    ds : DataSplit
        DataSplit object.
    outpath : str
        Output path for saving parameters.
    save_params : bool, optional
        Whether to save tuned parameters. Defaults to False.
    use_saved_params : bool, optional
        Whether to load saved parameters. Defaults to False.
    verbose : bool, optional
        If True, print verbose output. Defaults to False.

    Returns
    -------
    SingleModelResults
        Prediction results from the GWR model.
    """

    timing = TimingData()

    timing.start("total")

    timing.start("setup")
    ds = ds.encode_categoricals_with_one_hot()
    ds.split()
    u_train = ds.df_train["longitude"]
    v_train = ds.df_train["latitude"]
    coords_train = list(zip(u_train, v_train))

    y_train = ds.y_train.to_numpy().reshape((-1, 1))

    X_train = ds.X_train.values

    # noise to reduce singularities
    X_train = X_train + np.random.normal(0, 1e-6, X_train.shape)

    X_train = X_train.astype(np.float64, copy=False)
    y_train = y_train.astype(np.float64, copy=False)
    timing.stop("setup")

    # -----------------------------
    # input validation / guard
    # -----------------------------
    n = int(y_train.shape[0])
    k = int(X_train.shape[1])

    # mgwr/spglm/spreg will raise if rows < cols; in practice rows <= cols is not workable anyway
    if n <= k:
        if verbose:
            print(f"Skipping GWR: n_rows={n} <= n_features={k} (one-hot probably exploded).")
        return None  # type: ignore[return-value]

    # Also guard NaNs/Infs early (spreg will raise too, but this makes it clearer)
    if not (np.isfinite(X_train).all() and np.isfinite(y_train).all()):
        if verbose:
            print("Skipping GWR: X_train or y_train contains NaN/inf.")
        return None  # type: ignore[return-value]

    model_engine = "gwr"
    
    model_name = ds.name

    timing.start("parameter_search")
    gwr_bw = -1.0

    if verbose:
        print("Tuning GWR: searching for optimal bandwidth...")

    if use_saved_params:
        if os.path.exists(f"{outpath}/{model_name}_bw.json"):
            gwr_bw = json.loads(read_text(f"{outpath}/{model_name}_bw.json"))
            if verbose:
                print(f"--> using saved bandwidth: {gwr_bw:0.2f}")

    if gwr_bw < 0:
        bw_max = n

        try:
            gwr_selector = Sel_BW(coords_train, y_train, X_train)
            gwr_bw = gwr_selector.search(bw_max=bw_max)

        except ValueError:
            if n < 100:
                gwr_selector = Sel_BW(coords_train, y_train, X_train, fixed=True, n_jobs=1)
                gwr_bw = gwr_selector.search()
            else:
                gwr_selector = Sel_BW(coords_train, y_train, X_train, fixed=True)
                gwr_bw = gwr_selector.search()

        except Exception as e:
            # catch the spreg "more columns than rows" error (and only that)
            msg = str(e).lower()
            if "more columns than rows" in msg:
                if verbose:
                    print(f"Skipping GWR: {e}")
                return None  # type: ignore[return-value]
            raise

        if save_params:
            os.makedirs(outpath, exist_ok=True)
            json.dump(gwr_bw, open(f"{outpath}/{model_name}_bw.json", "w", encoding="utf-8"))

        if verbose:
            print(f"--> optimal bandwidth = {gwr_bw:0.2f}")

    timing.stop("parameter_search")

    X_train = np.asarray(X_train, dtype=np.float64)
    gwr_model = GWRModel(coords_train, X_train, y_train, gwr_bw)

    return predict_gwr(ds, gwr_model, timing, verbose)



def _fix_bool_objs(ds:DataSplit, verbose: bool = False):
    # Fix for object-typed boolean columns (especially 'within_*' fields)
    for col in ds.X_train.columns:
        if col.startswith("within_") or (
            ds.X_train[col].dtype == "object"
            and ds.X_train[col].isin([True, False]).all()
        ):
            if verbose:
                print(f"Converting column {col} from {ds.X_train[col].dtype} to bool")
            ds.X_train[col] = ds.X_train[col].astype(bool)
            if col in ds.X_test.columns:
                ds.X_test[col] = ds.X_test[col].astype(bool)
            if col in ds.X_univ.columns:
                ds.X_univ[col] = ds.X_univ[col].astype(bool)
            if col in ds.X_sales.columns:
                ds.X_sales[col] = ds.X_sales[col].astype(bool)
    return ds


def predict_xgboost(
    ds: DataSplit,
    xgboost_model: XGBoostModel,
    timing: TimingData,
    verbose: bool = False,
) -> SingleModelResults:
    """
    Generate predictions using an XGBoost model.

    Parameters
    ----------
    ds : DataSplit
        DataSplit object containing train/test/universe splits.
    xgboost_model : XGBoostModel
        Trained XGBoostModel instance.
    timing : TimingData
        TimingData object for recording performance metrics.
    verbose : bool, optional
        If True, print verbose output. Defaults to False.

    Returns
    -------
    SingleModelResults
        Prediction results from the XGBoost model.
    """
    regressor = xgboost_model.regressor

    timing.start("predict_test")
    y_pred_test = safe_predict(regressor.predict, ds.X_test)
    timing.stop("predict_test")

    timing.start("predict_sales")
    y_pred_sales = safe_predict(regressor.predict, ds.X_sales)
    timing.stop("predict_sales")

    timing.start("predict_univ")
    y_pred_univ = safe_predict(regressor.predict, ds.X_univ)
    timing.stop("predict_univ")

    timing.stop("total")
    
    model_name = ds.name
    model_engine = "xgboost"
    
    results = SingleModelResults(
        ds,
        "prediction",
        "he_id",
        model_name,
        model_engine,
        xgboost_model,
        y_pred_test,
        y_pred_sales,
        y_pred_univ,
        timing,
        verbose=verbose,
    )
    return results


def run_xgboost(
    ds: DataSplit,
    outpath: str,
    save_params: bool = False,
    use_saved_params: bool = False,
    verbose: bool = False,
    n_trials: int = 50,
    seed: int | None = 42,
) -> SingleModelResults:
    """
    Run an XGBoost model by tuning parameters, training, and predicting.

    Parameters
    ----------
    ds : DataSplit
        DataSplit object.
    outpath : str
        Output path for saving parameters.
    save_params : bool, optional
        Whether to save tuned parameters. Defaults to False.
    use_saved_params : bool, optional
        Whether to load saved parameters. Defaults to False.
    n_trials : int, optional
        How many trials do run during parameter search. Defaults to 50.
    verbose : bool, optional
        If True, print verbose output. Defaults to False.

    Returns
    -------
    SingleModelResults
        Prediction results from the XGBoost model.
    """

    timing = TimingData()

    timing.start("total")

    ds = ds.encode_categoricals_as_categories()
    ds.split()

    # Fix for object-typed boolean columns (especially 'within_*' fields)
    ds = _fix_bool_objs(ds, verbose)

    parameters = _get_params(
        "XGBoost",
        ds.name,
        ds,
        _tune_xgboost,
        outpath,
        save_params,
        use_saved_params,
        verbose,
        n_trials=n_trials,
        random_state=seed,
    )

    parameters["verbosity"] = 0
    parameters["device"] = "cpu"
    parameters["objective"] = "reg:squarederror"

    parameters["enable_categorical"] = True
    parameters.setdefault("tree_method", "hist")
    parameters.setdefault("max_cat_to_onehot", 1)
    if seed is not None:
        parameters.setdefault("random_state", seed)

    # Honor the tuned round count. The sklearn API uses n_estimators, so the native-API
    # num_boost_round the tuner selected must be mapped onto it — otherwise XGBRegressor silently
    # falls back to its default (100 trees), leaving the final model undertrained relative to the
    # learning_rate the tuner chose. This mirrors LightGBM/CatBoost, whose finals also train their
    # tuned round count on all data.
    if "num_boost_round" in parameters:
        parameters["n_estimators"] = int(parameters.pop("num_boost_round"))

    # parameters["eval_metric"] = "rmse"
    xgb = xgboost_module()  # the optional "xgboost" extra
    regressor = xgb.XGBRegressor(**parameters)

    timing.start("train")
    regressor.fit(ds.X_train, ds.y_train)
    timing.stop("train")
    
    cat_vars = [var for var in ds.categorical_vars if var in ds.X_train.columns.values]
    cat_data = TreeBasedCategoricalData.from_training_data(
        ds.X_train,
        categorical_cols=cat_vars,
    )

    xgboost_model = XGBoostModel(regressor=regressor, cat_data=cat_data)
    
    return predict_xgboost(ds, xgboost_model, timing, verbose)


def predict_lightgbm(
    ds: DataSplit, model: LightGBMModel, timing: TimingData, verbose: bool = False
) -> SingleModelResults:
    """
    Generate predictions using a LightGBM model.

    Parameters
    ----------
    ds : DataSplit
        DataSplit object containing train/test/universe splits.
    model : LightGBMModel
        Trained LightGBM model.
    timing : TimingData
        TimingData object for recording performance metrics.
    verbose : bool, optional
        If True, print verbose output. Defaults to False.

    Returns
    -------
    SingleModelResults
        Prediction results from the LightGBM model.
    """
    gbm:Booster = model.booster

    timing.start("predict_test")
    y_pred_test = safe_predict(
        gbm.predict, ds.X_test, {"num_iteration": gbm.best_iteration}
    )
    timing.stop("predict_test")

    timing.start("predict_sales")
    y_pred_sales = safe_predict(
        gbm.predict, ds.X_sales, {"num_iteration": gbm.best_iteration}
    )
    timing.stop("predict_sales")

    timing.start("predict_univ")
    y_pred_univ = safe_predict(
        gbm.predict, ds.X_univ, {"num_iteration": gbm.best_iteration}
    )
    timing.stop("predict_univ")

    timing.stop("total")
    
    model_name = ds.name
    model_engine = "lightgbm"
    
    results = SingleModelResults(
        ds,
        "prediction",
        "he_id",
        model_name,
        model_engine,
        model,
        y_pred_test,
        y_pred_sales,
        y_pred_univ,
        timing,
        verbose=verbose,
    )
    return results


def run_lightgbm(
    ds: DataSplit,
    outpath: str,
    save_params: bool = False,
    use_saved_params: bool = False,
    n_trials: int = 50,
    verbose: bool = False,
    seed: int | None = 42,
) -> SingleModelResults:
    """
    Run a LightGBM model by tuning parameters, training, and predicting.

    Parameters
    ----------
    ds : DataSplit
        DataSplit object.
    outpath : str
        Output path for saving parameters.
    save_params : bool, optional
        Whether to save tuned parameters. Defaults to False.
    use_saved_params : bool, optional
        Whether to load saved parameters. Defaults to False.
    n_trials : int, optional
        How many trials do run during parameter search. Defaults to 50.
    verbose : bool, optional
        If True, print verbose output. Defaults to False.

    Returns
    -------
    SingleModelResults
        Prediction results from the LightGBM model.
    """

    timing = TimingData()
    timing.start("total")

    timing.start("setup")
    ds = ds.encode_categoricals_as_categories()
    ds.split()
    
    # Fix for object-typed boolean columns (especially 'within_*' fields)
    ds = _fix_bool_objs(ds, verbose)
    timing.stop("setup")

    timing.start("parameter_search")
    params = _get_params(
        "LightGBM",
        ds.name,
        ds,
        _tune_lightgbm,
        outpath,
        save_params,
        use_saved_params,
        verbose,
        n_trials=n_trials,
        random_state=seed,
    )

    # Remove any problematic parameters that might cause errors with forced splits
    for param in [
        "forcedsplits_filename",
        "forced_splits_filename",
        "forced_splits_file",
        "forced_splits",
    ]:
        params.pop(param, None)

    timing.stop("parameter_search")

    timing.start("train")

    # Guard: LightGBM needs non-empty 2D train matrix
    if ds.X_train is None or ds.X_train.shape[0] < 1 or ds.X_train.shape[1] < 1:
        raise ValueError(
            f"LightGBM: empty training data (X_train shape={None if ds.X_train is None else ds.X_train.shape})."
        )
    if ds.y_train is None or len(ds.y_train) < 1:
        raise ValueError("LightGBM: empty y_train.")

    cat_vars = [v for v in ds.categorical_vars if v in ds.X_train.columns.values]
    cat_data = TreeBasedCategoricalData.from_training_data(
        ds.X_train,
        categorical_cols=cat_vars,
    )

    lgb_train = lgb.Dataset(ds.X_train, ds.y_train, categorical_feature=cat_vars)

    params["verbosity"] = -1
    if seed is not None:
        # LightGBM derives its bagging/feature-sampling sub-seeds from `seed`; the
        # deterministic/force_row_wise pair makes the fit bit-reproducible even multi-threaded.
        params.setdefault("seed", seed)
        params.setdefault("deterministic", True)
        params.setdefault("force_row_wise", True)

    num_boost_round = 1000
    if "num_iterations" in params:
        num_boost_round = params.pop("num_iterations")

    # Train on TRAIN ONLY: do not pass valid_sets, do not early stop
    gbm = lgb.train(
        params,
        lgb_train,
        num_boost_round=num_boost_round,
        callbacks=[lgb.log_evaluation(period=0)],
    )

    timing.stop("train")

    model = LightGBMModel(booster=gbm, cat_data=cat_data)

    return predict_lightgbm(ds, model, timing, verbose)


def predict_catboost(
    ds: DataSplit,
    catboost_model: CatBoostModel,
    timing: TimingData,
    verbose: bool = False,
) -> SingleModelResults:
    """
    Generate predictions using a CatBoost model.

    Parameters
    ----------
    ds : DataSplit
        DataSplit object containing train/test/universe splits.
    catboost_model : CatBoostModel
        Trained CatBoostModel instance.
    timing : TimingData
        TimingData object for recording performance metrics.
    verbose : bool, optional
        If True, print verbose output. Defaults to False.

    Returns
    -------
    SingleModelResults
        Prediction results from the CatBoost model.
    """

    cat_vars = [var for var in ds.categorical_vars if var in ds.X_train.columns.values]
    Pool = catboost_module().Pool  # the optional "catboost" extra; a CatBoost model means it's installed

    regressor = catboost_model.regressor

    timing.start("predict_test")
    if len(ds.y_test) == 0:
        y_pred_test = np.array([])
    else:
        test_pool = Pool(data=ds.X_test, label=ds.y_test, cat_features=cat_vars)
        y_pred_test = regressor.predict(test_pool)
    timing.stop("predict_test")

    timing.start("predict_sales")
    if len(ds.y_sales) == 0:
        y_pred_sales = np.array([])
    else:
        sales_pool = Pool(data=ds.X_sales, label=ds.y_sales, cat_features=cat_vars)
        y_pred_sales = regressor.predict(sales_pool)
    timing.stop("predict_sales")

    timing.start("predict_univ")
    if len(ds.X_univ) == 0:
        y_pred_univ = np.array([])
    else:
        univ_pool = Pool(data=ds.X_univ, cat_features=cat_vars)
        y_pred_univ = regressor.predict(univ_pool)
    timing.stop("predict_univ")

    timing.stop("total")
    
    model_name = ds.name
    model_engine = "catboost"

    results = SingleModelResults(
        ds,
        "prediction",
        "he_id",
        model_name,
        model_engine,
        catboost_model,
        y_pred_test,
        y_pred_sales,
        y_pred_univ,
        timing,
        verbose=verbose,
    )

    return results


def _catboost_final_params(params: dict, seed: int | None = 42) -> dict:
    """Build the final-fit CatBoost config from tuned (or saved) hyperparameters.

    Optuna's ``best_params`` holds only the *searched* keys, so the tuner's fixed settings
    (loss, bootstrap, tree policy, CTR complexity -- ``_CATBOOST_FIXED_PARAMS``) are merged in
    underneath them. Without this the final model trained on CatBoost's defaults (RMSE loss,
    MVS bootstrap, which silently ignores the tuned ``bagging_temperature``) rather than the
    configuration the hyperparameters were selected under. Tuned/saved keys win on conflict.
    """
    out = {**_CATBOOST_FIXED_PARAMS, **params}
    out["verbose"] = False
    if seed is not None:
        out.setdefault("random_seed", seed)
    return out


def run_catboost(
    ds: DataSplit,
    outpath: str,
    save_params: bool = False,
    use_saved_params: bool = False,
    n_trials: int = 50,
    verbose: bool = False,
    use_gpu: bool = True,
    seed: int | None = 42,
    categories: str = "auto",
) -> SingleModelResults:
    """
    Run a CatBoost model by tuning parameters, training, and predicting.

    Parameters
    ----------
    ds : DataSplit
        DataSplit object.
    outpath : str
        Output path for saving parameters.
    save_params : bool, optional
        Whether to save tuned parameters. Defaults to False.
    use_saved_params : bool, optional
        Whether to load saved parameters. Defaults to False.
    n_trials : int, optional
        How many trials do run during parameter search. Defaults to 50.
    verbose : bool, optional
        If True, print verbose output. Defaults to False.
    use_gpu: bool, optional
        Whether to train using the GPU or not. Defaults to True.
    categories : str, optional
        How CatBoost handles category variables: "auto" (one-hot on Windows, CatBoost's own elsewhere), "one_hot"
        (categories of up to 255 values), or "catboost" (CatBoost's own CTRs: very slow on Windows). Defaults to
        "auto". See ``tuning.catboost_one_hot_max_size``.

    Returns
    -------
    SingleModelResults
        Prediction results from the CatBoost model.
    """

    timing = TimingData()

    timing.start("total")

    timing.start("setup")
    ds = ds.encode_categoricals_as_categories()
    ds.split()
    # Fix for object-typed boolean columns (especially 'within_*' fields)
    ds = _fix_bool_objs(ds, verbose)
    timing.stop("setup")

    from openavmkit.tuning import catboost_one_hot_max_size

    one_hot = catboost_one_hot_max_size(categories)

    timing.start("parameter_search")
    params = _get_params(
        "CatBoost",
        ds.name,
        ds,
        _tune_catboost,
        outpath,
        save_params,
        use_saved_params,
        verbose,
        n_trials=n_trials,
        use_gpu=use_gpu,
        random_state=seed,
        one_hot_max_size=one_hot,
    )
    timing.stop("parameter_search")

    timing.start("setup")
    params = _catboost_final_params(params, seed)
    if one_hot:
        params["one_hot_max_size"] = one_hot
    from openavmkit.tuning import catboost_thread_count

    threads = catboost_thread_count()
    if threads is not None:
        # A fold's share of the cores when folds run in parallel; unset, CatBoost takes every core (in each fold).
        params["thread_count"] = threads
    params["train_dir"] = f"{outpath}/catboost/catboost_info"
    os.makedirs(params["train_dir"], exist_ok=True)
    cat_vars = [var for var in ds.categorical_vars if var in ds.X_train.columns.values]

    catboost = catboost_module()  # the optional "catboost" extra
    regressor = catboost.CatBoostRegressor(**params)
    train_pool = catboost.Pool(data=ds.X_train, label=ds.y_train, cat_features=cat_vars)
    timing.stop("setup")

    timing.start("train")
    regressor.fit(train_pool)
    timing.stop("train")
    
    cat_vars = [var for var in ds.categorical_vars if var in ds.X_train.columns.values]
    cat_data = TreeBasedCategoricalData.from_training_data(
        ds.X_train,
        categorical_cols=cat_vars
    )
    model = CatBoostModel(regressor=regressor, cat_data=cat_data)

    return predict_catboost(ds, model, timing, verbose)


def predict_ngboost(
    ds: DataSplit,
    ngboost_model: NGBoostModel,
    timing: TimingData,
    verbose: bool = False,
) -> SingleModelResults:
    """
    Generate predictions using an NGBoost model.

    NGBoost yields a full predictive distribution per row. The distribution mean
    is used as the point estimate (consistent with the other engines), and the
    per-parcel predictive standard deviation is surfaced as a ``<prediction>_std``
    column on the universe output (and merged onto sales by ``key``), following
    the per-parcel pattern used for ``spatial_lag`` confidence.

    Parameters
    ----------
    ds : DataSplit
        DataSplit object containing train/test/universe splits.
    ngboost_model : NGBoostModel
        Trained NGBoostModel instance.
    timing : TimingData
        TimingData object for recording performance metrics.
    verbose : bool, optional
        If True, print verbose output. Defaults to False.

    Returns
    -------
    SingleModelResults
        Prediction results from the NGBoost model.
    """
    regressor = ngboost_model.regressor
    cat_data = ngboost_model.cat_data

    def _predict_mean(X):
        if len(X) == 0:
            return np.array([])
        return regressor.predict(cat_data.to_numeric_matrix(X))

    timing.start("predict_test")
    y_pred_test = _predict_mean(ds.X_test)
    timing.stop("predict_test")

    timing.start("predict_sales")
    y_pred_sales = _predict_mean(ds.X_sales)
    timing.stop("predict_sales")

    timing.start("predict_univ")
    y_pred_univ = _predict_mean(ds.X_univ)
    # Per-parcel predictive standard deviation (Normal distribution scale).
    if len(ds.X_univ) == 0:
        std_univ = np.array([])
    else:
        std_univ = regressor.pred_dist(cat_data.to_numeric_matrix(ds.X_univ)).scale
    timing.stop("predict_univ")

    timing.stop("total")

    model_name = ds.name
    model_engine = "ngboost"

    results = SingleModelResults(
        ds,
        "prediction",
        "he_id",
        model_name,
        model_engine,
        ngboost_model,
        y_pred_test,
        y_pred_sales,
        y_pred_univ,
        timing,
        verbose=verbose,
    )

    # Surface uncertainty per the spatial_lag precedent (openavmkit/data.py): write a
    # per-parcel column on the universe (row order matches ds.X_univ), then merge onto
    # sales by parcel key so each sale carries its parcel's predictive uncertainty.
    std_field = f"{results.field_prediction}_std"
    if len(std_univ) == len(results.df_universe):
        results.df_universe[std_field] = std_univ
        if results.pred_sales is not None and "key" in results.df_sales.columns:
            results.df_sales = results.df_sales.merge(
                results.df_universe[["key", std_field]], on="key", how="left"
            )

    return results


def run_ngboost(
    ds: DataSplit,
    outpath: str,
    save_params: bool = False,
    use_saved_params: bool = False,
    verbose: bool = False,
    n_trials: int = 50,
    seed: int | None = 42,
) -> SingleModelResults:
    """
    Run an NGBoost model by tuning parameters, training, and predicting.

    NGBoost is a probabilistic gradient booster whose default sklearn tree base
    learner requires numeric input, so categoricals are encoded to a numeric
    matrix via :class:`TreeBasedCategoricalData` (the same encoding used for SHAP)
    rather than passed natively.

    Parameters
    ----------
    ds : DataSplit
        DataSplit object.
    outpath : str
        Output path for saving parameters.
    save_params : bool, optional
        Whether to save tuned parameters. Defaults to False.
    use_saved_params : bool, optional
        Whether to load saved parameters. Defaults to False.
    n_trials : int, optional
        How many trials to run during parameter search. Defaults to 50.
    verbose : bool, optional
        If True, print verbose output. Defaults to False.

    Returns
    -------
    SingleModelResults
        Prediction results from the NGBoost model.
    """

    timing = TimingData()
    timing.start("total")

    timing.start("setup")
    ds = ds.encode_categoricals_as_categories()
    ds.split()
    # Fix for object-typed boolean columns (especially 'within_*' fields)
    ds = _fix_bool_objs(ds, verbose)
    timing.stop("setup")

    timing.start("parameter_search")
    parameters = _get_params(
        "NGBoost",
        ds.name,
        ds,
        _tune_ngboost,
        outpath,
        save_params,
        use_saved_params,
        verbose,
        n_trials=n_trials,
        random_state=seed,
    )
    timing.stop("parameter_search")

    timing.start("setup")
    cat_vars = [var for var in ds.categorical_vars if var in ds.X_train.columns.values]
    cat_data = TreeBasedCategoricalData.from_training_data(
        ds.X_train,
        categorical_cols=cat_vars,
    )

    # Base-learner depth is tuned alongside the booster params; split it out.
    params = dict(parameters)
    max_depth = params.pop("max_depth", 3)
    # NGBoost's minibatch_frac<1 subsamples per boosting round, so it is nondeterministic
    # unless random_state is set on both the base learner and the booster.
    base = DecisionTreeRegressor(
        max_depth=max_depth, criterion="friedman_mse", random_state=seed
    )
    if seed is not None:
        params.setdefault("random_state", seed)
    NGBRegressor, Normal = ngboost_classes()  # the optional "ngboost" extra
    regressor = NGBRegressor(Dist=Normal, Base=base, verbose=False, **params)
    timing.stop("setup")

    timing.start("train")
    regressor.fit(
        cat_data.to_numeric_matrix(ds.X_train),
        np.asarray(ds.y_train, dtype=np.float64),
    )
    timing.stop("train")

    ngboost_model = NGBoostModel(regressor=regressor, cat_data=cat_data)

    return predict_ngboost(ds, ngboost_model, timing, verbose)


# LayeredComp fit is expensive (tree build + per-tree weight_falloff search) and fully determined by
# (X_train, hyperparameters, random_state). So we persist the whole fitted ensemble as portable JSON
# (layeredcompmodel >= 0.3.0 `to_dict`/`from_dict`) keyed by a data+hyperparameter fingerprint, and on
# reload deserialize + predict instead of refitting. This skips the ENTIRE fit when training data is
# unchanged (re-prediction, new/updated universe, notebook iteration). Guarded by the writing
# library's version + the fingerprint; any mismatch (version / fingerprint / error) falls back to a
# normal fit, so we never serve a wrong model. JSON (not pickle): portable, inspectable/auditable,
# and safe to load.
_LCOMP_TREE_COUNT = 10
_LCOMP_SAMPLE_PCT = 0.95
_LCOMP_SPLIT_METRIC = "mae"
_LCOMP_N_JOBS = 4


def _lcomp_fingerprint(X: pd.DataFrame, y, random_state: int) -> str:
    """Scope a saved-falloff cache to the training data (feature names and values, and the sale prices)
    and the hyperparams that produced it. Columns and row count alone are not enough: a re-run over the
    same sales with different prices (a new time adjustment) or a corrected field would reuse a fit
    that values every parcel from the old data."""
    data = hashlib.md5()
    data.update(pd.util.hash_pandas_object(X, index=False).to_numpy().tobytes())
    data.update(np.ascontiguousarray(np.asarray(y, dtype=np.float64)).tobytes())
    payload = "|".join([
        ",".join(map(str, list(X.columns))),
        str(len(X)),
        data.hexdigest(),
        str(_LCOMP_TREE_COUNT), str(_LCOMP_SAMPLE_PCT), str(_LCOMP_SPLIT_METRIC),
        str(random_state),
    ])
    return hashlib.md5(payload.encode()).hexdigest()[:12]


def run_layeredcomp(
    ds: DataSplit,
    outpath: str,
    save_params: bool = False,
    use_saved_params: bool = False,
    n_trials: int = 50,
    verbose: bool = False,
    seed: int | None = 42,
) -> SingleModelResults:
    """
    Run a LayeredComp model by training and predicting.

    Parameters
    ----------
    ds : DataSplit
        DataSplit object.
    outpath : str
        Output path for saving parameters.
    save_params : bool, optional
        Whether to save trained model. Defaults to False.
    use_saved_params : bool, optional
        Whether to load saved model. Defaults to False.
    n_trials : int, optional
        Not used for LayeredComp. Kept for API consistency. Defaults to 50.
    verbose : bool, optional
        If True, print verbose output. Defaults to False.
    
    Returns
    -------
    SingleModelResults
        Prediction results from the LayeredComp model.
    """

    timing = TimingData()

    timing.start("total")

    timing.start("setup")
    ds.split()

    # layeredcompmodel internally calls fillna("NaN"); this fails on pandas
    # Categorical unless "NaN" is a declared category. Coerce categories
    # to plain object dtype for all splits before fit/predict.
    ds.X_train = _coerce_categoricals_to_object(ds.X_train)
    ds.X_test = _coerce_categoricals_to_object(ds.X_test)
    ds.X_sales = _coerce_categoricals_to_object(ds.X_sales)
    ds.X_univ = _coerce_categoricals_to_object(ds.X_univ)
    timing.stop("setup")

    timing.start("parameter_search")
    timing.stop("parameter_search")

    timing.start("train")

    random_state = 42 if seed is None else seed
    import layeredcompmodel as _lcm
    model_cache_path = f"{outpath}/lcomp_model.json"
    fingerprint = _lcomp_fingerprint(ds.X_train, ds.y_train, random_state)
    # Capability guard: serialization exists from layeredcompmodel 0.3.0 on, and stays safely OFF on
    # older builds that lack it (they just do a full fit). Checked by capability rather than version
    # string because a source install can misreport its version; the API's presence is the fact we
    # actually depend on.
    lib_ok = hasattr(LCompModel, "to_dict") and hasattr(LCompModel, "from_dict")
    lcm_version = getattr(_lcm, "__version__", None)

    # Fast path: reuse a cached fitted ensemble (portable JSON, no refit) when the library supports
    # serialization and the data+hyperparameter fingerprint matches — this skips the ENTIRE fit (tree
    # build AND the per-tree weight_falloff search), so re-prediction on unchanged training data is
    # ~instant. Any problem (capability / version / fingerprint / read error) falls back to a full fit,
    # so we never serve a wrong model.
    #
    # The version must match as well as the fingerprint. The blob is layeredcompmodel's OWN
    # serialization format, so a library upgrade can change what it means while our fingerprint —
    # which covers the training data and OUR hyperparameters, not the library — stays identical. We
    # have always recorded the writer's version; without comparing it, a cache written by one version
    # was silently deserialized by the next. Exact match, not `>=`: a newer library is just as free to
    # change the format as an older one is.
    lcomp_model = None
    if use_saved_params and lib_ok and os.path.exists(model_cache_path):
        try:
            cached = json.loads(read_text(model_cache_path))
            cached_version = cached.get("lcompmodel_version")
            if cached.get("fingerprint") != fingerprint:
                pass  # stale data/hyperparams — refit (the common, unremarkable case)
            elif cached_version != lcm_version or lcm_version is None:
                # Worth saying out loud: the fit is unchanged, so the refit is pure upgrade cost and
                # would otherwise look like an unexplained slowdown after a dependency bump.
                if verbose:
                    print(
                        f"--> lcomp: cached model was written by layeredcompmodel "
                        f"{cached_version!r} but {lcm_version!r} is running; refitting."
                    )
            else:
                if verbose:
                    print(f"--> lcomp: reusing cached fitted model (skipping fit) from {model_cache_path}")
                lcomp_model = LCompModel.from_dict(cached["model"])
        except Exception as e:
            warnings.warn(f"lcomp: could not reuse cached model ({e}); refitting from scratch.")
            lcomp_model = None

    if lcomp_model is None:
        # Full fit (tree build + per-tree weight_falloff search).
        lcomp_model = LCompModel(
            tree_count=_LCOMP_TREE_COUNT, sample_pct=_LCOMP_SAMPLE_PCT,
            random_state=random_state, split_metric=_LCOMP_SPLIT_METRIC, n_jobs=_LCOMP_N_JOBS,
        )
        lcomp_model.fit(ds.X_train, ds.y_train)
        if save_params and lib_ok:
            os.makedirs(outpath, exist_ok=True)
            json.dump(
                {
                    "fingerprint": fingerprint,
                    "lcompmodel_version": lcm_version,
                    "model": lcomp_model.to_dict(),
                },
                open(model_cache_path, "w", encoding="utf-8"),
            )

    # Wrap it in our wrapper class
    wrapped_model = LayeredCompModel(lcomp_model)
    
    timing.stop("train")

    return predict_layeredcomp(ds, wrapped_model, timing, verbose)


def predict_layeredcomp(
    ds: DataSplit,
    lcomp_model: LayeredCompModel,
    timing: TimingData,
    verbose: bool = False,
) -> SingleModelResults:
    """
    Generate predictions using a LayeredComp model.

    Parameters
    ----------
    ds : DataSplit
        DataSplit object containing train/test/universe splits.
    lcomp_model : LayeredCompModel
        Trained LayeredCompModel instance.
    timing : TimingData
        TimingData object for recording performance metrics.
    verbose : bool, optional
        If True, print verbose output. Defaults to False.

    Returns
    -------
    SingleModelResults
        Prediction results from the LayeredComp model.
    """

    regressor = lcomp_model.model

    timing.start("predict_test")
    if len(ds.y_test) == 0:
        y_pred_test = np.array([])
    else:
        y_pred_test = regressor.predict(ds.X_test)
    timing.stop("predict_test")

    timing.start("predict_sales")
    if len(ds.y_sales) == 0:
        y_pred_sales = np.array([])
    else:
        y_pred_sales = regressor.predict(ds.X_sales)
    timing.stop("predict_sales")

    timing.start("predict_univ")
    if len(ds.X_univ) == 0:
        y_pred_univ = np.array([])
    else:
        y_pred_univ = regressor.predict(ds.X_univ)
    timing.stop("predict_univ")

    timing.stop("total")

    model_name = ds.name
    model_engine = "lcomp"

    results = SingleModelResults(
        ds,
        "prediction",
        "he_id",
        model_name,
        model_engine,
        lcomp_model,
        y_pred_test,
        y_pred_sales,
        y_pred_univ,
        timing,
        verbose=verbose,
    )

    return results


def predict_garbage(
    ds: DataSplit,
    garbage_model: GarbageModel,
    timing: TimingData,
    verbose: bool = False,
) -> SingleModelResults:
    """
    Generate predictions using a "garbage" model that produces random values.

    If sales_chase is specified, adjusts predictions to simulate sales chasing behavior.

    Needless to say, you should not use this model in production.

    Parameters
    ----------
    ds : DataSplit
        DataSplit object.
    garbage_model : GarbageModel
        Instance containing configuration.
    timing : TimingData
        TimingData object.
    verbose : bool, optional
        Whether to print verbose output.

    Returns
    -------
    SingleModelResults
        Prediction results from the garbage model.
    """

    timing.start("predict_test")
    normal = garbage_model.normal
    min_value = garbage_model.min_value
    max_value = garbage_model.max_value
    sales_chase = garbage_model.sales_chase

    if normal:
        y_pred_test = np.random.normal(
            loc=ds.y_train.mean(), scale=ds.y_train.std(), size=len(ds.X_test)
        )
    else:
        y_pred_test = np.random.uniform(min_value, max_value, len(ds.X_test))
    timing.stop("predict_test")

    timing.start("predict_sales")
    if normal:
        y_pred_sales = np.random.normal(
            loc=ds.y_train.mean(), scale=ds.y_train.std(), size=len(ds.X_sales)
        )
    else:
        y_pred_sales = np.random.uniform(min_value, max_value, len(ds.X_sales))
    timing.stop("predict_sales")

    timing.start("predict_univ")
    if normal:
        y_pred_univ = np.random.normal(
            loc=ds.y_train.mean(), scale=ds.y_train.std(), size=len(ds.X_univ)
        )
    else:
        y_pred_univ = np.random.uniform(min_value, max_value, len(ds.X_univ))
    timing.stop("predict_univ")

    timing.stop("total")

    df = ds.df_universe
    dep_var = ds.dep_var

    if sales_chase:
        y_pred_test = ds.y_test * np.random.choice(
            [1 - sales_chase, 1 + sales_chase], len(ds.y_test)
        )
        y_pred_sales = ds.y_sales * np.random.choice(
            [1 - sales_chase, 1 + sales_chase], len(ds.y_sales)
        )
        y_pred_univ = _sales_chase_univ(df, dep_var, y_pred_univ) * np.random.choice(
            [1 - sales_chase, 1 + sales_chase], len(y_pred_univ)
        )

    model_engine = "garbage"
    if normal:
        model_engine = "garbage_normal"
    if sales_chase:
        model_engine += "*"

    results = SingleModelResults(
        ds,
        "prediction",
        "he_id",
        ds.name,
        model_engine,
        garbage_model,
        y_pred_test,
        y_pred_sales,
        y_pred_univ,
        timing,
        verbose=verbose,
    )

    return results


def run_garbage(
    ds: DataSplit,
    normal: bool = False,
    sales_chase: float = 0.0,
    verbose: bool = False,
) -> SingleModelResults:
    """
    Run a garbage model that predicts random values within a range derived from the training set.

    Parameters
    ----------
    ds : DataSplit
        DataSplit object.
    normal : bool, optional
        If True, use a normal distribution; otherwise, use a uniform distribution. Defaults to False.
    sales_chase : float, optional
        Factor for simulating sales chasing (default 0.0 means no adjustment). Defaults to 0.0.
    verbose : bool, optional
        If True, print verbose output. Defaults to False.

    Returns
    -------
    SingleModelResults
        Prediction results from the garbage model.
    """

    timing = TimingData()

    timing.start("total")

    timing.start("parameter_search")
    timing.stop("parameter_search")

    timing.start("setup")
    ds = ds.encode_categoricals_with_one_hot()
    ds.split()
    timing.stop("setup")

    timing.start("train")
    min_value = ds.y_train.min()
    max_value = ds.y_train.max()
    timing.stop("train")

    garbage_model = GarbageModel(min_value, max_value, sales_chase, normal)

    return predict_garbage(ds, garbage_model, timing, verbose)


def predict_average(
    ds: DataSplit,
    average_model: AverageModel,
    timing: TimingData,
    verbose: bool = False,
) -> SingleModelResults:
    """
    Generate predictions by simply using the average (mean or median) of the training set.

    Parameters
    ----------
    ds : DataSplit
        DataSplit object.
    average_model : AverageModel
        AverageModel instance with configuration.
    timing : TimingData
        TimingData object for recording performance metrics.
    verbose : bool, optional
        If True, print verbose output. Defaults to False.

    Returns
    -------
    SingleModelResults
        Prediction results from the average model.
    """

    timing.start("predict_test")
    type = average_model.type
    sales_chase = average_model.sales_chase

    if type == "median":
        y_pred_test = np.full(len(ds.X_test), ds.y_train.median())
    else:
        y_pred_test = np.full(len(ds.X_test), ds.y_train.mean())
    timing.stop("predict_test")

    timing.start("predict_sales")
    if type == "median":
        y_pred_sales = np.full(len(ds.X_sales), ds.y_train.median())
    else:
        y_pred_sales = np.full(len(ds.X_sales), ds.y_train.mean())
    timing.stop("predict_sales")

    timing.start("predict_univ")
    if type == "median":
        y_pred_univ = np.full(len(ds.X_univ), ds.y_train.median())
    else:
        y_pred_univ = np.full(len(ds.X_univ), ds.y_train.mean())
    timing.stop("predict_univ")

    timing.stop("total")

    df = ds.df_universe
    dep_var = ds.dep_var

    if sales_chase:
        y_pred_test = ds.y_test * np.random.choice(
            [1 - sales_chase, 1 + sales_chase], len(ds.y_test)
        )
        y_pred_sales = ds.y_sales * np.random.choice(
            [1 - sales_chase, 1 + sales_chase], len(ds.y_sales)
        )
        y_pred_univ = _sales_chase_univ(df, dep_var, y_pred_univ) * np.random.choice(
            [1 - sales_chase, 1 + sales_chase], len(y_pred_univ)
        )

    model_engine = "mean"
    if type == "median":
        model_engine = "median"
    if sales_chase:
        model_engine += "*"
    model_name = ds.name

    results = SingleModelResults(
        ds,
        "prediction",
        "he_id",
        model_name,
        model_engine,
        average_model,
        y_pred_test,
        y_pred_sales,
        y_pred_univ,
        timing,
        verbose=verbose,
    )

    return results


def run_average(
    ds: DataSplit,
    average_type: str = "mean",
    sales_chase: float = 0.0,
    verbose: bool = False,
) -> SingleModelResults:
    """
    Run an average model that predicts either the mean or median of the training set for all predictions.

    Parameters
    ----------
    ds : DataSplit
        DataSplit object.
    average_type : str, optional
        "mean" or "median" indicating which statistic to use. Defaults to "mean".
    sales_chase : float, optional
        Factor for simulating sales chasing (default 0.0 means no adjustment). Defaults to 0.0.
    verbose : bool, optional
        If True, print verbose output. Defaults to False.

    Returns
    -------
    SingleModelResults
        Prediction results from the average model.
    """

    timing = TimingData()

    timing.start("total")

    timing.start("parameter_search")
    timing.stop("parameter_search")

    timing.start("setup")
    ds = ds.encode_categoricals_with_one_hot()
    ds.split()
    timing.stop("setup")

    timing.start("train")
    timing.stop("train")

    average_model = AverageModel(average_type, sales_chase)
    return predict_average(ds, average_model, timing, verbose)


def predict_naive_area(
    ds: DataSplit,
    area_model: NaiveAreaModel,
    timing: TimingData,
    verbose: bool = False,
) -> SingleModelResults:
    """
    Generate predictions using a naive per-square-foot model.

    Separately computes predictions for improved and vacant properties based on
    `bldg_area_finished_{unit}` and `land_area_{unit}`, then combines them.

    Parameters
    ----------
    ds : DataSplit
        DataSplit object containing train/test/universe splits.
    area_model : NaiveAreaModel
        NaiveAreaModel instance containing per-square-unit multipliers.
    timing : TimingData
        TimingData object for recording performance metrics.
    verbose : bool, optional
        If True, print verbose output. Defaults to False.

    Returns
    -------
    SingleModelResults
        Prediction results from the naive square-foot model.
    """

    timing.start("predict_test")

    ind_per_built_area = area_model.dep_per_built_area
    ind_per_land_area = area_model.dep_per_land_area
    sales_chase = area_model.sales_chase

    X_test = ds.X_test
    X_test_improved = X_test[X_test[f"bldg_area_finished_{ds.unit}"].gt(0)]
    X_test_vacant = X_test[X_test[f"bldg_area_finished_{ds.unit}"].eq(0)]
    X_test["prediction_impr"] = (
        X_test_improved[f"bldg_area_finished_{ds.unit}"] * ind_per_built_area
    )
    X_test["prediction_vacant"] = X_test_vacant[f"land_area_{ds.unit}"] * ind_per_land_area
    X_test["prediction"] = np.where(
        X_test[f"bldg_area_finished_{ds.unit}"].gt(0),
        X_test["prediction_impr"],
        X_test["prediction_vacant"],
    )
    y_pred_test = X_test["prediction"].to_numpy()
    X_test.drop(
        columns=["prediction_impr", "prediction_vacant", "prediction"], inplace=True
    )
    timing.stop("predict_test")

    timing.start("predict_sales")
    X_sales = ds.X_sales
    X_sales_improved = X_sales[X_sales[f"bldg_area_finished_{ds.unit}"].gt(0)]
    X_sales_vacant = X_sales[X_sales[f"bldg_area_finished_{ds.unit}"].eq(0)]
    X_sales["prediction_impr"] = (
        X_sales_improved[f"bldg_area_finished_{ds.unit}"] * ind_per_built_area
    )
    X_sales["prediction_vacant"] = X_sales_vacant[f"land_area_{ds.unit}"] * ind_per_land_area
    X_sales["prediction"] = np.where(
        X_sales[f"bldg_area_finished_{ds.unit}"].gt(0),
        X_sales["prediction_impr"],
        X_sales["prediction_vacant"],
    )
    y_pred_sales = X_sales["prediction"].to_numpy()
    X_sales.drop(
        columns=["prediction_impr", "prediction_vacant", "prediction"], inplace=True
    )
    timing.stop("predict_sales")

    timing.start("predict_univ")
    X_univ = ds.X_univ
    X_univ_improved = X_univ[X_univ[f"bldg_area_finished_{ds.unit}"].gt(0)]
    X_univ_vacant = X_univ[X_univ[f"bldg_area_finished_{ds.unit}"].eq(0)]
    X_univ["prediction_impr"] = (
        X_univ_improved[f"bldg_area_finished_{ds.unit}"] * ind_per_built_area
    )
    X_univ["prediction_vacant"] = X_univ_vacant[f"land_area_{ds.unit}"] * ind_per_land_area
    X_univ["prediction"] = np.where(
        X_univ[f"bldg_area_finished_{ds.unit}"].gt(0),
        X_univ["prediction_impr"],
        X_univ["prediction_vacant"],
    )
    y_pred_univ = X_univ["prediction"].to_numpy()
    X_univ.drop(
        columns=["prediction_impr", "prediction_vacant", "prediction"], inplace=True
    )
    timing.stop("predict_univ")

    timing.stop("total")

    df = ds.df_universe
    dep_var = ds.dep_var

    if sales_chase:
        y_pred_test = ds.y_test * np.random.choice(
            [1 - sales_chase, 1 + sales_chase], len(ds.y_test)
        )
        y_pred_sales = ds.y_sales * np.random.choice(
            [1 - sales_chase, 1 + sales_chase], len(ds.y_sales)
        )
        y_pred_univ = _sales_chase_univ(df, dep_var, y_pred_univ) * np.random.choice(
            [1 - sales_chase, 1 + sales_chase], len(y_pred_univ)
        )

    model_engine = "naive_area"
    if sales_chase:
        model_engine += "*"
    model_name = ds.name

    results = SingleModelResults(
        ds,
        "prediction",
        "he_id",
        model_name,
        model_engine,
        area_model,
        y_pred_test,
        y_pred_sales,
        y_pred_univ,
        timing,
        verbose=verbose,
    )

    return results


def run_naive_area(
    ds: DataSplit,
    sales_chase: float = 0.0,
    verbose: bool = False,
) -> SingleModelResults:
    """
    Run a naive per-square-foot model that predicts based on median $/area from the training set.

    Parameters
    ----------
    ds : DataSplit
        DataSplit object.
    sales_chase : float, optional
        Factor for simulating sales chasing (default 0.0 means no adjustment). Defaults to 0.0.
    verbose : bool, optional
        If True, print verbose output. Defaults to False.

    Returns
    -------
    SingleModelResults
        Prediction results from the naive square-foot model.
    """

    timing = TimingData()

    timing.start("total")

    timing.start("parameter_search")
    timing.stop("parameter_search")

    timing.start("setup")
    ds = ds.encode_categoricals_with_one_hot()
    ds.split()
    timing.stop("setup")

    timing.start("train")

    X_train = ds.X_train
    # filter out vacant land where bldg_area_finished_{unit} is zero:
    X_train_improved = X_train[X_train[f"bldg_area_finished_{ds.unit}"].gt(0)]
    X_train_vacant = X_train[X_train[f"bldg_area_finished_{ds.unit}"].eq(0)]

    ind_per_built_area = (
        ds.y_train / X_train_improved[f"bldg_area_finished_{ds.unit}"]
    ).median()
    ind_per_land_area = (ds.y_train / X_train_vacant[f"land_area_{ds.unit}"]).median()
    if pd.isna(ind_per_built_area):
        ind_per_built_area = 0
    if pd.isna(ind_per_land_area):
        ind_per_land_area = 0

    if verbose:
        print("Tuning Naive Area: searching for optimal parameters...")
        print(f"--> optimal improved $/finished {ds.unit} = {ind_per_built_area:0.2f}")
        print(f"--> optimal vacant   $/land     {ds.unit} = {ind_per_land_area:0.2f}")

    timing.stop("train")

    area_model = NaiveAreaModel(ind_per_built_area, ind_per_land_area, sales_chase)

    return predict_naive_area(ds, area_model, timing, verbose)


def predict_local_area(
    ds: DataSplit,
    area_model: LocalAreaModel,
    timing: TimingData,
    verbose: bool = False,
) -> SingleModelResults:
    """
    Generate predictions using a local per-square-foot model that uses location-specific values.

    This function merges location-specific per-square-foot values computed for different
    location fields with the test set, then computes predictions separately for improved
    and vacant properties and combines them.

    Parameters
    ----------
    ds : DataSplit
        DataSplit object containing train/test/universe splits.
    area_model : LocalAreaModel
        LocalAreaModel instance containing location-specific multipliers.
    timing : TimingData
        TimingData object for recording performance metrics.
    verbose : bool, optional
        If True, print verbose output. Defaults to False.

    Returns
    -------
    SingleModelResults
        Prediction results from the local per-square-foot model.
    """

    timing.start("predict_test")

    loc_map = area_model.loc_map
    location_fields = area_model.location_fields
    overall_per_impr_area = area_model.overall_per_impr_area
    overall_per_land_area = area_model.overall_per_land_area
    sales_chase = area_model.sales_chase

    # intent is to create a primary-keyed dataframe that we can fill with the appropriate local $/area value
    # we will merge this in to the main dataframes, then mult. local size by local $/area value to predict
    df_land = ds.df_universe[["key"] + location_fields].copy()
    df_impr = ds.df_universe[["key"] + location_fields].copy()

    # start with zero
    df_land[f"per_land_{ds.unit}"] = 0.0  # Initialize as float
    df_impr[f"per_impr_{ds.unit}"] = 0.0  # Initialize as float

    # go from most specific to the least specific location (first to last)
    for location_field in location_fields:

        df_area_impr, df_area_land = loc_map[location_field]
        count_zero_impr = df_impr[f"per_impr_{ds.unit}"].eq(0).sum()
        count_zero_land = df_land[f"per_land_{ds.unit}"].eq(0).sum()

        df_impr = df_impr.merge(
            df_area_impr[[location_field, f"{location_field}_per_impr_{ds.unit}"]],
            on=location_field,
            how="left",
        )
        df_land = df_land.merge(
            df_area_land[[location_field, f"{location_field}_per_land_{ds.unit}"]],
            on=location_field,
            how="left",
        )

        df_impr.loc[df_impr[f"per_impr_{ds.unit}"].eq(0), f"per_impr_{ds.unit}"] = df_impr[
            f"{location_field}_per_impr_{ds.unit}"
        ]
        df_land.loc[df_land[f"per_land_{ds.unit}"].eq(0), f"per_land_{ds.unit}"] = df_land[
            f"{location_field}_per_land_{ds.unit}"
        ]

        after_count_zero_impr = df_impr[f"per_impr_{ds.unit}"].eq(0).sum()
        after_count_zero_land = df_land[f"per_land_{ds.unit}"].eq(0).sum()
        
        if verbose:
            print(
                f"Painting local area values for {location_field}, {len(df_area_impr[location_field].unique())} location values..."
            )
            delta_impr = count_zero_impr - after_count_zero_impr
            delta_land = count_zero_land - after_count_zero_land
            print(
                f"--> painted {delta_impr} impr values, {after_count_zero_impr} remaining zeroes"
            )
            print(
                f"--> painted {delta_land} land values, {after_count_zero_land} remaining zeroes"
            )

        # do_debug = True
        #
        # if do_debug:
        #   path = "main"
        #   if ds.vacant_only:
        #     path = "vacant"
        #
        #   out_path = f"out/models/{ds.model_group}/{path}/local_area"
        #   df_area_land.to_csv(f"{out_path}/debug_local_area_{len(location_fields)}_{location_field}_area_land.csv", index=False)
        #   df_land.to_csv(f"{out_path}debug_local_area_{len(location_fields)}_{location_field}_land.csv", index=False)
        #   df_area_impr.to_csv(f"{out_path}/debug_local_area_{len(location_fields)}_{location_field}_area_impr.csv", index=False)
        #   df_impr.to_csv(f"{out_path}/debug_local_area_{len(location_fields)}_{location_field}_impr.csv", index=False)

    # any remaining zeroes get filled with the locality-wide median value
    df_impr.loc[df_impr[f"per_impr_{ds.unit}"].eq(0), f"per_impr_{ds.unit}"] = overall_per_impr_area
    df_land.loc[df_land[f"per_land_{ds.unit}"].eq(0), f"per_land_{ds.unit}"] = overall_per_land_area

    X_test = ds.X_test

    df_impr = df_impr[["key", f"per_impr_{ds.unit}"]]
    df_land = df_land[["key", f"per_land_{ds.unit}"]]

    # merge the df_area_land/impr values into the X_test dataframe:
    X_test["key_sale"] = ds.df_test["key_sale"]
    X_test["key"] = ds.df_test["key"]
    X_test = X_test.merge(df_land, on="key", how="left")
    X_test = X_test.merge(df_impr, on="key", how="left")
    X_test.loc[
        X_test[f"per_impr_{ds.unit}"].isna() | X_test[f"per_impr_{ds.unit}"].eq(0), f"per_impr_{ds.unit}"
    ] = overall_per_impr_area
    X_test.loc[
        X_test[f"per_land_{ds.unit}"].isna() | X_test[f"per_land_{ds.unit}"].eq(0), f"per_land_{ds.unit}"
    ] = overall_per_land_area
    X_test = X_test.drop(columns=["key_sale", "key"])

    X_test["prediction_impr"] = (
        X_test[f"bldg_area_finished_{ds.unit}"] * X_test[f"per_impr_{ds.unit}"]
    )
    X_test["prediction_land"] = X_test[f"land_area_{ds.unit}"] * X_test[f"per_land_{ds.unit}"]

    if ds.vacant_only:
        X_test["prediction"] = X_test["prediction_land"]
    else:
        X_test["prediction"] = np.where(
            X_test[f"bldg_area_finished_{ds.unit}"].gt(0),
            X_test["prediction_impr"],
            X_test["prediction_land"],
        )

    y_pred_test = X_test["prediction"].to_numpy()
    # TODO: later, don't drop these columns, use them to predict land value everywhere
    X_test.drop(
        columns=[
            "prediction_impr",
            "prediction_land",
            "prediction",
            f"per_impr_{ds.unit}",
            f"per_land_{ds.unit}",
        ],
        inplace=True,
    )
    timing.stop("predict_test")

    timing.start("predict_sales")
    X_sales = ds.X_sales

    # merge the df_area_land/impr values into the X_sales dataframe:
    X_sales["key_sale"] = ds.df_sales["key_sale"]
    X_sales["key"] = ds.df_sales["key"]
    X_sales = X_sales.merge(df_land, on="key", how="left")
    X_sales = X_sales.merge(df_impr, on="key", how="left")
    X_sales.loc[
        X_sales[f"per_impr_{ds.unit}"].isna() | X_sales[f"per_impr_{ds.unit}"].eq(0),
        f"per_impr_{ds.unit}",
    ] = overall_per_impr_area
    X_sales.loc[
        X_sales[f"per_land_{ds.unit}"].isna() | X_sales[f"per_land_{ds.unit}"].eq(0),
        f"per_land_{ds.unit}",
    ] = overall_per_land_area
    X_sales = X_sales.drop(columns=["key_sale", "key"])

    X_sales["prediction_impr"] = (
        X_sales[f"bldg_area_finished_{ds.unit}"] * X_sales[f"per_impr_{ds.unit}"]
    )
    X_sales["prediction_land"] = X_sales[f"land_area_{ds.unit}"] * X_sales[f"per_land_{ds.unit}"]

    if ds.vacant_only:
        X_sales["prediction"] = X_sales["prediction_land"]
    else:
        X_sales["prediction"] = np.where(
            X_sales[f"bldg_area_finished_{ds.unit}"].gt(0),
            X_sales["prediction_impr"],
            X_sales["prediction_land"],
        )

    y_pred_sales = X_sales["prediction"].to_numpy()
    X_sales.drop(
        columns=[
            "prediction_impr",
            "prediction_land",
            "prediction",
            f"per_impr_{ds.unit}",
            f"per_land_{ds.unit}",
        ],
        inplace=True,
    )
    timing.stop("predict_sales")

    timing.start("predict_univ")
    X_univ = ds.X_univ

    # merge the df_area_land/impr values into the X_univ dataframe:
    X_univ["key"] = ds.df_universe["key"]
    X_univ = X_univ.merge(df_land, on="key", how="left")
    X_univ = X_univ.merge(df_impr, on="key", how="left")
    X_univ.loc[
        X_univ[f"per_impr_{ds.unit}"].isna() | X_univ[f"per_impr_{ds.unit}"].eq(0), f"per_impr_{ds.unit}"
    ] = overall_per_impr_area
    X_univ.loc[
        X_univ[f"per_land_{ds.unit}"].isna() | X_univ[f"per_land_{ds.unit}"].eq(0), f"per_land_{ds.unit}"
    ] = overall_per_land_area
    X_univ["prediction_impr"] = (
        X_univ[f"bldg_area_finished_{ds.unit}"] * X_univ[f"per_impr_{ds.unit}"]
    )
    X_univ["prediction_land"] = X_univ[f"land_area_{ds.unit}"] * X_univ[f"per_land_{ds.unit}"]
    X_univ = X_univ.drop(columns=["key"])

    X_univ.loc[
        X_univ["prediction_impr"].isna() | X_univ["prediction_impr"].eq(0),
        f"per_impr_{ds.unit}",
    ] = overall_per_impr_area
    X_univ.loc[
        X_univ["prediction_land"].isna() | X_univ["prediction_land"].eq(0),
        f"per_land_{ds.unit}",
    ] = overall_per_land_area
    X_univ["prediction_impr"] = (
        X_univ[f"bldg_area_finished_{ds.unit}"] * X_univ[f"per_impr_{ds.unit}"]
    )
    X_univ["prediction_land"] = X_univ[f"land_area_{ds.unit}"] * X_univ[f"per_land_{ds.unit}"]

    if ds.vacant_only:
        X_univ["prediction"] = X_univ["prediction_land"]
    else:
        X_univ["prediction"] = np.where(
            X_univ[f"bldg_area_finished_{ds.unit}"].gt(0),
            X_univ["prediction_impr"],
            X_univ["prediction_land"],
        )
    y_pred_univ = X_univ["prediction"].to_numpy()
    X_univ.drop(
        columns=[
            "prediction_impr",
            "prediction_land",
            "prediction",
            f"per_impr_{ds.unit}",
            f"per_land_{ds.unit}",
        ],
        inplace=True,
    )
    timing.stop("predict_univ")

    timing.stop("total")

    df = ds.df_universe
    dep_var = ds.dep_var

    if sales_chase:
        y_pred_test = ds.y_test * np.random.choice(
            [1 - sales_chase, 1 + sales_chase], len(ds.y_test)
        )
        y_pred_sales = ds.y_sales * np.random.choice(
            [1 - sales_chase, 1 + sales_chase], len(ds.y_sales)
        )
        y_pred_univ = _sales_chase_univ(df, dep_var, y_pred_univ) * np.random.choice(
            [1 - sales_chase, 1 + sales_chase], len(y_pred_univ)
        )

    model_engine = "local_area"
    if sales_chase:
        model_engine += "*"
    model_name = ds.name
    
    results = SingleModelResults(
        ds,
        "prediction",
        "he_id",
        model_name,
        model_engine,
        area_model,
        y_pred_test,
        y_pred_sales,
        y_pred_univ,
        timing,
    )

    return results


def run_local_area(
    ds: DataSplit,
    location_fields: list[str],
    sales_chase: float = 0.0,
    verbose: bool = False,
):
    """
    Run a local per-square-unit-area model that predicts values based on location-specific median $/unit.

    Parameters
    ----------
    ds : DataSplit
        DataSplit object containing train/test/universe splits.
    location_fields : list[str]
        List of location field names to use.
    sales_chase : float, optional
        Factor for simulating sales chasing (default 0.0 means no adjustment). Defaults to 0.0.
    verbose : bool, optional
        If True, print verbose output. Defaults to False.

    Returns
    -------
    SingleModelResults
        Prediction results from the local per-square-unit-area model.
    """
    area_model, timing = _run_local_area(ds, location_fields, sales_chase, verbose)
    return predict_local_area(ds, area_model, timing, verbose)


def _run_local_area(
    ds: DataSplit,
    location_fields: list[str],
    sales_chase: float = 0.0,
    verbose: bool = False,
) -> (LocalAreaModel, TimingData):
    timing = TimingData()

    timing.start("total")

    timing.start("parameter_search")
    timing.stop("parameter_search")

    timing.start("setup")
    ds.split()
    timing.stop("setup")

    timing.start("train")

    X_train = ds.X_train

    # filter out vacant land where bldg_area_finished_{ds.unit} is zero:
    X_train_improved = X_train[X_train[f"bldg_area_finished_{ds.unit}"].gt(0)]

    # filter out improved land where bldg_area_finished_{ds.unit} is > zero:
    X_train_vacant = X_train[X_train[f"bldg_area_finished_{ds.unit}"].eq(0)]

    # our aim is to construct a dataframe which will contain the local $/area values for each individual location value,
    # for multiple location fields. We will then use this to calculate final values for every permutation, and merge
    # that onto our main dataframe to assign $/area values from which to generate our final predictions

    loc_map = {}

    for location_field in location_fields:

        data_area_land = {}
        data_area_impr = {}

        if location_field not in ds.df_train:
            print(f"Location field {location_field} not found in dataset")
            continue

        data_area_land[location_field] = []
        data_area_land[f"{location_field}_per_land_{ds.unit}"] = []

        data_area_impr[location_field] = []
        data_area_impr[f"{location_field}_per_impr_{ds.unit}"] = []

        # for every specific location, calculate the local median $/area for improved & vacant property
        for loc in ds.df_train[location_field].unique():
            y_train_loc = ds.y_train[ds.df_train[location_field].eq(loc)]
            X_train_loc = ds.X_train[ds.df_train[location_field].eq(loc)]

            X_train_loc_improved = X_train_loc[
                X_train_loc[f"bldg_area_finished_{ds.unit}"].gt(0)
            ]
            X_train_loc_vacant = X_train_loc[
                X_train_loc[f"bldg_area_finished_{ds.unit}"].eq(0)
            ]

            if len(X_train_loc_improved) > 0:
                y_train_loc_improved = y_train_loc[
                    X_train_loc[f"bldg_area_finished_{ds.unit}"].gt(0)
                ]
                local_per_impr_area = (
                    y_train_loc_improved
                    / X_train_loc_improved[f"bldg_area_finished_{ds.unit}"]
                ).median()
            else:
                local_per_impr_area = 0.0

            if len(X_train_loc_vacant) > 0:
                y_train_loc_vacant = y_train_loc[
                    X_train_loc[f"bldg_area_finished_{ds.unit}"].eq(0)
                ]
                local_per_land_area = (
                    y_train_loc_vacant / X_train_loc_vacant[f"land_area_{ds.unit}"]
                ).median()
            else:
                local_per_land_area = 0.0

            # some values will be null so replace them with zeros
            if pd.isna(local_per_impr_area):
                local_per_impr_area = 0.0
            if pd.isna(local_per_land_area):
                local_per_land_area = 0.0

            data_area_impr[location_field].append(loc)
            data_area_land[location_field].append(loc)

            data_area_impr[f"{location_field}_per_impr_{ds.unit}"].append(
                local_per_impr_area
            )
            data_area_land[f"{location_field}_per_land_{ds.unit}"].append(
                local_per_land_area
            )

        # create dataframes from the calculated values
        df_area_impr = pd.DataFrame(data=data_area_impr)
        df_area_land = pd.DataFrame(data=data_area_land)

        loc_map[location_field] = (df_area_impr, df_area_land)

    # calculate the median overall values
    overall_per_impr_area = (
        ds.y_train / X_train_improved[f"bldg_area_finished_{ds.unit}"]
    ).median()
    overall_per_land_area = (ds.y_train / X_train_vacant[f"land_area_{ds.unit}"]).median()

    timing.stop("train")
    if verbose:
        print(f"Tuning Local {ds.unit}: searching for optimal parameters...")
        print(
            f"--> optimal improved $/finished {ds.unit} (overall) = {overall_per_impr_area:0.2f}"
        )
        print(
            f"--> optimal vacant   $/land     {ds.unit} (overall) = {overall_per_land_area:0.2f}"
        )

    return (
        LocalAreaModel(
            loc_map,
            location_fields,
            overall_per_impr_area,
            overall_per_land_area,
            sales_chase,
        ),
        timing,
    )


def _sales_chase_univ(
    df_in: pd.DataFrame, dep_var: str, y_pred_univ: np.ndarray
) -> np.ndarray:
    """
    Simulate sales chasing behavior for universe predictions.

    This function adjusts predictions so that, for each record, if the observed
    value (in `df_in[dep_var]`) is greater than zero, the prediction is replaced
    by the observed value. Intended for studying undesirable “sales chasing” behavior.

    **SHOULD NOT BE USED IN ACTUAL PRODUCTION FOR PREDICTIONS FOR OBVIOUS REASONS.**

    Parameters
    ----------
    df_in : pandas.DataFrame
        Input DataFrame containing the observed values.
    dep_var : str
        Name of the dependent variable column in `df_in`.
    y_pred_univ : numpy.ndarray
        Array of predictions for the universe.

    Returns
    -------
    numpy.ndarray
        Adjusted predictions as a NumPy array.
    """

    df_univ = df_in[[dep_var]].copy()
    df_univ["prediction"] = y_pred_univ.copy()
    df_univ.loc[df_univ[dep_var].gt(0), "prediction"] = df_univ[dep_var]
    return df_univ["prediction"].to_numpy()


def _gwr_predict(model, points, P, exog_scale=None, exog_resid=None, fit_params=None):
    """Standalone function for GWR predictions for multiple samples."""
    if fit_params is None:
        fit_params = {}

    # Use model's fit method to get training scale and residuals if not provided
    if (exog_scale is None) and (exog_resid is None):
        train_gwr = model.fit(**fit_params)
        exog_scale = train_gwr.scale
        exog_resid = train_gwr.resid_response
    elif (exog_scale is not None) and (exog_resid is not None):
        pass  # Use provided scale and residuals
    else:
        raise ValueError(
            "exog_scale and exog_resid must both either be None or specified."
        )

    # Add intercept column to P if the model includes a constant
    if model.constant:
        P = np.hstack([np.ones((len(P), 1)), P])

    # Perform predictions for all points
    results = Parallel(n_jobs=model.n_jobs)(
        delayed(_local_gwr_predict_external)(model, point, predictors)
        for point, predictors in zip(points, P)
    )

    # Extract results
    params = np.array([res[0] for res in results])
    y_pred = np.array([res[1] for res in results])

    return {"params": params, "y_pred": y_pred}


def _local_gwr_predict_external(model, point, predictors):
    """Helper function for GWR prediction on a single point."""
    point = np.asarray(point).reshape(1, -1)
    predictors = np.asarray(predictors)
    weights = Kernel(
        0,
        model.coords,
        model.bw,
        fixed=model.fixed,
        function=model.kernel,
        spherical=model.spherical,
        points=point,  # Here we pass our prediction point
    ).kernel.reshape(-1, 1)

    # Compute local regression betas
    betas, _ = _compute_betas_gwr(model.y, model.X, weights)

    # Predict response
    y_pred = np.dot(predictors, betas)[0]
    return betas.reshape(-1), y_pred


def _run_gwr_prediction(
    coords,
    coords_train,
    X,
    X_train,
    gwr_bw,
    y_train,
    intercept: bool = True,
):
    """Run GWR predictions for a set of points."""
    gwr = GWR(coords_train, y_train, X_train, gwr_bw, constant=intercept)
    gwr_results = _gwr_predict(gwr, coords, X)
    return gwr_results


def _get_params(
    name: str,
    slug: str,
    ds: DataSplit,
    tune_func,
    outpath: str,
    save_params: bool,
    use_saved_params: bool,
    verbose: bool,
    **kwargs,
):
    """Obtain model parameters by tuning, with option to save or load saved parameters.

    When ``save_params`` is true the Optuna study is journal-backed so an interrupted
    tuning run resumes from the trials already on disk. The journal lives next to the
    final ``{slug}_params.json`` as ``{slug}_study_{fingerprint}.journal`` and is deleted
    once the final parameters are written, so a leftover journal means "interrupted" and
    is the resume trigger. The fingerprint scopes the journal to the current search
    context (feature set / row count / trial budget); a stale journal from a different
    context is discarded rather than resumed. Tuning stays fully in-memory (historical
    behavior) when ``save_params`` is false.
    """
    if verbose:
        print(f"Tuning {name}: searching for optimal parameters...")

    # Fingerprint the search context (feature set + row count + trial budget + seed + search-space
    # version). Used both to scope the resume journal AND to guard the saved params.json: a changed
    # ind_vars list, sales window, trial budget, or tuner search space yields a different fingerprint,
    # so stale params are re-tuned instead of silently reused. (params.json embeds this under the
    # reserved "__fingerprint" key; files without it — saved before this guard — are treated as stale.)
    # Nested-CV mode (cv_folds > 1) makes the inner hyperparameter CV cheaper and
    # parcel-grouped. In legacy single-split mode cv_inner stays None → the tuners keep their
    # historical shuffled 5-fold inner CV, and the fingerprint below is byte-identical to before.
    _settings = getattr(ds, "settings", None) or {}
    _instr = _settings.get("modeling", {}).get("instructions", {})
    cv_inner = None
    if int(_instr.get("cv_folds", 5)) > 1:
        cv_inner = _resolve_cv_inner(_instr.get("cv_inner", "auto"), len(ds.X_train))

    # Per-row parcel keys (aligned to X_train) for grouped inner splits; None if unavailable
    # (safe — grouping only affects inner HP-selection quality, not the outer holdout).
    groups = None
    if cv_inner is not None:
        try:
            df_train = getattr(ds, "df_train", None)
            if df_train is not None and "key" in df_train.columns and len(df_train) == len(ds.X_train):
                groups = df_train.loc[ds.X_train.index, "key"].astype(str).values
        except Exception:
            groups = None

    from openavmkit.tuning import _MODEL_SPACE_VERSION

    extras = [f"cvi={cv_inner}"] if cv_inner is not None else []
    if name in _MODEL_SPACE_VERSION:
        # This model's own search space changed: only its saved params and journals are stale.
        extras.append(f"space_{name}=v{_MODEL_SPACE_VERSION[name]}")
    if kwargs.get("one_hot_max_size"):
        # CatBoost's categories one-hot: params tuned with its own encoding aren't reused, nor these with it.
        extras.append(f"catboost_one_hot={kwargs['one_hot_max_size']}")
    fp = _study_fingerprint(
        ds.X_train.columns,
        len(ds.X_train),
        kwargs.get("n_trials", 50),
        seed=kwargs.get("random_state"),
        extra=("||".join(extras) if extras else None),
    )
    params_path = f"{outpath}/{slug}_params.json"

    params = None
    if use_saved_params and os.path.exists(params_path):
        saved = json.loads(read_text(params_path))
        saved_fp = saved.pop("__fingerprint", None) if isinstance(saved, dict) else None
        if saved_fp == fp or saved_fp == _CV_AGGREGATE_FINGERPRINT:
            params = saved  # "__fingerprint" already popped, so the model never sees it
            if verbose:
                which = "CV-aggregated" if saved_fp == _CV_AGGREGATE_FINGERPRINT else "saved"
                print(f"--> using {which} parameters")
        else:
            print(
                f"--> {name}: saved params at {params_path} are stale "
                f"(fingerprint {saved_fp} != {fp}: features / rows / trials / search space changed); re-tuning."
            )
    if params is None:
        cat_vars = [c for c in (ds.categorical_vars or []) if c in ds.X_train.columns]

        # Resumable (crash-safe) tuning is only enabled when we intend to persist the
        # final params; otherwise tuning is ephemeral and needs no journal.
        storage_path = study_name = None
        if save_params:
            os.makedirs(outpath, exist_ok=True)
            storage_path = f"{outpath}/{slug}_study_{fp}.journal"
            study_name = slug
            _discard_stale_studies(outpath, slug, keep=fp, verbose=verbose)

        params = tune_func(
            ds.X_train,
            ds.y_train,
            verbose=verbose,
            cat_vars=cat_vars,
            storage_path=storage_path,
            study_name=study_name,
            groups=groups,
            cv_inner=cv_inner,
            **kwargs,
        )
        if save_params:
            # Persist params with the fingerprint embedded; keep the returned dict clean.
            json.dump({**params, "__fingerprint": fp}, open(params_path, "w", encoding="utf-8"))
            # Final params written → the resume journal is no longer needed.
            _cleanup_study_files(storage_path)
    return params


def plot_value_surface(
    title: str,
    values: np.ndarray,
    gdf: gpd.GeoDataFrame,
    cmap: str = None,
    norm: str = None,
) -> None:
    """
    Plot a value surface over spatial data.

    Creates a plot of the given values on the geometries in the provided GeoDataFrame
    using a color map and normalization.

    Parameters
    ----------
    title : str
        Plot title.
    values : numpy.ndarray
        Array of values to plot.
    gdf : geopandas.GeoDataFrame
        GeoDataFrame containing geometries.
    cmap : str, optional
        Colormap to use (default is "coolwarm" if None).
    norm : str, optional
        Normalization method: "two_slope", "log", or None.
    """

    # TODO: Why is this in modeling and not somewhere related to plotting?

    plt.clf()
    plt.figure(figsize=(12, 8))

    plt.title(title)
    vmin = np.quantile(values, 0.05)
    vmax = np.quantile(values, 0.95)

    if norm == "two_slope":
        vmin = min(0, vmin)
        vcenter = max(0, vmin)
        vmax = max(0, vmax)

        if vmax > abs(vmin):
            vmin = -vmax
        if abs(vmin) > vmax:
            vmax = abs(vmin)
        # Define normalization to center zero on white
        norm = TwoSlopeNorm(vmin=vmin, vcenter=vcenter, vmax=vmax)
    elif norm == "log":
        # Define normalization to start at zero, center on the median value and cap at 95th percentile
        norm = LogNorm(vmin=vmin, vmax=vmax)
    else:
        # Define normalization to start at zero, center on the median value and cap at 95th percentile
        vmin = min(0, vmin)
        vmax = max(0, vmax)
        # one slope
        norm = Normalize(vmin=vmin, vmax=vmax)

    if cmap is None:
        cmap = "coolwarm"

    gdf_slice = gdf[["geometry"]].copy()
    gdf_slice["values"] = values

    # plot the contributions as polygons using the same color map and vmin/vmax:
    ax = gdf_slice.plot(column="values", cmap=cmap, norm=norm, ax=plt.gca())
    mappable = ax.collections[0]

    cbar = plt.colorbar(mappable, ax=ax)
    cbar.ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: fancy_format(x)))
    cbar.set_label("Value ($)", fontsize=12)
    plt.show()


def simple_mra(df: pd.DataFrame, ind_vars: list[str], dep_var: str):
    """Run a simple multiple regression on the provided data, using multiple predictors

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to run the regression on

    ind_vars : list[str]
        List of independent variables (predictors)

    dep_var : str
        Dependent variable (what you are trying to predict)

    Returns
    -------
    dict
        Dictionary containing the following values:

          - "coefs" (dictionary of coefficients keyed by the variable name)
          - "intercept"
          - "r2"
          - "adj_r2"
          - "pval"
          - "mse"
          - "rmse"
          - "std_err"
    """
    y = df[dep_var].copy()
    X = df[ind_vars].copy()
    X = sm.add_constant(X, has_constant='add')
    X = X.astype(np.float64)
    model = sm.OLS(y, X).fit()

    return {
        "coefs": {ind_var: model.params[ind_var] for ind_var in ind_vars},
        "intercept": model.params["const"],
        "r2": model.rsquared,
        "adj_r2": model.rsquared_adj,
        "pval": model.pvalues[ind_vars],
        "mse": model.mse_resid,
        "rmse": np.sqrt(model.mse_resid),
        "std_err": model.bse[ind_vars],
    }


def simple_ols(df: pd.DataFrame, ind_var: str, dep_var: str, intercept: bool = True):
    """Run a simple ordinary-least-squares regression on the provided data, using a single predictor

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to run the regression on

    ind_var : str
        Independent variable (predictor)

    dep_var : str
        Dependent variable (what you are trying to predict)

    Returns
    -------
    dict
        Dictionary containing the following values:

          - "slope"
          - "intercept"
          - "r2"
          - "adj_r2"
          - "pval"
          - "mse"
          - "rmse"
          - "std_err"

    """

    y = df[dep_var].copy()
    X = df[ind_var].copy()
    if intercept:
        X = sm.add_constant(X, has_constant='add')
    X = X.astype(np.float64)
    model = sm.OLS(y, X).fit()

    return {
        "slope": model.params[ind_var],
        "intercept": model.params.get("const", 0.0),
        "r2": model.rsquared,
        "adj_r2": model.rsquared_adj,
        "pval": model.pvalues[ind_var],
        "mse": model.mse_resid,
        "rmse": np.sqrt(model.mse_resid),
        "std_err": model.bse[ind_var],
    }


def _greedy_nn_limited(
    lat: float, lon: float, start_idx: int = 0, k: int = 16
) -> np.ndarray:
    """Greedy nearest-neighbor on flat coords with limited-k search.

    - Projects lat/lon to (x,y) in meters via equirectangular.
    - At each step, queries up to k nearest; if all are visited, tries more,
      but never requests more than n-1, and if still stuck picks the first
      unvisited.

    Parameters
    ----------
    lat : float
        Latitude
    lon : float
        Longitude
    start_idx : int
        Starting index (defaults to 0)
    k : int
        How many neighbors (defaults to 16)

    Returns
    -------
    np.ndarray
        Ordered list of indices corresponding to neighbors

    """
    lat = np.asarray(lat)
    lon = np.asarray(lon)
    n = len(lat)

    # 1) project to x,y in meters
    mean_lat = np.deg2rad(lat.mean())
    m_per_deg = 111_320.0
    xs = (lon - lon.mean()) * m_per_deg * np.cos(mean_lat)
    ys = (lat - lat.mean()) * m_per_deg
    pts = np.vstack((xs, ys)).T

    # 2) build tree once
    tree = cKDTree(pts)

    visited = np.zeros(n, bool)
    order = np.empty(n, int)
    current = start_idx

    for i in range(n):
        order[i] = current
        visited[current] = True

        # if this was the last point, break
        if i == n - 1:
            break

        kk = k
        next_pt = None
        while True:
            # never ask for more than n-1 neighbors (excluding self)
            kk = min(kk, n - 1)
            dists, idxs = tree.query(pts[current], kk + 1)  # +1 to skip self
            # scan for the first unvisited
            for cand in idxs[1:]:  # skip idxs[0] == current
                if cand < n and not visited[cand]:
                    next_pt = cand
                    break
            if next_pt is not None:
                break
            if kk >= n - 1:
                # all other points must be visited? or we're at the very end.
                # fallback: pick the first unvisited by simple search.
                unvis = np.nonzero(~visited)[0]
                next_pt = unvis[0]
                break
            # otherwise, try a bigger neighborhood
            kk *= 2

        current = next_pt

    return order


def _choose_m(n_obs: int) -> int:
    if n_obs < 3_000:
        return 1
    elif n_obs < 30_000:
        return 2
    elif n_obs < 300_000:
        return 3
    else:
        return 4


def _yatchew_estimate(m, y, Z, Xs, robust=True):
    if Z.ndim == 1:
        Z = Z.reshape(-1, 1)
    if Xs.shape[1] != 2:
        raise ValueError("smooth_vars must have exactly two columns (lat, lon)")

    lat, lon = Xs.T
    order = _greedy_nn_limited(lat, lon, k=16)
    y, Z = y[order], Z[order]

    for _ in range(m):
        y = y[m:] - y[:-m]
        Z = Z[m:] - Z[:-m]

    res = sm.OLS(y, Z).fit()
    return res.get_robustcov_results("HC1") if robust else res


def _kolbe_et_al_transform(
    df_in: pd.DataFrame,
    sale_field: str,
    bldg_fields: list[str],
    units: str = "ft",
    log: bool = True,
    drop_zeros: bool = True,  # ← new flag
):
    df = df_in.copy()  # keep original untouched

    # -- 1. Normalize by size units ----------------------------------------------------
    if units == "ft":
        df["SIZE"] = df["land_area_sqft"]
    else:
        df["SIZE"] = df["land_area_m2"]

    # -- 2. Raw ratios ------------------------------------------------------
    if sale_field in df:
        df["_price_per_SIZE"] = df[sale_field] / df["SIZE"]

    for col in bldg_fields:
        df[f"_{col}_per_SIZE"] = df[col] / df["SIZE"]

    # -- 3. Optionally drop rows that would break the log -------------------
    if log and drop_zeros:
        if sale_field in df:
            keep = df["_price_per_SIZE"] > 0
        else:
            keep = pd.Series(True, index=df.index)
        for col in bldg_fields:
            keep &= df[f"_{col}_per_SIZE"] > 0
        df = df.loc[keep].reset_index(drop=True)

    # -- 4. Build y and Z ---------------------------------------------------
    if log:
        if sale_field in df:
            y = np.log(df["_price_per_SIZE"].to_numpy(float))
        else:
            y = np.zeros(df.shape[0])
        Z = np.log(df[[f"_{c}_per_SIZE" for c in bldg_fields]].to_numpy(float))
    else:
        if sale_field in df:
            y = df["_price_per_SIZE"].to_numpy(float)
        else:
            y = np.zeros(df.shape[0])
        Z = df[[f"_{c}_per_SIZE" for c in bldg_fields]].to_numpy(float)

    # drop the helper columns
    df.drop(columns=[c for c in df.columns if c.startswith("_")], inplace=True)

    return y, Z, df


def _kolbe_yatchew(
    df_train_in: pd.DataFrame,
    df_test_in: pd.DataFrame,
    df_univ_in: pd.DataFrame,
    bldg_fields: list[str],
    settings: dict,
    units: str = "ft",
    log: bool = False,
    robust: bool = True,
    verbose: bool = False,
):
    sale_field = get_sale_field(settings)

    df = df_train_in.copy()
    df_univ = df_univ_in.copy()

    # 1. Transform variables according to Kolbe, et al.
    y, Z, df = _kolbe_et_al_transform(
        df, sale_field, bldg_fields, units=units, log=log
    )
    y_test, Z_test, df_test = _kolbe_et_al_transform(
        df_test_in, sale_field, bldg_fields, units=units, log=log
    )
    y_univ, Z_univ, df_univ = _kolbe_et_al_transform(
        df_univ, sale_field, bldg_fields, units=units, log=log
    )

    # 2. Run Yatchew
    m = _choose_m(len(df))
    Xs = df[["latitude", "longitude"]].to_numpy(float)

    res = _yatchew_estimate(m, y, Z, Xs, robust=robust)

    def kys_predict_impr(_df, _Z, _res, _log: bool):
        # ------- 1. improvement prediction (β̂′Z) ------------------------------
        _df["impr_pred"] = _Z @ _res.params
        if _log:
            _df["impr_value_per_SIZE"] = np.exp(_df["impr_pred"])
        else:
            _df["impr_value_per_SIZE"] = _df["impr_pred"]
        _df["impr_value"] = _df["impr_value_per_SIZE"] * _df["SIZE"]
        return _df

    def kys_predict_land(_df, _y, _Z, _res, _log: bool):
        # ------- 2. land residual ----------------------------------------
        _df["land_resid"] = _y - (_Z @ _res.params)

        # ------- 3. Improvement + land in $/SU -------------------------------
        if _log:
            _df["land_value_per_SIZE"] = np.exp(_df["land_resid"])
        else:
            _df["land_value_per_SIZE"] = _df["land_resid"]

        # ------- 4. Dollar values per parcel ---------------------------------
        _df["land_value"] = _df["land_value_per_SIZE"] * _df["SIZE"]
        return _df

    def kys_predict_market_value(_df, _log: bool):
        # ------- 5. Total market value ---------------------------------------
        if _log:
            _df["market_value_per_SIZE"] = np.exp(_df["impr_pred"] + _df["land_resid"])
        else:
            _df["market_value_per_SIZE"] = _df["impr_pred"] + _df["land_resid"]

        _df["market_value"] = _df["market_value_per_SIZE"] * _df["SIZE"]

        # Optional: sanity check (should be ~0 except for FP round-off)
        _df["market_value_check"] = _df["market_value"] - (
            _df["impr_value"] + _df["land_value"]
        )

        return _df

    # 3.  Add structure and location components ------------------------------
    df = kys_predict_impr(df, Z, res, log)
    df = kys_predict_land(df, y, Z, res, log)
    df = kys_predict_market_value(df, log)

    mse, r2, adj_r2 = calc_mse_r2_adj_r2(
        df["market_value"].to_numpy(), df[sale_field].to_numpy(), len(bldg_fields)
    )
    slope, _ = np.polyfit(df["market_value"], df[sale_field], 1)

    # plot "market_value" vs. sale_field:
    plot_scatterplot(
        df,
        "market_value",
        sale_field,
        title="Kolbe Yatchew",
        xlabel="Predicted Value ($)",
        ylabel="Observed Value ($)",
        best_fit_line=True,
        perfect_fit_line=True,
    )

    if verbose:
        print(f"Kolbe Yatchew: {units} units")
        print(f"  MSE    = {mse:.2f}")
        print(f"  R2     = {r2:.4f}")
        print(f"  Adj R2 = {adj_r2:.4f}")
        print(f"  Slope  = {slope:.4f}")

    # Predict on the test set

    # Get spatial lag of land value per SU
    df_univ = calc_spatial_lag(df, df_univ, ["land_value_per_SIZE"])
    df_univ = df_univ.rename(
        columns={"spatial_lag_land_value_per_SIZE": "land_value_per_SIZE"}
    )
    df_univ["land_value"] = df_univ["land_value_per_SIZE"] * df_univ["SIZE"]

    suffix = "_area"

    df_univ = df_univ.merge(df_univ_in[["key", "model_group"]], on="key", how="left")

    df_univ.to_parquet(f"out/kolbe_yatchew{suffix}.parquet")

    # Merge this onto the test set
    df_test = df_test.merge(
        df_univ[["key", "land_value_per_SIZE"]], on="key", how="left"
    )

    df_test = kys_predict_impr(df_test, Z_test, res, log)
    df_test["land_value"] = df_test["land_value_per_SIZE"] * df_test["SIZE"]
    df_test["market_value"] = df_test["impr_value"] + df_test["land_value"]

    mse, r2, adj_r2 = calc_mse_r2_adj_r2(
        df_test["market_value"].to_numpy(),
        df_test[sale_field].to_numpy(),
        len(bldg_fields),
    )
    try:
        slope, _ = np.polyfit(df_test["market_value"], df_test[sale_field], 1)
    except LinAlgError as e:
        print(f"LinAlgError in np.polyfit: {e}")
        slope = np.nan

    # plot "market_value" vs. sale_field:
    plot_scatterplot(
        df_test,
        "market_value",
        sale_field,
        title="Kolbe Yatchew (Test Set)",
        xlabel="Predicted Value ($)",
        ylabel="Observed Value ($)",
        best_fit_line=True,
        perfect_fit_line=True,
    )

    if verbose:
        print(f"Kolbe Yatchew (Test Set): {units} units")
        print(f"  MSE    = {mse:.2f}")
        print(f"  R2     = {r2:.4f}")
        print(f"  Adj R2 = {adj_r2:.4f}")
        print(f"  Slope  = {slope:.4f}")

    return res, df


def _calc_spatial_lag(
    df_sample: pd.DataFrame,
    df_univ: pd.DataFrame,
    value_fields: list[str],
    neighbors: int = 5,
    exclude_self_in_sample: bool = False,
) -> pd.DataFrame:

    df = df_univ.copy()

    # Build a cKDTree from df_sales coordinates

    # we TRAIN on these coordinates -- coordinates that are NOT in the test set
    coords_train = df_sample[["latitude", "longitude"]].values
    tree = cKDTree(coords_train)

    # we PREDICT on these coordinates -- all the coordinates in the universe
    coords_all = df[["latitude", "longitude"]].values

    for value_field in value_fields:
        print(f"Value field = {value_field}")
        if value_field not in df_sample:
            print("Value field not in df_sample, skipping")
            continue

        # Choose the number of nearest neighbors to use
        k = neighbors  # You can adjust this number as needed

        # Query the tree: for each parcel in df_universe, find the k nearest parcels
        # distances: shape (n_universe, k); indices: corresponding indices in df_sales
        distances, indices = tree.query(coords_all, k=k)

        if exclude_self_in_sample:
            distances = distances[:, 1:]  # Exclude self-distance
            indices = indices[:, 1:]  # Exclude self-index

        # Ensure that distances and indices are 2D arrays (if k==1, reshape them)
        if k < 2:
            raise ValueError("k must be at least 2 to compute spatial lag.")

        # For each universe parcel, compute sigma as the mean distance to its k neighbors.
        sigma = distances.mean(axis=1, keepdims=True)

        # Handle zeros in sigma
        sigma[sigma == 0] = np.finfo(float).eps  # Avoid division by zero

        # Compute Gaussian kernel weights for all neighbors
        weights = np.exp(-(distances**2) / (2 * sigma**2))

        # Normalize the weights so that they sum to 1 for each parcel
        weights_norm = weights / weights.sum(axis=1, keepdims=True)

        # Get the values corresponding to the neighbor indices
        parcel_values = df_sample[value_field].values
        neighbor_values = parcel_values[indices]  # shape (n_universe, k)

        # Compute the weighted average (spatial lag) for each parcel in the universe
        spatial_lag = (np.asarray(weights_norm) * np.asarray(neighbor_values)).sum(
            axis=1
        )

        # Add the spatial lag as a new column
        df[f"spatial_lag_{value_field}"] = spatial_lag

        median_value = df_sample[value_field].median()
        df[f"spatial_lag_{value_field}"] = df[f"spatial_lag_{value_field}"].fillna(
            median_value
        )

    return df


def write_tree_based_params(model: PredictionModel, df: pd.DataFrame, outpath: str, location: str = None):
    
    # model is either XGBoost, LightBGM, or CatBoost
    
    # phase 1 -- calculate per-parcel global SHAPs based on the trained model
    
    # phase 2 -- if location field is not None, calculate *local* SHAPs for each unique value of 'location' as a subset
    print(f"Pretend we're writing tree based parameters to {outpath}")


def write_mra_params(
    model: MRAModel,
    outpath: str,
    xs: dict,
    dfs: dict,
    do_plot: bool = False,
    subsets: frozenset | set | None = None,
):

    # Log models fit on log(price): the coefficients are log-space (semi-elasticities) and the
    # per-feature contributions are additive in LOG space (they sum to log(prediction), NOT to the
    # price-space prediction). To avoid anyone reading these as dollars — and to opt them out of
    # the price-space consumers that key off the bare names (the ensemble contribution builder, the
    # contributions_map) — we write them under a "log_" prefix. See _write_ensemble_contributions.
    prefix = "log_" if getattr(model, "log", False) else ""

    # 1) Coefficients as a clean two-column CSV
    csv_path = f"{outpath}/{prefix}params.csv"
    params = model.fitted_model.params.copy()        # pandas Series
    params = params.rename(index={"const": "intercept"})  # const -> intercept
    errors = model.fitted_model.bse.copy()
    errors = errors.rename(index={"const": "intercept"})

    df_params = params.to_frame(name="coefficient")
    df_errors = errors.to_frame(name="error")
    df_coef = pd.concat([df_params, df_errors], axis=1)
    df_coef.index.name = "variable"
    df_coef.to_csv(csv_path)

    # 2) Per-feature contributions with the same columns as X
    #    (multiply each column by its matching coefficient; 0.0 if missing)
    # Pull out intercept (if present)
    intercept = float(params.get("intercept", 0.0))

    # Keep only non-intercept coefficients for column-wise multiplication
    feature_coefs = params.drop(labels=["intercept"], errors="ignore")

    want = _wanted_contrib_subsets(subsets)

    for subset in xs:
        if subset not in want:
            continue
        X = xs[subset]
        df = dfs[subset]
        
        # Build contributions in X's column order
        contrib_cols = {}
        contrib_cols["key"] = df["key"]
        if "key_sale" in df:
            contrib_cols["key_sale"] = df["key_sale"]
        contrib_cols["intercept"] = intercept
        for col in X.columns:
            if col == "const":
                continue
            if col in feature_coefs.index:
                contrib_cols[col] = X[col] * feature_coefs[col]
            else:
                # No matching coefficient—fill with 0.0
                contrib_cols[col] = pd.Series(0.0, index=X.index, dtype=float)

        df_contrib = pd.DataFrame(contrib_cols, index=X.index)
        xcols = [col for col in X.columns.tolist() if col in df_contrib]
        df_contrib["contribution_sum"] = df_contrib[["intercept"] + xcols].sum(axis=1)
        df_contrib = _with_clamp_column(df_contrib, getattr(model, "target_range", None))

        df_final = _add_prediction_to_contribution(df, df_contrib, split_name=subset)

        if prefix:
            # These contributions are additive in LOG space (they sum to log(prediction)), but the
            # model's "prediction" column is price-space, so the default check_delta is meaningless.
            # Reconcile in log space instead: log(prediction) == contribution_sum, so the file is
            # self-consistent (check_delta ~ 0) and clearly a log-space artifact.
            df_final["prediction"] = np.log(
                pd.to_numeric(df_final["prediction"], errors="coerce").where(lambda s: s > 0)
            )
            df_final = df_final.rename(columns={"prediction": "log_prediction"})
            df_final["check_delta"] = df_final["log_prediction"] - df_final["contribution_sum"]

        _warn_if_contributions_dont_reconstruct(
            df_final, subset, "MRAModel",
            pred_col="log_prediction" if prefix else "prediction",
        )

        contrib_path = f"{outpath}/{prefix}contributions_{subset}.csv"
        df_final.to_csv(contrib_path, index=False)


def write_multi_mra_params(
    model: MultiMRAModel,
    outpath: str,
    smr: SingleModelResults,
    do_plot: bool = False,
    subsets: frozenset | set | None = None,
):
    """
    Write parameters and per-parcel contributions for a Multi-MRA model.

    Outputs
    -------
    - params_global.csv:
        variable, coefficient
        (global coefficients, with 'const' renamed to 'intercept')

    - params_<location_field>.csv:
    
    Parameters
    ----------
    model : MultiMRAModel
        Fitted hierarchical Multi-MRA model.
    outpath : str
        Base output directory.
    smr : SingleModelResults
        Model prediction results
    do_plot : bool, optional
        Currently unused, reserved for future extensions. Defaults to False.
    """

    os.makedirs(outpath, exist_ok=True)

    ds = smr.ds

    coef_map = model.coef_map              # dict[location_field -> dict[loc_val -> beta np.ndarray]]
    global_coef = model.global_coef        # np.ndarray, shape (n_features,)
    feature_names = list(model.feature_names)
    location_fields = list(model.location_fields)

    # Log models: coefficients are log-space and contributions are additive in LOG space. Write
    # everything under a "log_" prefix so they aren't read as dollars and are opted out of the
    # price-space consumers (ensemble contribution builder, contributions_map). See write_mra_params.
    prefix = "log_" if getattr(model, "log", False) else ""

    # ------------------------------------------------------------------
    # 1) GLOBAL COEFFICIENTS
    # ------------------------------------------------------------------
    params_global = pd.Series(global_coef, index=feature_names)
    params_global = params_global.rename(index={"const": "intercept"})
    df_global = params_global.to_frame(name="coefficient")
    df_global.index.name = "variable"

    csv_path_global = f"{outpath}/{prefix}params_global.csv"
    df_global.to_csv(csv_path_global)

    # ------------------------------------------------------------------
    # 2) LOCAL COEFFICIENTS BY LOCATION FIELD
    # ------------------------------------------------------------------
    for location_field in location_fields:
        field_map = coef_map.get(location_field, {})
        if not field_map:
            continue

        rows = []
        loc_vals = []

        for loc_val, beta in field_map.items():
            loc_vals.append(loc_val)
            rows.append(pd.Series(beta, index=feature_names))

        if not rows:
            continue

        df_field = pd.DataFrame(rows, index=loc_vals)
        df_field.index.name = location_field
        df_field = df_field.rename(columns={"const": "intercept"})

        csv_path_field = f"{outpath}/{prefix}params_{location_field}.csv"
        df_field.to_csv(csv_path_field)

    # ------------------------------------------------------------------
    # 3) PER-PARCEL CONTRIBUTIONS (test / sales / universe)
    # ------------------------------------------------------------------

    # dfs used for output & prediction (these already contain "prediction")
    dfs_smr = {
        "test": smr.df_test,
        "sales": smr.df_sales,
        "universe": smr.df_universe,
    }

    # dfs from the DataSplit (canonical alignment with X_*)
    dfs_ds = {
        "test": ds.df_test,
        "sales": ds.df_sales,
        "universe": ds.df_universe,
    }

    # Feature matrices from the DataSplit
    xs_full = {
        "test": ds.X_test,
        "sales": ds.X_sales,
        "universe": ds.X_univ,
    }

    def _compute_contributions_for_split(
        X_full: pd.DataFrame,
        df_smr: pd.DataFrame,
        df_ds: pd.DataFrame,
        split_name: str,
    ) -> pd.DataFrame | None:
        """
        Compute per-parcel contributions for one split.

        Alignment strategy:
          - X_full is row-aligned with df_ds by construction (DataSplit),
            but their indices may differ.
          - df_smr is the result dataframe used in SingleModelResults
            (may be a subset / trimmed / reindexed).
          - We align df_smr back to X_full via df_ds on primary key
            (key_sale if present, else key), using row *position* in df_ds
            to select rows from X_full.
        """

        if df_smr is None or len(df_smr) == 0:
            return None

        if X_full is None or df_ds is None:
            raise ValueError(
                f"[Multi-MRA] Missing X or ds dataframe for split '{split_name}'."
            )

        # Sanity: X_full and df_ds should have same number of rows
        if len(X_full) != len(df_ds):
            raise ValueError(
                f"[Multi-MRA] DataSplit length mismatch for split '{split_name}': "
                f"len(X_full)={len(X_full)} vs len(df_ds)={len(df_ds)}."
            )

        # Decide which key to use for alignment
        if split_name != "universe" and "key_sale" in df_smr.columns and "key_sale" in df_ds.columns:
            key_col = "key_sale"
        else:
            key_col = "key"
            if key_col not in df_smr.columns or key_col not in df_ds.columns:
                raise ValueError(
                    f"[Multi-MRA] Split '{split_name}' missing both 'key_sale' and 'key' "
                    "for alignment."
                )

        # Build a map from ds keys -> row *position* in X_full / df_ds
        df_key = df_ds[[key_col]].copy().reset_index(drop=True)
        df_key["__row_pos__"] = df_key.index  # 0..n-1, positional index into X_full

        # Merge df_smr with this map to get row_pos into X_full
        df = df_smr.copy()
        df = df.merge(df_key, on=key_col, how="left", validate="many_to_one")

        if df["__row_pos__"].isna().any():
            missing_keys = df.loc[df["__row_pos__"].isna(), key_col].unique()
            raise ValueError(
                f"[Multi-MRA] Split '{split_name}': some {key_col} values in smr.df "
                f"not found in DataSplit df: {missing_keys[:5]}..."
            )

        row_pos = df["__row_pos__"].to_numpy(dtype=int)

        # Align X rows by *position* (iloc), independent of index labels
        X = X_full.iloc[row_pos].copy()

        # Drop helper column and reset indices to keep everything clean
        df = df.drop(columns="__row_pos__").reset_index(drop=True)
        X = X.reset_index(drop=True)
        
        if "const" in feature_names and "const" not in X.columns:
            X = X.copy()
            X["const"] = 1.0
        
        # Ensure we have all expected features
        missing_feats = [f for f in feature_names if f not in X.columns]
        if missing_feats:
            raise ValueError(
                f"[Multi-MRA] Split '{split_name}' is missing features required "
                f"for contributions: {missing_feats}"
            )

        n = len(X)

        # Coefficient matrix B: initialize with global coefficients everywhere
        B = np.tile(global_coef.reshape(1, -1), (n, 1))
        assigned = np.zeros(n, dtype=bool)

        # Hierarchical override: most specific -> least specific
        for location_field in location_fields:
            field_map = coef_map.get(location_field, {})
            if not field_map:
                continue
            if location_field not in df.columns:
                continue

            loc_values = df[location_field].to_numpy()

            for loc_val, beta in field_map.items():
                mask = (~assigned) & (loc_values == loc_val)
                if not mask.any():
                    continue

                B[mask, :] = beta
                assigned[mask] = True

        # Elementwise contributions: X * B
        X_mat = X[feature_names].to_numpy(dtype=float)
        contrib_mat = X_mat * B  # shape (n, len(feature_names))

        df_contrib = pd.DataFrame(contrib_mat, columns=feature_names, index=X.index)
        df_contrib = df_contrib.rename(columns={"const": "intercept"})

        # Attach keys from df
        df_contrib["key"] = df["key"].values
        if "key_sale" in df.columns:
            df_contrib["key_sale"] = df["key_sale"].values

        # Reorder: keys first, then contributions
        key_cols = [c for c in ["key", "key_sale"] if c in df_contrib.columns]
        contrib_cols = [c for c in df_contrib.columns if c not in key_cols]

        df_contrib = df_contrib[key_cols + contrib_cols]

        # contribution_sum: sum of all contribution columns (including intercept)
        df_contrib["contribution_sum"] = df_contrib[contrib_cols].sum(axis=1)
        df_contrib = _with_clamp_column(df_contrib, getattr(model, "target_range", None))

        # Add predictions + check_delta.
        # NOTE: df is expected to already contain "prediction" (set by SingleModelResults)
        df_final = _add_prediction_to_contribution(df, df_contrib, split_name=split_name)

        return df_final

    # Write contributions for each subset
    want = _wanted_contrib_subsets(subsets)
    for subset in ["test", "sales", "universe"]:
        if subset not in want:
            continue
        X_full = xs_full.get(subset)
        df_smr = dfs_smr.get(subset)
        df_ds = dfs_ds.get(subset)

        if X_full is None or df_smr is None or df_ds is None or len(df_smr) == 0:
            continue

        df_final = _compute_contributions_for_split(X_full, df_smr, df_ds, subset)
        if df_final is None:
            continue

        if prefix:
            # Contributions are additive in LOG space (sum to log(prediction)); reconcile against
            # the log prediction so the file is self-consistent (check_delta ~ 0) and unmistakably
            # a log-space artifact rather than dollars.
            df_final["prediction"] = np.log(
                pd.to_numeric(df_final["prediction"], errors="coerce").where(lambda s: s > 0)
            )
            df_final = df_final.rename(columns={"prediction": "log_prediction"})
            df_final["check_delta"] = df_final["log_prediction"] - df_final["contribution_sum"]

        _warn_if_contributions_dont_reconstruct(
            df_final, subset, "MultiMRAModel",
            pred_col="log_prediction" if prefix else "prediction",
        )

        contrib_path = f"{outpath}/{prefix}contributions_{subset}.csv"
        df_final.to_csv(contrib_path, index=False)



def write_gwr_params(
    model: GWRModel,
    outpath: str,
    dfs: dict,
    do_plot: bool = False,
    subsets: frozenset | set | None = None,
):
    want = _wanted_contrib_subsets(subsets)
    for subset in ["test", "sales", "universe"]:
        if subset not in want:
            continue
        
        # Write coefficients
        csv_path = f"{outpath}/params_{subset}.csv"
        df_params : pd.DataFrame = None
        df : pd.DataFrame = None
        if subset == "test":
            df_params = model.params_test
            df = dfs[subset]
        elif subset == "sales":
            df_params = model.params_sales
            df = dfs[subset]
        elif subset == "universe":
            df_params = model.params_univ
            df = dfs[subset]
        
        df_params.to_csv(csv_path, index=False)
    
        # Write contributions
        
        ## Set aside columns that will not be multiplied
        if "key_sale" in df_params:
            reserved = ["key", "key_sale", "intercept"]
        else:
            reserved = ["key", "intercept"]
        reserved = [col for col in reserved if col in df_params]
        
        ## Merge variable values dataframe into variable coefficients dataframe
        var_cols = [col for col in df_params.columns if col not in reserved]
        renames = {col: f"var_{col}" for col in var_cols}
        the_key = "key_sale" if ("key_sale" in df_params) else "key"
        df_var_ren = df.rename(columns=renames)
        
        ### drop "key" if we're merging on "key_sale" so that we don't dupe
        if the_key == "key_sale":
            df_var_ren = df_var_ren.drop(columns="key")
        
        # force string to avoid shenanigans
        df_var_ren[the_key] = df_var_ren[the_key].astype("str")
        df_params[the_key] = df_params[the_key].astype("str")
        
        df_mult = df_params.merge(df_var_ren, on=the_key, how="left")
        
        
        ## per-row variable contribution = variable value x row's variable coefficient
        for col in var_cols:
            df_mult[f"contrib_{col}"] = df_mult[f"var_{col}"] * df_mult[col]
        
        ## Throw away everything but the contribution for each variable
        contrib_cols = [f"contrib_{col}" for col in var_cols]
        df_mult = df_mult[reserved + contrib_cols]
        rename_contrib = {f"contrib_{col}":col for col in var_cols}
        df_contrib = df_mult.rename(columns=rename_contrib)
        
        ## Calculate the contribution sum by adding intercept + each variable's contribution
        df_contrib["contribution_sum"] = df_contrib[["intercept"] + var_cols].sum(axis=1)
        
        ## Add on predictions and check deltas
        df_final = _add_prediction_to_contribution(df, df_contrib, split_name=subset)
        _warn_if_contributions_dont_reconstruct(df_final, subset, "GWRModel")
        
        ## Write out the final contributions
        contrib_path = f"{outpath}/contributions_{subset}.csv"
        df_final.to_csv(contrib_path, index=False)


def write_local_area_params(
    model: LocalAreaModel,
    smr: SingleModelResults,
    outpath: str,
    do_plot: bool = False,
):
    """
    Write parameter table for a LocalAreaModel.

    Outputs
    -------
    - params_local_area.csv:
        location_field, location_value, per_impr_<unit>, per_land_<unit>

      One row per (location_field, location_value), plus a final "__overall__"
      row containing the global median improved/land rates.
    """
    import os
    os.makedirs(outpath, exist_ok=True)

    ds = smr.ds
    unit = ds.unit
    location_fields = model.location_fields
    loc_map = model.loc_map
    overall_per_impr_area = model.overall_per_impr_area
    overall_per_land_area = model.overall_per_land_area

    per_impr_name = f"per_impr_{unit}"
    per_land_name = f"per_land_{unit}"

    rows = []

    # Per-location entries from loc_map
    for location_field in location_fields:
        field_entry = loc_map.get(location_field)
        if not field_entry:
            continue

        df_area_impr, df_area_land = field_entry

        # Expected:
        #   df_area_impr: [location_field, f"{location_field}_per_impr_{unit}"]
        #   df_area_land: [location_field, f"{location_field}_per_land_{unit}"]
        col_impr = f"{location_field}_per_impr_{unit}"
        col_land = f"{location_field}_per_land_{unit}"

        df_field = df_area_impr.merge(
            df_area_land, on=location_field, how="outer"
        )

        for _, row in df_field.iterrows():
            rows.append(
                {
                    "location_field": location_field,
                    "location_value": row[location_field],
                    per_impr_name: float(row.get(col_impr, 0.0)),
                    per_land_name: float(row.get(col_land, 0.0)),
                }
            )

    def _to_float_or_nan(x):
        if pd.isna(x):
            return np.nan
        return float(x)
    
    # Optional: add an explicit overall row
    rows.append(
        {
            "location_field": "__overall__",
            "location_value": "__overall__",
            per_impr_name: _to_float_or_nan(overall_per_impr_area),
            per_land_name: _to_float_or_nan(overall_per_land_area),
        }
    )

    df_params = pd.DataFrame(rows)
    params_path = f"{outpath}/params_local_area.csv"
    df_params.to_csv(params_path, index=False)


def _write_train_artifacts_from_sales(
    sales_artifacts,
    smr: SingleModelResults,
    outpath: str,
    prefix: str = "",
    verbose: bool = False,
) -> bool:
    """Write the ``train`` artifacts by filtering the ``sales`` ones, not by re-explaining.

    The training rows are a strict subset of the sales rows explained by the same model, and
    tree SHAP is per-row: the explainer's background is fixed when it is BUILT (from X_train),
    never drawn from the batch under explanation, so a row's values do not depend on what else
    is in the batch. The train artifacts were therefore always a byte-identical row-subset of
    the sales ones -- a second full SHAP pass for nothing, and on a large model group that is
    ~5.6% of all SHAP row-work.

    Returns True if the artifacts were written.

    NOTE: the equivalence is a property of the explainers in use (path-dependent tree SHAP, or
    interventional with a background fixed at construction). An explainer that drew its
    baseline from the batch being explained would break it, and `write_shaps` would have to go
    back to explaining train directly.
    """
    if sales_artifacts is None:
        return False
    df_unit, df_contrib = sales_artifacts
    if df_unit is None or df_contrib is None:
        return False

    df_train = getattr(smr, "df_train", None)
    if df_train is None or len(df_train) == 0 or "key_sale" not in df_train.columns:
        return False
    if "key_sale" not in df_contrib.columns or "key_sale" not in df_unit.columns:
        return False

    train_keys = set(df_train["key_sale"].astype(str))
    sel_contrib = df_contrib[df_contrib["key_sale"].astype(str).isin(train_keys)]
    sel_unit = df_unit[df_unit["key_sale"].astype(str).isin(train_keys)]

    sel_unit.to_csv(f"{outpath}/params_{prefix}train.csv", index=False)
    sel_contrib.to_csv(f"{outpath}/contributions_{prefix}train.csv", index=False)
    if verbose:
        print(
            f"derived {len(sel_contrib)} train rows from the sales pass -> "
            f"{outpath}/contributions_{prefix}train.csv"
        )
    return True


def write_shaps(
    model: TreeBasedModel,
    outpath: str,
    smr: SingleModelResults,
    location: str,
    do_plot: bool = False,
    verbose: bool = False,
    subsets: frozenset | set | None = None,
):
    ind_vars = smr.ds.ind_vars
    
    ind_vars_train = [v for v in ind_vars if v in smr.df_train.columns]
    ind_vars_test = [v for v in ind_vars if v in smr.df_test.columns]
    ind_vars_sales = [v for v in ind_vars if v in smr.df_sales.columns]
    ind_vars_univ = [v for v in ind_vars if v in smr.df_universe.columns]
    
    ind_vars_by_subset = {
        "train": ind_vars_train,
        "test" : ind_vars_test,
        "sales": ind_vars_sales,
        "universe" : ind_vars_univ
    }
    
    X_train = smr.df_train[ind_vars_train].copy()
    X_test = smr.df_test[ind_vars_test].copy()
    X_sales = smr.df_sales[ind_vars_sales].copy()
    X_univ = smr.df_universe[ind_vars_univ].copy()

    dfs = {
        "test": smr.df_test,
        "train": smr.df_train,
        "universe": smr.df_universe,
        "sales": smr.df_sales
    }

    # Train is a strict row-subset of sales explained by the same model, so derive it from the
    # sales pass rather than running SHAP over those rows a second time (see
    # `_write_train_artifacts_from_sales`). Only possible when sales is being written too;
    # otherwise fall back to explaining train directly.
    want = _wanted_contrib_subsets(subsets)
    derive_train = "train" in want and "sales" in want
    explain_subsets = (want - {"train"}) if derive_train else want

    do_plot = False

    # NGBoost: exact additive tree-SHAP. Emit the standard mean (loc) params/contribs
    # PLUS a parallel "std_" set explaining the predictive uncertainty (logscale).
    # Guard against unexpected NGBoost internals — skip SHAP rather than crash.
    if isinstance(model, NGBoostModel):
        if not ngboost_internals_ok(model.regressor):
            warnings.warn(
                "NGBoost internals not in the expected layout; skipping SHAP for this model."
            )
            return

        regressor = model.regressor
        cat_data = model.cat_data

        def _mean_predict(Xdf):
            return regressor.predict(cat_data.to_numeric_matrix(Xdf))

        def _logscale_predict(Xdf):
            # logscale = log(predictive std); the additive decomposition is exact here.
            return np.log(regressor.pred_dist(cat_data.to_numeric_matrix(Xdf)).scale)

        # (param_index, filename prefix, predict_fn)
        dimensions = [
            (0, "", _mean_predict),
            (1, "std_", _logscale_predict),
        ]
        for param_index, prefix, predict_fn in dimensions:
            shaps = get_full_ngboost_shaps(
                model, X_train, X_test, X_sales, X_univ,
                param_index=param_index, verbose=verbose, subsets=explain_subsets
            )
            written = {}
            for subset in shaps:
                written[subset] = _prepare_shap_dfs(
                    model,
                    shaps[subset],
                    dfs[subset],
                    ind_vars_by_subset[subset],
                    subset,
                    outpath,
                    do_plot=do_plot,
                    verbose=verbose,
                    do_write=True,
                    prefix=prefix,
                    predict_fn=predict_fn,
                )
            if derive_train:
                _write_train_artifacts_from_sales(
                    written.get("sales"), smr, outpath, prefix=prefix, verbose=verbose
                )
        return

    # LayeredComp: exact path-dependent SHAP on the folded ensemble. It carries
    # no cat_data and isn't a TreeBasedModel, so feed _prepare_shap_dfs an
    # explicit predictor (which also skips its cat_data/predictor branch).
    if isinstance(model, LayeredCompModel):
        shaps = get_full_layeredcomp_shaps(
            model, X_train, X_test, X_sales, X_univ, verbose=verbose, subsets=explain_subsets
        )
        bag = model.model
        feat_order = list(bag.feature_names_in_)

        def _lc_predict(Xdf):
            return bag.predict(Xdf[feat_order])

        written = {}
        for subset in shaps:
            written[subset] = _prepare_shap_dfs(
                model,
                shaps[subset],
                dfs[subset],
                ind_vars_by_subset[subset],
                subset,
                outpath,
                do_plot=do_plot,
                verbose=verbose,
                do_write=True,
                predict_fn=_lc_predict,
            )
        if derive_train:
            _write_train_artifacts_from_sales(
                written.get("sales"), smr, outpath, verbose=verbose
            )
        return

    shaps = get_full_model_shaps(
        model,
        X_train,
        X_test,
        X_sales,
        X_univ,
        verbose=verbose,
        subsets=explain_subsets,
    )

    written = {}
    for subset in shaps:
        shap_entry = shaps[subset]
        df = dfs[subset]
        written[subset] = _prepare_shap_dfs(
            model,
            shap_entry,
            df,
            ind_vars_by_subset[subset],
            subset,
            outpath,
            do_plot=do_plot,
            verbose=verbose,
            do_write=True
        )

    if derive_train:
        _write_train_artifacts_from_sales(
            written.get("sales"), smr, outpath, verbose=verbose
        )


def _prepare_shap_dfs(
        model: TreeBasedModel,
        shap_entry: shap.Explanation,
        df: pd.DataFrame,
        list_vars: list[str],
        subset: str,
        outpath: str,
        do_plot: bool = False,
        verbose: bool = False,
        do_write: bool = True,
        prefix: str = "",
        predict_fn=None
    ):

    if shap_entry is None or df is None or len(df) == 0:
        return None, None
    
    # Draw / Save a plot if requested
    if do_plot:
        title = f"{model.type}: {subset}"
        bee_path = f"{outpath}/shap_{subset}.png"
        plot_full_beeswarm(shap_entry, title, save_path=bee_path)
    
    # Unpack the extra columns we need
    list_keys = df["key"].values
    list_keys_sale = df["key_sale"].values if "key_sale" in df else None
    
    # Pack the shaps + extra columns into a tidy dataframe
    df_contrib = make_shap_table(
        shap_entry,
        list_keys,
        list_vars,
        list_keys_sale
    )
    
    # Check for divergent baseline due to approximate shap calculation

    ## raw model predictions on those exact rows. ``predict_fn`` overrides the
    ## per-engine predictor selection (used by NGBoost, whose numeric-only base
    ## learner needs its own encoding and whose std dimension predicts log(scale)).
    if predict_fn is not None:
        yhat_raw = np.asarray(predict_fn(df[list_vars]))
    else:
        predictor = None
        if isinstance(model, LightGBMModel):
            predictor = model.booster
        elif isinstance(model, CatBoostModel) or isinstance(model, XGBoostModel):
            predictor = model.regressor
        else:
            raise TypeError(
                f"_prepare_shap_dfs: no predictor for {type(model).__name__}; pass predict_fn"
            )

        ## get the same feature matrix used for SHAP (X_to_explain)
        X_to_explain = df[list_vars].copy()
        cat_data = model.cat_data
        if cat_data is not None and len(cat_data.categorical_cols) > 0:
            # apply dtype enforcement but stay within list_vars, not full feature_names
            for c in cat_data.bool_cols:
                if c in X_to_explain.columns:
                    X_to_explain[c] = X_to_explain[c].astype("boolean")
            for c, levels in cat_data.category_levels.items():
                if c in X_to_explain.columns:
                    X_to_explain[c] = pd.Categorical(X_to_explain[c], categories=levels)
                    if isinstance(model, CatBoostModel):
                        X_to_explain[c] = X_to_explain[c].astype("string").fillna("__MISSING__")
        else:
            X_to_explain = X_to_explain.to_numpy()

        yhat_raw = predictor.predict(X_to_explain)

    ## SHAP reconstruction on those rows
    recon = np.asarray(shap_entry.base_values).ravel() + shap_entry.values.sum(axis=1)
    
    deltas = (recon - yhat_raw)
    delta_mean = float(deltas.mean())
    yhat_raw_mean = float(yhat_raw.mean())
    delta_mean_perc = float("nan") if yhat_raw_mean == 0 else abs(delta_mean / yhat_raw_mean)
    delta_std = float(deltas.std())
    delta_std_perc = float("nan") if delta_mean == 0 else abs(delta_std / delta_mean)
    
    # if there's more than a 0.1% difference between baselines
    if delta_mean_perc > 0.001:
        # if there's basically no variation in baseline
        if delta_std_perc < 0.01:
            # treat the baseline as a constant adjustment and factor it in
            df_contrib["base_value"] -= delta_mean
            df_contrib["contribution_sum"] -= delta_mean
        else:
            warnings.warn(f"SHAP values off by a non-constant factor, delta std deviation % = {delta_std_perc:0.2%}")
    
    # Back out per-unit values
    df_unit = _contrib_to_unit_values(df_contrib, df, split_name=subset)
    
    # Add on predictions and check deltas
    df_contrib_w_pred = _add_prediction_to_contribution(df, df_contrib, split_name=subset)

    # Only the un-prefixed (mean, price-space) artifacts are expected to reconstruct. The
    # NGBoost "std_" dimension explains log(scale) while the frame's `prediction` column is
    # the mean prediction, so its check_delta is apples-to-oranges by design.
    if not prefix:
        _warn_if_contributions_dont_reconstruct(
            df_contrib_w_pred, subset, type(model).__name__
        )
    
    if do_write:
        # Write params to disk
        unit_path = f"{outpath}/params_{prefix}{subset}.csv"
        if verbose:
            print(f"writing shap params to {unit_path}")
        df_unit.to_csv(unit_path, index=False)

    if do_write:
        # Write contributions to disk
        contrib_path = f"{outpath}/contributions_{prefix}{subset}.csv"
        if verbose:
            print(f"writing shap to {contrib_path}")
        df_contrib_w_pred.to_csv(contrib_path, index=False)
    
    return df_unit, df_contrib_w_pred


def _contrib_to_unit_values(df_contrib: pd.DataFrame, df_base: pd.DataFrame, split_name: str):
    # choose join key
    the_key = "key_sale" if "key_sale" in df_base.columns and "key_sale" in df_contrib.columns and "univ" not in split_name else "key"

    # reserved columns we don't treat as variables
    reserved = ["key", "key_sale", "base_value"]

    # variables are those present in BOTH, excluding reserved
    var_names = [
        c for c in df_contrib.columns
        if c not in reserved and c in df_base.columns
    ]
    numeric_vars = []
    skipped = []
    
    # rename contrib columns to avoid clashes with base
    df_contrib_renamed = df_contrib.rename(
        columns={v: f"{v}_contrib" for v in var_names}
    )

    # drop non-join reserved from the right frame to avoid suffix collisions
    drop_from_base = [c for c in reserved if c != the_key and c in df_base.columns]
    df_base_trim = df_base.drop(columns=drop_from_base)

    # merge
    df_merged = df_contrib_renamed.merge(df_base_trim, on=the_key, how="left")

    # compute per-unit contributions
    normal_vars = []
    for v in var_names:
        if v not in df_merged:
            continue
        if pd.api.types.is_numeric_dtype(df_merged[v]):
            numeric_vars.append(v)
        else:
            normal_vars.append(v)
    
    for v in numeric_vars:
        df_merged[f"{v}_unit"] = div_df_z_safe(df_merged, f"{v}_contrib", v)

    # build the output with keys
    keep_cols = [c for c in ["key", "key_sale"] if c in df_merged.columns]
    # pass through base_value from contrib side if present there
    if "base_value" in df_contrib.columns:
        keep_cols.append("base_value")

    unit_cols = [f"{v}_unit" for v in numeric_vars]
    df_out = df_merged[keep_cols + normal_vars + unit_cols].copy()
    
    df_out_renamed = df_out.rename(
        columns={f"{v}_unit": v for v in numeric_vars}
    )

    return df_out_renamed


# A contributions file is only meaningful if `contribution_sum` reconstructs the
# `prediction` column it sits next to. CatBoost's approximate SHAP leaves a small constant
# baseline drift (a few percent is normal and harmless); anything well above that means the
# attributions and the prediction came from DIFFERENT models. That is exactly what happens
# when a cross-validated holdout frame -- whose predictions come from the per-fold models --
# is explained by the production model, so this is the tripwire for that class of bug.
_CONTRIB_RECON_TOL = 0.05

# Per-subset artifact names a writer can emit. ``subsets=None`` means "all of them" and is
# what the single-split pipeline always passes; a narrower set restricts which
# ``contributions_<subset>.csv`` / ``params_<subset>.csv`` files get written (and, for SHAP,
# which passes get computed at all). Artifacts that describe the MODEL rather than a subset
# -- MRA coefficient tables, Multi-MRA global params, LocalArea rate tables -- are always
# written, since they have no subset to filter on.
_ALL_CONTRIB_SUBSETS = frozenset({"train", "test", "sales", "universe"})


def _wanted_contrib_subsets(subsets) -> frozenset:
    """Normalize a subset whitelist; ``None`` means every subset."""
    return _ALL_CONTRIB_SUBSETS if subsets is None else frozenset(subsets)


def _warn_if_contributions_dont_reconstruct(
    df_final: pd.DataFrame,
    subset: str,
    label: str,
    pred_col: str = "prediction",
    tol: float = _CONTRIB_RECON_TOL,
):
    """Warn when contribution_sum fails to reconstruct the prediction it should explain."""
    if df_final is None or len(df_final) == 0:
        return
    if "check_delta" not in df_final.columns or pred_col not in df_final.columns:
        return
    delta = pd.to_numeric(df_final["check_delta"], errors="coerce").abs().to_numpy()
    pred = pd.to_numeric(df_final[pred_col], errors="coerce").abs().to_numpy()
    # Bail before nanmean on an all-NaN or empty slice -- numpy emits its own RuntimeWarning
    # for those, and a diagnostic has no business adding noise of its own.
    if not (np.isfinite(delta).any() and np.isfinite(pred).any()):
        return
    denom = float(np.nanmean(pred))
    numer = float(np.nanmean(delta))
    if not np.isfinite(denom) or not np.isfinite(numer) or denom == 0:
        return
    rel = numer / denom
    if rel > tol:
        warnings.warn(
            f"{label}: '{subset}' contributions do not reconstruct {pred_col} "
            f"(mean |check_delta| = {rel:.1%} of mean {pred_col}, tolerance {tol:.0%}). "
            f"The attributions and the {pred_col} column may come from different models."
        )


def _add_prediction_to_contribution(
    df: pd.DataFrame,
    df_contrib: pd.DataFrame,
    split_name: str
):
    the_key = "key_sale" if "key_sale" in df.columns and "univ" not in split_name else "key"
    df_pred = df[[the_key, "prediction"]]
    df_combined = df_contrib.merge(df_pred, on=the_key, how="left")
    df_combined["check_delta"] = df_combined["prediction"] - df_combined["contribution_sum"]
    return df_combined


def get_shap_contributions_map(
        df_shape: pd.DataFrame,
        df_univ: pd.DataFrame,
        df_contribs: pd.DataFrame
):
    """
    Merge contributions, unit contributions, and geometry to create a geodataframe the user can visualize

    :param df_shape:
    :param df_univ:
    :param df_contribs:
    :return:
    """
    assert 'key' in df_contribs.columns, "df_contribs must contain 'key' column"
    assert 'key' in df_univ.columns, "df_univ must contain 'key' column"
    assert 'key' in df_shape.columns, "df_shape must contain 'key' column"
    assert 'geometry' in df_shape.columns, "df_shape must contain 'geometry' column"

    df_contribs = df_contribs.copy()
    df_contribs['key'] = df_contribs['key'].astype(str)
    df_contribs = df_contribs.set_index('key')

    df_univ = df_univ.copy()
    df_univ['key'] = df_univ['key'].astype(str)
    df_univ = df_univ.set_index('key')

    df_shape = df_shape.copy()
    df_shape = df_shape[['key', 'geometry']]
    df_shape['key'] = df_shape['key'].astype(str)
    df_shape = df_shape.set_index('key')

    shap_cols = [x for x in df_contribs.columns.to_list() if x not in  ['key', 'prediction','check_delta', 'contribution_sum']]
    for col in shap_cols:
        if col in df_univ.columns and is_numeric_dtype(df_univ[col]):
            df_contribs[f"unit_contrib_{col}"] = df_contribs[col] / df_univ[col]
        df_contribs.rename({col: f'contributions_{col}'}, axis=1, inplace=True)

    output = df_shape.merge(df_contribs, left_on='key', right_on='key')
    return output


def write_model_parameters(
    model: PredictionModel,
    smr: SingleModelResults,
    location: str,
    outpath: str,
    do_plot: bool = False,
    verbose: bool = False,
    subsets: frozenset | set | None = None,
):
    """Write a model's parameter / contribution artifacts for the requested subsets.

    ``subsets`` defaults to ``None``, meaning every subset the engine supports -- the
    single-split behavior, unchanged. Pass a narrower set (e.g. ``{"test"}``) to emit only
    those ``contributions_<subset>.csv`` / ``params_<subset>.csv`` files; for SHAP-based
    engines the skipped subsets are never explained at all, not merely dropped on write.
    Model-level artifacts with no subset to filter on (MRA coefficients, Multi-MRA global
    params, LocalArea rate tables) are written regardless.
    """

    if verbose:
        # Gated: cross-validation calls this once per fold per model, which drowns the log.
        print(f"write model parameters to {outpath}")
    xs = {
        "test": smr.ds.X_test,
        "sales": smr.ds.X_sales,
        "universe": smr.ds.X_univ,
    }
    dfs = {
        "test": smr.df_test,
        "train": smr.df_train,
        "universe": smr.df_universe,
        "sales": smr.df_sales
    }
    
    if model is None:
        pass
    elif isinstance(model, str):
        pass
    elif isinstance(model, PassThroughModel) or isinstance(model, GroundTruthModel):
        pass
    elif isinstance(model, GarbageModel) or \
         isinstance(model, AverageModel) or \
         isinstance(model, NaiveAreaModel) or \
         isinstance(model, SpatialLagModel):
        pass
    elif isinstance(model, KernelReg):
        # TODO
        pass
    elif isinstance(model, MRAModel):
        write_mra_params(model, outpath, xs, dfs, do_plot, subsets=subsets)
    elif isinstance(model, MultiMRAModel):
        write_multi_mra_params(model, outpath, smr, do_plot, subsets=subsets)
    elif isinstance(model, GWRModel):
        write_gwr_params(model, outpath, dfs, do_plot, subsets=subsets)
    elif isinstance(model, TreeBasedModel):
        write_shaps(model, outpath, smr, location, do_plot, verbose=verbose, subsets=subsets)
    elif isinstance(model, LocalAreaModel):
        # No per-subset artifacts -- one model-level rate table, so `subsets` doesn't apply.
        write_local_area_params(model, smr, outpath, do_plot)
    elif isinstance(model, LayeredCompModel):
        write_shaps(model, outpath, smr, location, do_plot, verbose=verbose, subsets=subsets)
    # ...and so on
    else:
        raise TypeError(f"Unexpected model type: {type(model).__name__}")


def _sanitize_categoricals(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    for c in X.select_dtypes(["category"]).columns:
        cats = X[c].cat.categories
        if "string" in str(cats.dtype):
            X[c] = X[c].cat.rename_categories(cats.astype("object"))
    return X


def _coerce_categoricals_to_object(X: pd.DataFrame) -> pd.DataFrame:
    """Convert pandas Categorical columns to object dtype.

    This avoids setitem/fillna category errors in libraries that write string
    missing tokens into categorical series.
    """
    X = X.copy()
    for c in X.select_dtypes(["category"]).columns:
        X[c] = X[c].astype("object")
    return X

##############################

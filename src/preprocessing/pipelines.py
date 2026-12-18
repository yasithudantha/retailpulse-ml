"""
Sprint 04 (Part 10) — Production Scikit-Learn Preprocessing Pipelines,
Verification Suite & Joblib Serialization for RetailPulse.

Implements all 13 Sprint 04 Part 10 ML Engineering activities:
  - Imports Pipeline & ColumnTransformer from Scikit-learn
  - Modular numerical, categorical, cyclical & flag sub-pipelines
  - Integrated leak-free SimpleImputer (Pandas 2/3 & np.nan/None/pd.NA safe)
  - Integrated transforms (Cbrt, Log1p, NamedPercentileClipper)
  - Integrated scaling (Standard, Robust, MinMax, L2 Normalizer)
  - Integrated categorical encoding (Grouped OHE, Freq, Binary, OOF Target, Cyclical)
  - Reusable factory functions & loader for Sprint 05
  - Stress-test suite (clean, NaN/None, unseen category, extreme outlier, model smoke test)
  - Output feature-name & dimension verification
  - Joblib serialization + SHA-256 manifest in models/preprocessing/

Generates:
  - models/preprocessing/*.joblib (7 fitted train-split pipelines)
  - models/preprocessing/pipeline_manifest.json
  - data/processed/sprint04_pipeline_verification.parquet
  - data/processed/sprint04_pipeline_feature_names.parquet
  - reports/figures/sprint04/s04_46_pipeline_architecture_blueprint.png
  - reports/figures/sprint04/s04_47_pipeline_dimensions_and_feature_names.png
  - reports/figures/sprint04/s04_48_pipeline_stress_test_matrix.png
  - reports/figures/sprint04/s04_49_saved_joblib_manifest_summary.png
  - reports/sprint04_pipelines_report.json
  - reports/sprint04_pipelines_report.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    MinMaxScaler,
    Normalizer,
    OneHotEncoder,
    RobustScaler,
    StandardScaler,
)

from src.preprocessing.feature_specific import (
    BinaryEncoder,
    CyclicalEncoder,
    FrequencyEncoder,
    SmoothedTargetEncoder,
    _cbrt_nonneg,
    _log1p_nonneg,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Canonical Feature Contracts (reused by Sprint 05)
# ---------------------------------------------------------------------------

CUSTOMER_INPUT_COLS: list[str] = [
    "recency_days",
    "purchase_frequency",
    "monetary_value_gbp",
    "aov_gbp",
    "primary_country",
    "last_weekday",
    "last_month",
]

CUSTOMER_RFM_COLS: list[str] = [
    "recency_days",
    "purchase_frequency",
    "monetary_value_gbp",
]

TRANSACTION_INPUT_COLS: list[str] = [
    "net_quantity_raw",
    "unit_price_raw",
    "is_return_flag",
    "is_non_merchandise",
    "country_norm",
    "fs_weekday",
    "fs_month",
    "fs_hour",
]

DEFAULT_MODEL_DIR = Path("models/preprocessing")


# ---------------------------------------------------------------------------
# Picklable, Feature-Name-Preserving, Pandas-2/3-Safe Helpers
# ---------------------------------------------------------------------------

class ToFloat64(BaseEstimator, TransformerMixin):
    """Coerce numeric / nullable-Int / bool / object columns cleanly to float64 with np.nan."""

    def __init__(self) -> None:
        self.feature_names_in_: np.ndarray | None = None
        self.n_features_in_: int = 0

    def fit(self, X: Any, y: Any = None) -> "ToFloat64":
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(list(X.columns), dtype=object)
            self.n_features_in_ = len(self.feature_names_in_)
        else:
            arr = np.asarray(X)
            self.n_features_in_ = 1 if arr.ndim == 1 else arr.shape[1]
        return self

    def transform(self, X: Any) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            out = np.column_stack(
                [pd.to_numeric(X[c], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan) for c in X.columns]
            )
            return out
        if isinstance(X, pd.Series):
            return pd.to_numeric(X, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan).reshape(-1, 1)
        arr = np.asarray(X, dtype=object)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        cols = [
            pd.to_numeric(pd.Series(arr[:, j]), errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
            for j in range(arr.shape[1])
        ]
        return np.column_stack(cols)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if input_features is not None:
            return np.asarray(list(input_features), dtype=object)
        if self.feature_names_in_ is not None:
            return self.feature_names_in_.copy()
        return np.asarray([f"x{i}" for i in range(self.n_features_in_)], dtype=object)


class ToObjectNaN(BaseEstimator, TransformerMixin):
    """Coerce StringDtype / category / pd.NA / None columns to 2D object array with np.nan."""

    def __init__(self) -> None:
        self.feature_names_in_: np.ndarray | None = None
        self.n_features_in_: int = 0

    def fit(self, X: Any, y: Any = None) -> "ToObjectNaN":
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(list(X.columns), dtype=object)
            self.n_features_in_ = len(self.feature_names_in_)
        else:
            arr = np.asarray(X, dtype=object)
            self.n_features_in_ = 1 if arr.ndim == 1 else arr.shape[1]
        return self

    def transform(self, X: Any) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            df = X.copy()
            cols = []
            for c in df.columns:
                s = df[c]
                vals = np.where(pd.isna(s).to_numpy(), np.nan, s.astype(object).to_numpy())
                cols.append(vals.astype(object))
            return np.column_stack(cols)
        if isinstance(X, pd.Series):
            vals = np.where(pd.isna(X).to_numpy(), np.nan, X.astype(object).to_numpy())
            return vals.astype(object).reshape(-1, 1)
        arr = np.asarray(X, dtype=object)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        mask = pd.isna(arr)
        out = arr.copy()
        out[mask] = np.nan
        return out

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if input_features is not None:
            return np.asarray(list(input_features), dtype=object)
        if self.feature_names_in_ is not None:
            return self.feature_names_in_.copy()
        return np.asarray([f"c{i}" for i in range(self.n_features_in_)], dtype=object)


class NamedPercentileClipper(BaseEstimator, TransformerMixin):
    """Leak-free percentile clipper implementing get_feature_names_out() and NaN safety."""

    def __init__(self, lower_q: float = 0.01, upper_q: float = 0.99) -> None:
        self.lower_q = lower_q
        self.upper_q = upper_q
        self.lower_bounds_: np.ndarray | None = None
        self.upper_bounds_: np.ndarray | None = None
        self.feature_names_in_: np.ndarray | None = None
        self.n_features_in_: int = 0

    def fit(self, X: Any, y: Any = None) -> "NamedPercentileClipper":
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(list(X.columns), dtype=object)
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        self.n_features_in_ = arr.shape[1]
        self.lower_bounds_ = np.nanquantile(arr, self.lower_q, axis=0)
        self.upper_bounds_ = np.nanquantile(arr, self.upper_q, axis=0)
        return self

    def transform(self, X: Any) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        was_1d = arr.ndim == 1
        if was_1d:
            arr = arr.reshape(-1, 1)
        clipped = np.clip(arr, self.lower_bounds_, self.upper_bounds_)
        return clipped.ravel() if was_1d else clipped

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        if input_features is not None:
            return np.asarray(list(input_features), dtype=object)
        if self.feature_names_in_ is not None:
            return self.feature_names_in_.copy()
        return np.asarray([f"x{i}" for i in range(self.n_features_in_)], dtype=object)


# ---------------------------------------------------------------------------
# Modular Sub-Pipeline Builders (Numerical, Categorical, Cyclical)
# ---------------------------------------------------------------------------

def build_numeric_pipeline(
    strategy: str = "log1p_std",
    impute_strategy: str = "median",
    lower_q: float = 0.01,
    upper_q: float = 0.99,
) -> Pipeline:
    """Build a leak-free numerical preprocessing Pipeline with integrated imputation."""
    log_tx = FunctionTransformer(_log1p_nonneg, validate=False, feature_names_out="one-to-one")
    cbrt_tx = FunctionTransformer(_cbrt_nonneg, validate=False, feature_names_out="one-to-one")

    base: list[tuple[str, Any]] = [
        ("coerce", ToFloat64()),
        ("imputer", SimpleImputer(strategy=impute_strategy)),
    ]

    strat = strategy.lower()
    if strat == "raw_impute":
        return Pipeline(base)
    if strat == "cbrt_std":
        return Pipeline(base + [("tx", cbrt_tx), ("scaler", StandardScaler())])
    if strat == "cbrt_minmax":
        return Pipeline(base + [("tx", cbrt_tx), ("scaler", MinMaxScaler())])
    if strat == "log1p_std":
        return Pipeline(base + [("tx", log_tx), ("scaler", StandardScaler())])
    if strat == "log1p_robust":
        return Pipeline(base + [("tx", log_tx), ("scaler", RobustScaler())])
    if strat == "log1p_minmax":
        return Pipeline(base + [("tx", log_tx), ("scaler", MinMaxScaler())])
    if strat == "clipped_log1p_std":
        return Pipeline(
            base + [("clip", NamedPercentileClipper(lower_q, upper_q)), ("tx", log_tx), ("scaler", StandardScaler())]
        )
    if strat == "clipped_log1p_robust":
        return Pipeline(
            base + [("clip", NamedPercentileClipper(lower_q, upper_q)), ("tx", log_tx), ("scaler", RobustScaler())]
        )
    if strat == "flag_impute":
        return Pipeline([("coerce", ToFloat64()), ("imputer", SimpleImputer(strategy="constant", fill_value=0.0))])

    raise ValueError(f"Unsupported numeric pipeline strategy='{strategy}'.")


def build_categorical_pipeline(
    encoding: str = "grouped_ohe",
    min_frequency: float = 0.01,
    fill_value: str = "Unknown",
    smoothing: float = 10.0,
) -> Pipeline:
    """Build a leak-free categorical preprocessing Pipeline with integrated imputation."""
    base: list[tuple[str, Any]] = [
        ("coerce", ToObjectNaN()),
        ("imputer", SimpleImputer(strategy="constant", fill_value=fill_value)),
    ]

    enc = encoding.lower()
    if enc == "grouped_ohe":
        return Pipeline(
            base
            + [
                (
                    "encoder",
                    OneHotEncoder(
                        min_frequency=min_frequency,
                        sparse_output=False,
                        handle_unknown="infrequent_if_exist",
                    ),
                )
            ]
        )
    if enc == "full_ohe":
        return Pipeline(base + [("encoder", OneHotEncoder(sparse_output=False, handle_unknown="ignore"))])
    if enc == "frequency":
        return Pipeline(base + [("encoder", FrequencyEncoder())])
    if enc == "binary":
        return Pipeline(base + [("encoder", BinaryEncoder())])
    if enc == "oof_target":
        return Pipeline(base + [("encoder", SmoothedTargetEncoder(smoothing=smoothing))])

    raise ValueError(f"Unsupported categorical encoding='{encoding}'.")


def build_cyclical_pipeline(period: float, offset: float = 0.0) -> Pipeline:
    """Build a leak-free periodic feature Pipeline (impute mode -> sin/cos)."""
    return Pipeline(
        [
            ("coerce", ToFloat64()),
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("cyclical", CyclicalEncoder(period=period, offset=offset)),
        ]
    )


# ---------------------------------------------------------------------------
# Unified Combined Pipeline Factories (ColumnTransformer + Pipeline)
# ---------------------------------------------------------------------------

def build_customer_preprocessing_pipeline(
    model_family: str = "linear",
    cat_encoding: str | None = None,
) -> Pipeline:
    """
    Build combined Customer preprocessing Pipeline integrating imputation,
    feature-specific transforms, scaling, and categorical/cyclical encoding.
    """
    fam = model_family.lower()

    if fam in ("linear", "svm", "neural"):
        c_enc = cat_encoding or "grouped_ohe"
        ct = ColumnTransformer(
            transformers=[
                ("recency", build_numeric_pipeline("cbrt_std"), ["recency_days"]),
                ("frequency", build_numeric_pipeline("log1p_std"), ["purchase_frequency"]),
                ("monetary", build_numeric_pipeline("log1p_robust"), ["monetary_value_gbp"]),
                ("aov", build_numeric_pipeline("log1p_std"), ["aov_gbp"]),
                ("country", build_categorical_pipeline(c_enc), ["primary_country"]),
                ("weekday_cyc", build_cyclical_pipeline(period=7.0, offset=0.0), ["last_weekday"]),
                ("month_cyc", build_cyclical_pipeline(period=12.0, offset=1.0), ["last_month"]),
            ],
            remainder="drop",
            verbose_feature_names_out=True,
        )
        return Pipeline([("preprocessor", ct)])

    if fam == "distance":
        c_enc = cat_encoding or "grouped_ohe"
        ct = ColumnTransformer(
            transformers=[
                ("recency", build_numeric_pipeline("cbrt_minmax"), ["recency_days"]),
                ("frequency", build_numeric_pipeline("log1p_minmax"), ["purchase_frequency"]),
                ("monetary", build_numeric_pipeline("log1p_robust"), ["monetary_value_gbp"]),
                ("aov", build_numeric_pipeline("log1p_minmax"), ["aov_gbp"]),
                ("country", build_categorical_pipeline(c_enc), ["primary_country"]),
                ("weekday_cyc", build_cyclical_pipeline(period=7.0, offset=0.0), ["last_weekday"]),
                ("month_cyc", build_cyclical_pipeline(period=12.0, offset=1.0), ["last_month"]),
            ],
            remainder="drop",
            verbose_feature_names_out=True,
        )
        return Pipeline([("preprocessor", ct)])

    if fam == "tree":
        c_enc = cat_encoding or "frequency"
        ct = ColumnTransformer(
            transformers=[
                ("numeric_raw", build_numeric_pipeline("raw_impute"), ["recency_days", "purchase_frequency", "monetary_value_gbp", "aov_gbp"]),
                ("country", build_categorical_pipeline(c_enc), ["primary_country"]),
                ("temporal_raw", build_numeric_pipeline("raw_impute", impute_strategy="most_frequent"), ["last_weekday", "last_month"]),
            ],
            remainder="drop",
            verbose_feature_names_out=True,
        )
        return Pipeline([("preprocessor", ct)])

    if fam in ("kmeans_magnitude", "kmeans_personas"):
        ct = ColumnTransformer(
            transformers=[
                ("recency", build_numeric_pipeline("cbrt_std"), ["recency_days"]),
                ("frequency", build_numeric_pipeline("log1p_std"), ["purchase_frequency"]),
                ("monetary", build_numeric_pipeline("log1p_robust"), ["monetary_value_gbp"]),
            ],
            remainder="drop",
            verbose_feature_names_out=True,
        )
        if fam == "kmeans_personas":
            return Pipeline([("preprocessor", ct), ("l2_norm", Normalizer(norm="l2"))])
        return Pipeline([("preprocessor", ct)])

    raise ValueError(f"Unknown customer model_family='{model_family}'.")


def build_transaction_preprocessing_pipeline(
    model_family: str = "linear",
    cat_encoding: str | None = None,
) -> Pipeline:
    """
    Build combined Transaction preprocessing Pipeline integrating imputation,
    P1-P99 clipping, log1p transforms, scaling, flags, and categorical/cyclical encoding.
    """
    fam = model_family.lower()

    if fam in ("linear", "svm", "neural", "distance"):
        c_enc = cat_encoding or "grouped_ohe"
        ct = ColumnTransformer(
            transformers=[
                ("quantity", build_numeric_pipeline("clipped_log1p_std"), ["net_quantity_raw"]),
                ("unit_price", build_numeric_pipeline("clipped_log1p_robust"), ["unit_price_raw"]),
                ("flags", build_numeric_pipeline("flag_impute"), ["is_return_flag", "is_non_merchandise"]),
                ("country", build_categorical_pipeline(c_enc), ["country_norm"]),
                ("weekday_cyc", build_cyclical_pipeline(period=7.0, offset=0.0), ["fs_weekday"]),
                ("month_cyc", build_cyclical_pipeline(period=12.0, offset=1.0), ["fs_month"]),
                ("hour_cyc", build_cyclical_pipeline(period=24.0, offset=0.0), ["fs_hour"]),
            ],
            remainder="drop",
            verbose_feature_names_out=True,
        )
        return Pipeline([("preprocessor", ct)])

    if fam == "tree":
        c_enc = cat_encoding or "frequency"
        ct = ColumnTransformer(
            transformers=[
                ("numeric_raw", build_numeric_pipeline("raw_impute"), ["net_quantity_raw", "unit_price_raw"]),
                ("flags", build_numeric_pipeline("flag_impute"), ["is_return_flag", "is_non_merchandise"]),
                ("country", build_categorical_pipeline(c_enc), ["country_norm"]),
                ("temporal_raw", build_numeric_pipeline("raw_impute", impute_strategy="most_frequent"), ["fs_weekday", "fs_month", "fs_hour"]),
            ],
            remainder="drop",
            verbose_feature_names_out=True,
        )
        return Pipeline([("preprocessor", ct)])

    raise ValueError(f"Unknown transaction model_family='{model_family}'.")


def get_pipeline_registry() -> list[dict[str, Any]]:
    """Authoritative registry of all 7 RetailPulse Sprint 04 preprocessing pipelines."""
    return [
        {"name": "customer_linear_pipeline", "domain": "customer", "cols": CUSTOMER_INPUT_COLS, "builder": lambda: build_customer_preprocessing_pipeline("linear"), "purpose": "LogReg / SVM / Neural (Customer)"},
        {"name": "customer_distance_pipeline", "domain": "customer", "cols": CUSTOMER_INPUT_COLS, "builder": lambda: build_customer_preprocessing_pipeline("distance"), "purpose": "KNN / Distance (Customer)"},
        {"name": "customer_tree_pipeline", "domain": "customer", "cols": CUSTOMER_INPUT_COLS, "builder": lambda: build_customer_preprocessing_pipeline("tree"), "purpose": "RF / XGBoost / LightGBM (Customer)"},
        {"name": "customer_kmeans_magnitude_pipeline", "domain": "customer", "cols": CUSTOMER_RFM_COLS, "builder": lambda: build_customer_preprocessing_pipeline("kmeans_magnitude"), "purpose": "K-Means Magnitude RFM"},
        {"name": "customer_kmeans_personas_pipeline", "domain": "customer", "cols": CUSTOMER_RFM_COLS, "builder": lambda: build_customer_preprocessing_pipeline("kmeans_personas"), "purpose": "Spherical K-Means Personas (L2)"},
        {"name": "transaction_linear_pipeline", "domain": "transaction", "cols": TRANSACTION_INPUT_COLS, "builder": lambda: build_transaction_preprocessing_pipeline("linear"), "purpose": "LogReg / SVM / Neural (Transaction)"},
        {"name": "transaction_tree_pipeline", "domain": "transaction", "cols": TRANSACTION_INPUT_COLS, "builder": lambda: build_transaction_preprocessing_pipeline("tree"), "purpose": "RF / XGBoost / LightGBM (Transaction)"},
    ]


def load_fitted_pipeline(name: str, model_dir: str | Path = DEFAULT_MODEL_DIR) -> Pipeline:
    """Reload a joblib-serialized preprocessing Pipeline by registered name (for Sprint 05)."""
    clean = name[:-7] if name.endswith(".joblib") else name
    path = Path(model_dir) / f"{clean}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"Saved pipeline not found at {path}.")
    return joblib.load(path)


# ---------------------------------------------------------------------------
# Data Loading & Leak-Free Train/Test Splitting
# ---------------------------------------------------------------------------

def load_part10_datasets(
    processed_dir: str | Path = "data/processed",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load Part 09 feature-specific parquets and ensure all contract columns exist."""
    proc = Path(processed_dir)
    tx_path = proc / "transactions_feature_specific.parquet"
    cust_path = proc / "customers_feature_specific.parquet"
    if not tx_path.exists() or not cust_path.exists():
        raise FileNotFoundError(f"Expected {tx_path} and {cust_path}. Run Sprint 04 Part 09 first.")

    tx = pd.read_parquet(tx_path)
    cust = pd.read_parquet(cust_path)
    tx["invoice_date"] = pd.to_datetime(tx["invoice_date"])

    # Ensure Transaction contract columns
    if "is_non_merchandise" not in tx.columns:
        tx["is_non_merchandise"] = 0
    if "is_return_flag" not in tx.columns:
        tx["is_return_flag"] = (pd.to_numeric(tx["net_quantity_raw"], errors="coerce").fillna(0.0) < 0).astype(np.float64)
    if "country_norm" not in tx.columns:
        tx["country_norm"] = tx["country"].fillna("Unknown").astype(str) if "country" in tx.columns else "Unknown"
    if "fs_weekday" not in tx.columns:
        tx["fs_weekday"] = tx["invoice_date"].dt.day_of_week.astype(np.int8)
    if "fs_month" not in tx.columns:
        tx["fs_month"] = tx["invoice_date"].dt.month.astype(np.int8)
    if "fs_hour" not in tx.columns:
        tx["fs_hour"] = tx["invoice_date"].dt.hour.astype(np.int8)

    # Ensure Customer contract columns
    if "aov_gbp" not in cust.columns:
        cust["aov_gbp"] = cust["monetary_value_gbp"] / cust["purchase_frequency"].clip(lower=1)
    if "primary_country" not in cust.columns:
        cust["primary_country"] = "Unknown"
    if "last_weekday" not in cust.columns:
        cust["last_weekday"] = np.int8(0)
    if "last_month" not in cust.columns:
        cust["last_month"] = np.int8(1)

    return tx, cust


def make_leak_free_splits(
    tx_df: pd.DataFrame,
    cust_df: pd.DataFrame,
    test_size: float = 0.20,
    random_state: int = 42,
) -> dict[str, pd.DataFrame]:
    """
    Create leak-free train/test splits for fitting & verifying Part 10 pipelines:
      - Customer: 80/20 stratified by monetary quartile
      - Transaction: Chronological 80/20 split ordered by invoice_date
    """
    # Customer stratified split (handle tiny synthetic fixtures safely)
    if len(cust_df) >= 20:
        bins = pd.qcut(cust_df["monetary_value_gbp"].rank(method="first"), q=4, labels=False)
        cust_tr, cust_te = train_test_split(cust_df, test_size=test_size, stratify=bins, random_state=random_state)
    else:
        cust_tr, cust_te = train_test_split(cust_df, test_size=test_size, random_state=random_state)

    # Transaction chronological split (zero future leakage)
    tx_sorted = tx_df.sort_values("invoice_date").reset_index(drop=True)
    cut_idx = max(1, int(len(tx_sorted) * (1.0 - test_size)))
    tx_tr = tx_sorted.iloc[:cut_idx].copy()
    tx_te = tx_sorted.iloc[cut_idx:].copy()

    return {
        "cust_train": cust_tr.reset_index(drop=True),
        "cust_test": cust_te.reset_index(drop=True),
        "tx_train": tx_tr,
        "tx_test": tx_te,
        "tx_split_cutoff": str(tx_tr["invoice_date"].max().isoformat()),
    }


# ---------------------------------------------------------------------------
# Stress-Test, Feature-Name Verification & Joblib Persistence
# ---------------------------------------------------------------------------

def _sha256_prefix(path: Path, n_chars: int = 16) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:n_chars]


def _make_stress_frames(base_df: pd.DataFrame, cols: list[str], domain: str) -> dict[str, pd.DataFrame]:
    """Generate NaN/None, unseen-category & extreme-outlier DataFrames for pipeline testing."""
    sample = base_df[cols].head(min(12, len(base_df))).copy().reset_index(drop=True)

    # 1. Missing NaN / None across EVERY column
    df_nan = sample.copy()
    for c in cols:
        if df_nan[c].dtype == object or str(df_nan[c].dtype) in ("string", "str", "category"):
            df_nan[c] = df_nan[c].astype(object)
            df_nan.loc[0, c] = np.nan
            if len(df_nan) > 1:
                df_nan.loc[1, c] = None
        else:
            df_nan[c] = pd.to_numeric(df_nan[c], errors="coerce").astype(np.float64)
            df_nan.loc[0, c] = np.nan

    # 2. Unseen category stress test
    df_unseen = sample.copy()
    cat_col = "primary_country" if domain == "customer" else "country_norm"
    if cat_col in df_unseen.columns:
        df_unseen[cat_col] = df_unseen[cat_col].astype(object)
        df_unseen.loc[0, cat_col] = "UNSEEN_COUNTRY_XYZ"

    # 3. Extreme outlier stress test
    df_ext = sample.copy()
    num_candidates = (
        ["recency_days", "purchase_frequency", "monetary_value_gbp", "aov_gbp"]
        if domain == "customer"
        else ["net_quantity_raw", "unit_price_raw"]
    )
    for c in num_candidates:
        if c in df_ext.columns:
            df_ext[c] = pd.to_numeric(df_ext[c], errors="coerce").astype(np.float64)
            df_ext.loc[0, c] = float(max(df_ext[c].max(), 100.0)) * 10.0

    return {"nan_none": df_nan, "unseen_cat": df_unseen, "extreme_outlier": df_ext}


def _categorize_branch(feature_name: str) -> str:
    prefix = feature_name.split("__", 1)[0]
    if "country" in prefix:
        return "Categorical"
    if "cyc" in prefix or "temporal" in prefix:
        return "Cyclical / Temporal"
    if "flag" in prefix:
        return "Flags"
    return "Numeric"


def fit_verify_and_save_pipelines(
    splits: dict[str, pd.DataFrame],
    model_dir: str | Path = DEFAULT_MODEL_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Fit all 7 pipelines on train splits, run stress tests, verify names/dims & save via joblib."""
    out_dir = Path(model_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    verif_rows: list[dict[str, Any]] = []
    feat_rows: list[dict[str, Any]] = []
    manifest_items: list[dict[str, Any]] = []

    for spec in get_pipeline_registry():
        name = spec["name"]
        domain = spec["domain"]
        cols = spec["cols"]
        tr_df = splits["cust_train"] if domain == "customer" else splits["tx_train"]
        te_df = splits["cust_test"] if domain == "customer" else splits["tx_test"]

        pipe: Pipeline = spec["builder"]()
        X_tr_out = np.asarray(pipe.fit_transform(tr_df[cols]), dtype=np.float64)
        X_te_out = np.asarray(pipe.transform(te_df[cols]), dtype=np.float64)

        # Feature names verification
        feat_names = [str(f) for f in pipe.get_feature_names_out()]
        names_unique = len(feat_names) == len(set(feat_names))
        names_match_dims = len(feat_names) == X_te_out.shape[1]
        names_nonempty = all(len(f.strip()) > 0 for f in feat_names)
        names_ok = bool(names_unique and names_match_dims and names_nonempty)

        # Stress tests
        stress = _make_stress_frames(te_df, cols, domain)
        nan_out = np.asarray(pipe.transform(stress["nan_none"]), dtype=np.float64)
        unseen_out = np.asarray(pipe.transform(stress["unseen_cat"]), dtype=np.float64)
        ext_out = np.asarray(pipe.transform(stress["extreme_outlier"]), dtype=np.float64)

        clean_ok = bool(np.isfinite(X_tr_out).all() and np.isfinite(X_te_out).all() and X_tr_out.shape[1] == X_te_out.shape[1])
        nan_ok = bool(np.isfinite(nan_out).all() and nan_out.shape == (len(stress["nan_none"]), X_te_out.shape[1]))
        unseen_ok = bool(np.isfinite(unseen_out).all() and unseen_out.shape == (len(stress["unseen_cat"]), X_te_out.shape[1]))
        ext_ok = bool(np.isfinite(ext_out).all() and ext_out.shape == (len(stress["extreme_outlier"]), X_te_out.shape[1]))

        # Joblib save + reload round-trip verification
        joblib_path = out_dir / f"{name}.joblib"
        joblib.dump(pipe, joblib_path, compress=3)
        reloaded: Pipeline = joblib.load(joblib_path)
        reloaded_te = np.asarray(reloaded.transform(te_df[cols]), dtype=np.float64)
        max_delta = float(np.max(np.abs(X_te_out - reloaded_te))) if len(X_te_out) > 0 else 0.0
        reloaded_names = [str(f) for f in reloaded.get_feature_names_out()]
        joblib_ok = bool(max_delta == 0.0 and reloaded_names == feat_names and np.isfinite(reloaded_te).all())

        # Branch counts for visualization
        branches = pd.Series([_categorize_branch(f) for f in feat_names]).value_counts().to_dict()
        file_kb = round(joblib_path.stat().st_size / 1024.0, 2)
        sha16 = _sha256_prefix(joblib_path, 16)

        verif_rows.append(
            {
                "pipeline": name,
                "domain": domain,
                "purpose": spec["purpose"],
                "n_input_cols": len(cols),
                "n_output_cols": int(X_te_out.shape[1]),
                "fit_rows": int(len(tr_df)),
                "test_rows": int(len(te_df)),
                "n_numeric": int(branches.get("Numeric", 0)),
                "n_categorical": int(branches.get("Categorical", 0)),
                "n_cyclical": int(branches.get("Cyclical / Temporal", 0)),
                "n_flags": int(branches.get("Flags", 0)),
                "clean_ok": clean_ok,
                "nan_none_ok": nan_ok,
                "unseen_cat_ok": unseen_ok,
                "extreme_ok": ext_ok,
                "names_ok": names_ok,
                "joblib_ok": joblib_ok,
                "roundtrip_max_delta": max_delta,
                "size_kb": file_kb,
                "sha256_16": sha16,
            }
        )

        for idx_f, fn in enumerate(feat_names):
            feat_rows.append(
                {
                    "pipeline": name,
                    "domain": domain,
                    "col_idx": idx_f,
                    "feature_name": fn,
                    "branch": _categorize_branch(fn),
                }
            )

        manifest_items.append(
            {
                "name": name,
                "filename": joblib_path.name,
                "domain": domain,
                "purpose": spec["purpose"],
                "size_bytes": int(joblib_path.stat().st_size),
                "sha256_16": sha16,
                "fit_rows": int(len(tr_df)),
                "input_cols": cols,
                "output_cols": int(X_te_out.shape[1]),
                "output_feature_names": feat_names,
                "roundtrip_max_delta": max_delta,
                "all_checks_passed": bool(clean_ok and nan_ok and unseen_ok and ext_ok and names_ok and joblib_ok),
            }
        )

    # End-to-end model smoke test (Customer Linear Pipeline + LogisticRegression)
    c_tr = splits["cust_train"]
    c_te = splits["cust_test"]
    med_m = float(c_tr["monetary_value_gbp"].median())
    y_tr_smoke = (c_tr["monetary_value_gbp"] > med_m).astype(int).to_numpy()
    y_te_smoke = (c_te["monetary_value_gbp"] > med_m).astype(int).to_numpy()
    e2e_ok = False
    e2e_acc = np.nan
    if len(np.unique(y_tr_smoke)) == 2 and len(np.unique(y_te_smoke)) >= 1:
        e2e_pipe = Pipeline(
            [
                ("prep", build_customer_preprocessing_pipeline("linear")),
                ("clf", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        )
        e2e_pipe.fit(c_tr[CUSTOMER_INPUT_COLS], y_tr_smoke)
        e2e_acc = round(float(e2e_pipe.score(c_te[CUSTOMER_INPUT_COLS], y_te_smoke)), 4)
        e2e_ok = True

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "sklearn_version": sklearn.__version__,
        "joblib_version": joblib.__version__,
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
        "customer_split_policy": "80/20 stratified by monetary quartile (random_state=42)",
        "transaction_split_policy": f"Chronological 80/20 split (train max invoice_date={splits['tx_split_cutoff']})",
        "leakage_note": "Sprint 05 supervised CV must call build_*_preprocessing_pipeline() unfitted inside each training fold.",
        "e2e_smoke_test": {"passed": e2e_ok, "task": "High-Monetary median split sanity check", "test_accuracy": e2e_acc},
        "n_pipelines_saved": len(manifest_items),
        "all_pipelines_passed": all(m["all_checks_passed"] for m in manifest_items),
        "pipelines": manifest_items,
    }
    (out_dir / "pipeline_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return pd.DataFrame(verif_rows), pd.DataFrame(feat_rows), manifest


# ---------------------------------------------------------------------------
# Visualizations (4 Warning-Free Diagnostic Charts: s04_46 .. s04_49)
# ---------------------------------------------------------------------------

def plot_pipeline_architecture_blueprint(save_path: str | Path | None = None) -> plt.Figure:
    """Chart 1: Clean schematic blueprint of RetailPulse ColumnTransformer architecture."""
    sns.set_theme(style="white", context="notebook")
    fig, ax = plt.subplots(figsize=(17.2, 6.2))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 36)
    ax.axis("off")
    fig.suptitle(
        "Sprint 04 (Part 10) — RetailPulse Reusable Scikit-Learn Preprocessing Architecture (Zero Leakage)",
        fontsize=14,
        fontweight="bold",
        y=0.96,
    )

    def box(x: float, y: float, w: float, h: float, title: str, body: str, fc: str, ec: str) -> None:
        patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.2", facecolor=fc, edgecolor=ec, linewidth=1.6)
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h - 1.5, title, ha="center", va="top", fontsize=9.2, fontweight="bold", color="#0F172A")
        ax.text(x + w / 2, y + h / 2 - 0.8, body, ha="center", va="center", fontsize=7.8, color="#334155")

    def arrow(x1: float, y1: float, x2: float, y2: float) -> None:
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=13, linewidth=1.5, color="#475569"))

    box(2, 11, 14, 15, "Raw Inputs", "Customer (7 cols):\nRFM, AOV, Country,\nWeekday, Month\n\nTx (8 cols):\nQty, Price, Flags,\nCountry, Wd/Mo/Hr", "#F1F5F9", "#64748B")
    box(21, 23, 21, 8.2, "Numeric Pipeline", "ToFloat64 -> SimpleImputer(median)\n-> [Optional P1-P99 Clip]\n-> Cbrt / Log1p -> Std / Robust / MinMax", "#DBEAFE", "#2563EB")
    box(21, 13.5, 21, 7.6, "Categorical Pipeline", "ToObjectNaN -> SimpleImputer('Unknown')\n-> Grouped OHE (>=1%) | Freq\n| Binary | OOF Smoothed Target", "#DCFCE7", "#16A34A")
    box(21, 4.0, 21, 7.6, "Cyclical & Flags", "Weekday (P=7), Month (P=12),\nHour (P=24) -> Mode Impute -> sin/cos\nFlags -> Constant(0) Impute", "#EDE9FE", "#7C3AED")

    box(48, 10.5, 17, 15.5, "ColumnTransformer", "Combines all branches\nstrictly inside fit()\n\nverbose_feature_names_out\nZero data leakage\nSparse-free dense arrays", "#FEF3C7", "#D97706")
    box(71, 18.8, 26, 10.5, "Model-Specific Pipelines (7)", "Linear/SVM/NN | Distance (KNN)\nTree (RF/XGB/LGBM)\nK-Means Mag | K-Means Personas (+L2)", "#CCFBF1", "#0D9488")
    box(71, 6.2, 26, 9.8, "Verification & Joblib Store", "models/preprocessing/*.joblib\npipeline_manifest.json (SHA-256)\nNaN/None, Unseen, Outlier & Round-Trip", "#FEE2E2", "#DC2626")

    for y_t in (27.1, 17.3, 7.8):
        arrow(16.6, 18.5, 20.4, y_t)
        arrow(42.6, y_t, 47.4, 18.3)
    arrow(65.6, 20.2, 70.4, 24.0)
    arrow(65.6, 16.2, 70.4, 11.2)

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_pipeline_dimensions_and_feature_names(
    verif_df: pd.DataFrame,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart 2: Stacked horizontal bar chart of output dimensions by branch across all 7 pipelines."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, ax = plt.subplots(figsize=(15.4, 5.8))
    fig.suptitle(
        "Sprint 04 (Part 10) — Output Feature Dimensions by Branch (All 7 Fitted Pipelines)",
        fontsize=13.5,
        fontweight="bold",
    )

    y = np.arange(len(verif_df))
    labels = [r.replace("_pipeline", "") for r in verif_df["pipeline"]]
    left = np.zeros(len(verif_df))
    for col, lbl, clr in [
        ("n_numeric", "Numeric", "#2563EB"),
        ("n_categorical", "Categorical", "#16A34A"),
        ("n_cyclical", "Cyclical / Temporal", "#7C3AED"),
        ("n_flags", "Flags", "#D97706"),
    ]:
        vals = verif_df[col].to_numpy(dtype=float)
        ax.barh(y, vals, left=left, color=clr, height=0.58, label=lbl, edgecolor="white")
        left += vals

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.2, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlabel("Output Feature Count (after ColumnTransformer)")
    ax.set_xlim(0, float(left.max()) + 3.2)
    for yi, (_, r) in enumerate(verif_df.iterrows()):
        ax.text(
            r["n_output_cols"] + 0.25, yi,
            f"{int(r['n_input_cols'])} -> {int(r['n_output_cols'])} cols",
            va="center", fontsize=8.5, fontweight="bold", color="#0F172A",
        )
    ax.legend(loc="lower right", frameon=True)
    fig.subplots_adjust(left=0.25, top=0.86)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_pipeline_stress_test_matrix(
    verif_df: pd.DataFrame,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart 3: Binary Pass/Fail verification heatmap across all 7 pipelines & 6 tests."""
    sns.set_theme(style="white", context="notebook")
    check_cols = ["clean_ok", "nan_none_ok", "unseen_cat_ok", "extreme_ok", "names_ok", "joblib_ok"]
    col_labels = ["Clean Test\nTransform", "NaN / None\nImputation", "Unseen\nCategory", "Extreme 10x\nOutlier", "Unique\nFeature Names", "Joblib\nRound-Trip"]
    mat = verif_df[check_cols].astype(int).to_numpy()
    annot = np.where(mat == 1, "PASS", "FAIL")

    fig, ax = plt.subplots(figsize=(14.8, 5.4))
    fig.suptitle(
        "Sprint 04 (Part 10) — Automated Pipeline Verification & Stress-Test Matrix",
        fontsize=13.5,
        fontweight="bold",
    )
    cmap = matplotlib.colors.ListedColormap(["#DC2626", "#16A34A"])
    ax.imshow(mat, cmap=cmap, vmin=0, vmax=1, aspect="auto")

    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_xticklabels(col_labels, fontsize=9.0, fontweight="bold")
    ax.set_yticks(np.arange(len(verif_df)))
    ax.set_yticklabels([p.replace("_pipeline", "") for p in verif_df["pipeline"]], fontsize=9.0, fontweight="bold")

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, annot[i, j], ha="center", va="center", color="white", fontsize=9.4, fontweight="bold")

    # Crisp white cell borders
    ax.set_xticks(np.arange(-0.5, len(col_labels), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(verif_df), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=2.4)
    ax.tick_params(which="minor", bottom=False, left=False)
    fig.subplots_adjust(left=0.25, top=0.84)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_saved_joblib_manifest_summary(
    verif_df: pd.DataFrame,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart 4: Compact summary card of serialized joblib files, sizes, fit rows & hashes."""
    sns.set_theme(style="white", context="notebook")
    fig, ax = plt.subplots(figsize=(16.2, 4.9))
    ax.axis("off")
    fig.suptitle(
        "Sprint 04 (Part 10) — Saved Joblib Preprocessing Artifacts (`models/preprocessing/`)",
        fontsize=13.5,
        fontweight="bold",
        y=0.95,
    )
    rows = [
        [
            f"{r['pipeline']}.joblib",
            r["domain"],
            f"{int(r['fit_rows']):,}",
            f"{int(r['n_input_cols'])} -> {int(r['n_output_cols'])}",
            f"{r['size_kb']:.2f} KB",
            f"{r['roundtrip_max_delta']:.1e}",
            r["sha256_16"],
        ]
        for _, r in verif_df.iterrows()
    ]
    tbl = ax.table(
        cellText=rows,
        colLabels=["Artifact Filename", "Domain", "Fit Rows", "Dims (In->Out)", "File Size", "Reload Delta", "SHA-256 (16)"],
        cellLoc="center",
        loc="center",
        colWidths=[0.28, 0.10, 0.10, 0.12, 0.10, 0.11, 0.19],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.6)
    tbl.scale(1.0, 2.0)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#CBD5E1")
        if r == 0:
            cell.set_facecolor("#0F172A")
            cell.set_text_props(color="white", fontweight="bold")
        elif c == 5:
            cell.set_facecolor("#DCFCE7")
            cell.set_text_props(color="#14532D", fontweight="bold")
        elif c == 0:
            cell.set_facecolor("#F1F5F9")
            cell.set_text_props(color="#0F172A", fontweight="bold")
        else:
            cell.set_facecolor("#F8FAFC")
    fig.subplots_adjust(top=0.87, bottom=0.06)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------
# Report Generator & Master Orchestrator
# ---------------------------------------------------------------------------

def render_part10_report(
    verif_df: pd.DataFrame,
    feat_df: pd.DataFrame,
    manifest: dict[str, Any],
) -> str:
    """Render concise UTF-8 Markdown report for Sprint 04 Part 10."""
    lines = [
        "# Sprint 04 (Part 10) — Scikit-Learn Preprocessing Pipelines & Joblib Manifest",
        "",
        f"- **Generated (UTC):** `{manifest['generated_at_utc']}`",
        f"- **Environment:** `scikit-learn {manifest['sklearn_version']}`, `joblib {manifest['joblib_version']}`, `pandas {manifest['pandas_version']}`, `numpy {manifest['numpy_version']}`",
        f"- **Customer Split Policy:** `{manifest['customer_split_policy']}`",
        f"- **Transaction Split Policy:** `{manifest['transaction_split_policy']}`",
        f"- **All Pipelines Passed Verification:** `{manifest['all_pipelines_passed']}` (`{manifest['n_pipelines_saved']}/7` saved)",
        f"- **End-to-End Model Smoke Test:** `passed={manifest['e2e_smoke_test']['passed']}`, test accuracy=`{manifest['e2e_smoke_test']['test_accuracy']}` ({manifest['e2e_smoke_test']['task']})",
        f"- **Leakage Guard:** {manifest['leakage_note']}",
        "",
        "## 1. Saved Pipelines Verification & Joblib Summary",
        "",
        "| Pipeline | Fit Rows | Dims (In->Out) | Clean | NaN/None | Unseen Cat | Outlier | Names | Joblib | Delta | Size |",
        "| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: |",
    ]
    for _, r in verif_df.iterrows():
        pf = lambda b: "PASS" if b else "FAIL"
        lines.append(
            f"| **{r['pipeline']}** | {int(r['fit_rows']):,} | {int(r['n_input_cols'])}->{int(r['n_output_cols'])} | "
            f"{pf(r['clean_ok'])} | {pf(r['nan_none_ok'])} | {pf(r['unseen_cat_ok'])} | "
            f"{pf(r['extreme_ok'])} | {pf(r['names_ok'])} | {pf(r['joblib_ok'])} | "
            f"{r['roundtrip_max_delta']:.1e} | {r['size_kb']:.2f} KB |"
        )

    lines.extend(["", "## 2. Verified Output Feature Names", ""])
    for pname, grp in feat_df.groupby("pipeline", sort=False):
        names = grp["feature_name"].tolist()
        lines.append(f"- **`{pname}` ({len(names)} cols):** `{names}`")

    lines.append("")
    return "\n".join(lines)


def run_sprint04_pipelines(
    processed_dir: str | Path = "data/processed",
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    report_dir: str | Path = "reports",
    close_figures: bool = True,
) -> dict[str, Path]:
    """Execute full Sprint 04 Part 10 pipeline build, test, visualization & joblib export."""
    proc_dir = Path(processed_dir)
    mod_dir = Path(model_dir)
    rep_dir = Path(report_dir)
    fig_dir = rep_dir / "figures" / "sprint04"
    fig_dir.mkdir(parents=True, exist_ok=True)

    tx_df, cust_df = load_part10_datasets(proc_dir)
    splits = make_leak_free_splits(tx_df, cust_df)
    verif_df, feat_df, manifest = fit_verify_and_save_pipelines(splits, model_dir=mod_dir)

    paths: dict[str, Path] = {
        "verif_parquet": proc_dir / "sprint04_pipeline_verification.parquet",
        "feat_parquet": proc_dir / "sprint04_pipeline_feature_names.parquet",
        "manifest_json": mod_dir / "pipeline_manifest.json",
        "fig_arch": fig_dir / "s04_46_pipeline_architecture_blueprint.png",
        "fig_dims": fig_dir / "s04_47_pipeline_dimensions_and_feature_names.png",
        "fig_stress": fig_dir / "s04_48_pipeline_stress_test_matrix.png",
        "fig_manifest": fig_dir / "s04_49_saved_joblib_manifest_summary.png",
        "report_json": rep_dir / "sprint04_pipelines_report.json",
        "report_md": rep_dir / "sprint04_pipelines_report.md",
    }
    for spec in get_pipeline_registry():
        paths[spec["name"]] = mod_dir / f"{spec['name']}.joblib"

    verif_df.to_parquet(paths["verif_parquet"], index=False)
    feat_df.to_parquet(paths["feat_parquet"], index=False)

    f1 = plot_pipeline_architecture_blueprint(paths["fig_arch"])
    f2 = plot_pipeline_dimensions_and_feature_names(verif_df, paths["fig_dims"])
    f3 = plot_pipeline_stress_test_matrix(verif_df, paths["fig_stress"])
    f4 = plot_saved_joblib_manifest_summary(verif_df, paths["fig_manifest"])
    if close_figures:
        for fig in (f1, f2, f3, f4):
            plt.close(fig)

    payload = {
        "manifest": manifest,
        "verification_matrix": verif_df.to_dict(orient="records"),
        "feature_names_table": feat_df.to_dict(orient="records"),
    }
    paths["report_json"].write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    paths["report_md"].write_text(render_part10_report(verif_df, feat_df, manifest), encoding="utf-8")

    logger.info("Sprint 04 Part 10 complete: %d joblib pipelines saved to %s", manifest["n_pipelines_saved"], mod_dir)
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build, verify & save Sprint 04 Part 10 sklearn pipelines.")
    parser.add_argument("--processed-dir", type=str, default="data/processed")
    parser.add_argument("--model-dir", type=str, default="models/preprocessing")
    parser.add_argument("--report-dir", type=str, default="reports")
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()
    run_sprint04_pipelines(
        processed_dir=args.processed_dir,
        model_dir=args.model_dir,
        report_dir=args.report_dir,
    )
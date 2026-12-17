"""
Sprint 04 (Part 09) — Feature-Specific Preprocessing Rules, Alternative
Comparisons & Reusable ColumnTransformer Pipelines for RetailPulse.

Covers all 10 Checklist Features:
  1. Recency              -> Transformation & scaling
  2. Frequency            -> Log1p & scaling
  3. Monetary             -> Log1p & robust scaling
  4. Average Order Value  -> Transformation & scaling
  5. Quantity             -> Outlier investigation & transformation
  6. UnitPrice            -> Outlier investigation & scaling
  7. Country              -> One-hot vs. grouped OHE vs. freq / binary / OOF target
  8. InvoiceDate          -> Date/time feature extraction
  9. Weekday              -> Integer vs. one-hot vs. cyclical (sin/cos)
 10. Month                -> Integer vs. one-hot vs. cyclical (sin/cos)

Reads:
  - data/processed/transactions_normalized.parquet
  - data/processed/customers_normalized.parquet

Generates:
  - data/processed/transactions_feature_specific.parquet
  - data/processed/customers_feature_specific.parquet
  - data/processed/sprint04_feature_specific_rulebook.parquet
  - data/processed/sprint04_numeric_alternatives.parquet
  - data/processed/sprint04_tx_outlier_investigation.parquet
  - data/processed/sprint04_country_encoding_benchmark.parquet
  - data/processed/sprint04_temporal_encoding_benchmark.parquet
  - reports/figures/sprint04/s04_40_rfm_aov_feature_alternatives.png
  - reports/figures/sprint04/s04_41_quantity_unitprice_investigation.png
  - reports/figures/sprint04/s04_42_country_encoding_comparison.png
  - reports/figures/sprint04/s04_43_invoicedate_extracted_features.png
  - reports/figures/sprint04/s04_44_weekday_month_cyclical_vs_ohe.png
  - reports/figures/sprint04/s04_45_feature_specific_rulebook_matrix.png
  - reports/sprint04_feature_specific_report.json
  - reports/sprint04_feature_specific_report.md
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    MinMaxScaler,
    Normalizer,
    OneHotEncoder,
    PowerTransformer,
    RobustScaler,
    StandardScaler,
)
from sklearn.tree import DecisionTreeClassifier

from src.preprocessing.distribution_comparison import PercentileClipper

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Reusable Picklable Leak-Free Transformers (for Sprint 05 Pipelines)
# ---------------------------------------------------------------------------

def _log1p_nonneg(X: Any) -> np.ndarray:
    return np.log1p(np.clip(np.asarray(X, dtype=np.float64), 0.0, None))


def _cbrt_nonneg(X: Any) -> np.ndarray:
    return np.cbrt(np.clip(np.asarray(X, dtype=np.float64), 0.0, None))


class CyclicalEncoder(BaseEstimator, TransformerMixin):
    """Map periodic integer/float features to [sin, cos] pairs on the unit circle."""

    def __init__(self, period: float = 7.0, offset: float = 0.0) -> None:
        self.period = period
        self.offset = offset
        self.feature_names_in_: np.ndarray | None = None
        self.n_features_in_: int = 0

    def fit(self, X: Any, y: Any = None) -> "CyclicalEncoder":
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(list(X.columns), dtype=object)
        arr = np.asarray(X, dtype=np.float64)
        self.n_features_in_ = 1 if arr.ndim == 1 else arr.shape[1]
        return self

    def transform(self, X: Any) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        angles = 2.0 * np.pi * ((arr - self.offset) % self.period) / self.period
        cols = []
        for j in range(arr.shape[1]):
            cols.append(np.sin(angles[:, j]))
            cols.append(np.cos(angles[:, j]))
        return np.column_stack(cols)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        names = (
            list(input_features)
            if input_features is not None
            else (
                list(self.feature_names_in_)
                if self.feature_names_in_ is not None
                else [f"x{i}" for i in range(self.n_features_in_)]
            )
        )
        out = []
        for nm in names:
            out.extend([f"{nm}_sin", f"{nm}_cos"])
        return np.asarray(out, dtype=object)


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Leak-free category relative frequency encoder (unseen -> 0.0)."""

    def __init__(self) -> None:
        self.freq_map_: dict[str, float] = {}
        self.n_features_in_: int = 1

    def fit(self, X: Any, y: Any = None) -> "FrequencyEncoder":
        s = pd.Series(np.asarray(X).ravel()).fillna("__MISSING__").astype(str)
        self.freq_map_ = (s.value_counts(normalize=True)).to_dict()
        self.n_features_in_ = 1
        return self

    def transform(self, X: Any) -> np.ndarray:
        s = pd.Series(np.asarray(X).ravel()).fillna("__MISSING__").astype(str)
        return s.map(self.freq_map_).fillna(0.0).to_numpy(dtype=np.float64).reshape(-1, 1)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        base = list(input_features)[0] if input_features is not None else "cat"
        return np.asarray([f"{base}_freq"], dtype=object)


class BinaryEncoder(BaseEstimator, TransformerMixin):
    """Compact leak-free binary bit encoder (code 0 reserved for unseen/missing)."""

    def __init__(self) -> None:
        self.code_map_: dict[str, int] = {}
        self.n_bits_: int = 1
        self.n_features_in_: int = 1

    def fit(self, X: Any, y: Any = None) -> "BinaryEncoder":
        s = pd.Series(np.asarray(X).ravel()).fillna("__MISSING__").astype(str)
        vocab = sorted(s.unique().tolist())
        self.code_map_ = {val: idx + 1 for idx, val in enumerate(vocab)}
        self.n_bits_ = max(1, int(np.ceil(np.log2(len(vocab) + 2))))
        self.n_features_in_ = 1
        return self

    def transform(self, X: Any) -> np.ndarray:
        s = pd.Series(np.asarray(X).ravel()).fillna("__MISSING__").astype(str)
        codes = s.map(self.code_map_).fillna(0).to_numpy(dtype=np.int64)
        bits = [((codes >> b) & 1).astype(np.float64) for b in range(self.n_bits_)]
        return np.column_stack(bits)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        base = list(input_features)[0] if input_features is not None else "cat"
        return np.asarray([f"{base}_bin_{b}" for b in range(self.n_bits_)], dtype=object)


class SmoothedTargetEncoder(BaseEstimator, TransformerMixin):
    """Leak-free smoothed target encoder fit strictly on training fold."""

    def __init__(self, smoothing: float = 10.0) -> None:
        self.smoothing = smoothing
        self.global_mean_: float = 0.0
        self.target_map_: dict[str, float] = {}
        self.n_features_in_: int = 1

    def fit(self, X: Any, y: Any = None) -> "SmoothedTargetEncoder":
        if y is None:
            raise ValueError("SmoothedTargetEncoder requires target y during fit.")
        s = pd.Series(np.asarray(X).ravel()).fillna("__MISSING__").astype(str)
        yv = pd.Series(np.asarray(y, dtype=np.float64))
        self.global_mean_ = float(yv.mean())
        df = pd.DataFrame({"k": s.values, "y": yv.values})
        agg = df.groupby("k")["y"].agg(["count", "mean"])
        smooth = (agg["count"] * agg["mean"] + self.smoothing * self.global_mean_) / (agg["count"] + self.smoothing)
        self.target_map_ = smooth.to_dict()
        self.n_features_in_ = 1
        return self

    def transform(self, X: Any) -> np.ndarray:
        s = pd.Series(np.asarray(X).ravel()).fillna("__MISSING__").astype(str)
        out = s.map(self.target_map_).fillna(self.global_mean_).to_numpy(dtype=np.float64)
        return out.reshape(-1, 1)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        base = list(input_features)[0] if input_features is not None else "cat"
        return np.asarray([f"{base}_oof_target"], dtype=object)


# ---------------------------------------------------------------------------
# Feature-Specific Pipeline Factories (Zero Leakage, Sprint 05 Ready)
# ---------------------------------------------------------------------------

def build_customer_feature_pipeline(model_family: str = "linear") -> ColumnTransformer:
    """
    Build reusable leak-free ColumnTransformer implementing Sprint 04 Part 09
    feature-specific rules for Customer modeling:
      Columns expected:
        ['recency_days', 'purchase_frequency', 'monetary_value_gbp',
         'aov_gbp', 'primary_country', 'last_weekday', 'last_month']
    """
    family = model_family.lower()
    log_fn = FunctionTransformer(_log1p_nonneg, validate=False, feature_names_out="one-to-one")
    cbrt_fn = FunctionTransformer(_cbrt_nonneg, validate=False, feature_names_out="one-to-one")

    if family in ("linear", "svm", "neural", "distance"):
        scaler_std = MinMaxScaler() if family == "distance" else StandardScaler()
        return ColumnTransformer(
            transformers=[
                ("recency", Pipeline([("tx", cbrt_fn), ("sc", scaler_std)]), ["recency_days"]),
                ("frequency", Pipeline([("tx", log_fn), ("sc", scaler_std)]), ["purchase_frequency"]),
                ("monetary", Pipeline([("tx", log_fn), ("sc", RobustScaler())]), ["monetary_value_gbp"]),
                ("aov", Pipeline([("tx", log_fn), ("sc", scaler_std)]), ["aov_gbp"]),
                ("country", OneHotEncoder(min_frequency=0.01, sparse_output=False, handle_unknown="infrequent_if_exist"), ["primary_country"]),
                ("weekday_cyc", CyclicalEncoder(period=7.0, offset=0.0), ["last_weekday"]),
                ("month_cyc", CyclicalEncoder(period=12.0, offset=1.0), ["last_month"]),
            ],
            remainder="drop",
            verbose_feature_names_out=True,
        )

    if family == "tree":
        return ColumnTransformer(
            transformers=[
                ("numeric_raw", "passthrough", ["recency_days", "purchase_frequency", "monetary_value_gbp", "aov_gbp"]),
                ("country_freq", FrequencyEncoder(), ["primary_country"]),
                ("temporal_raw", "passthrough", ["last_weekday", "last_month"]),
            ],
            remainder="drop",
            verbose_feature_names_out=True,
        )

    if family in ("kmeans_magnitude", "kmeans_personas"):
        rfm_steps = [
            ("recency", Pipeline([("tx", cbrt_fn), ("sc", StandardScaler())]), ["recency_days"]),
            ("frequency", Pipeline([("tx", log_fn), ("sc", StandardScaler())]), ["purchase_frequency"]),
            ("monetary", Pipeline([("tx", log_fn), ("sc", RobustScaler())]), ["monetary_value_gbp"]),
        ]
        ct = ColumnTransformer(transformers=rfm_steps, remainder="drop", verbose_feature_names_out=True)
        if family == "kmeans_personas":
            return ColumnTransformer(
                transformers=[
                    (
                        "rfm_spherical",
                        Pipeline([("base", ct), ("l2", Normalizer(norm="l2"))]),
                        ["recency_days", "purchase_frequency", "monetary_value_gbp"],
                    )
                ],
                remainder="drop",
                verbose_feature_names_out=True,
            )
        return ct

    raise ValueError(f"Unknown model_family='{model_family}'. Use linear/distance/tree/kmeans_magnitude/kmeans_personas.")


def build_transaction_feature_pipeline(model_family: str = "linear") -> ColumnTransformer:
    """
    Build reusable leak-free ColumnTransformer for Transaction-level modeling:
      Columns expected:
        ['net_quantity_raw', 'unit_price_raw', 'country_norm', 'fs_weekday', 'fs_month']
    """
    family = model_family.lower()
    log_fn = FunctionTransformer(_log1p_nonneg, validate=False, feature_names_out="one-to-one")

    if family in ("linear", "svm", "neural", "distance"):
        return ColumnTransformer(
            transformers=[
                ("qty", Pipeline([("clip", PercentileClipper(0.01, 0.99)), ("tx", log_fn), ("sc", StandardScaler())]), ["net_quantity_raw"]),
                ("unit_price", Pipeline([("clip", PercentileClipper(0.01, 0.99)), ("tx", log_fn), ("sc", RobustScaler())]), ["unit_price_raw"]),
                ("country", OneHotEncoder(min_frequency=0.01, sparse_output=False, handle_unknown="infrequent_if_exist"), ["country_norm"]),
                ("weekday_cyc", CyclicalEncoder(period=7.0, offset=0.0), ["fs_weekday"]),
                ("month_cyc", CyclicalEncoder(period=12.0, offset=1.0), ["fs_month"]),
            ],
            remainder="drop",
            verbose_feature_names_out=True,
        )

    if family == "tree":
        return ColumnTransformer(
            transformers=[
                ("numeric_raw", "passthrough", ["net_quantity_raw", "unit_price_raw"]),
                ("country_freq", FrequencyEncoder(), ["country_norm"]),
                ("temporal_raw", "passthrough", ["fs_weekday", "fs_month"]),
            ],
            remainder="drop",
            verbose_feature_names_out=True,
        )

    raise ValueError(f"Unknown model_family='{model_family}'. Use linear/distance/tree.")


# ---------------------------------------------------------------------------
# Data Loading & Date/Time Feature Extraction
# ---------------------------------------------------------------------------

def _resolve_country_col(df: pd.DataFrame) -> str:
    for cand in ("country_norm", "country", "Country"):
        if cand in df.columns:
            return cand
    return "__missing_country__"


def _safe_skew(arr: np.ndarray) -> float:
    clean = arr[np.isfinite(arr)]
    if len(clean) < 3 or float(np.std(clean)) < 1e-12:
        return 0.0
    return float(stats.skew(clean, bias=False))


def _sd_iqr_ratio(arr: np.ndarray) -> float:
    clean = arr[np.isfinite(arr)]
    if len(clean) < 4:
        return np.nan
    q25, q75 = np.quantile(clean, [0.25, 0.75])
    iqr = float(q75 - q25)
    return round(float(np.std(clean, ddof=0) / iqr), 3) if iqr > 1e-9 else np.nan


def _time_of_day_bucket(hours: pd.Series) -> pd.Series:
    return np.select(
        [hours < 6, hours < 12, hours < 18],
        ["night", "morning", "afternoon"],
        default="evening",
    )


def extract_invoicedate_features(tx_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Extract clean, Pandas-4-safe calendar, elapsed & cyclical features from InvoiceDate."""
    tx = tx_df.copy()
    dt = pd.to_datetime(tx["invoice_date"])
    min_dt = dt.min()

    weekday = dt.dt.day_of_week.astype(np.int8)
    month = dt.dt.month.astype(np.int8)
    hour = dt.dt.hour.astype(np.int8)

    added: list[str] = []
    feature_map = {
        "fs_year": dt.dt.year.astype(np.int16),
        "fs_quarter": dt.dt.quarter.astype(np.int8),
        "fs_month": month,
        "fs_day": dt.dt.day.astype(np.int8),
        "fs_weekday": weekday,
        "fs_day_of_year": dt.dt.day_of_year.astype(np.int16),
        "fs_week_of_year": dt.dt.isocalendar().week.astype(np.int16),
        "fs_hour": hour,
        "fs_is_weekend": (weekday >= 5).astype(np.int8),
        "fs_is_month_start": dt.dt.is_month_start.astype(np.int8),
        "fs_is_month_end": dt.dt.is_month_end.astype(np.int8),
        "fs_days_since_start": ((dt - min_dt).dt.total_seconds() / 86400.0).astype(np.float32),
        "fs_time_of_day": pd.Series(_time_of_day_bucket(hour), index=tx.index, dtype="object"),
        "fs_weekday_sin": np.sin(2.0 * np.pi * weekday.astype(np.float32) / 7.0).astype(np.float32),
        "fs_weekday_cos": np.cos(2.0 * np.pi * weekday.astype(np.float32) / 7.0).astype(np.float32),
        "fs_month_sin": np.sin(2.0 * np.pi * (month.astype(np.float32) - 1.0) / 12.0).astype(np.float32),
        "fs_month_cos": np.cos(2.0 * np.pi * (month.astype(np.float32) - 1.0) / 12.0).astype(np.float32),
        "fs_hour_sin": np.sin(2.0 * np.pi * hour.astype(np.float32) / 24.0).astype(np.float32),
        "fs_hour_cos": np.cos(2.0 * np.pi * hour.astype(np.float32) / 24.0).astype(np.float32),
    }
    for col, vals in feature_map.items():
        if col not in tx.columns:
            tx[col] = vals
            added.append(col)

    audit = {
        "invoice_date_min": dt.min().isoformat(),
        "invoice_date_max": dt.max().isoformat(),
        "date_span_days": round(float((dt.max() - dt.min()).total_seconds() / 86400.0), 2),
        "missing_invoice_date": int(dt.isna().sum()),
        "n_extracted_cols_added": len(added),
        "extracted_cols": added,
        "hour_range": [int(hour.min()), int(hour.max())],
        "weekday_nunique": int(weekday.nunique()),
        "month_nunique": int(month.nunique()),
    }
    return tx, audit


def load_part09_datasets(
    processed_dir: str | Path = "data/processed",
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load Part 07 normalized tables and prepare InvoiceDate, Country, and AOV helpers."""
    proc = Path(processed_dir)
    tx_path = proc / "transactions_normalized.parquet"
    cust_path = proc / "customers_normalized.parquet"
    if not tx_path.exists() or not cust_path.exists():
        raise FileNotFoundError(f"Expected {tx_path} and {cust_path}. Run Sprint 04 Part 07 first.")

    tx = pd.read_parquet(tx_path)
    cust = pd.read_parquet(cust_path)
    tx["invoice_date"] = pd.to_datetime(tx["invoice_date"])

    if "is_non_merchandise" not in tx.columns:
        tx["is_non_merchandise"] = False
    ccol = _resolve_country_col(tx)
    if ccol == "__missing_country__":
        tx["country_norm"] = "Unknown"
    elif ccol != "country_norm":
        tx["country_norm"] = tx[ccol].fillna("Unknown").astype(str).str.strip()
    else:
        tx["country_norm"] = tx["country_norm"].fillna("Unknown").astype(str).str.strip()

    tx, date_audit = extract_invoicedate_features(tx)

    if "aov_gbp" not in cust.columns:
        cust["aov_gbp"] = cust["monetary_value_gbp"] / cust["purchase_frequency"].clip(lower=1)

    # Derive customer primary_country, last_weekday, last_month safely
    valid_cust_tx = tx[(~tx["is_non_merchandise"]) & (tx["net_quantity_raw"] > 0) & (tx["customer_id"].notna())]
    if len(valid_cust_tx) > 0:
        last_rows = (
            valid_cust_tx.sort_values("invoice_date")
            .groupby("customer_id", as_index=False)
            .last()[["customer_id", "country_norm", "fs_weekday", "fs_month"]]
            .rename(columns={"country_norm": "_pc", "fs_weekday": "_lw", "fs_month": "_lm"})
        )
        cust = cust.merge(last_rows, on="customer_id", how="left")
        if "primary_country" not in cust.columns:
            cust["primary_country"] = cust["_pc"].fillna("Unknown")
        if "last_weekday" not in cust.columns:
            cust["last_weekday"] = cust["_lw"].fillna(0).astype(np.int8)
        if "last_month" not in cust.columns:
            cust["last_month"] = cust["_lm"].fillna(1).astype(np.int8)
        cust = cust.drop(columns=["_pc", "_lw", "_lm"])
    else:
        cust["primary_country"] = "Unknown"
        cust["last_weekday"] = np.int8(0)
        cust["last_month"] = np.int8(1)

    return tx, cust, date_audit


# ---------------------------------------------------------------------------
# Per-Feature Alternative Evaluations
# ---------------------------------------------------------------------------

def evaluate_numeric_feature_alternatives(
    cust_df: pd.DataFrame,
    tx_df: pd.DataFrame,
    horizon_days: int = 180,
    n_splits: int = 5,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict[str, dict[str, np.ndarray]]]:
    """Compare alternative transform+scale combinations per customer feature (RFM + AOV)."""
    # Build leak-free 180d temporal labels for univariate signal check
    active = tx_df[
        (~tx_df["is_non_merchandise"])
        & (tx_df["net_quantity_raw"] > 0)
        & (tx_df["unit_price_raw"] > 0)
        & (tx_df["customer_id"].notna())
    ]
    cutoff = active["invoice_date"].max() - pd.Timedelta(days=horizon_days)
    hist = active[active["invoice_date"] < cutoff]
    future_buyers = set(active[active["invoice_date"] >= cutoff]["customer_id"].unique())
    has_cv = False
    hist_feats = pd.DataFrame()
    if len(hist) >= 40:
        hist_feats = (
            hist.groupby("customer_id", as_index=False)
            .agg(
                last_dt=("invoice_date", "max"),
                purchase_frequency=("invoice_no", "nunique"),
                monetary_value_gbp=("net_line_revenue_raw", "sum"),
            )
        )
        hist_feats["recency_days"] = ((cutoff - hist_feats["last_dt"]).dt.total_seconds() / 86400.0).clip(lower=0.0)
        hist_feats["aov_gbp"] = hist_feats["monetary_value_gbp"] / hist_feats["purchase_frequency"].clip(lower=1)
        y_h = hist_feats["customer_id"].isin(future_buyers).astype(int).to_numpy()
        has_cv = len(np.unique(y_h)) == 2 and int(np.bincount(y_h).min()) >= n_splits

    log_fn = FunctionTransformer(_log1p_nonneg, validate=False)
    cbrt_fn = FunctionTransformer(_cbrt_nonneg, validate=False)
    sqrt_fn = FunctionTransformer(lambda X: np.sqrt(np.clip(np.asarray(X, dtype=np.float64), 0.0, None)), validate=False)

    specs: dict[str, tuple[str, list[tuple[str, list[tuple[str, Any]]]]]] = {
        "Recency": (
            "recency_days",
            [
                ("Raw", []),
                ("Sqrt + Std", [("tx", sqrt_fn), ("sc", StandardScaler())]),
                ("Cbrt + Std [SEL]", [("tx", cbrt_fn), ("sc", StandardScaler())]),
                ("Log1p + Std", [("tx", log_fn), ("sc", StandardScaler())]),
                ("Yeo-Johnson + Std", [("tx", PowerTransformer(method="yeo-johnson", standardize=True))]),
                ("Cbrt + Robust", [("tx", cbrt_fn), ("sc", RobustScaler())]),
            ],
        ),
        "Frequency": (
            "purchase_frequency",
            [
                ("Raw", []),
                ("Log1p + Std [SEL]", [("tx", log_fn), ("sc", StandardScaler())]),
                ("Log1p + MinMax", [("tx", log_fn), ("sc", MinMaxScaler())]),
                ("Log1p + Robust", [("tx", log_fn), ("sc", RobustScaler())]),
                ("Box-Cox + Std", [("tx", PowerTransformer(method="box-cox", standardize=True))]),
            ],
        ),
        "Monetary": (
            "monetary_value_gbp",
            [
                ("Raw", []),
                ("Log1p + Std", [("tx", log_fn), ("sc", StandardScaler())]),
                ("Log1p + Robust [SEL]", [("tx", log_fn), ("sc", RobustScaler())]),
                ("P1-P99 + Log1p + Robust", [("clip", PercentileClipper(0.01, 0.99)), ("tx", log_fn), ("sc", RobustScaler())]),
                ("Box-Cox + Robust", [("tx", PowerTransformer(method="box-cox", standardize=False)), ("sc", RobustScaler())]),
            ],
        ),
        "AOV": (
            "aov_gbp",
            [
                ("Raw", []),
                ("Sqrt + Std", [("tx", sqrt_fn), ("sc", StandardScaler())]),
                ("Log1p + Std [SEL]", [("tx", log_fn), ("sc", StandardScaler())]),
                ("Log1p + Robust", [("tx", log_fn), ("sc", RobustScaler())]),
                ("Yeo-Johnson + Std", [("tx", PowerTransformer(method="yeo-johnson", standardize=True))]),
            ],
        ),
    }

    rows: list[dict[str, Any]] = []
    plot_cache: dict[str, dict[str, np.ndarray]] = {}
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    for label, (col, options) in specs.items():
        full_x = cust_df[col].fillna(0.0).clip(lower=1e-6 if col != "recency_days" else 0.0).to_numpy(dtype=np.float64).reshape(-1, 1)
        plot_cache[label] = {}
        for opt_name, steps in options:
            # Handle Box-Cox positive requirement
            x_safe = np.clip(full_x, 1e-6, None) if "Box-Cox" in opt_name else full_x
            arr = (Pipeline(steps).fit_transform(x_safe) if steps else x_safe).ravel()
            sk = _safe_skew(arr)
            sd_iqr = _sd_iqr_ratio(arr)
            outlier_z3 = float(np.mean(np.abs((arr - np.mean(arr)) / max(np.std(arr), 1e-12)) > 3.0) * 100.0)
            plot_cache[label][opt_name] = arr

            lr_auc = np.nan
            knn_auc = np.nan
            if has_cv:
                xh = hist_feats[col].clip(lower=1e-6 if col != "recency_days" else 0.0).to_numpy(dtype=np.float64).reshape(-1, 1)
                xh_safe = np.clip(xh, 1e-6, None) if "Box-Cox" in opt_name else xh
                pipe_lr = Pipeline(steps + [("m", LogisticRegression(max_iter=1000, random_state=random_state))])
                pipe_knn = Pipeline(steps + [("m", KNeighborsClassifier(n_neighbors=15))])
                lr_auc = float(np.mean(cross_validate(pipe_lr, xh_safe, y_h, cv=cv, scoring="roc_auc")["test_score"]))
                knn_auc = float(np.mean(cross_validate(pipe_knn, xh_safe, y_h, cv=cv, scoring="roc_auc")["test_score"]))

            rows.append(
                {
                    "feature": label,
                    "option": opt_name,
                    "min": round(float(np.min(arr)), 3),
                    "median": round(float(np.median(arr)), 3),
                    "mean": round(float(np.mean(arr)), 3),
                    "std": round(float(np.std(arr)), 3),
                    "max": round(float(np.max(arr)), 3),
                    "skewness": round(sk, 3),
                    "sd_to_iqr": sd_iqr,
                    "pct_abs_z_gt3": round(outlier_z3, 2),
                    "uni_lr_auc": round(lr_auc, 4) if np.isfinite(lr_auc) else np.nan,
                    "uni_knn_auc": round(knn_auc, 4) if np.isfinite(knn_auc) else np.nan,
                    "is_finite": bool(np.isfinite(arr).all()),
                }
            )
    return pd.DataFrame(rows), plot_cache


def investigate_quantity_and_unit_price(
    tx_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Deep outlier investigation & transform/scale comparison for Quantity & UnitPrice."""
    merch = tx_df[~tx_df["is_non_merchandise"]]
    pos = merch[(merch["net_quantity_raw"] > 0) & (merch["unit_price_raw"] > 0)]

    n_returns = int((merch["net_quantity_raw"] < 0).sum())
    n_zero_price = int((merch["unit_price_raw"] <= 0).sum())

    rows: list[dict[str, Any]] = []
    meta: dict[str, dict[str, Any]] = {}

    for label, col in [("Quantity", "net_quantity_raw"), ("UnitPrice", "unit_price_raw")]:
        raw = pos[col].to_numpy(dtype=np.float64)
        q25, q50, q75, q99, q995 = np.quantile(raw, [0.25, 0.50, 0.75, 0.99, 0.995])
        iqr_hi = float(q75 + 1.5 * (q75 - q25))
        z_hi = float(np.mean(raw) + 3.0 * np.std(raw))
        raw_sum = max(float(np.sum(raw)), 1e-9)

        meta[label] = {
            "n_positive_merch": int(len(raw)),
            "n_returns_excluded_from_pos": n_returns if label == "Quantity" else 0,
            "n_nonpos_price_excluded": n_zero_price if label == "UnitPrice" else 0,
            "iqr_upper_fence": round(iqr_hi, 2),
            "p99_fence": round(float(q99), 2),
            "p995_fence": round(float(q995), 2),
            "z3_upper_fence": round(z_hi, 2),
            "pct_above_iqr": round(float(np.mean(raw > iqr_hi) * 100.0), 2),
            "pct_above_p99": round(float(np.mean(raw > q99) * 100.0), 2),
            "pct_above_z3": round(float(np.mean(raw > z_hi) * 100.0), 2),
            "median": round(float(q50), 2),
            "max": round(float(np.max(raw)), 2),
        }

        w99 = PercentileClipper(0.01, 0.99).fit_transform(raw)
        w995 = PercentileClipper(0.005, 0.995).fit_transform(raw)
        iqr_c = np.clip(raw, 0.0, iqr_hi)
        v_log = np.log1p(raw)
        w99_log = np.log1p(w99)
        log_std = StandardScaler().fit_transform(v_log.reshape(-1, 1)).ravel()
        log_rob = RobustScaler().fit_transform(v_log.reshape(-1, 1)).ravel()
        w99_log_rob = RobustScaler().fit_transform(w99_log.reshape(-1, 1)).ravel()
        raw_rob = RobustScaler().fit_transform(raw.reshape(-1, 1)).ravel()

        variants = [
            ("0. Raw", raw, 100.0, 0.0),
            ("1. Raw + RobustScaler", raw_rob, 100.0, 0.0),
            ("2. IQR Cap (1.5x)", iqr_c, float(np.sum(iqr_c) / raw_sum * 100.0), float(np.mean(np.abs(iqr_c - raw) > 1e-9) * 100.0)),
            ("3. Winsor (P1-P99)", w99, float(np.sum(w99) / raw_sum * 100.0), float(np.mean(np.abs(w99 - raw) > 1e-9) * 100.0)),
            ("4. Winsor (P0.5-P99.5)", w995, float(np.sum(w995) / raw_sum * 100.0), float(np.mean(np.abs(w995 - raw) > 1e-9) * 100.0)),
            ("5. Log1p (No Cap)", v_log, 100.0, 0.0),
            ("6. P1-P99 + Log1p", w99_log, float(np.sum(w99) / raw_sum * 100.0), float(np.mean(np.abs(w99 - raw) > 1e-9) * 100.0)),
            ("7. Log1p + Standard", log_std, 100.0, 0.0),
            ("8. Log1p + Robust", log_rob, 100.0, 0.0),
            ("9. P1-P99 + Log1p + Robust", w99_log_rob, float(np.sum(w99) / raw_sum * 100.0), float(np.mean(np.abs(w99 - raw) > 1e-9) * 100.0)),
        ]
        for v_name, arr, sum_ret, cap_pct in variants:
            rows.append(
                {
                    "feature": label,
                    "variant": v_name,
                    "rows_capped_pct": round(cap_pct, 2),
                    "min": round(float(np.min(arr)), 3),
                    "median": round(float(np.median(arr)), 3),
                    "mean": round(float(np.mean(arr)), 3),
                    "std": round(float(np.std(arr)), 3),
                    "max": round(float(np.max(arr)), 3),
                    "skewness": round(_safe_skew(arr), 3),
                    "sd_to_iqr": _sd_iqr_ratio(arr),
                    "sum_retained_pct": round(sum_ret, 2),
                }
            )
    return pd.DataFrame(rows), meta


def analyze_country_encoding_alternatives(
    tx_df: pd.DataFrame,
    horizon_days: int = 180,
    n_splits: int = 5,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Compare Country encodings (Full OHE, Grouped OHE, Frequency, Binary, OOF Target)."""
    active = tx_df[(~tx_df["is_non_merchandise"]) & (tx_df["net_quantity_raw"] > 0)].copy()
    vc = active["country_norm"].value_counts()
    top_countries = vc.head(10).reset_index()
    top_countries.columns = ["country", "n_rows"]
    top_countries["share_pct"] = (top_countries["n_rows"] / len(active) * 100.0).round(2)

    rare_lt_1pct = int((vc / len(active) < 0.01).sum())
    stats_meta = {
        "n_unique_countries": int(vc.shape[0]),
        "top_country": str(vc.index[0]),
        "top_country_share_pct": round(float(vc.iloc[0] / len(active) * 100.0), 2),
        "countries_lt_1pct": rare_lt_1pct,
        "countries_ge_1pct": int(vc.shape[0] - rare_lt_1pct),
    }

    # Customer-level leak-free CV benchmark (primary_country -> 180d repeat purchase)
    cust_tx = active[active["customer_id"].notna()]
    cutoff = cust_tx["invoice_date"].max() - pd.Timedelta(days=horizon_days)
    hist = cust_tx[cust_tx["invoice_date"] < cutoff]
    future_buyers = set(cust_tx[cust_tx["invoice_date"] >= cutoff]["customer_id"].unique())
    rows: list[dict[str, Any]] = []

    if len(hist) >= 40:
        c_df = (
            hist.sort_values("invoice_date")
            .groupby("customer_id", as_index=False)
            .last()[["customer_id", "country_norm"]]
        )
        X_c = c_df[["country_norm"]]
        y_c = c_df["customer_id"].isin(future_buyers).astype(int).to_numpy()
        if len(np.unique(y_c)) == 2 and int(np.bincount(y_c).min()) >= n_splits:
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
            encoders = [
                ("Full One-Hot", OneHotEncoder(sparse_output=False, handle_unknown="ignore")),
                ("Grouped OHE (>=1%) [SEL]", OneHotEncoder(min_frequency=0.01, sparse_output=False, handle_unknown="infrequent_if_exist")),
                ("Frequency Encoding", FrequencyEncoder()),
                ("Binary Encoding", BinaryEncoder()),
                ("OOF Smoothed Target", SmoothedTargetEncoder(smoothing=10.0)),
            ]
            for e_name, enc in encoders:
                # Fit once on full X_c strictly to inspect output column dimensionality
                enc_dim = int(enc.fit_transform(X_c, y_c).shape[1])
                pipe = Pipeline([("enc", enc), ("lr", LogisticRegression(max_iter=1000, random_state=random_state))])
                sc = cross_validate(pipe, X_c, y_c, cv=cv, scoring="roc_auc")["test_score"]
                rows.append(
                    {
                        "encoding": e_name,
                        "output_cols": enc_dim,
                        "cv_roc_auc": round(float(np.mean(sc)), 4),
                        "cv_roc_auc_std": round(float(np.std(sc)), 4),
                        "unseen_safe": True,
                        "best_for": (
                            "Linear / Neural / SVM" if "Grouped" in e_name
                            else "Trees / GBDT" if "Frequency" in e_name or "Target" in e_name
                            else "Compact high-card trees" if "Binary" in e_name
                            else "Baseline (sparse rare cols)"
                        ),
                    }
                )
    return pd.DataFrame(rows), top_countries, stats_meta


def analyze_temporal_encoding_alternatives(
    tx_df: pd.DataFrame,
    sample_size: int = 60000,
    n_splits: int = 5,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compare Integer vs. One-Hot vs. Cyclical (sin/cos) for Weekday & Month."""
    active = tx_df[
        (~tx_df["is_non_merchandise"])
        & (tx_df["net_quantity_raw"] > 0)
        & (tx_df["unit_price_raw"] > 0)
    ]
    rng = np.random.default_rng(random_state)
    idx = rng.choice(len(active), size=min(sample_size, len(active)), replace=False)
    sub = active.iloc[idx]
    y_t = (sub["net_line_revenue_raw"] > sub["net_line_revenue_raw"].median()).astype(int).to_numpy()
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    rows: list[dict[str, Any]] = []
    geom_meta: dict[str, Any] = {}

    for label, col, period, offset, a_end, b_start, b_next in [
        ("Weekday", "fs_weekday", 7.0, 0.0, 6.0, 0.0, 1.0),
        ("Month", "fs_month", 12.0, 1.0, 12.0, 1.0, 2.0),
    ]:
        # Wrap-around Euclidean jump ratio: d(end, start) / d(start, next)
        raw_ratio = abs(a_end - b_start) / abs(b_next - b_start)
        cyc_enc = CyclicalEncoder(period=period, offset=offset)
        pts = cyc_enc.fit_transform(np.array([[a_end], [b_start], [b_next]]))
        d_wrap = float(np.linalg.norm(pts[0] - pts[1]))
        d_adj = float(np.linalg.norm(pts[1] - pts[2]))
        cyc_ratio = d_wrap / max(d_adj, 1e-12)
        geom_meta[label] = {
            "raw_wrap_ratio": round(raw_ratio, 2),
            "cyclical_wrap_ratio": round(cyc_ratio, 4),
            "cyclical_adj_dist": round(d_adj, 4),
        }

        X_col = sub[[col]]
        options = [
            ("Integer (Ordinal)", "passthrough", int(1), raw_ratio),
            (f"One-Hot ({int(period)})", OneHotEncoder(sparse_output=False, handle_unknown="ignore"), int(period), 1.0),
            ("Cyclical sin/cos [SEL]", CyclicalEncoder(period=period, offset=offset), 2, cyc_ratio),
        ]
        for opt_name, enc, n_cols, ratio in options:
            p_lr = Pipeline([("enc", enc), ("m", LogisticRegression(max_iter=1000, random_state=random_state))])
            p_dt = Pipeline([("enc", enc), ("m", DecisionTreeClassifier(max_depth=6, random_state=random_state))])
            auc_lr = float(np.mean(cross_validate(p_lr, X_col, y_t, cv=cv, scoring="roc_auc")["test_score"]))
            auc_dt = float(np.mean(cross_validate(p_dt, X_col, y_t, cv=cv, scoring="roc_auc")["test_score"]))
            rows.append(
                {
                    "feature": label,
                    "encoding": opt_name,
                    "output_cols": n_cols,
                    "wrap_jump_ratio": round(ratio, 2),
                    "lr_cv_roc_auc": round(auc_lr, 4),
                    "tree_cv_roc_auc": round(auc_dt, 4),
                }
            )
    return pd.DataFrame(rows), geom_meta


def build_feature_rulebook() -> pd.DataFrame:
    """Authoritative 10-feature Sprint 04 Part 09 Preprocessing Rulebook."""
    return pd.DataFrame(
        [
            ("Recency", "Customer", "Mild right skew (0.89), bimodal", "Cbrt + StandardScaler", "Raw (no scaling)", "Log1p over-corrects (-0.45)"),
            ("Frequency", "Customer", "Heavy right skew (12.0), count>=1", "Log1p + StandardScaler", "Raw / Freq count", "MinMax for KNN; retains totals"),
            ("Monetary", "Customer", "Extreme skew (26.9), B2B whales", "Log1p + RobustScaler", "Raw (keep true GBP)", "Checklist pick; tail-resistant"),
            ("AOV", "Customer", "Right skew (12.3), ratio F/M", "Log1p + StandardScaler", "Raw / Optional Log", "Skew collapses 12.33 -> 0.12"),
            ("Quantity", "Transaction", "Extreme bulk (107.4) + returns", "P1-P99 Flag + Log1p + Std", "Raw + is_return flag", "No silent drop of B2B orders"),
            ("UnitPrice", "Transaction", "High skew (40.3), £1,157 fee tail", "P1-P99 Flag + Log1p + Robust", "Raw + non-merch flag", "Raw Robust keeps skew=40.3"),
            ("Country", "Tx / Cust", "43 cats, UK dominates (~90%)", "Grouped OHE (>=1% share)", "Frequency / OOF Target", "Avoids sparse 1-row columns"),
            ("InvoiceDate", "Transaction", "Raw datetime, seasonal + trend", "Extract 13 calendar/elapsed", "Same calendar features", "Never pass raw epoch integer"),
            ("Weekday", "Tx / Cust", "Periodic (0..6), Sun->Mon wrap", "Cyclical sin/cos (2 cols)", "Raw int 0..6", "Eliminates 6.0x ordinal jump"),
            ("Month", "Tx / Cust", "Periodic (1..12), Dec->Jan wrap", "Cyclical sin/cos (2 cols)", "Raw int 1..12", "Eliminates 11.0x ordinal jump"),
        ],
        columns=["Feature", "Granularity", "Key Data Trait", "Linear / Distance Rule", "Tree / BI Rule", "Justification"],
    )


def apply_feature_specific_artifacts(
    tx_df: pd.DataFrame,
    cust_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    """
    Append lean float32/int8 EDA-reference feature-specific columns (`fs_*`).
    NOTE: Sprint 05 modeling MUST refit `build_*_feature_pipeline()` strictly inside CV folds.
    """
    tx = tx_df.copy()
    cust = cust_df.copy()

    # Lean Transaction feature-specific columns (non-destructive)
    q_raw = tx["net_quantity_raw"].astype(np.float64).to_numpy()
    p_raw = tx["unit_price_raw"].astype(np.float64).to_numpy()
    pos_mask = (~tx["is_non_merchandise"]) & (q_raw > 0) & (p_raw > 0)
    q_hi = float(np.quantile(q_raw[pos_mask], 0.99)) if pos_mask.any() else 100.0
    p_lo, p_hi = (np.quantile(p_raw[pos_mask], [0.01, 0.99]) if pos_mask.any() else (0.01, 100.0))

    tx_added = []
    for cname, vals in {
        "fs_qty_is_p99_tail": (q_raw > q_hi).astype(np.int8),
        "fs_qty_log1p_pos": np.log1p(np.clip(q_raw, 0.0, None)).astype(np.float32),
        "fs_unit_price_is_p99_tail": (p_raw > p_hi).astype(np.int8),
        "fs_unit_price_p1_p99": np.clip(p_raw, p_lo, p_hi).astype(np.float32),
        "fs_unit_price_log1p": np.log1p(np.clip(p_raw, 0.0, None)).astype(np.float32),
    }.items():
        if cname not in tx.columns:
            tx[cname] = vals
            tx_added.append(cname)

    # Lean Customer feature-specific columns
    r_v = cust["recency_days"].fillna(0.0).clip(lower=0.0).to_numpy(dtype=np.float64)
    f_v = cust["purchase_frequency"].fillna(0.0).clip(lower=0.0).to_numpy(dtype=np.float64)
    m_v = cust["monetary_value_gbp"].fillna(0.0).clip(lower=0.0).to_numpy(dtype=np.float64)
    a_v = cust["aov_gbp"].fillna(0.0).clip(lower=0.0).to_numpy(dtype=np.float64)
    wd = cust["last_weekday"].to_numpy(dtype=np.float32)
    mo = cust["last_month"].to_numpy(dtype=np.float32)

    cust_added = []
    for cname, vals in {
        "fs_recency_cbrt_std": StandardScaler().fit_transform(np.cbrt(r_v).reshape(-1, 1)).ravel().astype(np.float32),
        "fs_freq_log1p_std": StandardScaler().fit_transform(np.log1p(f_v).reshape(-1, 1)).ravel().astype(np.float32),
        "fs_monetary_log1p_robust": RobustScaler().fit_transform(np.log1p(m_v).reshape(-1, 1)).ravel().astype(np.float32),
        "fs_aov_log1p_std": StandardScaler().fit_transform(np.log1p(a_v).reshape(-1, 1)).ravel().astype(np.float32),
        "fs_last_weekday_sin": np.sin(2.0 * np.pi * wd / 7.0).astype(np.float32),
        "fs_last_weekday_cos": np.cos(2.0 * np.pi * wd / 7.0).astype(np.float32),
        "fs_last_month_sin": np.sin(2.0 * np.pi * (mo - 1.0) / 12.0).astype(np.float32),
        "fs_last_month_cos": np.cos(2.0 * np.pi * (mo - 1.0) / 12.0).astype(np.float32),
    }.items():
        if cname not in cust.columns:
            cust[cname] = vals
            cust_added.append(cname)

    return tx, cust, tx_added, cust_added


# ---------------------------------------------------------------------------
# Visualizations (6 Warning-Free Diagnostic Charts: s04_40 .. s04_45)
# ---------------------------------------------------------------------------

def plot_rfm_aov_feature_alternatives(
    plot_cache: dict[str, dict[str, np.ndarray]],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart 1: 2x2 KDE/Hist comparison of Raw vs. Selected Rule vs. Key Alternative per feature."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(2, 2, figsize=(16.8, 9.6))
    fig.suptitle(
        "Sprint 04 (Part 09) — Customer RFM & AOV: Selected Feature-Specific Rules vs. Alternatives",
        fontsize=14,
        fontweight="bold",
    )
    configs = [
        ("Recency", ["Cbrt + Std [SEL]", "Log1p + Std", "Yeo-Johnson + Std"]),
        ("Frequency", ["Log1p + Std [SEL]", "Log1p + Robust", "Box-Cox + Std"]),
        ("Monetary", ["Log1p + Robust [SEL]", "Log1p + Std", "P1-P99 + Log1p + Robust"]),
        ("AOV", ["Log1p + Std [SEL]", "Log1p + Robust", "Yeo-Johnson + Std"]),
    ]
    colors = ["#0D9488", "#2563EB", "#D97706"]
    for ax, (feat, opts) in zip(axes.ravel(), configs):
        for clr, opt in zip(colors, opts):
            if opt not in plot_cache[feat]:
                continue
            vals = plot_cache[feat][opt]
            sk = _safe_skew(vals)
            sns.histplot(
                vals, bins=28, stat="density", element="step", fill=True, alpha=0.22,
                linewidth=1.9, color=clr, ax=ax, label=f"{opt} (skew={sk:.2f})",
            )
        ax.set_title(f"{feat} — Selected vs. Alternative Transforms/Scalers", fontweight="bold")
        ax.set_xlabel("Transformed / Scaled Value")
        ax.set_ylabel("Density")
        ax.legend(fontsize=8.1, loc="upper right")

    fig.subplots_adjust(hspace=0.35, wspace=0.22, top=0.89)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_quantity_unitprice_investigation(
    tx_df: pd.DataFrame,
    tx_inv_df: pd.DataFrame,
    tx_meta: dict[str, dict[str, Any]],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart 2: 2x3 outlier investigation & transformation panel for Quantity & UnitPrice."""
    sns.set_theme(style="whitegrid", context="notebook")
    pos = tx_df[(~tx_df["is_non_merchandise"]) & (tx_df["net_quantity_raw"] > 0) & (tx_df["unit_price_raw"] > 0)]
    rng = np.random.default_rng(42)
    s_idx = rng.choice(len(pos), size=min(80000, len(pos)), replace=False)
    samp = pos.iloc[s_idx]

    fig, axes = plt.subplots(2, 3, figsize=(18.0, 9.2))
    fig.suptitle(
        "Sprint 04 (Part 09) — Quantity & UnitPrice Outlier Investigation, Scaling & Skewness Fix",
        fontsize=14,
        fontweight="bold",
    )
    for r, (label, col) in enumerate([("Quantity", "net_quantity_raw"), ("UnitPrice", "unit_price_raw")]):
        raw = samp[col].to_numpy(dtype=np.float64)
        m = tx_meta[label]
        p99 = m["p99_fence"]
        disp = raw[raw <= p99]
        axes[r, 0].hist(disp, bins=26, color="#DC2626", alpha=0.82, edgecolor="white")
        axes[r, 0].axvline(m["iqr_upper_fence"], color="#111827", linestyle="--", linewidth=1.6, label=f"IQR={m['iqr_upper_fence']} ({m['pct_above_iqr']}%)")
        axes[r, 0].axvline(p99, color="#D97706", linestyle="-.", linewidth=1.6, label=f"P99={p99} ({m['pct_above_p99']}%)")
        axes[r, 0].set_title(f"{label} Raw (plot <= P99, max={m['max']:,.1f})", fontweight="bold", fontsize=9.8)
        axes[r, 0].legend(fontsize=7.8)

        log_vals = np.log1p(raw)
        rob_vals = RobustScaler().fit_transform(log_vals.reshape(-1, 1)).ravel()
        axes[r, 1].hist(rob_vals, bins=26, color="#0D9488", alpha=0.84, edgecolor="white")
        axes[r, 1].set_title(
            f"{label}: Log1p + RobustScaler\n$\\mu$={rob_vals.mean():.2f}, med=0.00, skew={_safe_skew(rob_vals):.2f}",
            fontweight="bold", fontsize=9.8,
        )

        sub = tx_inv_df[tx_inv_df["feature"] == label]
        keep = sub[sub["variant"].isin(["0. Raw", "2. IQR Cap (1.5x)", "3. Winsor (P1-P99)", "5. Log1p (No Cap)", "8. Log1p + Robust", "9. P1-P99 + Log1p + Robust"])]
        x = np.arange(len(keep))
        labels_s = [v.split(". ", 1)[-1].replace(" + ", "\n+") for v in keep["variant"]]
        bars = axes[r, 2].bar(x, keep["skewness"], color=["#DC2626", "#D97706", "#F59E0B", "#7C3AED", "#0D9488", "#2563EB"])
        axes[r, 2].set_yscale("symlog", linthresh=2.0)
        axes[r, 2].set_xticks(x)
        axes[r, 2].set_xticklabels(labels_s, fontsize=7.0, rotation=22, ha="right")
        axes[r, 2].set_ylabel("Skewness (Symlog)")
        axes[r, 2].set_title(f"{label}: Skewness Across Treatments", fontweight="bold", fontsize=9.8)
        for b, sret in zip(bars, keep["sum_retained_pct"]):
            axes[r, 2].text(b.get_x() + b.get_width() / 2, b.get_height(), f"{sret:.0f}%\nsum", ha="center", va="bottom", fontsize=6.4)

    fig.subplots_adjust(hspace=0.48, wspace=0.26, top=0.88)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_country_encoding_comparison(
    country_df: pd.DataFrame,
    top_countries: pd.DataFrame,
    c_meta: dict[str, Any],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart 3: Country volume concentration & encoding dimensionality vs. CV ROC-AUC."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(17.6, 5.8))
    fig.suptitle(
        f"Sprint 04 (Part 09) — Country Feature ({c_meta['n_unique_countries']} Unique, {c_meta['countries_lt_1pct']} < 1% Share): Encoding Comparison",
        fontsize=13.5,
        fontweight="bold",
    )

    axes[0].barh(top_countries["country"][::-1], top_countries["share_pct"][::-1], color="#2563EB", alpha=0.88)
    axes[0].set_xscale("symlog", linthresh=1.0)
    axes[0].set_xlabel("Share of Active Merchandise Lines (%) — Symlog")
    axes[0].set_title("Top-10 Countries by Transaction Share", fontweight="bold")
    for idx_b, (_, r) in enumerate(top_countries[::-1].iterrows()):
        axes[0].text(r["share_pct"] * 1.08 + 0.08, idx_b, f"{r['share_pct']:.2f}%", va="center", fontsize=8.0)

    if len(country_df) > 0:
        x = np.arange(len(country_df))
        short_e = [e.replace(" [SEL]", "\n[SEL]") for e in country_df["encoding"]]
        b1 = axes[1].bar(x, country_df["cv_roc_auc"], color="#0D9488", width=0.58, label="5-Fold CV ROC-AUC")
        axes[1].set_ylim(max(0.45, float(country_df["cv_roc_auc"].min()) - 0.05), min(0.75, float(country_df["cv_roc_auc"].max()) + 0.06))
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(short_e, fontsize=8.1, rotation=16, ha="right")
        axes[1].set_ylabel("5-Fold CV ROC-AUC (180d Repeat Purchase)")
        axes[1].set_title("Country Encoding AUC vs. Output Column Count", fontweight="bold")
        for b, cols in zip(b1, country_df["output_cols"]):
            h = b.get_height()
            axes[1].text(b.get_x() + b.get_width() / 2, h + 0.004, f"{h:.3f}\n({cols} cols)", ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    fig.subplots_adjust(wspace=0.25, bottom=0.20, top=0.85)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_invoicedate_extracted_features(
    tx_df: pd.DataFrame,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart 4: Extracted InvoiceDate signals (Monthly trend, Month, Weekday, Hour)."""
    sns.set_theme(style="whitegrid", context="notebook")
    active = tx_df[~tx_df["is_non_merchandise"]]
    fig, axes = plt.subplots(2, 2, figsize=(16.8, 8.8))
    fig.suptitle(
        "Sprint 04 (Part 09) — Extracted InvoiceDate Features (Active Merchandise Lines)",
        fontsize=14,
        fontweight="bold",
    )

    ym = active.groupby(active["invoice_date"].dt.to_period("M")).size()
    axes[0, 0].plot(ym.index.astype(str), ym.values, marker="o", linewidth=2.0, color="#2563EB")
    axes[0, 0].set_title("Volume Trend by Year-Month (Elapsed Time Signal)", fontweight="bold")
    axes[0, 0].tick_params(axis="x", rotation=55, labelsize=7.4)
    axes[0, 0].set_ylabel("Order Lines")

    mo = active.groupby("fs_month").size().reindex(range(1, 13), fill_value=0)
    axes[0, 1].bar(mo.index, mo.values, color="#7C3AED", alpha=0.85)
    axes[0, 1].set_xticks(range(1, 13))
    axes[0, 1].set_title("Seasonality by Extracted Month (1–12)", fontweight="bold")
    axes[0, 1].set_xlabel("Month")

    wd = active.groupby("fs_weekday").size().reindex(range(7), fill_value=0)
    axes[1, 0].bar(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], wd.values, color="#0D9488", alpha=0.85)
    axes[1, 0].set_title("Order Lines by Extracted Weekday (Mon=0..Sun=6)", fontweight="bold")
    axes[1, 0].set_ylabel("Order Lines")

    hr = active.groupby("fs_hour").size()
    axes[1, 1].bar(hr.index, hr.values, color="#D97706", alpha=0.85)
    axes[1, 1].set_title("Intraday Activity by Extracted Hour (0–23)", fontweight="bold")
    axes[1, 1].set_xlabel("Hour of Day")

    fig.subplots_adjust(hspace=0.42, wspace=0.20, top=0.89)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_weekday_month_cyclical_vs_ohe(
    temp_df: pd.DataFrame,
    geom_meta: dict[str, Any],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart 5: Unit-circle embeddings + wrap-around distortion proof + AUC comparison."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 3, figsize=(18.4, 5.7))
    fig.suptitle(
        "Sprint 04 (Part 09) — Weekday & Month: Cyclical (sin/cos) vs. Integer vs. One-Hot Encoding",
        fontsize=13.8,
        fontweight="bold",
    )

    # Panel 1: Weekday unit circle
    th = np.linspace(0, 2 * np.pi, 200)
    axes[0].plot(np.cos(th), np.sin(th), color="#CBD5E1", linestyle="--")
    wd_lbls = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    w_pts = CyclicalEncoder(7.0, 0.0).fit_transform(np.arange(7).reshape(-1, 1))
    axes[0].scatter(w_pts[:, 1], w_pts[:, 0], s=85, color="#0D9488", zorder=4)
    for lbl, (sy, cx) in zip(wd_lbls, w_pts):
        axes[0].text(cx * 1.18, sy * 1.18, lbl, ha="center", va="center", fontsize=8.5, fontweight="bold")
    axes[0].plot([w_pts[6, 1], w_pts[0, 1]], [w_pts[6, 0], w_pts[0, 0]], color="#DC2626", linewidth=2.2, label="Sun->Mon = 1.00x adj.")
    axes[0].set_xlim(-1.45, 1.45)
    axes[0].set_ylim(-1.45, 1.45)
    axes[0].set_aspect("equal")
    axes[0].set_title("Weekday Cyclical Unit Circle (2 cols)", fontweight="bold")
    axes[0].legend(fontsize=7.8, loc="lower left")

    # Panel 2: Month unit circle
    axes[1].plot(np.cos(th), np.sin(th), color="#CBD5E1", linestyle="--")
    m_lbls = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    m_pts = CyclicalEncoder(12.0, 1.0).fit_transform(np.arange(1, 13).reshape(-1, 1))
    axes[1].scatter(m_pts[:, 1], m_pts[:, 0], s=75, color="#7C3AED", zorder=4)
    for lbl, (sy, cx) in zip(m_lbls, m_pts):
        axes[1].text(cx * 1.20, sy * 1.20, lbl, ha="center", va="center", fontsize=8.0, fontweight="bold")
    axes[1].plot([m_pts[11, 1], m_pts[0, 1]], [m_pts[11, 0], m_pts[0, 0]], color="#DC2626", linewidth=2.2, label="Dec->Jan = 1.00x adj.")
    axes[1].set_xlim(-1.48, 1.48)
    axes[1].set_ylim(-1.48, 1.48)
    axes[1].set_aspect("equal")
    axes[1].set_title("Month Cyclical Unit Circle (2 cols)", fontweight="bold")
    axes[1].legend(fontsize=7.8, loc="lower left")

    # Panel 3: Wrap-around jump ratio comparison
    cats = ["Weekday\nInteger", "Weekday\nCyclical", "Weekday\nOHE (7)", "Month\nInteger", "Month\nCyclical", "Month\nOHE (12)"]
    vals = [
        geom_meta["Weekday"]["raw_wrap_ratio"],
        geom_meta["Weekday"]["cyclical_wrap_ratio"],
        1.0,
        geom_meta["Month"]["raw_wrap_ratio"],
        geom_meta["Month"]["cyclical_wrap_ratio"],
        1.0,
    ]
    bar_cols = ["#DC2626", "#0D9488", "#2563EB", "#DC2626", "#7C3AED", "#2563EB"]
    bars = axes[2].bar(cats, vals, color=bar_cols, width=0.62)
    axes[2].axhline(1.0, color="#111827", linestyle="--", linewidth=1.1, label="Exact Continuity (1.0x)")
    axes[2].set_ylabel("Wrap-Around / Adjacent Distance Ratio")
    axes[2].set_ylim(0, 13.0)
    axes[2].set_title("Boundary Distortion: Integer vs. Cyclical vs. OHE", fontweight="bold")
    axes[2].tick_params(axis="x", labelsize=8.0)
    axes[2].legend(fontsize=8.0)
    for b in bars:
        h = b.get_height()
        axes[2].text(b.get_x() + b.get_width() / 2, h + 0.25, f"{h:.2f}x", ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    fig.subplots_adjust(wspace=0.26, bottom=0.16, top=0.85)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_feature_specific_rulebook_matrix(
    rulebook_df: pd.DataFrame,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart 6: Color-coded 10-feature Sprint 04 Part 09 Rulebook Specification Card."""
    sns.set_theme(style="white", context="notebook")
    fig, ax = plt.subplots(figsize=(18.0, 6.2))
    ax.axis("off")
    fig.suptitle(
        "Sprint 04 (Part 09) — RetailPulse Feature-Specific Preprocessing Rulebook (All 10 Features)",
        fontsize=14.2,
        fontweight="bold",
        y=0.96,
    )
    tbl = ax.table(
        cellText=rulebook_df.values,
        colLabels=rulebook_df.columns,
        cellLoc="center",
        loc="center",
        colWidths=[0.11, 0.10, 0.21, 0.20, 0.17, 0.21],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.4)
    tbl.scale(1.0, 2.05)

    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#CBD5E1")
        if r == 0:
            cell.set_facecolor("#0F172A")
            cell.set_text_props(color="white", fontweight="bold")
        elif c == 0:
            cell.set_facecolor("#F1F5F9")
            cell.set_text_props(color="#0F172A", fontweight="bold")
        elif c == 3:
            cell.set_facecolor("#DBEAFE")
            cell.set_text_props(color="#1E3A8A", fontweight="bold")
        elif c == 4:
            cell.set_facecolor("#DCFCE7")
            cell.set_text_props(color="#14532D")
        else:
            cell.set_facecolor("#F8FAFC")
            cell.set_text_props(color="#334155")

    fig.subplots_adjust(top=0.89, bottom=0.05)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------
# Report Generation & Orchestrator
# ---------------------------------------------------------------------------

def render_part09_report(
    rulebook_df: pd.DataFrame,
    num_alt_df: pd.DataFrame,
    tx_inv_df: pd.DataFrame,
    tx_meta: dict[str, Any],
    country_df: pd.DataFrame,
    c_meta: dict[str, Any],
    temp_df: pd.DataFrame,
    geom_meta: dict[str, Any],
    date_audit: dict[str, Any],
    tx_added: list[str],
    cust_added: list[str],
) -> str:
    """Render comprehensive UTF-8 Markdown report for Sprint 04 Part 09."""
    lines = [
        "# Sprint 04 (Part 09) — Feature-Specific Preprocessing Rules & Verification Report",
        "",
        f"- **Generated (UTC):** `{datetime.now(timezone.utc).isoformat()}`",
        f"- **InvoiceDate Extraction:** `{date_audit['invoice_date_min']}` to `{date_audit['invoice_date_max']}` (`{date_audit['date_span_days']} days`, `0` missing={date_audit['missing_invoice_date'] == 0}, hours `{date_audit['hour_range']}`).",
        f"- **Country Cardinality:** `{c_meta['n_unique_countries']}` unique (`{c_meta['top_country']}` = `{c_meta['top_country_share_pct']}%`, `{c_meta['countries_lt_1pct']}` rare `<1%`).",
        f"- **EDA-Reference Columns Added:** Transaction `+{len(tx_added)}` (`{tx_added}`), Customer `+{len(cust_added)}` (`{cust_added}`).",
        "- **Leakage Guard:** Sprint 05 modeling MUST fit `build_customer_feature_pipeline()` / `build_transaction_feature_pipeline()` strictly inside CV training folds.",
        "",
        "## 1. Selected Feature-Specific Rulebook (All 10 Features)",
        "",
        "| Feature | Granularity | Key Data Trait | Linear / Distance Rule | Tree / BI Rule | Justification |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for _, r in rulebook_df.iterrows():
        lines.append(
            f"| **{r['Feature']}** | {r['Granularity']} | {r['Key Data Trait']} | "
            f"**{r['Linear / Distance Rule']}** | {r['Tree / BI Rule']} | {r['Justification']} |"
        )

    lines.extend(
        [
            "",
            "## 2. Customer Numeric Alternatives (Recency, Frequency, Monetary, AOV)",
            "",
            "| Feature | Option | Min | Med | SD | Max | Skew | SD/IQR | Uni LR AUC | Uni KNN AUC |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for _, r in num_alt_df.iterrows():
        lr_s = f"{r['uni_lr_auc']:.4f}" if pd.notna(r["uni_lr_auc"]) else "n/a"
        kn_s = f"{r['uni_knn_auc']:.4f}" if pd.notna(r["uni_knn_auc"]) else "n/a"
        lines.append(
            f"| **{r['feature']}** | {r['option']} | {r['min']:,.2f} | {r['median']:,.2f} | "
            f"{r['std']:,.2f} | {r['max']:,.2f} | {r['skewness']:.3f} | {r['sd_to_iqr']} | {lr_s} | {kn_s} |"
        )

    lines.extend(
        [
            "",
            "## 3. Quantity & UnitPrice Outlier Investigation",
            "",
            f"- **Quantity** (`n={tx_meta['Quantity']['n_positive_merch']:,}` active positive, `{tx_meta['Quantity']['n_returns_excluded_from_pos']:,}` returns isolated): IQR fence `{tx_meta['Quantity']['iqr_upper_fence']}` (`{tx_meta['Quantity']['pct_above_iqr']}%` above), P99 `{tx_meta['Quantity']['p99_fence']}` (`{tx_meta['Quantity']['pct_above_p99']}%` above).",
            f"- **UnitPrice** (`n={tx_meta['UnitPrice']['n_positive_merch']:,}` active positive, `{tx_meta['UnitPrice']['n_nonpos_price_excluded']:,}` <=0 isolated): IQR fence `{tx_meta['UnitPrice']['iqr_upper_fence']}` (`{tx_meta['UnitPrice']['pct_above_iqr']}%` above), P99 `{tx_meta['UnitPrice']['p99_fence']}` (`{tx_meta['UnitPrice']['pct_above_p99']}%` above).",
            "",
            "| Feature | Variant | Capped % | SD | Skew | SD/IQR | Sum Retained % |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for _, r in tx_inv_df.iterrows():
        lines.append(
            f"| **{r['feature']}** | {r['variant']} | {r['rows_capped_pct']:.2f}% | "
            f"{r['std']:.3f} | {r['skewness']:.3f} | {r['sd_to_iqr']} | {r['sum_retained_pct']:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## 4. Country Encoding Comparison (Leak-Free 5-Fold CV)",
            "",
            "| Encoding | Cols | CV ROC-AUC | SD | Best For |",
            "| :--- | ---: | ---: | ---: | :--- |",
        ]
    )
    for _, r in country_df.iterrows():
        lines.append(
            f"| **{r['encoding']}** | {int(r['output_cols'])} | {r['cv_roc_auc']:.4f} | {r['cv_roc_auc_std']:.4f} | {r['best_for']} |"
        )

    lines.extend(
        [
            "",
            "## 5. Weekday & Month Encoding (Continuity Proof + CV AUC)",
            "",
            f"- **Wrap-Around Jump Ratio:** Weekday Integer `{geom_meta['Weekday']['raw_wrap_ratio']}x` vs Cyclical `{geom_meta['Weekday']['cyclical_wrap_ratio']}x`; Month Integer `{geom_meta['Month']['raw_wrap_ratio']}x` vs Cyclical `{geom_meta['Month']['cyclical_wrap_ratio']}x`.",
            "",
            "| Feature | Encoding | Cols | Wrap Jump | LR AUC | Tree AUC |",
            "| :--- | :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    for _, r in temp_df.iterrows():
        lines.append(
            f"| **{r['feature']}** | {r['encoding']} | {int(r['output_cols'])} | {r['wrap_jump_ratio']:.2f}x | "
            f"{r['lr_cv_roc_auc']:.4f} | {r['tree_cv_roc_auc']:.4f} |"
        )

    lines.append("")
    return "\n".join(lines)


def run_sprint04_feature_specific(
    processed_dir: str | Path = "data/processed",
    report_dir: str | Path = "reports",
    close_figures: bool = True,
) -> dict[str, Path]:
    """Execute complete Sprint 04 Part 09 Feature-Specific Preprocessing pipeline."""
    proc_dir = Path(processed_dir)
    rep_dir = Path(report_dir)
    fig_dir = rep_dir / "figures" / "sprint04"
    fig_dir.mkdir(parents=True, exist_ok=True)

    tx_df, cust_df, date_audit = load_part09_datasets(proc_dir)
    num_alt_df, num_plot_cache = evaluate_numeric_feature_alternatives(cust_df, tx_df)
    tx_inv_df, tx_meta = investigate_quantity_and_unit_price(tx_df)
    country_df, top_countries, c_meta = analyze_country_encoding_alternatives(tx_df)
    temp_df, geom_meta = analyze_temporal_encoding_alternatives(tx_df)
    rulebook_df = build_feature_rulebook()
    tx_fs, cust_fs, tx_added, cust_added = apply_feature_specific_artifacts(tx_df, cust_df)

    # Smoke-test reusable ColumnTransformer factories
    cust_cols = ["recency_days", "purchase_frequency", "monetary_value_gbp", "aov_gbp", "primary_country", "last_weekday", "last_month"]
    pipe_check = {
        "linear_cols": int(build_customer_feature_pipeline("linear").fit_transform(cust_fs[cust_cols]).shape[1]),
        "tree_cols": int(build_customer_feature_pipeline("tree").fit_transform(cust_fs[cust_cols]).shape[1]),
        "kmeans_personas_cols": int(build_customer_feature_pipeline("kmeans_personas").fit_transform(cust_fs[cust_cols]).shape[1]),
    }

    paths = {
        "tx_fs_parquet": proc_dir / "transactions_feature_specific.parquet",
        "cust_fs_parquet": proc_dir / "customers_feature_specific.parquet",
        "rulebook_parquet": proc_dir / "sprint04_feature_specific_rulebook.parquet",
        "num_alt_parquet": proc_dir / "sprint04_numeric_alternatives.parquet",
        "tx_inv_parquet": proc_dir / "sprint04_tx_outlier_investigation.parquet",
        "country_parquet": proc_dir / "sprint04_country_encoding_benchmark.parquet",
        "temporal_parquet": proc_dir / "sprint04_temporal_encoding_benchmark.parquet",
        "fig_num": fig_dir / "s04_40_rfm_aov_feature_alternatives.png",
        "fig_tx": fig_dir / "s04_41_quantity_unitprice_investigation.png",
        "fig_country": fig_dir / "s04_42_country_encoding_comparison.png",
        "fig_date": fig_dir / "s04_43_invoicedate_extracted_features.png",
        "fig_cyc": fig_dir / "s04_44_weekday_month_cyclical_vs_ohe.png",
        "fig_rb": fig_dir / "s04_45_feature_specific_rulebook_matrix.png",
        "report_json": rep_dir / "sprint04_feature_specific_report.json",
        "report_md": rep_dir / "sprint04_feature_specific_report.md",
    }

    tx_fs.to_parquet(paths["tx_fs_parquet"], index=False)
    cust_fs.to_parquet(paths["cust_fs_parquet"], index=False)
    rulebook_df.to_parquet(paths["rulebook_parquet"], index=False)
    num_alt_df.to_parquet(paths["num_alt_parquet"], index=False)
    tx_inv_df.to_parquet(paths["tx_inv_parquet"], index=False)
    country_df.to_parquet(paths["country_parquet"], index=False)
    temp_df.to_parquet(paths["temporal_parquet"], index=False)

    f1 = plot_rfm_aov_feature_alternatives(num_plot_cache, paths["fig_num"])
    f2 = plot_quantity_unitprice_investigation(tx_fs, tx_inv_df, tx_meta, paths["fig_tx"])
    f3 = plot_country_encoding_comparison(country_df, top_countries, c_meta, paths["fig_country"])
    f4 = plot_invoicedate_extracted_features(tx_fs, paths["fig_date"])
    f5 = plot_weekday_month_cyclical_vs_ohe(temp_df, geom_meta, paths["fig_cyc"])
    f6 = plot_feature_specific_rulebook_matrix(rulebook_df, paths["fig_rb"])
    if close_figures:
        for fig in (f1, f2, f3, f4, f5, f6):
            plt.close(fig)

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "date_extraction_audit": date_audit,
        "tx_outlier_meta": tx_meta,
        "country_meta": c_meta,
        "temporal_geometry": geom_meta,
        "pipeline_factory_dims": pipe_check,
        "tx_cols_added": tx_added,
        "cust_cols_added": cust_added,
        "rulebook": rulebook_df.to_dict(orient="records"),
        "numeric_alternatives": num_alt_df.to_dict(orient="records"),
        "tx_outlier_investigation": tx_inv_df.to_dict(orient="records"),
        "country_benchmark": country_df.to_dict(orient="records"),
        "temporal_benchmark": temp_df.to_dict(orient="records"),
    }
    paths["report_json"].write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    paths["report_md"].write_text(
        render_part09_report(
            rulebook_df, num_alt_df, tx_inv_df, tx_meta, country_df,
            c_meta, temp_df, geom_meta, date_audit, tx_added, cust_added,
        ),
        encoding="utf-8",
    )
    logger.info("Sprint 04 Part 09 Feature-Specific Preprocessing complete. Artifacts written to %s", rep_dir)
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Sprint 04 Part 09 Feature-Specific Preprocessing.")
    parser.add_argument("--processed-dir", type=str, default="data/processed")
    parser.add_argument("--report-dir", type=str, default="reports")
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()
    run_sprint04_feature_specific(
        processed_dir=args.processed_dir,
        report_dir=args.report_dir,
    )
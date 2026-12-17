"""
Sprint 04 (Part 08) — Systematic Feature Distribution, Outlier-Treatment,
Transformation, Scaling & Normalization Comparison for RetailPulse.

Covers Sprint 04 Part 08 Checklist:
  - Compare original, outlier-treated, transformed, scaled & normalized distributions
  - Compare skewness, excess kurtosis, mean, standard deviation, median, IQR, min & max
  - Compare impact of outlier treatment (IQR capping, P1–P99, P0.5–P99.5, Log1p, hybrid)
  - Benchmark 8 leak-free preprocessing combinations (Supervised 5-fold CV + K-Means k=4)
  - Identify optimal RetailPulse preprocessing combination per feature & model family
  - Generate structured Parquet/JSON/UTF-8 Markdown comparison tables & 6 diagnostic charts

Reads:
  - data/processed/transactions_normalized.parquet
  - data/processed/customers_normalized.parquet

Generates:
  - data/processed/sprint04_master_distribution_comparison.parquet
  - data/processed/sprint04_outlier_impact_comparison.parquet
  - data/processed/sprint04_combination_benchmark.parquet
  - data/processed/sprint04_preprocessing_recommendations.parquet
  - reports/figures/sprint04/s04_34_stage_by_stage_rfm_evolution.png
  - reports/figures/sprint04/s04_35_tx_before_after_distributions.png
  - reports/figures/sprint04/s04_36_skewness_and_outlier_impact.png
  - reports/figures/sprint04/s04_37_mean_std_minmax_heatmap.png
  - reports/figures/sprint04/s04_38_preprocessing_combination_benchmark.png
  - reports/figures/sprint04/s04_39_final_preprocessing_decision_matrix.png
  - reports/sprint04_distribution_comparison_report.json
  - reports/sprint04_distribution_comparison_report.md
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
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    MaxAbsScaler,
    MinMaxScaler,
    Normalizer,
    PowerTransformer,
    RobustScaler,
    StandardScaler,
)

logger = logging.getLogger(__name__)

OVERFLOW_FORBIDDEN_COLS = (
    "order_fulfillment_ratio_yeojohnson",
    "order_fulfillment_ratio_best_tx",
)

TX_COMPARE_SPECS = [
    ("net_quantity_raw", "Tx Quantity"),
    ("unit_price_raw", "Tx Unit Price (GBP)"),
    ("net_line_revenue_raw", "Tx Line Revenue (GBP)"),
]

CUST_BEST_TX_MAP = {
    "recency_days": ("cbrt", "Cbrt"),
    "purchase_frequency": ("log1p", "Log1p"),
    "monetary_value_gbp": ("log1p", "Log1p"),
    "aov_gbp": ("log1p", "Log1p"),
    "total_quantity": ("log1p", "Log1p"),
    "distinct_skus": ("log1p", "Log1p"),
    "return_rate": ("log1p", "Log1p"),
}


class PercentileClipper(BaseEstimator, TransformerMixin):
    """Leak-free column-wise percentile winsorizer (fit strictly on training fold)."""

    def __init__(self, lower_q: float = 0.01, upper_q: float = 0.99) -> None:
        self.lower_q = lower_q
        self.upper_q = upper_q
        self.low_: np.ndarray | None = None
        self.high_: np.ndarray | None = None

    def fit(self, X: Any, y: Any = None) -> "PercentileClipper":
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        self.low_ = np.nanquantile(arr, self.lower_q, axis=0)
        self.high_ = np.nanquantile(arr, self.upper_q, axis=0)
        return self

    def transform(self, X: Any) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        is_1d = arr.ndim == 1
        if is_1d:
            arr = arr.reshape(-1, 1)
        clipped = np.clip(arr, self.low_, self.high_)
        return clipped.ravel() if is_1d else clipped


def _rfm_domain_transform(X: Any) -> np.ndarray:
    """Picklable domain transform for 6-col RFM+behav matrix: cbrt(Recency), log1p(others)."""
    arr = np.asarray(X, dtype=np.float64)
    out = np.empty_like(arr)
    out[:, 0] = np.cbrt(np.clip(arr[:, 0], 0.0, None))
    if arr.shape[1] > 1:
        out[:, 1:] = np.log1p(np.clip(arr[:, 1:], 0.0, None))
    return out


def _safe_skew(arr: np.ndarray) -> float:
    clean = arr[np.isfinite(arr)]
    if len(clean) < 3 or float(np.std(clean)) < 1e-12:
        return 0.0
    return float(stats.skew(clean, bias=False))


def _safe_kurtosis(arr: np.ndarray) -> float:
    clean = arr[np.isfinite(arr)]
    if len(clean) < 4 or float(np.std(clean)) < 1e-12:
        return 0.0
    return float(stats.kurtosis(clean, fisher=True, bias=False))


def _summarize_vector(
    table: str,
    feature: str,
    stage_group: str,
    method: str,
    arr: np.ndarray,
    raw_abs_skew: float,
) -> dict[str, Any]:
    """Compute standardized distribution metrics for one feature × preprocessing method."""
    is_fin = bool(np.isfinite(arr).all())
    clean = arr[np.isfinite(arr)]
    if len(clean) == 0:
        return {
            "table": table, "feature": feature, "stage_group": stage_group,
            "method": method, "n_rows": 0, "is_finite": False,
        }
    q01, q25, q50, q75, q99 = np.quantile(clean, [0.01, 0.25, 0.50, 0.75, 0.99])
    iqr = float(q75 - q25)
    sk = _safe_skew(clean)
    ku = _safe_kurtosis(clean)
    mean_v = float(np.mean(clean))
    std_v = float(np.std(clean, ddof=0))
    skew_red_pct = (
        (1.0 - abs(sk) / max(raw_abs_skew, 1e-9)) * 100.0
        if raw_abs_skew > 1e-6 else 0.0
    )
    return {
        "table": table,
        "feature": feature,
        "stage_group": stage_group,
        "method": method,
        "n_rows": int(len(clean)),
        "min": round(float(np.min(clean)), 4),
        "p01": round(float(q01), 4),
        "median": round(float(q50), 4),
        "mean": round(mean_v, 4),
        "std": round(std_v, 4),
        "iqr": round(iqr, 4),
        "p99": round(float(q99), 4),
        "max": round(float(np.max(clean)), 4),
        "skewness": round(sk, 4),
        "excess_kurtosis": round(ku, 4),
        "abs_skew_reduction_pct": round(float(skew_red_pct), 2),
        "zero_pct": round(float(np.mean(np.abs(clean) < 1e-12) * 100.0), 2),
        "mean_to_median_ratio": round(mean_v / q50, 3) if abs(q50) > 1e-6 else np.nan,
        "std_to_iqr_ratio": round(std_v / iqr, 3) if iqr > 1e-6 else np.nan,
        "is_finite": is_fin,
    }


def _apply_power_transform_safe(
    arr: np.ndarray,
    method: str,
    fit_sample_size: int = 50000,
    random_state: int = 42,
) -> tuple[np.ndarray, float | None, bool]:
    """
    Fit Box-Cox or Yeo-Johnson with standardize=False (isolates pure transform
    from scaling!) using a bounded deterministic sample when n > fit_sample_size.
    """
    col = arr.astype(np.float64).reshape(-1, 1)
    if method == "box-cox" and float(np.min(col)) <= 0.0:
        col = np.clip(col, 1e-6, None)

    rng = np.random.default_rng(random_state)
    if len(col) > fit_sample_size:
        fit_idx = rng.choice(len(col), size=fit_sample_size, replace=False)
        fit_data = col[fit_idx]
    else:
        fit_data = col

    pt = PowerTransformer(method=method, standardize=False)
    try:
        pt.fit(fit_data)
        lam = float(pt.lambdas_[0])
        tx_out = pt.transform(col).ravel()
        overflow = bool((not np.isfinite(tx_out).all()) or (np.max(np.abs(tx_out)) > 1e12))
        if overflow:
            tx_out = np.where(np.isfinite(tx_out), np.clip(tx_out, -1e12, 1e12), np.nan)
        return tx_out, lam, overflow
    except Exception:
        return np.full(len(arr), np.nan, dtype=np.float64), None, True


def load_normalized_datasets(
    processed_dir: str | Path = "data/processed",
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load Part 07 normalized tables, verify lineage & ensure helper columns exist."""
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
    if "stock_code_norm" not in tx.columns:
        tx["stock_code_norm"] = tx["stock_code"].fillna("__MISSING__").astype(str).str.strip().str.upper()

    # Safe derivations for customer features if absent
    if "aov_gbp" not in cust.columns:
        cust["aov_gbp"] = cust["monetary_value_gbp"] / cust["purchase_frequency"].clip(lower=1)

    if "distinct_skus" not in cust.columns or "total_quantity" not in cust.columns:
        valid_tx = tx[(~tx["is_non_merchandise"]) & (tx["net_quantity_raw"] > 0) & (tx["customer_id"].notna())]
        if len(valid_tx) > 0:
            agg = (
                valid_tx.groupby("customer_id", as_index=False)
                .agg(
                    _calc_skus=("stock_code_norm", "nunique"),
                    _calc_qty=("net_quantity_raw", "sum"),
                )
            )
            cust = cust.merge(agg, on="customer_id", how="left")
            if "distinct_skus" not in cust.columns:
                cust["distinct_skus"] = cust["_calc_skus"].fillna(0)
            if "total_quantity" not in cust.columns:
                cust["total_quantity"] = cust["_calc_qty"].fillna(0.0)
            cust = cust.drop(columns=["_calc_skus", "_calc_qty"])

    # Lineage hygiene audit
    forbidden_found = [c for c in OVERFLOW_FORBIDDEN_COLS if c in tx.columns or c in cust.columns]
    lineage = {
        "tx_shape": [int(tx.shape[0]), int(tx.shape[1])],
        "cust_shape": [int(cust.shape[0]), int(cust.shape[1])],
        "tx_mem_mb": round(float(tx.memory_usage(deep=False).sum() / (1024 ** 2)), 2),
        "cust_mem_mb": round(float(cust.memory_usage(deep=False).sum() / (1024 ** 2)), 2),
        "forbidden_overflow_cols_present": forbidden_found,
        "available_parquets": sorted(p.name for p in proc.glob("*.parquet")),
        "has_return_rate_col": bool("return_rate" in cust.columns),
    }
    return tx, cust, lineage


def build_master_comparison_table(
    tx_df: pd.DataFrame,
    cust_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, dict[str, np.ndarray]], dict[str, dict[str, np.ndarray]], dict[str, Any]]:
    """
    Build systematic multi-stage distribution comparison across:
      - Stage 1: Original (Raw)
      - Stage 2: Outlier-Treated (IQR 1.5x, Winsor P1-P99, Winsor P0.5-P99.5)
      - Stage 3: Pure Transformed (Log1p, Sqrt, Cbrt, Box-Cox, Yeo-Johnson)
      - Stage 4: Scaled on Raw & on Best-Transformed (Standard, MinMax, Robust, MaxAbs)
      - Stage 5: Row-wise Normalized (L1, L2, Max on Raw & on Tx+Std)
    Returns (master_df, cust_plot_cache, tx_plot_cache, lambda_meta).
    """
    rows: list[dict[str, Any]] = []
    lambda_meta: dict[str, Any] = {}
    cust_plot_cache: dict[str, dict[str, np.ndarray]] = {}
    tx_plot_cache: dict[str, dict[str, np.ndarray]] = {}

    # --- A. Customer-level features ---
    cust_features = [
        ("recency_days", "Recency (Days)"),
        ("purchase_frequency", "Frequency (Orders)"),
        ("monetary_value_gbp", "Monetary Value (GBP)"),
        ("aov_gbp", "AOV (GBP)"),
    ]
    for opt_col, opt_label in [
        ("distinct_skus", "Distinct SKUs"),
        ("total_quantity", "Total Quantity"),
        ("return_rate", "Return Rate"),
    ]:
        if opt_col in cust_df.columns:
            cust_features.append((opt_col, opt_label))

    # Row-wise RFM vectors for Stage 5
    rfm_cols = ["recency_days", "purchase_frequency", "monetary_value_gbp"]
    X_rfm_raw = cust_df[rfm_cols].fillna(0.0).clip(lower=0.0).to_numpy(dtype=np.float64)
    X_rfm_tx = _rfm_domain_transform(X_rfm_raw)
    X_rfm_tx_std = StandardScaler().fit_transform(X_rfm_tx)
    rfm_norm_map = {
        "Raw + L1 Norm": Normalizer(norm="l1").fit_transform(X_rfm_raw),
        "Raw + L2 Norm": Normalizer(norm="l2").fit_transform(X_rfm_raw),
        "Raw + Max Norm": Normalizer(norm="max").fit_transform(X_rfm_raw),
        "Tx+Std + L1 Norm": Normalizer(norm="l1").fit_transform(X_rfm_tx_std),
        "Tx+Std + L2 Norm": Normalizer(norm="l2").fit_transform(X_rfm_tx_std),
        "Tx+Std + Max Norm": Normalizer(norm="max").fit_transform(X_rfm_tx_std),
    }

    for col, label in cust_features:
        raw = cust_df[col].fillna(0.0).to_numpy(dtype=np.float64)
        nonneg = np.clip(raw, 0.0, None)
        raw_abs_sk = abs(_safe_skew(raw))

        # Stage 1: Original
        rows.append(_summarize_vector("Customer", label, "1. Original", "Raw", raw, raw_abs_sk))

        # Stage 2: Outlier-Treated
        q25, q75 = np.quantile(raw, [0.25, 0.75])
        iqr_v = q75 - q25
        iqr_cap = np.clip(raw, q25 - 1.5 * iqr_v, q75 + 1.5 * iqr_v) if iqr_v > 0 else raw.copy()
        w99 = PercentileClipper(0.01, 0.99).fit_transform(raw)
        w995 = PercentileClipper(0.005, 0.995).fit_transform(raw)
        rows.append(_summarize_vector("Customer", label, "2. Outlier-Treated", "IQR Capped (1.5x)", iqr_cap, raw_abs_sk))
        rows.append(_summarize_vector("Customer", label, "2. Outlier-Treated", "Winsor (P1-P99)", w99, raw_abs_sk))
        rows.append(_summarize_vector("Customer", label, "2. Outlier-Treated", "Winsor (P0.5-P99.5)", w995, raw_abs_sk))

        # Stage 3: Pure Transformed
        v_log = np.log1p(nonneg)
        v_sqrt = np.sqrt(nonneg)
        v_cbrt = np.cbrt(nonneg)
        v_bc, lam_bc, ov_bc = _apply_power_transform_safe(nonneg, "box-cox")
        v_yj, lam_yj, ov_yj = _apply_power_transform_safe(raw, "yeo-johnson")
        lambda_meta[f"Customer::{col}"] = {
            "boxcox_lambda": round(lam_bc, 4) if lam_bc is not None else None,
            "boxcox_overflow": ov_bc,
            "yeojohnson_lambda": round(lam_yj, 4) if lam_yj is not None else None,
            "yeojohnson_overflow": ov_yj,
        }
        rows.append(_summarize_vector("Customer", label, "3. Transformed", "Log1p", v_log, raw_abs_sk))
        rows.append(_summarize_vector("Customer", label, "3. Transformed", "Sqrt", v_sqrt, raw_abs_sk))
        rows.append(_summarize_vector("Customer", label, "3. Transformed", "Cbrt", v_cbrt, raw_abs_sk))
        rows.append(_summarize_vector("Customer", label, "3. Transformed", "Box-Cox (pure)", v_bc, raw_abs_sk))
        rows.append(_summarize_vector("Customer", label, "3. Transformed", "Yeo-Johnson (pure)", v_yj, raw_abs_sk))

        # Choose domain best transform
        tx_key, tx_lbl = CUST_BEST_TX_MAP.get(col, ("log1p", "Log1p"))
        best_tx = v_cbrt if tx_key == "cbrt" else v_log

        # Stage 4: Scaling (Raw vs Best-Tx)
        raw_2d, tx_2d = raw.reshape(-1, 1), best_tx.reshape(-1, 1)
        tx_std = StandardScaler().fit_transform(tx_2d).ravel()
        rows.append(_summarize_vector("Customer", label, "4. Scaled (Raw)", "Raw + Standard", StandardScaler().fit_transform(raw_2d).ravel(), raw_abs_sk))
        rows.append(_summarize_vector("Customer", label, "4. Scaled (Raw)", "Raw + MinMax", MinMaxScaler().fit_transform(raw_2d).ravel(), raw_abs_sk))
        rows.append(_summarize_vector("Customer", label, "4. Scaled (Raw)", "Raw + Robust", RobustScaler().fit_transform(raw_2d).ravel(), raw_abs_sk))
        rows.append(_summarize_vector("Customer", label, "4. Scaled (Raw)", "Raw + MaxAbs", MaxAbsScaler().fit_transform(raw_2d).ravel(), raw_abs_sk))
        rows.append(_summarize_vector("Customer", label, "4. Scaled (Tx)", f"{tx_lbl} + Standard", tx_std, raw_abs_sk))
        rows.append(_summarize_vector("Customer", label, "4. Scaled (Tx)", f"{tx_lbl} + MinMax", MinMaxScaler().fit_transform(tx_2d).ravel(), raw_abs_sk))
        rows.append(_summarize_vector("Customer", label, "4. Scaled (Tx)", f"{tx_lbl} + Robust", RobustScaler().fit_transform(tx_2d).ravel(), raw_abs_sk))
        rows.append(_summarize_vector("Customer", label, "4. Scaled (Tx)", f"{tx_lbl} + MaxAbs", MaxAbsScaler().fit_transform(tx_2d).ravel(), raw_abs_sk))

        # Stage 5: Row-wise Normalization (for core RFM vector features)
        if col in rfm_cols:
            rfm_idx = rfm_cols.index(col)
            for n_name, n_mat in rfm_norm_map.items():
                rows.append(_summarize_vector("Customer", label, "5. Normalized", n_name, n_mat[:, rfm_idx], raw_abs_sk))
            cust_plot_cache[label] = {
                "Raw": raw,
                "Winsor (P1-P99)": w99,
                "Best Transform": best_tx,
                "Best Transform + Standard": tx_std,
                "Tx+Std + L2": rfm_norm_map["Tx+Std + L2 Norm"][:, rfm_idx],
        }

    # --- B. Transaction-level features (active positive merchandise lines) ---
    active_tx = tx_df[
        (~tx_df["is_non_merchandise"])
        & (tx_df["net_quantity_raw"] > 0)
        & (tx_df["unit_price_raw"] > 0)
        & (tx_df["net_line_revenue_raw"] > 0)
    ]
    tx_cols = [c for c, _ in TX_COMPARE_SPECS]
    X_tx_raw = active_tx[tx_cols].to_numpy(dtype=np.float64)
    X_tx_l1 = Normalizer(norm="l1").fit_transform(X_tx_raw)
    X_tx_l2 = Normalizer(norm="l2").fit_transform(X_tx_raw)
    X_tx_max = Normalizer(norm="max").fit_transform(X_tx_raw)

    for idx_t, (col, label) in enumerate(TX_COMPARE_SPECS):
        raw = X_tx_raw[:, idx_t]
        raw_abs_sk = abs(_safe_skew(raw))
        rows.append(_summarize_vector("Transaction", label, "1. Original", "Raw", raw, raw_abs_sk))

        q25, q75 = np.quantile(raw, [0.25, 0.75])
        iqr_v = q75 - q25
        iqr_cap = np.clip(raw, q25 - 1.5 * iqr_v, q75 + 1.5 * iqr_v) if iqr_v > 0 else raw.copy()
        w99 = PercentileClipper(0.01, 0.99).fit_transform(raw)
        w995 = PercentileClipper(0.005, 0.995).fit_transform(raw)
        rows.append(_summarize_vector("Transaction", label, "2. Outlier-Treated", "IQR Capped (1.5x)", iqr_cap, raw_abs_sk))
        rows.append(_summarize_vector("Transaction", label, "2. Outlier-Treated", "Winsor (P1-P99)", w99, raw_abs_sk))
        rows.append(_summarize_vector("Transaction", label, "2. Outlier-Treated", "Winsor (P0.5-P99.5)", w995, raw_abs_sk))

        v_log = np.log1p(np.clip(raw, 0.0, None))
        v_sqrt = np.sqrt(np.clip(raw, 0.0, None))
        v_cbrt = np.cbrt(np.clip(raw, 0.0, None))
        v_bc, lam_bc, ov_bc = _apply_power_transform_safe(raw, "box-cox")
        v_yj, lam_yj, ov_yj = _apply_power_transform_safe(raw, "yeo-johnson")
        lambda_meta[f"Transaction::{col}"] = {
            "boxcox_lambda": round(lam_bc, 4) if lam_bc is not None else None,
            "boxcox_overflow": ov_bc,
            "yeojohnson_lambda": round(lam_yj, 4) if lam_yj is not None else None,
            "yeojohnson_overflow": ov_yj,
        }
        rows.append(_summarize_vector("Transaction", label, "3. Transformed", "Log1p", v_log, raw_abs_sk))
        rows.append(_summarize_vector("Transaction", label, "3. Transformed", "Sqrt", v_sqrt, raw_abs_sk))
        rows.append(_summarize_vector("Transaction", label, "3. Transformed", "Cbrt", v_cbrt, raw_abs_sk))
        rows.append(_summarize_vector("Transaction", label, "3. Transformed", "Box-Cox (pure)", v_bc, raw_abs_sk))
        rows.append(_summarize_vector("Transaction", label, "3. Transformed", "Yeo-Johnson (pure)", v_yj, raw_abs_sk))

        log_2d = v_log.reshape(-1, 1)
        log_std = StandardScaler().fit_transform(log_2d).ravel()
        rows.append(_summarize_vector("Transaction", label, "4. Scaled (Raw)", "Raw + Standard", StandardScaler().fit_transform(raw.reshape(-1, 1)).ravel(), raw_abs_sk))
        rows.append(_summarize_vector("Transaction", label, "4. Scaled (Tx)", "Log1p + Standard", log_std, raw_abs_sk))
        rows.append(_summarize_vector("Transaction", label, "4. Scaled (Tx)", "Log1p + MinMax", MinMaxScaler().fit_transform(log_2d).ravel(), raw_abs_sk))
        rows.append(_summarize_vector("Transaction", label, "4. Scaled (Tx)", "Log1p + Robust", RobustScaler().fit_transform(log_2d).ravel(), raw_abs_sk))
        rows.append(_summarize_vector("Transaction", label, "5. Normalized", "Raw + L1 Norm", X_tx_l1[:, idx_t], raw_abs_sk))
        rows.append(_summarize_vector("Transaction", label, "5. Normalized", "Raw + L2 Norm", X_tx_l2[:, idx_t], raw_abs_sk))
        rows.append(_summarize_vector("Transaction", label, "5. Normalized", "Raw + Max Norm", X_tx_max[:, idx_t], raw_abs_sk))

        # Bounded sample for crisp fast histograms
        rng = np.random.default_rng(42)
        p_idx = rng.choice(len(raw), size=min(100000, len(raw)), replace=False)
        tx_plot_cache[label] = {
            "Raw": raw[p_idx],
            "Winsor (P1-P99)": w99[p_idx],
            "Log1p": v_log[p_idx],
            "Log1p + Std": log_std[p_idx],
        }

    return pd.DataFrame(rows), cust_plot_cache, tx_plot_cache, lambda_meta


def analyze_outlier_treatment_impact(
    tx_df: pd.DataFrame,
    cust_df: pd.DataFrame,
) -> pd.DataFrame:
    """Quantify exact impact of outlier capping/winsorization vs. log1p vs. hybrid."""
    active_tx = tx_df[
        (~tx_df["is_non_merchandise"])
        & (tx_df["net_quantity_raw"] > 0)
        & (tx_df["unit_price_raw"] > 0)
        & (tx_df["net_line_revenue_raw"] > 0)
    ]
    targets = [
        ("Customer", "Monetary Value (GBP)", cust_df["monetary_value_gbp"].fillna(0.0).to_numpy(dtype=np.float64)),
        ("Customer", "Frequency (Orders)", cust_df["purchase_frequency"].fillna(0.0).to_numpy(dtype=np.float64)),
        ("Transaction", "Tx Quantity", active_tx["net_quantity_raw"].to_numpy(dtype=np.float64)),
        ("Transaction", "Tx Unit Price (GBP)", active_tx["unit_price_raw"].to_numpy(dtype=np.float64)),
    ]
    rows: list[dict[str, Any]] = []
    for table, feat_label, raw in targets:
        raw_mean = float(np.mean(raw))
        raw_std = max(float(np.std(raw, ddof=0)), 1e-9)
        raw_max = max(float(np.max(raw)), 1e-9)
        raw_sum = max(float(np.sum(raw)), 1e-9)
        raw_sk = _safe_skew(raw)

        q25, q75 = np.quantile(raw, [0.25, 0.75])
        iqr = q75 - q25
        iqr_c = np.clip(raw, q25 - 1.5 * iqr, q75 + 1.5 * iqr) if iqr > 0 else raw.copy()
        w99 = PercentileClipper(0.01, 0.99).fit_transform(raw)
        w995 = PercentileClipper(0.005, 0.995).fit_transform(raw)
        v_log = np.log1p(np.clip(raw, 0.0, None))
        w99_log = np.log1p(np.clip(w99, 0.0, None))

        methods = [
            ("0. Raw (Untreated)", raw, False),
            ("1. IQR Cap (1.5x)", iqr_c, False),
            ("2. Winsor (P1-P99)", w99, False),
            ("3. Winsor (P0.5-P99.5)", w995, False),
            ("4. Log1p (No Cap)", v_log, True),
            ("5. Winsor P1-P99 + Log1p", w99_log, True),
        ]
        for m_name, arr, is_log_scale in methods:
            pct_capped = float(np.mean(np.abs(arr - raw) > 1e-9) * 100.0) if not is_log_scale else (
                float(np.mean(np.abs(w99 - raw) > 1e-9) * 100.0) if "Winsor" in m_name else 0.0
            )
            sk = _safe_skew(arr)
            # For log-scale variants, sum-retained check refers to original GBP total before transform
            sum_ret = 100.0 if m_name == "4. Log1p (No Cap)" else (
                float(np.sum(w99) / raw_sum * 100.0) if m_name == "5. Winsor P1-P99 + Log1p"
                else float(np.sum(arr) / raw_sum * 100.0)
            )
            rows.append(
                {
                    "table": table,
                    "feature": feat_label,
                    "treatment": m_name,
                    "rows_capped_pct": round(pct_capped, 2),
                    "mean": round(float(np.mean(arr)), 3),
                    "std": round(float(np.std(arr, ddof=0)), 3),
                    "max": round(float(np.max(arr)), 3),
                    "skewness": round(sk, 4),
                    "abs_skew_reduction_pct": round((1.0 - abs(sk) / max(abs(raw_sk), 1e-9)) * 100.0, 2),
                    "std_reduction_pct": round((1.0 - float(np.std(arr, ddof=0)) / raw_std) * 100.0, 2),
                    "max_compression_x": round(raw_max / max(float(np.max(arr)), 1e-9), 2),
                    "total_sum_retained_pct": round(sum_ret, 2),
                }
            )
    return pd.DataFrame(rows)


def benchmark_preprocessing_combinations(
    tx_df: pd.DataFrame,
    cust_df: pd.DataFrame,
    horizon_days: int = 180,
    n_splits: int = 5,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """
    Evaluate 8 concrete leak-free preprocessing combinations across:
      1. Supervised 180d repeat purchase (5-Fold Stratified CV: LR, KNN, RF)
      2. Unsupervised Customer K-Means (k=4) on full RFM table (n=5,839)
    """
    rfm_tx_fn = FunctionTransformer(_rfm_domain_transform, validate=False)
    combos: list[tuple[str, list[tuple[str, Any]]]] = [
        ("1. Raw (None)", []),
        ("2. Raw + Standard", [("sc", StandardScaler())]),
        ("3. Winsor(P1-P99) + Std", [("clip", PercentileClipper(0.01, 0.99)), ("sc", StandardScaler())]),
        ("4. Tx(Cbrt/Log1p) + Std", [("tx", rfm_tx_fn), ("sc", StandardScaler())]),
        ("5. Tx + MinMax", [("tx", rfm_tx_fn), ("sc", MinMaxScaler())]),
        ("6. Tx + Robust", [("tx", rfm_tx_fn), ("sc", RobustScaler())]),
        ("7. Winsor + Tx + Std", [("clip", PercentileClipper(0.01, 0.99)), ("tx", rfm_tx_fn), ("sc", StandardScaler())]),
        ("8. Tx + Std + L2 Norm", [("tx", rfm_tx_fn), ("sc", StandardScaler()), ("nm", Normalizer(norm="l2"))]),
    ]

    # 1. Supervised leak-free temporal repeat purchase
    active = tx_df[
        (~tx_df["is_non_merchandise"])
        & (tx_df["net_quantity_raw"] > 0)
        & (tx_df["unit_price_raw"] > 0)
        & (tx_df["customer_id"].notna())
    ].copy()
    max_dt = active["invoice_date"].max()
    cutoff = max_dt - pd.Timedelta(days=horizon_days)
    hist = active[active["invoice_date"] < cutoff]
    future_buyers = set(active[active["invoice_date"] >= cutoff]["customer_id"].unique())

    sup_rows: list[dict[str, Any]] = []
    task_meta: dict[str, Any] = {}
    if len(hist) >= 30:
        feat = (
            hist.groupby("customer_id", as_index=False)
            .agg(
                last_dt=("invoice_date", "max"),
                purchase_frequency=("invoice_no", "nunique"),
                monetary_value_gbp=("net_line_revenue_raw", "sum"),
                total_quantity=("net_quantity_raw", "sum"),
                distinct_skus=("stock_code_norm", "nunique"),
            )
        )
        feat["recency_days"] = ((cutoff - feat["last_dt"]).dt.total_seconds() / 86400.0).clip(lower=0.0)
        feat["aov_gbp"] = feat["monetary_value_gbp"] / feat["purchase_frequency"].clip(lower=1)
        feat_cols = ["recency_days", "purchase_frequency", "monetary_value_gbp", "aov_gbp", "total_quantity", "distinct_skus"]
        X_ml = feat[feat_cols].to_numpy(dtype=np.float64)
        y_ml = feat["customer_id"].isin(future_buyers).astype(int).to_numpy()
        task_meta = {
            "cutoff_date": cutoff.isoformat(),
            "historical_customers": int(len(X_ml)),
            "positive_rate_pct": round(float(y_ml.mean()) * 100.0, 2),
        }

        if len(np.unique(y_ml)) == 2 and int(np.bincount(y_ml).min()) >= n_splits:
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
            models = [
                ("Logistic Regression", LogisticRegression(max_iter=1000, random_state=random_state)),
                ("KNN (k=15)", KNeighborsClassifier(n_neighbors=15)),
                ("Random Forest", RandomForestClassifier(n_estimators=100, max_depth=8, random_state=random_state, n_jobs=-1)),
            ]
            for c_name, steps in combos:
                for m_name, est in models:
                    pipe = Pipeline(steps + [("model", est)])
                    sc = cross_validate(pipe, X_ml, y_ml, cv=cv, scoring={"roc_auc": "roc_auc", "f1": "f1"})
                    sup_rows.append(
                        {
                            "combination": c_name,
                            "model": m_name,
                            "cv_roc_auc": round(float(np.mean(sc["test_roc_auc"])), 4),
                            "cv_roc_auc_std": round(float(np.std(sc["test_roc_auc"])), 4),
                            "cv_f1": round(float(np.mean(sc["test_f1"])), 4),
                        }
                    )

    # 2. Unsupervised K-Means (k=4) on customer RFM
    X_rfm = cust_df[["recency_days", "purchase_frequency", "monetary_value_gbp"]].fillna(0.0).clip(lower=0.0).to_numpy(dtype=np.float64)
    rng = np.random.default_rng(random_state)
    sil_idx = rng.choice(len(X_rfm), size=min(3500, len(X_rfm)), replace=False)
    km_rows: list[dict[str, Any]] = []
    if len(X_rfm) >= 12:
        for c_name, steps in combos:
            mat = Pipeline(steps).fit_transform(X_rfm) if steps else X_rfm.copy()
            km = KMeans(n_clusters=4, n_init=10, random_state=random_state)
            labels = km.fit_predict(mat)
            counts = np.bincount(labels, minlength=4)
            lg_pct = float(counts.max() / len(labels) * 100.0)
            sm_cnt = int(counts.min())
            sil_euc = float(silhouette_score(mat[sil_idx], labels[sil_idx], metric="euclidean")) if len(np.unique(labels[sil_idx])) > 1 else 0.0
            nz = np.linalg.norm(mat[sil_idx], axis=1) > 1e-12
            sil_cos = float(silhouette_score(mat[sil_idx][nz], labels[sil_idx][nz], metric="cosine")) if nz.sum() > 10 and len(np.unique(labels[sil_idx][nz])) > 1 else 0.0
            db = float(davies_bouldin_score(mat, labels)) if len(np.unique(labels)) > 1 else 0.0
            km_rows.append(
                {
                    "combination": c_name,
                    "silhouette_euc": round(sil_euc, 4),
                    "silhouette_cos": round(sil_cos, 4),
                    "davies_bouldin": round(db, 4),
                    "largest_cluster_pct": round(lg_pct, 2),
                    "smallest_cluster_n": sm_cnt,
                    "verdict": "Degenerate (>85% blob)" if lg_pct > 85.0 else "Balanced segments",
                }
            )
    return pd.DataFrame(sup_rows), pd.DataFrame(km_rows), task_meta


def build_recommendations_table() -> pd.DataFrame:
    """Empirical Sprint 04 final preprocessing blueprint mapped per RetailPulse task."""
    return pd.DataFrame(
        [
            ("KPI / BI Reporting", "Preserve Raw", "None", "None", "None", "Keep true whales & returns intact"),
            ("Logistic Regression / Ridge", "Optional P99 Clip", "Cbrt(R), Log1p(F,M,Qty)", "StandardScaler", "None", "Grouped OHE / Cyclic sin-cos"),
            ("RBF SVM / Neural Net / MLP", "P1-P99 Clip", "Cbrt(R), Log1p(F,M,Qty)", "StandardScaler / MinMax", "None", "Grouped OHE / Cyclic sin-cos"),
            ("KNN Classifier / Distance", "P1-P99 Clip", "Cbrt(R), Log1p(F,M,Qty)", "MinMax / Standard", "Optional L2", "Grouped OHE / Cyclic sin-cos"),
            ("Random Forest / XGBoost / LGBM", "None (Preserve Tail)", "None (Optional Log)", "None", "None", "Freq / Binary / OOF Target"),
            ("K-Means RFM (Magnitude)", "None / P99.5", "Cbrt(R), Log1p(F,M)", "StandardScaler", "None", "Avoid raw blob (98.7%)"),
            ("K-Means RFM (Personas)", "None / P99.5", "Cbrt(R), Log1p(F,M)", "StandardScaler", "L2 Normalizer", "Spherical Cos Sil = 0.661"),
            ("Top-SKU Basket / RecSys", "None", "None / TF-IDF", "None", "L2 / L1 Normalizer", "Matches mix regardless of scale"),
        ],
        columns=["Task / Model Family", "Outlier Policy", "Transform", "Scaling (Col-wise)", "Norm (Row-wise)", "Encoding / Key Note"],
    )


def plot_stage_by_stage_rfm_evolution(
    cust_plot_cache: dict[str, dict[str, np.ndarray]],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart 1: 3x5 Before -> After evolution of Customer RFM across all 5 pipeline stages."""
    sns.set_theme(style="whitegrid", context="notebook")
    feats = [f for f in ("Recency (Days)", "Frequency (Orders)", "Monetary Value (GBP)") if f in cust_plot_cache]
    stages = list(cust_plot_cache[feats[0]].keys())
    colors = ["#DC2626", "#D97706", "#7C3AED", "#2563EB", "#0D9488"]

    fig, axes = plt.subplots(len(feats), len(stages), figsize=(19.2, 10.6))
    fig.suptitle(
        "Sprint 04 (Part 08) — Customer RFM Before-and-After Pipeline Evolution (Raw -> Normalized)",
        fontsize=14.5,
        fontweight="bold",
    )
    for r, feat in enumerate(feats):
        for c, st in enumerate(stages):
            ax = axes[r, c]
            vals = cust_plot_cache[feat][st]
            sk = _safe_skew(vals)
            # Clip display strictly on extreme Raw tail so shape stays visible, while printing true max
            disp = vals
            subnote = ""
            if st == "Raw" and abs(sk) > 4.0:
                hi = float(np.quantile(vals, 0.99))
                disp = vals[vals <= hi]
                subnote = f"\n(plot <= P99={hi:,.0f})"
            ax.hist(disp, bins=26, color=colors[c], alpha=0.84, edgecolor="white")
            ax.set_title(
                f"{st}\n$\\mu$={vals.mean():.2f}, $\\sigma$={vals.std():.2f}, skew={sk:.2f}{subnote}",
                fontsize=7.9,
                fontweight="bold",
            )
            if c == 0:
                ax.set_ylabel(feat, fontweight="bold", fontsize=9.2)
            ax.set_xlabel(f"[{vals.min():.1f}, {vals.max():,.1f}]", fontsize=7.2)
            ax.tick_params(labelsize=7.2)

    fig.subplots_adjust(hspace=0.58, wspace=0.26, top=0.89)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_tx_before_after_distributions(
    tx_plot_cache: dict[str, dict[str, np.ndarray]],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart 2: 3x4 Before -> After evolution of Transaction Quantity, Price, and Line Revenue."""
    sns.set_theme(style="whitegrid", context="notebook")
    feats = list(tx_plot_cache.keys())
    stages = list(tx_plot_cache[feats[0]].keys())
    colors = ["#DC2626", "#D97706", "#7C3AED", "#2563EB"]

    fig, axes = plt.subplots(len(feats), len(stages), figsize=(17.8, 10.2))
    fig.suptitle(
        "Sprint 04 (Part 08) — Transaction Features Before-and-After (Active Merchandise Sample)",
        fontsize=14,
        fontweight="bold",
    )
    for r, feat in enumerate(feats):
        for c, st in enumerate(stages):
            ax = axes[r, c]
            vals = tx_plot_cache[feat][st]
            sk = _safe_skew(vals)
            disp = vals
            note = ""
            if st == "Raw":
                hi = float(np.quantile(vals, 0.99))
                disp = vals[vals <= hi]
                note = f"\n(plot <= P99={hi:,.1f})"
            ax.hist(disp, bins=26, color=colors[c], alpha=0.84, edgecolor="white")
            ax.set_title(
                f"{st}\n$\\mu$={vals.mean():.2f}, $\\sigma$={vals.std():.2f}, skew={sk:.2f}{note}",
                fontsize=8.1,
                fontweight="bold",
            )
            if c == 0:
                ax.set_ylabel(feat, fontweight="bold", fontsize=9.2)
            ax.set_xlabel(f"[{vals.min():.1f}, {vals.max():,.1f}]", fontsize=7.5)
            ax.tick_params(labelsize=7.4)

    fig.subplots_adjust(hspace=0.56, wspace=0.25, top=0.89)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_skewness_and_outlier_impact(
    master_df: pd.DataFrame,
    outlier_df: pd.DataFrame,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart 3: Skewness Dumbbell (Raw -> Winsor -> Transform -> Scaled) & Outlier Treatment Impact."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(18.4, 6.6))
    fig.suptitle(
        "Sprint 04 (Part 08) — Skewness Collapse Across Stages & Outlier Treatment Tradeoffs",
        fontsize=14,
        fontweight="bold",
    )

    # Left: |Skewness| dumbbell for key features
    key_feats = [
        "Monetary Value (GBP)", "Frequency (Orders)", "AOV (GBP)",
        "Tx Quantity", "Tx Unit Price (GBP)", "Tx Line Revenue (GBP)", "Recency (Days)",
    ]
    key_feats = [f for f in key_feats if f in master_df["feature"].unique()]
    y_pos = np.arange(len(key_feats))

    def _get_abs_sk(feat: str, stage: str, meth_prefix: str) -> float:
        sub = master_df[(master_df["feature"] == feat) & (master_df["stage_group"] == stage) & (master_df["method"].str.startswith(meth_prefix))]
        return abs(float(sub["skewness"].iloc[0])) if len(sub) > 0 else np.nan

    s_raw = [_get_abs_sk(f, "1. Original", "Raw") for f in key_feats]
    s_win = [_get_abs_sk(f, "2. Outlier-Treated", "Winsor (P1-P99)") for f in key_feats]
    s_tx = [_get_abs_sk(f, "3. Transformed", "Cbrt" if "Recency" in f else "Log1p") for f in key_feats]
    s_sc = [_get_abs_sk(f, "4. Scaled (Tx)", "Cbrt + Standard" if "Recency" in f else "Log1p + Standard") for f in key_feats]

    for i in range(len(key_feats)):
        axes[0].plot([s_tx[i], s_raw[i]], [i, i], color="#94A3B8", linewidth=1.6, zorder=1)
    axes[0].scatter(s_raw, y_pos, color="#DC2626", s=65, label="Raw (Original)", zorder=4)
    axes[0].scatter(s_win, y_pos, color="#D97706", s=58, marker="s", label="Winsor (P1-P99)", zorder=4)
    axes[0].scatter(s_tx, y_pos, color="#7C3AED", s=68, marker="D", label="Best Tx (Log1p/Cbrt)", zorder=5)
    axes[0].scatter(s_sc, y_pos, color="#0D9488", s=40, marker="x", linewidths=2.0, label="Tx + Std (Identical!)", zorder=6)
    axes[0].set_xscale("symlog", linthresh=1.0)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(key_feats, fontsize=8.7, fontweight="bold")
    axes[0].set_xlabel("|Skewness| (Symlog Scale — Scaling Overlaps Tx Exactly!)")
    axes[0].set_title("Skewness Reduction: Capping vs. Transform vs. Scaling", fontweight="bold")
    axes[0].legend(loc="lower right", fontsize=8.0)

    # Right: Monetary Value outlier treatment tradeoffs (% Std Red, % Skew Red, % Total Sum Retained)
    mon = outlier_df[outlier_df["feature"] == "Monetary Value (GBP)"].copy()
    mon = mon[mon["treatment"] != "0. Raw (Untreated)"]
    short_t = [t.split(". ", 1)[-1].replace(" + ", "\n+") for t in mon["treatment"]]
    x = np.arange(len(mon))
    w = 0.25
    b1 = axes[1].bar(x - w, mon["std_reduction_pct"], width=w, color="#2563EB", label="SD Reduction %")
    b2 = axes[1].bar(x, mon["abs_skew_reduction_pct"], width=w, color="#7C3AED", label="|Skew| Reduction %")
    b3 = axes[1].bar(x + w, mon["total_sum_retained_pct"], width=w, color="#0D9488", label="GBP Sum Retained %")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short_t, fontsize=7.9)
    axes[1].set_ylim(0, 118)
    axes[1].set_ylabel("Percentage (%)")
    axes[1].set_title("Customer Monetary Value: Outlier Treatment Tradeoffs", fontweight="bold")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=8.2)
    for grp in (b1, b2, b3):
        for bar in grp:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold")

    fig.subplots_adjust(wspace=0.28, bottom=0.20, top=0.86)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_mean_std_minmax_heatmap(
    master_df: pd.DataFrame,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart 4: Compact heatmaps comparing |Skewness| and SD/IQR Outlier-Spread Ratio across stages."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(17.8, 6.2))
    fig.suptitle(
        "Sprint 04 (Part 08) — Cross-Stage Distribution Diagnostics (|Skewness| & SD/IQR Tail Ratio)",
        fontsize=14,
        fontweight="bold",
    )

    stage_methods = [
        ("Raw", "1. Original", "Raw"),
        ("IQR Cap", "2. Outlier-Treated", "IQR Capped (1.5x)"),
        ("Winsor P99", "2. Outlier-Treated", "Winsor (P1-P99)"),
        ("Log1p", "3. Transformed", "Log1p"),
        ("Cbrt", "3. Transformed", "Cbrt"),
        ("Yeo-Johnson", "3. Transformed", "Yeo-Johnson (pure)"),
        ("Tx+Std", "4. Scaled (Tx)", "Standard"),
        ("Tx+MinMax", "4. Scaled (Tx)", "MinMax"),
        ("Tx+Robust", "4. Scaled (Tx)", "Robust"),
    ]
    feats = ["Recency (Days)", "Frequency (Orders)", "Monetary Value (GBP)", "AOV (GBP)", "Tx Quantity", "Tx Unit Price (GBP)", "Tx Line Revenue (GBP)"]
    feats = [f for f in feats if f in master_df["feature"].unique()]

    sk_mat = np.full((len(feats), len(stage_methods)), np.nan)
    sd_iqr_mat = np.full((len(feats), len(stage_methods)), np.nan)
    for r, feat in enumerate(feats):
        for c, (_, st, kw) in enumerate(stage_methods):
            sub = master_df[(master_df["feature"] == feat) & (master_df["stage_group"] == st) & (master_df["method"].str.contains(kw, regex=False))]
            if len(sub) > 0:
                sk_mat[r, c] = abs(float(sub["skewness"].iloc[0]))
                sd_iqr_mat[r, c] = float(sub["std_to_iqr_ratio"].iloc[0])

    col_labels = [x[0] for x in stage_methods]
    sns.heatmap(
        sk_mat, annot=True, fmt=".2f", cmap="YlOrRd", vmin=0, vmax=6.0,
        xticklabels=col_labels, yticklabels=feats, ax=axes[0], cbar_kws={"label": "|Skewness| (capped color at 6)"},
        annot_kws={"size": 8.0}, linewidths=0.5,
    )
    axes[0].set_title("|Skewness| Across Preprocessing Stages", fontweight="bold")
    axes[0].tick_params(axis="x", rotation=30, labelsize=8.3)
    axes[0].tick_params(axis="y", rotation=0, labelsize=8.5)

    sns.heatmap(
        sd_iqr_mat, annot=True, fmt=".2f", cmap="PuBuGn", vmin=0.5, vmax=3.0,
        xticklabels=col_labels, yticklabels=[""] * len(feats), ax=axes[1], cbar_kws={"label": "SD / IQR Ratio (~0.74 = Normal)"},
        annot_kws={"size": 8.0}, linewidths=0.5,
    )
    axes[1].set_title("Tail Spread Diagnostic: SD / IQR (Gaussian ~ 0.74)", fontweight="bold")
    axes[1].tick_params(axis="x", rotation=30, labelsize=8.3)

    fig.subplots_adjust(wspace=0.12, bottom=0.18, top=0.86)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_preprocessing_combination_benchmark(
    sup_df: pd.DataFrame,
    km_df: pd.DataFrame,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart 5: Leak-free 5-fold CV ROC-AUC + K-Means k=4 benchmark across 8 combinations."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(18.8, 6.8))
    fig.suptitle(
        "Sprint 04 (Part 08) — End-to-End Preprocessing Combination Benchmark (Supervised & K-Means)",
        fontsize=14,
        fontweight="bold",
    )

    if len(sup_df) > 0:
        piv = sup_df.pivot(index="combination", columns="model", values="cv_roc_auc")
        piv.index = [i.split(". ", 1)[-1].replace(" + ", "\n+") for i in piv.index]
        piv.plot(kind="bar", ax=axes[0], width=0.72, color=["#2563EB", "#7C3AED", "#0D9488"])
        ymin = max(0.50, float(sup_df["cv_roc_auc"].min()) - 0.04)
        ymax = min(0.95, float(sup_df["cv_roc_auc"].max()) + 0.04)
        axes[0].set_ylim(ymin, ymax)
        axes[0].set_ylabel("5-Fold Stratified CV ROC-AUC")
        axes[0].set_xlabel("")
        axes[0].set_title("180-Day Repeat Purchase (Leak-Free Pipeline)", fontweight="bold")
        axes[0].tick_params(axis="x", rotation=22, labelsize=7.7)
        axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, fontsize=8.3)
        for c in axes[0].containers:
            axes[0].bar_label(c, fmt="%.3f", padding=2, fontsize=6.5, rotation=90)

    if len(km_df) > 0:
        x = np.arange(len(km_df))
        w = 0.34
        short_k = [i.split(". ", 1)[-1].replace(" + ", "\n+") for i in km_df["combination"]]
        axes[1].bar(x - w / 2, km_df["silhouette_euc"], width=w, color="#2563EB", label="Silhouette (Euc)")
        axes[1].bar(x + w / 2, km_df["silhouette_cos"], width=w, color="#0D9488", label="Silhouette (Cos)")
        axes[1].axhline(0.0, color="#111827", linewidth=0.9)
        smin = min(-0.08, float(km_df[["silhouette_euc", "silhouette_cos"]].min().min()) - 0.12)
        smax = max(0.65, float(km_df[["silhouette_euc", "silhouette_cos"]].max().max()) + 0.18)
        axes[1].set_ylim(smin, smax)
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(short_k, fontsize=7.6, rotation=22, ha="right")
        axes[1].set_ylabel("Silhouette Score (Negative Values Shown Below 0)")
        axes[1].set_title("Customer K-Means (k=4): Silhouette vs. Largest Cluster %", fontweight="bold")

        axr = axes[1].twinx()
        axr.plot(x, km_df["largest_cluster_pct"], color="#DC2626", marker="o", linewidth=2.0, label="Largest Cluster %")
        axr.axhline(85.0, color="#DC2626", linestyle="--", linewidth=1.0, alpha=0.6)
        axr.set_ylabel("Largest Cluster Share (%)", color="#DC2626")
        axr.set_ylim(0, 112)
        axr.grid(False)
        l1, lb1 = axes[1].get_legend_handles_labels()
        l2, lb2 = axr.get_legend_handles_labels()
        axes[1].legend(l1 + l2, lb1 + lb2, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, fontsize=8.0)

    fig.subplots_adjust(wspace=0.28, bottom=0.26, top=0.86)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_final_preprocessing_decision_matrix(
    rec_df: pd.DataFrame,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart 6: Clean visual blueprint summarizing Sprint 04 optimal preprocessing per model family."""
    sns.set_theme(style="white", context="notebook")
    fig, ax = plt.subplots(figsize=(17.2, 5.4))
    ax.axis("off")
    fig.suptitle(
        "Sprint 04 (Part 08) — RetailPulse Master Preprocessing Decision Blueprint (For Sprint 05)",
        fontsize=14.2,
        fontweight="bold",
        y=0.96,
    )

    tbl = ax.table(
        cellText=rec_df.values,
        colLabels=rec_df.columns,
        cellLoc="center",
        loc="center",
        colWidths=[0.20, 0.14, 0.17, 0.16, 0.13, 0.20],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9.0)
    tbl.scale(1.0, 2.05)

    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#CBD5E1")
        if r == 0:
            cell.set_facecolor("#1E293B")
            cell.set_text_props(color="white", fontweight="bold")
        else:
            val = str(rec_df.iloc[r - 1, c])
            if c == 0:
                cell.set_facecolor("#F1F5F9")
                cell.set_text_props(fontweight="bold", color="#0F172A")
            elif "Preserve" in val or "None" in val:
                cell.set_facecolor("#F8FAFC")
                cell.set_text_props(color="#475569")
            elif "StandardScaler" in val or "MinMax" in val or "Log1p" in val:
                cell.set_facecolor("#DBEAFE")
                cell.set_text_props(color="#1E3A8A", fontweight="bold")
            elif "L2" in val or "L1" in val:
                cell.set_facecolor("#CCFBF1")
                cell.set_text_props(color="#115E59", fontweight="bold")
            else:
                cell.set_facecolor("#FEF3C7")
                cell.set_text_props(color="#78350F")

    fig.subplots_adjust(top=0.88, bottom=0.05)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def render_comparison_report(
    master_df: pd.DataFrame,
    outlier_df: pd.DataFrame,
    sup_df: pd.DataFrame,
    km_df: pd.DataFrame,
    rec_df: pd.DataFrame,
    lineage: dict[str, Any],
    lambda_meta: dict[str, Any],
    task_meta: dict[str, Any],
) -> str:
    """Render comprehensive UTF-8 Markdown report for Sprint 04 Part 08."""
    # Concise key-stage table for core features
    focus_rows = master_df[
        master_df["feature"].isin(["Recency (Days)", "Frequency (Orders)", "Monetary Value (GBP)", "Tx Quantity", "Tx Unit Price (GBP)", "Tx Line Revenue (GBP)"])
        & (
            (master_df["stage_group"] == "1. Original")
            | (master_df["method"].isin(["Winsor (P1-P99)", "IQR Capped (1.5x)", "Log1p", "Cbrt", "Log1p + Standard", "Cbrt + Standard", "Log1p + MinMax", "Cbrt + MinMax", "Log1p + Robust", "Cbrt + Robust", "Raw + L2 Norm", "Tx+Std + L2 Norm"]))
        )
    ]

    lines = [
        "# Sprint 04 (Part 08) — Systematic Feature Distribution & Preprocessing Comparison Report",
        "",
        f"- **Generated (UTC):** `{datetime.now(timezone.utc).isoformat()}`",
        f"- **Lineage Audit:** `transactions_normalized.parquet` `{tuple(lineage['tx_shape'])}` (`{lineage['tx_mem_mb']} MB`), `customers_normalized.parquet` `{tuple(lineage['cust_shape'])}` (`{lineage['cust_mem_mb']} MB`).",
        f"- **Part 04 Overflow Columns Absent:** `{len(lineage['forbidden_overflow_cols_present']) == 0}` (`{lineage['forbidden_overflow_cols_present']}`).",
        f"- **Non-Finite Values Detected Across Comparison Matrix:** `{int((~master_df['is_finite']).sum())}` rows.",
        "",
        "## 1. Power-Transform Optimal Lambda Summary (Pure, Unstandardized)",
        "",
        "| Table::Feature | Box-Cox Lambda | Overflow? | Yeo-Johnson Lambda | Overflow? |",
        "| :--- | ---: | :--- | ---: | :--- |",
    ]
    for k, v in lambda_meta.items():
        lines.append(
            f"| `{k}` | {v['boxcox_lambda']} | {v['boxcox_overflow']} | {v['yeojohnson_lambda']} | {v['yeojohnson_overflow']} |"
        )

    lines.extend(
        [
            "",
            "## 2. Core Distribution Comparison Table (Original -> Treated -> Transformed -> Scaled -> Normalized)",
            "",
            "| Table | Feature | Stage | Method | Min | Mean | SD | Max | Skew | Skew Red % |",
            "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for _, r in focus_rows.iterrows():
        lines.append(
            f"| {r['table']} | **{r['feature']}** | {r['stage_group']} | {r['method']} | "
            f"{r['min']:,.2f} | {r['mean']:,.2f} | {r['std']:,.2f} | {r['max']:,.2f} | "
            f"{r['skewness']:.3f} | {r['abs_skew_reduction_pct']:.1f}% |"
        )

    lines.extend(
        [
            "",
            "## 3. Impact of Outlier Treatment (IQR vs. Winsorization vs. Log1p vs. Hybrid)",
            "",
            "| Table | Feature | Treatment | Capped % | SD Red % | Skew | Skew Red % | Max Compress | Sum Retained % |",
            "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for _, r in outlier_df.iterrows():
        lines.append(
            f"| {r['table']} | {r['feature']} | **{r['treatment']}** | {r['rows_capped_pct']:.2f}% | "
            f"{r['std_reduction_pct']:.1f}% | {r['skewness']:.3f} | {r['abs_skew_reduction_pct']:.1f}% | "
            f"{r['max_compression_x']:,.1f}x | {r['total_sum_retained_pct']:.1f}% |"
        )

    lines.extend(
        [
            "",
            f"## 4. End-to-End Combination Benchmark — Supervised 180d Repeat Purchase (`n={task_meta.get('historical_customers', 0):,}`)",
            "",
            "| Combination | Logistic Reg AUC | KNN AUC | Random Forest AUC | Best F1 (LR / KNN / RF) |",
            "| :--- | ---: | ---: | ---: | :--- |",
        ]
    )
    if len(sup_df) > 0:
        piv_auc = sup_df.pivot(index="combination", columns="model", values="cv_roc_auc")
        piv_f1 = sup_df.pivot(index="combination", columns="model", values="cv_f1")
        for c in piv_auc.index:
            lines.append(
                f"| **{c}** | {piv_auc.loc[c, 'Logistic Regression']:.4f} | {piv_auc.loc[c, 'KNN (k=15)']:.4f} | "
                f"{piv_auc.loc[c, 'Random Forest']:.4f} | {piv_f1.loc[c, 'Logistic Regression']:.3f} / "
                f"{piv_f1.loc[c, 'KNN (k=15)']:.3f} / {piv_f1.loc[c, 'Random Forest']:.3f} |"
            )

    lines.extend(
        [
            "",
            "## 5. End-to-End Combination Benchmark — Customer K-Means (k=4)",
            "",
            "| Combination | Sil (Euc) | Sil (Cos) | Davies-B | Largest % | Smallest n | Verdict |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
        ]
    )
    for _, r in km_df.iterrows():
        lines.append(
            f"| **{r['combination']}** | {r['silhouette_euc']:.4f} | {r['silhouette_cos']:.4f} | "
            f"{r['davies_bouldin']:.4f} | {r['largest_cluster_pct']:.2f}% | {int(r['smallest_cluster_n']):,} | {r['verdict']} |"
        )

    lines.extend(
        [
            "",
            "## 6. Final RetailPulse Preprocessing Selection Matrix (Sprint 05 Handoff)",
            "",
            "| Task / Model Family | Outlier Policy | Transform | Scaling | Normalization | Encoding / Key Note |",
            "| :--- | :--- | :--- | :--- | :--- | :--- |",
        ]
    )
    for _, r in rec_df.iterrows():
        lines.append(
            f"| **{r['Task / Model Family']}** | {r['Outlier Policy']} | {r['Transform']} | "
            f"{r['Scaling (Col-wise)']} | {r['Norm (Row-wise)']} | {r['Encoding / Key Note']} |"
        )

    lines.append("")
    return "\n".join(lines)


def run_sprint04_distribution_comparison(
    processed_dir: str | Path = "data/processed",
    report_dir: str | Path = "reports",
    close_figures: bool = True,
) -> dict[str, Path]:
    """Execute complete Sprint 04 Part 08 Distribution & Transformation Comparison pipeline."""
    proc_dir = Path(processed_dir)
    rep_dir = Path(report_dir)
    fig_dir = rep_dir / "figures" / "sprint04"
    fig_dir.mkdir(parents=True, exist_ok=True)

    tx_df, cust_df, lineage = load_normalized_datasets(proc_dir)
    master_df, cust_plot_cache, tx_plot_cache, lambda_meta = build_master_comparison_table(tx_df, cust_df)
    outlier_df = analyze_outlier_treatment_impact(tx_df, cust_df)
    sup_df, km_df, task_meta = benchmark_preprocessing_combinations(tx_df, cust_df)
    rec_df = build_recommendations_table()

    paths = {
        "master_parquet": proc_dir / "sprint04_master_distribution_comparison.parquet",
        "outlier_parquet": proc_dir / "sprint04_outlier_impact_comparison.parquet",
        "combo_parquet": proc_dir / "sprint04_combination_benchmark.parquet",
        "recs_parquet": proc_dir / "sprint04_preprocessing_recommendations.parquet",
        "fig_rfm_evo": fig_dir / "s04_34_stage_by_stage_rfm_evolution.png",
        "fig_tx_evo": fig_dir / "s04_35_tx_before_after_distributions.png",
        "fig_sk_out": fig_dir / "s04_36_skewness_and_outlier_impact.png",
        "fig_hm": fig_dir / "s04_37_mean_std_minmax_heatmap.png",
        "fig_combo": fig_dir / "s04_38_preprocessing_combination_benchmark.png",
        "fig_bp": fig_dir / "s04_39_final_preprocessing_decision_matrix.png",
        "report_json": rep_dir / "sprint04_distribution_comparison_report.json",
        "report_md": rep_dir / "sprint04_distribution_comparison_report.md",
    }

    master_df.to_parquet(paths["master_parquet"], index=False)
    outlier_df.to_parquet(paths["outlier_parquet"], index=False)
    sup_df.to_parquet(paths["combo_parquet"], index=False)
    rec_df.to_parquet(paths["recs_parquet"], index=False)

    f1 = plot_stage_by_stage_rfm_evolution(cust_plot_cache, paths["fig_rfm_evo"])
    f2 = plot_tx_before_after_distributions(tx_plot_cache, paths["fig_tx_evo"])
    f3 = plot_skewness_and_outlier_impact(master_df, outlier_df, paths["fig_sk_out"])
    f4 = plot_mean_std_minmax_heatmap(master_df, paths["fig_hm"])
    f5 = plot_preprocessing_combination_benchmark(sup_df, km_df, paths["fig_combo"])
    f6 = plot_final_preprocessing_decision_matrix(rec_df, paths["fig_bp"])
    if close_figures:
        for fig in (f1, f2, f3, f4, f5, f6):
            plt.close(fig)

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "lineage_audit": lineage,
        "power_transform_lambdas": lambda_meta,
        "temporal_task_meta": task_meta,
        "master_distribution_comparison": master_df.to_dict(orient="records"),
        "outlier_impact_comparison": outlier_df.to_dict(orient="records"),
        "supervised_combination_benchmark": sup_df.to_dict(orient="records"),
        "kmeans_combination_benchmark": km_df.to_dict(orient="records"),
        "recommendations": rec_df.to_dict(orient="records"),
    }
    paths["report_json"].write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    paths["report_md"].write_text(
        render_comparison_report(master_df, outlier_df, sup_df, km_df, rec_df, lineage, lambda_meta, task_meta),
        encoding="utf-8",
    )
    logger.info("Sprint 04 Part 08 Distribution Comparison complete. Artifacts written to %s", rep_dir)
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Sprint 04 Part 08 Distribution Comparison.")
    parser.add_argument("--processed-dir", type=str, default="data/processed")
    parser.add_argument("--report-dir", type=str, default="reports")
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()
    run_sprint04_distribution_comparison(
        processed_dir=args.processed_dir,
        report_dir=args.report_dir,
    )
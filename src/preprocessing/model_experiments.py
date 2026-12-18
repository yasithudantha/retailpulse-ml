"""
Sprint 04 (Part 11) — Model-Specific Preprocessing Experiments for RetailPulse.

Covers all 3 RetailPulse ML Tasks with strict zero-leakage protocols:
  A. Repeat Purchase Prediction (Classification)
     - Temporal predictive features computed strictly < cutoff
     - Missing customer_id audit + organic interpurchase_gap NaN imputation (+ indicator)
     - Skew transforms, scaling, grouped OHE / frequency encoding
     - Class imbalance investigation (30d, 60d, 90d, 180d horizons) & class_weight='balanced'
     - 5-fold Stratified CV preprocessing benchmark (LR, KNN, RF)
  B. Next-Month Revenue Prediction (Regression)
     - Exact 12-month rolling customer-month panel (excludes partial trailing month 2011-12)
     - Historical revenue lags (1m, 2m, 3m, 12m YoY), rolling stats & outliers
     - Missing lag/std numerical imputation (+ indicator)
     - Log feature transforms, scaling, cyclical month & grouped OHE country
     - Target transform benchmark: Raw vs. Log1p vs. Sqrt vs. Train-Only Winsor(P99)
       evaluated strictly on unmodified raw holdout GBP target (2011-11)
  C. Customer Segmentation (Clustering)
     - Customer RFM features + extreme B2B spend (P99 whale) analysis
     - Skew transforms + StandardScaler, RobustScaler, MinMaxScaler, L1 & L2 normalizers
     - Pairwise Euclidean & Cosine distance distribution comparison (319,600 pairs)
     - K-Means k=4 benchmark + k=3..6 stability sweep

Generates:
  - data/processed/task_a_repeat_purchase_features.parquet
  - data/processed/task_b_next_month_revenue_features.parquet
  - data/processed/task_c_segmentation_features.parquet
  - data/processed/sprint04_task_a_benchmark.parquet
  - data/processed/sprint04_task_b_benchmark.parquet
  - data/processed/sprint04_task_c_benchmark.parquet
  - data/processed/sprint04_task_c_distances.parquet
  - models/preprocessing/tasks/*.joblib (4 task-specific reference pipelines)
  - reports/figures/sprint04/s04_50_task_a_repeat_purchase_imbalance_and_benchmark.png
  - reports/figures/sprint04/s04_51_task_b_revenue_outliers_and_target_transform.png
  - reports/figures/sprint04/s04_52_task_b_regression_preprocessing_benchmark.png
  - reports/figures/sprint04/s04_53_task_c_rfm_scaling_norm_distance_distributions.png
  - reports/figures/sprint04/s04_54_task_c_clustering_benchmark_and_k_sweep.png
  - reports/figures/sprint04/s04_55_sprint04_part11_three_task_blueprint.png
  - reports/sprint04_model_experiments_report.json
  - reports/sprint04_model_experiments_report.md
"""

from __future__ import annotations

import argparse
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
from scipy import stats
from scipy.spatial.distance import pdist
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    mean_absolute_error,
    root_mean_squared_error,
    r2_score,
    silhouette_score,
)
from sklearn.cluster import KMeans
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    MinMaxScaler,
    Normalizer,
    OneHotEncoder,
    RobustScaler,
    StandardScaler,
)

from src.preprocessing.feature_specific import CyclicalEncoder, FrequencyEncoder, _cbrt_nonneg, _log1p_nonneg
from src.preprocessing.pipelines import NamedPercentileClipper, ToFloat64, ToObjectNaN, load_part10_datasets

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Picklable Safe Target Inverse Functions (Prevent Overflow / Negatives)
# ---------------------------------------------------------------------------

def _safe_expm1_nonneg(x: Any) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    return np.maximum(np.expm1(np.clip(arr, -10.0, 15.0)), 0.0)


def _safe_sqrt_nonneg(x: Any) -> np.ndarray:
    return np.sqrt(np.clip(np.asarray(x, dtype=np.float64), 0.0, None))


def _safe_square_nonneg(x: Any) -> np.ndarray:
    arr = np.clip(np.asarray(x, dtype=np.float64), 0.0, 2000.0)
    return np.square(arr)


def _safe_skew(arr: np.ndarray) -> float:
    clean = np.asarray(arr, dtype=np.float64)
    clean = clean[np.isfinite(clean)]
    if len(clean) < 3 or float(np.std(clean)) < 1e-12:
        return 0.0
    return float(stats.skew(clean, bias=False))


def _rmsle(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.clip(np.asarray(y_true, dtype=np.float64), 0.0, None)
    yp = np.clip(np.asarray(y_pred, dtype=np.float64), 0.0, None)
    return float(np.sqrt(np.mean((np.log1p(yp) - np.log1p(yt)) ** 2)))


def _active_merch(tx_df: pd.DataFrame) -> pd.DataFrame:
    return tx_df[
        (~tx_df["is_non_merchandise"].astype(bool))
        & (tx_df["net_quantity_raw"] > 0)
        & (tx_df["unit_price_raw"] > 0)
    ].copy()


def _num_branch(
    tx_mode: str = "none",
    scaler_mode: str = "none",
    clip: bool = False,
    add_indicator: bool = False,
) -> Pipeline:
    steps: list[tuple[str, Any]] = [
        ("coerce", ToFloat64()),
        ("imputer", SimpleImputer(strategy="median", add_indicator=add_indicator)),
    ]
    if clip:
        steps.append(("clip", NamedPercentileClipper(0.01, 0.99)))
    if tx_mode == "log1p":
        steps.append(("tx", FunctionTransformer(_log1p_nonneg, validate=False, feature_names_out="one-to-one")))
    elif tx_mode == "cbrt":
        steps.append(("tx", FunctionTransformer(_cbrt_nonneg, validate=False, feature_names_out="one-to-one")))
    if scaler_mode == "standard":
        steps.append(("sc", StandardScaler()))
    elif scaler_mode == "robust":
        steps.append(("sc", RobustScaler()))
    elif scaler_mode == "minmax":
        steps.append(("sc", MinMaxScaler()))
    return Pipeline(steps)


def _cat_branch(mode: str = "grouped_ohe") -> Pipeline:
    steps: list[tuple[str, Any]] = [
        ("coerce", ToObjectNaN()),
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
    ]
    if mode == "grouped_ohe":
        steps.append(("enc", OneHotEncoder(min_frequency=0.01, sparse_output=False, handle_unknown="infrequent_if_exist")))
    elif mode == "frequency":
        steps.append(("enc", FrequencyEncoder()))
    else:
        raise ValueError(f"Unsupported cat mode='{mode}'.")
    return Pipeline(steps)


def _cyc_branch(period: float, offset: float = 0.0) -> Pipeline:
    return Pipeline(
        [
            ("coerce", ToFloat64()),
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("cyc", CyclicalEncoder(period=period, offset=offset)),
        ]
    )


# ---------------------------------------------------------------------------
# TASK A — Repeat Purchase Prediction (Classification)
# ---------------------------------------------------------------------------

TASK_A_FEATURE_COLS: list[str] = [
    "recency_days",
    "purchase_frequency",
    "monetary_value_gbp",
    "aov_gbp",
    "tenure_days",
    "interpurchase_gap_mean_days",
    "avg_qty_per_order",
    "n_unique_skus",
    "active_months",
    "primary_country",
    "last_weekday",
    "last_month",
]


def _build_repeat_snapshot(active_known: pd.DataFrame, horizon_days: int) -> tuple[pd.DataFrame, pd.Timestamp]:
    max_dt = active_known["invoice_date"].max()
    cutoff = max_dt - pd.Timedelta(days=horizon_days)
    hist = active_known[active_known["invoice_date"] < cutoff].copy()
    future_buyers = set(active_known[active_known["invoice_date"] >= cutoff]["customer_id"].unique())

    if len(hist) == 0:
        return pd.DataFrame(), cutoff

    hist["ym_int"] = hist["invoice_date"].dt.year * 12 + hist["invoice_date"].dt.month
    sku_col = "stock_code" if "stock_code" in hist.columns else "invoice_no"

    agg = (
        hist.groupby("customer_id", as_index=False)
        .agg(
            first_dt=("invoice_date", "min"),
            last_dt=("invoice_date", "max"),
            purchase_frequency=("invoice_no", "nunique"),
            monetary_value_gbp=("net_line_revenue_raw", "sum"),
            total_qty=("net_quantity_raw", "sum"),
            n_unique_skus=(sku_col, "nunique"),
            active_months=("ym_int", "nunique"),
        )
    )
    last_cat = (
        hist.sort_values("invoice_date")
        .groupby("customer_id", as_index=False)
        .last()[["customer_id", "country_norm", "fs_weekday", "fs_month"]]
        .rename(columns={"country_norm": "primary_country", "fs_weekday": "last_weekday", "fs_month": "last_month"})
    )
    df = agg.merge(last_cat, on="customer_id", how="left")
    df["recency_days"] = ((cutoff - df["last_dt"]).dt.total_seconds() / 86400.0).clip(lower=0.0)
    df["tenure_days"] = ((cutoff - df["first_dt"]).dt.total_seconds() / 86400.0).clip(lower=0.0)
    span_days = ((df["last_dt"] - df["first_dt"]).dt.total_seconds() / 86400.0).clip(lower=0.0)
    # Organic missingness: single-order buyers have undefined interpurchase gap
    df["interpurchase_gap_mean_days"] = np.where(
        df["purchase_frequency"] > 1,
        span_days / (df["purchase_frequency"] - 1).clip(lower=1),
        np.nan,
    )
    df["aov_gbp"] = df["monetary_value_gbp"] / df["purchase_frequency"].clip(lower=1)
    df["avg_qty_per_order"] = df["total_qty"] / df["purchase_frequency"].clip(lower=1)
    df["is_single_order"] = (df["purchase_frequency"] == 1).astype(np.int8)
    df["target_repeat"] = df["customer_id"].isin(future_buyers).astype(np.int8)
    df["cutoff_date"] = cutoff.isoformat()
    return df, cutoff


def build_task_a_pipeline(
    tx_mode: str = "specific",
    scaler_mode: str = "robust",
    cat_mode: str = "grouped_ohe",
    clip: bool = False,
) -> Pipeline:
    """Reusable leak-free Classification preprocessing Pipeline for Task A."""
    rec_tx = "cbrt" if tx_mode == "specific" else ("log1p" if tx_mode == "log1p" else "none")
    heavy_tx = "log1p" if tx_mode in ("specific", "log1p") else "none"
    heavy_sc = "robust" if scaler_mode == "robust" else ("minmax" if scaler_mode == "minmax" else ("standard" if scaler_mode == "standard" else "none"))
    std_sc = "minmax" if scaler_mode == "minmax" else ("standard" if scaler_mode in ("standard", "robust") else "none")

    ct = ColumnTransformer(
        transformers=[
            ("recency", _num_branch(rec_tx, std_sc, clip=clip), ["recency_days", "tenure_days"]),
            ("heavy_skew", _num_branch(heavy_tx, heavy_sc, clip=clip), ["purchase_frequency", "monetary_value_gbp", "aov_gbp", "avg_qty_per_order", "n_unique_skus", "active_months"]),
            ("gap_missing", _num_branch(heavy_tx, std_sc, clip=clip, add_indicator=True), ["interpurchase_gap_mean_days"]),
            ("country", _cat_branch(cat_mode), ["primary_country"]),
            ("weekday_cyc", _cyc_branch(7.0, 0.0), ["last_weekday"]),
            ("month_cyc", _cyc_branch(12.0, 1.0), ["last_month"]),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )
    return Pipeline([("prep", ct)])


def run_task_a_experiments(
    tx_df: pd.DataFrame,
    benchmark_horizon_days: int = 90,
    n_splits: int = 5,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run complete Task A Repeat Purchase Preprocessing & Class-Imbalance Experiments."""
    active_all = _active_merch(tx_df)
    n_guest = int(active_all["customer_id"].isna().sum())
    active_known = active_all[active_all["customer_id"].notna()].copy()

    # 1. Class imbalance audit across 30d / 60d / 90d / 180d horizons
    imb_rows: list[dict[str, Any]] = []
    for h in (30, 60, 90, 180):
        snap, cut = _build_repeat_snapshot(active_known, horizon_days=h)
        if len(snap) == 0:
            continue
        n_tot = int(len(snap))
        n_pos = int(snap["target_repeat"].sum())
        n_neg = n_tot - n_pos
        pos_pct = round(n_pos / max(n_tot, 1) * 100.0, 2)
        imb_rows.append(
            {
                "horizon_days": h,
                "cutoff_date": cut.date().isoformat(),
                "n_customers": n_tot,
                "n_repeat_1": n_pos,
                "n_no_repeat_0": n_neg,
                "positive_rate_pct": pos_pct,
                "neg_to_pos_ratio": round(n_neg / max(n_pos, 1), 2),
                "severity": "Moderate" if pos_pct < 35.0 else "Mild / Balanced",
            }
        )
    imb_df = pd.DataFrame(imb_rows)

    # 2. Classification-ready table at benchmark_horizon_days (default 90d)
    task_a_df, bench_cutoff = _build_repeat_snapshot(active_known, horizon_days=benchmark_horizon_days)
    n_gap_missing = int(task_a_df["interpurchase_gap_mean_days"].isna().sum())
    meta = {
        "benchmark_horizon_days": benchmark_horizon_days,
        "cutoff_date": bench_cutoff.isoformat(),
        "guest_lines_excluded_missing_customer_id": n_guest,
        "guest_lines_share_pct": round(n_guest / max(len(active_all), 1) * 100.0, 2),
        "n_customers": int(len(task_a_df)),
        "positive_rate_pct": round(float(task_a_df["target_repeat"].mean() * 100.0), 2),
        "missing_interpurchase_gap_single_order_buyers": n_gap_missing,
        "missing_interpurchase_gap_pct": round(n_gap_missing / max(len(task_a_df), 1) * 100.0, 2),
        "returns_present_in_normalized_tx": int((tx_df["net_quantity_raw"] < 0).sum()),
    }

    # 3. 5-Fold Stratified CV Preprocessing Combination Benchmark
    X_a = task_a_df[TASK_A_FEATURE_COLS].copy()
    y_a = task_a_df["target_repeat"].to_numpy(dtype=int)
    min_cls = int(np.bincount(y_a).min()) if len(np.unique(y_a)) == 2 else 0
    cv_k = min(n_splits, min_cls)
    bench_rows: list[dict[str, Any]] = []

    if cv_k >= 2:
        cv = StratifiedKFold(n_splits=cv_k, shuffle=True, random_state=random_state)
        combos = [
            ("Raw + Impute + Freq", "none", "none", "frequency", False),
            ("Raw + Std + GrpOHE", "none", "standard", "grouped_ohe", False),
            ("Log1p + Std + GrpOHE", "log1p", "standard", "grouped_ohe", False),
            ("Specific + Robust + GrpOHE [SEL]", "specific", "robust", "grouped_ohe", False),
            ("Specific + MinMax + GrpOHE", "specific", "minmax", "grouped_ohe", False),
            ("Clip(P1-P99)+Spec+Rob+GrpOHE", "specific", "robust", "grouped_ohe", True),
        ]
        models = [
            ("LR", LogisticRegression(max_iter=1000, random_state=random_state)),
            ("LR_bal", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state)),
            ("KNN", KNeighborsClassifier(n_neighbors=min(25, max(3, len(y_a) // 20)))),
            ("RF", RandomForestClassifier(n_estimators=80, max_depth=10, min_samples_leaf=5, random_state=random_state, n_jobs=-1)),
        ]
        scoring = ["roc_auc", "average_precision", "f1", "neg_brier_score"]
        for c_name, tx_m, sc_m, cat_m, clp in combos:
            for m_name, clf in models:
                # Skip unscaled raw KNN/LR explosion? Keep all so chart exposes failures honestly!
                pipe = Pipeline([("prep", build_task_a_pipeline(tx_m, sc_m, cat_m, clip=clp)), ("clf", clf)])
                res = cross_validate(pipe, X_a, y_a, cv=cv, scoring=scoring)
                bench_rows.append(
                    {
                        "preprocessing": c_name,
                        "model": m_name,
                        "roc_auc": round(float(np.mean(res["test_roc_auc"])), 4),
                        "pr_auc": round(float(np.mean(res["test_average_precision"])), 4),
                        "f1": round(float(np.mean(res["test_f1"])), 4),
                        "brier": round(float(-np.mean(res["test_neg_brier_score"])), 4),
                    }
                )
    return task_a_df, imb_df, pd.DataFrame(bench_rows), meta


# ---------------------------------------------------------------------------
# TASK B — Next-Month Revenue Prediction (Regression)
# ---------------------------------------------------------------------------

TASK_B_FEATURE_COLS: list[str] = [
    "rev_lag_1m",
    "rev_lag_2m",
    "rev_lag_3m",
    "rev_lag_12m",
    "rev_roll_3m_mean",
    "rev_roll_3m_std",
    "orders_lag_1m",
    "orders_roll_3m_sum",
    "cum_revenue_gbp",
    "cum_orders",
    "tenure_months",
    "recency_months",
    "aov_hist_gbp",
    "active_months_prior",
    "primary_country",
    "target_month",
]


def build_task_b_panel(tx_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build exact, zero-leakage rolling customer-month panel excluding partial trailing months."""
    active = _active_merch(tx_df)
    active = active[active["customer_id"].notna()].copy()
    max_dt = active["invoice_date"].max()
    # Exclude partial trailing month (e.g. 2011-12 ending on Dec 9)
    max_ym = max_dt.year * 12 + max_dt.month
    excluded_partial = None
    if max_dt.day < 25:
        excluded_partial = f"{max_dt.year:04d}-{max_dt.month:02d}"
        max_complete_ym = max_ym - 1
    else:
        max_complete_ym = max_ym

    active["ym_int"] = active["invoice_date"].dt.year * 12 + active["invoice_date"].dt.month
    active = active[active["ym_int"] <= max_complete_ym].copy()

    # Monthly customer aggregates
    monthly = (
        active.groupby(["customer_id", "ym_int"], as_index=False)
        .agg(
            m_rev=("net_line_revenue_raw", "sum"),
            m_orders=("invoice_no", "nunique"),
        )
    )
    cust_first = monthly.groupby("customer_id", as_index=False)["ym_int"].min().rename(columns={"ym_int": "first_ym"})
    all_yms = sorted(monthly["ym_int"].unique().tolist())
    min_ym = min(all_yms)
    span_m = max_complete_ym - min_ym + 1
    # Prefer 12m trailing history for YoY lag_12m when span allows; gracefully adapt for small test fixtures
    min_hist_m = 12 if span_m >= 15 else max(3, span_m // 2)
    target_yms = [m for m in range(min_ym + min_hist_m, max_complete_ym + 1)]
    test_ym = target_yms[-1]

    # Pre-index monthly rev & orders for exact integer-offset lag joins
    m_lookup = monthly[["customer_id", "ym_int", "m_rev", "m_orders"]].copy()

    # Last known country strictly <= m - 1 via per-month snapshot update
    country_by_cm = (
        active.sort_values("invoice_date")
        .groupby(["customer_id", "ym_int"], as_index=False)
        .last()[["customer_id", "ym_int", "country_norm"]]
    )

    frames: list[pd.DataFrame] = []
    for t in target_yms:
        elig = cust_first[cust_first["first_ym"] < t][["customer_id", "first_ym"]].copy()
        elig["ym_int"] = t
        elig["target_month"] = int(((t - 1) % 12) + 1)
        elig["target_ym_label"] = f"{(t - 1) // 12:04d}-{((t - 1) % 12) + 1:02d}"
        elig["split"] = "test" if t == test_ym else "train"
        elig["tenure_months"] = (t - elig["first_ym"]).astype(np.float64)

        # Cumulative stats strictly < t
        hist_m = monthly[monthly["ym_int"] < t]
        cum = (
            hist_m.groupby("customer_id", as_index=False)
            .agg(
                cum_revenue_gbp=("m_rev", "sum"),
                cum_orders=("m_orders", "sum"),
                active_months_prior=("ym_int", "nunique"),
                last_active_ym=("ym_int", "max"),
            )
        )
        elig = elig.merge(cum, on="customer_id", how="left")
        elig["recency_months"] = (t - elig["last_active_ym"]).astype(np.float64)
        elig["aov_hist_gbp"] = elig["cum_revenue_gbp"] / elig["cum_orders"].clip(lower=1)

        # Exact integer-offset lags (zero row-shift bug for skipped months)
        for lag in (1, 2, 3, 12):
            lm = m_lookup.rename(columns={"ym_int": "_lm", "m_rev": f"_r{lag}", "m_orders": f"_o{lag}"})
            elig["_join_m"] = t - lag
            elig = elig.merge(lm[["customer_id", "_lm", f"_r{lag}", f"_o{lag}"]], left_on=["customer_id", "_join_m"], right_on=["customer_id", "_lm"], how="left")
            if lag == 12:
                # Organic structural NaN if customer did not yet exist at t-12; 0.0 if existed & inactive
                elig["rev_lag_12m"] = np.where(elig["first_ym"] <= t - 12, elig[f"_r{lag}"].fillna(0.0), np.nan)
            else:
                elig[f"rev_lag_{lag}m"] = np.where(elig["first_ym"] <= t - lag, elig[f"_r{lag}"].fillna(0.0), np.nan)
                if lag == 1:
                    elig["orders_lag_1m"] = np.where(elig["first_ym"] <= t - 1, elig[f"_o{lag}"].fillna(0.0), np.nan)
            elig = elig.drop(columns=["_join_m", "_lm", f"_r{lag}", f"_o{lag}"])

        # Rolling 3m mean, sum, std from lags 1, 2, 3
        lag_mat = elig[["rev_lag_1m", "rev_lag_2m", "rev_lag_3m"]].to_numpy(dtype=np.float64)
        # Count finite non-null lag slots (std undefined when < 2 valid months)
        with np.errstate(all="ignore"):
            elig["rev_roll_3m_mean"] = np.nanmean(lag_mat, axis=1)
            valid_cnt = np.sum(np.isfinite(lag_mat), axis=1)
            elig["rev_roll_3m_std"] = np.where(valid_cnt >= 2, np.nanstd(lag_mat, axis=1, ddof=1), np.nan)
        o_cols = hist_m[(hist_m["ym_int"] >= t - 3) & (hist_m["ym_int"] < t)].groupby("customer_id")["m_orders"].sum()
        elig["orders_roll_3m_sum"] = elig["customer_id"].map(o_cols).fillna(0.0)

        # Latest known country strictly < t
        lc = (
            country_by_cm[country_by_cm["ym_int"] < t]
            .sort_values("ym_int")
            .groupby("customer_id", as_index=False)
            .last()[["customer_id", "country_norm"]]
            .rename(columns={"country_norm": "primary_country"})
        )
        elig = elig.merge(lc, on="customer_id", how="left")

        # Target spend strictly in month t (0.0 if inactive in month t)
        tgt = monthly[monthly["ym_int"] == t][["customer_id", "m_rev"]].rename(columns={"m_rev": "target_next_month_rev_gbp"})
        elig = elig.merge(tgt, on="customer_id", how="left")
        elig["target_next_month_rev_gbp"] = elig["target_next_month_rev_gbp"].fillna(0.0)
        frames.append(elig)

    panel = pd.concat(frames, ignore_index=True)
    y_all = panel["target_next_month_rev_gbp"].to_numpy(dtype=np.float64)
    y_pos = y_all[y_all > 0]
    p99_y = float(np.quantile(y_all, 0.99))
    p99_pos = float(np.quantile(y_pos, 0.99)) if len(y_pos) else 0.0
    top1_rev_share = float(np.sum(y_all[y_all >= p99_y]) / max(np.sum(y_all), 1e-9) * 100.0)

    meta = {
        "excluded_partial_month": excluded_partial,
        "train_target_months": sorted(panel[panel["split"] == "train"]["target_ym_label"].unique().tolist()),
        "test_target_month": str(panel[panel["split"] == "test"]["target_ym_label"].iloc[0]),
        "n_rows": int(len(panel)),
        "n_train": int((panel["split"] == "train").sum()),
        "n_test": int((panel["split"] == "test").sum()),
        "zero_target_pct": round(float(np.mean(y_all == 0.0) * 100.0), 2),
        "target_raw_skew": round(_safe_skew(y_all), 3),
        "target_log1p_skew": round(_safe_skew(np.log1p(y_all)), 3),
        "target_sqrt_skew": round(_safe_skew(np.sqrt(y_all)), 3),
        "target_p99_all": round(p99_y, 2),
        "target_p99_buyers_only": round(p99_pos, 2),
        "target_max_gbp": round(float(np.max(y_all)), 2),
        "top_1pct_rows_revenue_share_pct": round(top1_rev_share, 2),
        "missing_rev_lag_12m_pct": round(float(panel["rev_lag_12m"].isna().mean() * 100.0), 2),
        "missing_rev_roll_3m_std_pct": round(float(panel["rev_roll_3m_std"].isna().mean() * 100.0), 2),
    }
    return panel, meta


def build_task_b_pipeline(
    tx_mode: str = "log1p",
    scaler_mode: str = "robust",
    cat_mode: str = "grouped_ohe",
) -> Pipeline:
    """Reusable leak-free Regression preprocessing Pipeline for Task B."""
    heavy_cols = [
        "rev_lag_1m", "rev_lag_2m", "rev_lag_3m", "rev_lag_12m",
        "rev_roll_3m_mean", "rev_roll_3m_std",
        "orders_lag_1m", "orders_roll_3m_sum",
        "cum_revenue_gbp", "cum_orders", "aov_hist_gbp",
    ]
    time_cols = ["tenure_months", "recency_months", "active_months_prior"]
    ct = ColumnTransformer(
        transformers=[
            ("rev_lags", _num_branch(tx_mode, scaler_mode, add_indicator=True), heavy_cols),
            ("tenure_rec", _num_branch("none", "standard" if scaler_mode in ("standard", "robust") else scaler_mode), time_cols),
            ("country", _cat_branch(cat_mode), ["primary_country"]),
            ("month_cyc", _cyc_branch(12.0, 1.0), ["target_month"]),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )
    return Pipeline([("prep", ct)])


def run_task_b_experiments(
    tx_df: pd.DataFrame,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run Task B Next-Month Revenue preprocessing & target-transform experiments."""
    panel, meta = build_task_b_panel(tx_df)
    tr = panel[panel["split"] == "train"]
    te = panel[panel["split"] == "test"]
    X_tr, y_tr = tr[TASK_B_FEATURE_COLS], tr["target_next_month_rev_gbp"].to_numpy(dtype=np.float64)
    X_te, y_te = te[TASK_B_FEATURE_COLS], te["target_next_month_rev_gbp"].to_numpy(dtype=np.float64)

    p99_tr = float(np.quantile(y_tr, 0.99))
    y_tr_w99 = np.clip(y_tr, 0.0, p99_tr)

    configs = [
        ("Raw X + Raw y", "none", "none", "frequency", "raw", y_tr),
        ("Raw X + Std + Raw y", "none", "standard", "grouped_ohe", "raw", y_tr),
        ("Log1p X + Rob + Raw y", "log1p", "robust", "grouped_ohe", "raw", y_tr),
        ("Log1p X + Std + Log1p y [SEL]", "log1p", "standard", "grouped_ohe", "log1p", y_tr),
        ("Log1p X + Rob + Log1p y", "log1p", "robust", "grouped_ohe", "log1p", y_tr),
        ("Log1p X + Rob + Sqrt y", "log1p", "robust", "grouped_ohe", "sqrt", y_tr),
        ("Log1p X + Rob + Win99(Tr) y", "log1p", "robust", "grouped_ohe", "raw_w99", y_tr_w99),
    ]

    models = [
        ("Ridge", lambda: Ridge(alpha=10.0)),
        ("KNN", lambda: KNeighborsRegressor(n_neighbors=min(30, max(3, len(y_tr) // 25)))),
        ("RF", lambda: RandomForestRegressor(n_estimators=70, max_depth=12, min_samples_leaf=5, random_state=random_state, n_jobs=-1)),
    ]

    rows: list[dict[str, Any]] = []
    tot_actual = max(float(np.sum(y_te)), 1e-9)
    for cfg_name, tx_m, sc_m, cat_m, y_mode, y_fit in configs:
        for m_name, m_fn in models:
            reg = m_fn()
            if y_mode == "log1p":
                est: Any = TransformedTargetRegressor(
                    regressor=reg,
                    func=_log1p_nonneg,
                    inverse_func=_safe_expm1_nonneg,
                    check_inverse=False,
                )
            elif y_mode == "sqrt":
                est = TransformedTargetRegressor(
                    regressor=reg,
                    func=_safe_sqrt_nonneg,
                    inverse_func=_safe_square_nonneg,
                    check_inverse=False,
                )
            else:
                est = reg

            pipe = Pipeline([("prep", build_task_b_pipeline(tx_m, sc_m, cat_m)), ("reg", est)])
            pipe.fit(X_tr, y_fit)
            y_pred = np.clip(np.asarray(pipe.predict(X_te), dtype=np.float64), 0.0, None)
            rows.append(
                {
                    "config": cfg_name,
                    "model": m_name,
                    "target_transform": y_mode,
                    "rmse_gbp": round(float(root_mean_squared_error(y_te, y_pred)), 2),
                    "mae_gbp": round(float(mean_absolute_error(y_te, y_pred)), 2),
                    "rmsle": round(_rmsle(y_te, y_pred), 4),
                    "r2": round(float(r2_score(y_te, y_pred)), 4),
                    "pred_to_actual_sum": round(float(np.sum(y_pred) / tot_actual), 3),
                }
            )
    return panel, pd.DataFrame(rows), meta


# ---------------------------------------------------------------------------
# TASK C — Customer Segmentation (Clustering)
# ---------------------------------------------------------------------------

def build_task_c_rfm_pipeline(
    tx_mode: str = "specific",
    scaler_mode: str = "standard",
    norm_mode: str = "none",
    clip: bool = False,
) -> Pipeline:
    """Reusable Customer RFM Clustering Pipeline supporting Std/Robust/MinMax + L1/L2."""
    rec_tx = "cbrt" if tx_mode == "specific" else ("log1p" if tx_mode == "log1p" else "none")
    fm_tx = "log1p" if tx_mode in ("specific", "log1p") else "none"
    ct = ColumnTransformer(
        transformers=[
            ("recency", _num_branch(rec_tx, scaler_mode, clip=clip), ["recency_days"]),
            ("frequency", _num_branch(fm_tx, scaler_mode, clip=clip), ["purchase_frequency"]),
            ("monetary", _num_branch(fm_tx, scaler_mode, clip=clip), ["monetary_value_gbp"]),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )
    steps: list[tuple[str, Any]] = [("prep", ct)]
    if norm_mode in ("l1", "l2"):
        steps.append(("norm", Normalizer(norm=norm_mode)))
    return Pipeline(steps)


def run_task_c_experiments(
    cust_df: pd.DataFrame,
    k_main: int = 4,
    dist_sample_size: int = 800,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, np.ndarray], dict[str, Any]]:
    """Run Task C RFM scaling, normalization, pairwise distance & K-Means experiments."""
    rfm_cols = ["recency_days", "purchase_frequency", "monetary_value_gbp"]
    X_raw = cust_df[rfm_cols].copy()
    mon = cust_df["monetary_value_gbp"].to_numpy(dtype=np.float64)
    p99_m = float(np.quantile(mon, 0.99))
    whale_mask = mon > p99_m
    meta = {
        "n_customers": int(len(cust_df)),
        "monetary_p99_gbp": round(p99_m, 2),
        "n_whales_gt_p99": int(whale_mask.sum()),
        "whale_revenue_share_pct": round(float(mon[whale_mask].sum() / max(mon.sum(), 1e-9) * 100.0), 2),
        "rfm_raw_skew": {c: round(_safe_skew(cust_df[c].to_numpy(dtype=np.float64)), 3) for c in rfm_cols},
        "distance_subsample_n": min(dist_sample_size, len(cust_df)),
    }

    rng = np.random.default_rng(random_state)
    d_idx = rng.choice(len(cust_df), size=min(dist_sample_size, len(cust_df)), replace=False)

    strategies = [
        ("0. Raw (Untreated)", "none", "none", "none", False),
        ("1. Raw + Standard", "none", "standard", "none", False),
        ("2. Tx + Standard [SEL-Mag]", "specific", "standard", "none", False),
        ("3. Tx + Robust", "specific", "robust", "none", False),
        ("4. Tx + MinMax", "specific", "minmax", "none", False),
        ("5. Tx + Std + L1 Norm", "specific", "standard", "l1", False),
        ("6. Tx + Std + L2 Norm [SEL-Per]", "specific", "standard", "l2", False),
        ("7. Tx + MinMax + L2 Norm", "specific", "minmax", "l2", False),
        ("8. P1-P99 + Tx + Standard", "specific", "standard", "none", True),
        ("9. P1-P99 + Tx + Robust", "specific", "robust", "none", True),
    ]

    bench_rows: list[dict[str, Any]] = []
    dist_rows: list[dict[str, Any]] = []
    dist_plot_cache: dict[str, np.ndarray] = {}
    transformed_mats: dict[str, np.ndarray] = {}

    for s_name, tx_m, sc_m, n_m, clp in strategies:
        pipe = build_task_c_rfm_pipeline(tx_m, sc_m, n_m, clip=clp)
        Z = np.asarray(pipe.fit_transform(X_raw), dtype=np.float64)
        transformed_mats[s_name] = Z

        # Pairwise Euclidean & Cosine distance distributions on deterministic subsample
        Zs = Z[d_idx]
        d_euc = pdist(Zs, metric="euclidean")
        d_cos = np.nan_to_num(pdist(Zs, metric="cosine"), nan=0.0, posinf=2.0, neginf=0.0)
        dist_plot_cache[s_name] = d_euc
        q10, q25, q50, q75, q90, q99 = np.quantile(d_euc, [0.10, 0.25, 0.50, 0.75, 0.90, 0.99])
        dist_rows.append(
            {
                "strategy": s_name,
                "euc_min": round(float(np.min(d_euc)), 3),
                "euc_p10": round(float(q10), 3),
                "euc_median": round(float(q50), 3),
                "euc_p90": round(float(q90), 3),
                "euc_p99": round(float(q99), 3),
                "euc_max": round(float(np.max(d_euc)), 3),
                "euc_cv": round(float(np.std(d_euc) / max(np.mean(d_euc), 1e-12)), 3),
                "euc_p99_over_p50": round(float(q99 / max(q50, 1e-12)), 2),
                "cos_median": round(float(np.median(d_cos)), 3),
                "cos_p90": round(float(np.quantile(d_cos, 0.90)), 3),
            }
        )

        # K-Means k=4 benchmark
        k_use = min(k_main, len(Z) - 1)
        km = KMeans(n_clusters=k_use, n_init=10, random_state=random_state)
        labels = km.fit_predict(Z)
        counts = np.bincount(labels, minlength=k_use)
        sil_euc = float(silhouette_score(Z, labels, metric="euclidean", sample_size=min(2000, len(Z)), random_state=random_state))
        sil_cos = float(silhouette_score(Z, labels, metric="cosine", sample_size=min(2000, len(Z)), random_state=random_state))
        ch = float(calinski_harabasz_score(Z, labels))
        db = float(davies_bouldin_score(Z, labels))
        probs = counts / max(counts.sum(), 1)
        ent = float(-np.sum(probs[probs > 0] * np.log(probs[probs > 0])) / np.log(k_use))
        bench_rows.append(
            {
                "strategy": s_name,
                "euc_silhouette": round(sil_euc, 4),
                "cos_silhouette": round(sil_cos, 4),
                "calinski_harabasz": round(ch, 1),
                "davies_bouldin": round(db, 3),
                "max_cluster_pct": round(float(counts.max() / len(Z) * 100.0), 2),
                "min_cluster_n": int(counts.min()),
                "balance_entropy": round(ent, 3),
            }
        )

    # K-sweep (k=3..6) on top 4 representative strategies
    sweep_rows: list[dict[str, Any]] = []
    sweep_keys = [
        "2. Tx + Standard [SEL-Mag]",
        "3. Tx + Robust",
        "4. Tx + MinMax",
        "6. Tx + Std + L2 Norm [SEL-Per]",
    ]
    for sk in sweep_keys:
        Z = transformed_mats[sk]
        for k in (3, 4, 5, 6):
            if k >= len(Z):
                continue
            lbls = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit_predict(Z)
            sweep_rows.append(
                {
                    "strategy": sk,
                    "k": k,
                    "euc_silhouette": round(float(silhouette_score(Z, lbls, metric="euclidean", sample_size=min(2000, len(Z)), random_state=random_state)), 4),
                    "cos_silhouette": round(float(silhouette_score(Z, lbls, metric="cosine", sample_size=min(2000, len(Z)), random_state=random_state)), 4),
                }
            )

    # Build clustering-ready customer dataset (all key scaled/normalized views)
    seg_ready = cust_df[["customer_id", "recency_days", "purchase_frequency", "monetary_value_gbp"]].copy()
    seg_ready["is_whale_p99"] = whale_mask.astype(np.int8)
    for prefix, key in [
        ("seg_std", "2. Tx + Standard [SEL-Mag]"),
        ("seg_rob", "3. Tx + Robust"),
        ("seg_mm", "4. Tx + MinMax"),
        ("seg_l1", "5. Tx + Std + L1 Norm"),
        ("seg_l2", "6. Tx + Std + L2 Norm [SEL-Per]"),
    ]:
        mat = transformed_mats[key]
        seg_ready[f"{prefix}_r"] = mat[:, 0].astype(np.float32)
        seg_ready[f"{prefix}_f"] = mat[:, 1].astype(np.float32)
        seg_ready[f"{prefix}_m"] = mat[:, 2].astype(np.float32)

    return seg_ready, pd.DataFrame(bench_rows), pd.DataFrame(dist_rows), pd.DataFrame(sweep_rows), dist_plot_cache, meta


# ---------------------------------------------------------------------------
# Visualizations (6 Warning-Free Diagnostic Charts: s04_50 .. s04_55)
# ---------------------------------------------------------------------------

def plot_task_a_summary(
    imb_df: pd.DataFrame,
    bench_a_df: pd.DataFrame,
    save_path: str | Path | None = None,
) -> plt.Figure:
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(17.6, 5.9))
    fig.suptitle(
        "Sprint 04 (Part 11A) — Repeat Purchase Classification: Class Imbalance & Preprocessing Benchmark",
        fontsize=13.5,
        fontweight="bold",
    )

    x_h = np.arange(len(imb_df))
    w = 0.36
    b1 = axes[0].bar(x_h - w / 2, imb_df["n_no_repeat_0"], w, label="No Repeat (0)", color="#64748B")
    b2 = axes[0].bar(x_h + w / 2, imb_df["n_repeat_1"], w, label="Repeat (1)", color="#0D9488")
    axes[0].set_xticks(x_h)
    axes[0].set_xticklabels([f"{int(h)}d" for h in imb_df["horizon_days"]], fontweight="bold")
    axes[0].set_xlabel("Prediction Horizon (Strict Temporal Cutoff)")
    axes[0].set_ylabel("Number of Customers")
    axes[0].set_title("Class Balance Across Repeat-Purchase Horizons", fontweight="bold")
    for b, pct in zip(b2, imb_df["positive_rate_pct"]):
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 45, f"{pct:.1f}%+", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0F766E")
    axes[0].legend(loc="upper right")

    if len(bench_a_df) > 0:
        piv = bench_a_df.pivot(index="preprocessing", columns="model", values="roc_auc")
        piv = piv.reindex(bench_a_df["preprocessing"].drop_duplicates().tolist())
        short_idx = [s.replace(" [SEL]", "\n[SEL]") for s in piv.index]
        x = np.arange(len(piv))
        cols_m = ["LR", "LR_bal", "KNN", "RF"]
        cols_m = [c for c in cols_m if c in piv.columns]
        bw = 0.19
        palette = {"LR": "#2563EB", "LR_bal": "#7C3AED", "KNN": "#D97706", "RF": "#16A34A"}
        for j, mc in enumerate(cols_m):
            axes[1].bar(x + (j - (len(cols_m) - 1) / 2) * bw, piv[mc].to_numpy(), bw, label=mc, color=palette.get(mc, "#334155"))
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(short_idx, rotation=22, ha="right", fontsize=7.6)
        ymin = max(0.50, float(piv.min().min()) - 0.04)
        axes[1].set_ylim(ymin, min(1.0, float(piv.max().max()) + 0.035))
        axes[1].set_ylabel("5-Fold Stratified CV ROC-AUC (90d)")
        axes[1].set_title("Preprocessing x Model ROC-AUC Comparison", fontweight="bold")
        axes[1].legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=True, title="Model")

    fig.subplots_adjust(wspace=0.25, right=0.89, bottom=0.22, top=0.84)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_task_b_target_outliers(
    panel_b: pd.DataFrame,
    meta_b: dict[str, Any],
    save_path: str | Path | None = None,
) -> plt.Figure:
    sns.set_theme(style="whitegrid", context="notebook")
    y = panel_b["target_next_month_rev_gbp"].to_numpy(dtype=np.float64)
    y_pos = y[y > 0]
    fig, axes = plt.subplots(1, 3, figsize=(18.2, 5.4))
    fig.suptitle(
        f"Sprint 04 (Part 11B) — Next-Month Revenue Target: Zero-Inflation ({meta_b['zero_target_pct']:.1f}%), Outliers & Log1p Fix",
        fontsize=13.3,
        fontweight="bold",
    )

    p99 = meta_b["target_p99_all"]
    axes[0].hist(y_pos[y_pos <= p99], bins=30, color="#DC2626", alpha=0.82, edgecolor="white")
    axes[0].set_title(f"Raw Buyers <= P99 (GBP {p99:,.0f})\nskew(all)={meta_b['target_raw_skew']:.2f}, max={meta_b['target_max_gbp']:,.0f}", fontweight="bold", fontsize=9.8)
    axes[0].set_xlabel("Monthly Revenue (GBP)")
    axes[0].set_ylabel("Customer-Months")

    axes[1].hist(np.log1p(y_pos), bins=30, color="#0D9488", alpha=0.84, edgecolor="white")
    axes[1].set_title(f"Log1p(y) Active Buyers\nskew(all)={meta_b['target_log1p_skew']:.2f}, skew(buyers)={_safe_skew(np.log1p(y_pos)):.2f}", fontweight="bold", fontsize=9.8)
    axes[1].set_xlabel("Log1p(Revenue GBP)")

    qs = np.linspace(0.5, 1.0, 200)
    y_sorted = np.sort(y)
    cum_rev = np.cumsum(y_sorted) / max(np.sum(y_sorted), 1e-9) * 100.0
    q_idx = np.clip((qs * (len(y_sorted) - 1)).astype(int), 0, len(y_sorted) - 1)
    axes[2].plot(qs * 100.0, 100.0 - cum_rev[q_idx], color="#7C3AED", linewidth=2.4)
    axes[2].axvline(99.0, color="#DC2626", linestyle="--", label=f"Top 1% = {meta_b['top_1pct_rows_revenue_share_pct']:.1f}% of Rev")
    axes[2].set_xlabel("Customer-Month Percentile (%)")
    axes[2].set_ylabel("Share of Total Revenue Above (%)")
    axes[2].set_title("Upper-Tail Revenue Concentration", fontweight="bold", fontsize=9.8)
    axes[2].legend(loc="upper right", fontsize=8.4)

    fig.subplots_adjust(wspace=0.25, bottom=0.15, top=0.83)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_task_b_benchmark(
    bench_b_df: pd.DataFrame,
    meta_b: dict[str, Any],
    save_path: str | Path | None = None,
) -> plt.Figure:
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(18.2, 6.0))
    fig.suptitle(
        f"Sprint 04 (Part 11B) — Regression Preprocessing & Target Transform (Holdout: {meta_b['test_target_month']} Raw GBP)",
        fontsize=13.5,
        fontweight="bold",
    )

    order = bench_b_df["config"].drop_duplicates().tolist()
    short = [o.replace(" [SEL]", "\n[SEL]") for o in order]
    x = np.arange(len(order))
    palette = {"Ridge": "#2563EB", "KNN": "#D97706", "RF": "#16A34A"}
    bw = 0.25

    for ax, metric, lbl in [(axes[0], "rmse_gbp", "RMSE (GBP — lower is better)"), (axes[1], "rmsle", "RMSLE (lower is better)")]:
        piv = bench_b_df.pivot(index="config", columns="model", values=metric).reindex(order)
        for j, m_name in enumerate(["Ridge", "KNN", "RF"]):
            if m_name in piv.columns:
                ax.bar(x + (j - 1) * bw, piv[m_name].to_numpy(), bw, label=m_name, color=palette[m_name])
        ax.set_xticks(x)
        ax.set_xticklabels(short, rotation=24, ha="right", fontsize=7.8)
        ax.set_ylabel(lbl)
        ax.set_title(f"{metric.upper()} Across Feature + Target Transforms", fontweight="bold")
        if metric == "rmse_gbp":
            ax.set_yscale("symlog", linthresh=500.0)
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=True, title="Model")

    fig.subplots_adjust(wspace=0.22, right=0.89, bottom=0.24, top=0.84)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_task_c_distances(
    dist_plot_cache: dict[str, np.ndarray],
    dist_df: pd.DataFrame,
    save_path: str | Path | None = None,
) -> plt.Figure:
    sns.set_theme(style="whitegrid", context="notebook")
    show = [
        ("0. Raw (Untreated)", "#DC2626"),
        ("2. Tx + Standard [SEL-Mag]", "#0D9488"),
        ("3. Tx + Robust", "#2563EB"),
        ("4. Tx + MinMax", "#D97706"),
        ("5. Tx + Std + L1 Norm", "#9333EA"),
        ("6. Tx + Std + L2 Norm [SEL-Per]", "#16A34A"),
    ]
    d_lookup = dist_df.set_index("strategy")
    fig, axes = plt.subplots(2, 3, figsize=(18.2, 8.8))
    fig.suptitle(
        "Sprint 04 (Part 11C) — Pairwise Euclidean Customer Distance Distributions (Subsample Pairs)",
        fontsize=13.8,
        fontweight="bold",
    )
    for ax, (nm, clr) in zip(axes.ravel(), show):
        arr = dist_plot_cache[nm]
        # Clip extreme 0.5% solely for readable x-axis on Raw
        p995 = float(np.quantile(arr, 0.995))
        ax.hist(arr[arr <= p995], bins=32, color=clr, alpha=0.82, edgecolor="white", density=True)
        r = d_lookup.loc[nm]
        ax.set_title(f"{nm}\nCV={r['euc_cv']:.2f} | P50={r['euc_median']:.2f} | P99/P50={r['euc_p99_over_p50']:.1f}x", fontweight="bold", fontsize=9.2)
        ax.set_xlabel("Pairwise Euclidean Distance (<= P99.5)")
        ax.set_ylabel("Density")

    fig.subplots_adjust(hspace=0.42, wspace=0.24, top=0.88)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_task_c_benchmark_and_ksweep(
    bench_c_df: pd.DataFrame,
    sweep_df: pd.DataFrame,
    save_path: str | Path | None = None,
) -> plt.Figure:
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(18.4, 6.2))
    fig.suptitle(
        "Sprint 04 (Part 11C) — Customer Segmentation: Scaling / Norm Comparison (k=4) & k-Sweep",
        fontsize=13.6,
        fontweight="bold",
    )

    y = np.arange(len(bench_c_df))
    h = 0.36
    axes[0].barh(y - h / 2, bench_c_df["euc_silhouette"], h, color="#2563EB", label="Euclidean Silhouette")
    axes[0].barh(y + h / 2, bench_c_df["cos_silhouette"], h, color="#0D9488", label="Cosine Silhouette")
    axes[0].axvline(0.0, color="#111827", linewidth=1.0)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(bench_c_df["strategy"], fontsize=8.0, fontweight="bold")
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Silhouette Score (higher is better)")
    axes[0].set_title("K-Means (k=4) Quality Across 10 Strategies", fontweight="bold")
    axes[0].legend(loc="lower right", fontsize=8.2)

    if len(sweep_df) > 0:
        pal = ["#0D9488", "#2563EB", "#D97706", "#16A34A"]
        for (nm, grp), clr in zip(sweep_df.groupby("strategy", sort=False), pal):
            metric_col = "cos_silhouette" if "L2" in nm else "euc_silhouette"
            lbl = f"{nm.split('. ', 1)[-1]} ({'Cos' if 'L2' in nm else 'Euc'})"
            axes[1].plot(grp["k"], grp[metric_col], marker="o", linewidth=2.2, color=clr, label=lbl)
        axes[1].set_xticks(sorted(sweep_df["k"].unique()))
        axes[1].set_xlabel("Number of Clusters (k)")
        axes[1].set_ylabel("Silhouette Score")
        axes[1].set_title("Cluster Stability Sweep (k = 3..6)", fontweight="bold")
        axes[1].legend(loc="best", fontsize=8.0)

    fig.subplots_adjust(wspace=0.24, left=0.22, top=0.84)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_three_task_blueprint(save_path: str | Path | None = None) -> plt.Figure:
    sns.set_theme(style="white", context="notebook")
    fig, ax = plt.subplots(figsize=(17.6, 5.2))
    ax.axis("off")
    fig.suptitle(
        "Sprint 04 (Part 11) — Final Model-Specific Preprocessing Blueprint (Ready for Sprint 05)",
        fontsize=14.0,
        fontweight="bold",
        y=0.95,
    )
    rows = [
        [
            "Task A\nRepeat Purchase\n(Classification)",
            "90d strict temporal cutoff\n(audit 30/60/90/180d)",
            "Cbrt(R/Tenure), Log1p(F/M/AOV/Gap)\n+ Median Impute w/ Indicator\n+ RobustScaler + Grouped OHE + sin/cos",
            "Raw numeric + Median\nImpute w/ Indicator\n+ Freq Encoding",
            "class_weight='balanced' tested;\ntrack PR-AUC & Brier, not Acc",
        ],
        [
            "Task B\nNext-Month Revenue\n(Regression)",
            "12m rolling panel; 2011-11\nstrict chronological holdout\n(excl. partial 2011-12)",
            "Log1p(Rev Lags 1/2/3/12m & Roll)\n+ Std/RobustScaler + Grouped OHE\n+ Cyclical Month sin/cos",
            "Raw Lags + Indicator\n+ Freq Encoding\n+ Target Month",
            "TransformedTargetRegressor\n(Log1p y -> safe expm1);\neval on raw GBP RMSE/RMSLE",
        ],
        [
            "Task C\nCustomer Segmentation\n(Clustering)",
            "Snapshot RFM (n=5,839);\nwhales (>P99) retained &\nflagged (is_whale_p99)",
            "Magnitude: Cbrt(R)+Log1p(F/M)\n+ StandardScaler (no cap)\nPersonas: + L2 Normalizer",
            "Alternative Ready:\nTx+Robust, Tx+MinMax,\nTx+Std+L1 stored",
            "Zero L2 collapse on Mag;\nCosine Sil optimal on\nunit-sphere Personas",
        ],
    ]
    tbl = ax.table(
        cellText=rows,
        colLabels=["ML Task", "Split / Data Policy", "Linear / Distance / K-Means Rule", "Tree / Alt Ready", "Key Guardrail"],
        cellLoc="center",
        loc="center",
        colWidths=[0.16, 0.20, 0.26, 0.18, 0.20],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.4)
    tbl.scale(1.0, 2.75)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#CBD5E1")
        if r == 0:
            cell.set_facecolor("#0F172A")
            cell.set_text_props(color="white", fontweight="bold")
        elif c == 0:
            cell.set_facecolor("#F1F5F9")
            cell.set_text_props(color="#0F172A", fontweight="bold")
        elif c == 2:
            cell.set_facecolor("#DBEAFE")
            cell.set_text_props(color="#1E3A8A", fontweight="bold")
        elif c == 4:
            cell.set_facecolor("#DCFCE7")
            cell.set_text_props(color="#14532D")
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

def render_part11_report(
    imb_df: pd.DataFrame,
    bench_a: pd.DataFrame,
    meta_a: dict[str, Any],
    bench_b: pd.DataFrame,
    meta_b: dict[str, Any],
    bench_c: pd.DataFrame,
    dist_c: pd.DataFrame,
    sweep_c: pd.DataFrame,
    meta_c: dict[str, Any],
) -> str:
    lines = [
        "# Sprint 04 (Part 11) — Model-Specific Preprocessing Experiments Report",
        "",
        f"- **Generated (UTC):** `{datetime.now(timezone.utc).isoformat()}`",
        "",
        "## A. Repeat Purchase Prediction (Classification)",
        "",
        f"- **Guest Orders Excluded (missing `customer_id`):** `{meta_a['guest_lines_excluded_missing_customer_id']:,}` lines (`{meta_a['guest_lines_share_pct']}%`)",
        f"- **Benchmark Window:** `{meta_a['benchmark_horizon_days']}d` (cutoff `{meta_a['cutoff_date']}`, `n={meta_a['n_customers']:,}`, positive=`{meta_a['positive_rate_pct']}%`)",
        f"- **Organic Missing Feature:** `interpurchase_gap_mean_days` missing for `{meta_a['missing_interpurchase_gap_single_order_buyers']:,}` single-order buyers (`{meta_a['missing_interpurchase_gap_pct']}%`) -> median imputed with missing indicator.",
        "",
        "### Class Imbalance Across Horizons",
        "",
        "| Horizon | Cutoff | Customers | Repeat (1) | No Repeat (0) | Pos % | Neg:Pos | Severity |",
        "| ---: | :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for _, r in imb_df.iterrows():
        lines.append(
            f"| {int(r['horizon_days'])}d | {r['cutoff_date']} | {int(r['n_customers']):,} | "
            f"{int(r['n_repeat_1']):,} | {int(r['n_no_repeat_0']):,} | {r['positive_rate_pct']:.2f}% | "
            f"{r['neg_to_pos_ratio']:.2f}:1 | {r['severity']} |"
        )

    lines.extend(["", "### 5-Fold Stratified CV Preprocessing Benchmark", "", "| Preprocessing | Model | ROC-AUC | PR-AUC | F1 | Brier |", "| :--- | :--- | ---: | ---: | ---: | ---: |"])
    for _, r in bench_a.iterrows():
        lines.append(f"| {r['preprocessing']} | {r['model']} | {r['roc_auc']:.4f} | {r['pr_auc']:.4f} | {r['f1']:.4f} | {r['brier']:.4f} |")

    lines.extend(
        [
            "",
            "## B. Next-Month Revenue Prediction (Regression)",
            "",
            f"- **Excluded Partial Month:** `{meta_b['excluded_partial_month']}` | **Test Holdout:** `{meta_b['test_target_month']}` (`n_train={meta_b['n_train']:,}`, `n_test={meta_b['n_test']:,}`)",
            f"- **Zero-Inflation & Outliers:** `{meta_b['zero_target_pct']}%` zeros | Target P99=`£{meta_b['target_p99_all']:,.2f}` (buyers-only P99=`£{meta_b['target_p99_buyers_only']:,.2f}`, max=`£{meta_b['target_max_gbp']:,.2f}`), top 1% = `{meta_b['top_1pct_rows_revenue_share_pct']}%` of revenue.",
            f"- **Target Skewness:** Raw `{meta_b['target_raw_skew']}` -> Sqrt `{meta_b['target_sqrt_skew']}` -> Log1p `{meta_b['target_log1p_skew']}`.",
            f"- **Structural Missingness:** `rev_lag_12m` missing `{meta_b['missing_rev_lag_12m_pct']}%`, `rev_roll_3m_std` missing `{meta_b['missing_rev_roll_3m_std_pct']}%` -> median imputed with indicator.",
            "",
            "| Config | Model | Target Tx | RMSE (GBP) | MAE (GBP) | RMSLE | R^2 | Pred/Act Sum |",
            "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for _, r in bench_b.iterrows():
        lines.append(
            f"| {r['config']} | {r['model']} | {r['target_transform']} | "
            f"{r['rmse_gbp']:,.2f} | {r['mae_gbp']:,.2f} | {r['rmsle']:.4f} | {r['r2']:.4f} | {r['pred_to_actual_sum']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## C. Customer Segmentation (Clustering)",
            "",
            f"- **Customers:** `{meta_c['n_customers']:,}` | **Whales (>P99 `£{meta_c['monetary_p99_gbp']:,.2f}`):** `{meta_c['n_whales_gt_p99']}` (`{meta_c['whale_revenue_share_pct']}%` of revenue).",
            f"- **Raw RFM Skewness:** `{meta_c['rfm_raw_skew']}` | **Pairwise Distance Subsample:** `n={meta_c['distance_subsample_n']}`.",
            "",
            "| Strategy | Euc Sil | Cos Sil | CH | DB | Max % | n_min | Entropy | Euc CV | P99/P50 |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    merged_c = bench_c.merge(dist_c[["strategy", "euc_cv", "euc_p99_over_p50"]], on="strategy", how="left")
    for _, r in merged_c.iterrows():
        lines.append(
            f"| {r['strategy']} | {r['euc_silhouette']:.4f} | {r['cos_silhouette']:.4f} | "
            f"{r['calinski_harabasz']:,.1f} | {r['davies_bouldin']:.3f} | {r['max_cluster_pct']:.2f}% | "
            f"{int(r['min_cluster_n']):,} | {r['balance_entropy']:.3f} | {r['euc_cv']:.3f} | {r['euc_p99_over_p50']:.2f}x |"
        )

    lines.extend(["", "### K-Sweep Summary (k = 3..6)", "", "| Strategy | k | Euc Sil | Cos Sil |", "| :--- | ---: | ---: | ---: |"])
    for _, r in sweep_c.iterrows():
        lines.append(f"| {r['strategy']} | {int(r['k'])} | {r['euc_silhouette']:.4f} | {r['cos_silhouette']:.4f} |")

    lines.append("")
    return "\n".join(lines)


def run_sprint04_model_experiments(
    processed_dir: str | Path = "data/processed",
    model_dir: str | Path = "models/preprocessing/tasks",
    report_dir: str | Path = "reports",
    close_figures: bool = True,
) -> dict[str, Path]:
    proc_dir = Path(processed_dir)
    task_mod_dir = Path(model_dir)
    rep_dir = Path(report_dir)
    fig_dir = rep_dir / "figures" / "sprint04"
    task_mod_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    tx_df, cust_df = load_part10_datasets(proc_dir)
    task_a_df, imb_df, bench_a, meta_a = run_task_a_experiments(tx_df)
    task_b_df, bench_b, meta_b = run_task_b_experiments(tx_df)
    task_c_df, bench_c, dist_c, sweep_c, dist_cache, meta_c = run_task_c_experiments(cust_df)

    # Save 4 task-specific joblib reference pipelines separately (keeps Part 10 manifest untouched)
    p_a = build_task_a_pipeline("specific", "robust", "grouped_ohe").fit(task_a_df[TASK_A_FEATURE_COLS])
    p_b = build_task_b_pipeline("log1p", "standard", "grouped_ohe").fit(
        task_b_df[task_b_df["split"] == "train"][TASK_B_FEATURE_COLS]
    )
    rfm_c = ["recency_days", "purchase_frequency", "monetary_value_gbp"]
    p_c_mag = build_task_c_rfm_pipeline("specific", "standard", "none").fit(cust_df[rfm_c])
    p_c_per = build_task_c_rfm_pipeline("specific", "standard", "l2").fit(cust_df[rfm_c])

    paths = {
        "task_a_parquet": proc_dir / "task_a_repeat_purchase_features.parquet",
        "task_b_parquet": proc_dir / "task_b_next_month_revenue_features.parquet",
        "task_c_parquet": proc_dir / "task_c_segmentation_features.parquet",
        "bench_a_parquet": proc_dir / "sprint04_task_a_benchmark.parquet",
        "bench_b_parquet": proc_dir / "sprint04_task_b_benchmark.parquet",
        "bench_c_parquet": proc_dir / "sprint04_task_c_benchmark.parquet",
        "dist_c_parquet": proc_dir / "sprint04_task_c_distances.parquet",
        "task_a_joblib": task_mod_dir / "task_a_repeat_purchase_pipeline.joblib",
        "task_b_joblib": task_mod_dir / "task_b_revenue_pipeline.joblib",
        "task_c_mag_joblib": task_mod_dir / "task_c_segmentation_magnitude_pipeline.joblib",
        "task_c_per_joblib": task_mod_dir / "task_c_segmentation_personas_pipeline.joblib",
        "fig_a": fig_dir / "s04_50_task_a_repeat_purchase_imbalance_and_benchmark.png",
        "fig_b1": fig_dir / "s04_51_task_b_revenue_outliers_and_target_transform.png",
        "fig_b2": fig_dir / "s04_52_task_b_regression_preprocessing_benchmark.png",
        "fig_c1": fig_dir / "s04_53_task_c_rfm_scaling_norm_distance_distributions.png",
        "fig_c2": fig_dir / "s04_54_task_c_clustering_benchmark_and_k_sweep.png",
        "fig_bp": fig_dir / "s04_55_sprint04_part11_three_task_blueprint.png",
        "report_json": rep_dir / "sprint04_model_experiments_report.json",
        "report_md": rep_dir / "sprint04_model_experiments_report.md",
    }

    task_a_df.to_parquet(paths["task_a_parquet"], index=False)
    task_b_df.to_parquet(paths["task_b_parquet"], index=False)
    task_c_df.to_parquet(paths["task_c_parquet"], index=False)
    bench_a.to_parquet(paths["bench_a_parquet"], index=False)
    bench_b.to_parquet(paths["bench_b_parquet"], index=False)
    bench_c.to_parquet(paths["bench_c_parquet"], index=False)
    dist_c.to_parquet(paths["dist_c_parquet"], index=False)

    joblib.dump(p_a, paths["task_a_joblib"], compress=3)
    joblib.dump(p_b, paths["task_b_joblib"], compress=3)
    joblib.dump(p_c_mag, paths["task_c_mag_joblib"], compress=3)
    joblib.dump(p_c_per, paths["task_c_per_joblib"], compress=3)

    figs = [
        plot_task_a_summary(imb_df, bench_a, paths["fig_a"]),
        plot_task_b_target_outliers(task_b_df, meta_b, paths["fig_b1"]),
        plot_task_b_benchmark(bench_b, meta_b, paths["fig_b2"]),
        plot_task_c_distances(dist_cache, dist_c, paths["fig_c1"]),
        plot_task_c_benchmark_and_ksweep(bench_c, sweep_c, paths["fig_c2"]),
        plot_three_task_blueprint(paths["fig_bp"]),
    ]
    if close_figures:
        for fig in figs:
            plt.close(fig)

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "task_a": {"meta": meta_a, "imbalance": imb_df.to_dict(orient="records"), "benchmark": bench_a.to_dict(orient="records")},
        "task_b": {"meta": meta_b, "benchmark": bench_b.to_dict(orient="records")},
        "task_c": {
            "meta": meta_c,
            "benchmark": bench_c.to_dict(orient="records"),
            "distances": dist_c.to_dict(orient="records"),
            "k_sweep": sweep_c.to_dict(orient="records"),
        },
    }
    paths["report_json"].write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    paths["report_md"].write_text(
        render_part11_report(imb_df, bench_a, meta_a, bench_b, meta_b, bench_c, dist_c, sweep_c, meta_c),
        encoding="utf-8",
    )
    logger.info("Sprint 04 Part 11 Model-Specific Preprocessing Experiments complete.")
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Sprint 04 Part 11 Model-Specific Preprocessing Experiments.")
    parser.add_argument("--processed-dir", type=str, default="data/processed")
    parser.add_argument("--model-dir", type=str, default="models/preprocessing/tasks")
    parser.add_argument("--report-dir", type=str, default="reports")
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()
    run_sprint04_model_experiments(
        processed_dir=args.processed_dir,
        model_dir=args.model_dir,
        report_dir=args.report_dir,
    )
    
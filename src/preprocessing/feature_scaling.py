"""
Sprint 04 (Part 05) — Feature Scaling Experiments, Outlier-Scaler Sensitivity,
Downstream ML/Clustering Benchmark & Overflow-Safe Scaled Datasets for RetailPulse.

Includes Part 04 remediation:
  - Drops numerically exploding `order_fulfillment_ratio_yeojohnson` / `best_tx` (mean ~7.8e26)
  - Engineers bounded `return_rate = 1 - order_fulfillment_ratio`, `return_rate_log1p`,
    and `has_any_return`
  - Uses random sampling (never top-N slice) for diagnostic visualization checks

Covers Sprint 04 Part 05 Checklist:
  - 5.A Scaling techniques: StandardScaler, MinMaxScaler, RobustScaler, MaxAbsScaler
        (ranges, distributions, skewness invariance, outlier impact, ML & K-Means performance)
  - 5.B Scaling experiments: StandardScaler mean/SD verification, MinMaxScaler min/max
        verification, RobustScaler median/IQR verification, visualizations & documentation

Reads:
  - data/processed/transactions_transformed.parquet
  - data/processed/customers_transformed.parquet

Generates:
  - data/processed/transactions_scaled.parquet
  - data/processed/customers_scaled.parquet
  - data/processed/sprint04_scaling_summary.parquet
  - data/processed/sprint04_scaling_outlier_impact.parquet
  - data/processed/sprint04_scaling_ml_benchmark.parquet
  - data/processed/sprint04_scaling_kmeans_benchmark.parquet
  - reports/figures/sprint04/s04_19_scaler_ranges_and_distributions.png
  - reports/figures/sprint04/s04_20_outlier_effect_on_scalers.png
  - reports/figures/sprint04/s04_21_standard_minmax_robust_verification.png
  - reports/figures/sprint04/s04_22_model_performance_scaling_impact.png
  - reports/figures/sprint04/s04_23_scaled_feature_distributions_matrix.png
  - reports/sprint04_feature_scaling_report.json
  - reports/sprint04_feature_scaling_report.md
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
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score, silhouette_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    MaxAbsScaler,
    MinMaxScaler,
    RobustScaler,
    StandardScaler,
)
from sklearn.svm import SVC

logger = logging.getLogger(__name__)

CUSTOMER_SCALE_FEATURES = [
    ("monetary_value_gbp", "monetary_value_gbp_log1p", "Monetary Value (£)"),
    ("purchase_frequency", "purchase_frequency_log1p", "Purchase Frequency (Orders)"),
    ("recency_days", "recency_days_cbrt", "Recency (Days)"),
    ("aov_gbp", "aov_gbp_log1p", "Avg Order Value (£)"),
    ("total_quantity", "total_quantity_log1p", "Total Quantity (Units)"),
    ("return_rate", "return_rate_log1p", "Return Rate (0–1)"),
]

TX_SCALE_FEATURES = [
    ("net_quantity_raw", "net_quantity_log1p", "Line Net Quantity"),
    ("unit_price_raw", "unit_price_log1p", "Product Unit Price (£)"),
    ("net_line_revenue_raw", "net_line_revenue_log1p", "Line Net Revenue (£)"),
]


def _safe_skew(arr: np.ndarray) -> float:
    arr = arr[np.isfinite(arr)]
    if len(arr) < 3 or float(np.std(arr)) < 1e-12:
        return 0.0
    return float(stats.skew(arr, bias=False))


def _make_scaler(name: str) -> Any:
    if name == "standard":
        return StandardScaler()
    if name == "minmax":
        return MinMaxScaler()
    if name == "robust":
        return RobustScaler()
    if name == "maxabs":
        return MaxAbsScaler()
    raise ValueError(f"Unknown scaler name: {name}")


def load_and_sanitize_transformed_data(
    processed_dir: str | Path = "data/processed",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load Part 04 transformed datasets and remediate the Part 04 overflow bug:
      - Drop `order_fulfillment_ratio_yeojohnson` & `order_fulfillment_ratio_best_tx` (~7.8e26)
      - Engineer bounded `return_rate = 1 - order_fulfillment_ratio`, `return_rate_log1p`,
        and binary `has_any_return`
    """
    proc = Path(processed_dir)
    tx_path = proc / "transactions_transformed.parquet"
    cust_path = proc / "customers_transformed.parquet"
    if not tx_path.exists() or not cust_path.exists():
        raise FileNotFoundError(
            f"Expected {tx_path} and {cust_path}. Run Sprint 04 Part 04 first."
        )

    tx = pd.read_parquet(tx_path)
    cust = pd.read_parquet(cust_path)
    tx["invoice_date"] = pd.to_datetime(tx["invoice_date"])

    # Remediate Yeo-Johnson λ=96.2 overflow columns if present
    overflow_cols = [
        c for c in ("order_fulfillment_ratio_yeojohnson", "order_fulfillment_ratio_best_tx")
        if c in cust.columns and cust[c].abs().max() > 1e6
    ]
    if overflow_cols:
        logger.warning("Dropping numerically exploding Part 04 columns: %s", overflow_cols)
        cust = cust.drop(columns=overflow_cols)

    # Bounded return_rate features (0 = zero returns, 1 = fully returned)
    if "order_fulfillment_ratio" in cust.columns:
        cust["return_rate"] = (1.0 - cust["order_fulfillment_ratio"].clip(0.0, 1.0)).round(6)
    else:
        cust["return_rate"] = 0.0
    cust["return_rate_log1p"] = np.log1p(cust["return_rate"].clip(lower=0.0)).round(6)
    cust["has_any_return"] = (cust["return_rate"] > 0.0)

    # Ensure parameter-free transformed columns exist for scaling
    for raw_col, tx_col, _ in CUSTOMER_SCALE_FEATURES:
        if tx_col not in cust.columns:
            if tx_col.endswith("_cbrt"):
                cust[tx_col] = np.cbrt(cust[raw_col].astype(float)).round(6)
            else:
                cust[tx_col] = np.log1p(cust[raw_col].clip(lower=0.0).astype(float)).round(6)

    for raw_col, tx_col, _ in TX_SCALE_FEATURES:
        if tx_col not in tx.columns:
            tx[tx_col] = np.log1p(tx[raw_col].clip(lower=0.0).astype(float)).round(6)

    if "is_non_merchandise" not in tx.columns:
        tx["is_non_merchandise"] = False
    if "is_sku_price_spike_anomaly" not in tx.columns:
        tx["is_sku_price_spike_anomaly"] = False

    return tx, cust


def run_scaling_experiments(
    cust_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Compare Raw vs. Transformed features across all 4 scalers:
      - StandardScaler, MinMaxScaler, RobustScaler, MaxAbsScaler
    Returns:
      - summary_df: exact min/max/mean/sd/median/iqr/skewness before & after each scaler
      - outlier_impact_df: compression (% rows squeezed in bottom 5% of range) & max leverage
      - scaled_cust_df: original customer table + scaled exploratory columns
    """
    summary_rows: list[dict[str, Any]] = []
    outlier_rows: list[dict[str, Any]] = []
    scaled_cust = cust_df.copy()

    scaler_specs = [
        ("standard", "StandardScaler"),
        ("minmax", "MinMaxScaler"),
        ("robust", "RobustScaler"),
        ("maxabs", "MaxAbsScaler"),
    ]

    for raw_col, tx_col, label in CUSTOMER_SCALE_FEATURES:
        for track_name, col_name in [("Raw", raw_col), ("Transformed", tx_col)]:
            arr = cust_df[col_name].astype(float).to_numpy().reshape(-1, 1)
            raw_flat = arr.ravel()
            raw_sk = _safe_skew(raw_flat)
            q1, q3 = float(np.quantile(raw_flat, 0.25)), float(np.quantile(raw_flat, 0.75))
            raw_iqr = q3 - q1

            # Baseline unscaled row
            summary_rows.append(
                {
                    "feature_label": label,
                    "track": track_name,
                    "source_col": col_name,
                    "scaler": "0. Unscaled",
                    "min": round(float(np.min(raw_flat)), 4),
                    "max": round(float(np.max(raw_flat)), 4),
                    "range_width": round(float(np.max(raw_flat) - np.min(raw_flat)), 4),
                    "mean": round(float(np.mean(raw_flat)), 4),
                    "sd": round(float(np.std(raw_flat, ddof=0)), 4),
                    "median": round(float(np.median(raw_flat)), 4),
                    "iqr": round(raw_iqr, 4),
                    "skewness": round(raw_sk, 4),
                    "skew_delta": 0.0,
                    "iqr_zero_fallback": bool(raw_iqr < 1e-12),
                }
            )

            for s_key, s_label in scaler_specs:
                scaler = _make_scaler(s_key)
                out = scaler.fit_transform(arr).ravel()
                o_min, o_max = float(np.min(out)), float(np.max(out))
                o_rng = o_max - o_min
                o_q1, o_q3 = float(np.quantile(out, 0.25)), float(np.quantile(out, 0.75))
                o_sk = _safe_skew(out)

                summary_rows.append(
                    {
                        "feature_label": label,
                        "track": track_name,
                        "source_col": col_name,
                        "scaler": s_label,
                        "min": round(o_min, 4),
                        "max": round(o_max, 4),
                        "range_width": round(o_rng, 4),
                        "mean": round(float(np.mean(out)), 4),
                        "sd": round(float(np.std(out, ddof=0)), 4),
                        "median": round(float(np.median(out)), 4),
                        "iqr": round(o_q3 - o_q1, 4),
                        "skewness": round(o_sk, 4),
                        "skew_delta": round(abs(o_sk - raw_sk), 6),
                        "iqr_zero_fallback": bool(s_key == "robust" and raw_iqr < 1e-12),
                    }
                )

                # Outlier sensitivity metrics:
                # 1) What % of customers get compressed into the bottom 5% of [min, max]?
                # 2) What is the max absolute scaled coordinate (leverage)?
                bottom_5_thresh = o_min + 0.05 * o_rng
                pct_bottom_5 = float(np.mean(out <= bottom_5_thresh) * 100.0)
                p99_val = float(np.quantile(out, 0.99))
                max_abs = float(np.max(np.abs(out)))
                iqr_to_range_pct = (o_q3 - o_q1) / max(o_rng, 1e-12) * 100.0

                outlier_rows.append(
                    {
                        "feature_label": label,
                        "track": track_name,
                        "scaler": s_label,
                        "pct_rows_in_bottom_5pct_range": round(pct_bottom_5, 2),
                        "iqr_share_of_total_range_pct": round(iqr_to_range_pct, 2),
                        "p99_scaled": round(p99_val, 4),
                        "max_abs_scaled": round(max_abs, 4),
                    }
                )

                # Persist transformed-track scaled columns (plus raw MinMax/Standard for key audit)
                if track_name == "Transformed":
                    scaled_cust[f"{raw_col}_tx_{s_key}"] = np.round(out, 6)
                elif s_key in {"standard", "minmax"}:
                    scaled_cust[f"{raw_col}_raw_{s_key}"] = np.round(out, 6)

    return pd.DataFrame(summary_rows), pd.DataFrame(outlier_rows), scaled_cust


def attach_transaction_scaled_columns(tx_df: pd.DataFrame) -> pd.DataFrame:
    """
    Attach StandardScaler, MinMaxScaler, RobustScaler, and MaxAbsScaler columns on
    transaction-level transformed features, fitting scaler bounds on CLEAN active
    merchandise rows (excluding non-merchandise & the 12 SKU price-spike anomalies!).
    """
    tx = tx_df.copy()
    fit_mask = (
        (~tx["is_non_merchandise"])
        & (tx["net_quantity_raw"] > 0)
        & (tx["unit_price_raw"] > 0)
        & (~tx["is_sku_price_spike_anomaly"])
    )
    if fit_mask.sum() < 5:
        fit_mask = pd.Series(True, index=tx.index)

    for raw_col, tx_col, _ in TX_SCALE_FEATURES:
        base_name = raw_col.replace("_raw", "")
        full_arr = tx[tx_col].fillna(0.0).astype(float).to_numpy().reshape(-1, 1)
        fit_arr = tx.loc[fit_mask, tx_col].fillna(0.0).astype(float).to_numpy().reshape(-1, 1)

        for s_key in ("standard", "minmax", "robust", "maxabs"):
            scaler = _make_scaler(s_key)
            scaler.fit(fit_arr)
            # Store float32 to keep parquet compact on 1M rows
            tx[f"{base_name}_tx_{s_key}"] = np.round(
                scaler.transform(full_arr).ravel().astype(np.float32), 5
            )
    return tx


def build_temporal_classification_dataset(
    tx_df: pd.DataFrame,
    horizon_days: int = 180,
) -> tuple[pd.DataFrame, pd.Series, dict[str, Any]]:
    """
    Build a 100% leak-free temporal repeat-purchase dataset:
      - cutoff = max_invoice_date - horizon_days
      - X features computed strictly from transactions < cutoff
      - y target = 1 if customer purchases again in [cutoff, max_date], else 0
    """
    active = tx_df[
        (~tx_df["is_non_merchandise"])
        & (tx_df["net_quantity_raw"] > 0)
        & (tx_df["unit_price_raw"] > 0)
        & (tx_df["customer_id"].notna())
    ].copy()

    max_date = active["invoice_date"].max()
    cutoff = max_date - pd.Timedelta(days=horizon_days)

    hist = active[active["invoice_date"] < cutoff].copy()
    future = active[active["invoice_date"] >= cutoff]
    future_buyers = set(future["customer_id"].unique())

    if len(hist) < 20:
        return pd.DataFrame(), pd.Series(dtype=int), {}

    feat = (
        hist.groupby("customer_id", as_index=False)
        .agg(
            last_dt=("invoice_date", "max"),
            purchase_frequency=("invoice_no", "nunique"),
            distinct_skus=("stock_code", "nunique"),
            total_quantity=("net_quantity_raw", "sum"),
            monetary_value_gbp=("net_line_revenue_raw", "sum"),
        )
    )
    feat["recency_days"] = (
        (cutoff - feat["last_dt"]).dt.total_seconds() / 86400.0
    ).clip(lower=0.0)
    feat["aov_gbp"] = feat["monetary_value_gbp"] / feat["purchase_frequency"].clip(lower=1)

    feature_cols = [
        "recency_days",
        "purchase_frequency",
        "monetary_value_gbp",
        "aov_gbp",
        "total_quantity",
        "distinct_skus",
    ]
    X = feat[feature_cols].astype(float).reset_index(drop=True)
    y = feat["customer_id"].isin(future_buyers).astype(int).reset_index(drop=True)

    meta = {
        "cutoff_date": cutoff.isoformat(),
        "horizon_days": horizon_days,
        "historical_customers": int(len(X)),
        "positive_repeat_rate_pct": round(float(y.mean()) * 100.0, 2),
        "feature_cols": feature_cols,
    }
    return X, y, meta


def benchmark_scaling_on_models(
    tx_df: pd.DataFrame,
    cust_df: pd.DataFrame,
    n_splits: int = 5,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """
    Evaluate scaling impact on:
      1. Supervised ML (strictly inside Pipeline on train folds ONLY — zero leakage!):
         - Logistic Regression, KNN (k=15), RBF SVC, Random Forest (scale-invariant control)
      2. Unsupervised Clustering:
         - K-Means (k=4) Silhouette Score & largest-cluster dominance %
    """
    X, y, task_meta = build_temporal_classification_dataset(tx_df)
    ml_rows: list[dict[str, Any]] = []

    if len(X) >= 40 and y.nunique() == 2 and int(y.value_counts().min()) >= n_splits:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
        log1p_tf = FunctionTransformer(lambda a: np.log1p(np.clip(a, 0.0, None)), validate=False)

        prep_specs = [
            ("1. Raw Unscaled", []),
            ("2. Raw + StandardScaler", [("scaler", StandardScaler())]),
            ("3. Raw + MinMaxScaler", [("scaler", MinMaxScaler())]),
            ("4. Raw + RobustScaler", [("scaler", RobustScaler())]),
            ("5. Raw + MaxAbsScaler", [("scaler", MaxAbsScaler())]),
            ("6. Log1p + StandardScaler", [("log1p", log1p_tf), ("scaler", StandardScaler())]),
        ]

        model_specs = [
            ("Logistic Regression", LogisticRegression(max_iter=1000, random_state=random_state)),
            ("KNN Classifier (k=15)", KNeighborsClassifier(n_neighbors=15)),
            ("RBF SVC", SVC(kernel="rbf", C=1.0, random_state=random_state)),
            ("Random Forest (Control)", RandomForestClassifier(n_estimators=100, max_depth=8, random_state=random_state, n_jobs=-1)),
        ]

        for p_label, steps in prep_specs:
            for m_label, est in model_specs:
                pipe = Pipeline(steps + [("model", est)])
                scores = cross_validate(
                    pipe,
                    X,
                    y,
                    cv=cv,
                    scoring={"roc_auc": "roc_auc", "f1": "f1"},
                    error_score="raise",
                )
                ml_rows.append(
                    {
                        "preprocessing": p_label,
                        "model": m_label,
                        "cv_roc_auc_mean": round(float(np.mean(scores["test_roc_auc"])), 4),
                        "cv_roc_auc_std": round(float(np.std(scores["test_roc_auc"])), 4),
                        "cv_f1_mean": round(float(np.mean(scores["test_f1"])), 4),
                    }
                )

    ml_df = pd.DataFrame(ml_rows)

    # K-Means (k=4) Unsupervised Clustering Benchmark on Customer RFM + Qty + AOV
    km_cols = ["monetary_value_gbp", "purchase_frequency", "recency_days", "aov_gbp", "total_quantity"]
    km_raw = cust_df[km_cols].astype(float).to_numpy()
    km_tx = np.column_stack([
        np.log1p(np.clip(km_raw[:, 0], 0.0, None)),
        np.log1p(np.clip(km_raw[:, 1], 0.0, None)),
        np.cbrt(np.clip(km_raw[:, 2], 0.0, None)),
        np.log1p(np.clip(km_raw[:, 3], 0.0, None)),
        np.log1p(np.clip(km_raw[:, 4], 0.0, None)),
    ])

    km_rows: list[dict[str, Any]] = []
    if len(km_raw) >= 20:
        km_configs = [
            ("1. Raw Unscaled", km_raw),
            ("2. Raw + StandardScaler", StandardScaler().fit_transform(km_raw)),
            ("3. Raw + MinMaxScaler", MinMaxScaler().fit_transform(km_raw)),
            ("4. Raw + RobustScaler", RobustScaler().fit_transform(km_raw)),
            ("5. Raw + MaxAbsScaler", MaxAbsScaler().fit_transform(km_raw)),
            ("6. Transformed + StandardScaler", StandardScaler().fit_transform(km_tx)),
            ("7. Transformed + MinMaxScaler", MinMaxScaler().fit_transform(km_tx)),
        ]
        # Subsample indices consistently if > 4000 for crisp fast silhouette score
        rng = np.random.default_rng(random_state)
        sil_idx = rng.choice(len(km_raw), size=min(4000, len(km_raw)), replace=False)

        for label, mat in km_configs:
            km = KMeans(n_clusters=4, n_init=10, random_state=random_state)
            labels = km.fit_predict(mat)
            counts = np.bincount(labels, minlength=4)
            largest_pct = float(counts.max() / len(labels) * 100.0)
            smallest_cnt = int(counts.min())
            sil = float(silhouette_score(mat[sil_idx], labels[sil_idx])) if len(np.unique(labels[sil_idx])) > 1 else 0.0
            km_rows.append(
                {
                    "preprocessing": label,
                    "silhouette_score": round(sil, 4),
                    "largest_cluster_pct": round(largest_pct, 2),
                    "smallest_cluster_count": smallest_cnt,
                    "cluster_balance_note": (
                        "Degenerate (outliers isolate 1 tiny cluster)"
                        if largest_pct > 85.0
                        else "Well-balanced customer segments"
                    ),
                }
            )

    km_df = pd.DataFrame(km_rows)
    return ml_df, km_df, task_meta


def plot_scaler_ranges_and_distributions(
    cust_df: pd.DataFrame,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart 1: Customer Monetary Value Across All 4 Scalers (Raw vs. Log1p Transformed)."""
    sns.set_theme(style="whitegrid", context="notebook")
    scalers = [
        ("standard", "StandardScaler", "#2563EB"),
        ("minmax", "MinMaxScaler", "#D97706"),
        ("robust", "RobustScaler", "#7C3AED"),
        ("maxabs", "MaxAbsScaler", "#0D9488"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(18.2, 8.8))
    fig.suptitle(
        "Sprint 04 (Part 05) — Customer Monetary Value (£): Raw vs. Log1p Across All 4 Scalers",
        fontsize=14,
        fontweight="bold",
    )

    for r_idx, (track, col) in enumerate([("RAW", "monetary_value_gbp"), ("LOG1P", "monetary_value_gbp_log1p")]):
        arr = cust_df[col].astype(float).to_numpy().reshape(-1, 1)
        for c_idx, (s_key, s_label, color) in enumerate(scalers):
            ax = axes[r_idx, c_idx]
            scaled = _make_scaler(s_key).fit_transform(arr).ravel()
            p99 = float(np.quantile(scaled, 0.99))
            ax.hist(scaled, bins=32, color=color, alpha=0.84, edgecolor="white")
            ax.axvline(p99, color="#DC2626", linestyle="--", linewidth=1.3, label=f"P99={p99:.2f}")
            ax.set_title(
                f"{track} + {s_label}\n[{scaled.min():.2f}, {scaled.max():.2f}] | Skew={_safe_skew(scaled):+.2f}",
                fontweight="bold",
                fontsize=9.4,
            )
            ax.legend(loc="upper right", fontsize=7.8)
            if c_idx == 0:
                ax.set_ylabel(f"{track} Customers", fontweight="bold")
            ax.tick_params(labelsize=8.2)

    fig.subplots_adjust(hspace=0.40, wspace=0.26, top=0.89)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_outlier_effect_on_scalers(
    outlier_df: pd.DataFrame,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart 2: How Outliers Distort Each Scaler (Bottom-5% Compression & Max Leverage)."""
    sns.set_theme(style="whitegrid", context="notebook")
    mon = outlier_df[outlier_df["feature_label"] == "Monetary Value (£)"].copy()
    order = ["StandardScaler", "MinMaxScaler", "RobustScaler", "MaxAbsScaler"]

    raw_m = mon[mon["track"] == "Raw"].set_index("scaler").reindex(order)
    tx_m = mon[mon["track"] == "Transformed"].set_index("scaler").reindex(order)

    fig, axes = plt.subplots(1, 2, figsize=(16.8, 6.2))
    fig.suptitle(
        "Sprint 04 (Part 05) — Outlier Impact on Scalers (Customer Monetary Value £)",
        fontsize=14,
        fontweight="bold",
    )

    x = np.arange(len(order))
    w = 0.36

    # Left: % of rows crushed into bottom 5% of total [min, max] range
    b1 = axes[0].bar(x - w / 2, raw_m["pct_rows_in_bottom_5pct_range"], width=w, label="Raw Un-transformed", color="#DC2626")
    b2 = axes[0].bar(x + w / 2, tx_m["pct_rows_in_bottom_5pct_range"], width=w, label="Log1p Transformed", color="#0D9488")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(order, fontweight="bold")
    axes[0].yaxis.set_major_formatter(mticker.PercentFormatter())
    axes[0].set_ylim(0, 118)
    axes[0].set_title("Rows Crushed Into Bottom 5% of Scaled Range (%)", fontweight="bold")
    axes[0].set_ylabel("Share of Customers (%)")
    axes[0].legend(loc="upper center", ncol=2, frameon=True, fontsize=8.8)
    for grp in (b1, b2):
        for bar in grp:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold")

    # Right: Max |Scaled Value| (Log scale because raw RobustScaler spikes > 300x IQR!)
    b3 = axes[1].bar(x - w / 2, raw_m["max_abs_scaled"], width=w, label="Raw Un-transformed", color="#DC2626")
    b4 = axes[1].bar(x + w / 2, tx_m["max_abs_scaled"], width=w, label="Log1p Transformed", color="#0D9488")
    axes[1].set_yscale("log")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(order, fontweight="bold")
    axes[1].set_ylim(0.5, max(raw_m["max_abs_scaled"].max(), 10.0) * 2.8)
    axes[1].set_title("Maximum Scaled Value Magnitude |max| (Log Scale)", fontweight="bold")
    axes[1].set_ylabel("Max |Scaled Coordinate|")
    axes[1].legend(loc="upper center", ncol=2, frameon=True, fontsize=8.8)
    for grp in (b3, b4):
        for bar in grp:
            h = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, h * 1.15, f"{h:.1f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")

    fig.subplots_adjust(wspace=0.25, top=0.87)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_standard_minmax_robust_verification(
    summary_df: pd.DataFrame,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart 3: Verification of Mean/SD (StandardScaler), Min/Max/IQR (MinMaxScaler) & RobustScaler."""
    sns.set_theme(style="whitegrid", context="notebook")
    tx_std = summary_df[(summary_df["track"] == "Transformed") & (summary_df["scaler"] == "StandardScaler")]
    tx_mm = summary_df[(summary_df["track"] == "Transformed") & (summary_df["scaler"] == "MinMaxScaler")]
    raw_mm = summary_df[(summary_df["track"] == "Raw") & (summary_df["scaler"] == "MinMaxScaler")]
    tx_rob = summary_df[(summary_df["track"] == "Transformed") & (summary_df["scaler"] == "RobustScaler")]

    short = [l.split(" (")[0] for l in tx_std["feature_label"]]
    y = np.arange(len(short))

    fig, axes = plt.subplots(1, 3, figsize=(18.4, 5.8))
    fig.suptitle(
        "Sprint 04 (Part 05) — Post-Scaling Statistical Verification Across All 6 Customer Features",
        fontsize=14,
        fontweight="bold",
    )

    # Panel 1: StandardScaler Mean = 0.0, SD = 1.0
    axes[0].errorbar(
        tx_std["mean"], y, xerr=tx_std["sd"], fmt="o", color="#2563EB", ecolor="#93C5FD",
        elinewidth=4.0, capsize=6, markersize=7, label="Mean ± 1 SD",
    )
    axes[0].axvline(0.0, color="#111827", linestyle="--", linewidth=1.0)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(short, fontweight="bold")
    axes[0].invert_yaxis()
    axes[0].set_xlim(-1.6, 1.6)
    axes[0].set_title("StandardScaler (Tx): Mean ≈ 0.0, SD = 1.0", fontweight="bold")
    axes[0].set_xlabel("Standardized Value (σ)")
    axes[0].legend(loc="lower right", fontsize=8.4)

    # Panel 2: MinMaxScaler [0, 1] IQR width (Raw vs. Transformed)
    h = 0.35
    axes[1].barh(y - h / 2, raw_mm["iqr"], height=h, color="#DC2626", alpha=0.86, label="Raw IQR Width in [0,1]")
    axes[1].barh(y + h / 2, tx_mm["iqr"], height=h, color="#0D9488", alpha=0.88, label="Transformed IQR Width in [0,1]")
    axes[1].set_yticks(y)
    axes[1].set_yticklabels([""] * len(short))
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, 0.72)
    axes[1].set_title("MinMaxScaler [0, 1]: IQR Spread Usability", fontweight="bold")
    axes[1].set_xlabel("IQR Span Inside [0.0, 1.0]")
    axes[1].legend(loc="lower right", fontsize=8.1)

    # Panel 3: RobustScaler Transformed [min, max] span vs median=0
    axes[2].barh(y, tx_rob["max"] - tx_rob["min"], left=tx_rob["min"], color="#7C3AED", alpha=0.72, height=0.50, label="Full [Min, Max]")
    axes[2].scatter(tx_rob["median"], y, color="#F59E0B", zorder=5, s=42, label="Median = 0.0")
    axes[2].axvline(0.0, color="#111827", linestyle="--", linewidth=1.0)
    axes[2].set_yticks(y)
    axes[2].set_yticklabels([""] * len(short))
    axes[2].invert_yaxis()
    axes[2].set_title("RobustScaler (Tx): Median=0 & Full Span", fontweight="bold")
    axes[2].set_xlabel("IQR-Normalized Value (Median-Centered)")
    axes[2].legend(loc="lower right", fontsize=8.2)

    fig.subplots_adjust(wspace=0.18, top=0.86)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_model_performance_scaling_impact(
    ml_df: pd.DataFrame,
    km_df: pd.DataFrame,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart 4: Supervised ML (5-Fold CV ROC-AUC) & K-Means (k=4) Silhouette Benchmark."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(17.6, 6.6))
    fig.suptitle(
        "Sprint 04 (Part 05) — Effect of Feature Scaling on ML Models (Leak-Free 5-Fold CV) & K-Means",
        fontsize=14,
        fontweight="bold",
    )

    if len(ml_df) > 0:
        piv = ml_df.pivot(index="preprocessing", columns="model", values="cv_roc_auc_mean")
        short_idx = [s.split(". ", 1)[-1].replace(" + ", "\n+ ").replace("Scaler", "") for s in piv.index]
        piv.index = short_idx
        piv.plot(kind="bar", ax=axes[0], width=0.78, color=["#2563EB", "#DC2626", "#7C3AED", "#0D9488"])
        axes[0].set_ylim(max(0.45, float(ml_df["cv_roc_auc_mean"].min()) - 0.08), min(1.0, float(ml_df["cv_roc_auc_mean"].max()) + 0.08))
        axes[0].set_title("Repeat-Purchase Prediction (5-Fold CV ROC-AUC)", fontweight="bold")
        axes[0].set_ylabel("Mean ROC-AUC (Higher is Better)")
        axes[0].set_xlabel("")
        axes[0].tick_params(axis="x", rotation=0, labelsize=8.4)
        axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=8.4, frameon=True)

    if len(km_df) > 0:
        x = np.arange(len(km_df))
        short_km = [s.split(". ", 1)[-1].replace(" + ", "\n+ ").replace("Scaler", "").replace("Transformed", "Tx") for s in km_df["preprocessing"]]
        ax2 = axes[1]
        b1 = ax2.bar(x - 0.19, km_df["silhouette_score"], width=0.38, color="#2563EB", label="Silhouette Score")
        ax2.set_ylabel("Silhouette Score", color="#2563EB", fontweight="bold")
        ax2.set_ylim(0, max(float(km_df["silhouette_score"].max()) * 1.25, 0.5))
        ax2.set_xticks(x)
        ax2.set_xticklabels(short_km, fontsize=8.0, rotation=0)
        ax2.set_title("K-Means (k=4): Silhouette Score vs. Largest Cluster %", fontweight="bold")

        ax2r = ax2.twinx()
        ax2r.plot(x, km_df["largest_cluster_pct"], color="#DC2626", marker="o", linewidth=2.2, label="Largest Cluster % (>85% = Blob)")
        ax2r.axhline(85.0, color="#DC2626", linestyle="--", linewidth=1.0, alpha=0.6)
        ax2r.set_ylabel("Largest Cluster Share (%)", color="#DC2626", fontweight="bold")
        ax2r.set_ylim(0, 112)
        ax2r.grid(False)

        lines1, labels1 = ax2.get_legend_handles_labels()
        lines2, labels2 = ax2r.get_legend_handles_labels()
        ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=8.4, frameon=True)

    fig.subplots_adjust(wspace=0.28, bottom=0.25, top=0.87)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_scaled_distributions_matrix(
    cust_df: pd.DataFrame,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart 5: 3×4 Matrix Proving Affine Scalers Preserve Shape & Skewness."""
    sns.set_theme(style="whitegrid", context="notebook")
    feats = [
        ("monetary_value_gbp_log1p", "Log1p Monetary (£)"),
        ("recency_days_cbrt", "Cbrt Recency (Days)"),
        ("total_quantity_log1p", "Log1p Total Qty"),
    ]
    scalers = [
        ("standard", "StandardScaler", "#2563EB"),
        ("minmax", "MinMaxScaler", "#D97706"),
        ("robust", "RobustScaler", "#7C3AED"),
        ("maxabs", "MaxAbsScaler", "#0D9488"),
    ]

    fig, axes = plt.subplots(len(feats), len(scalers), figsize=(17.6, 10.6))
    fig.suptitle(
        "Sprint 04 (Part 05) — Scaled Feature Distributions (Affine Scaling Preserves Exact Skewness)",
        fontsize=14,
        fontweight="bold",
    )

    for r_idx, (col, f_label) in enumerate(feats):
        arr = cust_df[col].astype(float).to_numpy().reshape(-1, 1)
        for c_idx, (s_key, s_label, color) in enumerate(scalers):
            ax = axes[r_idx, c_idx]
            sc = _make_scaler(s_key).fit_transform(arr).ravel()
            ax.hist(sc, bins=28, color=color, alpha=0.84, edgecolor="white")
            sk = _safe_skew(sc)
            ax.set_title(
                f"{s_label} | Skew={sk:+.2f}\nμ={sc.mean():.2f}, σ={sc.std():.2f}",
                fontweight="bold",
                fontsize=9.3,
            )
            if c_idx == 0:
                ax.set_ylabel(f_label, fontweight="bold", fontsize=9.4)
            ax.tick_params(labelsize=8.2)

    fig.subplots_adjust(hspace=0.44, wspace=0.22, top=0.90)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def render_scaling_report(
    summary_df: pd.DataFrame,
    outlier_df: pd.DataFrame,
    ml_df: pd.DataFrame,
    km_df: pd.DataFrame,
    task_meta: dict[str, Any],
) -> str:
    """Render comprehensive UTF-8 Markdown documentation for Sprint 04 Part 05."""
    lines = [
        "# Sprint 04 (Part 05) — Feature Scaling Strategy & Empirical Benchmark Report",
        "",
        f"- **Generated (UTC):** `{datetime.now(timezone.utc).isoformat()}`",
        "- **Part 04 Remediation Applied:** Dropped numerically exploding `order_fulfillment_ratio_yeojohnson` / `best_tx` (`~7.8e26`) and replaced with bounded `return_rate = 1 - order_fulfillment_ratio`, `return_rate_log1p`, and `has_any_return`.",
        f"- **Leak-Free Supervised Benchmark:** Temporal repeat-purchase classification (`horizon={task_meta.get('horizon_days', 180)}d`, cutoff `{task_meta.get('cutoff_date', 'N/A')}`, `n={task_meta.get('historical_customers', 0):,}`, positive rate `{task_meta.get('positive_repeat_rate_pct', 0):.2f}%`). All scalers fit strictly inside scikit-learn `Pipeline` on training folds only.",
        "",
        "## 1. StandardScaler, MinMaxScaler, RobustScaler & MaxAbsScaler Verification (Transformed Track)",
        "",
        "| Feature | Scaler | Min | Max | Mean | SD | Median | IQR | Skewness | |Skew Δ| |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    tx_sub = summary_df[summary_df["track"] == "Transformed"]
    for _, r in tx_sub.iterrows():
        lines.append(
            f"| {r['feature_label']} | {r['scaler']} | {r['min']:.3f} | {r['max']:.3f} | "
            f"{r['mean']:.4f} | {r['sd']:.4f} | {r['median']:.3f} | {r['iqr']:.3f} | {r['skewness']:+.2f} | {r['skew_delta']:.5f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Outlier Effect on Each Scaler (Raw vs. Transformed Monetary Value)",
            "",
            "| Track | Scaler | Rows in Bottom 5% of Range | IQR Share of Range % | P99 Scaled | Max |Scaled| |",
            "| :--- | :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    mon_o = outlier_df[outlier_df["feature_label"] == "Monetary Value (£)"]
    for _, r in mon_o.iterrows():
        lines.append(
            f"| **{r['track']}** | {r['scaler']} | {r['pct_rows_in_bottom_5pct_range']:.2f}% | "
            f"{r['iqr_share_of_total_range_pct']:.2f}% | {r['p99_scaled']:.3f} | {r['max_abs_scaled']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Effect of Scaling on Supervised ML Performance (5-Fold Stratified CV)",
            "",
            "| Preprocessing Pipeline | Model | Mean ROC-AUC | SD ROC-AUC | Mean F1 |",
            "| :--- | :--- | ---: | ---: | ---: |",
        ]
    )
    for _, r in ml_df.iterrows():
        lines.append(
            f"| {r['preprocessing']} | {r['model']} | **{r['cv_roc_auc_mean']:.4f}** | {r['cv_roc_auc_std']:.4f} | {r['cv_f1_mean']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 4. Effect of Scaling on Unsupervised K-Means (k=4) Clustering",
            "",
            "| Preprocessing | Silhouette Score | Largest Cluster % | Smallest Cluster Size | Assessment |",
            "| :--- | ---: | ---: | ---: | :--- |",
        ]
    )
    for _, r in km_df.iterrows():
        lines.append(
            f"| {r['preprocessing']} | **{r['silhouette_score']:.4f}** | {r['largest_cluster_pct']:.2f}% | "
            f"{int(r['smallest_cluster_count']):,} | {r['cluster_balance_note']} |"
        )

    lines.extend(
        [
            "",
            "## 5. Documented RetailPulse Production Scaling Selection",
            "",
            "| Model Family / Use Case | Selected Pipeline | Why |",
            "| :--- | :--- | :--- |",
            "| **Linear Models (Logistic, Ridge), SVM, Neural Nets** | `log1p/cbrt` + **`StandardScaler`** | Centers μ=0, σ=1, eliminates extreme leverage, maximizes ROC-AUC and gradient convergence. |",
            "| **K-Means / RFM Clustering & KNN** | `log1p/cbrt` + **`StandardScaler`** | Prevents raw whale spend from isolating 1–3 accounts into degenerate clusters; equal Euclidean weight across R, F, M. |",
            "| **Raw Feature Inputs with Severe Outliers** | **`RobustScaler`** (with `IQR > 0` guard) | Uses median & IQR so extreme values don't shift centering or scale statistics. |",
            "| **Bounded [0, 1] Inputs (Neural Activations / Scoring)** | `log1p/cbrt` + **`MinMaxScaler`** | Guaranteed `[0, 1]` bounds **without** compressing 99% of customers near `0.00`. |",
            "| **Sparse Matrices (TF-IDF / Basket One-Hot)** | **`MaxAbsScaler`** | Preserves exact zeros & sparsity structure without shifting the mean. |",
            "| **Tree-Based Models (RF, XGBoost, LightGBM)** | **No scaling required (`*_raw`)** | Split thresholds are strictly invariant to monotonic scaling. |",
            "",
            "> **Data Leakage Rule:** Scaled columns persisted in `customers_scaled.parquet` and `transactions_scaled.parquet` are strictly for EDA, inspection, and clustering. In **Sprint 05**, all scalers for supervised modeling must be fitted **inside `Pipeline` strictly on training folds only**.",
            "",
        ]
    )
    return "\n".join(lines)


def run_sprint04_feature_scaling(
    processed_dir: str | Path = "data/processed",
    report_dir: str | Path = "reports",
    close_figures: bool = True,
) -> dict[str, Path]:
    """Execute complete Sprint 04 Part 05 Feature Scaling pipeline."""
    proc_dir = Path(processed_dir)
    rep_dir = Path(report_dir)
    fig_dir = rep_dir / "figures" / "sprint04"
    fig_dir.mkdir(parents=True, exist_ok=True)

    tx_df, cust_df = load_and_sanitize_transformed_data(proc_dir)
    summary_df, outlier_df, scaled_cust = run_scaling_experiments(cust_df)
    scaled_tx = attach_transaction_scaled_columns(tx_df)
    ml_df, km_df, task_meta = benchmark_scaling_on_models(tx_df, cust_df)

    paths = {
        "tx_scaled_parquet": proc_dir / "transactions_scaled.parquet",
        "cust_scaled_parquet": proc_dir / "customers_scaled.parquet",
        "scaling_summary_parquet": proc_dir / "sprint04_scaling_summary.parquet",
        "outlier_impact_parquet": proc_dir / "sprint04_scaling_outlier_impact.parquet",
        "ml_bench_parquet": proc_dir / "sprint04_scaling_ml_benchmark.parquet",
        "km_bench_parquet": proc_dir / "sprint04_scaling_kmeans_benchmark.parquet",
        "fig_ranges": fig_dir / "s04_19_scaler_ranges_and_distributions.png",
        "fig_outlier": fig_dir / "s04_20_outlier_effect_on_scalers.png",
        "fig_verify": fig_dir / "s04_21_standard_minmax_robust_verification.png",
        "fig_ml": fig_dir / "s04_22_model_performance_scaling_impact.png",
        "fig_matrix": fig_dir / "s04_23_scaled_feature_distributions_matrix.png",
        "report_json": rep_dir / "sprint04_feature_scaling_report.json",
        "report_md": rep_dir / "sprint04_feature_scaling_report.md",
    }

    scaled_tx.to_parquet(paths["tx_scaled_parquet"], index=False)
    scaled_cust.to_parquet(paths["cust_scaled_parquet"], index=False)
    summary_df.to_parquet(paths["scaling_summary_parquet"], index=False)
    outlier_df.to_parquet(paths["outlier_impact_parquet"], index=False)
    ml_df.to_parquet(paths["ml_bench_parquet"], index=False)
    km_df.to_parquet(paths["km_bench_parquet"], index=False)

    f1 = plot_scaler_ranges_and_distributions(cust_df, paths["fig_ranges"])
    f2 = plot_outlier_effect_on_scalers(outlier_df, paths["fig_outlier"])
    f3 = plot_standard_minmax_robust_verification(summary_df, paths["fig_verify"])
    f4 = plot_model_performance_scaling_impact(ml_df, km_df, paths["fig_ml"])
    f5 = plot_scaled_distributions_matrix(cust_df, paths["fig_matrix"])
    if close_figures:
        for fig in (f1, f2, f3, f4, f5):
            plt.close(fig)

    json_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "temporal_ml_task_meta": task_meta,
        "scaling_summary": summary_df.to_dict(orient="records"),
        "outlier_impact": outlier_df.to_dict(orient="records"),
        "ml_benchmark": ml_df.to_dict(orient="records"),
        "kmeans_benchmark": km_df.to_dict(orient="records"),
    }
    paths["report_json"].write_text(json.dumps(json_payload, indent=2, default=str), encoding="utf-8")
    paths["report_md"].write_text(
        render_scaling_report(summary_df, outlier_df, ml_df, km_df, task_meta),
        encoding="utf-8",
    )

    logger.info("Sprint 04 Part 05 Feature Scaling complete. Artifacts written to %s", rep_dir)
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Sprint 04 Part 05 Feature Scaling.")
    parser.add_argument("--processed-dir", type=str, default="data/processed")
    parser.add_argument("--report-dir", type=str, default="reports")
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()
    run_sprint04_feature_scaling(
        processed_dir=args.processed_dir,
        report_dir=args.report_dir,
    )
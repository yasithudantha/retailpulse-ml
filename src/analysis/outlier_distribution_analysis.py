"""
Sprint 03 (Part 9) — Outlier & Distribution Analysis
(IQR, Z-Score, Modified Z-Score, Log1p Transformation Comparison,
Extreme Entity Investigation & Business Event vs. Data Error Classification) for RetailPulse.

Reads:
  - data/processed/cleaned_transactions.parquet

Generates:
  - data/processed/outlier_distribution_summary.parquet
  - data/processed/extreme_anomaly_audit.parquet
  - reports/figures/sprint03/out_01_raw_vs_log_distributions.png
  - reports/figures/sprint03/out_02_iqr_boxplots_raw_and_log.png
  - reports/figures/sprint03/out_03_iqr_vs_zscore_outlier_comparison.png
  - reports/figures/sprint03/out_04_quantity_price_revenue_scatter.png
  - reports/figures/sprint03/out_05_customer_spend_frequency_outliers.png
  - reports/sprint03_outlier_distribution_analysis.json
  - reports/sprint03_outlier_distribution_analysis.md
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

logger = logging.getLogger(__name__)

NON_MERCHANDISE_CODES = {
    "POST",
    "DOT",
    "M",
    "BANK CHARGES",
    "C2",
    "PADS",
    "ADJUST",
    "ADJUST2",
    "D",
    "S",
    "AMAZONFEE",
    "CRUK",
    "TEST001",
    "TEST002",
    "GIFT",
}


def load_clean_transactions(
    processed_dir: str | Path = "data/processed",
) -> pd.DataFrame:
    """Load Sprint 02 full cleaned transaction dataset."""
    path = Path(processed_dir) / "cleaned_transactions.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing cleaned transactions file at {path}. Run Sprint 02 pipeline first."
        )
    df = pd.read_parquet(path)
    df["invoice_date"] = pd.to_datetime(df["invoice_date"])
    return df


def _shorten(text: str, max_len: int = 32) -> str:
    clean = " ".join(str(text).strip().split())
    if len(clean) <= max_len:
        return clean
    return clean[: max_len - 1].rstrip() + "…"


def build_distribution_series(clean_df: pd.DataFrame) -> dict[str, Any]:
    """
    Construct the 6 core positive active business distributions plus supporting
    line-level, invoice-level, and customer-level tables for outlier diagnostics.
    """
    df = clean_df.copy()
    df["stock_code"] = df["stock_code"].astype(str).str.strip().str.upper()
    df["description"] = df["description"].fillna("UNKNOWN").astype(str).str.strip()
    df["calc_net_revenue"] = (df["net_quantity"] * df["unit_price"]).round(6)
    df["is_non_merchandise"] = df["stock_code"].isin(NON_MERCHANDISE_CODES)

    active_lines = df[(df["net_quantity"] > 0) & (df["unit_price"] > 0)].copy()

    # Invoice-level aggregation across active lines
    invoice_df = (
        active_lines.groupby("invoice_no", as_index=False)
        .agg(
            invoice_date=("invoice_date", "min"),
            customer_id=("customer_id", "first"),
            country=("country", "first"),
            distinct_skus=("stock_code", "nunique"),
            line_count=("stock_code", "count"),
            net_units=("net_quantity", "sum"),
            net_revenue_gbp=("calc_net_revenue", "sum"),
            non_merch_lines=("is_non_merchandise", "sum"),
        )
        .sort_values("net_revenue_gbp", ascending=False)
        .reset_index(drop=True)
    )
    invoice_df["net_revenue_gbp"] = invoice_df["net_revenue_gbp"].round(2)

    # Customer-level aggregation across identified customers with active purchases
    ident_active = active_lines[active_lines["customer_id"].notna()].copy()
    customer_df = (
        ident_active.groupby("customer_id", as_index=False)
        .agg(
            country=("country", "first"),
            active_invoices=("invoice_no", "nunique"),
            distinct_skus=("stock_code", "nunique"),
            net_units=("net_quantity", "sum"),
            lifetime_spend_gbp=("calc_net_revenue", "sum"),
            first_purchase=("invoice_date", "min"),
            last_purchase=("invoice_date", "max"),
        )
        .sort_values("lifetime_spend_gbp", ascending=False)
        .reset_index(drop=True)
    )
    customer_df["lifetime_spend_gbp"] = customer_df["lifetime_spend_gbp"].round(2)
    customer_df["aov_gbp"] = (
        customer_df["lifetime_spend_gbp"] / customer_df["active_invoices"].clip(lower=1)
    ).round(2)

    series_map: dict[str, pd.Series] = {
        "Line Net Quantity (Units)": active_lines["net_quantity"].astype(float),
        "Unit Price (£)": active_lines["unit_price"].astype(float),
        "Line Net Revenue (£)": active_lines["calc_net_revenue"].astype(float),
        "Invoice Net Revenue (£)": invoice_df["net_revenue_gbp"].astype(float),
        "Customer Lifetime Spend (£)": customer_df["lifetime_spend_gbp"].astype(float),
        "Customer Purchase Frequency (Orders)": customer_df["active_invoices"].astype(float),
    }

    return {
        "all_clean_df": df,
        "active_lines": active_lines,
        "invoice_df": invoice_df,
        "customer_df": customer_df,
        "series_map": series_map,
    }


def analyze_distributions_and_outliers(
    series_map: dict[str, pd.Series],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute full distributional statistics, Tukey IQR outlier bounds (1.5x and 3.0x),
    Standard Z-Score (|Z| > 3), Modified Robust MAD Z-Score (|MZ| > 3.5),
    and Raw vs. Log1p transformation skewness/kurtosis comparisons.
    """
    summary_rows = []
    log_comp_rows = []

    for metric_name, s in series_map.items():
        arr = s.dropna().to_numpy(dtype=float)
        n = len(arr)
        if n == 0:
            continue

        mean_val = float(np.mean(arr))
        sd_val = float(np.std(arr, ddof=1)) if n > 1 else 0.0
        q1, med_val, q3 = [float(v) for v in np.percentile(arr, [25, 50, 75])]
        p90, p95, p99 = [float(v) for v in np.percentile(arr, [90, 95, 99])]
        min_val = float(np.min(arr))
        max_val = float(np.max(arr))
        iqr_val = q3 - q1

        # Tukey IQR fences
        iqr_lower = q1 - 1.5 * iqr_val
        iqr_upper = q3 + 1.5 * iqr_val
        iqr_extreme_upper = q3 + 3.0 * iqr_val

        iqr_outliers = int(np.sum((arr < iqr_lower) | (arr > iqr_upper)))
        iqr_extreme_outliers = int(np.sum(arr > iqr_extreme_upper))

        # Standard Z-Score (|Z| > 3.0)
        if sd_val > 1e-12:
            z_scores = (arr - mean_val) / sd_val
            z_outliers = int(np.sum(np.abs(z_scores) > 3.0))
            z_threshold_upper = mean_val + 3.0 * sd_val
        else:
            z_outliers = 0
            z_threshold_upper = mean_val

        # Modified Robust Z-Score using MAD: 0.6745 * (x - median) / MAD
        mad = float(np.median(np.abs(arr - med_val)))
        if mad > 1e-12:
            mod_z = 0.6745 * (arr - med_val) / mad
            mod_z_outliers = int(np.sum(np.abs(mod_z) > 3.5))
        else:
            mod_z_outliers = 0

        raw_skew = float(stats.skew(arr, bias=False)) if n > 2 and sd_val > 1e-12 else 0.0
        raw_kurt = float(stats.kurtosis(arr, bias=False)) if n > 3 and sd_val > 1e-12 else 0.0

        # Log1p transformation metrics
        log_arr = np.log1p(np.maximum(arr, 0.0))
        log_mean = float(np.mean(log_arr))
        log_sd = float(np.std(log_arr, ddof=1)) if n > 1 else 0.0
        log_med = float(np.median(log_arr))
        log_skew = float(stats.skew(log_arr, bias=False)) if n > 2 and log_sd > 1e-12 else 0.0
        log_kurt = float(stats.kurtosis(log_arr, bias=False)) if n > 3 and log_sd > 1e-12 else 0.0
        if log_sd > 1e-12:
            log_z = (log_arr - log_mean) / log_sd
            log_z_outliers = int(np.sum(np.abs(log_z) > 3.0))
        else:
            log_z_outliers = 0

        skew_red_pct = (
            round((1.0 - abs(log_skew) / max(abs(raw_skew), 1e-9)) * 100.0, 2)
            if abs(raw_skew) > 1e-6
            else 0.0
        )
        kurt_red_pct = (
            round((1.0 - abs(log_kurt) / max(abs(raw_kurt), 1e-9)) * 100.0, 2)
            if abs(raw_kurt) > 1e-6
            else 0.0
        )

        summary_rows.append(
            {
                "metric": metric_name,
                "count": n,
                "mean": round(mean_val, 2),
                "sd": round(sd_val, 2),
                "min": round(min_val, 2),
                "q1": round(q1, 2),
                "median": round(med_val, 2),
                "q3": round(q3, 2),
                "iqr": round(iqr_val, 2),
                "p90": round(p90, 2),
                "p95": round(p95, 2),
                "p99": round(p99, 2),
                "max": round(max_val, 2),
                "iqr_upper_fence": round(iqr_upper, 2),
                "iqr_extreme_fence": round(iqr_extreme_upper, 2),
                "iqr_outlier_count": iqr_outliers,
                "iqr_outlier_pct": round(iqr_outliers / n * 100.0, 2),
                "iqr_extreme_count": iqr_extreme_outliers,
                "iqr_extreme_pct": round(iqr_extreme_outliers / n * 100.0, 2),
                "z_upper_threshold": round(z_threshold_upper, 2),
                "z_outlier_count": z_outliers,
                "z_outlier_pct": round(z_outliers / n * 100.0, 2),
                "mod_z_outlier_count": mod_z_outliers,
                "mod_z_outlier_pct": round(mod_z_outliers / n * 100.0, 2),
                "raw_skewness": round(raw_skew, 2),
                "raw_kurtosis": round(raw_kurt, 2),
            }
        )

        log_comp_rows.append(
            {
                "metric": metric_name,
                "raw_mean": round(mean_val, 2),
                "raw_median": round(med_val, 2),
                "raw_skewness": round(raw_skew, 2),
                "raw_kurtosis": round(raw_kurt, 2),
                "raw_z_outliers": z_outliers,
                "raw_z_outlier_pct": round(z_outliers / n * 100.0, 2),
                "log1p_mean": round(log_mean, 3),
                "log1p_median": round(log_med, 3),
                "log1p_skewness": round(log_skew, 2),
                "log1p_kurtosis": round(log_kurt, 2),
                "log1p_z_outliers": log_z_outliers,
                "log1p_z_outlier_pct": round(log_z_outliers / n * 100.0, 2),
                "skewness_reduction_pct": skew_red_pct,
                "kurtosis_reduction_pct": kurt_red_pct,
            }
        )

    return pd.DataFrame(summary_rows), pd.DataFrame(log_comp_rows)


def investigate_extreme_entities(
    dist_data: dict[str, Any],
    top_n: int = 10,
) -> dict[str, pd.DataFrame]:
    """
    Investigate extreme customer spending, unusually large orders (by revenue & units),
    and extreme product unit prices, tagging each record as a genuine business event
    or non-merchandise/operational anomaly.
    """
    all_df = dist_data["all_clean_df"]
    active_lines = dist_data["active_lines"]
    invoice_df = dist_data["invoice_df"]
    customer_df = dist_data["customer_df"]

    # 1. Extreme Customer Spending (Top 10 by Lifetime Spend)
    top_customers = customer_df.head(top_n).copy()
    top_customers["customer_id_str"] = top_customers["customer_id"].astype("Int64").astype(str)
    top_customers["classification"] = np.where(
        top_customers["active_invoices"] >= 20,
        "Genuine B2B Wholesale Key Account (High Frequency & Bulk)",
        "Genuine High-Volume B2B Buyer (Large Basket Size)",
    )

    # 2. Unusually Large Orders (Top 10 by Net Invoice Revenue)
    top_orders_rev = invoice_df.head(top_n).copy()
    # Check if customer also had large cancellations on the same day or overall
    cust_cancels = (
        all_df[all_df["cancelled_qty"] > 0]
        .groupby("customer_id", as_index=False)
        .agg(total_cancelled_qty=("cancelled_qty", "sum"))
    )
    top_orders_rev = top_orders_rev.merge(cust_cancels, on="customer_id", how="left")
    top_orders_rev["total_cancelled_qty"] = top_orders_rev["total_cancelled_qty"].fillna(0).astype(int)

    def _classify_order(row: pd.Series) -> str:
        if row["non_merch_lines"] > 0 and row["distinct_skus"] == row["non_merch_lines"]:
            return "Non-Merchandise Fee / Manual Adjustment Invoice"
        if row["net_units"] >= 50000 and row["total_cancelled_qty"] >= 50000:
            return "Genuine Bulk Order with Historical Reversal / Re-Order Cycle"
        if row["distinct_skus"] == 1 and row["net_units"] >= 10000:
            return "Genuine Single-SKU B2B Pallet Purchase"
        return "Genuine Multi-SKU B2B Wholesale Restock Order"

    top_orders_rev["classification"] = top_orders_rev.apply(_classify_order, axis=1)

    # 3. Extreme Product Prices (Top 10 Highest Unit Price Active Lines)
    top_prices = (
        active_lines.sort_values(["unit_price", "calc_net_revenue"], ascending=[False, False])
        .head(top_n)[
            [
                "invoice_no",
                "invoice_date",
                "stock_code",
                "description",
                "net_quantity",
                "unit_price",
                "calc_net_revenue",
                "country",
                "is_non_merchandise",
            ]
        ]
        .copy()
    )
    top_prices["calc_net_revenue"] = top_prices["calc_net_revenue"].round(2)

    def _classify_price(row: pd.Series) -> str:
        code = str(row["stock_code"]).upper()
        desc = str(row["description"]).upper()
        if code in NON_MERCHANDISE_CODES or "POSTAGE" in desc or "MANUAL" in desc or "FEE" in desc:
            return "Non-Merchandise Fee / Postage / Manual Override (Exclude from SKU Pricing)"
        return "Genuine High-Ticket Luxury / Furniture Merchandise"

    top_prices["classification"] = top_prices.apply(_classify_price, axis=1)

    # 4. Business Event vs. Data/Operational Error Summary Audit across all active lines
    total_active_lines = len(active_lines)
    total_active_rev = float(active_lines["calc_net_revenue"].sum())

    # Identify extreme line items (> Q3 + 3*IQR on line revenue)
    q1_rev, q3_rev = np.percentile(active_lines["calc_net_revenue"], [25, 75])
    extreme_fence = q3_rev + 3.0 * (q3_rev - q1_rev)
    extreme_lines = active_lines[active_lines["calc_net_revenue"] > extreme_fence].copy()

    cond_non_merch = extreme_lines["is_non_merchandise"]
    cond_high_ticket_unit = (~cond_non_merch) & (extreme_lines["unit_price"] >= 50.0) & (extreme_lines["net_quantity"] <= 10)
    cond_b2b_bulk = (~cond_non_merch) & (~cond_high_ticket_unit)

    audit_rows = [
        {
            "category": "Genuine B2B Wholesale Bulk Line Items",
            "line_count": int(cond_b2b_bulk.sum()),
            "share_of_extreme_lines_pct": round(float(cond_b2b_bulk.mean() * 100.0), 2) if len(extreme_lines) > 0 else 0.0,
            "net_revenue_gbp": round(float(extreme_lines.loc[cond_b2b_bulk, "calc_net_revenue"].sum()), 2),
            "share_of_total_revenue_pct": round(
                float(extreme_lines.loc[cond_b2b_bulk, "calc_net_revenue"].sum() / max(total_active_rev, 1e-9) * 100.0),
                2,
            ),
            "analytical_treatment": "Retain for revenue & forecasting; model with log1p / quantile loss",
        },
        {
            "category": "Genuine High-Ticket Physical Merchandise",
            "line_count": int(cond_high_ticket_unit.sum()),
            "share_of_extreme_lines_pct": round(float(cond_high_ticket_unit.mean() * 100.0), 2) if len(extreme_lines) > 0 else 0.0,
            "net_revenue_gbp": round(float(extreme_lines.loc[cond_high_ticket_unit, "calc_net_revenue"].sum()), 2),
            "share_of_total_revenue_pct": round(
                float(extreme_lines.loc[cond_high_ticket_unit, "calc_net_revenue"].sum() / max(total_active_rev, 1e-9) * 100.0),
                2,
            ),
            "analytical_treatment": "Retain as valid luxury/furniture catalog tier",
        },
        {
            "category": "Non-Merchandise Fees, Postage & Manual Overrides",
            "line_count": int(cond_non_merch.sum()),
            "share_of_extreme_lines_pct": round(float(cond_non_merch.mean() * 100.0), 2) if len(extreme_lines) > 0 else 0.0,
            "net_revenue_gbp": round(float(extreme_lines.loc[cond_non_merch, "calc_net_revenue"].sum()), 2),
            "share_of_total_revenue_pct": round(
                float(extreme_lines.loc[cond_non_merch, "calc_net_revenue"].sum() / max(total_active_rev, 1e-9) * 100.0),
                2,
            ),
            "analytical_treatment": "Exclude from product basket mining & unit-price elasticity models",
        },
    ]
    audit_df = pd.DataFrame(audit_rows)

    return {
        "top_extreme_customers": top_customers,
        "top_extreme_orders": top_orders_rev,
        "top_extreme_prices": top_prices,
        "anomaly_taxonomy": audit_df,
        "total_active_lines": total_active_lines,
        "extreme_line_fence_gbp": round(float(extreme_fence), 2),
        "extreme_line_count": int(len(extreme_lines)),
    }


def plot_raw_vs_log_distributions(
    series_map: dict[str, pd.Series],
    log_comp_df: pd.DataFrame,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart 1: Raw Right-Skewed Distributions vs. Log1p-Transformed Distributions (3 Key Metrics)."""
    sns.set_theme(style="whitegrid", context="notebook")
    selected = [
        "Line Net Quantity (Units)",
        "Invoice Net Revenue (£)",
        "Customer Lifetime Spend (£)",
    ]
    fig, axes = plt.subplots(3, 2, figsize=(16.5, 13.5))
    fig.suptitle(
        "Sprint 03 — Distribution Comparison Before vs. After Log1p Transformation",
        fontsize=14,
        fontweight="bold",
    )

    comp_lookup = log_comp_df.set_index("metric")

    for row_idx, metric in enumerate(selected):
        arr = series_map[metric].dropna().to_numpy(dtype=float)
        row_info = comp_lookup.loc[metric]

        # Left: Raw (clipped at P99 for visual clarity of body)
        p99 = np.percentile(arr, 99)
        raw_vis = arr[arr <= p99]
        ax_raw = axes[row_idx, 0]
        ax_raw.hist(raw_vis, bins=40, color="#2563EB", edgecolor="white", alpha=0.88)
        ax_raw.axvline(row_info["raw_median"], color="#DC2626", linestyle="--", linewidth=1.7, label=f"Median: {row_info['raw_median']:,.1f}")
        ax_raw.axvline(row_info["raw_mean"], color="#D97706", linestyle=":", linewidth=1.9, label=f"Mean: {row_info['raw_mean']:,.1f}")
        ax_raw.set_title(
            f"RAW: {metric} (≤P99 | Skew = {row_info['raw_skewness']:.2f})",
            fontweight="bold",
            fontsize=10.5,
        )
        ax_raw.set_ylabel("Frequency")
        ax_raw.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
        ax_raw.legend(loc="upper right", fontsize=8.5)

        # Right: Log1p transformed
        log_arr = np.log1p(np.maximum(arr, 0.0))
        ax_log = axes[row_idx, 1]
        ax_log.hist(log_arr, bins=40, color="#0D9488", edgecolor="white", alpha=0.88)
        ax_log.axvline(row_info["log1p_median"], color="#DC2626", linestyle="--", linewidth=1.7, label=f"Log Median: {row_info['log1p_median']:.2f}")
        ax_log.axvline(row_info["log1p_mean"], color="#D97706", linestyle=":", linewidth=1.9, label=f"Log Mean: {row_info['log1p_mean']:.2f}")
        ax_log.set_title(
            f"LOG1P: log(1 + x) (Skew = {row_info['log1p_skewness']:.2f} | -{row_info['skewness_reduction_pct']:.1f}% Skew)",
            fontweight="bold",
            fontsize=10.5,
        )
        ax_log.set_ylabel("Frequency")
        ax_log.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
        ax_log.legend(loc="upper right", fontsize=8.5)

    fig.subplots_adjust(hspace=0.36, wspace=0.24, top=0.92)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_iqr_boxplots_raw_and_log(
    series_map: dict[str, pd.Series],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart 2: Tukey IQR Boxplots Across All 6 Core Metrics (Raw Scale vs. Log1p Scale)."""
    sns.set_theme(style="whitegrid", context="notebook")
    metrics = list(series_map.keys())
    short_names = [
        "Line Qty",
        "Unit Price (£)",
        "Line Rev (£)",
        "Invoice Rev (£)",
        "Cust Spend (£)",
        "Cust Orders",
    ]

    fig, axes = plt.subplots(1, 2, figsize=(17.0, 6.8))
    fig.suptitle(
        "Sprint 03 — Tukey IQR Outlier Boxplots Across Core Business Metrics (Raw vs. Log1p)",
        fontsize=14,
        fontweight="bold",
    )

    raw_arrays = [series_map[m].dropna().to_numpy(dtype=float) for m in metrics]
    log_arrays = [np.log1p(np.maximum(a, 0.0)) for a in raw_arrays]

    # Left: Raw boxplots on symlog x-axis so extreme outliers are visible without crushing IQR boxes
    bp1 = axes[0].boxplot(
        raw_arrays,
        orientation="horizontal",
        tick_labels=short_names,
        patch_artist=True,
        flierprops=dict(marker="o", markersize=2.5, alpha=0.25, markeredgecolor="#DC2626"),
        medianprops=dict(color="#111827", linewidth=2.0),
    )
    for patch in bp1["boxes"]:
        patch.set_facecolor("#93C5FD")
        patch.set_edgecolor("#1D4ED8")
    axes[0].set_xscale("symlog", linthresh=10.0)
    axes[0].set_title("Raw Scale Boxplots (SymLog Axis Showing Extreme Fliers)", fontweight="bold")
    axes[0].set_xlabel("Raw Value (SymLog Scale)")
    axes[0].invert_yaxis()

    # Right: Log1p boxplots
    bp2 = axes[1].boxplot(
        log_arrays,
        orientation="horizontal",
        tick_labels=short_names,
        patch_artist=True,
        flierprops=dict(marker="o", markersize=2.5, alpha=0.25, markeredgecolor="#7C3AED"),
        medianprops=dict(color="#111827", linewidth=2.0),
    )
    for patch in bp2["boxes"]:
        patch.set_facecolor("#99F6E4")
        patch.set_edgecolor("#0F766E")
    axes[1].set_title("Log1p-Transformed Boxplots (Normalized Whiskers & IQR)", fontweight="bold")
    axes[1].set_xlabel("log(1 + x)")
    axes[1].invert_yaxis()

    fig.subplots_adjust(wspace=0.28, top=0.88)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_outlier_method_comparison(
    summary_df: pd.DataFrame,
    log_comp_df: pd.DataFrame,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart 3: Outlier Detection Rates (%) — Tukey IQR vs. Standard Z-Score vs. Modified MAD Z vs. Log1p Z."""
    sns.set_theme(style="whitegrid", context="notebook")
    merged = summary_df.merge(log_comp_df[["metric", "log1p_z_outlier_pct"]], on="metric")
    short_labels = [
        "Line Qty",
        "Unit Price",
        "Line Rev",
        "Invoice Rev",
        "Cust Spend",
        "Cust Freq",
    ]
    x = np.arange(len(merged))
    w = 0.20

    fig, ax = plt.subplots(figsize=(15.0, 6.4))
    b1 = ax.bar(x - 1.5 * w, merged["iqr_outlier_pct"], width=w, label="Tukey IQR (> Q3 + 1.5×IQR)", color="#2563EB")
    b2 = ax.bar(x - 0.5 * w, merged["mod_z_outlier_pct"], width=w, label="Modified Robust Z (|MZ| > 3.5)", color="#0D9488")
    b3 = ax.bar(x + 0.5 * w, merged["z_outlier_pct"], width=w, label="Standard Raw Z (|Z| > 3.0)", color="#D97706")
    b4 = ax.bar(x + 1.5 * w, merged["log1p_z_outlier_pct"], width=w, label="Log1p Z-Score (|Z_log| > 3.0)", color="#7C3AED")

    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontweight="bold")
    ax.set_ylabel("Detected Outlier Share (% of Observations)")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter())
    ax.set_title(
        "Sprint 03 — Outlier Detection Rate Comparison Across Statistical Methods",
        fontsize=13,
        fontweight="bold",
    )
    ax.legend(loc="upper right")

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.25,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.8,
            )
    ax.set_ylim(0, max(merged["iqr_outlier_pct"].max(), merged["mod_z_outlier_pct"].max()) * 1.18)

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_bivariate_transaction_scatters(
    dist_data: dict[str, Any],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart 4: Bivariate Outlier Scatter Plots (Unit Price vs. Quantity & Invoice Units vs. Revenue)."""
    sns.set_theme(style="whitegrid", context="notebook")
    active = dist_data["active_lines"]
    inv_df = dist_data["invoice_df"]

    # Deterministic subsample up to 25,000 points for crisp rendering while preserving all extreme outliers
    if len(active) > 25000:
        extreme_mask = (active["net_quantity"] >= 500) | (active["unit_price"] >= 50.0)
        extremes = active[extreme_mask]
        normals = active[~extreme_mask].sample(n=min(25000 - len(extremes), int((~extreme_mask).sum())), random_state=42)
        vis_lines = pd.concat([normals, extremes], ignore_index=True)
    else:
        vis_lines = active

    fig, axes = plt.subplots(1, 2, figsize=(17.0, 6.8))
    fig.suptitle(
        "Sprint 03 — Bivariate Outlier Scatter Diagnostics (Line-Item & Invoice Level)",
        fontsize=14,
        fontweight="bold",
    )

    # Left: Unit Price vs Net Quantity (log-log)
    merch_mask = ~vis_lines["is_non_merchandise"]
    axes[0].scatter(
        vis_lines.loc[merch_mask, "unit_price"],
        vis_lines.loc[merch_mask, "net_quantity"],
        s=10,
        alpha=0.25,
        color="#2563EB",
        label="Merchandise Lines",
    )
    axes[0].scatter(
        vis_lines.loc[~merch_mask, "unit_price"],
        vis_lines.loc[~merch_mask, "net_quantity"],
        s=28,
        alpha=0.75,
        color="#DC2626",
        marker="^",
        label="Non-Merchandise (POST/DOT/M/FEE)",
    )
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_title("Line-Item Unit Price (£) vs. Net Quantity (Log-Log)", fontweight="bold")
    axes[0].set_xlabel("Unit Price (£, Log10 Scale)")
    axes[0].set_ylabel("Net Quantity (Units, Log10 Scale)")
    axes[0].legend(loc="upper right")

    # Right: Invoice Net Units vs Invoice Net Revenue (log-log)
    axes[1].scatter(
        inv_df["net_units"],
        inv_df["net_revenue_gbp"],
        s=14,
        alpha=0.35,
        color="#0D9488",
    )
    top5_inv = inv_df.head(5)
    axes[1].scatter(
        top5_inv["net_units"],
        top5_inv["net_revenue_gbp"],
        s=75,
        color="#DC2626",
        edgecolors="black",
        zorder=4,
        label="Top 5 Revenue Invoices",
    )
    for _, r in top5_inv.iterrows():
        axes[1].annotate(
            f"Inv {r['invoice_no']} (£{r['net_revenue_gbp']:,.0f})",
            (r["net_units"], r["net_revenue_gbp"]),
            xytext=(-12, -12),
            textcoords="offset points",
            fontsize=8.0,
            fontweight="bold",
        )
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_title("Invoice Net Units vs. Net Revenue (£) (Log-Log)", fontweight="bold")
    axes[1].set_xlabel("Invoice Net Units (Log10 Scale)")
    axes[1].set_ylabel("Invoice Net Revenue (£, Log10 Scale)")
    axes[1].legend(loc="lower right")

    fig.subplots_adjust(wspace=0.26, top=0.88)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_customer_outliers_and_taxonomy(
    dist_data: dict[str, Any],
    summary_df: pd.DataFrame,
    ext_info: dict[str, Any],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart 5: Customer Frequency vs. Spend Outlier Quadrant & Extreme Line Revenue Taxonomy."""
    sns.set_theme(style="whitegrid", context="notebook")
    cust_df = dist_data["customer_df"]
    sum_lookup = summary_df.set_index("metric")
    spend_iqr = sum_lookup.loc["Customer Lifetime Spend (£)", "iqr_upper_fence"]
    freq_iqr = sum_lookup.loc["Customer Purchase Frequency (Orders)", "iqr_upper_fence"]

    fig, axes = plt.subplots(1, 2, figsize=(17.0, 6.8))
    fig.suptitle(
        "Sprint 03 — Customer Spend vs. Frequency Outliers & Extreme Revenue Taxonomy",
        fontsize=14,
        fontweight="bold",
    )

    # Left: Customer Frequency vs Lifetime Spend (log-log) with IQR fences
    axes[0].scatter(
        cust_df["active_invoices"],
        cust_df["lifetime_spend_gbp"],
        s=18,
        alpha=0.38,
        color="#4F46E5",
    )
    axes[0].axhline(spend_iqr, color="#DC2626", linestyle="--", linewidth=1.5, label=f"Spend IQR Fence (£{spend_iqr:,.0f})")
    axes[0].axvline(freq_iqr, color="#D97706", linestyle=":", linewidth=1.7, label=f"Freq IQR Fence ({freq_iqr:.1f} orders)")

    top5_c = cust_df.head(5)
    axes[0].scatter(
        top5_c["active_invoices"],
        top5_c["lifetime_spend_gbp"],
        s=80,
        color="#F59E0B",
        edgecolors="black",
        zorder=4,
    )
    for _, r in top5_c.iterrows():
        cid = int(r["customer_id"])
        axes[0].annotate(
            f"ID {cid} (£{r['lifetime_spend_gbp']:,.0f})",
            (r["active_invoices"], r["lifetime_spend_gbp"]),
            xytext=(6, 4),
            textcoords="offset points",
            fontsize=8.0,
            fontweight="bold",
        )
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_title("Customer Purchase Frequency vs. Lifetime Spend (£)", fontweight="bold")
    axes[0].set_xlabel("Active Orders per Customer (Log10 Scale)")
    axes[0].set_ylabel("Lifetime Net Spend (£, Log10 Scale)")
    axes[0].legend(loc="lower right")

    # Right: Anomaly Taxonomy Revenue Breakdown
    tax_df = ext_info["anomaly_taxonomy"]
    short_cats = [
        "Genuine B2B\nWholesale Bulk",
        "Genuine High-Ticket\nMerchandise",
        "Non-Merchandise\nFees / Overrides",
    ]
    colors = ["#0D9488", "#2563EB", "#DC2626"]
    bars = axes[1].bar(short_cats, tax_df["net_revenue_gbp"], color=colors, width=0.52, alpha=0.9)
    axes[1].set_title(
        f"Extreme Line Items (> £{ext_info['extreme_line_fence_gbp']:,.2f}): Revenue by Classification",
        fontweight="bold",
    )
    axes[1].set_ylabel("Net Revenue (£)")
    axes[1].yaxis.set_major_formatter(mticker.StrMethodFormatter("£{x:,.0f}"))
    for bar, (_, r) in zip(bars, tax_df.iterrows()):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(tax_df["net_revenue_gbp"].max() * 0.02, 100),
            f"£{r['net_revenue_gbp']:,.0f}\n({int(r['line_count']):,} lines)",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
        )
    axes[1].set_ylim(0, max(tax_df["net_revenue_gbp"].max() * 1.18, 1000))

    fig.subplots_adjust(wspace=0.26, top=0.88)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def generate_outlier_observations(
    summary_df: pd.DataFrame,
    log_comp_df: pd.DataFrame,
    ext_info: dict[str, Any],
) -> list[str]:
    """Generate structured, data-backed observations for Sprint 03 Part 9."""
    s_lookup = summary_df.set_index("metric")
    l_lookup = log_comp_df.set_index("metric")

    inv_row = s_lookup.loc["Invoice Net Revenue (£)"]
    inv_log = l_lookup.loc["Invoice Net Revenue (£)"]
    cust_row = s_lookup.loc["Customer Lifetime Spend (£)"]
    tax_df = ext_info["anomaly_taxonomy"]
    b2b_row = tax_df.iloc[0]
    non_merch_row = tax_df.iloc[2]

    top_cust = ext_info["top_extreme_customers"].iloc[0]
    top_ord = ext_info["top_extreme_orders"].iloc[0]

    return [
        (
            f"1. Heavy Right-Skewness Across All Retail Distributions: Every core metric exhibits extreme positive skewness "
            f"driven by B2B wholesale bulk purchasing—Invoice Net Revenue averages £{inv_row['mean']:,.2f} vs. median "
            f"£{inv_row['median']:,.2f} (IQR £{inv_row['iqr']:,.2f}, Skewness={inv_row['raw_skewness']:.2f}), while Customer "
            f"Lifetime Spend averages £{cust_row['mean']:,.2f} vs. median £{cust_row['median']:,.2f} (Skewness={cust_row['raw_skewness']:.2f})."
        ),
        (
            f"2. IQR vs. Z-Score Detection Sensitivity: Under heavy skewness, standard Z-scores (|Z| > 3.0) flag only "
            f"{inv_row['z_outlier_pct']:.2f}% of invoices because extreme bulk orders inflate standard deviation (£{inv_row['sd']:,.2f}), "
            f"whereas Tukey IQR (> £{inv_row['iqr_upper_fence']:,.2f}) captures {inv_row['iqr_outlier_pct']:.2f}% and Modified MAD Z-score "
            f"flags {inv_row['mod_z_outlier_pct']:.2f}%."
        ),
        (
            f"3. Log1p Transformation Stabilization: Applying log(1 + x) reduces Invoice Net Revenue skewness by "
            f"{inv_log['skewness_reduction_pct']:.1f}% (from {inv_log['raw_skewness']:.2f} down to {inv_log['log1p_skewness']:.2f}) "
            f"and Customer Lifetime Spend skewness by {l_lookup.loc['Customer Lifetime Spend (£)', 'skewness_reduction_pct']:.1f}%, "
            f"confirming that downstream forecasting and segmentation models should operate on log-transformed targets."
        ),
        (
            f"4. Extreme Customers & Orders Are Genuine B2B Key Accounts: Top customer ID {int(top_cust['customer_id'])} "
            f"({top_cust['country']}) generated £{top_cust['lifetime_spend_gbp']:,.2f} across {int(top_cust['active_invoices'])} "
            f"orders, and top invoice {top_ord['invoice_no']} totaled £{top_ord['net_revenue_gbp']:,.2f} ({int(top_ord['net_units']):,} units)."
        ),
        (
            f"5. Genuine Business Events vs. Non-Merchandise Anomalies: Among {ext_info['extreme_line_count']:,} extreme revenue lines "
            f"(> £{ext_info['extreme_line_fence_gbp']:,.2f}), {b2b_row['share_of_extreme_lines_pct']:.1f}% (£{b2b_row['net_revenue_gbp']:,.2f}) "
            f"are genuine B2B wholesale bulk transactions, whereas {non_merch_row['share_of_extreme_lines_pct']:.1f}% "
            f"(£{non_merch_row['net_revenue_gbp']:,.2f}) represent non-merchandise fees/postage/manual overrides that must be excluded "
            f"from SKU-level demand and elasticity models."
        ),
    ]


def render_outlier_markdown_report(
    summary_df: pd.DataFrame,
    log_comp_df: pd.DataFrame,
    ext_info: dict[str, Any],
    observations: list[str],
) -> str:
    """Render structured Markdown report for Sprint 03 Part 9 Outlier & Distribution Analysis."""
    lines = [
        "# Sprint 03 (Part 9) — Outlier & Distribution Analysis Report",
        "",
        f"- **Generated (UTC):** `{datetime.now(timezone.utc).isoformat()}`",
        f"- **Active Positive Merchandise/Service Lines Analyzed:** `{ext_info['total_active_lines']:,}`",
        f"- **Extreme Line Revenue Fence (`Q3 + 3.0 × IQR`):** `£{ext_info['extreme_line_fence_gbp']:,.2f}` (`{ext_info['extreme_line_count']:,}` extreme lines)",
        "",
        "## 1. Core Distribution Profiles & Tukey IQR / Z-Score Outlier Summary",
        "",
        "| Metric | Count | Mean | SD | Median | IQR | P99 | Max | IQR Upper Fence | IQR Outliers % | Raw Z Outliers % | Mod MAD Z % |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in summary_df.iterrows():
        lines.append(
            f"| {r['metric']} | {int(r['count']):,} | {r['mean']:,.2f} | {r['sd']:,.2f} | {r['median']:,.2f} | "
            f"{r['iqr']:,.2f} | {r['p99']:,.2f} | {r['max']:,.2f} | {r['iqr_upper_fence']:,.2f} | "
            f"{r['iqr_outlier_pct']:.2f}% | {r['z_outlier_pct']:.2f}% | {r['mod_z_outlier_pct']:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## 2. Before vs. After Log1p Transformation Comparison",
            "",
            "| Metric | Raw Skew | Log1p Skew | Skew Reduction % | Raw Kurtosis | Log1p Kurtosis | Raw Z Outliers % | Log1p Z Outliers % |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for _, r in log_comp_df.iterrows():
        lines.append(
            f"| {r['metric']} | {r['raw_skewness']:.2f} | {r['log1p_skewness']:.2f} | {r['skewness_reduction_pct']:.1f}% | "
            f"{r['raw_kurtosis']:.2f} | {r['log1p_kurtosis']:.2f} | {r['raw_z_outlier_pct']:.2f}% | {r['log1p_z_outlier_pct']:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## 3. Anomaly Taxonomy: Genuine Business Events vs. Non-Merchandise / Operational Anomalies",
            "",
            "| Classification Category | Extreme Line Count | Share of Extreme Lines | Net Revenue (£) | Share of Total Revenue | Analytical Treatment |",
            "| :--- | ---: | ---: | ---: | ---: | :--- |",
        ]
    )
    for _, r in ext_info["anomaly_taxonomy"].iterrows():
        lines.append(
            f"| {r['category']} | {int(r['line_count']):,} | {r['share_of_extreme_lines_pct']:.2f}% | "
            f"£{r['net_revenue_gbp']:,.2f} | {r['share_of_total_revenue_pct']:.2f}% | {r['analytical_treatment']} |"
        )

    lines.extend(
        [
            "",
            "## 4. Top 10 Extreme Spending Customers",
            "",
            "| Customer ID | Country | Active Invoices | Net Units | Lifetime Spend (£) | AOV (£) | Business Classification |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | :--- |",
        ]
    )
    for _, r in ext_info["top_extreme_customers"].iterrows():
        lines.append(
            f"| `{r['customer_id_str']}` | {r['country']} | {int(r['active_invoices']):,} | {int(r['net_units']):,} | "
            f"£{r['lifetime_spend_gbp']:,.2f} | £{r['aov_gbp']:,.2f} | {r['classification']} |"
        )

    lines.extend(
        [
            "",
            "## 5. Top 10 Unusually Large Orders (By Net Revenue £)",
            "",
            "| Invoice No | Country | Distinct SKUs | Net Units | Net Revenue (£) | Business Classification |",
            "| :--- | :--- | ---: | ---: | ---: | :--- |",
        ]
    )
    for _, r in ext_info["top_extreme_orders"].iterrows():
        lines.append(
            f"| `{r['invoice_no']}` | {r['country']} | {int(r['distinct_skus']):,} | {int(r['net_units']):,} | "
            f"£{r['net_revenue_gbp']:,.2f} | {r['classification']} |"
        )

    lines.extend(
        [
            "",
            "## 6. Documented Outlier & Distribution Observations",
            "",
        ]
    )
    for obs in observations:
        lines.append(f"- {obs}")
    lines.append("")
    return "\n".join(lines)


def run_outlier_distribution_pipeline(
    processed_dir: str | Path = "data/processed",
    report_dir: str | Path = "reports",
    close_figures: bool = True,
) -> dict[str, Path]:
    """Execute complete Sprint 03 Part 9 Outlier & Distribution Analysis pipeline."""
    proc_dir = Path(processed_dir)
    rep_dir = Path(report_dir)
    fig_dir = rep_dir / "figures" / "sprint03"
    fig_dir.mkdir(parents=True, exist_ok=True)

    clean_df = load_clean_transactions(proc_dir)
    dist_data = build_distribution_series(clean_df)
    summary_df, log_comp_df = analyze_distributions_and_outliers(dist_data["series_map"])
    ext_info = investigate_extreme_entities(dist_data, top_n=10)
    observations = generate_outlier_observations(summary_df, log_comp_df, ext_info)

    paths = {
        "summary_parquet": proc_dir / "outlier_distribution_summary.parquet",
        "taxonomy_parquet": proc_dir / "extreme_anomaly_audit.parquet",
        "fig_raw_vs_log": fig_dir / "out_01_raw_vs_log_distributions.png",
        "fig_boxplots": fig_dir / "out_02_iqr_boxplots_raw_and_log.png",
        "fig_method_comp": fig_dir / "out_03_iqr_vs_zscore_outlier_comparison.png",
        "fig_bivariate": fig_dir / "out_04_quantity_price_revenue_scatter.png",
        "fig_customer_outliers": fig_dir / "out_05_customer_spend_frequency_outliers.png",
        "report_json": rep_dir / "sprint03_outlier_distribution_analysis.json",
        "report_md": rep_dir / "sprint03_outlier_distribution_analysis.md",
    }

    summary_df.to_parquet(paths["summary_parquet"], index=False)
    ext_info["anomaly_taxonomy"].to_parquet(paths["taxonomy_parquet"], index=False)

    f1 = plot_raw_vs_log_distributions(dist_data["series_map"], log_comp_df, paths["fig_raw_vs_log"])
    f2 = plot_iqr_boxplots_raw_and_log(dist_data["series_map"], paths["fig_boxplots"])
    f3 = plot_outlier_method_comparison(summary_df, log_comp_df, paths["fig_method_comp"])
    f4 = plot_bivariate_transaction_scatters(dist_data, paths["fig_bivariate"])
    f5 = plot_customer_outliers_and_taxonomy(dist_data, summary_df, ext_info, paths["fig_customer_outliers"])
    if close_figures:
        for fig in (f1, f2, f3, f4, f5):
            plt.close(fig)

    json_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "distribution_summary": summary_df.to_dict(orient="records"),
        "log1p_comparison": log_comp_df.to_dict(orient="records"),
        "anomaly_taxonomy": ext_info["anomaly_taxonomy"].to_dict(orient="records"),
        "top_extreme_customers": ext_info["top_extreme_customers"].to_dict(orient="records"),
        "top_extreme_orders": ext_info["top_extreme_orders"].to_dict(orient="records"),
        "top_extreme_prices": ext_info["top_extreme_prices"].to_dict(orient="records"),
        "documented_observations": observations,
    }

    paths["report_json"].write_text(json.dumps(json_payload, indent=2, default=str), encoding="utf-8")
    paths["report_md"].write_text(
        render_outlier_markdown_report(summary_df, log_comp_df, ext_info, observations),
        encoding="utf-8",
    )

    logger.info("Sprint 03 Part 9 Outlier & Distribution Analysis complete. Artifacts written to %s", rep_dir)
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Sprint 03 Part 9 Outlier & Distribution Analysis.")
    parser.add_argument("--processed-dir", type=str, default="data/processed")
    parser.add_argument("--report-dir", type=str, default="reports")
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()
    run_outlier_distribution_pipeline(
        processed_dir=args.processed_dir,
        report_dir=args.report_dir,
    )
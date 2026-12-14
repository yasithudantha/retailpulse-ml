"""
Sprint 03 (Part 1) — Descriptive Statistics, Distribution Diagnostics & Visualizations
for RetailPulse (UCI Online Retail II).

Reads Sprint 02 Parquet artifacts:
  - data/processed/cleaned_transactions.parquet
  - data/processed/cleaned_customer_transactions.parquet

Generates:
  - reports/figures/sprint03/histograms_numerical.png
  - reports/figures/sprint03/boxplots_numerical.png
  - reports/figures/sprint03/barcharts_categorical.png
  - reports/sprint03_descriptive_stats.json
  - reports/sprint03_descriptive_stats.md
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import sys
import matplotlib

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

logger = logging.getLogger(__name__)

NUMERICAL_FEATURES = [
    "quantity",
    "unit_price",
    "line_total",
    "net_quantity",
    "net_line_total",
]

CATEGORICAL_FEATURES = [
    "country",
    "stock_code",
    "description",
    "invoice_no",
    "customer_id",
]


def load_cleaned_datasets(
    processed_dir: str | Path = "data/processed",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load cleaned all-transaction and customer-linked Parquet datasets from Sprint 02."""
    base = Path(processed_dir)
    all_path = base / "cleaned_transactions.parquet"
    cust_path = base / "cleaned_customer_transactions.parquet"

    if not all_path.exists():
        raise FileNotFoundError(f"Missing cleaned dataset: {all_path}. Run Sprint 02 pipeline first.")
    if not cust_path.exists():
        raise FileNotFoundError(f"Missing customer dataset: {cust_path}. Run Sprint 02 pipeline first.")

    clean_df = pd.read_parquet(all_path)
    cust_df = pd.read_parquet(cust_path)
    clean_df["invoice_date"] = pd.to_datetime(clean_df["invoice_date"])
    cust_df["invoice_date"] = pd.to_datetime(cust_df["invoice_date"])
    return clean_df, cust_df


def classify_skewness(skew_val: float) -> str:
    """Classify distribution asymmetry using standard statistical thresholds."""
    abs_s = abs(skew_val)
    direction = "right" if skew_val >= 0 else "left"
    if abs_s < 0.5:
        return "Approximately Symmetric"
    if abs_s < 1.0:
        return f"Moderately {direction.capitalize()}-Skewed"
    if abs_s < 3.0:
        return f"Highly {direction.capitalize()}-Skewed"
    return f"Severely {direction.capitalize()}-Skewed (Heavy-Tailed)"


def compute_pandas_describe(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate extended pandas describe() tables for numerical and categorical features."""
    num_describe = df[NUMERICAL_FEATURES].describe(
        percentiles=[0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99]
    ).T

    cat_frame = df[CATEGORICAL_FEATURES].astype("string")
    cat_describe = cat_frame.describe().T
    return num_describe, cat_describe


def compute_numerical_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute complete univariate descriptive statistics for all numerical columns:
    mean, median, mode, std, variance, CV, min, max, range, Q1, Q2, Q3, IQR,
    Tukey outlier bounds & prevalence, skewness, excess kurtosis, and log1p skewness.
    """
    records: list[dict[str, Any]] = []

    for col in NUMERICAL_FEATURES:
        s = df[col].dropna().astype("float64")
        n = int(len(s))

        mean_val = float(s.mean())
        median_val = float(s.median())
        mode_series = s.mode()
        mode_val = float(mode_series.iloc[0]) if not mode_series.empty else np.nan
        mode_freq = int((s == mode_val).sum()) if not np.isnan(mode_val) else 0

        std_val = float(s.std(ddof=1))
        var_val = float(s.var(ddof=1))
        cv_val = float(std_val / mean_val) if mean_val != 0 else np.nan

        min_val = float(s.min())
        max_val = float(s.max())
        range_val = max_val - min_val

        q1 = float(s.quantile(0.25))
        q2 = float(s.quantile(0.50))
        q3 = float(s.quantile(0.75))
        iqr = q3 - q1

        lower_fence = q1 - 1.5 * iqr
        upper_fence = q3 + 1.5 * iqr
        outlier_mask = (s < lower_fence) | (s > upper_fence)
        outlier_count = int(outlier_mask.sum())
        outlier_pct = round(float(outlier_mask.mean() * 100), 2)

        skew_val = float(s.skew())
        kurt_val = float(s.kurt())
        log_skew_val = float(np.log1p(s.clip(lower=0)).skew())

        records.append(
            {
                "feature": col,
                "count": n,
                "mean": round(mean_val, 4),
                "median": round(median_val, 4),
                "mode": round(mode_val, 4),
                "mode_pct": round((mode_freq / n) * 100, 2),
                "std": round(std_val, 4),
                "variance": round(var_val, 4),
                "cv": round(cv_val, 4),
                "min": round(min_val, 4),
                "q1": round(q1, 4),
                "q2": round(q2, 4),
                "q3": round(q3, 4),
                "max": round(max_val, 4),
                "range": round(range_val, 4),
                "iqr": round(iqr, 4),
                "tukey_upper_fence": round(upper_fence, 4),
                "tukey_outlier_count": outlier_count,
                "tukey_outlier_pct": outlier_pct,
                "skewness": round(skew_val, 4),
                "excess_kurtosis": round(kurt_val, 4),
                "log1p_skewness": round(log_skew_val, 4),
                "skew_classification": classify_skewness(skew_val),
                "is_highly_skewed": bool(abs(skew_val) >= 1.0),
            }
        )

    return pd.DataFrame(records)


def compute_categorical_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Analyze cardinality, modal dominance, and concentration across categorical features."""
    total_rows = int(len(df))
    cat_overview: list[dict[str, Any]] = []

    for col in CATEGORICAL_FEATURES:
        s = df[col].dropna().astype("string")
        non_null = int(len(s))
        missing = total_rows - non_null
        vc = s.value_counts()
        top_val = str(vc.index[0]) if len(vc) > 0 else "<NA>"
        top_freq = int(vc.iloc[0]) if len(vc) > 0 else 0
        top5_share = round(float(vc.head(5).sum() / non_null * 100), 2) if non_null > 0 else 0.0

        cat_overview.append(
            {
                "feature": col,
                "non_null_count": non_null,
                "missing_count": missing,
                "missing_pct": round((missing / total_rows) * 100, 2),
                "unique_count": int(s.nunique()),
                "mode_value": top_val,
                "mode_freq": top_freq,
                "mode_share_pct": round((top_freq / non_null) * 100, 2) if non_null > 0 else 0.0,
                "top_5_share_pct": top5_share,
            }
        )

    # Country breakdown (Top 15 by transactions & net revenue)
    country_dist = (
        df.groupby("country", as_index=False)
        .agg(
            transactions=("invoice_no", "count"),
            unique_invoices=("invoice_no", "nunique"),
            unique_customers=("customer_id", "nunique"),
            gross_units=("quantity", "sum"),
            net_units=("net_quantity", "sum"),
            gross_revenue_gbp=("line_total", "sum"),
            net_revenue_gbp=("net_line_total", "sum"),
        )
        .sort_values("transactions", ascending=False)
        .reset_index(drop=True)
    )
    country_dist["tx_share_pct"] = (country_dist["transactions"] / total_rows * 100).round(2)
    country_dist["net_rev_share_pct"] = (
        country_dist["net_revenue_gbp"] / country_dist["net_revenue_gbp"].sum() * 100
    ).round(2)

    # Product SKU Pareto concentration (Top 20% SKUs share of net revenue & units)
    sku_dist = (
        df.groupby(["stock_code", "description"], as_index=False)
        .agg(
            transactions=("invoice_no", "count"),
            gross_units=("quantity", "sum"),
            net_units=("net_quantity", "sum"),
            net_revenue_gbp=("net_line_total", "sum"),
            avg_unit_price=("unit_price", "mean"),
        )
        .sort_values("net_revenue_gbp", ascending=False)
        .reset_index(drop=True)
    )
    top_20_pct_n = max(1, int(np.ceil(0.20 * len(sku_dist))))
    pareto_rev_share = round(
        float(
            sku_dist.head(top_20_pct_n)["net_revenue_gbp"].sum()
            / sku_dist["net_revenue_gbp"].sum()
            * 100
        ),
        2,
    )

    return {
        "overview_table": pd.DataFrame(cat_overview),
        "country_distribution": country_dist,
        "sku_distribution": sku_dist,
        "pareto_top_20pct_skus_revenue_share_pct": pareto_rev_share,
    }


def compute_entity_and_volume_kpis(
    clean_df: pd.DataFrame,
    cust_df: pd.DataFrame,
) -> dict[str, Any]:
    """
    Calculate core Sprint 03 entity counts, volume totals, and multi-granularity averages:
      - Unique customers, products, and invoices
      - Total transaction records (line items)
      - Total purchased quantities (gross & net)
      - Average quantity per transaction (line-item level AND invoice/basket level)
      - Average unit price (unweighted line-item, volume-weighted ASP, and catalog SKU mean)
    """
    invoice_agg = clean_df.groupby("invoice_no", as_index=False).agg(
        line_items=("stock_code", "count"),
        basket_gross_units=("quantity", "sum"),
        basket_net_units=("net_quantity", "sum"),
        basket_gross_value=("line_total", "sum"),
        basket_net_value=("net_line_total", "sum"),
    )

    total_records = int(len(clean_df))
    cust_records = int(len(cust_df))
    guest_records = total_records - cust_records

    gross_qty_total = int(clean_df["quantity"].sum())
    net_qty_total = int(clean_df["net_quantity"].sum())
    gross_rev_total = float(clean_df["line_total"].sum())
    net_rev_total = float(clean_df["net_line_total"].sum())

    return {
        "unique_entities": {
            "unique_identified_customers": int(cust_df["customer_id"].nunique()),
            "unique_products_stock_code": int(clean_df["stock_code"].nunique()),
            "unique_descriptions": int(clean_df["description"].nunique()),
            "unique_invoices_all": int(clean_df["invoice_no"].nunique()),
            "unique_invoices_identified_customers": int(cust_df["invoice_no"].nunique()),
            "unique_invoices_guest": int(
                clean_df.loc[clean_df["customer_id"].isna(), "invoice_no"].nunique()
            ),
            "unique_countries": int(clean_df["country"].nunique()),
        },
        "transaction_records": {
            "total_clean_records": total_records,
            "identified_customer_records": cust_records,
            "identified_customer_share_pct": round(cust_records / total_records * 100, 2),
            "guest_checkout_records": guest_records,
            "guest_checkout_share_pct": round(guest_records / total_records * 100, 2),
        },
        "purchased_quantities": {
            "total_gross_units_purchased": gross_qty_total,
            "total_net_units_purchased": net_qty_total,
            "cancelled_units_offset": gross_qty_total - net_qty_total,
            "identified_customer_gross_units": int(cust_df["quantity"].sum()),
            "identified_customer_net_units": int(cust_df["net_quantity"].sum()),
        },
        "average_quantity_per_transaction": {
            "mean_qty_per_line_item_gross": round(float(clean_df["quantity"].mean()), 4),
            "median_qty_per_line_item_gross": round(float(clean_df["quantity"].median()), 4),
            "mean_qty_per_line_item_net": round(float(clean_df["net_quantity"].mean()), 4),
            "mean_qty_per_invoice_basket_gross": round(
                float(invoice_agg["basket_gross_units"].mean()), 4
            ),
            "median_qty_per_invoice_basket_gross": round(
                float(invoice_agg["basket_gross_units"].median()), 4
            ),
            "mean_qty_per_invoice_basket_net": round(
                float(invoice_agg["basket_net_units"].mean()), 4
            ),
        },
        "average_unit_price_gbp": {
            "unweighted_mean_line_unit_price": round(float(clean_df["unit_price"].mean()), 4),
            "median_line_unit_price": round(float(clean_df["unit_price"].median()), 4),
            "volume_weighted_avg_selling_price": round(gross_rev_total / gross_qty_total, 4),
            "catalog_sku_mean_price": round(
                float(clean_df.groupby("stock_code")["unit_price"].mean().mean()), 4
            ),
        },
        "invoice_basket_summary": invoice_agg,
    }


def compute_transaction_frequency(
    clean_df: pd.DataFrame,
    cust_df: pd.DataFrame,
) -> dict[str, Any]:
    """
    Analyze transaction frequency across three operational dimensions:
      1. Temporal velocity (daily & monthly invoice/line-item cadence)
      2. Customer purchase frequency & inter-purchase interval (days)
      3. Basket depth (line items per invoice)
    """
    work = clean_df.copy()
    work["tx_date"] = work["invoice_date"].dt.date
    work["year_month"] = work["invoice_date"].dt.to_period("M").astype(str)
    work["day_of_week"] = work["invoice_date"].dt.day_name()
    work["hour_of_day"] = work["invoice_date"].dt.hour

    # 1. Daily & Monthly temporal frequency
    daily_freq = work.groupby("tx_date", as_index=False).agg(
        daily_line_items=("invoice_no", "count"),
        daily_invoices=("invoice_no", "nunique"),
        daily_net_revenue=("net_line_total", "sum"),
    )
    monthly_freq = work.groupby("year_month", as_index=False).agg(
        monthly_line_items=("invoice_no", "count"),
        monthly_invoices=("invoice_no", "nunique"),
        monthly_active_customers=("customer_id", "nunique"),
        monthly_net_units=("net_quantity", "sum"),
        monthly_net_revenue=("net_line_total", "sum"),
    )

    dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    dow_freq = (
        work.groupby("day_of_week", as_index=False)
        .agg(
            line_items=("invoice_no", "count"),
            unique_invoices=("invoice_no", "nunique"),
            net_revenue=("net_line_total", "sum"),
        )
        .set_index("day_of_week")
        .reindex(dow_order)
        .dropna(how="all")
        .reset_index()
    )

    hourly_freq = work.groupby("hour_of_day", as_index=False).agg(
        line_items=("invoice_no", "count"),
        unique_invoices=("invoice_no", "nunique"),
        net_revenue=("net_line_total", "sum"),
    )

    # 2. Customer purchase frequency & inter-purchase time
    cust_orders = (
        cust_df.groupby("customer_id", as_index=False)
        .agg(
            order_count=("invoice_no", "nunique"),
            line_item_count=("invoice_no", "count"),
            first_purchase=("invoice_date", "min"),
            last_purchase=("invoice_date", "max"),
            total_net_spend=("net_line_total", "sum"),
        )
    )
    cust_orders["tenure_days"] = (
        cust_orders["last_purchase"] - cust_orders["first_purchase"]
    ).dt.total_seconds() / 86400.0
    repeat_customers = cust_orders[cust_orders["order_count"] > 1].copy()
    repeat_customers["avg_interpurchase_days"] = repeat_customers["tenure_days"] / (
        repeat_customers["order_count"] - 1
    )

    one_time_count = int((cust_orders["order_count"] == 1).sum())
    total_cust = int(len(cust_orders))

    # 3. Basket depth (line items per invoice)
    basket_lines = work.groupby("invoice_no")["stock_code"].count()

    return {
        "temporal_summary": {
            "active_trading_days": int(len(daily_freq)),
            "mean_invoices_per_day": round(float(daily_freq["daily_invoices"].mean()), 2),
            "median_invoices_per_day": round(float(daily_freq["daily_invoices"].median()), 2),
            "max_invoices_per_day": int(daily_freq["daily_invoices"].max()),
            "mean_line_items_per_day": round(float(daily_freq["daily_line_items"].mean()), 2),
            "peak_month": str(
                monthly_freq.loc[monthly_freq["monthly_invoices"].idxmax(), "year_month"]
            ),
            "peak_month_invoices": int(monthly_freq["monthly_invoices"].max()),
        },
        "customer_frequency_summary": {
            "total_identified_customers": total_cust,
            "one_time_buyers": one_time_count,
            "one_time_buyer_pct": round(one_time_count / total_cust * 100, 2),
            "repeat_buyers": total_cust - one_time_count,
            "repeat_buyer_pct": round((total_cust - one_time_count) / total_cust * 100, 2),
            "mean_orders_per_customer": round(float(cust_orders["order_count"].mean()), 2),
            "median_orders_per_customer": round(float(cust_orders["order_count"].median()), 2),
            "q3_orders_per_customer": round(float(cust_orders["order_count"].quantile(0.75)), 2),
            "max_orders_single_customer": int(cust_orders["order_count"].max()),
            "mean_interpurchase_days_repeat_buyers": round(
                float(repeat_customers["avg_interpurchase_days"].mean()), 2
            ),
            "median_interpurchase_days_repeat_buyers": round(
                float(repeat_customers["avg_interpurchase_days"].median()), 2
            ),
        },
        "basket_depth_summary": {
            "mean_line_items_per_invoice": round(float(basket_lines.mean()), 2),
            "median_line_items_per_invoice": round(float(basket_lines.median()), 2),
            "q1_line_items_per_invoice": round(float(basket_lines.quantile(0.25)), 2),
            "q3_line_items_per_invoice": round(float(basket_lines.quantile(0.75)), 2),
            "max_line_items_single_invoice": int(basket_lines.max()),
        },
        "monthly_freq_df": monthly_freq,
        "dow_freq_df": dow_freq,
        "hourly_freq_df": hourly_freq,
        "customer_orders_df": cust_orders,
    }


def plot_numerical_histograms(
    clean_df: pd.DataFrame,
    invoice_agg: pd.DataFrame,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """
    Generate 4x2 grid of histograms comparing raw (clipped at P98 for readability)
    and log10-transformed distributions with Mean, Median, Q1, and Q3 reference lines.
    """
    sns.set_theme(style="whitegrid", context="notebook")
    specs = [
        ("Line-Item Quantity (Units)", clean_df["quantity"], "#2563EB"),
        ("Unit Price (£)", clean_df["unit_price"], "#0D9488"),
        ("Line-Item Net Revenue (£)", clean_df["net_line_total"][clean_df["net_line_total"] > 0], "#7C3AED"),
        ("Invoice Basket Net Revenue (£)", invoice_agg["basket_net_value"][invoice_agg["basket_net_value"] > 0], "#D97706"),
    ]

    fig, axes = plt.subplots(4, 2, figsize=(15, 18))
    fig.suptitle(
        "Sprint 03 — Numerical Feature Distributions: Raw (<= P98 Zoom) vs. Log10 Scale",
        fontsize=15,
        fontweight="bold",
        y=0.995,
    )

    for row_idx, (label, series, color) in enumerate(specs):
        s = series.dropna().astype("float64")
        p98 = float(s.quantile(0.98))
        q1, med, q3 = float(s.quantile(0.25)), float(s.median()), float(s.quantile(0.75))
        mean_val = float(s.mean())

        # Left column: Raw scale zoomed to P98 so extreme tail doesn't flatten bars
        ax_raw = axes[row_idx, 0]
        s_zoom = s[s <= p98]
        ax_raw.hist(s_zoom, bins=45, color=color, alpha=0.80, edgecolor="white")
        ax_raw.axvline(med, color="#DC2626", linestyle="-", linewidth=1.8, label=f"Median: {med:,.2f}")
        if mean_val <= p98:
            ax_raw.axvline(mean_val, color="#111827", linestyle="--", linewidth=1.6, label=f"Mean: {mean_val:,.2f}")
        ax_raw.axvspan(q1, q3, color="#FACC15", alpha=0.18, label=f"IQR: [{q1:,.2f}, {q3:,.2f}]")
        ax_raw.set_title(f"{label} — Raw Scale (<= 98th Pct: {p98:,.2f})", fontweight="bold")
        ax_raw.set_xlabel(label)
        ax_raw.set_ylabel("Frequency")
        ax_raw.legend(loc="upper right", fontsize=8.5)

        # Right column: Log10 scale across 100% of observations
        ax_log = axes[row_idx, 1]
        log_s = np.log10(s[s > 0])
        ax_log.hist(log_s, bins=45, color=color, alpha=0.80, edgecolor="white")
        ax_log.axvline(np.log10(med), color="#DC2626", linestyle="-", linewidth=1.8, label=f"Log10 Median ({med:,.2f})")
        ax_log.axvline(np.log10(mean_val), color="#111827", linestyle="--", linewidth=1.6, label=f"Log10 Mean ({mean_val:,.2f})")
        ax_log.set_title(f"{label} — Log10 Scale (All N={len(s):,}, Skew={s.skew():.2f})", fontweight="bold")
        ax_log.set_xlabel(f"log10({label})")
        ax_log.set_ylabel("Frequency")
        ax_log.legend(loc="upper right", fontsize=8.5)

    plt.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_numerical_boxplots(
    clean_df: pd.DataFrame,
    invoice_agg: pd.DataFrame,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """
    Generate horizontal boxplots comparing IQR boxes, whiskers, and extreme upper-tail outliers
    on both zoomed raw scale and log10 scale.
    """
    sns.set_theme(style="whitegrid", context="notebook")
    items = [
        ("Line Quantity", clean_df["quantity"]),
        ("Unit Price (£)", clean_df["unit_price"]),
        ("Net Line Total (£)", clean_df["net_line_total"][clean_df["net_line_total"] > 0]),
        ("Basket Units", invoice_agg["basket_net_units"][invoice_agg["basket_net_units"] > 0]),
        ("Basket Value (£)", invoice_agg["basket_net_value"][invoice_agg["basket_net_value"] > 0]),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    fig.suptitle(
        "Sprint 03 — Boxplot Quartile (Q1, Q2, Q3), IQR & Outlier Structure",
        fontsize=14,
        fontweight="bold",
    )

    raw_arrays = [s.dropna().to_numpy(dtype="float64") for _, s in items]
    labels = [name for name, _ in items]

    bp1 = axes[0].boxplot(
        raw_arrays,
        orientation="horizontal",
        tick_labels=labels,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#DC2626", "linewidth": 2},
    )
    palette = ["#3B82F6", "#14B8A6", "#8B5CF6", "#F59E0B", "#EC4899"]
    for patch, col in zip(bp1["boxes"], palette):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    axes[0].set_title("IQR & Tukey Whiskers (Fliers Hidden for Box Clarity)", fontweight="bold")
    axes[0].set_xlabel("Raw Value (Units / GBP)")

    log_arrays = [np.log10(s[s > 0].dropna().to_numpy(dtype="float64")) for _, s in items]
    bp2 = axes[1].boxplot(
        log_arrays,
        orientation="horizontal",
        tick_labels=labels,
        patch_artist=True,
        showfliers=True,
        flierprops={"marker": "o", "markersize": 2.5, "alpha": 0.25, "markeredgecolor": "#4B5563"},
        medianprops={"color": "#DC2626", "linewidth": 2},
    )
    for patch, col in zip(bp2["boxes"], palette):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    axes[1].set_title("Full Distribution on Log10 Scale (With Extreme Tail Outliers)", fontweight="bold")
    axes[1].set_xlabel("log10(Value)")

    plt.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_categorical_barcharts(
    cat_summary: dict[str, Any],
    freq_summary: dict[str, Any],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """
    Generate 2x2 grid of categorical & frequency bar charts:
      1. Top 12 Countries by Transaction Count
      2. Top 12 Products (Description) by Net Revenue (£)
      3. Monthly Transaction & Invoice Volume (2009-12 to 2011-12)
      4. Transaction Frequency by Day of Week
    """
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(
        "Sprint 03 — Categorical Distributions & Temporal Transaction Frequency",
        fontsize=15,
        fontweight="bold",
        y=0.995,
    )

    # 1. Top 12 Countries (proportional label offset prevents canvas explosion on small fixtures)
    top_countries = cat_summary["country_distribution"].head(12).reset_index(drop=True)
    max_tx = max(float(top_countries["transactions"].max()), 1.0)
    sns.barplot(
        data=top_countries,
        x="transactions",
        y="country",
        hue="country",
        palette="Blues_r",
        legend=False,
        ax=axes[0, 0],
    )
    axes[0, 0].set_title("Top 12 Countries by Clean Transaction Count", fontweight="bold")
    axes[0, 0].set_xlabel("Transaction Line Items")
    axes[0, 0].set_ylabel("Country")
    axes[0, 0].xaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    for idx, row in top_countries.iterrows():
        axes[0, 0].text(
            row["transactions"] + max_tx * 0.015,
            idx,
            f"{row['transactions']:,.0f} ({row['tx_share_pct']:.1f}%)",
            va="center",
            fontsize=8.5,
        )
    axes[0, 0].set_xlim(0, max_tx * 1.26)

    # 2. Top 12 Products by Net Revenue
    top_skus = cat_summary["sku_distribution"].head(12).reset_index(drop=True)
    top_skus["short_desc"] = top_skus["description"].str.slice(0, 30)
    max_rev = max(float(top_skus["net_revenue_gbp"].max()), 1.0)
    sns.barplot(
        data=top_skus,
        x="net_revenue_gbp",
        y="short_desc",
        hue="short_desc",
        palette="crest_r",
        legend=False,
        ax=axes[0, 1],
    )
    axes[0, 1].set_title("Top 12 Products by Net Realized Revenue (£)", fontweight="bold")
    axes[0, 1].set_xlabel("Net Revenue (£)")
    axes[0, 1].set_ylabel("Product Description")
    axes[0, 1].xaxis.set_major_formatter(mticker.StrMethodFormatter("£{x:,.0f}"))
    for idx, row in top_skus.iterrows():
        axes[0, 1].text(
            row["net_revenue_gbp"] + max_rev * 0.015,
            idx,
            f"£{row['net_revenue_gbp']:,.0f}",
            va="center",
            fontsize=8.5,
        )
    axes[0, 1].set_xlim(0, max_rev * 1.20)

    # 3. Monthly Transaction Frequency
    monthly_df = freq_summary["monthly_freq_df"]
    axes[1, 0].bar(
        monthly_df["year_month"],
        monthly_df["monthly_invoices"],
        color="#6366F1",
        alpha=0.88,
    )
    axes[1, 0].set_title("Monthly Unique Invoices (Seasonality & Q4 Peaks)", fontweight="bold")
    axes[1, 0].set_xlabel("Year-Month")
    axes[1, 0].set_ylabel("Unique Invoices")
    axes[1, 0].tick_params(axis="x", rotation=60)
    axes[1, 0].yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))

    # 4. Day of Week Transaction Frequency
    dow_df = freq_summary["dow_freq_df"].reset_index(drop=True)
    max_dow = max(float(dow_df["unique_invoices"].max()), 1.0)
    sns.barplot(
        data=dow_df,
        x="day_of_week",
        y="unique_invoices",
        hue="day_of_week",
        palette="viridis",
        legend=False,
        ax=axes[1, 1],
    )
    axes[1, 1].set_title("Unique Invoices by Day of Week (Thursday Peak, Minimal Saturday Trading)", fontweight="bold")
    axes[1, 1].set_xlabel("Day of Week")
    axes[1, 1].set_ylabel("Unique Invoices")
    axes[1, 1].yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    for idx, row in dow_df.iterrows():
        axes[1, 1].text(
            idx,
            row["unique_invoices"] + max_dow * 0.015,
            f"{int(row['unique_invoices']):,}",
            ha="center",
            fontsize=9,
        )
    axes[1, 1].set_ylim(0, max_dow * 1.14)

    plt.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig

def generate_statistical_observations(
    num_summary: pd.DataFrame,
    cat_summary: dict[str, Any],
    kpis: dict[str, Any],
    freq_summary: dict[str, Any],
) -> list[str]:
    """Generate deterministic, data-backed statistical observations for Sprint 03 documentation."""
    q_row = num_summary.loc[num_summary["feature"] == "quantity"].iloc[0]
    nq_row = num_summary.loc[num_summary["feature"] == "net_quantity"].iloc[0]
    p_row = num_summary.loc[num_summary["feature"] == "unit_price"].iloc[0]
    lt_row = num_summary.loc[num_summary["feature"] == "net_line_total"].iloc[0]

    uk_row = cat_summary["country_distribution"].iloc[0]
    top_sku = cat_summary["sku_distribution"].iloc[0]
    cust_f = freq_summary["customer_frequency_summary"]
    temp_f = freq_summary["temporal_summary"]
    bask_f = freq_summary["basket_depth_summary"]
    avg_q = kpis["average_quantity_per_transaction"]
    avg_p = kpis["average_unit_price_gbp"]

    return [
        (
            f"1. Extreme Right-Skewness Across All Numerical Features: Every numerical feature exceeds the "
            f"|skewness| >= 1.0 threshold — gross quantity (skew={q_row['skewness']:.2f}, kurtosis={q_row['excess_kurtosis']:.2f}), "
            f"unit_price (skew={p_row['skewness']:.2f}), and net_line_total (skew={lt_row['skewness']:.2f}). "
            f"Applying log1p() reduces quantity skewness from {q_row['skewness']:.2f} to {q_row['log1p_skewness']:.2f} "
            f"and unit_price skewness from {p_row['skewness']:.2f} to {p_row['log1p_skewness']:.2f}, confirming that "
            f"log-transformation is mandatory before distance-based clustering (K-Means) or parametric regression."
        ),
        (
            f"2. Impact of Order-to-Cancellation Reconciliation on Tail Stability: Gross quantity exhibits extreme "
            f"kurtosis ({q_row['excess_kurtosis']:,.2f}, max={int(q_row['max']):,}) driven by bulk orders later cancelled "
            f"(such as 80,995 units). On reconciled net_quantity, kurtosis drops to {nq_row['excess_kurtosis']:,.2f} "
            f"(max={int(nq_row['max']):,}), preventing cancelled mega-orders from distorting demand and CLV models."
        ),
        (
            f"3. Multi-Granularity Basket & Pricing Structure: While median line-item quantity is {q_row['median']:.0f} unit "
            f"(IQR={q_row['iqr']:.0f}, mode={q_row['mode']:.0f} at {q_row['mode_pct']:.1f}% of rows), the average invoice "
            f"contains {bask_f['mean_line_items_per_invoice']:.1f} line items (median={bask_f['median_line_items_per_invoice']:.0f}) "
            f"and {avg_q['mean_qty_per_invoice_basket_net']:.1f} net units (median={avg_q['median_qty_per_invoice_basket_gross']:.0f}). "
            f"Unweighted line-item unit price averages £{avg_p['unweighted_mean_line_unit_price']:.2f} (median £{avg_p['median_line_unit_price']:.2f}), "
            f"whereas volume-weighted ASP is £{avg_p['volume_weighted_avg_selling_price']:.2f}, confirming higher unit volumes concentrate in lower-priced items."
        ),
        (
            f"4. Geographic & SKU Pareto Concentration: {uk_row['country']} accounts for {uk_row['tx_share_pct']:.2f}% "
            f"of transactions ({uk_row['net_rev_share_pct']:.2f}% of net revenue) across {kpis['unique_entities']['unique_countries']} countries. "
            f"Across {kpis['unique_entities']['unique_products_stock_code']:,} unique SKUs, the top 20% generate "
            f"{cat_summary['pareto_top_20pct_skus_revenue_share_pct']:.2f}% of net revenue, led by "
            f"'{top_sku['description']}' (£{top_sku['net_revenue_gbp']:,.2f})."
        ),
        (
            f"5. Customer Retention & Temporal Cadence: Among {cust_f['total_identified_customers']:,} identified customers "
            f"({kpis['transaction_records']['identified_customer_share_pct']:.2f}% of clean rows), "
            f"{cust_f['repeat_buyer_pct']:.2f}% ({cust_f['repeat_buyers']:,}) are repeat buyers placing a mean of "
            f"{cust_f['mean_orders_per_customer']:.2f} orders (median={cust_f['median_orders_per_customer']:.0f}) with a median "
            f"inter-purchase interval of {cust_f['median_interpurchase_days_repeat_buyers']:.1f} days. Trading averages "
            f"{temp_f['mean_invoices_per_day']:.1f} invoices/day across {temp_f['active_trading_days']} active days, peaking in "
            f"{temp_f['peak_month']} ({temp_f['peak_month_invoices']:,} invoices), with zero Saturday dispatch activity."
        ),
    ]


def render_markdown_report(
    num_summary: pd.DataFrame,
    cat_summary: dict[str, Any],
    kpis: dict[str, Any],
    freq_summary: dict[str, Any],
    observations: list[str],
) -> str:
    """Render complete Markdown summary report for Sprint 03 Part 1."""
    ent = kpis["unique_entities"]
    rec = kpis["transaction_records"]
    qty = kpis["purchased_quantities"]
    avg_q = kpis["average_quantity_per_transaction"]
    avg_p = kpis["average_unit_price_gbp"]
    temp = freq_summary["temporal_summary"]
    cust = freq_summary["customer_frequency_summary"]
    bask = freq_summary["basket_depth_summary"]

    lines = [
        "# Sprint 03 (Part 1) — Descriptive Statistics & Distribution Analysis Report",
        "",
        f"- **Generated (UTC):** `{datetime.now(timezone.utc).isoformat()}`",
        "",
        "## 1. Entity Counts, Volume & Average KPIs",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| Total Clean Transaction Records (Line Items) | {rec['total_clean_records']:,} |",
        f"| Identified-Customer Records / Guest Records | {rec['identified_customer_records']:,} ({rec['identified_customer_share_pct']:.2f}%) / {rec['guest_checkout_records']:,} ({rec['guest_checkout_share_pct']:.2f}%) |",
        f"| Unique Identified Customers | {ent['unique_identified_customers']:,} |",
        f"| Unique Products (`stock_code`) | {ent['unique_products_stock_code']:,} |",
        f"| Unique Invoices (All / Customer-Linked / Guest) | {ent['unique_invoices_all']:,} / {ent['unique_invoices_identified_customers']:,} / {ent['unique_invoices_guest']:,} |",
        f"| Total Purchased Quantities (Gross / Net Reconciled) | {qty['total_gross_units_purchased']:,} / {qty['total_net_units_purchased']:,} |",
        f"| Avg Quantity per Line Item (Gross Mean / Median) | {avg_q['mean_qty_per_line_item_gross']:.2f} / {avg_q['median_qty_per_line_item_gross']:.2f} |",
        f"| Avg Quantity per Invoice Basket (Net Mean / Gross Median) | {avg_q['mean_qty_per_invoice_basket_net']:.2f} / {avg_q['median_qty_per_invoice_basket_gross']:.2f} |",
        f"| Avg Unit Price (Unweighted Mean / Median / Volume-Weighted ASP) | £{avg_p['unweighted_mean_line_unit_price']:.2f} / £{avg_p['median_line_unit_price']:.2f} / £{avg_p['volume_weighted_avg_selling_price']:.2f} |",
        "",
        "## 2. Numerical Feature Descriptive Statistics & Skewness Diagnostics",
        "",
        "| Feature | Mean | Median | Mode | Std Dev | Variance | Min | Q1 | Q3 | Max | IQR | Skewness | Kurtosis | Log1p Skew | Classification |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for _, r in num_summary.iterrows():
        lines.append(
            f"| `{r['feature']}` | {r['mean']:,.2f} | {r['median']:,.2f} | {r['mode']:,.2f} | "
            f"{r['std']:,.2f} | {r['variance']:,.2f} | {r['min']:,.2f} | {r['q1']:,.2f} | "
            f"{r['q3']:,.2f} | {r['max']:,.2f} | {r['iqr']:,.2f} | {r['skewness']:.2f} | "
            f"{r['excess_kurtosis']:.2f} | {r['log1p_skewness']:.2f} | {r['skew_classification']} |"
        )

    lines.extend(
        [
            "",
            "## 3. Categorical Cardinality & Modal Dominance",
            "",
            "| Feature | Non-Null | Missing (%) | Unique | Mode | Mode Share (%) | Top-5 Share (%) |",
            "| :--- | ---: | ---: | ---: | :--- | ---: | ---: |",
        ]
    )
    for _, r in cat_summary["overview_table"].iterrows():
        lines.append(
            f"| `{r['feature']}` | {r['non_null_count']:,} | {r['missing_pct']:.2f}% | "
            f"{r['unique_count']:,} | `{r['mode_value']}` | {r['mode_share_pct']:.2f}% | {r['top_5_share_pct']:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## 4. Transaction Frequency Summary",
            "",
            "| Frequency Dimension | Metric | Value |",
            "| :--- | :--- | ---: |",
            f"| Temporal Cadence | Mean / Median Invoices per Active Day | {temp['mean_invoices_per_day']:.2f} / {temp['median_invoices_per_day']:.2f} |",
            f"| Temporal Cadence | Peak Trading Month | `{temp['peak_month']}` ({temp['peak_month_invoices']:,} invoices) |",
            f"| Customer Retention | Repeat Buyers vs. One-Time Buyers | {cust['repeat_buyer_pct']:.2f}% ({cust['repeat_buyers']:,}) vs. {cust['one_time_buyer_pct']:.2f}% ({cust['one_time_buyers']:,}) |",
            f"| Customer Frequency | Mean / Median Orders per Customer | {cust['mean_orders_per_customer']:.2f} / {cust['median_orders_per_customer']:.2f} |",
            f"| Inter-Purchase Time | Mean / Median Days Between Orders (Repeat) | {cust['mean_interpurchase_days_repeat_buyers']:.1f} / {cust['median_interpurchase_days_repeat_buyers']:.1f} days |",
            f"| Basket Depth | Mean / Median Line Items per Invoice | {bask['mean_line_items_per_invoice']:.2f} / {bask['median_line_items_per_invoice']:.2f} |",
            "",
            "## 5. Documented Statistical Observations",
            "",
        ]
    )
    for obs in observations:
        lines.append(f"- {obs}")
    lines.append("")
    return "\n".join(lines)


def run_descriptive_stats_pipeline(
    processed_dir: str | Path = "data/processed",
    report_dir: str | Path = "reports",
    close_figures: bool = True,
) -> dict[str, Path]:
    """Execute full Sprint 03 Part 1 Descriptive Statistics pipeline and persist outputs."""
    rep_dir = Path(report_dir)
    fig_dir = rep_dir / "figures" / "sprint03"
    fig_dir.mkdir(parents=True, exist_ok=True)

    clean_df, cust_df = load_cleaned_datasets(processed_dir)
    num_summary = compute_numerical_summary(clean_df)
    cat_summary = compute_categorical_summary(clean_df)
    kpis = compute_entity_and_volume_kpis(clean_df, cust_df)
    freq_summary = compute_transaction_frequency(clean_df, cust_df)
    observations = generate_statistical_observations(num_summary, cat_summary, kpis, freq_summary)

    paths = {
        "histograms": fig_dir / "histograms_numerical.png",
        "boxplots": fig_dir / "boxplots_numerical.png",
        "barcharts": fig_dir / "barcharts_categorical.png",
        "report_json": rep_dir / "sprint03_descriptive_stats.json",
        "report_md": rep_dir / "sprint03_descriptive_stats.md",
    }

    fig_hist = plot_numerical_histograms(clean_df, kpis["invoice_basket_summary"], paths["histograms"])
    fig_box = plot_numerical_boxplots(clean_df, kpis["invoice_basket_summary"], paths["boxplots"])
    fig_bar = plot_categorical_barcharts(cat_summary, freq_summary, paths["barcharts"])

    if close_figures:
        plt.close(fig_hist)
        plt.close(fig_box)
        plt.close(fig_bar)

    json_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "entity_and_volume_kpis": {k: v for k, v in kpis.items() if k != "invoice_basket_summary"},
        "numerical_summary": num_summary.to_dict(orient="records"),
        "categorical_overview": cat_summary["overview_table"].to_dict(orient="records"),
        "top_15_countries": cat_summary["country_distribution"].head(15).to_dict(orient="records"),
        "top_15_skus_by_net_revenue": cat_summary["sku_distribution"].head(15).to_dict(orient="records"),
        "pareto_top_20pct_skus_revenue_share_pct": cat_summary["pareto_top_20pct_skus_revenue_share_pct"],
        "transaction_frequency": {
            "temporal_summary": freq_summary["temporal_summary"],
            "customer_frequency_summary": freq_summary["customer_frequency_summary"],
            "basket_depth_summary": freq_summary["basket_depth_summary"],
        },
        "documented_observations": observations,
    }

    paths["report_json"].write_text(json.dumps(json_payload, indent=2), encoding="utf-8")
    paths["report_md"].write_text(
        render_markdown_report(num_summary, cat_summary, kpis, freq_summary, observations),
        encoding="utf-8",
    )

    logger.info("Sprint 03 Part 1 Descriptive Statistics complete. Artifacts written to %s", rep_dir)
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Sprint 03 Part 1 Descriptive Statistics.")
    parser.add_argument("--processed-dir", type=str, default="data/processed")
    parser.add_argument("--report-dir", type=str, default="reports")
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()
    run_descriptive_stats_pipeline(processed_dir=args.processed_dir, report_dir=args.report_dir)
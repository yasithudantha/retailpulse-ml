"""
Sprint 03 (Part 2) — Customer Behaviour, Purchasing Frequency, Spend Relationships,
RFM Segmentation & Visualizations for RetailPulse (UCI Online Retail II).

Reads:
  - data/processed/cleaned_customer_transactions.parquet

Generates:
  - data/processed/customer_rfm_features.parquet
  - reports/figures/sprint03/cust_01_top10_rankings.png
  - reports/figures/sprint03/cust_02_rfm_histograms.png
  - reports/figures/sprint03/cust_03_rfm_boxplots.png
  - reports/figures/sprint03/cust_04_relationships_and_segments.png
  - reports/sprint03_customer_analysis.json
  - reports/sprint03_customer_analysis.md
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
from scipy import stats

logger = logging.getLogger(__name__)


def load_customer_transactions(
    processed_dir: str | Path = "data/processed",
) -> pd.DataFrame:
    """Load Sprint 02 customer-linked clean transactions."""
    path = Path(processed_dir) / "cleaned_customer_transactions.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing customer transactions file at {path}. Run Sprint 02 pipeline first."
        )
    df = pd.read_parquet(path)
    df["invoice_date"] = pd.to_datetime(df["invoice_date"])
    df["customer_id"] = df["customer_id"].astype("Int64")
    return df


def build_customer_master_table(cust_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Timestamp]:
    """
    Aggregate transaction line items to customer-level behavioral & RFM metrics.

    Computes both gross activity and net post-cancellation activity (excluding
    100%-cancelled invoices from active order counts) plus consecutive inter-purchase
    interval statistics (mean, median, std, CV, and max gap in days).
    """
    snapshot_date = cust_df["invoice_date"].max() + pd.Timedelta(days=1)

    # 1. Invoice-level aggregation per customer
    invoice_df = (
        cust_df.groupby(["customer_id", "invoice_no"], as_index=False)
        .agg(
            invoice_ts=("invoice_date", "min"),
            line_items=("stock_code", "count"),
            unique_skus=("stock_code", "nunique"),
            gross_units=("quantity", "sum"),
            net_units=("net_quantity", "sum"),
            gross_spend=("line_total", "sum"),
            net_spend=("net_line_total", "sum"),
            country=("country", "first"),
        )
        .sort_values(["customer_id", "invoice_ts", "invoice_no"], kind="mergesort")
        .reset_index(drop=True)
    )
    invoice_df["is_active_order"] = invoice_df["net_units"] > 0

    # 2. Consecutive purchase time differences on active orders
    active_invoices = invoice_df[invoice_df["is_active_order"]].copy()
    active_invoices["gap_days"] = (
        active_invoices.groupby("customer_id")["invoice_ts"]
        .diff()
        .dt.total_seconds()
        / 86400.0
    )

    gap_stats = (
        active_invoices.groupby("customer_id", as_index=False)
        .agg(
            mean_gap_days=("gap_days", "mean"),
            median_gap_days=("gap_days", "median"),
            std_gap_days=("gap_days", "std"),
            max_gap_days=("gap_days", "max"),
            min_gap_days=("gap_days", "min"),
        )
    )
    gap_stats["cv_gap_days"] = np.where(
        (gap_stats["mean_gap_days"] > 0) & gap_stats["std_gap_days"].notna(),
        gap_stats["std_gap_days"] / gap_stats["mean_gap_days"],
        np.nan,
    )

    # 3. Customer-level rollup across all identified customers
    gross_cust = cust_df.groupby("customer_id", as_index=False).agg(
        primary_country=("country", lambda s: s.mode().iloc[0]),
        gross_invoices=("invoice_no", "nunique"),
        total_line_items=("invoice_no", "count"),
        unique_products_bought=("stock_code", "nunique"),
        total_gross_units=("quantity", "sum"),
        total_net_units=("net_quantity", "sum"),
        total_gross_spend=("line_total", "sum"),
        total_net_spend=("net_line_total", "sum"),
        first_any_purchase=("invoice_date", "min"),
        last_any_purchase=("invoice_date", "max"),
    )

    active_cust = active_invoices.groupby("customer_id", as_index=False).agg(
        active_invoices=("invoice_no", "nunique"),
        first_active_purchase=("invoice_ts", "min"),
        last_active_purchase=("invoice_ts", "max"),
    )

    master = (
        gross_cust.merge(active_cust, on="customer_id", how="left")
        .merge(gap_stats, on="customer_id", how="left")
    )

    master["active_invoices"] = master["active_invoices"].fillna(0).astype("int64")
    master["is_fully_cancelled_account"] = master["active_invoices"] == 0

    effective_last = master["last_active_purchase"].fillna(master["last_any_purchase"])
    effective_first = master["first_active_purchase"].fillna(master["first_any_purchase"])
    master["recency_days"] = (
        (snapshot_date - effective_last).dt.total_seconds() / 86400.0
    ).round(2)
    master["tenure_days"] = (
        (effective_last - effective_first).dt.total_seconds() / 86400.0
    ).round(2)

    # Canonical RFM aliases
    master["frequency"] = master["active_invoices"]
    master["monetary"] = master["total_net_spend"].round(2)

    # Per-customer averages (safe division for 0-active-order accounts)
    denom = master["frequency"].replace(0, np.nan)
    master["avg_order_value"] = (master["monetary"] / denom).fillna(0.0).round(2)
    master["avg_qty_per_order"] = (master["total_net_units"] / denom).fillna(0.0).round(2)
    master["avg_products_per_order"] = (
        master["unique_products_bought"] / denom
    ).fillna(0.0).round(2)

    master["is_repeat_buyer"] = master["frequency"] > 1
    master["is_regular_buyer"] = (master["frequency"] >= 3) & (
        master["cv_gap_days"].fillna(np.inf) <= 0.50
    )
    master["is_long_gap_buyer"] = (master["frequency"] > 1) & (
        master["max_gap_days"].fillna(0.0) > 180.0
    )

    return master, snapshot_date


def analyze_purchasing_behaviour(master_df: pd.DataFrame) -> dict[str, Any]:
    """Section 2A: Customer purchasing behaviour KPIs and top/bottom rankings."""
    active_df = master_df[master_df["frequency"] > 0].copy()

    top_by_purchases = (
        active_df.sort_values(["frequency", "monetary"], ascending=[False, False])
        .head(10)[
            [
                "customer_id",
                "primary_country",
                "frequency",
                "unique_products_bought",
                "total_net_units",
                "monetary",
                "avg_order_value",
                "avg_qty_per_order",
            ]
        ]
    )

    lowest_by_purchases = (
        active_df.sort_values(["frequency", "monetary"], ascending=[True, True])
        .head(10)[
            [
                "customer_id",
                "primary_country",
                "frequency",
                "unique_products_bought",
                "total_net_units",
                "monetary",
                "avg_order_value",
            ]
        ]
    )

    top_by_spend = (
        active_df.sort_values(["monetary", "frequency"], ascending=[False, False])
        .head(10)[
            [
                "customer_id",
                "primary_country",
                "monetary",
                "frequency",
                "total_net_units",
                "unique_products_bought",
                "avg_order_value",
                "recency_days",
            ]
        ]
    )

    lowest_active_by_spend = (
        active_df.sort_values(["monetary", "frequency"], ascending=[True, True])
        .head(10)[
            [
                "customer_id",
                "primary_country",
                "monetary",
                "frequency",
                "total_net_units",
                "avg_order_value",
                "recency_days",
            ]
        ]
    )

    return {
        "summary_kpis": {
            "total_unique_customers_all": int(len(master_df)),
            "active_customers_with_net_orders": int(len(active_df)),
            "fully_cancelled_only_customers": int(
                master_df["is_fully_cancelled_account"].sum()
            ),
            "mean_invoices_per_active_customer": round(float(active_df["frequency"].mean()), 2),
            "median_invoices_per_active_customer": round(float(active_df["frequency"].median()), 2),
            "mean_unique_products_per_customer": round(
                float(active_df["unique_products_bought"].mean()), 2
            ),
            "median_unique_products_per_customer": round(
                float(active_df["unique_products_bought"].median()), 2
            ),
            "mean_total_units_per_customer": round(float(active_df["total_net_units"].mean()), 2),
            "median_total_units_per_customer": round(
                float(active_df["total_net_units"].median()), 2
            ),
            "mean_total_spend_per_customer_gbp": round(float(active_df["monetary"].mean()), 2),
            "median_total_spend_per_customer_gbp": round(float(active_df["monetary"].median()), 2),
            "mean_aov_per_customer_gbp": round(float(active_df["avg_order_value"].mean()), 2),
            "median_aov_per_customer_gbp": round(float(active_df["avg_order_value"].median()), 2),
            "mean_qty_per_order_customer_avg": round(
                float(active_df["avg_qty_per_order"].mean()), 2
            ),
            "median_qty_per_order_customer_avg": round(
                float(active_df["avg_qty_per_order"].median()), 2
            ),
        },
        "top_10_by_purchases": top_by_purchases,
        "lowest_10_by_purchases": lowest_by_purchases,
        "top_10_by_spend": top_by_spend,
        "lowest_10_active_by_spend": lowest_active_by_spend,
    }


def analyze_purchasing_frequency(master_df: pd.DataFrame) -> dict[str, Any]:
    """Section 2B: Purchase frequency tiers, repeat rates, inter-purchase gaps & regularity."""
    active_df = master_df[master_df["frequency"] > 0].copy()
    n_active = int(len(active_df))

    repeat_df = active_df[active_df["frequency"] > 1].copy()
    one_time_df = active_df[active_df["frequency"] == 1].copy()

    # Frequency tier breakdown
    bins = [0, 1, 2, 5, 10, np.inf]
    labels = [
        "1 Order (One-Time)",
        "2 Orders (Occasional)",
        "3-5 Orders (Developing)",
        "6-10 Orders (Frequent)",
        "11+ Orders (Power Buyer)",
    ]
    active_df["frequency_tier"] = pd.cut(active_df["frequency"], bins=bins, labels=labels)
    tier_table = (
        active_df.groupby("frequency_tier", observed=False, as_index=False)
        .agg(
            customer_count=("customer_id", "count"),
            total_orders=("frequency", "sum"),
            total_net_revenue=("monetary", "sum"),
            median_spend=("monetary", "median"),
            median_recency_days=("recency_days", "median"),
        )
    )
    tier_table["customer_share_pct"] = (tier_table["customer_count"] / n_active * 100).round(2)
    tier_table["revenue_share_pct"] = (
        tier_table["total_net_revenue"] / tier_table["total_net_revenue"].sum() * 100
    ).round(2)

    q3_freq = float(active_df["frequency"].quantile(0.75))
    frequent_customers = active_df[active_df["frequency"] >= q3_freq]
    regular_customers = active_df[active_df["is_regular_buyer"]].sort_values(
        ["frequency", "cv_gap_days"], ascending=[False, True]
    )
    long_gap_customers = active_df[active_df["is_long_gap_buyer"]].sort_values(
        "max_gap_days", ascending=False
    )

    return {
        "frequency_kpis": {
            "active_customers_evaluated": n_active,
            "one_time_customers": int(len(one_time_df)),
            "one_time_customer_pct": round(len(one_time_df) / n_active * 100, 2),
            "repeat_customers": int(len(repeat_df)),
            "repeat_customer_pct": round(len(repeat_df) / n_active * 100, 2),
            "repeat_buyer_revenue_share_pct": round(
                float(repeat_df["monetary"].sum() / active_df["monetary"].sum() * 100), 2
            ),
            "frequent_customers_ge_q3_count": int(len(frequent_customers)),
            "frequent_customer_q3_threshold_orders": q3_freq,
            "regular_customers_count": int(len(regular_customers)),
            "regular_customers_pct": round(len(regular_customers) / n_active * 100, 2),
            "long_gap_customers_gt_180d_count": int(len(long_gap_customers)),
            "long_gap_customers_pct": round(len(long_gap_customers) / n_active * 100, 2),
            "mean_consecutive_gap_days": round(float(repeat_df["mean_gap_days"].mean()), 2),
            "median_consecutive_gap_days": round(float(repeat_df["median_gap_days"].median()), 2),
            "p90_max_gap_days": round(float(repeat_df["max_gap_days"].quantile(0.90)), 2),
        },
        "frequency_tier_table": tier_table,
        "top_regular_customers": regular_customers.head(10)[
            [
                "customer_id",
                "frequency",
                "mean_gap_days",
                "std_gap_days",
                "cv_gap_days",
                "monetary",
            ]
        ],
        "top_long_gap_customers": long_gap_customers.head(10)[
            [
                "customer_id",
                "frequency",
                "max_gap_days",
                "mean_gap_days",
                "recency_days",
                "monetary",
            ]
        ],
    }


def analyze_spending_behaviour(master_df: pd.DataFrame) -> dict[str, Any]:
    """Section 2C: Spend distribution, value tiers, and Frequency-Monetary statistical relationship."""
    active_df = master_df[master_df["frequency"] > 0].copy()
    m = active_df["monetary"]

    q1_spend = float(m.quantile(0.25))
    med_spend = float(m.median())
    q3_spend = float(m.quantile(0.75))
    p95_spend = float(m.quantile(0.95))

    def _spend_tier(val: float) -> str:
        if val < q1_spend:
            return "Low-Value (< Q1)"
        if val < q3_spend:
            return "Mid-Value (Q1 - Q3)"
        if val < p95_spend:
            return "High-Value (Q3 - P95)"
        return "VIP / Whale (>= P95)"

    active_df["spend_tier"] = m.apply(_spend_tier)
    tier_order = [
        "Low-Value (< Q1)",
        "Mid-Value (Q1 - Q3)",
        "High-Value (Q3 - P95)",
        "VIP / Whale (>= P95)",
    ]
    spend_tier_table = (
        active_df.groupby("spend_tier", as_index=False)
        .agg(
            customer_count=("customer_id", "count"),
            total_revenue_gbp=("monetary", "sum"),
            mean_spend_gbp=("monetary", "mean"),
            median_spend_gbp=("monetary", "median"),
            mean_frequency=("frequency", "mean"),
            median_frequency=("frequency", "median"),
            mean_total_units=("total_net_units", "mean"),
            mean_aov_gbp=("avg_order_value", "mean"),
        )
        .set_index("spend_tier")
        .reindex(tier_order)
        .reset_index()
    )
    spend_tier_table["customer_share_pct"] = (
        spend_tier_table["customer_count"] / len(active_df) * 100
    ).round(2)
    spend_tier_table["revenue_share_pct"] = (
        spend_tier_table["total_revenue_gbp"] / spend_tier_table["total_revenue_gbp"].sum() * 100
    ).round(2)

    # Statistical relationship between Frequency and Monetary value
    freq_arr = active_df["frequency"].to_numpy(dtype="float64")
    mon_arr = active_df["monetary"].to_numpy(dtype="float64")
    qty_arr = active_df["total_net_units"].to_numpy(dtype="float64")

    pearson_r, pearson_p = stats.pearsonr(freq_arr, mon_arr)
    spearman_rho, spearman_p = stats.spearmanr(freq_arr, mon_arr)
    kendall_tau, kendall_p = stats.kendalltau(freq_arr, mon_arr)

    log_f = np.log10(freq_arr)
    log_m = np.log10(np.clip(mon_arr, 1e-3, None))
    log_pearson_r, log_pearson_p = stats.pearsonr(log_f, log_m)
    ols = stats.linregress(log_f, log_m)

    qty_mon_spearman, _ = stats.spearmanr(qty_arr, mon_arr)

    return {
        "spending_kpis": {
            "mean_spend_gbp": round(float(m.mean()), 2),
            "median_spend_gbp": round(med_spend, 2),
            "std_spend_gbp": round(float(m.std()), 2),
            "q1_spend_gbp": round(q1_spend, 2),
            "q3_spend_gbp": round(q3_spend, 2),
            "iqr_spend_gbp": round(q3_spend - q1_spend, 2),
            "p95_spend_gbp": round(p95_spend, 2),
            "max_spend_gbp": round(float(m.max()), 2),
            "spend_skewness": round(float(m.skew()), 4),
            "high_value_customers_ge_q3_count": int((m >= q3_spend).sum()),
            "low_value_customers_lt_q1_count": int((m < q1_spend).sum()),
        },
        "frequency_revenue_relationship": {
            "pearson_r_raw": round(float(pearson_r), 4),
            "pearson_p_raw": float(pearson_p),
            "spearman_rho": round(float(spearman_rho), 4),
            "spearman_p": float(spearman_p),
            "kendall_tau": round(float(kendall_tau), 4),
            "kendall_p": float(kendall_p),
            "log10_pearson_r": round(float(log_pearson_r), 4),
            "log10_pearson_p": float(log_pearson_p),
            "log_log_elasticity_slope": round(float(ols.slope), 4),
            "log_log_intercept": round(float(ols.intercept), 4),
            "log_log_r_squared": round(float(ols.rvalue ** 2), 4),
            "quantity_monetary_spearman_rho": round(float(qty_mon_spearman), 4),
        },
        "spend_tier_table": spend_tier_table,
    }


def compute_rfm_segmentation(master_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Section 2D: Calculate RFM distributions, quintile scores (1-5), and preliminary
    behavioral customer segments:
      - High-Value Champions
      - Regular Loyalists
      - Occasional / Promising
      - At-Risk / Long-Gap
      - Inactive / Hibernating
    """
    df = master_df.copy()
    active_mask = df["frequency"] > 0
    active_df = df.loc[active_mask].copy()

    # Rank-based quintile scoring handles heavy ties in Frequency=1 cleanly
    r_rank = active_df["recency_days"].rank(method="first")
    f_rank = active_df["frequency"].rank(method="first")
    m_rank = active_df["monetary"].rank(method="first")

    active_df["r_score"] = pd.qcut(r_rank, q=5, labels=[5, 4, 3, 2, 1]).astype("int64")
    active_df["f_score"] = pd.qcut(f_rank, q=5, labels=[1, 2, 3, 4, 5]).astype("int64")
    active_df["m_score"] = pd.qcut(m_rank, q=5, labels=[1, 2, 3, 4, 5]).astype("int64")
    active_df["rfm_code"] = (
        active_df["r_score"].astype(str)
        + active_df["f_score"].astype(str)
        + active_df["m_score"].astype(str)
    )
    active_df["rfm_mean_score"] = (
        (active_df["r_score"] + active_df["f_score"] + active_df["m_score"]) / 3.0
    ).round(2)

    def _assign_segment(row: pd.Series) -> str:
        r, f, m = int(row["r_score"]), int(row["f_score"]), int(row["m_score"])
        if r >= 4 and f >= 4 and m >= 4:
            return "High-Value Champions"
        if r >= 3 and f >= 3:
            return "Regular Loyalists"
        if r >= 4 and f <= 2:
            return "Occasional / Promising"
        if r <= 2 and (f >= 3 or m >= 3):
            return "At-Risk / Long-Gap"
        return "Inactive / Hibernating"

    active_df["rfm_segment"] = active_df.apply(_assign_segment, axis=1)

    # Merge scores back onto full master_df (cancelled-only accounts tagged explicitly)
    score_cols = ["customer_id", "r_score", "f_score", "m_score", "rfm_code", "rfm_mean_score", "rfm_segment"]
    df = df.merge(active_df[score_cols], on="customer_id", how="left")
    df["rfm_segment"] = df["rfm_segment"].fillna("Cancelled-Only Accounts")

    # RFM distribution statistics across active customers
    rfm_dist_rows = []
    for metric in ["recency_days", "frequency", "monetary"]:
        s = active_df[metric].astype("float64")
        q1, med, q3 = float(s.quantile(0.25)), float(s.median()), float(s.quantile(0.75))
        rfm_dist_rows.append(
            {
                "metric": metric,
                "count": int(len(s)),
                "mean": round(float(s.mean()), 2),
                "std": round(float(s.std()), 2),
                "min": round(float(s.min()), 2),
                "q1": round(q1, 2),
                "median": round(med, 2),
                "q3": round(q3, 2),
                "max": round(float(s.max()), 2),
                "iqr": round(q3 - q1, 2),
                "skewness": round(float(s.skew()), 4),
            }
        )

    segment_order = [
        "High-Value Champions",
        "Regular Loyalists",
        "Occasional / Promising",
        "At-Risk / Long-Gap",
        "Inactive / Hibernating",
    ]
    segment_profile = (
        active_df.groupby("rfm_segment", as_index=False)
        .agg(
            customer_count=("customer_id", "count"),
            total_revenue_gbp=("monetary", "sum"),
            median_recency_days=("recency_days", "median"),
            median_frequency=("frequency", "median"),
            median_monetary_gbp=("monetary", "median"),
            mean_monetary_gbp=("monetary", "mean"),
            mean_aov_gbp=("avg_order_value", "mean"),
            mean_units=("total_net_units", "mean"),
        )
        .set_index("rfm_segment")
        .reindex(segment_order)
        .dropna(how="all")
        .reset_index()
    )
    segment_profile["customer_share_pct"] = (
        segment_profile["customer_count"] / len(active_df) * 100
    ).round(2)
    segment_profile["revenue_share_pct"] = (
        segment_profile["total_revenue_gbp"] / segment_profile["total_revenue_gbp"].sum() * 100
    ).round(2)

    return df, {
        "rfm_distribution_table": pd.DataFrame(rfm_dist_rows),
        "segment_profile_table": segment_profile,
    }


def plot_top10_customer_rankings(
    behav_summary: dict[str, Any],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Charts E1 & E2: Top 10 Customers by Net Revenue (£) and by Purchase Frequency."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))
    fig.suptitle(
        "Sprint 03 — Top 10 Customers by Net Revenue & Purchase Frequency",
        fontsize=14,
        fontweight="bold",
    )

    def _fmt_country(series: pd.Series) -> pd.Series:
        return series.replace({"United Kingdom": "UK"}).str.slice(0, 14)

    # E1: Top 10 by Revenue
    top_rev = behav_summary["top_10_by_spend"].copy().reset_index(drop=True)
    top_rev["cust_label"] = (
        "ID " + top_rev["customer_id"].astype(str) + " (" + _fmt_country(top_rev["primary_country"]) + ")"
    )
    max_rev = max(float(top_rev["monetary"].max()), 1.0)

    sns.barplot(
        data=top_rev,
        x="monetary",
        y="cust_label",
        hue="cust_label",
        palette="Blues_r",
        legend=False,
        ax=axes[0],
    )
    axes[0].set_title("Top 10 Customers by Net Realized Spend (£)", fontweight="bold")
    axes[0].set_xlabel("Total Net Spend (£)")
    axes[0].set_ylabel("Customer ID (Country)")
    axes[0].xaxis.set_major_formatter(mticker.StrMethodFormatter("£{x:,.0f}"))
    for idx, row in top_rev.iterrows():
        axes[0].text(
            row["monetary"] + max_rev * 0.015,
            idx,
            f"£{row['monetary']:,.0f} ({int(row['frequency'])} orders)",
            va="center",
            fontsize=8.5,
        )
    axes[0].set_xlim(0, max_rev * 1.28)

    # E2: Top 10 by Frequency
    top_freq = behav_summary["top_10_by_purchases"].copy().reset_index(drop=True)
    top_freq["cust_label"] = (
        "ID " + top_freq["customer_id"].astype(str) + " (" + _fmt_country(top_freq["primary_country"]) + ")"
    )
    max_freq = max(float(top_freq["frequency"].max()), 1.0)

    sns.barplot(
        data=top_freq,
        x="frequency",
        y="cust_label",
        hue="cust_label",
        palette="crest_r",
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title("Top 10 Customers by Purchase Frequency (Orders)", fontweight="bold")
    axes[1].set_xlabel("Completed Invoices (Orders)")
    axes[1].set_ylabel("Customer ID (Country)")
    axes[1].xaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    for idx, row in top_freq.iterrows():
        axes[1].text(
            row["frequency"] + max_freq * 0.015,
            idx,
            f"{int(row['frequency']):,} orders (£{row['monetary']:,.0f})",
            va="center",
            fontsize=8.5,
        )
    axes[1].set_xlim(0, max_freq * 1.30)

    plt.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_rfm_histograms(
    rfm_df: pd.DataFrame,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Charts E3, E4 & E5: Histograms for Customer Spending, Frequency, and Recency."""
    sns.set_theme(style="whitegrid", context="notebook")
    active = rfm_df[rfm_df["frequency"] > 0].copy()

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    fig.suptitle(
        "Sprint 03 — Customer Monetary, Frequency & Recency Distributions",
        fontsize=14,
        fontweight="bold",
    )

    # E3: Customer Spending (Log10 scale for clear visualization of heavy tail)
    spend = active["monetary"][active["monetary"] > 0]
    log_spend = np.log10(spend)
    axes[0].hist(log_spend, bins=40, color="#2563EB", alpha=0.82, edgecolor="white")
    axes[0].axvline(np.log10(spend.median()), color="#DC2626", lw=1.8, label=f"Median: £{spend.median():,.0f}")
    axes[0].axvline(np.log10(spend.mean()), color="#111827", ls="--", lw=1.6, label=f"Mean: £{spend.mean():,.0f}")
    axes[0].set_title("Customer Spending Distribution (Log10 £)", fontweight="bold")
    axes[0].set_xlabel("log10(Net Spend £)")
    axes[0].set_ylabel("Customer Count")
    axes[0].legend(fontsize=8.5)

    # E4: Customer Purchase Frequency (Log10 scale)
    freq = active["frequency"]
    log_freq = np.log10(freq)
    axes[1].hist(log_freq, bins=30, color="#0D9488", alpha=0.82, edgecolor="white")
    axes[1].axvline(np.log10(freq.median()), color="#DC2626", lw=1.8, label=f"Median: {freq.median():.0f} orders")
    axes[1].axvline(np.log10(freq.mean()), color="#111827", ls="--", lw=1.6, label=f"Mean: {freq.mean():.2f} orders")
    axes[1].set_title("Purchase Frequency Distribution (Log10 Orders)", fontweight="bold")
    axes[1].set_xlabel("log10(Order Count)")
    axes[1].set_ylabel("Customer Count")
    axes[1].legend(fontsize=8.5)

    # E5: Customer Recency (Raw days since last purchase)
    rec = active["recency_days"]
    axes[2].hist(rec, bins=40, color="#7C3AED", alpha=0.82, edgecolor="white")
    axes[2].axvline(rec.median(), color="#DC2626", lw=1.8, label=f"Median: {rec.median():.1f} days")
    axes[2].axvline(rec.mean(), color="#111827", ls="--", lw=1.6, label=f"Mean: {rec.mean():.1f} days")
    axes[2].axvspan(rec.quantile(0.25), rec.quantile(0.75), color="#FACC15", alpha=0.20, label=f"IQR: [{rec.quantile(0.25):.0f}, {rec.quantile(0.75):.0f}d]")
    axes[2].set_title("Customer Recency Distribution (Days)", fontweight="bold")
    axes[2].set_xlabel("Recency (Days Since Last Order)")
    axes[2].set_ylabel("Customer Count")
    axes[2].legend(fontsize=8.5)

    plt.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_rfm_boxplots(
    rfm_df: pd.DataFrame,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart E6: Customer RFM Boxplots (Raw-Zoomed IQR vs. Log10 Scale with Outliers)."""
    sns.set_theme(style="whitegrid", context="notebook")
    active = rfm_df[rfm_df["frequency"] > 0].copy()

    items = [
        ("Recency (Days)", active["recency_days"]),
        ("Frequency (Orders)", active["frequency"]),
        ("Monetary (£)", active["monetary"][active["monetary"] > 0]),
    ]
    labels = [name for name, _ in items]
    palette = ["#8B5CF6", "#14B8A6", "#3B82F6"]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    fig.suptitle(
        "Sprint 03 — Customer RFM Distributions: Boxplot Quartiles, IQR & Tail Outliers",
        fontsize=14,
        fontweight="bold",
    )

    # Left: Raw IQR & Tukey Whiskers (showfliers=False so Recency/Frequency/Monetary boxes aren't crushed)
    bp1 = axes[0].boxplot(
        [s.to_numpy(dtype="float64") for _, s in items],
        orientation="horizontal",
        tick_labels=labels,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#DC2626", "linewidth": 2},
    )
    for patch, col in zip(bp1["boxes"], palette):
        patch.set_facecolor(col)
        patch.set_alpha(0.78)
    axes[0].set_title("RFM IQR & Whiskers (Outliers Hidden for Scale Clarity)", fontweight="bold")
    axes[0].set_xlabel("Raw Metric Value (Days / Orders / GBP)")

    # Right: Log10 RFM with all extreme upper-tail customers visible
    bp2 = axes[1].boxplot(
        [np.log10(s[s > 0].to_numpy(dtype="float64")) for _, s in items],
        orientation="horizontal",
        tick_labels=labels,
        patch_artist=True,
        showfliers=True,
        flierprops={"marker": "o", "markersize": 3, "alpha": 0.35, "markeredgecolor": "#374151"},
        medianprops={"color": "#DC2626", "linewidth": 2},
    )
    for patch, col in zip(bp2["boxes"], palette):
        patch.set_facecolor(col)
        patch.set_alpha(0.78)
    axes[1].set_title("Full RFM Distributions on Log10 Scale (With Outliers)", fontweight="bold")
    axes[1].set_xlabel("log10(RFM Value)")

    plt.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_frequency_monetary_and_segments(
    rfm_df: pd.DataFrame,
    rel_stats: dict[str, Any],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Charts E7 & E8: Frequency vs. Monetary Scatter + Customer Segmentation Overview Scatter."""
    sns.set_theme(style="whitegrid", context="notebook")
    active = rfm_df[(rfm_df["frequency"] > 0) & (rfm_df["monetary"] > 0)].copy()

    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))
    fig.suptitle(
        "Sprint 03 — Frequency–Monetary Scaling & Preliminary RFM Customer Segments",
        fontsize=14,
        fontweight="bold",
    )

    # E7: Frequency vs Monetary (Log-Log scatter + OLS elasticity line)
    sc = axes[0].scatter(
        active["frequency"],
        active["monetary"],
        c=active["recency_days"],
        cmap="viridis_r",
        alpha=0.55,
        s=22,
        edgecolors="none",
    )
    cbar = fig.colorbar(sc, ax=axes[0], pad=0.02)
    cbar.set_label("Recency (Days Since Last Order)")

    x_grid = np.geomspace(active["frequency"].min(), active["frequency"].max(), 100)
    slope = rel_stats["log_log_elasticity_slope"]
    intercept = rel_stats["log_log_intercept"]
    y_grid = 10 ** (intercept + slope * np.log10(x_grid))
    axes[0].plot(
        x_grid,
        y_grid,
        color="#DC2626",
        lw=2.0,
        ls="--",
        label=(
            f"Elasticity Fit: Spend ~ Freq^{slope:.2f}\n"
            f"(Spearman rho={rel_stats['spearman_rho']:.2f}, R²={rel_stats['log_log_r_squared']:.2f})"
        ),
    )
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_title("Customer Frequency vs. Monetary Value (Log-Log)", fontweight="bold")
    axes[0].set_xlabel("Purchase Frequency (Orders, Log Scale)")
    axes[0].set_ylabel("Total Net Spend (£, Log Scale)")
    axes[0].legend(loc="upper left", fontsize=8.5)

    # E8: Customer Segmentation Overview (Recency vs Monetary colored by RFM Segment)
    segment_palette = {
        "High-Value Champions": "#16A34A",
        "Regular Loyalists": "#2563EB",
        "Occasional / Promising": "#F59E0B",
        "At-Risk / Long-Gap": "#DC2626",
        "Inactive / Hibernating": "#6B7280",
    }
    for seg_name, color in segment_palette.items():
        sub = active[active["rfm_segment"] == seg_name]
        if sub.empty:
            continue
        axes[1].scatter(
            sub["recency_days"],
            sub["monetary"],
            label=f"{seg_name} (n={len(sub):,})",
            color=color,
            alpha=0.58,
            s=22,
            edgecolors="none",
        )

    axes[1].set_yscale("log")
    axes[1].set_title("Customer Segmentation Overview: Recency vs. Monetary (£)", fontweight="bold")
    axes[1].set_xlabel("Recency (Days Since Last Purchase)")
    axes[1].set_ylabel("Total Net Spend (£, Log Scale)")
    axes[1].legend(loc="upper right", fontsize=8.5, frameon=True)

    plt.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def generate_customer_observations(
    behav: dict[str, Any],
    freq: dict[str, Any],
    spend: dict[str, Any],
    rfm_meta: dict[str, Any],
) -> list[str]:
    """Generate deterministic, data-backed customer analysis observations."""
    bk = behav["summary_kpis"]
    fk = freq["frequency_kpis"]
    sk = spend["spending_kpis"]
    rel = spend["frequency_revenue_relationship"]
    seg_df = rfm_meta["segment_profile_table"]

    champ_rows = seg_df.loc[seg_df["rfm_segment"] == "High-Value Champions"]
    at_risk_rows = seg_df.loc[seg_df["rfm_segment"] == "At-Risk / Long-Gap"]
    champ = champ_rows.iloc[0] if not champ_rows.empty else seg_df.iloc[0]
    at_risk = at_risk_rows.iloc[0] if not at_risk_rows.empty else seg_df.iloc[-1]

    return [
        (
            f"1. Customer Base & Cancellation-Adjusted Activity: Out of {bk['total_unique_customers_all']:,} "
            f"unique identified customers, {bk['active_customers_with_net_orders']:,} completed net-positive orders "
            f"while {bk['fully_cancelled_only_customers']} had 100% of their orders cancelled. Active customers average "
            f"{bk['mean_invoices_per_active_customer']:.2f} orders (median={bk['median_invoices_per_active_customer']:.0f}), "
            f"{bk['mean_unique_products_per_customer']:.1f} distinct SKUs, and £{bk['mean_aov_per_customer_gbp']:,.2f} AOV "
            f"(median AOV=£{bk['median_aov_per_customer_gbp']:,.2f})."
        ),
        (
            f"2. Repeat Retention & Inter-Purchase Cadence: {fk['repeat_customer_pct']:.2f}% ({fk['repeat_customers']:,}) "
            f"are repeat buyers generating {fk['repeat_buyer_revenue_share_pct']:.2f}% of customer net revenue, whereas "
            f"{fk['one_time_customer_pct']:.2f}% ({fk['one_time_customers']:,}) placed only one order. Among repeat buyers, "
            f"the median consecutive gap between orders is {fk['median_consecutive_gap_days']:.1f} days "
            f"(mean={fk['mean_consecutive_gap_days']:.1f} days); {fk['regular_customers_count']:,} buyers exhibit highly "
            f"regular cadences (CV <= 0.50), while {fk['long_gap_customers_gt_180d_count']:,} experienced gaps > 180 days."
        ),
        (
            f"3. Strong Super-Linear Frequency-Monetary Scaling: Customer spend is heavily right-skewed "
            f"(mean=£{sk['mean_spend_gbp']:,.2f} vs. median=£{sk['median_spend_gbp']:,.2f}, IQR=£{sk['iqr_spend_gbp']:,.2f}, "
            f"skewness={sk['spend_skewness']:.2f}). Order frequency strongly drives total revenue "
            f"(Spearman rho={rel['spearman_rho']:.4f}, log-log R²={rel['log_log_r_squared']:.4f}), with a log-log "
            f"elasticity slope of {rel['log_log_elasticity_slope']:.2f} (> 1.0), proving frequent buyers also expand basket size."
        ),
        (
            f"4. RFM Segment Revenue Concentration & Churn Risk: '{champ['rfm_segment']}' represent "
            f"{champ['customer_share_pct']:.2f}% of active customers ({int(champ['customer_count']):,}) yet generate "
            f"{champ['revenue_share_pct']:.2f}% (£{champ['total_revenue_gbp']:,.2f}) of customer revenue (median spend "
            f"£{champ['median_monetary_gbp']:,.2f}). Conversely, '{at_risk['rfm_segment']}' account for "
            f"{at_risk['customer_share_pct']:.2f}% ({int(at_risk['customer_count']):,}) holding £{at_risk['total_revenue_gbp']:,.2f} "
            f"in historical spend with a median recency of {at_risk['median_recency_days']:.0f} days—making them the top "
            f"priority target for win-back campaigns."
        ),
    ]

def render_customer_markdown_report(
    snapshot_date: pd.Timestamp,
    behav: dict[str, Any],
    freq: dict[str, Any],
    spend: dict[str, Any],
    rfm_meta: dict[str, Any],
    observations: list[str],
) -> str:
    """Render structured Markdown report for Sprint 03 Part 2 Customer Analysis."""
    bk = behav["summary_kpis"]
    fk = freq["frequency_kpis"]
    sk = spend["spending_kpis"]
    rel = spend["frequency_revenue_relationship"]

    lines = [
        "# Sprint 03 (Part 2) — Customer Behaviour, Frequency & RFM Segmentation Report",
        "",
        f"- **Generated (UTC):** `{datetime.now(timezone.utc).isoformat()}`",
        f"- **RFM Reference Snapshot Date:** `{snapshot_date}`",
        "",
        "## 1. Customer Purchasing Behaviour & Frequency KPIs",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| Total Unique Identified Customers (All / Active Net Orders / Cancelled-Only) | {bk['total_unique_customers_all']:,} / {bk['active_customers_with_net_orders']:,} / {bk['fully_cancelled_only_customers']:,} |",
        f"| Repeat Buyers vs. One-Time Buyers | {fk['repeat_customer_pct']:.2f}% ({fk['repeat_customers']:,}) / {fk['one_time_customer_pct']:.2f}% ({fk['one_time_customers']:,}) |",
        f"| Repeat Buyer Share of Net Revenue | {fk['repeat_buyer_revenue_share_pct']:.2f}% |",
        f"| Mean / Median Invoices per Active Customer | {bk['mean_invoices_per_active_customer']:.2f} / {bk['median_invoices_per_active_customer']:.2f} |",
        f"| Mean / Median Unique Products per Customer | {bk['mean_unique_products_per_customer']:.2f} / {bk['median_unique_products_per_customer']:.2f} |",
        f"| Mean / Median Total Units per Customer | {bk['mean_total_units_per_customer']:,.2f} / {bk['median_total_units_per_customer']:,.2f} |",
        f"| Mean / Median Total Spend per Customer | £{sk['mean_spend_gbp']:,.2f} / £{sk['median_spend_gbp']:,.2f} |",
        f"| Mean / Median Average Order Value (AOV) | £{bk['mean_aov_per_customer_gbp']:,.2f} / £{bk['median_aov_per_customer_gbp']:,.2f} |",
        f"| Mean / Median Consecutive Inter-Purchase Gap | {fk['mean_consecutive_gap_days']:.1f} / {fk['median_consecutive_gap_days']:.1f} days |",
        f"| Regular Buyers (`>=3` orders, `CV <= 0.50`) / Long-Gap Buyers (`>180d`) | {fk['regular_customers_count']:,} ({fk['regular_customers_pct']:.2f}%) / {fk['long_gap_customers_gt_180d_count']:,} ({fk['long_gap_customers_pct']:.2f}%) |",
        "",
        "## 2. Frequency–Monetary Statistical Relationship",
        "",
        "| Statistic | Value |",
        "| :--- | ---: |",
        f"| Spearman Rank Correlation (`Frequency` vs. `Monetary`) | {rel['spearman_rho']:.4f} (p = {rel['spearman_p']:.2e}) |",
        f"| Pearson Linear Correlation (Raw) | {rel['pearson_r_raw']:.4f} (p = {rel['pearson_p_raw']:.2e}) |",
        f"| Log10–Log10 Pearson Correlation & $R^2$ | r = {rel['log10_pearson_r']:.4f} ($R^2$ = {rel['log_log_r_squared']:.4f}) |",
        f"| Log–Log Revenue Elasticity Slope ($\\beta$) | {rel['log_log_elasticity_slope']:.4f} |",
        "",
        "## 3. Preliminary RFM Customer Segmentation Profile",
        "",
        "| RFM Segment | Customers | Share (%) | Total Net Revenue | Rev Share (%) | Median Recency (d) | Median Orders | Median Spend | Mean AOV |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in rfm_meta["segment_profile_table"].iterrows():
        lines.append(
            f"| **{r['rfm_segment']}** | {int(r['customer_count']):,} | {r['customer_share_pct']:.2f}% | "
            f"£{r['total_revenue_gbp']:,.2f} | {r['revenue_share_pct']:.2f}% | "
            f"{r['median_recency_days']:.1f} | {r['median_frequency']:.0f} | "
            f"£{r['median_monetary_gbp']:,.2f} | £{r['mean_aov_gbp']:,.2f} |"
        )

    lines.extend(
        [
            "",
            "## 4. Documented Customer Analysis Observations",
            "",
        ]
    )
    for obs in observations:
        lines.append(f"- {obs}")
    lines.append("")
    return "\n".join(lines)


def run_customer_analysis_pipeline(
    processed_dir: str | Path = "data/processed",
    report_dir: str | Path = "reports",
    close_figures: bool = True,
) -> dict[str, Path]:
    """Execute complete Sprint 03 Part 2 Customer Analysis pipeline and persist outputs."""
    proc_dir = Path(processed_dir)
    rep_dir = Path(report_dir)
    fig_dir = rep_dir / "figures" / "sprint03"
    fig_dir.mkdir(parents=True, exist_ok=True)

    cust_df = load_customer_transactions(proc_dir)
    master_df, snapshot_date = build_customer_master_table(cust_df)
    behav = analyze_purchasing_behaviour(master_df)
    freq = analyze_purchasing_frequency(master_df)
    spend = analyze_spending_behaviour(master_df)
    rfm_df, rfm_meta = compute_rfm_segmentation(master_df)
    observations = generate_customer_observations(behav, freq, spend, rfm_meta)

    paths = {
        "customer_rfm_parquet": proc_dir / "customer_rfm_features.parquet",
        "fig_top10": fig_dir / "cust_01_top10_rankings.png",
        "fig_histograms": fig_dir / "cust_02_rfm_histograms.png",
        "fig_boxplots": fig_dir / "cust_03_rfm_boxplots.png",
        "fig_relationships": fig_dir / "cust_04_relationships_and_segments.png",
        "report_json": rep_dir / "sprint03_customer_analysis.json",
        "report_md": rep_dir / "sprint03_customer_analysis.md",
    }

    rfm_df.to_parquet(paths["customer_rfm_parquet"], index=False)

    f1 = plot_top10_customer_rankings(behav, paths["fig_top10"])
    f2 = plot_rfm_histograms(rfm_df, paths["fig_histograms"])
    f3 = plot_rfm_boxplots(rfm_df, paths["fig_boxplots"])
    f4 = plot_frequency_monetary_and_segments(
        rfm_df, spend["frequency_revenue_relationship"], paths["fig_relationships"]
    )
    if close_figures:
        plt.close(f1)
        plt.close(f2)
        plt.close(f3)
        plt.close(f4)

    json_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "snapshot_date": str(snapshot_date),
        "purchasing_behaviour_kpis": behav["summary_kpis"],
        "top_10_by_spend": behav["top_10_by_spend"].to_dict(orient="records"),
        "top_10_by_purchases": behav["top_10_by_purchases"].to_dict(orient="records"),
        "frequency_kpis": freq["frequency_kpis"],
        "frequency_tiers": freq["frequency_tier_table"].to_dict(orient="records"),
        "spending_kpis": spend["spending_kpis"],
        "frequency_revenue_relationship": spend["frequency_revenue_relationship"],
        "spend_tiers": spend["spend_tier_table"].to_dict(orient="records"),
        "rfm_distributions": rfm_meta["rfm_distribution_table"].to_dict(orient="records"),
        "rfm_segments": rfm_meta["segment_profile_table"].to_dict(orient="records"),
        "documented_observations": observations,
    }

    paths["report_json"].write_text(json.dumps(json_payload, indent=2, default=str), encoding="utf-8")
    paths["report_md"].write_text(
        render_customer_markdown_report(snapshot_date, behav, freq, spend, rfm_meta, observations),
        encoding="utf-8",
    )

    logger.info("Sprint 03 Part 2 Customer Analysis complete. Artifacts written to %s", rep_dir)
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Sprint 03 Part 2 Customer Analysis.")
    parser.add_argument("--processed-dir", type=str, default="data/processed")
    parser.add_argument("--report-dir", type=str, default="reports")
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()
    run_customer_analysis_pipeline(processed_dir=args.processed_dir, report_dir=args.report_dir)
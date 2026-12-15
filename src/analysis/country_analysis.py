"""
Sprint 03 (Part 7) — Country & Geographic Market Analysis for RetailPulse.

Reads:
  - data/processed/cleaned_transactions.parquet

Generates:
  - data/processed/country_summary.parquet
  - data/processed/country_monthly_revenue.parquet
  - reports/figures/sprint03/ctry_01_top10_revenue_and_volume.png
  - reports/figures/sprint03/ctry_02_customer_and_order_distribution.png
  - reports/figures/sprint03/ctry_03_purchasing_behavior_comparison.png
  - reports/figures/sprint03/ctry_04_monthly_revenue_trends_by_country.png
  - reports/figures/sprint03/ctry_05_high_spend_vs_frequency_quadrant.png
  - reports/sprint03_country_analysis.json
  - reports/sprint03_country_analysis.md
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

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

logger = logging.getLogger(__name__)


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


def build_country_metrics(clean_df: pd.DataFrame) -> dict[str, Any]:
    """
    Compute comprehensive country-level KPIs, purchasing behavior metrics,
    and Domestic (UK) vs. International benchmarks.
    """
    df = clean_df.copy()
    df["country"] = df["country"].fillna("Unspecified").astype(str).str.strip()
    df["calc_gross_revenue"] = (df["quantity"] * df["unit_price"]).round(6)
    df["calc_net_revenue"] = (df["net_quantity"] * df["unit_price"]).round(6)
    df["calc_cancelled_revenue"] = (
        df["calc_gross_revenue"] - df["calc_net_revenue"]
    ).round(6)
    df["market_channel"] = np.where(
        df["country"] == "United Kingdom", "United Kingdom (Domestic)", "International (Export)"
    )

    unique_countries_all = sorted(df["country"].unique().tolist())
    active_lines = df[(df["net_quantity"] > 0) & (df["unit_price"] > 0)].copy()
    unique_countries_active = sorted(active_lines["country"].unique().tolist())

    # Invoice-level rollup per country
    invoices = (
        df.groupby(["country", "invoice_no"], as_index=False)
        .agg(
            invoice_date=("invoice_date", "min"),
            customer_id=("customer_id", "first"),
            line_items=("stock_code", "count"),
            gross_units=("quantity", "sum"),
            net_units=("net_quantity", "sum"),
            gross_sales_gbp=("calc_gross_revenue", "sum"),
            cancelled_value_gbp=("calc_cancelled_revenue", "sum"),
            net_revenue_gbp=("calc_net_revenue", "sum"),
        )
    )
    invoices["is_active_invoice"] = invoices["net_revenue_gbp"] > 0
    invoices["is_fully_cancelled"] = ~invoices["is_active_invoice"]
    invoices["is_guest_invoice"] = invoices["customer_id"].isna()

    active_invoices = invoices[invoices["is_active_invoice"]].copy()

    # Country invoice & volume aggregation
    ctry_inv_agg = (
        invoices.groupby("country", as_index=False)
        .agg(
            total_invoices=("invoice_no", "nunique"),
            active_invoices=("is_active_invoice", "sum"),
            cancelled_invoices=("is_fully_cancelled", "sum"),
            total_line_items=("line_items", "sum"),
            gross_units=("gross_units", "sum"),
            net_units=("net_units", "sum"),
            gross_sales_gbp=("gross_sales_gbp", "sum"),
            cancelled_value_gbp=("cancelled_value_gbp", "sum"),
            net_revenue_gbp=("net_revenue_gbp", "sum"),
        )
    )

    # Active invoice order-value distribution & basket depth per country
    ctry_active_stats = (
        active_invoices.groupby("country", as_index=False)
        .agg(
            median_order_value_gbp=("net_revenue_gbp", "median"),
            avg_lines_per_order=("line_items", "mean"),
            guest_active_revenue_gbp=(
                "net_revenue_gbp",
                lambda s: float(s[active_invoices.loc[s.index, "is_guest_invoice"]].sum()),
            ),
        )
    )

    # Customer-level metrics within each country (identified active customers)
    ident_active_lines = active_lines.dropna(subset=["customer_id"]).copy()
    ident_active_lines["customer_id"] = ident_active_lines["customer_id"].astype("int64")

    cust_in_ctry = (
        ident_active_lines.groupby(["country", "customer_id"], as_index=False)
        .agg(
            orders=("invoice_no", "nunique"),
            units=("net_quantity", "sum"),
            spend_gbp=("calc_net_revenue", "sum"),
            distinct_skus=("stock_code", "nunique"),
        )
    )
    cust_in_ctry["is_repeat"] = cust_in_ctry["orders"] >= 2

    ctry_cust_agg = (
        cust_in_ctry.groupby("country", as_index=False)
        .agg(
            identified_customers=("customer_id", "nunique"),
            repeat_customers=("is_repeat", "sum"),
            mean_orders_per_customer=("orders", "mean"),
            median_orders_per_customer=("orders", "median"),
            mean_spend_per_customer_gbp=("spend_gbp", "mean"),
            median_spend_per_customer_gbp=("spend_gbp", "median"),
            mean_skus_per_customer=("distinct_skus", "mean"),
        )
    )

    # Distinct products sold per country
    ctry_skus = (
        active_lines.groupby("country", as_index=False)
        .agg(distinct_products=("stock_code", "nunique"))
    )

    # Merge master country summary
    country_df = (
        ctry_inv_agg.merge(ctry_active_stats, on="country", how="left")
        .merge(ctry_cust_agg, on="country", how="left")
        .merge(ctry_skus, on="country", how="left")
    )

    fill_zero_cols = [
        "median_order_value_gbp",
        "avg_lines_per_order",
        "guest_active_revenue_gbp",
        "identified_customers",
        "repeat_customers",
        "mean_orders_per_customer",
        "median_orders_per_customer",
        "mean_spend_per_customer_gbp",
        "median_spend_per_customer_gbp",
        "mean_skus_per_customer",
        "distinct_products",
    ]
    for col in fill_zero_cols:
        country_df[col] = country_df[col].fillna(0)

    for int_col in [
        "total_invoices",
        "active_invoices",
        "cancelled_invoices",
        "identified_customers",
        "repeat_customers",
        "distinct_products",
    ]:
        country_df[int_col] = country_df[int_col].astype("int64")

    tot_net_rev = float(country_df["net_revenue_gbp"].sum())
    tot_net_units = float(country_df["net_units"].sum())
    tot_active_inv = float(country_df["active_invoices"].sum())
    tot_ident_cust = float(country_df["identified_customers"].sum())

    country_df["revenue_share_pct"] = (
        (country_df["net_revenue_gbp"] / tot_net_rev * 100.0) if tot_net_rev > 0 else 0.0
    )
    country_df["volume_share_pct"] = (
        (country_df["net_units"] / tot_net_units * 100.0) if tot_net_units > 0 else 0.0
    )
    country_df["invoice_share_pct"] = (
        (country_df["active_invoices"] / tot_active_inv * 100.0) if tot_active_inv > 0 else 0.0
    )
    country_df["customer_share_pct"] = (
        (country_df["identified_customers"] / tot_ident_cust * 100.0) if tot_ident_cust > 0 else 0.0
    )
    country_df["aov_gbp"] = np.where(
        country_df["active_invoices"] > 0,
        country_df["net_revenue_gbp"] / country_df["active_invoices"],
        0.0,
    )
    country_df["units_per_order"] = np.where(
        country_df["active_invoices"] > 0,
        country_df["net_units"] / country_df["active_invoices"],
        0.0,
    )
    country_df["avg_unit_price_gbp"] = np.where(
        country_df["net_units"] > 0,
        country_df["net_revenue_gbp"] / country_df["net_units"],
        0.0,
    )
    country_df["invoice_cancel_rate_pct"] = np.where(
        country_df["total_invoices"] > 0,
        country_df["cancelled_invoices"] / country_df["total_invoices"] * 100.0,
        0.0,
    )
    country_df["repeat_customer_rate_pct"] = np.where(
        country_df["identified_customers"] > 0,
        country_df["repeat_customers"] / country_df["identified_customers"] * 100.0,
        0.0,
    )
    country_df["guest_revenue_share_pct"] = np.where(
        country_df["net_revenue_gbp"] > 0,
        country_df["guest_active_revenue_gbp"] / country_df["net_revenue_gbp"] * 100.0,
        0.0,
    )

    country_df = country_df.sort_values(
        by=["net_revenue_gbp", "net_units"], ascending=[False, False]
    ).reset_index(drop=True)
    country_df["revenue_rank"] = np.arange(1, len(country_df) + 1)
    country_df["cumulative_revenue_share_pct"] = country_df["revenue_share_pct"].cumsum()

    vol_order = country_df.sort_values(
        by=["net_units", "net_revenue_gbp"], ascending=[False, False]
    ).index
    country_df.loc[vol_order, "volume_rank"] = np.arange(1, len(country_df) + 1)
    country_df["volume_rank"] = country_df["volume_rank"].astype("int64")

    round_2 = [
        "gross_sales_gbp",
        "cancelled_value_gbp",
        "net_revenue_gbp",
        "median_order_value_gbp",
        "avg_lines_per_order",
        "guest_active_revenue_gbp",
        "mean_orders_per_customer",
        "median_orders_per_customer",
        "mean_spend_per_customer_gbp",
        "median_spend_per_customer_gbp",
        "mean_skus_per_customer",
        "revenue_share_pct",
        "volume_share_pct",
        "invoice_share_pct",
        "customer_share_pct",
        "aov_gbp",
        "units_per_order",
        "avg_unit_price_gbp",
        "invoice_cancel_rate_pct",
        "repeat_customer_rate_pct",
        "guest_revenue_share_pct",
        "cumulative_revenue_share_pct",
    ]
    for c in round_2:
        country_df[c] = country_df[c].round(2)

    # Domestic (UK) vs. International (Export) summary comparison
    invoices["market_channel"] = np.where(
        invoices["country"] == "United Kingdom", "United Kingdom (Domestic)", "International (Export)"
    )
    channel_rows = []
    for ch in ["United Kingdom (Domestic)", "International (Export)"]:
        sub_inv = invoices[invoices["market_channel"] == ch]
        sub_act = sub_inv[sub_inv["is_active_invoice"]]
        sub_cust = cust_in_ctry[
            (cust_in_ctry["country"] == "United Kingdom")
            if ch.startswith("United Kingdom")
            else (cust_in_ctry["country"] != "United Kingdom")
        ]
        n_act = int(len(sub_act))
        net_rev = float(sub_act["net_revenue_gbp"].sum())
        net_u = float(sub_act["net_units"].sum())
        n_cust = int(sub_cust["customer_id"].nunique())
        channel_rows.append(
            {
                "market_channel": ch,
                "countries_count": 1 if ch.startswith("United Kingdom") else max(len(unique_countries_all) - 1, 0),
                "identified_customers": n_cust,
                "active_invoices": n_act,
                "net_units": int(round(net_u)),
                "net_revenue_gbp": round(net_rev, 2),
                "revenue_share_pct": round(net_rev / tot_net_rev * 100.0, 2) if tot_net_rev > 0 else 0.0,
                "aov_gbp": round(net_rev / n_act, 2) if n_act > 0 else 0.0,
                "median_order_value_gbp": round(float(sub_act["net_revenue_gbp"].median()), 2) if n_act > 0 else 0.0,
                "units_per_order": round(net_u / n_act, 2) if n_act > 0 else 0.0,
                "orders_per_customer": round(float(sub_cust["orders"].mean()), 2) if n_cust > 0 else 0.0,
                "spend_per_customer_gbp": round(float(sub_cust["spend_gbp"].mean()), 2) if n_cust > 0 else 0.0,
                "cancel_rate_pct": round(float(sub_inv["is_fully_cancelled"].mean() * 100.0), 2) if len(sub_inv) > 0 else 0.0,
            }
        )
    channel_comparison = pd.DataFrame(channel_rows)

    return {
        "unique_countries_all": len(unique_countries_all),
        "unique_countries_active": len(unique_countries_active),
        "country_list": unique_countries_all,
        "country_summary": country_df,
        "channel_comparison": channel_comparison,
    }


def summarize_country_rankings(
    country_df: pd.DataFrame,
    min_customers_for_rate: int = 3,
) -> dict[str, pd.DataFrame]:
    """
    Extract Top 10 rankings across Revenue, Purchase Volume, Customer Spending (ARPU),
    and Purchasing Frequency (Orders per Customer).
    """
    top10_revenue = (
        country_df.sort_values(by=["net_revenue_gbp", "net_units"], ascending=[False, False])
        .head(10)
        .reset_index(drop=True)
    )
    top10_volume = (
        country_df.sort_values(by=["net_units", "net_revenue_gbp"], ascending=[False, False])
        .head(10)
        .reset_index(drop=True)
    )

    eligible = country_df[country_df["identified_customers"] >= min_customers_for_rate].copy()
    if eligible.empty:
        eligible = country_df[country_df["identified_customers"] >= 1].copy()

    top10_high_spending = (
        eligible.sort_values(
            by=["mean_spend_per_customer_gbp", "aov_gbp"], ascending=[False, False]
        )
        .head(10)
        .reset_index(drop=True)
    )
    top10_high_frequency = (
        eligible.sort_values(
            by=["mean_orders_per_customer", "repeat_customer_rate_pct"], ascending=[False, False]
        )
        .head(10)
        .reset_index(drop=True)
    )

    return {
        "top10_revenue": top10_revenue,
        "top10_volume": top10_volume,
        "top10_high_spending": top10_high_spending,
        "top10_high_frequency": top10_high_frequency,
    }


def build_country_monthly_trends(
    clean_df: pd.DataFrame,
    top_n_countries: int = 6,
) -> dict[str, Any]:
    """
    Build monthly revenue trends by country (YYYY-MM), MoM growth rates, peak months,
    and UK vs. International monthly revenue share series.
    """
    df = clean_df.copy()
    df["country"] = df["country"].fillna("Unspecified").astype(str).str.strip()
    df["year_month"] = df["invoice_date"].dt.to_period("M").astype(str)
    df["calc_net_revenue"] = (df["net_quantity"] * df["unit_price"]).round(6)

    active = df[(df["net_quantity"] > 0) & (df["unit_price"] > 0)].copy()

    monthly_ctry = (
        active.groupby(["country", "year_month"], as_index=False)
        .agg(
            active_invoices=("invoice_no", "nunique"),
            active_customers=("customer_id", "nunique"),
            net_units=("net_quantity", "sum"),
            net_revenue_gbp=("calc_net_revenue", "sum"),
        )
        .sort_values(["country", "year_month"])
        .reset_index(drop=True)
    )
    monthly_ctry["net_revenue_gbp"] = monthly_ctry["net_revenue_gbp"].round(2)
    monthly_ctry["mom_revenue_growth_pct"] = (
        monthly_ctry.groupby("country")["net_revenue_gbp"].pct_change() * 100.0
    ).round(2)

    # Peak month summary for Top 10 revenue countries
    ctry_totals = (
        monthly_ctry.groupby("country", as_index=False)
        .agg(
            total_net_revenue_gbp=("net_revenue_gbp", "sum"),
            active_months=("year_month", "nunique"),
            mean_monthly_revenue_gbp=("net_revenue_gbp", "mean"),
        )
        .sort_values("total_net_revenue_gbp", ascending=False)
    )
    peak_idx = monthly_ctry.groupby("country")["net_revenue_gbp"].idxmax()
    peaks = monthly_ctry.loc[peak_idx, ["country", "year_month", "net_revenue_gbp"]].rename(
        columns={"year_month": "peak_month", "net_revenue_gbp": "peak_month_revenue_gbp"}
    )
    top_country_seasonality = (
        ctry_totals.head(10)
        .merge(peaks, on="country", how="left")
        .reset_index(drop=True)
    )
    for col in ["total_net_revenue_gbp", "mean_monthly_revenue_gbp", "peak_month_revenue_gbp"]:
        top_country_seasonality[col] = top_country_seasonality[col].round(2)

    # Pivot table of monthly revenue across Top N countries + Rest of World
    top_names = ctry_totals.head(top_n_countries)["country"].tolist()
    active["country_group"] = np.where(
        active["country"].isin(top_names), active["country"], "Rest of World"
    )
    pivot_df = (
        active.pivot_table(
            index="year_month",
            columns="country_group",
            values="calc_net_revenue",
            aggfunc="sum",
            fill_value=0.0,
        )
        .round(2)
        .sort_index()
    )

    # UK vs. International monthly share series
    active["channel"] = np.where(
        active["country"] == "United Kingdom", "United Kingdom", "International"
    )
    ch_monthly = (
        active.pivot_table(
            index="year_month",
            columns="channel",
            values="calc_net_revenue",
            aggfunc="sum",
            fill_value=0.0,
        )
        .round(2)
        .sort_index()
        .reset_index()
    )
    if "United Kingdom" not in ch_monthly.columns:
        ch_monthly["United Kingdom"] = 0.0
    if "International" not in ch_monthly.columns:
        ch_monthly["International"] = 0.0
    ch_monthly["total_gbp"] = ch_monthly["United Kingdom"] + ch_monthly["International"]
    ch_monthly["international_share_pct"] = np.where(
        ch_monthly["total_gbp"] > 0,
        (ch_monthly["International"] / ch_monthly["total_gbp"] * 100.0).round(2),
        0.0,
    )

    return {
        "country_monthly_revenue": monthly_ctry,
        "top10_country_seasonality": top_country_seasonality,
        "top_countries_monthly_pivot": pivot_df,
        "uk_vs_intl_monthly": ch_monthly,
    }


def plot_top10_revenue_and_volume(
    rankings: dict[str, pd.DataFrame],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart 1: Top 10 Countries by Net Revenue (£) & Purchase Volume (Net Units)."""
    sns.set_theme(style="whitegrid", context="notebook")
    top_rev = rankings["top10_revenue"].copy()
    top_vol = rankings["top10_volume"].copy()

    fig, axes = plt.subplots(1, 2, figsize=(17.5, 6.2))
    fig.suptitle(
        "Sprint 03 — Top 10 Countries by Net Revenue (£) & Purchase Volume (Units)",
        fontsize=14,
        fontweight="bold",
    )

    # Left: Top 10 by Net Revenue
    y_r = np.arange(len(top_rev))
    colors_r = ["#1D4ED8" if c == "United Kingdom" else "#0D9488" for c in top_rev["country"]]
    bars_r = axes[0].barh(y_r, top_rev["net_revenue_gbp"], color=colors_r, alpha=0.9)
    axes[0].set_yticks(y_r)
    axes[0].set_yticklabels(top_rev["country"])
    axes[0].invert_yaxis()
    axes[0].set_xscale("log")
    axes[0].set_title("Top 10 Countries by Net Revenue (£, Log Scale)", fontweight="bold")
    axes[0].set_xlabel("Net Revenue (£, Log10 Scale)")
    axes[0].xaxis.set_major_formatter(mticker.StrMethodFormatter("£{x:,.0f}"))
    for bar, (_, row) in zip(bars_r, top_rev.iterrows()):
        axes[0].text(
            bar.get_width() * 1.08,
            bar.get_y() + bar.get_height() / 2,
            f"£{row['net_revenue_gbp']:,.0f} ({row['revenue_share_pct']:.1f}%)",
            va="center",
            fontsize=8.5,
        )
    axes[0].set_xlim(right=top_rev["net_revenue_gbp"].max() * 12)

    # Right: Top 10 by Purchase Volume
    y_v = np.arange(len(top_vol))
    colors_v = ["#1D4ED8" if c == "United Kingdom" else "#D97706" for c in top_vol["country"]]
    bars_v = axes[1].barh(y_v, top_vol["net_units"], color=colors_v, alpha=0.9)
    axes[1].set_yticks(y_v)
    axes[1].set_yticklabels(top_vol["country"])
    axes[1].invert_yaxis()
    axes[1].set_xscale("log")
    axes[1].set_title("Top 10 Countries by Purchase Volume (Net Units, Log Scale)", fontweight="bold")
    axes[1].set_xlabel("Total Net Units Purchased (Log10 Scale)")
    axes[1].xaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    for bar, (_, row) in zip(bars_v, top_vol.iterrows()):
        axes[1].text(
            bar.get_width() * 1.08,
            bar.get_y() + bar.get_height() / 2,
            f"{int(row['net_units']):,} u ({row['volume_share_pct']:.1f}%)",
            va="center",
            fontsize=8.5,
        )
    axes[1].set_xlim(right=top_vol["net_units"].max() * 12)

    fig.subplots_adjust(wspace=0.28, top=0.88)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_customer_and_invoice_distribution(
    country_df: pd.DataFrame,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart 2: Customer Base & Active Order Distribution Across Top International Markets vs. UK."""
    sns.set_theme(style="whitegrid", context="notebook")
    top10_cust = (
        country_df.sort_values(by=["identified_customers", "active_invoices"], ascending=[False, False])
        .head(10)
        .reset_index(drop=True)
    )
    intl_top10 = (
        country_df[country_df["country"] != "United Kingdom"]
        .sort_values(by=["identified_customers", "net_revenue_gbp"], ascending=[False, False])
        .head(10)
        .reset_index(drop=True)
    )

    fig, axes = plt.subplots(1, 2, figsize=(17.5, 6.0))
    fig.suptitle(
        "Sprint 03 — Customer & Order Distribution Across Countries (Global Top 10 vs. Top 10 Export)",
        fontsize=14,
        fontweight="bold",
    )

    # Left: Global Top 10 Countries by Identified Customers (Log Scale)
    y0 = np.arange(len(top10_cust))
    b0 = axes[0].barh(y0, top10_cust["identified_customers"], color="#7C3AED", alpha=0.88)
    axes[0].set_yticks(y0)
    axes[0].set_yticklabels(top10_cust["country"])
    axes[0].invert_yaxis()
    axes[0].set_xscale("log")
    axes[0].set_title("Top 10 Countries by Identified Customers (Log Scale)", fontweight="bold")
    axes[0].set_xlabel("Identified Customers (Log10 Scale)")
    for bar, (_, r) in zip(b0, top10_cust.iterrows()):
        axes[0].text(
            bar.get_width() * 1.10,
            bar.get_y() + bar.get_height() / 2,
            f"{int(r['identified_customers']):,} cust ({r['customer_share_pct']:.1f}%)",
            va="center",
            fontsize=8.5,
        )
    axes[0].set_xlim(right=max(top10_cust["identified_customers"].max(), 10) * 14)

    # Right: Top 10 International (Non-UK) Markets — Customers vs. Active Invoices (Linear Scale)
    y1 = np.arange(len(intl_top10))
    h = 0.38
    axes[1].barh(
        y1 - h / 2,
        intl_top10["identified_customers"],
        height=h,
        color="#2563EB",
        label="Identified Customers",
    )
    axes[1].barh(
        y1 + h / 2,
        intl_top10["active_invoices"],
        height=h,
        color="#10B981",
        label="Active Invoices",
    )
    axes[1].set_yticks(y1)
    axes[1].set_yticklabels(intl_top10["country"])
    axes[1].invert_yaxis()
    axes[1].set_title("Top 10 International Markets: Customers vs. Active Invoices", fontweight="bold")
    axes[1].set_xlabel("Count")
    axes[1].legend(loc="lower right")

    fig.subplots_adjust(wspace=0.28, top=0.88)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_purchasing_behavior_comparison(
    rankings: dict[str, pd.DataFrame],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart 3: Purchasing Behaviour Comparison Across Top 10 Revenue Countries."""
    sns.set_theme(style="whitegrid", context="notebook")
    top10 = rankings["top10_revenue"].copy()
    y = np.arange(len(top10))

    fig, axes = plt.subplots(2, 2, figsize=(17.5, 11.0))
    fig.suptitle(
        "Sprint 03 — Purchasing Behaviour Comparison Across Top 10 Revenue Countries",
        fontsize=14,
        fontweight="bold",
    )

    # 1. Mean AOV vs. Median Order Value
    h = 0.38
    axes[0, 0].barh(y - h / 2, top10["aov_gbp"], height=h, color="#0284C7", label="Mean AOV (£)")
    axes[0, 0].barh(
        y + h / 2, top10["median_order_value_gbp"], height=h, color="#38BDF8", label="Median Order (£)"
    )
    axes[0, 0].set_yticks(y)
    axes[0, 0].set_yticklabels(top10["country"])
    axes[0, 0].invert_yaxis()
    axes[0, 0].set_title("Average Order Value (Mean vs. Median £)", fontweight="bold")
    axes[0, 0].set_xlabel("Order Value (£)")
    axes[0, 0].xaxis.set_major_formatter(mticker.StrMethodFormatter("£{x:,.0f}"))
    axes[0, 0].legend(loc="lower right")

    # 2. Units per Order (Basket Volume Depth)
    axes[0, 1].barh(y, top10["units_per_order"], color="#0D9488")
    axes[0, 1].set_yticks(y)
    axes[0, 1].set_yticklabels(top10["country"])
    axes[0, 1].invert_yaxis()
    axes[0, 1].set_title("Average Units Purchased per Active Order (UPT)", fontweight="bold")
    axes[0, 1].set_xlabel("Net Units / Invoice")
    for idx, val in enumerate(top10["units_per_order"]):
        axes[0, 1].text(val + 5, idx, f"{val:,.1f}", va="center", fontsize=8.5)
    axes[0, 1].set_xlim(right=top10["units_per_order"].max() * 1.18)

    # 3. Mean Spend per Identified Customer (ARPU)
    axes[1, 0].barh(y, top10["mean_spend_per_customer_gbp"], color="#DC2626", alpha=0.88)
    axes[1, 0].set_yticks(y)
    axes[1, 0].set_yticklabels(top10["country"])
    axes[1, 0].invert_yaxis()
    axes[1, 0].set_title("Mean Lifetime Spend per Identified Customer (£)", fontweight="bold")
    axes[1, 0].set_xlabel("Mean Revenue / Customer (£)")
    axes[1, 0].xaxis.set_major_formatter(mticker.StrMethodFormatter("£{x:,.0f}"))
    for idx, val in enumerate(top10["mean_spend_per_customer_gbp"]):
        axes[1, 0].text(val + 150, idx, f"£{val:,.0f}", va="center", fontsize=8.5)
    axes[1, 0].set_xlim(right=top10["mean_spend_per_customer_gbp"].max() * 1.18)

    # 4. Mean Orders per Identified Customer (Purchasing Frequency)
    axes[1, 1].barh(y, top10["mean_orders_per_customer"], color="#7C3AED", alpha=0.88)
    axes[1, 1].set_yticks(y)
    axes[1, 1].set_yticklabels(top10["country"])
    axes[1, 1].invert_yaxis()
    axes[1, 1].set_title("Mean Active Orders per Identified Customer (Frequency)", fontweight="bold")
    axes[1, 1].set_xlabel("Orders / Customer")
    for idx, val in enumerate(top10["mean_orders_per_customer"]):
        axes[1, 1].text(val + 0.15, idx, f"{val:.2f}", va="center", fontsize=8.5)
    axes[1, 1].set_xlim(right=top10["mean_orders_per_customer"].max() * 1.18)

    fig.subplots_adjust(wspace=0.25, hspace=0.30, top=0.91)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_monthly_country_trends(
    monthly_summary: dict[str, Any],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart 4: Monthly Revenue Trends Across Top International Markets & UK vs. Export Share."""
    sns.set_theme(style="whitegrid", context="notebook")
    pivot_df = monthly_summary["top_countries_monthly_pivot"].copy()
    ch_monthly = monthly_summary["uk_vs_intl_monthly"].copy()

    dates_p = pd.to_datetime(pivot_df.index + "-01")
    dates_c = pd.to_datetime(ch_monthly["year_month"] + "-01")

    fig, axes = plt.subplots(1, 2, figsize=(17.5, 6.0))
    fig.suptitle(
        "Sprint 03 — Monthly Revenue Trends by Country & International Export Share",
        fontsize=14,
        fontweight="bold",
    )

    # Left: Top Export Markets (exclude UK so export trajectories are clearly visible)
    export_cols = [c for c in pivot_df.columns if c not in ("United Kingdom", "Rest of World")]
    palette = sns.color_palette("tab10", n_colors=max(len(export_cols), 1))
    for col, color in zip(export_cols, palette):
        axes[0].plot(
            dates_p,
            pivot_df[col],
            marker="o",
            markersize=4,
            linewidth=2.0,
            label=col,
            color=color,
        )
    axes[0].set_title("Monthly Net Revenue Across Top Export Markets (£)", fontweight="bold")
    axes[0].set_xlabel("Month")
    axes[0].set_ylabel("Monthly Net Revenue (£)")
    axes[0].yaxis.set_major_formatter(mticker.StrMethodFormatter("£{x:,.0f}"))
    axes[0].xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    axes[0].tick_params(axis="x", rotation=30)
    axes[0].legend(loc="upper left", ncol=2, fontsize=8.5)

    # Right: International Export Share % Over Time
    axes[1].plot(
        dates_c,
        ch_monthly["international_share_pct"],
        color="#D97706",
        marker="s",
        markersize=5,
        linewidth=2.3,
        label="International Share (%)",
    )
    mean_share = float(ch_monthly["international_share_pct"].mean())
    axes[1].axhline(
        mean_share,
        color="#1E3A8A",
        linestyle="--",
        linewidth=1.5,
        label=f"Period Mean ({mean_share:.1f}%)",
    )
    axes[1].fill_between(
        dates_c,
        ch_monthly["international_share_pct"],
        color="#F59E0B",
        alpha=0.18,
    )
    axes[1].set_title("International (Non-UK) Share of Monthly Revenue (%)", fontweight="bold")
    axes[1].set_xlabel("Month")
    axes[1].set_ylabel("International Revenue Share (%)")
    axes[1].yaxis.set_major_formatter(mticker.PercentFormatter())
    axes[1].xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    axes[1].tick_params(axis="x", rotation=30)
    axes[1].legend(loc="upper left")

    fig.subplots_adjust(wspace=0.22, top=0.88)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_spend_vs_frequency_quadrant(
    country_df: pd.DataFrame,
    min_customers: int = 3,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart 5: Strategic Quadrant — Customer Purchasing Frequency vs. Customer Spending (ARPU £)."""
    sns.set_theme(style="whitegrid", context="notebook")
    sub = country_df[country_df["identified_customers"] >= min_customers].copy()
    if sub.empty:
        sub = country_df[country_df["identified_customers"] >= 1].copy()

    fig, ax = plt.subplots(figsize=(13.5, 7.2))
    sizes = np.clip(np.sqrt(sub["net_revenue_gbp"].clip(lower=100)) * 2.2, 60, 1400)

    scatter = ax.scatter(
        sub["mean_orders_per_customer"],
        sub["mean_spend_per_customer_gbp"],
        s=sizes,
        c=sub["aov_gbp"],
        cmap="viridis",
        alpha=0.85,
        edgecolors="black",
        linewidths=0.8,
    )
    cbar = fig.colorbar(scatter, ax=ax)
    cbar.set_label("Average Order Value — AOV (£)", fontweight="bold")

    med_freq = float(sub["mean_orders_per_customer"].median())
    med_spend = float(sub["mean_spend_per_customer_gbp"].median())
    ax.axvline(med_freq, color="#64748B", linestyle="--", linewidth=1.2, label=f"Median Frequency ({med_freq:.1f} orders)")
    ax.axhline(med_spend, color="#94A3B8", linestyle=":", linewidth=1.2, label=f"Median Spend (£{med_spend:,.0f})")

    for _, row in sub.iterrows():
        ax.annotate(
            row["country"],
            (row["mean_orders_per_customer"], row["mean_spend_per_customer_gbp"]),
            xytext=(6, 4),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold" if row["revenue_rank"] <= 10 else "normal",
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title(
        f"Sprint 03 — Strategic Country Matrix: Purchasing Frequency vs. Customer Spending (Countries with >= {min_customers} Customers)",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel("Mean Active Orders per Identified Customer (Log10 Scale)")
    ax.set_ylabel("Mean Net Revenue per Identified Customer — ARPU (£, Log10 Scale)")
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("£{x:,.0f}"))
    ax.legend(loc="lower right")

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def generate_country_observations(
    metrics: dict[str, Any],
    rankings: dict[str, pd.DataFrame],
    monthly_summary: dict[str, Any],
) -> list[str]:
    """Generate deterministic, insight-dense observations for Sprint 03 Part 7 Country Analysis."""
    cdf = metrics["country_summary"]
    ch = metrics["channel_comparison"].set_index("market_channel")
    uk = ch.loc["United Kingdom (Domestic)"]
    intl = ch.loc["International (Export)"]

    top_rev = rankings["top10_revenue"]
    top_spend = rankings["top10_high_spending"]
    top_freq = rankings["top10_high_frequency"]

    top2_intl = top_rev[top_rev["country"] != "United Kingdom"].head(2)
    c1, c2 = top2_intl.iloc[0], top2_intl.iloc[1]
    hs1 = top_spend.iloc[0]
    hf1 = top_freq.iloc[0]

    top10_share = float(top_rev["revenue_share_pct"].sum())
    ch_m = monthly_summary["uk_vs_intl_monthly"]
    peak_intl_row = ch_m.loc[ch_m["international_share_pct"].idxmax()]

    return [
        (
            f"1. Geographic Reach & Domestic Concentration: The dataset spans {metrics['unique_countries_all']} unique countries "
            f"({metrics['unique_countries_active']} with active net-positive sales). The United Kingdom anchors domestic performance "
            f"with £{uk['net_revenue_gbp']:,.2f} ({uk['revenue_share_pct']:.2f}% of net revenue) across {int(uk['identified_customers']):,} "
            f"identified customers, while {int(intl['countries_count'])} international markets contribute £{intl['net_revenue_gbp']:,.2f} "
            f"({intl['revenue_share_pct']:.2f}%)."
        ),
        (
            f"2. Top Export Powerhouses & Top-10 Pareto Dominance: The Top 10 countries collectively generate {top10_share:.2f}% "
            f"of global net revenue. Outside the UK, {c1['country']} (#{int(c1['revenue_rank'])}: £{c1['net_revenue_gbp']:,.2f}, "
            f"{c1['revenue_share_pct']:.2f}%) and {c2['country']} (#{int(c2['revenue_rank'])}: £{c2['net_revenue_gbp']:,.2f}, "
            f"{c2['revenue_share_pct']:.2f}%) lead international sales."
        ),
        (
            f"3. Wholesale Export Basket Dynamics (UK vs. International): International orders exhibit a dramatically larger basket "
            f"profile than domestic UK orders—International AOV reaches £{intl['aov_gbp']:,.2f} ({intl['units_per_order']:.1f} units/order) "
            f"compared to UK AOV of £{uk['aov_gbp']:,.2f} ({uk['units_per_order']:.1f} units/order), reflecting cross-border B2B bulk restocking."
        ),
        (
            f"4. High-Spending vs. High-Frequency Countries: Among markets with >=3 identified customers, {hs1['country']} leads "
            f"customer spending at £{hs1['mean_spend_per_customer_gbp']:,.2f} ARPU (AOV £{hs1['aov_gbp']:,.2f}), whereas "
            f"{hf1['country']} leads purchasing frequency at {hf1['mean_orders_per_customer']:.2f} active orders per customer "
            f"({hf1['repeat_customer_rate_pct']:.1f}% repeat customer rate)."
        ),
        (
            f"5. International Revenue Seasonality: International export share averages {ch_m['international_share_pct'].mean():.2f}% "
            f"of monthly revenue and peaked in {peak_intl_row['year_month']} at {peak_intl_row['international_share_pct']:.2f}% "
            f"(£{peak_intl_row['International']:,.2f}), demonstrating strong Q4/holiday cross-border demand expansion."
        ),
    ]


def render_country_markdown_report(
    metrics: dict[str, Any],
    rankings: dict[str, pd.DataFrame],
    monthly_summary: dict[str, Any],
    observations: list[str],
) -> str:
    """Render structured Markdown report for Sprint 03 Part 7 Country Analysis."""
    lines = [
        "# Sprint 03 (Part 7) — Country & Geographic Market Analysis Report",
        "",
        f"- **Generated (UTC):** `{datetime.now(timezone.utc).isoformat()}`",
        f"- **Total Unique Countries (All Clean Rows):** `{metrics['unique_countries_all']}`",
        f"- **Total Unique Countries (Active Net-Positive Sales):** `{metrics['unique_countries_active']}`",
        "",
        "## 1. Domestic (United Kingdom) vs. International (Export) Purchasing Behaviour",
        "",
        "| Market Channel | Countries | Identified Customers | Active Invoices | Net Units | Net Revenue (£) | Revenue Share | Mean AOV (£) | Median Order (£) | Units / Order | Orders / Cust | Spend / Cust (£) | Cancel Rate |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in metrics["channel_comparison"].iterrows():
        lines.append(
            f"| {r['market_channel']} | {int(r['countries_count'])} | {int(r['identified_customers']):,} | "
            f"{int(r['active_invoices']):,} | {int(r['net_units']):,} | £{r['net_revenue_gbp']:,.2f} | "
            f"{r['revenue_share_pct']:.2f}% | £{r['aov_gbp']:,.2f} | £{r['median_order_value_gbp']:,.2f} | "
            f"{r['units_per_order']:.1f} | {r['orders_per_customer']:.2f} | £{r['spend_per_customer_gbp']:,.2f} | "
            f"{r['cancel_rate_pct']:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## 2. Top 10 Countries by Net Revenue (£)",
            "",
            "| Rev Rank | Vol Rank | Country | Identified Customers | Active Invoices | Net Units | Net Revenue (£) | Share % | Cum. Share % | AOV (£) | Units / Order |",
            "| ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for _, r in rankings["top10_revenue"].iterrows():
        lines.append(
            f"| {int(r['revenue_rank'])} | {int(r['volume_rank'])} | {r['country']} | "
            f"{int(r['identified_customers']):,} | {int(r['active_invoices']):,} | {int(r['net_units']):,} | "
            f"£{r['net_revenue_gbp']:,.2f} | {r['revenue_share_pct']:.2f}% | {r['cumulative_revenue_share_pct']:.2f}% | "
            f"£{r['aov_gbp']:,.2f} | {r['units_per_order']:.1f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Top 10 Countries by Purchase Volume (Net Units)",
            "",
            "| Vol Rank | Rev Rank | Country | Net Units | Volume Share % | Net Revenue (£) | Avg Unit Price (£) | Units / Order |",
            "| ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for _, r in rankings["top10_volume"].iterrows():
        lines.append(
            f"| {int(r['volume_rank'])} | {int(r['revenue_rank'])} | {r['country']} | "
            f"{int(r['net_units']):,} | {r['volume_share_pct']:.2f}% | £{r['net_revenue_gbp']:,.2f} | "
            f"£{r['avg_unit_price_gbp']:.2f} | {r['units_per_order']:.1f} |"
        )

    lines.extend(
        [
            "",
            "## 4. Top 10 Countries by High Customer Spending (ARPU, >= 3 Customers)",
            "",
            "| Country | Identified Customers | Mean Spend / Customer (£) | Median Spend / Customer (£) | Mean AOV (£) | Total Net Revenue (£) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for _, r in rankings["top10_high_spending"].iterrows():
        lines.append(
            f"| {r['country']} | {int(r['identified_customers']):,} | £{r['mean_spend_per_customer_gbp']:,.2f} | "
            f"£{r['median_spend_per_customer_gbp']:,.2f} | £{r['aov_gbp']:,.2f} | £{r['net_revenue_gbp']:,.2f} |"
        )

    lines.extend(
        [
            "",
            "## 5. Top 10 Countries by High Purchasing Frequency (>= 3 Customers)",
            "",
            "| Country | Identified Customers | Mean Orders / Customer | Median Orders / Customer | Repeat Customer Rate % | Active Invoices |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for _, r in rankings["top10_high_frequency"].iterrows():
        lines.append(
            f"| {r['country']} | {int(r['identified_customers']):,} | {r['mean_orders_per_customer']:.2f} | "
            f"{r['median_orders_per_customer']:.1f} | {r['repeat_customer_rate_pct']:.1f}% | {int(r['active_invoices']):,} |"
        )

    lines.extend(
        [
            "",
            "## 6. Monthly Seasonality Summary Across Top 10 Revenue Countries",
            "",
            "| Country | Active Months | Total Net Revenue (£) | Mean Monthly Revenue (£) | Peak Month | Peak Month Revenue (£) |",
            "| :--- | ---: | ---: | ---: | :--- | ---: |",
        ]
    )
    for _, r in monthly_summary["top10_country_seasonality"].iterrows():
        lines.append(
            f"| {r['country']} | {int(r['active_months'])} | £{r['total_net_revenue_gbp']:,.2f} | "
            f"£{r['mean_monthly_revenue_gbp']:,.2f} | `{r['peak_month']}` | £{r['peak_month_revenue_gbp']:,.2f} |"
        )

    lines.extend(
        [
            "",
            "## 7. Documented Country Analysis Observations",
            "",
        ]
    )
    for obs in observations:
        lines.append(f"- {obs}")
    lines.append("")
    return "\n".join(lines)


def run_country_analysis_pipeline(
    processed_dir: str | Path = "data/processed",
    report_dir: str | Path = "reports",
    close_figures: bool = True,
) -> dict[str, Path]:
    """Execute complete Sprint 03 Part 7 Country Analysis pipeline and persist outputs."""
    proc_dir = Path(processed_dir)
    rep_dir = Path(report_dir)
    fig_dir = rep_dir / "figures" / "sprint03"
    fig_dir.mkdir(parents=True, exist_ok=True)

    clean_df = load_clean_transactions(proc_dir)
    metrics = build_country_metrics(clean_df)
    rankings = summarize_country_rankings(metrics["country_summary"], min_customers_for_rate=3)
    monthly_summary = build_country_monthly_trends(clean_df, top_n_countries=6)
    observations = generate_country_observations(metrics, rankings, monthly_summary)

    paths = {
        "country_summary_parquet": proc_dir / "country_summary.parquet",
        "country_monthly_parquet": proc_dir / "country_monthly_revenue.parquet",
        "fig_top10_rev_vol": fig_dir / "ctry_01_top10_revenue_and_volume.png",
        "fig_cust_inv_dist": fig_dir / "ctry_02_customer_and_order_distribution.png",
        "fig_behavior_comp": fig_dir / "ctry_03_purchasing_behavior_comparison.png",
        "fig_monthly_trends": fig_dir / "ctry_04_monthly_revenue_trends_by_country.png",
        "fig_spend_freq_quadrant": fig_dir / "ctry_05_high_spend_vs_frequency_quadrant.png",
        "report_json": rep_dir / "sprint03_country_analysis.json",
        "report_md": rep_dir / "sprint03_country_analysis.md",
    }

    metrics["country_summary"].to_parquet(paths["country_summary_parquet"], index=False)
    monthly_summary["country_monthly_revenue"].to_parquet(paths["country_monthly_parquet"], index=False)

    f1 = plot_top10_revenue_and_volume(rankings, paths["fig_top10_rev_vol"])
    f2 = plot_customer_and_invoice_distribution(metrics["country_summary"], paths["fig_cust_inv_dist"])
    f3 = plot_purchasing_behavior_comparison(rankings, paths["fig_behavior_comp"])
    f4 = plot_monthly_country_trends(monthly_summary, paths["fig_monthly_trends"])
    f5 = plot_spend_vs_frequency_quadrant(metrics["country_summary"], 3, paths["fig_spend_freq_quadrant"])
    if close_figures:
        for fig in (f1, f2, f3, f4, f5):
            plt.close(fig)

    json_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "unique_countries_all": metrics["unique_countries_all"],
        "unique_countries_active": metrics["unique_countries_active"],
        "country_list": metrics["country_list"],
        "channel_comparison": metrics["channel_comparison"].to_dict(orient="records"),
        "country_summary": metrics["country_summary"].to_dict(orient="records"),
        "top10_revenue": rankings["top10_revenue"].to_dict(orient="records"),
        "top10_volume": rankings["top10_volume"].to_dict(orient="records"),
        "top10_high_spending": rankings["top10_high_spending"].to_dict(orient="records"),
        "top10_high_frequency": rankings["top10_high_frequency"].to_dict(orient="records"),
        "top10_country_seasonality": monthly_summary["top10_country_seasonality"].to_dict(orient="records"),
        "uk_vs_intl_monthly": monthly_summary["uk_vs_intl_monthly"].to_dict(orient="records"),
        "documented_observations": observations,
    }

    paths["report_json"].write_text(json.dumps(json_payload, indent=2, default=str), encoding="utf-8")
    paths["report_md"].write_text(
        render_country_markdown_report(metrics, rankings, monthly_summary, observations),
        encoding="utf-8",
    )

    logger.info("Sprint 03 Part 7 Country Analysis complete. Artifacts written to %s", rep_dir)
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Sprint 03 Part 7 Country Analysis.")
    parser.add_argument("--processed-dir", type=str, default="data/processed")
    parser.add_argument("--report-dir", type=str, default="reports")
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()
    run_country_analysis_pipeline(
        processed_dir=args.processed_dir,
        report_dir=args.report_dir,
    )
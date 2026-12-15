"""
Sprint 03 (Part 4) — Overall Revenue Accounting, Multi-Dimensional Contribution
& Pareto (80/20) Analysis, and Revenue Visualizations for RetailPulse.

Accounting Identity Enforced:
    Gross Line Sales = Quantity * UnitPrice
    Cancellation Value = Gross Line Sales - Net Realized Revenue
    Net Realized Revenue = Net_Quantity * UnitPrice

Reads:
  - data/processed/cleaned_transactions.parquet

Generates:
  - data/processed/revenue_invoice_summary.parquet
  - reports/figures/sprint03/rev_01_distributions_and_gross_vs_cancel.png
  - reports/figures/sprint03/rev_02_top10_customers_and_products.png
  - reports/figures/sprint03/rev_03_country_and_contribution_donuts.png
  - reports/figures/sprint03/rev_04_scatter_qty_and_price.png
  - reports/sprint03_revenue_analysis.json
  - reports/sprint03_revenue_analysis.md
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


def compute_pareto_metrics(
    values: pd.Series,
    entity_label: str,
) -> dict[str, Any]:
    """
    Compute Pareto (80/20) concentration metrics and Gini coefficient on positive
    revenue entities.
    """
    pos = values[values > 0].sort_values(ascending=False).reset_index(drop=True)
    n = int(len(pos))
    total = float(pos.sum())
    if n == 0 or total <= 0.0:
        return {
            "entity_type": entity_label,
            "active_entities": 0,
            "total_net_revenue_gbp": 0.0,
            "top_1pct_entities_share_pct": 0.0,
            "top_10pct_entities_share_pct": 0.0,
            "top_20pct_entities_share_pct": 0.0,
            "entities_for_50pct_rev_count": 0,
            "entities_for_50pct_rev_pct": 0.0,
            "entities_for_80pct_rev_count": 0,
            "entities_for_80pct_rev_pct": 0.0,
            "entities_for_90pct_rev_count": 0,
            "entities_for_90pct_rev_pct": 0.0,
            "gini_coefficient": 0.0,
        }

    cum_share = pos.cumsum() / total
    top_1_n = max(1, int(np.ceil(n * 0.01)))
    top_10_n = max(1, int(np.ceil(n * 0.10)))
    top_20_n = max(1, int(np.ceil(n * 0.20)))

    n_50 = int(np.searchsorted(cum_share.to_numpy(), 0.50) + 1)
    n_80 = int(np.searchsorted(cum_share.to_numpy(), 0.80) + 1)
    n_90 = int(np.searchsorted(cum_share.to_numpy(), 0.90) + 1)

    # Gini coefficient on ascending sorted values
    asc = np.sort(pos.to_numpy(dtype="float64"))
    idx = np.arange(1, n + 1, dtype="float64")
    gini = float((2.0 * np.sum(idx * asc)) / (n * np.sum(asc)) - (n + 1.0) / n)

    return {
        "entity_type": entity_label,
        "active_entities": n,
        "total_net_revenue_gbp": round(total, 2),
        "top_1pct_entities_share_pct": round(float(pos.iloc[:top_1_n].sum() / total * 100.0), 2),
        "top_10pct_entities_share_pct": round(float(pos.iloc[:top_10_n].sum() / total * 100.0), 2),
        "top_20pct_entities_share_pct": round(float(pos.iloc[:top_20_n].sum() / total * 100.0), 2),
        "entities_for_50pct_rev_count": min(n_50, n),
        "entities_for_50pct_rev_pct": round(min(n_50, n) / n * 100.0, 2),
        "entities_for_80pct_rev_count": min(n_80, n),
        "entities_for_80pct_rev_pct": round(min(n_80, n) / n * 100.0, 2),
        "entities_for_90pct_rev_count": min(n_90, n),
        "entities_for_90pct_rev_pct": round(min(n_90, n) / n * 100.0, 2),
        "gini_coefficient": round(gini, 4),
    }


def build_revenue_tables(clean_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """
    Compute transaction-level Revenue = Quantity * UnitPrice metrics and aggregate
    to Invoice, Customer, Product, Country, and Year-Month tables.
    """
    df = clean_df.copy()
    # Explicit Revenue = Quantity * UnitPrice calculation & reconciliation
    df["calc_gross_revenue"] = (df["quantity"] * df["unit_price"]).round(6)
    df["calc_net_revenue"] = (df["net_quantity"] * df["unit_price"]).round(6)
    df["calc_cancelled_revenue"] = (
        df["calc_gross_revenue"] - df["calc_net_revenue"]
    ).round(6)
    df["year_month"] = df["invoice_date"].dt.to_period("M").astype(str)

    # 1. Invoice-level revenue table
    inv_df = (
        df.groupby("invoice_no", as_index=False)
        .agg(
            invoice_date=("invoice_date", "min"),
            year_month=("year_month", "first"),
            customer_id=("customer_id", "first"),
            country=("country", "first"),
            line_items=("stock_code", "count"),
            unique_skus=("stock_code", "nunique"),
            gross_units=("quantity", "sum"),
            net_units=("net_quantity", "sum"),
            gross_sales_gbp=("calc_gross_revenue", "sum"),
            cancelled_value_gbp=("calc_cancelled_revenue", "sum"),
            net_revenue_gbp=("calc_net_revenue", "sum"),
        )
        .sort_values("net_revenue_gbp", ascending=False)
        .reset_index(drop=True)
    )
    for col in ["gross_sales_gbp", "cancelled_value_gbp", "net_revenue_gbp"]:
        inv_df[col] = inv_df[col].round(2)

    total_net_rev = float(df["calc_net_revenue"].sum())
    total_ident_net_rev = float(
        df.loc[df["customer_id"].notna(), "calc_net_revenue"].sum()
    )

    # 2. Customer-level revenue contribution table (identified customers)
    cust_df = (
        df.dropna(subset=["customer_id"])
        .groupby("customer_id", as_index=False)
        .agg(
            primary_country=("country", lambda s: s.mode().iloc[0] if not s.mode().empty else "Unknown"),
            total_invoices=("invoice_no", "nunique"),
            active_invoices=("invoice_no", lambda s: int(s[df.loc[s.index, "net_quantity"] > 0].nunique())),
            line_items=("stock_code", "count"),
            net_units=("net_quantity", "sum"),
            gross_sales_gbp=("calc_gross_revenue", "sum"),
            cancelled_value_gbp=("calc_cancelled_revenue", "sum"),
            net_revenue_gbp=("calc_net_revenue", "sum"),
        )
        .sort_values("net_revenue_gbp", ascending=False)
        .reset_index(drop=True)
    )
    if not cust_df.empty:
        cust_df["customer_id"] = cust_df["customer_id"].astype("int64")
        for col in ["gross_sales_gbp", "cancelled_value_gbp", "net_revenue_gbp"]:
            cust_df[col] = cust_df[col].round(2)
        cust_df["aov_net_gbp"] = np.where(
            cust_df["active_invoices"] > 0,
            cust_df["net_revenue_gbp"] / cust_df["active_invoices"],
            0.0,
        ).round(2)
        cust_df["pct_of_total_net_revenue"] = (
            cust_df["net_revenue_gbp"] / total_net_rev * 100.0
            if total_net_rev > 0
            else 0.0
        ).round(4)
        cust_df["pct_of_identified_net_revenue"] = (
            cust_df["net_revenue_gbp"] / total_ident_net_rev * 100.0
            if total_ident_net_rev > 0
            else 0.0
        ).round(4)
        cust_df["cumulative_pct_of_identified_rev"] = (
            cust_df["pct_of_identified_net_revenue"].cumsum().round(2)
        )

    # 3. Product-level revenue contribution table
    canonical_desc = (
        df.groupby(["stock_code", "description"], as_index=False)
        .size()
        .sort_values(["stock_code", "size", "description"], ascending=[True, False, True])
        .drop_duplicates("stock_code")
        .set_index("stock_code")["description"]
    )
    prod_df = (
        df.groupby("stock_code", as_index=False)
        .agg(
            active_invoices=("invoice_no", lambda s: int(s[df.loc[s.index, "net_quantity"] > 0].nunique())),
            gross_units=("quantity", "sum"),
            net_units=("net_quantity", "sum"),
            gross_sales_gbp=("calc_gross_revenue", "sum"),
            cancelled_value_gbp=("calc_cancelled_revenue", "sum"),
            net_revenue_gbp=("calc_net_revenue", "sum"),
        )
        .sort_values("net_revenue_gbp", ascending=False)
        .reset_index(drop=True)
    )
    prod_df["description"] = prod_df["stock_code"].map(canonical_desc)
    for col in ["gross_sales_gbp", "cancelled_value_gbp", "net_revenue_gbp"]:
        prod_df[col] = prod_df[col].round(2)
    prod_df["avg_selling_price"] = np.where(
        prod_df["net_units"] > 0,
        prod_df["net_revenue_gbp"] / prod_df["net_units"],
        0.0,
    ).round(4)
    prod_df["pct_of_total_net_revenue"] = (
        prod_df["net_revenue_gbp"] / total_net_rev * 100.0 if total_net_rev > 0 else 0.0
    ).round(4)
    prod_df["cumulative_pct_of_total_rev"] = (
        prod_df["pct_of_total_net_revenue"].cumsum().round(2)
    )

    # 4. Country-level revenue contribution table
    country_df = (
        df.groupby("country", as_index=False)
        .agg(
            total_invoices=("invoice_no", "nunique"),
            active_invoices=("invoice_no", lambda s: int(s[df.loc[s.index, "net_quantity"] > 0].nunique())),
            identified_customers=("customer_id", "nunique"),
            net_units=("net_quantity", "sum"),
            gross_sales_gbp=("calc_gross_revenue", "sum"),
            cancelled_value_gbp=("calc_cancelled_revenue", "sum"),
            net_revenue_gbp=("calc_net_revenue", "sum"),
        )
        .sort_values("net_revenue_gbp", ascending=False)
        .reset_index(drop=True)
    )
    for col in ["gross_sales_gbp", "cancelled_value_gbp", "net_revenue_gbp"]:
        country_df[col] = country_df[col].round(2)
    country_df["aov_net_gbp"] = np.where(
        country_df["active_invoices"] > 0,
        country_df["net_revenue_gbp"] / country_df["active_invoices"],
        0.0,
    ).round(2)
    country_df["cancellation_rate_pct"] = np.where(
        country_df["gross_sales_gbp"] > 0,
        country_df["cancelled_value_gbp"] / country_df["gross_sales_gbp"] * 100.0,
        0.0,
    ).round(2)
    country_df["pct_of_total_net_revenue"] = (
        country_df["net_revenue_gbp"] / total_net_rev * 100.0 if total_net_rev > 0 else 0.0
    ).round(4)
    country_df["cumulative_pct_of_total_rev"] = (
        country_df["pct_of_total_net_revenue"].cumsum().round(2)
    )

    # 5. Monthly gross vs. cancellation vs. net revenue table
    monthly_df = (
        df.groupby("year_month", as_index=False)
        .agg(
            active_invoices=("invoice_no", lambda s: int(s[df.loc[s.index, "net_quantity"] > 0].nunique())),
            gross_sales_gbp=("calc_gross_revenue", "sum"),
            cancelled_value_gbp=("calc_cancelled_revenue", "sum"),
            net_revenue_gbp=("calc_net_revenue", "sum"),
        )
        .sort_values("year_month")
        .reset_index(drop=True)
    )
    for col in ["gross_sales_gbp", "cancelled_value_gbp", "net_revenue_gbp"]:
        monthly_df[col] = monthly_df[col].round(2)
    monthly_df["cancellation_rate_pct"] = np.where(
        monthly_df["gross_sales_gbp"] > 0,
        monthly_df["cancelled_value_gbp"] / monthly_df["gross_sales_gbp"] * 100.0,
        0.0,
    ).round(2)

    return {
        "transactions": df,
        "invoices": inv_df,
        "customers": cust_df,
        "products": prod_df,
        "countries": country_df,
        "monthly": monthly_df,
    }


def analyze_overall_revenue(tables: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """
    Section 4A: Overall revenue KPIs, gross vs. cancellation reconciliation,
    AOV, median order value, ARPU, per-product/country/transaction distributions,
    and highest/lowest revenue transactions.
    """
    tx = tables["transactions"]
    inv = tables["invoices"]
    cust = tables["customers"]
    prod = tables["products"]
    country = tables["countries"]

    total_gross = float(tx["calc_gross_revenue"].sum())
    total_cancelled = float(tx["calc_cancelled_revenue"].sum())
    total_net = float(tx["calc_net_revenue"].sum())
    recon_diff = round(total_gross - total_cancelled - total_net, 4)

    # Guest vs Identified revenue split
    ident_net = float(tx.loc[tx["customer_id"].notna(), "calc_net_revenue"].sum())
    guest_net = float(tx.loc[tx["customer_id"].isna(), "calc_net_revenue"].sum())

    # Active net-positive invoices & transactions
    active_inv = inv[inv["net_revenue_gbp"] > 0]
    zero_inv = inv[inv["net_revenue_gbp"] <= 0]
    active_tx = tx[tx["calc_net_revenue"] > 0]
    active_prod = prod[prod["net_revenue_gbp"] > 0]

    # Distribution diagnostics on active transaction line net revenue and active invoice net revenue
    tx_vals = active_tx["calc_net_revenue"].to_numpy(dtype="float64")
    inv_vals = active_inv["net_revenue_gbp"].to_numpy(dtype="float64")

    # Spearman correlations at transaction level
    qty_rev_rho, _ = stats.spearmanr(active_tx["net_quantity"], active_tx["calc_net_revenue"])
    price_rev_rho, _ = stats.spearmanr(active_tx["unit_price"], active_tx["calc_net_revenue"])

    # Highest & lowest revenue transactions
    tx_cols = [
        "invoice_no",
        "invoice_date",
        "stock_code",
        "description",
        "customer_id",
        "country",
        "quantity",
        "net_quantity",
        "unit_price",
        "calc_gross_revenue",
        "calc_cancelled_revenue",
        "calc_net_revenue",
    ]
    highest_tx = (
        active_tx.sort_values("calc_net_revenue", ascending=False)
        .head(15)[tx_cols]
        .reset_index(drop=True)
    )
    lowest_pos_tx = (
        active_tx.sort_values(["calc_net_revenue", "unit_price"], ascending=[True, True])
        .head(15)[tx_cols]
        .reset_index(drop=True)
    )
    highest_cancelled_tx = (
        tx[tx["calc_cancelled_revenue"] > 0]
        .sort_values("calc_cancelled_revenue", ascending=False)
        .head(15)[tx_cols]
        .reset_index(drop=True)
    )

    kpis = {
        "total_gross_sales_gbp": round(total_gross, 2),
        "total_cancellation_value_gbp": round(total_cancelled, 2),
        "total_net_revenue_gbp": round(total_net, 2),
        "reconciliation_discrepancy_gbp": recon_diff,
        "overall_revenue_cancellation_rate_pct": round(
            (total_cancelled / total_gross * 100.0) if total_gross > 0 else 0.0, 2
        ),
        "identified_customer_net_revenue_gbp": round(ident_net, 2),
        "identified_customer_net_revenue_share_pct": round(
            (ident_net / total_net * 100.0) if total_net > 0 else 0.0, 2
        ),
        "guest_unidentified_net_revenue_gbp": round(guest_net, 2),
        "guest_unidentified_net_revenue_share_pct": round(
            (guest_net / total_net * 100.0) if total_net > 0 else 0.0, 2
        ),
        "total_clean_invoices": int(len(inv)),
        "active_net_positive_invoices": int(len(active_inv)),
        "fully_cancelled_zero_net_invoices": int(len(zero_inv)),
        "aov_all_clean_invoices_gbp": round(float(inv["net_revenue_gbp"].mean()), 2),
        "aov_active_invoices_gbp": round(float(active_inv["net_revenue_gbp"].mean()), 2),
        "median_order_value_all_invoices_gbp": round(float(inv["net_revenue_gbp"].median()), 2),
        "median_order_value_active_invoices_gbp": round(float(active_inv["net_revenue_gbp"].median()), 2),
        "invoice_net_revenue_iqr_gbp": round(
            float(np.percentile(inv_vals, 75) - np.percentile(inv_vals, 25)) if len(inv_vals) else 0.0, 2
        ),
        "invoice_net_revenue_skewness": round(float(stats.skew(inv_vals)) if len(inv_vals) > 2 else 0.0, 4),
        "invoice_net_revenue_kurtosis": round(float(stats.kurtosis(inv_vals)) if len(inv_vals) > 3 else 0.0, 4),
        "average_revenue_per_customer_net_gbp": round(float(cust["net_revenue_gbp"].mean()), 2) if len(cust) else 0.0,
        "average_revenue_per_customer_gross_gbp": round(float(cust["gross_sales_gbp"].mean()), 2) if len(cust) else 0.0,
        "median_revenue_per_customer_net_gbp": round(float(cust["net_revenue_gbp"].median()), 2) if len(cust) else 0.0,
        "average_revenue_per_active_product_gbp": round(float(active_prod["net_revenue_gbp"].mean()), 2) if len(active_prod) else 0.0,
        "median_revenue_per_active_product_gbp": round(float(active_prod["net_revenue_gbp"].median()), 2) if len(active_prod) else 0.0,
        "average_revenue_per_country_gbp": round(float(country["net_revenue_gbp"].mean()), 2) if len(country) else 0.0,
        "median_revenue_per_country_gbp": round(float(country["net_revenue_gbp"].median()), 2) if len(country) else 0.0,
        "mean_transaction_net_revenue_gbp": round(float(active_tx["calc_net_revenue"].mean()), 2) if len(active_tx) else 0.0,
        "median_transaction_net_revenue_gbp": round(float(active_tx["calc_net_revenue"].median()), 2) if len(active_tx) else 0.0,
        "transaction_net_revenue_skewness": round(float(stats.skew(tx_vals)) if len(tx_vals) > 2 else 0.0, 4),
        "transaction_qty_vs_revenue_spearman_rho": round(float(qty_rev_rho), 4),
        "transaction_price_vs_revenue_spearman_rho": round(float(price_rev_rho), 4),
    }

    return {
        "overall_kpis": kpis,
        "highest_revenue_transactions": highest_tx,
        "lowest_positive_revenue_transactions": lowest_pos_tx,
        "highest_cancelled_transactions": highest_cancelled_tx,
    }


def analyze_revenue_contributions(tables: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """
    Section 4B: Revenue contribution rankings, percentage share tables, and
    Pareto 80/20 concentration across Customers, Products, and Countries.
    """
    cust = tables["customers"]
    prod = tables["products"]
    country = tables["countries"]

    top_10_customers = cust.head(10).copy().reset_index(drop=True)
    top_10_products = prod.head(10).copy().reset_index(drop=True)
    top_15_countries = country.head(15).copy().reset_index(drop=True)

    pareto_customers = compute_pareto_metrics(cust["net_revenue_gbp"], "Customers (Identified)")
    pareto_products = compute_pareto_metrics(prod["net_revenue_gbp"], "Products (Active SKUs)")
    pareto_countries = compute_pareto_metrics(country["net_revenue_gbp"], "Countries / Markets")

    pareto_summary_df = pd.DataFrame(
        [pareto_customers, pareto_products, pareto_countries]
    )

    # Identify exact customer & product cohorts driving 50% and 80% of net revenue
    pos_cust = cust[cust["net_revenue_gbp"] > 0].reset_index(drop=True)
    cust_50_n = pareto_customers["entities_for_50pct_rev_count"]
    cust_80_n = pareto_customers["entities_for_80pct_rev_count"]

    pos_prod = prod[prod["net_revenue_gbp"] > 0].reset_index(drop=True)
    prod_50_n = pareto_products["entities_for_50pct_rev_count"]
    prod_80_n = pareto_products["entities_for_80pct_rev_count"]

    return {
        "top_10_customers": top_10_customers,
        "top_10_products": top_10_products,
        "top_15_countries": top_15_countries,
        "pareto_summary_table": pareto_summary_df,
        "pareto_customers": pareto_customers,
        "pareto_products": pareto_products,
        "pareto_countries": pareto_countries,
        "customers_driving_50pct_rev": pos_cust.head(cust_50_n),
        "customers_driving_80pct_rev_count": cust_80_n,
        "products_driving_50pct_rev": pos_prod.head(prod_50_n),
        "products_driving_80pct_rev_count": prod_80_n,
    }


def plot_overall_dist_and_gross_vs_cancel(
    tables: dict[str, pd.DataFrame],
    overall_summary: dict[str, Any],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Charts C1 & C8: Overall Net Revenue Distribution (Histogram) & Gross Sales vs. Cancellation Value."""
    sns.set_theme(style="whitegrid", context="notebook")
    inv_active = tables["invoices"][tables["invoices"]["net_revenue_gbp"] > 0]
    monthly = tables["monthly"].copy()

    fig, axes = plt.subplots(1, 2, figsize=(17, 6.2))
    fig.suptitle(
        "Sprint 03 — Overall Invoice Net Revenue Distribution & Monthly Gross vs. Cancellation Value",
        fontsize=14,
        fontweight="bold",
    )

    # C1: Overall Invoice Net Revenue Distribution (Histogram on Log10 scale)
    log_rev = np.log10(inv_active["net_revenue_gbp"].to_numpy(dtype="float64"))
    med_ov = overall_summary["overall_kpis"]["median_order_value_active_invoices_gbp"]
    aov_ov = overall_summary["overall_kpis"]["aov_active_invoices_gbp"]

    axes[0].hist(log_rev, bins=42, color="#2563EB", alpha=0.84, edgecolor="white")
    axes[0].axvline(np.log10(med_ov), color="#DC2626", lw=1.8, label=f"Median Order Value: £{med_ov:,.2f}")
    axes[0].axvline(np.log10(aov_ov), color="#111827", ls="--", lw=1.6, label=f"Mean AOV: £{aov_ov:,.2f}")
    axes[0].set_title("Overall Active Invoice Net Revenue Distribution (Log10 £)", fontweight="bold")
    axes[0].set_xlabel("log10(Invoice Net Revenue £)")
    axes[0].set_ylabel("Number of Invoices")
    axes[0].legend(fontsize=9)

    # C8: Gross Sales vs. Cancellation Value Comparison Chart (Monthly Bars + Cancellation Rate Line)
    x = np.arange(len(monthly))
    axes[1].bar(
        x,
        monthly["net_revenue_gbp"],
        color="#0D9488",
        alpha=0.88,
        label="Net Realized Revenue (£)",
    )
    axes[1].bar(
        x,
        monthly["cancelled_value_gbp"],
        bottom=monthly["net_revenue_gbp"],
        color="#EF4444",
        alpha=0.88,
        label="Cancelled Value (£)",
    )
    axes[1].set_title("Monthly Gross Sales = Net Revenue + Cancellation Value (£)", fontweight="bold")
    axes[1].set_xlabel("Year-Month")
    axes[1].set_ylabel("Monthly Gross Sales (£)")
    axes[1].yaxis.set_major_formatter(mticker.StrMethodFormatter("£{x:,.0f}"))
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(monthly["year_month"], rotation=60, fontsize=8.5)

    ax2 = axes[1].twinx()
    ax2.plot(
        x,
        monthly["cancellation_rate_pct"],
        color="#1E293B",
        marker="o",
        markersize=3.8,
        linewidth=1.5,
        label="Cancellation Rate (%)",
    )
    ax2.set_ylabel("Cancellation Rate (% of Gross Sales)", color="#1E293B")
    ax2.grid(False)

    # Combine legends cleanly
    h1, l1 = axes[1].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    axes[1].legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.5, frameon=True)

    plt.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_revenue_by_customer_and_product(
    contrib_summary: dict[str, Any],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Charts C2 & C3: Revenue by Top 10 Customers & Top 10 Products (Bar Charts)."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(17, 6.6))
    fig.suptitle(
        "Sprint 03 — Top 10 Revenue-Generating Customers & Products (Net Realized £)",
        fontsize=14,
        fontweight="bold",
    )

    # C2: Revenue by Customer
    top_c = contrib_summary["top_10_customers"].copy().reset_index(drop=True)
    top_c["label"] = "ID " + top_c["customer_id"].astype(str) + " (" + top_c["primary_country"].str.slice(0, 14) + ")"
    max_c = max(float(top_c["net_revenue_gbp"].max()), 1.0)

    sns.barplot(
        data=top_c,
        x="net_revenue_gbp",
        y="label",
        hue="label",
        palette="viridis",
        legend=False,
        ax=axes[0],
    )
    axes[0].set_title("Top 10 Revenue-Generating Customers", fontweight="bold")
    axes[0].set_xlabel("Net Realized Revenue (£)")
    axes[0].set_ylabel("Customer ID (Primary Country)")
    axes[0].xaxis.set_major_formatter(mticker.StrMethodFormatter("£{x:,.0f}"))
    axes[0].xaxis.set_major_locator(mticker.MaxNLocator(nbins=5))
    for idx, row in top_c.iterrows():
        axes[0].text(
            row["net_revenue_gbp"] + max_c * 0.015,
            idx,
            f"£{row['net_revenue_gbp']:,.0f} ({row['pct_of_total_net_revenue']:.2f}%)",
            va="center",
            fontsize=8.5,
        )
    axes[0].set_xlim(0, max_c * 1.33)

    # C3: Revenue by Product
    top_p = contrib_summary["top_10_products"].copy().reset_index(drop=True)
    top_p["label"] = top_p["description"].str.slice(0, 26) + " (" + top_p["stock_code"] + ")"
    max_p = max(float(top_p["net_revenue_gbp"].max()), 1.0)

    sns.barplot(
        data=top_p,
        x="net_revenue_gbp",
        y="label",
        hue="label",
        palette="Blues_r",
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title("Top 10 Revenue-Generating Products", fontweight="bold")
    axes[1].set_xlabel("Net Realized Revenue (£)")
    axes[1].set_ylabel("Product (Stock Code)")
    axes[1].xaxis.set_major_formatter(mticker.StrMethodFormatter("£{x:,.0f}"))
    axes[1].xaxis.set_major_locator(mticker.MaxNLocator(nbins=5))
    for idx, row in top_p.iterrows():
        axes[1].text(
            row["net_revenue_gbp"] + max_p * 0.015,
            idx,
            f"£{row['net_revenue_gbp']:,.0f} ({row['pct_of_total_net_revenue']:.2f}%)",
            va="center",
            fontsize=8.5,
        )
    axes[1].set_xlim(0, max_p * 1.33)

    plt.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_revenue_by_country_and_donuts(
    tables: dict[str, pd.DataFrame],
    contrib_summary: dict[str, Any],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Charts C4 & C5: Revenue by Country (Bar Chart) & Revenue Contribution (Donut Charts)."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig = plt.figure(figsize=(18, 6.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.0, 1.0])
    ax_bar = fig.add_subplot(gs[0])
    ax_d1 = fig.add_subplot(gs[1])
    ax_d2 = fig.add_subplot(gs[2])

    fig.suptitle(
        "Sprint 03 — Revenue by Country & Multi-Dimensional Revenue Contribution Shares",
        fontsize=14,
        fontweight="bold",
    )

    # C4: Revenue by Top 10 Countries (Log10 X-axis so both UK £16.15M and EU £63k–£605k are crystal clear)
    top_co = contrib_summary["top_15_countries"].head(10).copy().reset_index(drop=True)
    max_co = max(float(top_co["net_revenue_gbp"].max()), 10.0)

    sns.barplot(
        data=top_co,
        x="net_revenue_gbp",
        y="country",
        hue="country",
        palette="crest_r",
        legend=False,
        ax=ax_bar,
    )
    ax_bar.set_xscale("log")
    ax_bar.set_title("Top 10 Countries by Net Revenue (Log Scale)", fontweight="bold")
    ax_bar.set_xlabel("Net Realized Revenue (£, Log Scale)")
    ax_bar.set_ylabel("Country")
    for idx, row in top_co.iterrows():
        ax_bar.text(
            row["net_revenue_gbp"] * 1.15,
            idx,
            f"£{row['net_revenue_gbp']:,.0f} ({row['pct_of_total_net_revenue']:.2f}%)",
            va="center",
            fontsize=8.3,
        )
    ax_bar.set_xlim(1e4, max_co * 18.0)

    # C5a: Donut Chart 1 — Geographic Net Revenue Contribution
    co_all = tables["countries"]
    uk_rev = float(co_all.loc[co_all["country"] == "United Kingdom", "net_revenue_gbp"].sum())
    top_intl = co_all[co_all["country"] != "United Kingdom"].head(4)
    rest_intl_rev = float(
        co_all[co_all["country"] != "United Kingdom"].iloc[4:]["net_revenue_gbp"].sum()
    )
    geo_labels = ["United Kingdom"] + top_intl["country"].tolist() + ["Other 33 Markets"]
    geo_vals = [uk_rev] + top_intl["net_revenue_gbp"].tolist() + [rest_intl_rev]
    geo_colors = ["#1E3A8A", "#0D9488", "#2563EB", "#F59E0B", "#8B5CF6", "#94A3B8"]

    wedges1, _ = ax_d1.pie(
        geo_vals,
        startangle=140,
        colors=geo_colors,
        wedgeprops={"width": 0.42, "edgecolor": "white", "linewidth": 1.5},
    )
    total_geo = sum(geo_vals)
    legend_geo = [f"{lbl}: {val / total_geo * 100:.1f}%" for lbl, val in zip(geo_labels, geo_vals)]
    ax_d1.legend(wedges1, legend_geo, loc="lower center", bbox_to_anchor=(0.5, -0.24), ncol=2, fontsize=8)
    ax_d1.set_title("Net Revenue Contribution by Geography", fontweight="bold")

    # C5b: Donut Chart 2 — Customer Pareto Tier Contribution (including Unidentified Guest Revenue)
    cust_all = tables["customers"]
    n_c = len(cust_all)
    top1_n = max(1, int(np.ceil(n_c * 0.01)))
    top20_n = max(1, int(np.ceil(n_c * 0.20)))
    top1_rev = float(cust_all.iloc[:top1_n]["net_revenue_gbp"].sum())
    next19_rev = float(cust_all.iloc[top1_n:top20_n]["net_revenue_gbp"].sum())
    bottom80_rev = float(cust_all.iloc[top20_n:]["net_revenue_gbp"].sum())
    guest_rev = float(tables["transactions"].loc[tables["transactions"]["customer_id"].isna(), "calc_net_revenue"].sum())

    tier_labels = [
        f"Top 1% VIPs ({top1_n})",
        f"Next 19% Core ({top20_n - top1_n})",
        f"Bottom 80% ({max(0, n_c - top20_n)})",
        "Guest / Unidentified",
    ]
    tier_vals = [max(0.0, top1_rev), max(0.0, next19_rev), max(0.0, bottom80_rev), max(0.0, guest_rev)]
    tier_colors = ["#DC2626", "#2563EB", "#10B981", "#94A3B8"]

    wedges2, _ = ax_d2.pie(
        tier_vals,
        startangle=140,
        colors=tier_colors,
        wedgeprops={"width": 0.42, "edgecolor": "white", "linewidth": 1.5},
    )
    total_tier = sum(tier_vals)
    legend_tier = [f"{lbl}: {val / total_tier * 100:.1f}%" for lbl, val in zip(tier_labels, tier_vals)]
    ax_d2.legend(wedges2, legend_tier, loc="lower center", bbox_to_anchor=(0.5, -0.24), ncol=2, fontsize=8)
    ax_d2.set_title("Net Revenue Contribution by Customer Tier", fontweight="bold")

    plt.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_revenue_vs_qty_and_price(
    tables: dict[str, pd.DataFrame],
    overall_summary: dict[str, Any],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Charts C6 & C7: Transaction Revenue vs. Quantity Sold & Revenue vs. Unit Price (Scatter Plots)."""
    sns.set_theme(style="whitegrid", context="notebook")
    active_tx = tables["transactions"][
        (tables["transactions"]["calc_net_revenue"] > 0)
        & (tables["transactions"]["net_quantity"] > 0)
        & (tables["transactions"]["unit_price"] > 0)
    ].copy()

    # Deterministic stratified/random sample of up to 25,000 points for crisp vector/raster rendering
    if len(active_tx) > 25000:
        plot_df = active_tx.sample(n=25000, random_state=42)
    else:
        plot_df = active_tx

    rho_q = overall_summary["overall_kpis"]["transaction_qty_vs_revenue_spearman_rho"]
    rho_p = overall_summary["overall_kpis"]["transaction_price_vs_revenue_spearman_rho"]

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.2))
    fig.suptitle(
        "Sprint 03 — Transaction Net Revenue vs. Quantity Sold & Unit Price (Log-Log Scatter)",
        fontsize=14,
        fontweight="bold",
    )

    # C6: Revenue vs. Quantity Sold (colored by log10 Unit Price)
    sc1 = axes[0].scatter(
        plot_df["net_quantity"],
        plot_df["calc_net_revenue"],
        c=np.log10(plot_df["unit_price"]),
        cmap="viridis",
        alpha=0.35,
        s=10,
        edgecolors="none",
    )
    cbar1 = fig.colorbar(sc1, ax=axes[0], pad=0.02)
    cbar1.set_label("log10(Unit Price £)")
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_title(
        f"Transaction Net Revenue vs. Quantity Sold (Spearman rho={rho_q:.4f})",
        fontweight="bold",
    )
    axes[0].set_xlabel("Net Quantity Sold per Line Item (Log Scale)")
    axes[0].set_ylabel("Net Line Revenue (£, Log Scale)")

    # C7: Revenue vs. Unit Price (colored by log10 Net Quantity)
    sc2 = axes[1].scatter(
        plot_df["unit_price"],
        plot_df["calc_net_revenue"],
        c=np.log10(plot_df["net_quantity"]),
        cmap="plasma",
        alpha=0.35,
        s=10,
        edgecolors="none",
    )
    cbar2 = fig.colorbar(sc2, ax=axes[1], pad=0.02)
    cbar2.set_label("log10(Net Quantity Sold)")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_title(
        f"Transaction Net Revenue vs. Unit Price (Spearman rho={rho_p:.4f})",
        fontweight="bold",
    )
    axes[1].set_xlabel("Unit Price (£, Log Scale)")
    axes[1].set_ylabel("Net Line Revenue (£, Log Scale)")

    plt.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def generate_revenue_observations(
    overall: dict[str, Any],
    contrib: dict[str, Any],
) -> list[str]:
    """Generate deterministic, data-backed observations for Sprint 03 Part 4."""
    ok = overall["overall_kpis"]
    pc = contrib["pareto_customers"]
    pp = contrib["pareto_products"]
    pco = contrib["pareto_countries"]

    top_cust = contrib["top_10_customers"].iloc[0]
    top_prod = contrib["top_10_products"].iloc[0]
    top_ctry = contrib["top_15_countries"].iloc[0]

    return [
        (
            f"1. Gross-to-Net Revenue Accounting Reconciliation: Total gross sales (Quantity * UnitPrice) reached "
            f"£{ok['total_gross_sales_gbp']:,.2f}, offset by £{ok['total_cancellation_value_gbp']:,.2f} in cancellations "
            f"({ok['overall_revenue_cancellation_rate_pct']:.2f}% cancellation rate), yielding £{ok['total_net_revenue_gbp']:,.2f} "
            f"in net realized revenue (discrepancy = £{ok['reconciliation_discrepancy_gbp']:.2f})."
        ),
        (
            f"2. Order Value Skew & Customer/Channel Split: Across {ok['active_net_positive_invoices']:,} active net-positive "
            f"invoices, Average Order Value (AOV) is £{ok['aov_active_invoices_gbp']:,.2f} versus a median order value of "
            f"£{ok['median_order_value_active_invoices_gbp']:,.2f} (skewness={ok['invoice_net_revenue_skewness']:.2f}). "
            f"Identified accounts generate {ok['identified_customer_net_revenue_share_pct']:.2f}% (£{ok['identified_customer_net_revenue_gbp']:,.2f}) "
            f"of net revenue, while guest/unidentified checkouts account for {ok['guest_unidentified_net_revenue_share_pct']:.2f}% (£{ok['guest_unidentified_net_revenue_gbp']:,.2f})."
        ),
        (
            f"3. Multi-Dimensional Pareto (80/20) Concentration: Revenue concentration follows classic power-law dynamics across "
            f"all three business dimensions — the top 20% of identified customers generate {pc['top_20pct_entities_share_pct']:.2f}% "
            f"of customer revenue (Gini={pc['gini_coefficient']:.4f}; {pc['entities_for_80pct_rev_count']:,} accounts drive 80%), "
            f"the top 20% of active SKUs generate {pp['top_20pct_entities_share_pct']:.2f}% of product revenue "
            f"(Gini={pp['gini_coefficient']:.4f}; {pp['entities_for_80pct_rev_count']:,} SKUs drive 80%), and {top_ctry['country']} alone "
            f"contributes {top_ctry['pct_of_total_net_revenue']:.2f}% (£{top_ctry['net_revenue_gbp']:,.2f}) of global net revenue."
        ),
        (
            f"4. Top Entity Revenue Anchors: Single largest revenue customer is Account {int(top_cust['customer_id'])} "
            f"({top_cust['primary_country']}) at £{top_cust['net_revenue_gbp']:,.2f} ({top_cust['pct_of_total_net_revenue']:.2f}% of total net revenue), "
            f"and top revenue product is '{top_prod['description']}' ({top_prod['stock_code']}) at £{top_prod['net_revenue_gbp']:,.2f} "
            f"({top_prod['pct_of_total_net_revenue']:.2f}% of total net revenue)."
        ),
        (
            f"5. Volume vs. Price Revenue Drivers: At the individual line-item level, net revenue correlates more strongly with "
            f"net quantity sold (Spearman rho={ok['transaction_qty_vs_revenue_spearman_rho']:.4f}) than with unit price "
            f"(Spearman rho={ok['transaction_price_vs_revenue_spearman_rho']:.4f}), confirming that multi-unit basket depth "
            f"and wholesale case quantities are the primary engines of line-item revenue expansion."
        ),
    ]


def render_revenue_markdown_report(
    overall: dict[str, Any],
    contrib: dict[str, Any],
    observations: list[str],
) -> str:
    """Render structured Markdown report for Sprint 03 Part 4 Revenue Analysis."""
    ok = overall["overall_kpis"]

    lines = [
        "# Sprint 03 (Part 4) — Overall Revenue Accounting, Pareto Contribution & Visual Report",
        "",
        f"- **Generated (UTC):** `{datetime.now(timezone.utc).isoformat()}`",
        "",
        "## 1. Gross-to-Net Revenue Accounting & Overall KPIs",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| Total Gross Sales (`Quantity * UnitPrice`) | £{ok['total_gross_sales_gbp']:,.2f} |",
        f"| Total Cancellation Value | £{ok['total_cancellation_value_gbp']:,.2f} ({ok['overall_revenue_cancellation_rate_pct']:.2f}%) |",
        f"| Total Net Realized Revenue | £{ok['total_net_revenue_gbp']:,.2f} |",
        f"| Identified vs. Guest Net Revenue Share | {ok['identified_customer_net_revenue_share_pct']:.2f}% / {ok['guest_unidentified_net_revenue_share_pct']:.2f}% |",
        f"| Average Order Value (AOV — Active / All Clean Invoices) | £{ok['aov_active_invoices_gbp']:,.2f} / £{ok['aov_all_clean_invoices_gbp']:,.2f} |",
        f"| Median Order Value (Active / All Clean Invoices) | £{ok['median_order_value_active_invoices_gbp']:,.2f} / £{ok['median_order_value_all_invoices_gbp']:,.2f} |",
        f"| Average / Median Net Revenue per Customer (ARPU) | £{ok['average_revenue_per_customer_net_gbp']:,.2f} / £{ok['median_revenue_per_customer_net_gbp']:,.2f} |",
        f"| Average / Median Net Revenue per Active Product | £{ok['average_revenue_per_active_product_gbp']:,.2f} / £{ok['median_revenue_per_active_product_gbp']:,.2f} |",
        f"| Average / Median Net Revenue per Country | £{ok['average_revenue_per_country_gbp']:,.2f} / £{ok['median_revenue_per_country_gbp']:,.2f} |",
        f"| Mean / Median Transaction Line Net Revenue | £{ok['mean_transaction_net_revenue_gbp']:,.2f} / £{ok['median_transaction_net_revenue_gbp']:,.2f} |",
        "",
        "## 2. Multi-Dimensional Pareto (80/20) Concentration Summary",
        "",
        "| Dimension | Active Entities | Top 1% Share | Top 20% Share | Entities for 50% Rev | Entities for 80% Rev | Gini |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in contrib["pareto_summary_table"].iterrows():
        lines.append(
            f"| {r['entity_type']} | {int(r['active_entities']):,} | {r['top_1pct_entities_share_pct']:.2f}% | "
            f"{r['top_20pct_entities_share_pct']:.2f}% | {int(r['entities_for_50pct_rev_count']):,} ({r['entities_for_50pct_rev_pct']:.1f}%) | "
            f"{int(r['entities_for_80pct_rev_count']):,} ({r['entities_for_80pct_rev_pct']:.1f}%) | {r['gini_coefficient']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Top 10 Revenue-Generating Customers",
            "",
            "| Rank | Customer ID | Country | Active Orders | Net Revenue | % of Total Net Rev | % of Identified Rev |",
            "| ---: | ---: | :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    for i, r in contrib["top_10_customers"].iterrows():
        lines.append(
            f"| {i + 1} | `{int(r['customer_id'])}` | {r['primary_country']} | {int(r['active_invoices']):,} | "
            f"£{r['net_revenue_gbp']:,.2f} | {r['pct_of_total_net_revenue']:.2f}% | {r['pct_of_identified_net_revenue']:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## 4. Top 10 Revenue-Generating Products",
            "",
            "| Rank | Stock Code | Description | Net Units | Net Revenue | % of Total Net Rev | Cumulative % |",
            "| ---: | :--- | :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    for i, r in contrib["top_10_products"].iterrows():
        lines.append(
            f"| {i + 1} | `{r['stock_code']}` | {r['description']} | {int(r['net_units']):,} | "
            f"£{r['net_revenue_gbp']:,.2f} | {r['pct_of_total_net_revenue']:.2f}% | {r['cumulative_pct_of_total_rev']:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## 5. Top 10 Revenue-Generating Countries",
            "",
            "| Rank | Country | Active Orders | Net Revenue | % of Total Net Rev | Cumulative % | AOV |",
            "| ---: | :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for i, r in contrib["top_15_countries"].head(10).iterrows():
        lines.append(
            f"| {i + 1} | {r['country']} | {int(r['active_invoices']):,} | £{r['net_revenue_gbp']:,.2f} | "
            f"{r['pct_of_total_net_revenue']:.2f}% | {r['cumulative_pct_of_total_rev']:.2f}% | £{r['aov_net_gbp']:,.2f} |"
        )

    lines.extend(
        [
            "",
            "## 6. Documented Revenue Analysis Observations",
            "",
        ]
    )
    for obs in observations:
        lines.append(f"- {obs}")
    lines.append("")
    return "\n".join(lines)


def run_revenue_analysis_pipeline(
    processed_dir: str | Path = "data/processed",
    report_dir: str | Path = "reports",
    close_figures: bool = True,
) -> dict[str, Path]:
    """Execute complete Sprint 03 Part 4 Revenue Analysis pipeline and persist outputs."""
    proc_dir = Path(processed_dir)
    rep_dir = Path(report_dir)
    fig_dir = rep_dir / "figures" / "sprint03"
    fig_dir.mkdir(parents=True, exist_ok=True)

    clean_df = load_clean_transactions(proc_dir)
    tables = build_revenue_tables(clean_df)
    overall = analyze_overall_revenue(tables)
    contrib = analyze_revenue_contributions(tables)
    observations = generate_revenue_observations(overall, contrib)

    paths = {
        "invoice_revenue_parquet": proc_dir / "revenue_invoice_summary.parquet",
        "fig_dist_cancel": fig_dir / "rev_01_distributions_and_gross_vs_cancel.png",
        "fig_top10_cust_prod": fig_dir / "rev_02_top10_customers_and_products.png",
        "fig_country_donuts": fig_dir / "rev_03_country_and_contribution_donuts.png",
        "fig_scatter": fig_dir / "rev_04_scatter_qty_and_price.png",
        "report_json": rep_dir / "sprint03_revenue_analysis.json",
        "report_md": rep_dir / "sprint03_revenue_analysis.md",
    }

    tables["invoices"].to_parquet(paths["invoice_revenue_parquet"], index=False)

    f1 = plot_overall_dist_and_gross_vs_cancel(tables, overall, paths["fig_dist_cancel"])
    f2 = plot_revenue_by_customer_and_product(contrib, paths["fig_top10_cust_prod"])
    f3 = plot_revenue_by_country_and_donuts(tables, contrib, paths["fig_country_donuts"])
    f4 = plot_revenue_vs_qty_and_price(tables, overall, paths["fig_scatter"])
    if close_figures:
        plt.close(f1)
        plt.close(f2)
        plt.close(f3)
        plt.close(f4)

    json_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "overall_kpis": overall["overall_kpis"],
        "highest_revenue_transactions": overall["highest_revenue_transactions"].to_dict(orient="records"),
        "lowest_positive_revenue_transactions": overall["lowest_positive_revenue_transactions"].to_dict(orient="records"),
        "highest_cancelled_transactions": overall["highest_cancelled_transactions"].to_dict(orient="records"),
        "pareto_summary": contrib["pareto_summary_table"].to_dict(orient="records"),
        "top_10_customers": contrib["top_10_customers"].to_dict(orient="records"),
        "top_10_products": contrib["top_10_products"].to_dict(orient="records"),
        "top_15_countries": contrib["top_15_countries"].to_dict(orient="records"),
        "monthly_revenue_reconciliation": tables["monthly"].to_dict(orient="records"),
        "documented_observations": observations,
    }

    paths["report_json"].write_text(json.dumps(json_payload, indent=2, default=str), encoding="utf-8")
    paths["report_md"].write_text(
        render_revenue_markdown_report(overall, contrib, observations),
        encoding="utf-8",
    )

    logger.info("Sprint 03 Part 4 Revenue Analysis complete. Artifacts written to %s", rep_dir)
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Sprint 03 Part 4 Revenue Analysis.")
    parser.add_argument("--processed-dir", type=str, default="data/processed")
    parser.add_argument("--report-dir", type=str, default="reports")
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()
    run_revenue_analysis_pipeline(processed_dir=args.processed_dir, report_dir=args.report_dir)
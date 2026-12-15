"""
Sprint 03 (Part 3) — Product Performance, Purchasing Behaviour, Market Basket
Co-Occurrence, Period/Country Comparisons & Visualizations for RetailPulse.

Reads:
  - data/processed/cleaned_transactions.parquet

Generates:
  - data/processed/product_performance_features.parquet
  - reports/figures/sprint03/prod_01_top10_rankings.png
  - reports/figures/sprint03/prod_02_least_selling_and_trends.png
  - reports/figures/sprint03/prod_03_distributions.png
  - reports/figures/sprint03/prod_04_sales_vs_revenue_scatter.png
  - reports/sprint03_product_analysis.json
  - reports/sprint03_product_analysis.md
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
from scipy import sparse, stats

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


def build_product_master_table(clean_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate transaction line items to SKU-level (`stock_code`) performance,
    pricing, cancellation, demand stability, and outlier metrics.
    """
    df = clean_df.copy()
    if "cancelled_qty" not in df.columns:
        df["cancelled_qty"] = (df["quantity"] - df["net_quantity"]).clip(lower=0)
    df["cancelled_value"] = (df["line_total"] - df["net_line_total"]).clip(lower=0.0)
    df["year_month"] = df["invoice_date"].dt.to_period("M").astype(str)

    # Canonical modal description per stock_code
    canonical_desc = (
        df.groupby(["stock_code", "description"], as_index=False)
        .size()
        .sort_values(["stock_code", "size", "description"], ascending=[True, False, True])
        .drop_duplicates(subset=["stock_code"])
        .set_index("stock_code")["description"]
    )

    # Core SKU rollup across all clean records
    prod = df.groupby("stock_code", as_index=False).agg(
        total_line_items=("invoice_no", "count"),
        unique_invoices_all=("invoice_no", "nunique"),
        unique_customers=("customer_id", "nunique"),
        unique_countries=("country", "nunique"),
        gross_units_sold=("quantity", "sum"),
        net_units_sold=("net_quantity", "sum"),
        cancelled_units=("cancelled_qty", "sum"),
        gross_revenue_gbp=("line_total", "sum"),
        net_revenue_gbp=("net_line_total", "sum"),
        cancelled_revenue_gbp=("cancelled_value", "sum"),
        unweighted_mean_price=("unit_price", "mean"),
        median_unit_price=("unit_price", "median"),
        min_unit_price=("unit_price", "min"),
        max_unit_price=("unit_price", "max"),
        mean_line_qty=("quantity", "mean"),
        median_line_qty=("quantity", "median"),
        max_line_qty=("quantity", "max"),
        first_sold_date=("invoice_date", "min"),
        last_sold_date=("invoice_date", "max"),
        active_months=("year_month", "nunique"),
    )
    prod["description"] = prod["stock_code"].map(canonical_desc)

    # Active invoices (invoices where SKU has net_quantity > 0)
    active_lines = df[df["net_quantity"] > 0]
    active_inv_counts = (
        active_lines.groupby("stock_code")["invoice_no"]
        .nunique()
        .rename("active_invoices")
    )
    prod = prod.merge(active_inv_counts, on="stock_code", how="left")
    prod["active_invoices"] = prod["active_invoices"].fillna(0).astype("int64")

    # Volume-weighted Average Selling Price (ASP) and cancellation rates
    prod["avg_selling_price"] = np.where(
        prod["net_units_sold"] > 0,
        prod["net_revenue_gbp"] / prod["net_units_sold"],
        prod["unweighted_mean_price"],
    ).round(4)
    prod["cancellation_rate_pct"] = np.where(
        prod["gross_units_sold"] > 0,
        prod["cancelled_units"] / prod["gross_units_sold"] * 100.0,
        0.0,
    ).round(2)
    prod["avg_units_per_active_invoice"] = np.where(
        prod["active_invoices"] > 0,
        prod["net_units_sold"] / prod["active_invoices"],
        0.0,
    ).round(2)

    # Repeat customer penetration per SKU (customers who bought the SKU in >= 2 invoices)
    cust_sku_orders = (
        active_lines.dropna(subset=["customer_id"])
        .groupby(["stock_code", "customer_id"])["invoice_no"]
        .nunique()
        .reset_index(name="cust_sku_invoices")
    )
    if not cust_sku_orders.empty:
        sku_repeat = (
            cust_sku_orders.groupby("stock_code", as_index=False)
            .agg(
                identified_buyers=("customer_id", "count"),
                repeat_sku_buyers=("cust_sku_invoices", lambda s: int((s > 1).sum())),
            )
        )
        sku_repeat["sku_repeat_buyer_pct"] = (
            sku_repeat["repeat_sku_buyers"] / sku_repeat["identified_buyers"] * 100.0
        ).round(2)
        prod = prod.merge(sku_repeat, on="stock_code", how="left")
    else:
        prod["identified_buyers"] = 0
        prod["repeat_sku_buyers"] = 0
        prod["sku_repeat_buyer_pct"] = 0.0

    prod["identified_buyers"] = prod["identified_buyers"].fillna(0).astype("int64")
    prod["repeat_sku_buyers"] = prod["repeat_sku_buyers"].fillna(0).astype("int64")
    prod["sku_repeat_buyer_pct"] = prod["sku_repeat_buyer_pct"].fillna(0.0)

    # Monthly demand volatility (CV across active trading months)
    all_months = sorted(df["year_month"].unique())
    monthly_sku = (
        active_lines.groupby(["stock_code", "year_month"], as_index=False)["net_quantity"]
        .sum()
    )
    if not monthly_sku.empty and len(all_months) > 1:
        piv = monthly_sku.pivot(
            index="stock_code", columns="year_month", values="net_quantity"
        ).reindex(columns=all_months, fill_value=0)
        m_mean = piv.mean(axis=1)
        m_std = piv.std(axis=1)
        cv_series = np.where(m_mean > 0, m_std / m_mean, np.nan)
        cv_df = pd.DataFrame(
            {"stock_code": piv.index, "monthly_demand_cv": np.round(cv_series, 4)}
        )
        prod = prod.merge(cv_df, on="stock_code", how="left")
    else:
        prod["monthly_demand_cv"] = np.nan

    # Unusual order quantity burst ratio (max single-line qty vs median line qty)
    prod["max_to_median_qty_ratio"] = np.where(
        prod["median_line_qty"] > 0,
        prod["max_line_qty"] / prod["median_line_qty"],
        prod["max_line_qty"],
    ).round(2)

    prod["gross_revenue_gbp"] = prod["gross_revenue_gbp"].round(2)
    prod["net_revenue_gbp"] = prod["net_revenue_gbp"].round(2)
    prod["cancelled_revenue_gbp"] = prod["cancelled_revenue_gbp"].round(2)
    prod["unweighted_mean_price"] = prod["unweighted_mean_price"].round(2)
    prod["median_unit_price"] = prod["median_unit_price"].round(2)

    # Reorder columns cleanly
    ordered_cols = [
        "stock_code",
        "description",
        "total_line_items",
        "unique_invoices_all",
        "active_invoices",
        "unique_customers",
        "identified_buyers",
        "repeat_sku_buyers",
        "sku_repeat_buyer_pct",
        "unique_countries",
        "gross_units_sold",
        "net_units_sold",
        "cancelled_units",
        "cancellation_rate_pct",
        "gross_revenue_gbp",
        "net_revenue_gbp",
        "cancelled_revenue_gbp",
        "avg_selling_price",
        "unweighted_mean_price",
        "median_unit_price",
        "min_unit_price",
        "max_unit_price",
        "mean_line_qty",
        "median_line_qty",
        "max_line_qty",
        "max_to_median_qty_ratio",
        "avg_units_per_active_invoice",
        "active_months",
        "monthly_demand_cv",
        "first_sold_date",
        "last_sold_date",
    ]
    return prod[ordered_cols].sort_values("net_revenue_gbp", ascending=False).reset_index(drop=True)


def analyze_product_performance(
    prod_df: pd.DataFrame,
    total_invoices: int,
) -> dict[str, Any]:
    """
    Section 3A: Product performance KPIs, Top 10 rankings (quantity, revenue,
    purchase frequency), least-selling products, and High-Rev/Low-Vol vs.
    High-Vol/Low-Rev strategic quadrants.
    """
    active_prod = prod_df[prod_df["net_units_sold"] > 0].copy()
    cancelled_only = prod_df[prod_df["net_units_sold"] == 0].copy()

    cols_core = [
        "stock_code",
        "description",
        "net_units_sold",
        "net_revenue_gbp",
        "active_invoices",
        "avg_selling_price",
        "cancellation_rate_pct",
    ]

    top_10_by_quantity = (
        active_prod.sort_values(["net_units_sold", "net_revenue_gbp"], ascending=[False, False])
        .head(10)[cols_core]
        .reset_index(drop=True)
    )

    top_10_by_revenue = (
        active_prod.sort_values(["net_revenue_gbp", "net_units_sold"], ascending=[False, False])
        .head(10)[cols_core]
        .reset_index(drop=True)
    )

    top_10_by_frequency = (
        active_prod.sort_values(["active_invoices", "net_revenue_gbp"], ascending=[False, False])
        .head(10)[cols_core]
        .reset_index(drop=True)
    )

    least_selling_active = (
        active_prod.sort_values(
            ["net_units_sold", "net_revenue_gbp", "active_invoices"],
            ascending=[True, True, True],
        )
        .head(15)[cols_core]
        .reset_index(drop=True)
    )

    # Quadrant thresholds on active products
    rev_q75 = float(active_prod["net_revenue_gbp"].quantile(0.75))
    rev_med = float(active_prod["net_revenue_gbp"].median())
    vol_q75 = float(active_prod["net_units_sold"].quantile(0.75))
    vol_med = float(active_prod["net_units_sold"].median())
    asp_q75 = float(active_prod["avg_selling_price"].quantile(0.75))
    asp_q25 = float(active_prod["avg_selling_price"].quantile(0.25))

    # High Revenue (>= Q75) but Low Sales Volume (<= Median units) -> Premium / Big-Ticket SKUs
    high_rev_low_vol = (
        active_prod[
            (active_prod["net_revenue_gbp"] >= rev_q75)
            & (active_prod["net_units_sold"] <= vol_med)
        ]
        .sort_values("net_revenue_gbp", ascending=False)
        .head(15)[cols_core]
        .reset_index(drop=True)
    )

    # High Sales Volume (>= Q75 units) but Low Revenue (<= Median revenue OR bottom-quartile ASP) -> High-Turnover Traffic Drivers
    high_vol_low_rev = (
        active_prod[
            (active_prod["net_units_sold"] >= vol_q75)
            & (
                (active_prod["net_revenue_gbp"] <= rev_med)
                | (active_prod["avg_selling_price"] <= asp_q25)
            )
        ]
        .sort_values(["net_units_sold", "avg_selling_price"], ascending=[False, True])
        .head(15)[cols_core]
        .reset_index(drop=True)
    )

    # Pareto 80/20 concentration on active products
    sorted_rev = active_prod["net_revenue_gbp"].sort_values(ascending=False).reset_index(drop=True)
    top_20_n = max(1, int(np.ceil(len(sorted_rev) * 0.20)))
    pareto_top20_rev_share = float(sorted_rev.iloc[:top_20_n].sum() / sorted_rev.sum() * 100.0)

    # Correlation between SKU sales volume and revenue
    vol_rev_spearman, vol_rev_p = stats.spearmanr(
        active_prod["net_units_sold"], active_prod["net_revenue_gbp"]
    )
    freq_rev_spearman, _ = stats.spearmanr(
        active_prod["active_invoices"], active_prod["net_revenue_gbp"]
    )

    return {
        "performance_kpis": {
            "total_unique_products_all": int(len(prod_df)),
            "active_products_with_net_sales": int(len(active_prod)),
            "fully_cancelled_only_products": int(len(cancelled_only)),
            "total_gross_units_all_products": int(prod_df["gross_units_sold"].sum()),
            "total_net_units_all_products": int(prod_df["net_units_sold"].sum()),
            "total_net_revenue_all_products_gbp": round(float(prod_df["net_revenue_gbp"].sum()), 2),
            "mean_net_units_per_active_product": round(float(active_prod["net_units_sold"].mean()), 2),
            "median_net_units_per_active_product": round(float(active_prod["net_units_sold"].median()), 2),
            "mean_net_revenue_per_active_product_gbp": round(float(active_prod["net_revenue_gbp"].mean()), 2),
            "median_net_revenue_per_active_product_gbp": round(float(active_prod["net_revenue_gbp"].median()), 2),
            "mean_invoices_per_active_product": round(float(active_prod["active_invoices"].mean()), 2),
            "median_invoices_per_active_product": round(float(active_prod["active_invoices"].median()), 2),
            "mean_asp_across_active_products_gbp": round(float(active_prod["avg_selling_price"].mean()), 2),
            "median_asp_across_active_products_gbp": round(float(active_prod["avg_selling_price"].median()), 2),
            "pareto_top_20pct_skus_revenue_share_pct": round(pareto_top20_rev_share, 2),
            "volume_revenue_spearman_rho": round(float(vol_rev_spearman), 4),
            "volume_revenue_spearman_p": float(vol_rev_p),
            "invoice_freq_revenue_spearman_rho": round(float(freq_rev_spearman), 4),
            "total_clean_invoices_reference": int(total_invoices),
            "thresholds_used": {
                "rev_q75_gbp": round(rev_q75, 2),
                "rev_median_gbp": round(rev_med, 2),
                "vol_q75_units": round(vol_q75, 2),
                "vol_median_units": round(vol_med, 2),
                "asp_q75_gbp": round(asp_q75, 2),
                "asp_q25_gbp": round(asp_q25, 2),
            },
        },
        "top_10_by_quantity": top_10_by_quantity,
        "top_10_by_revenue": top_10_by_revenue,
        "top_10_by_frequency": top_10_by_frequency,
        "least_selling_active": least_selling_active,
        "cancelled_only_products": cancelled_only[
            ["stock_code", "description", "gross_units_sold", "cancelled_units", "gross_revenue_gbp"]
        ].reset_index(drop=True),
        "high_revenue_low_volume": high_rev_low_vol,
        "high_volume_low_revenue": high_vol_low_rev,
    }


def analyze_market_basket_pairs(
    clean_df: pd.DataFrame,
    max_skus: int = 400,
    min_pair_invoices: int | None = None,
) -> pd.DataFrame:
    """
    Identify products frequently purchased together across active invoices using
    sparse binary co-occurrence matrix multiplication (Support, Confidence, Lift).
    """
    active = clean_df[clean_df["net_quantity"] > 0][
        ["invoice_no", "stock_code", "description"]
    ].copy()
    if active.empty:
        return pd.DataFrame()

    # Canonical description lookup
    desc_map = (
        active.groupby(["stock_code", "description"], as_index=False)
        .size()
        .sort_values(["stock_code", "size"], ascending=[True, False])
        .drop_duplicates("stock_code")
        .set_index("stock_code")["description"]
        .to_dict()
    )

    # Deduplicate (invoice_no, stock_code) pairs
    inv_sku = active[["invoice_no", "stock_code"]].drop_duplicates()
    total_invoices = int(inv_sku["invoice_no"].nunique())
    if total_invoices == 0:
        return pd.DataFrame()

    # Focus on top `max_skus` by invoice incidence for fast, high-signal association mining
    sku_counts = inv_sku["stock_code"].value_counts()
    top_skus = sku_counts.head(max_skus).index
    inv_sku = inv_sku[inv_sku["stock_code"].isin(top_skus)].copy()

    inv_codes, inv_uniques = pd.factorize(inv_sku["invoice_no"])
    sku_codes, sku_uniques = pd.factorize(inv_sku["stock_code"])

    n_inv = len(inv_uniques)
    n_sku = len(sku_uniques)
    if n_sku < 2:
        return pd.DataFrame()

    mat = sparse.csr_matrix(
        (np.ones(len(inv_sku), dtype=np.int32), (inv_codes, sku_codes)),
        shape=(n_inv, n_sku),
    )
    co_mat = (mat.T @ mat).tocoo()
    indiv_counts = np.asarray(mat.sum(axis=0)).ravel()

    threshold = (
        min_pair_invoices
        if min_pair_invoices is not None
        else max(2, int(total_invoices * 0.002))
    )

    mask = (co_mat.row < co_mat.col) & (co_mat.data >= threshold)
    rows = co_mat.row[mask]
    cols = co_mat.col[mask]
    joint = co_mat.data[mask]

    if len(joint) == 0:
        return pd.DataFrame()

    supp = joint / total_invoices
    supp_a = indiv_counts[rows] / total_invoices
    supp_b = indiv_counts[cols] / total_invoices
    conf_a_to_b = joint / indiv_counts[rows]
    conf_b_to_a = joint / indiv_counts[cols]
    lift = supp / (supp_a * supp_b)

    pairs_df = pd.DataFrame(
        {
            "stock_code_a": sku_uniques[rows],
            "description_a": [desc_map.get(s, "") for s in sku_uniques[rows]],
            "stock_code_b": sku_uniques[cols],
            "description_b": [desc_map.get(s, "") for s in sku_uniques[cols]],
            "co_occurrence_invoices": joint.astype("int64"),
            "support_pct": np.round(supp * 100.0, 3),
            "confidence_a_to_b_pct": np.round(conf_a_to_b * 100.0, 2),
            "confidence_b_to_a_pct": np.round(conf_b_to_a * 100.0, 2),
            "lift": np.round(lift, 2),
        }
    )

    return (
        pairs_df.sort_values(["co_occurrence_invoices", "lift"], ascending=[False, False])
        .head(20)
        .reset_index(drop=True)
    )


def analyze_product_behaviour(
    clean_df: pd.DataFrame,
    prod_df: pd.DataFrame,
) -> dict[str, Any]:
    """
    Section 3B (Part 1): Purchasing frequency, demand stability, unusual bulk
    quantities, cancellation/return patterns, and market-basket pairs.
    """
    active_prod = prod_df[prod_df["net_units_sold"] > 0].copy()

    # Demand stability tiers based on monthly CV (for products active >= 6 months)
    established = active_prod[active_prod["active_months"] >= 6].copy()
    if not established.empty:
        steady_count = int((established["monthly_demand_cv"] < 0.75).sum())
        seasonal_count = int(
            (
                (established["monthly_demand_cv"] >= 0.75)
                & (established["monthly_demand_cv"] < 1.50)
            ).sum()
        )
        lumpy_count = int((established["monthly_demand_cv"] >= 1.50).sum())
    else:
        steady_count = seasonal_count = lumpy_count = 0

    # Unusual purchasing quantities (products with extreme single-line bulk orders)
    unusual_qty_skus = (
        active_prod[active_prod["max_line_qty"] >= 100]
        .sort_values(["max_line_qty", "max_to_median_qty_ratio"], ascending=[False, False])
        .head(15)[
            [
                "stock_code",
                "description",
                "median_line_qty",
                "max_line_qty",
                "max_to_median_qty_ratio",
                "net_units_sold",
                "cancellation_rate_pct",
            ]
        ]
        .reset_index(drop=True)
    )

    # Top cancelled products by absolute cancelled units
    top_cancelled_by_units = (
        prod_df[prod_df["cancelled_units"] > 0]
        .sort_values(["cancelled_units", "cancelled_revenue_gbp"], ascending=[False, False])
        .head(15)[
            [
                "stock_code",
                "description",
                "gross_units_sold",
                "cancelled_units",
                "net_units_sold",
                "cancellation_rate_pct",
                "cancelled_revenue_gbp",
            ]
        ]
        .reset_index(drop=True)
    )

    # High cancellation-rate products among meaningful volume SKUs (>= 100 gross units)
    high_cancel_rate_skus = (
        prod_df[(prod_df["gross_units_sold"] >= 100) & (prod_df["cancelled_units"] > 0)]
        .sort_values(["cancellation_rate_pct", "cancelled_units"], ascending=[False, False])
        .head(15)[
            [
                "stock_code",
                "description",
                "gross_units_sold",
                "cancelled_units",
                "net_units_sold",
                "cancellation_rate_pct",
                "cancelled_revenue_gbp",
            ]
        ]
        .reset_index(drop=True)
    )

    basket_pairs = analyze_market_basket_pairs(clean_df)

    total_gross = float(prod_df["gross_units_sold"].sum())
    total_cancelled = float(prod_df["cancelled_units"].sum())

    return {
        "behaviour_kpis": {
            "overall_unit_cancellation_rate_pct": round(
                (total_cancelled / total_gross * 100.0) if total_gross > 0 else 0.0, 2
            ),
            "products_with_any_cancellation": int((prod_df["cancelled_units"] > 0).sum()),
            "products_with_zero_cancellation": int((prod_df["cancelled_units"] == 0).sum()),
            "total_cancelled_units": int(total_cancelled),
            "total_cancelled_revenue_gbp": round(float(prod_df["cancelled_revenue_gbp"].sum()), 2),
            "mean_sku_repeat_buyer_pct": round(float(active_prod["sku_repeat_buyer_pct"].mean()), 2),
            "median_sku_repeat_buyer_pct": round(float(active_prod["sku_repeat_buyer_pct"].median()), 2),
            "established_skus_ge_6m": int(len(established)),
            "steady_demand_skus_cv_lt_0_75": steady_count,
            "seasonal_demand_skus_cv_0_75_to_1_5": seasonal_count,
            "lumpy_demand_skus_cv_ge_1_5": lumpy_count,
            "skus_with_bulk_orders_ge_100_units": int((active_prod["max_line_qty"] >= 100).sum()),
        },
        "unusual_quantity_products": unusual_qty_skus,
        "top_cancelled_by_units": top_cancelled_by_units,
        "high_cancellation_rate_products": high_cancel_rate_skus,
        "frequently_bought_together": basket_pairs,
    }


def analyze_period_and_country_performance(
    clean_df: pd.DataFrame,
    prod_df: pd.DataFrame,
) -> dict[str, Any]:
    """
    Section 3B (Part 2): Compare product popularity across time periods (2010 vs. 2011
    and Q4 Peak Oct-Dec vs. Non-Peak Jan-Sep) and across countries (UK vs. International).
    """
    active = clean_df[clean_df["net_quantity"] > 0].copy()
    active["year"] = active["invoice_date"].dt.year
    active["month"] = active["invoice_date"].dt.month
    active["year_month"] = active["invoice_date"].dt.to_period("M").astype(str)
    active["is_q4_peak"] = active["month"].isin([10, 11, 12])
    active["market_region"] = np.where(
        active["country"] == "United Kingdom", "United Kingdom", "International"
    )

    desc_map = prod_df.set_index("stock_code")["description"].to_dict()

    # 1. Year-over-Year Comparison (2010 vs 2011 full calendar years)
    yoy_sub = active[active["year"].isin([2010, 2011])]
    yoy_piv = (
        yoy_sub.groupby(["stock_code", "year"], as_index=False)["net_line_total"]
        .sum()
        .pivot(index="stock_code", columns="year", values="net_line_total")
        .fillna(0.0)
    )
    for yr in [2010, 2011]:
        if yr not in yoy_piv.columns:
            yoy_piv[yr] = 0.0
    yoy_piv = yoy_piv.reset_index().rename(columns={2010: "rev_2010_gbp", 2011: "rev_2011_gbp"})
    yoy_piv["description"] = yoy_piv["stock_code"].map(desc_map)
    yoy_piv["yoy_rev_change_gbp"] = (yoy_piv["rev_2011_gbp"] - yoy_piv["rev_2010_gbp"]).round(2)
    yoy_piv["rank_2010"] = yoy_piv["rev_2010_gbp"].rank(ascending=False, method="min").astype("int64")
    yoy_piv["rank_2011"] = yoy_piv["rev_2011_gbp"].rank(ascending=False, method="min").astype("int64")
    yoy_piv["rank_shift"] = yoy_piv["rank_2010"] - yoy_piv["rank_2011"]

    top_2011_movers = (
        yoy_piv.sort_values("yoy_rev_change_gbp", ascending=False)
        .head(10)[
            [
                "stock_code",
                "description",
                "rev_2010_gbp",
                "rev_2011_gbp",
                "yoy_rev_change_gbp",
                "rank_2010",
                "rank_2011",
                "rank_shift",
            ]
        ]
        .reset_index(drop=True)
    )

    # 2. Q4 Holiday Peak (Oct-Dec) vs Non-Peak (Jan-Sep) Seasonal Uplift
    q4_piv = (
        active.groupby(["stock_code", "is_q4_peak"], as_index=False)["net_units_sold" if "net_units_sold" in active.columns else "net_quantity"]
        .sum()
        .pivot(index="stock_code", columns="is_q4_peak", values="net_quantity")
        .fillna(0)
    )
    for flag in [False, True]:
        if flag not in q4_piv.columns:
            q4_piv[flag] = 0
    q4_piv = q4_piv.reset_index().rename(columns={False: "non_q4_units", True: "q4_peak_units"})
    q4_piv["description"] = q4_piv["stock_code"].map(desc_map)
    q4_piv["total_units"] = q4_piv["non_q4_units"] + q4_piv["q4_peak_units"]
    q4_piv["q4_unit_share_pct"] = np.where(
        q4_piv["total_units"] > 0,
        q4_piv["q4_peak_units"] / q4_piv["total_units"] * 100.0,
        0.0,
    ).round(2)
    top_q4_seasonal = (
        q4_piv[q4_piv["total_units"] >= 1000]
        .sort_values(["q4_unit_share_pct", "q4_peak_units"], ascending=[False, False])
        .head(10)[["stock_code", "description", "non_q4_units", "q4_peak_units", "q4_unit_share_pct"]]
        .reset_index(drop=True)
    )

    # 3. Monthly trends for Top 5 revenue SKUs (for Chart C8)
    top5_codes = prod_df.head(5)["stock_code"].tolist()
    all_ym = sorted(active["year_month"].unique())
    grid = pd.MultiIndex.from_product([top5_codes, all_ym], names=["stock_code", "year_month"]).to_frame(index=False)
    monthly_top5 = (
        active[active["stock_code"].isin(top5_codes)]
        .groupby(["stock_code", "year_month"], as_index=False)
        .agg(net_units=("net_quantity", "sum"), net_revenue_gbp=("net_line_total", "sum"))
    )
    monthly_top5 = grid.merge(monthly_top5, on=["stock_code", "year_month"], how="left").fillna(0)
    monthly_top5["description"] = monthly_top5["stock_code"].map(desc_map)

    # 4. Cross-country SKU performance (UK vs International + Top SKU in top countries)
    reg_piv = (
        active.groupby(["stock_code", "market_region"], as_index=False)["net_revenue_gbp" if "net_revenue_gbp" in active.columns else "net_line_total"]
        .sum()
        .pivot(index="stock_code", columns="market_region", values="net_line_total")
        .fillna(0.0)
    )
    for col in ["United Kingdom", "International"]:
        if col not in reg_piv.columns:
            reg_piv[col] = 0.0
    reg_piv = reg_piv.reset_index().rename(
        columns={"United Kingdom": "uk_revenue_gbp", "International": "intl_revenue_gbp"}
    )
    reg_piv["description"] = reg_piv["stock_code"].map(desc_map)
    reg_piv["total_rev"] = reg_piv["uk_revenue_gbp"] + reg_piv["intl_revenue_gbp"]
    reg_piv["intl_rev_share_pct"] = np.where(
        reg_piv["total_rev"] > 0,
        reg_piv["intl_revenue_gbp"] / reg_piv["total_rev"] * 100.0,
        0.0,
    ).round(2)

    top_intl_skus = (
        reg_piv.sort_values("intl_revenue_gbp", ascending=False)
        .head(10)[["stock_code", "description", "uk_revenue_gbp", "intl_revenue_gbp", "intl_rev_share_pct"]]
        .reset_index(drop=True)
    )

    # Top #1 revenue SKU for each of the Top 10 countries
    top_countries = (
        active.groupby("country")["net_line_total"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
        .index.tolist()
    )
    country_sku = (
        active[active["country"].isin(top_countries)]
        .groupby(["country", "stock_code"], as_index=False)
        .agg(
            country_sku_units=("net_quantity", "sum"),
            country_sku_rev_gbp=("net_line_total", "sum"),
            country_sku_invoices=("invoice_no", "nunique"),
        )
        .sort_values(["country", "country_sku_rev_gbp"], ascending=[True, False])
        .drop_duplicates("country")
    )
    country_totals = (
        active[active["country"].isin(top_countries)]
        .groupby("country")["net_line_total"]
        .sum()
        .rename("country_total_rev_gbp")
    )
    country_sku = country_sku.merge(country_totals, on="country", how="left")
    country_sku["description"] = country_sku["stock_code"].map(desc_map)
    country_sku["top_sku_country_share_pct"] = (
        country_sku["country_sku_rev_gbp"] / country_sku["country_total_rev_gbp"] * 100.0
    ).round(2)
    country_sku = (
        country_sku.sort_values("country_total_rev_gbp", ascending=False)[
            [
                "country",
                "country_total_rev_gbp",
                "stock_code",
                "description",
                "country_sku_units",
                "country_sku_rev_gbp",
                "top_sku_country_share_pct",
            ]
        ]
        .reset_index(drop=True)
    )

    return {
        "top_2011_growth_skus": top_2011_movers,
        "top_q4_seasonal_skus": top_q4_seasonal,
        "monthly_top5_trends": monthly_top5,
        "top_international_skus": top_intl_skus,
        "top_sku_by_country": country_sku,
    }


def plot_top10_product_rankings(
    perf_summary: dict[str, Any],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Charts C1 & C2: Top 10 Products by Net Quantity Sold and Top 10 Products by Net Revenue (£)."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(17, 6.8))
    fig.suptitle(
        "Sprint 03 — Top 10 Products by Net Quantity Sold & Net Realized Revenue",
        fontsize=14,
        fontweight="bold",
    )

    # C1: Top 10 by Quantity
    top_qty = perf_summary["top_10_by_quantity"].copy().reset_index(drop=True)
    top_qty["label"] = top_qty["description"].str.slice(0, 28) + " (" + top_qty["stock_code"] + ")"
    max_q = max(float(top_qty["net_units_sold"].max()), 1.0)

    sns.barplot(
        data=top_qty,
        x="net_units_sold",
        y="label",
        hue="label",
        palette="crest_r",
        legend=False,
        ax=axes[0],
    )
    axes[0].set_title("Top 10 Best-Selling Products by Net Quantity (Units)", fontweight="bold")
    axes[0].set_xlabel("Net Units Sold")
    axes[0].set_ylabel("Product (Stock Code)")
    axes[0].xaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    for idx, row in top_qty.iterrows():
        axes[0].text(
            row["net_units_sold"] + max_q * 0.015,
            idx,
            f"{int(row['net_units_sold']):,} (£{row['net_revenue_gbp']:,.0f})",
            va="center",
            fontsize=8.5,
        )
    axes[0].set_xlim(0, max_q * 1.32)

    # C2: Top 10 by Revenue
    top_rev = perf_summary["top_10_by_revenue"].copy().reset_index(drop=True)
    top_rev["label"] = top_rev["description"].str.slice(0, 28) + " (" + top_rev["stock_code"] + ")"
    max_r = max(float(top_rev["net_revenue_gbp"].max()), 1.0)

    sns.barplot(
        data=top_rev,
        x="net_revenue_gbp",
        y="label",
        hue="label",
        palette="Blues_r",
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title("Top 10 Products by Net Realized Revenue (£)", fontweight="bold")
    axes[1].set_xlabel("Net Revenue (£)")
    axes[1].set_ylabel("Product (Stock Code)")
    axes[1].xaxis.set_major_formatter(mticker.StrMethodFormatter("£{x:,.0f}"))
    for idx, row in top_rev.iterrows():
        axes[1].text(
            row["net_revenue_gbp"] + max_r * 0.015,
            idx,
            f"£{row['net_revenue_gbp']:,.0f} ({int(row['net_units_sold']):,}u)",
            va="center",
            fontsize=8.5,
        )
    axes[1].set_xlim(0, max_r * 1.32)

    plt.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_least_selling_and_trends(
    perf_summary: dict[str, Any],
    period_summary: dict[str, Any],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Charts C3 & C8: Least-Selling Products (Bar Chart) & Top 5 Product Sales Trends Over Time (Line Chart)."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(17, 6.8))
    fig.suptitle(
        "Sprint 03 — Least-Selling Active Products & Monthly Sales Trends of Top 5 Revenue SKUs",
        fontsize=14,
        fontweight="bold",
    )

    # C3: Least-Selling Active Products (15 lowest-volume active SKUs ranked by net revenue)
    least_df = perf_summary["least_selling_active"].head(15).copy().reset_index(drop=True)
    least_df["label"] = least_df["description"].str.slice(0, 26) + " (" + least_df["stock_code"] + ")"
    max_lr = max(float(least_df["net_revenue_gbp"].max()), 0.5)

    sns.barplot(
        data=least_df,
        x="net_revenue_gbp",
        y="label",
        hue="label",
        palette="flare",
        legend=False,
        ax=axes[0],
    )
    axes[0].set_title("Least-Selling Active Products (Bottom 15 by Units & Revenue)", fontweight="bold")
    axes[0].set_xlabel("Total Net Revenue (£)")
    axes[0].set_ylabel("Product (Stock Code)")
    axes[0].xaxis.set_major_formatter(mticker.StrMethodFormatter("£{x:,.2f}"))
    for idx, row in least_df.iterrows():
        axes[0].text(
            row["net_revenue_gbp"] + max_lr * 0.015,
            idx,
            f"{int(row['net_units_sold'])}u (£{row['net_revenue_gbp']:.2f})",
            va="center",
            fontsize=8.5,
        )
    axes[0].set_xlim(0, max_lr * 1.28)

    # C8: Product Sales Trends Over Time (Monthly Revenue of Top 5 Hero Products)
    trends_df = period_summary["monthly_top5_trends"].copy()
    if not trends_df.empty:
        for sc, grp in trends_df.groupby("stock_code", sort=False):
            short_name = f"{sc} — {grp['description'].iloc[0][:22]}"
            axes[1].plot(
                grp["year_month"],
                grp["net_revenue_gbp"],
                marker="o",
                markersize=4,
                linewidth=1.8,
                label=short_name,
            )
    axes[1].set_title("Monthly Net Revenue Trends — Top 5 Revenue Products", fontweight="bold")
    axes[1].set_xlabel("Year-Month")
    axes[1].set_ylabel("Monthly Net Revenue (£)")
    axes[1].yaxis.set_major_formatter(mticker.StrMethodFormatter("£{x:,.0f}"))
    axes[1].tick_params(axis="x", rotation=60)
    axes[1].legend(loc="upper left", fontsize=8.0, frameon=True)

    plt.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_product_distributions(
    prod_df: pd.DataFrame,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Charts C4, C5 & C6: Product Price Histogram, Product Quantity Boxplot, Product Revenue Histogram."""
    sns.set_theme(style="whitegrid", context="notebook")
    active = prod_df[prod_df["net_units_sold"] > 0].copy()

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.6))
    fig.suptitle(
        "Sprint 03 — SKU-Level Price, Quantity Sold & Revenue Distributions",
        fontsize=14,
        fontweight="bold",
    )

    # C4: Product Price Distribution (Histogram on Log10 ASP)
    asp = active["avg_selling_price"][active["avg_selling_price"] > 0]
    axes[0].hist(np.log10(asp), bins=35, color="#0D9488", alpha=0.82, edgecolor="white")
    axes[0].axvline(np.log10(asp.median()), color="#DC2626", lw=1.8, label=f"Median ASP: £{asp.median():.2f}")
    axes[0].axvline(np.log10(asp.mean()), color="#111827", ls="--", lw=1.6, label=f"Mean ASP: £{asp.mean():.2f}")
    axes[0].set_title("Product ASP Distribution (Log10 £)", fontweight="bold")
    axes[0].set_xlabel("log10(Average Selling Price £)")
    axes[0].set_ylabel("Number of Products (SKUs)")
    axes[0].legend(fontsize=8.5)

    # C5: Product Quantity Distribution (Boxplot on Log10 Scale comparing Gross vs Net vs Active Invoices)
    qty_items = [
        ("Active Invoices", active["active_invoices"][active["active_invoices"] > 0]),
        ("Net Units Sold", active["net_units_sold"][active["net_units_sold"] > 0]),
        ("Gross Units Sold", active["gross_units_sold"][active["gross_units_sold"] > 0]),
    ]
    bp = axes[1].boxplot(
        [np.log10(s.to_numpy(dtype="float64")) for _, s in qty_items],
        orientation="horizontal",
        tick_labels=[lbl for lbl, _ in qty_items],
        patch_artist=True,
        showfliers=True,
        flierprops={"marker": "o", "markersize": 3, "alpha": 0.35, "markeredgecolor": "#374151"},
        medianprops={"color": "#DC2626", "linewidth": 2},
    )
    for patch, col in zip(bp["boxes"], ["#8B5CF6", "#3B82F6", "#F59E0B"]):
        patch.set_facecolor(col)
        patch.set_alpha(0.78)
    axes[1].set_title("Product Quantity & Order Frequency Boxplots (Log10)", fontweight="bold")
    axes[1].set_xlabel("log10(Units / Invoices per SKU)")

    # C6: Product Revenue Distribution (Histogram on Log10 Net Revenue)
    rev = active["net_revenue_gbp"][active["net_revenue_gbp"] > 0]
    axes[2].hist(np.log10(rev), bins=38, color="#2563EB", alpha=0.82, edgecolor="white")
    axes[2].axvline(np.log10(rev.median()), color="#DC2626", lw=1.8, label=f"Median Rev: £{rev.median():,.0f}")
    axes[2].axvline(np.log10(rev.mean()), color="#111827", ls="--", lw=1.6, label=f"Mean Rev: £{rev.mean():,.0f}")
    axes[2].set_title("Product Net Revenue Distribution (Log10 £)", fontweight="bold")
    axes[2].set_xlabel("log10(Net Product Revenue £)")
    axes[2].set_ylabel("Number of Products (SKUs)")
    axes[2].legend(fontsize=8.5)

    plt.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_sales_vs_revenue_scatter(
    prod_df: pd.DataFrame,
    perf_summary: dict[str, Any],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart C7: Product Sales Volume vs. Net Revenue Scatter Plot (with Strategic Quadrants)."""
    sns.set_theme(style="whitegrid", context="notebook")
    active = prod_df[(prod_df["net_units_sold"] > 0) & (prod_df["net_revenue_gbp"] > 0)].copy()
    thresh = perf_summary["performance_kpis"]["thresholds_used"]

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.5))
    fig.suptitle(
        "Sprint 03 — Product Sales Volume & Order Frequency vs. Net Revenue",
        fontsize=14,
        fontweight="bold",
    )

    # Left: Net Units Sold vs Net Revenue colored by log10(ASP)
    sc1 = axes[0].scatter(
        active["net_units_sold"],
        active["net_revenue_gbp"],
        c=np.log10(np.clip(active["avg_selling_price"], 0.01, None)),
        cmap="plasma",
        alpha=0.62,
        s=22,
        edgecolors="none",
    )
    cbar1 = fig.colorbar(sc1, ax=axes[0], pad=0.02)
    cbar1.set_label("log10(Average Selling Price £)")

    # Quadrant reference lines (Median Volume & Q75 Revenue)
    axes[0].axvline(thresh["vol_median_units"], color="#4B5563", ls=":", lw=1.3, label=f"Median Vol ({thresh['vol_median_units']:,.0f}u)")
    axes[0].axhline(thresh["rev_q75_gbp"], color="#DC2626", ls="--", lw=1.3, label=f"Q75 Rev (£{thresh['rev_q75_gbp']:,.0f})")
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_title(
        f"Product Sales Volume vs. Revenue (Spearman rho={perf_summary['performance_kpis']['volume_revenue_spearman_rho']:.2f})",
        fontweight="bold",
    )
    axes[0].set_xlabel("Total Net Units Sold (Log Scale)")
    axes[0].set_ylabel("Total Net Revenue (£, Log Scale)")
    axes[0].legend(loc="upper left", fontsize=8.5)

    # Right: Active Invoices vs Net Revenue colored by Cancellation Rate
    sc2 = axes[1].scatter(
        active["active_invoices"],
        active["net_revenue_gbp"],
        c=np.clip(active["cancellation_rate_pct"], 0, 50),
        cmap="viridis_r",
        alpha=0.62,
        s=22,
        edgecolors="none",
    )
    cbar2 = fig.colorbar(sc2, ax=axes[1], pad=0.02)
    cbar2.set_label("Cancellation Rate (%, Capped at 50%)")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_title(
        f"Product Invoice Frequency vs. Revenue (Spearman rho={perf_summary['performance_kpis']['invoice_freq_revenue_spearman_rho']:.2f})",
        fontweight="bold",
    )
    axes[1].set_xlabel("Unique Active Invoices Containing SKU (Log Scale)")
    axes[1].set_ylabel("Total Net Revenue (£, Log Scale)")

    plt.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def generate_product_observations(
    perf: dict[str, Any],
    behav: dict[str, Any],
    period_country: dict[str, Any],
) -> list[str]:
    """Generate deterministic, data-backed observations for Sprint 03 Part 3."""
    pk = perf["performance_kpis"]
    bk = behav["behaviour_kpis"]

    top_rev = perf["top_10_by_revenue"].iloc[0]
    top_qty = perf["top_10_by_quantity"].iloc[0]
    hr_lv = perf["high_revenue_low_volume"]
    hv_lr = perf["high_volume_low_revenue"]

        # Safely handle empty product segments (especially in small test datasets)
    hr_lv_example = (
        f"'{hr_lv.iloc[0]['description']}' at ASP "
        f"£{hr_lv.iloc[0]['avg_selling_price']:.2f}"
        if not hr_lv.empty
        else "no qualifying products found"
    )

    hv_lr_example = (
        f"'{hv_lr.iloc[0]['description']}' at ASP "
        f"£{hv_lr.iloc[0]['avg_selling_price']:.2f}"
        if not hv_lr.empty
        else "no qualifying products found"
    )

    pairs = behav["frequently_bought_together"]

    obs = [
        (
            f"1. Catalog Breadth & Pareto Revenue Skew: Across {pk['total_unique_products_all']:,} unique stock codes "
            f"({pk['active_products_with_net_sales']:,} with net positive sales and {pk['fully_cancelled_only_products']} "
            f"100% cancelled), the top 20% of active SKUs generate {pk['pareto_top_20pct_skus_revenue_share_pct']:.2f}% of net "
            f"revenue. Revenue leader is '{top_rev['description']}' ({top_rev['stock_code']}) at £{top_rev['net_revenue_gbp']:,.2f}, "
            f"while volume leader is '{top_qty['description']}' ({top_qty['stock_code']}) with {int(top_qty['net_units_sold']):,} net units."
        ),
        (
            f"2. Volume–Price Segmentation (Big-Ticket vs. Traffic Drivers): "
            f"Sales volume correlates strongly with net revenue "
            f"(Spearman rho={pk['volume_revenue_spearman_rho']:.4f}), "
            f"yet distinct merchandising archetypes emerge: "
            f"{len(hr_lv)} sampled High-Revenue / Low-Volume SKUs "
            f"(e.g., {hr_lv_example}) represent higher-revenue, lower-volume products, "
            f"whereas High-Volume / Low-Revenue SKUs "
            f"(e.g., {hv_lr_example}) represent high-volume, lower-revenue products."
        ),
        (
            f"3. Cancellations & Bulk Order Distortions: Overall unit cancellation rate is {bk['overall_unit_cancellation_rate_pct']:.2f}% "
            f"({bk['total_cancelled_units']:,} units / £{bk['total_cancelled_revenue_gbp']:,.2f} offset across "
            f"{bk['products_with_any_cancellation']:,} SKUs). Furthermore, {bk['skus_with_bulk_orders_ge_100_units']:,} SKUs "
            f"recorded single-line orders >= 100 units, confirming wholesale bulk purchasing alongside standard retail orders."
        ),
    ]

    if not pairs.empty:
        p0 = pairs.iloc[0]
        obs.append(
            f"4. Market Basket Co-Occurrence & Cross-Sell Affinity: Strongest co-purchased pair is "
            f"'{p0['description_a']}' ({p0['stock_code_a']}) + '{p0['description_b']}' ({p0['stock_code_b']}), appearing together "
            f"in {int(p0['co_occurrence_invoices']):,} invoices (support={p0['support_pct']:.2f}%, lift={p0['lift']:.2f}x)."
        )

    intl_skus = period_country["top_international_skus"]
    if not intl_skus.empty:
        i0 = intl_skus.iloc[0]
        obs.append(
            f"5. Period Seasonality & International Export Demand: International markets generate substantial demand for "
            f"hero SKUs led by '{i0['description']}' ({i0['stock_code']}) at £{i0['intl_revenue_gbp']:,.2f} export revenue "
            f"({i0['intl_rev_share_pct']:.1f}% of its global sales), while Q4 holiday months (Oct–Dec) drive sharp seasonal surges."
        )

    return obs


def render_product_markdown_report(
    perf: dict[str, Any],
    behav: dict[str, Any],
    period_country: dict[str, Any],
    observations: list[str],
) -> str:
    """Render structured Markdown report for Sprint 03 Part 3 Product Analysis."""
    pk = perf["performance_kpis"]
    bk = behav["behaviour_kpis"]

    lines = [
        "# Sprint 03 (Part 3) — Product Performance, Purchasing Behaviour & Basket Affinity Report",
        "",
        f"- **Generated (UTC):** `{datetime.now(timezone.utc).isoformat()}`",
        "",
        "## 1. Product Catalog & Performance KPIs",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| Total Unique Products (All / Active Net Sales / Cancelled-Only) | {pk['total_unique_products_all']:,} / {pk['active_products_with_net_sales']:,} / {pk['fully_cancelled_only_products']:,} |",
        f"| Total Sold Quantities (Gross / Net Reconciled) | {pk['total_gross_units_all_products']:,} / {pk['total_net_units_all_products']:,} |",
        f"| Total Net Product Revenue | £{pk['total_net_revenue_all_products_gbp']:,.2f} |",
        f"| Mean / Median Net Units Sold per Active SKU | {pk['mean_net_units_per_active_product']:,.2f} / {pk['median_net_units_per_active_product']:,.2f} |",
        f"| Mean / Median Net Revenue per Active SKU | £{pk['mean_net_revenue_per_active_product_gbp']:,.2f} / £{pk['median_net_revenue_per_active_product_gbp']:,.2f} |",
        f"| Mean / Median Active Invoices per SKU | {pk['mean_invoices_per_active_product']:.2f} / {pk['median_invoices_per_active_product']:.2f} |",
        f"| Mean / Median SKU Average Selling Price (ASP) | £{pk['mean_asp_across_active_products_gbp']:.2f} / £{pk['median_asp_across_active_products_gbp']:.2f} |",
        f"| Pareto Top 20% SKUs Share of Net Revenue | {pk['pareto_top_20pct_skus_revenue_share_pct']:.2f}% |",
        f"| Overall Unit Cancellation Rate / Cancelled Revenue | {bk['overall_unit_cancellation_rate_pct']:.2f}% / £{bk['total_cancelled_revenue_gbp']:,.2f} |",
        "",
        "## 2. Top 10 Products by Net Realized Revenue",
        "",
        "| Rank | Stock Code | Description | Net Units | Net Revenue | Active Invoices | ASP |",
        "| ---: | :--- | :--- | ---: | ---: | ---: | ---: |",
    ]
    for i, r in perf["top_10_by_revenue"].iterrows():
        lines.append(
            f"| {i + 1} | `{r['stock_code']}` | {r['description']} | {int(r['net_units_sold']):,} | "
            f"£{r['net_revenue_gbp']:,.2f} | {int(r['active_invoices']):,} | £{r['avg_selling_price']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Top 10 Best-Selling Products by Net Quantity",
            "",
            "| Rank | Stock Code | Description | Net Units | Net Revenue | Active Invoices | ASP |",
            "| ---: | :--- | :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    for i, r in perf["top_10_by_quantity"].iterrows():
        lines.append(
            f"| {i + 1} | `{r['stock_code']}` | {r['description']} | {int(r['net_units_sold']):,} | "
            f"£{r['net_revenue_gbp']:,.2f} | {int(r['active_invoices']):,} | £{r['avg_selling_price']:.2f} |"
        )

    if not behav["frequently_bought_together"].empty:
        lines.extend(
            [
                "",
                "## 4. Top Co-Purchased Product Pairs (Market Basket Affinity)",
                "",
                "| Product A | Product B | Co-Orders | Support (%) | Conf A→B (%) | Lift |",
                "| :--- | :--- | ---: | ---: | ---: | ---: |",
            ]
        )
        for _, r in behav["frequently_bought_together"].head(10).iterrows():
            lines.append(
                f"| `{r['stock_code_a']}` {r['description_a'][:26]} | `{r['stock_code_b']}` {r['description_b'][:26]} | "
                f"{int(r['co_occurrence_invoices']):,} | {r['support_pct']:.2f}% | {r['confidence_a_to_b_pct']:.1f}% | {r['lift']:.2f}x |"
            )

    lines.extend(
        [
            "",
            "## 5. Documented Product Analysis Observations",
            "",
        ]
    )
    for obs in observations:
        lines.append(f"- {obs}")
    lines.append("")
    return "\n".join(lines)


def run_product_analysis_pipeline(
    processed_dir: str | Path = "data/processed",
    report_dir: str | Path = "reports",
    close_figures: bool = True,
) -> dict[str, Path]:
    """Execute complete Sprint 03 Part 3 Product Analysis pipeline and persist outputs."""
    proc_dir = Path(processed_dir)
    rep_dir = Path(report_dir)
    fig_dir = rep_dir / "figures" / "sprint03"
    fig_dir.mkdir(parents=True, exist_ok=True)

    clean_df = load_clean_transactions(proc_dir)
    total_invoices = int(clean_df["invoice_no"].nunique())

    prod_df = build_product_master_table(clean_df)
    perf = analyze_product_performance(prod_df, total_invoices)
    behav = analyze_product_behaviour(clean_df, prod_df)
    period_country = analyze_period_and_country_performance(clean_df, prod_df)
    observations = generate_product_observations(perf, behav, period_country)

    paths = {
        "product_features_parquet": proc_dir / "product_performance_features.parquet",
        "fig_top10": fig_dir / "prod_01_top10_rankings.png",
        "fig_least_trends": fig_dir / "prod_02_least_selling_and_trends.png",
        "fig_distributions": fig_dir / "prod_03_distributions.png",
        "fig_scatter": fig_dir / "prod_04_sales_vs_revenue_scatter.png",
        "report_json": rep_dir / "sprint03_product_analysis.json",
        "report_md": rep_dir / "sprint03_product_analysis.md",
    }

    prod_df.to_parquet(paths["product_features_parquet"], index=False)

    f1 = plot_top10_product_rankings(perf, paths["fig_top10"])
    f2 = plot_least_selling_and_trends(perf, period_country, paths["fig_least_trends"])
    f3 = plot_product_distributions(prod_df, paths["fig_distributions"])
    f4 = plot_sales_vs_revenue_scatter(prod_df, perf, paths["fig_scatter"])
    if close_figures:
        plt.close(f1)
        plt.close(f2)
        plt.close(f3)
        plt.close(f4)

    json_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "performance_kpis": perf["performance_kpis"],
        "top_10_by_quantity": perf["top_10_by_quantity"].to_dict(orient="records"),
        "top_10_by_revenue": perf["top_10_by_revenue"].to_dict(orient="records"),
        "top_10_by_frequency": perf["top_10_by_frequency"].to_dict(orient="records"),
        "least_selling_active": perf["least_selling_active"].to_dict(orient="records"),
        "high_revenue_low_volume": perf["high_revenue_low_volume"].to_dict(orient="records"),
        "high_volume_low_revenue": perf["high_volume_low_revenue"].to_dict(orient="records"),
        "behaviour_kpis": behav["behaviour_kpis"],
        "unusual_quantity_products": behav["unusual_quantity_products"].to_dict(orient="records"),
        "top_cancelled_by_units": behav["top_cancelled_by_units"].to_dict(orient="records"),
        "high_cancellation_rate_products": behav["high_cancellation_rate_products"].to_dict(orient="records"),
        "frequently_bought_together": behav["frequently_bought_together"].to_dict(orient="records"),
        "top_2011_growth_skus": period_country["top_2011_growth_skus"].to_dict(orient="records"),
        "top_q4_seasonal_skus": period_country["top_q4_seasonal_skus"].to_dict(orient="records"),
        "top_international_skus": period_country["top_international_skus"].to_dict(orient="records"),
        "top_sku_by_country": period_country["top_sku_by_country"].to_dict(orient="records"),
        "documented_observations": observations,
    }

    paths["report_json"].write_text(json.dumps(json_payload, indent=2, default=str), encoding="utf-8")
    paths["report_md"].write_text(
        render_product_markdown_report(perf, behav, period_country, observations),
        encoding="utf-8",
    )

    logger.info("Sprint 03 Part 3 Product Analysis complete. Artifacts written to %s", rep_dir)
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Sprint 03 Part 3 Product Analysis.")
    parser.add_argument("--processed-dir", type=str, default="data/processed")
    parser.add_argument("--report-dir", type=str, default="reports")
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()
    run_product_analysis_pipeline(processed_dir=args.processed_dir, report_dir=args.report_dir)
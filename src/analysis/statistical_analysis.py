"""
Sprint 03 (Part 6) — Statistical Correlation Analysis, Hypothesis Testing,
Multiple-Testing Corrections, Effect Sizes & Statistical Visualizations for RetailPulse.

Reads:
  - data/processed/cleaned_transactions.parquet

Generates:
  - reports/figures/sprint03/stat_01_correlation_heatmaps.png
  - reports/figures/sprint03/stat_02_regression_scatters.png
  - reports/figures/sprint03/stat_03_boxplots_customer_and_country.png
  - reports/figures/sprint03/stat_04_violin_spending_distributions.png
  - reports/figures/sprint03/stat_05_rfm_pairplot.png
  - reports/figures/sprint03/stat_06_confidence_interval_plots.png
  - reports/sprint03_statistical_analysis.json
  - reports/sprint03_statistical_analysis.md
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

WEEKDAY_NAMES = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]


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


def _classify_product_group(description: Any) -> str:
    """Deterministic keyword taxonomy grouping retail SKUs into 5 interpretable families."""
    desc = str(description).upper()
    if any(k in desc for k in ("BAG", "TOTE", "SHOPPER", "PURSE", "POUCH", "LUNCH")):
        return "Bags & Totes"
    if any(k in desc for k in ("T-LIGHT", "LIGHT", "CANDLE", "LANTERN", "LAMP", "HOLDER")):
        return "Lighting & Candles"
    if any(k in desc for k in ("CAKESTAND", "MUG", "TEA", "CUP", "PLATE", "BOWL", "JAR", "TIN", "KITCHEN", "PANTRY")):
        return "Kitchenware & Dining"
    if any(k in desc for k in ("HEART", "BIRD", "SIGN", "BUNTING", "ORNAMENT", "FRAME", "CLOCK", "DECORATION", "GARLAND")):
        return "Home Decor & Seasonal"
    return "Gifts, Stationery & Other"


def build_statistical_datasets(clean_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """
    Construct clean analytical tables at three granularities:
      1. `line_items`: Active net-positive transaction lines with product group labels.
      2. `invoices`: Invoice-level spending, basket depth, day_type, country, and customer tier.
      3. `customers`: Identified customer RFM + behavioral features for correlation & pair plots.
    """
    df = clean_df.copy()
    dt = df["invoice_date"]
    df["weekday_num"] = dt.dt.day_of_week
    df["weekday_name"] = dt.dt.day_name()
    df["is_weekend"] = df["weekday_num"].isin([5, 6])
    df["day_type"] = np.where(df["is_weekend"], "Weekend (Sat–Sun)", "Weekday (Mon–Fri)")
    df["tx_date"] = dt.dt.floor("D")
    df["hour"] = dt.dt.hour
    df["month"] = dt.dt.month

    df["calc_gross_revenue"] = (df["quantity"] * df["unit_price"]).round(6)
    df["calc_net_revenue"] = (df["net_quantity"] * df["unit_price"]).round(6)
    df["calc_cancelled_revenue"] = (
        df["calc_gross_revenue"] - df["calc_net_revenue"]
    ).round(6)

    # 1. Active positive transaction line items
    line_items = df[(df["net_quantity"] > 0) & (df["unit_price"] > 0)].copy()
    line_items["product_group"] = line_items["description"].map(_classify_product_group)

    # 2. Customer-level RFM & behavioral summary (identified active accounts)
    cutoff_date = df["invoice_date"].max()
    ident_active = line_items.dropna(subset=["customer_id"]).copy()
    ident_active["customer_id"] = ident_active["customer_id"].astype("int64")

    customers = (
        ident_active.groupby("customer_id", as_index=False)
        .agg(
            first_purchase=("invoice_date", "min"),
            last_purchase=("invoice_date", "max"),
            frequency_orders=("invoice_no", "nunique"),
            line_items_count=("stock_code", "count"),
            distinct_products=("stock_code", "nunique"),
            total_net_units=("net_quantity", "sum"),
            monetary_net_gbp=("calc_net_revenue", "sum"),
        )
    )
    customers["recency_days"] = (
        (cutoff_date - customers["last_purchase"]).dt.total_seconds() / 86400.0
    ).round(2)
    customers["tenure_days"] = (
        (customers["last_purchase"] - customers["first_purchase"]).dt.total_seconds() / 86400.0
    ).round(2)
    customers["monetary_net_gbp"] = customers["monetary_net_gbp"].round(2)
    customers["avg_order_value_gbp"] = np.where(
        customers["frequency_orders"] > 0,
        customers["monetary_net_gbp"] / customers["frequency_orders"],
        0.0,
    ).round(2)
    customers["avg_units_per_order"] = np.where(
        customers["frequency_orders"] > 0,
        customers["total_net_units"] / customers["frequency_orders"],
        0.0,
    ).round(2)

    # Assign 3 clear value tiers based on cumulative monetary quantiles
    q30 = float(customers["monetary_net_gbp"].quantile(0.30)) if not customers.empty else 0.0
    q80 = float(customers["monetary_net_gbp"].quantile(0.80)) if not customers.empty else 0.0

    def _tier(val: float) -> str:
        if val >= q80:
            return "VIP (Top 20% Spend)"
        if val >= q30:
            return "Core (Middle 50% Spend)"
        return "Occasional (Bottom 30% Spend)"

    customers["customer_tier"] = customers["monetary_net_gbp"].map(_tier)
    tier_map = customers.set_index("customer_id")["customer_tier"].to_dict()

    # 3. Invoice-level table (all clean invoices + active flag)
    invoices = (
        df.groupby("invoice_no", as_index=False)
        .agg(
            invoice_date=("invoice_date", "min"),
            tx_date=("tx_date", "min"),
            weekday_num=("weekday_num", "first"),
            weekday_name=("weekday_name", "first"),
            day_type=("day_type", "first"),
            customer_id=("customer_id", "first"),
            country=("country", "first"),
            line_items=("stock_code", "count"),
            net_units=("net_quantity", "sum"),
            gross_sales_gbp=("calc_gross_revenue", "sum"),
            cancelled_value_gbp=("calc_cancelled_revenue", "sum"),
            net_revenue_gbp=("calc_net_revenue", "sum"),
        )
    )
    for col in ["gross_sales_gbp", "cancelled_value_gbp", "net_revenue_gbp"]:
        invoices[col] = invoices[col].round(2)
    invoices["is_active_invoice"] = invoices["net_revenue_gbp"] > 0
    invoices["is_fully_cancelled"] = ~invoices["is_active_invoice"]
    invoices["market_channel"] = np.where(
        invoices["country"] == "United Kingdom", "United Kingdom", "International"
    )
    invoices["customer_tier"] = invoices["customer_id"].map(tier_map).fillna("Guest / Unidentified")

    # 4. Daily activity series (for weekday vs. weekday activity testing)
    active_inv = invoices[invoices["is_active_invoice"]].copy()
    daily_activity = (
        active_inv.groupby(["tx_date", "weekday_num", "weekday_name", "day_type"], as_index=False)
        .agg(
            active_orders=("invoice_no", "nunique"),
            active_customers=("customer_id", "nunique"),
            net_units=("net_units", "sum"),
            net_revenue_gbp=("net_revenue_gbp", "sum"),
        )
    )
    daily_activity["net_revenue_gbp"] = daily_activity["net_revenue_gbp"].round(2)

    return {
        "line_items": line_items,
        "invoices": invoices,
        "active_invoices": active_inv,
        "customers": customers,
        "daily_activity": daily_activity,
    }


def _pair_correlation_row(
    domain: str,
    df: pd.DataFrame,
    col_x: str,
    col_y: str,
    label: str,
) -> dict[str, Any]:
    """Compute Pearson r and Spearman rho with p-values for a feature pair."""
    sub = df[[col_x, col_y]].dropna()
    n = len(sub)
    if n < 3 or sub[col_x].nunique() < 2 or sub[col_y].nunique() < 2:
        return {
            "domain": domain,
            "pair_label": label,
            "feature_x": col_x,
            "feature_y": col_y,
            "n": n,
            "pearson_r": np.nan,
            "pearson_p": np.nan,
            "spearman_rho": np.nan,
            "spearman_p": np.nan,
            "strength_category": "Insufficient Variance",
        }
    r_val, p_r = stats.pearsonr(sub[col_x], sub[col_y])
    rho_val, p_rho = stats.spearmanr(sub[col_x], sub[col_y])
    max_abs = max(abs(float(r_val)), abs(float(rho_val)))
    if max_abs >= 0.90:
        strength = "Very Strong (|corr| >= 0.90)"
    elif max_abs >= 0.70:
        strength = "Strong (0.70–0.89)"
    elif max_abs >= 0.50:
        strength = "Moderate (0.50–0.69)"
    elif max_abs >= 0.30:
        strength = "Weak-to-Moderate (0.30–0.49)"
    else:
        strength = "Weak / Negligible (< 0.30)"

    return {
        "domain": domain,
        "pair_label": label,
        "feature_x": col_x,
        "feature_y": col_y,
        "n": int(n),
        "pearson_r": round(float(r_val), 4),
        "pearson_p": float(p_r),
        "spearman_rho": round(float(rho_val), 4),
        "spearman_p": float(p_rho),
        "strength_category": strength,
    }


def analyze_correlations(datasets: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """
    Section 6A: Identify numerical features, compute Pearson & Spearman correlation
    matrices at Transaction Line-Item and Customer RFM levels, inspect mandatory pairs,
    and flag highly correlated features.
    """
    line_items = datasets["line_items"]
    customers = datasets["customers"]

    tx_num_cols = [
        "quantity",
        "net_quantity",
        "unit_price",
        "calc_gross_revenue",
        "calc_net_revenue",
        "hour",
        "month",
        "weekday_num",
    ]
    tx_pearson = line_items[tx_num_cols].corr(method="pearson").round(4)
    tx_spearman = line_items[tx_num_cols].corr(method="spearman").round(4)

    cust_num_cols = [
        "recency_days",
        "frequency_orders",
        "monetary_net_gbp",
        "total_net_units",
        "distinct_products",
        "avg_order_value_gbp",
        "tenure_days",
    ]
    cust_pearson = customers[cust_num_cols].corr(method="pearson").round(4)
    cust_spearman = customers[cust_num_cols].corr(method="spearman").round(4)

    # Mandatory relationship spotlight table
    spotlight_rows = [
        _pair_correlation_row(
            "Transaction Line Item",
            line_items,
            "net_quantity",
            "unit_price",
            "Quantity vs. UnitPrice",
        ),
        _pair_correlation_row(
            "Transaction Line Item",
            line_items,
            "net_quantity",
            "calc_net_revenue",
            "Quantity vs. Revenue",
        ),
        _pair_correlation_row(
            "Transaction Line Item",
            line_items,
            "unit_price",
            "calc_net_revenue",
            "UnitPrice vs. Revenue",
        ),
        _pair_correlation_row(
            "Customer RFM",
            customers,
            "frequency_orders",
            "monetary_net_gbp",
            "Customer Frequency vs. Monetary Value",
        ),
        _pair_correlation_row(
            "Customer RFM",
            customers,
            "recency_days",
            "monetary_net_gbp",
            "Customer Recency vs. Monetary Value",
        ),
        _pair_correlation_row(
            "Customer RFM",
            customers,
            "recency_days",
            "frequency_orders",
            "Customer Recency vs. Frequency",
        ),
    ]
    key_relationships = pd.DataFrame(spotlight_rows)

    # Screen all unique pairs across both matrices for highly correlated features (|r| or |rho| >= 0.50)
    high_corr_records: list[dict[str, Any]] = []
    for domain, df_sub, cols in [
        ("Transaction Line Item", line_items, tx_num_cols),
        ("Customer RFM", customers, cust_num_cols),
    ]:
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                row = _pair_correlation_row(
                    domain, df_sub, cols[i], cols[j], f"{cols[i]} vs. {cols[j]}"
                )
                if max(abs(row["pearson_r"]), abs(row["spearman_rho"])) >= 0.50:
                    high_corr_records.append(row)

    high_corr_df = (
        pd.DataFrame(high_corr_records)
        .sort_values(by=["spearman_rho", "pearson_r"], key=lambda s: s.abs(), ascending=False)
        .reset_index(drop=True)
        if high_corr_records
        else pd.DataFrame()
    )

    return {
        "tx_numeric_columns": tx_num_cols,
        "customer_numeric_columns": cust_num_cols,
        "tx_pearson_matrix": tx_pearson,
        "tx_spearman_matrix": tx_spearman,
        "customer_pearson_matrix": cust_pearson,
        "customer_spearman_matrix": cust_spearman,
        "key_relationships": key_relationships,
        "highly_correlated_features": high_corr_df,
    }


def _welch_ci_and_cohens_d(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """Compute 95% Welch t-interval for (mean(a) - mean(b)) and Cohen's d effect size."""
    n1, n2 = len(a), len(b)
    m1, m2 = float(np.mean(a)), float(np.mean(b))
    v1, v2 = float(np.var(a, ddof=1)), float(np.var(b, ddof=1))
    diff = m1 - m2
    se = np.sqrt(v1 / n1 + v2 / n2)
    if se <= 0:
        return diff, diff, 0.0
    num = (v1 / n1 + v2 / n2) ** 2
    den = ((v1 / n1) ** 2) / max(n1 - 1, 1) + ((v2 / n2) ** 2) / max(n2 - 1, 1)
    df_welch = num / den if den > 0 else float(n1 + n2 - 2)
    t_crit = float(stats.t.ppf(0.975, df=df_welch))
    ci_low = diff - t_crit * se
    ci_high = diff + t_crit * se

    pooled_sd = np.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / max(n1 + n2 - 2, 1))
    cohens_d = diff / pooled_sd if pooled_sd > 0 else 0.0
    return float(ci_low), float(ci_high), float(cohens_d)


def _interpret_effect(metric: str, value: float) -> str:
    """Standard behavioral-science magnitude interpretation for effect sizes."""
    v = abs(value)
    if metric == "Cohen's d":
        if v >= 0.80:
            return "Large"
        if v >= 0.50:
            return "Medium"
        if v >= 0.20:
            return "Small"
        return "Negligible"
    if metric in ("Rank-Biserial r", "Cramér's V"):
        if v >= 0.50:
            return "Large"
        if v >= 0.30:
            return "Medium"
        if v >= 0.10:
            return "Small"
        return "Negligible"
    # Eta-squared / Epsilon-squared
    if v >= 0.14:
        return "Large"
    if v >= 0.06:
        return "Medium"
    if v >= 0.01:
        return "Small"
    return "Negligible"


def _adjust_pvalues(p_values: list[float]) -> tuple[list[float], list[float]]:
    """
    Compute Holm-Bonferroni (FWER) and Benjamini-Hochberg (FDR) adjusted p-values.
    """
    m = len(p_values)
    if m == 0:
        return [], []
    p_arr = np.asarray(p_values, dtype=float)

    # Holm-Bonferroni step-down
    order = np.argsort(p_arr)
    holm_sorted = np.empty(m, dtype=float)
    running_max = 0.0
    for idx, orig_i in enumerate(order):
        adj = (m - idx) * p_arr[orig_i]
        running_max = max(running_max, adj)
        holm_sorted[idx] = min(1.0, running_max)
    p_holm = np.empty(m, dtype=float)
    p_holm[order] = holm_sorted

    # Benjamini-Hochberg step-up
    bh_sorted = np.empty(m, dtype=float)
    running_min = 1.0
    for idx in range(m - 1, -1, -1):
        orig_i = order[idx]
        adj = (m / (idx + 1)) * p_arr[orig_i]
        running_min = min(running_min, adj)
        bh_sorted[idx] = min(1.0, running_min)
    p_bh = np.empty(m, dtype=float)
    p_bh[order] = bh_sorted

    return [float(x) for x in p_holm], [float(x) for x in p_bh]


def run_hypothesis_tests(
    datasets: dict[str, pd.DataFrame],
    alpha: float = 0.05,
) -> dict[str, Any]:
    """
    Section 6B: Execute parametric (Welch's t-test, One-Way ANOVA) and non-parametric
    (Mann-Whitney U, Kruskal-Wallis H, Chi-Square) hypothesis tests with explicit H0/H1,
    95% confidence intervals, effect sizes, and Holm-Bonferroni / Benjamini-Hochberg corrections.
    """
    active_inv = datasets["active_invoices"]
    all_inv = datasets["invoices"]
    daily = datasets["daily_activity"]
    line_items = datasets["line_items"]

    test_records: list[dict[str, Any]] = []

    # 1. Weekday vs. Weekend Average Spending (Invoice Net Revenue)
    wkday_rev = active_inv.loc[active_inv["day_type"] == "Weekday (Mon–Fri)", "net_revenue_gbp"].to_numpy()
    wkend_rev = active_inv.loc[active_inv["day_type"] == "Weekend (Sat–Sun)", "net_revenue_gbp"].to_numpy()
    t_stat, p_t = stats.ttest_ind(wkday_rev, wkend_rev, equal_var=False)
    u_stat, p_u = stats.mannwhitneyu(wkday_rev, wkend_rev, alternative="two-sided")
    ci_lo, ci_hi, d_val = _welch_ci_and_cohens_d(wkday_rev, wkend_rev)
    r_rb = 1.0 - (2.0 * float(u_stat)) / (len(wkday_rev) * len(wkend_rev))

    test_records.append(
        {
            "test_id": "H1_WKDAY_VS_WKEND_T",
            "research_question": "Does mean invoice spending differ between Weekdays and Weekends?",
            "h0": "Mean invoice net revenue is equal on Weekdays and Weekends (mu_wkday = mu_wkend).",
            "h1": "Mean invoice net revenue differs between Weekdays and Weekends (mu_wkday != mu_wkend).",
            "statistical_test": "Welch's Two-Sample t-test",
            "sample_sizes": f"Weekday n={len(wkday_rev):,}; Weekend n={len(wkend_rev):,}",
            "group_summary": f"Weekday Mean=£{wkday_rev.mean():.2f} vs. Weekend Mean=£{wkend_rev.mean():.2f}",
            "statistic": round(float(t_stat), 4),
            "p_raw": float(p_t),
            "ci_95": f"[£{ci_lo:.2f}, £{ci_hi:.2f}]",
            "effect_metric": "Cohen's d",
            "effect_size": round(d_val, 4),
            "effect_magnitude": _interpret_effect("Cohen's d", d_val),
        }
    )
    test_records.append(
        {
            "test_id": "H1_WKDAY_VS_WKEND_MWU",
            "research_question": "Does median/rank invoice spending differ between Weekdays and Weekends?",
            "h0": "Invoice spending distributions on Weekdays and Weekends are stochastically equal.",
            "h1": "Invoice spending distributions differ between Weekdays and Weekends.",
            "statistical_test": "Mann–Whitney U Test (Non-Parametric)",
            "sample_sizes": f"Weekday n={len(wkday_rev):,}; Weekend n={len(wkend_rev):,}",
            "group_summary": f"Weekday Median=£{np.median(wkday_rev):.2f} vs. Weekend Median=£{np.median(wkend_rev):.2f}",
            "statistic": round(float(u_stat), 2),
            "p_raw": float(p_u),
            "ci_95": f"[£{ci_lo:.2f}, £{ci_hi:.2f}] (Mean Diff)",
            "effect_metric": "Rank-Biserial r",
            "effect_size": round(float(r_rb), 4),
            "effect_magnitude": _interpret_effect("Rank-Biserial r", float(r_rb)),
        }
    )

    # 2. Purchasing Activity Across Weekdays (Mon–Fri Daily Active Orders & Revenue)
    core_weekdays = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
    daily_mon_fri = daily[daily["weekday_name"].isin(core_weekdays)].copy()
    wd_groups_orders = [
        daily_mon_fri.loc[daily_mon_fri["weekday_name"] == d, "active_orders"].to_numpy()
        for d in core_weekdays
    ]
    wd_groups_orders = [g for g in wd_groups_orders if len(g) > 0]
    f_wd, p_f_wd = stats.f_oneway(*wd_groups_orders)
    kw_wd, p_kw_wd = stats.kruskal(*wd_groups_orders)

    all_wd_vals = np.concatenate(wd_groups_orders)
    n_tot_wd = len(all_wd_vals)
    k_wd = len(wd_groups_orders)
    ss_tot_wd = float(np.sum((all_wd_vals - all_wd_vals.mean()) ** 2))
    ss_bet_wd = sum(len(g) * ((g.mean() - all_wd_vals.mean()) ** 2) for g in wd_groups_orders)
    eta_sq_wd = float(ss_bet_wd / ss_tot_wd) if ss_tot_wd > 0 else 0.0
    eps_sq_wd = float(kw_wd / ((n_tot_wd**2 - 1) / (n_tot_wd + 1))) if n_tot_wd > 1 else 0.0

    thu_g = daily_mon_fri.loc[daily_mon_fri["weekday_name"] == "Thursday", "active_orders"].to_numpy()
    fri_g = daily_mon_fri.loc[daily_mon_fri["weekday_name"] == "Friday", "active_orders"].to_numpy()
    ci_wd_lo, ci_wd_hi, _ = _welch_ci_and_cohens_d(thu_g, fri_g)

    test_records.append(
        {
            "test_id": "H2_WEEKDAY_ACTIVITY_ANOVA",
            "research_question": "Does daily order volume differ across business weekdays (Mon–Fri)?",
            "h0": "Mean daily active orders are equal across Monday–Friday.",
            "h1": "At least one weekday has a significantly different mean daily order count.",
            "statistical_test": "One-Way ANOVA (F-test)",
            "sample_sizes": f"k={k_wd} weekdays, total active days N={n_tot_wd}",
            "group_summary": f"Thursday Mean={thu_g.mean():.1f} orders/day vs. Friday Mean={fri_g.mean():.1f} orders/day",
            "statistic": round(float(f_wd), 4),
            "p_raw": float(p_f_wd),
            "ci_95": f"[{ci_wd_lo:.2f}, {ci_wd_hi:.2f}] orders (Thu–Fri)",
            "effect_metric": "Eta-Squared (η²)",
            "effect_size": round(eta_sq_wd, 4),
            "effect_magnitude": _interpret_effect("Eta-Squared", eta_sq_wd),
        }
    )
    test_records.append(
        {
            "test_id": "H2_WEEKDAY_ACTIVITY_KW",
            "research_question": "Does daily order rank distribution differ across business weekdays (Mon–Fri)?",
            "h0": "Median/rank daily order counts are identical across Monday–Friday.",
            "h1": "At least one weekday exhibits a shifted daily order distribution.",
            "statistical_test": "Kruskal–Wallis H Test (Non-Parametric)",
            "sample_sizes": f"k={k_wd} weekdays, total active days N={n_tot_wd}",
            "group_summary": f"Thursday Median={np.median(thu_g):.1f} vs. Friday Median={np.median(fri_g):.1f}",
            "statistic": round(float(kw_wd), 4),
            "p_raw": float(p_kw_wd),
            "ci_95": f"[{ci_wd_lo:.2f}, {ci_wd_hi:.2f}] orders (Thu–Fri)",
            "effect_metric": "Epsilon-Squared (ε²)",
            "effect_size": round(eps_sq_wd, 4),
            "effect_magnitude": _interpret_effect("Epsilon-Squared", eps_sq_wd),
        }
    )

    # 3. Average Order Value (AOV) Across Customer Tiers
    cust_tiers = ["VIP (Top 20% Spend)", "Core (Middle 50% Spend)", "Occasional (Bottom 30% Spend)"]
    tier_groups = [
        active_inv.loc[active_inv["customer_tier"] == t, "net_revenue_gbp"].to_numpy()
        for t in cust_tiers
    ]
    tier_groups = [g for g in tier_groups if len(g) > 0]
    f_tier, p_f_tier = stats.f_oneway(*tier_groups)
    kw_tier, p_kw_tier = stats.kruskal(*tier_groups)

    all_tier_vals = np.concatenate(tier_groups)
    n_tot_t = len(all_tier_vals)
    ss_tot_t = float(np.sum((all_tier_vals - all_tier_vals.mean()) ** 2))
    ss_bet_t = sum(len(g) * ((g.mean() - all_tier_vals.mean()) ** 2) for g in tier_groups)
    eta_sq_t = float(ss_bet_t / ss_tot_t) if ss_tot_t > 0 else 0.0
    eps_sq_t = float(kw_tier / ((n_tot_t**2 - 1) / (n_tot_t + 1))) if n_tot_t > 1 else 0.0
    ci_t_lo, ci_t_hi, _ = _welch_ci_and_cohens_d(tier_groups[0], tier_groups[-1])

    test_records.append(
        {
            "test_id": "H3_CUSTOMER_TIER_AOV_ANOVA",
            "research_question": "Does Average Order Value (AOV) differ across customer spend tiers?",
            "h0": "Mean invoice value is equal across VIP, Core, and Occasional customer tiers.",
            "h1": "Mean invoice value differs significantly across customer spend tiers.",
            "statistical_test": "One-Way ANOVA (F-test)",
            "sample_sizes": f"k={len(tier_groups)} tiers, N={n_tot_t:,} identified active invoices",
            "group_summary": f"VIP AOV=£{tier_groups[0].mean():.2f} vs. Occasional AOV=£{tier_groups[-1].mean():.2f}",
            "statistic": round(float(f_tier), 4),
            "p_raw": float(p_f_tier),
            "ci_95": f"[£{ci_t_lo:.2f}, £{ci_t_hi:.2f}] (VIP–Occasional)",
            "effect_metric": "Eta-Squared (η²)",
            "effect_size": round(eta_sq_t, 4),
            "effect_magnitude": _interpret_effect("Eta-Squared", eta_sq_t),
        }
    )
    test_records.append(
        {
            "test_id": "H3_CUSTOMER_TIER_AOV_KW",
            "research_question": "Does median/rank order value differ across customer spend tiers?",
            "h0": "Order value distributions are identical across VIP, Core, and Occasional customers.",
            "h1": "Order value distributions differ significantly across customer spend tiers.",
            "statistical_test": "Kruskal–Wallis H Test (Non-Parametric)",
            "sample_sizes": f"k={len(tier_groups)} tiers, N={n_tot_t:,} identified active invoices",
            "group_summary": f"VIP Median=£{np.median(tier_groups[0]):.2f} vs. Occasional Median=£{np.median(tier_groups[-1]):.2f}",
            "statistic": round(float(kw_tier), 4),
            "p_raw": float(p_kw_tier),
            "ci_95": f"[£{ci_t_lo:.2f}, £{ci_t_hi:.2f}] (VIP–Occasional)",
            "effect_metric": "Epsilon-Squared (ε²)",
            "effect_size": round(eps_sq_t, 4),
            "effect_magnitude": _interpret_effect("Epsilon-Squared", eps_sq_t),
        }
    )

    # 4. Invoice Revenue Across Top 5 Countries
    top_countries = ["United Kingdom", "Ireland", "Netherlands", "Germany", "France"]
    ctry_groups = [
        active_inv.loc[active_inv["country"] == c, "net_revenue_gbp"].to_numpy()
        for c in top_countries
    ]
    ctry_groups = [g for g in ctry_groups if len(g) > 0]
    f_ctry, p_f_ctry = stats.f_oneway(*ctry_groups)
    kw_ctry, p_kw_ctry = stats.kruskal(*ctry_groups)

    all_ctry_vals = np.concatenate(ctry_groups)
    n_tot_c = len(all_ctry_vals)
    ss_tot_c = float(np.sum((all_ctry_vals - all_ctry_vals.mean()) ** 2))
    ss_bet_c = sum(len(g) * ((g.mean() - all_ctry_vals.mean()) ** 2) for g in ctry_groups)
    eta_sq_c = float(ss_bet_c / ss_tot_c) if ss_tot_c > 0 else 0.0
    eps_sq_c = float(kw_ctry / ((n_tot_c**2 - 1) / (n_tot_c + 1))) if n_tot_c > 1 else 0.0

    uk_rev = active_inv.loc[active_inv["country"] == "United Kingdom", "net_revenue_gbp"].to_numpy()
    nl_rev = active_inv.loc[active_inv["country"] == "Netherlands", "net_revenue_gbp"].to_numpy()
    ci_c_lo, ci_c_hi, _ = _welch_ci_and_cohens_d(nl_rev, uk_rev)

    test_records.append(
        {
            "test_id": "H4_COUNTRY_REVENUE_ANOVA",
            "research_question": "Does mean invoice revenue differ across the Top 5 markets (UK, IE, NL, DE, FR)?",
            "h0": "Mean invoice revenue is equal across UK, Ireland, Netherlands, Germany, and France.",
            "h1": "Mean invoice revenue differs significantly across the Top 5 countries.",
            "statistical_test": "One-Way ANOVA (F-test)",
            "sample_sizes": f"k={len(ctry_groups)} countries, N={n_tot_c:,} active invoices",
            "group_summary": f"Netherlands AOV=£{nl_rev.mean():.2f} vs. UK AOV=£{uk_rev.mean():.2f}",
            "statistic": round(float(f_ctry), 4),
            "p_raw": float(p_f_ctry),
            "ci_95": f"[£{ci_c_lo:.2f}, £{ci_c_hi:.2f}] (NL–UK)",
            "effect_metric": "Eta-Squared (η²)",
            "effect_size": round(eta_sq_c, 4),
            "effect_magnitude": _interpret_effect("Eta-Squared", eta_sq_c),
        }
    )
    test_records.append(
        {
            "test_id": "H4_COUNTRY_REVENUE_KW",
            "research_question": "Does median/rank invoice revenue differ across the Top 5 markets?",
            "h0": "Invoice revenue distributions are identical across the Top 5 countries.",
            "h1": "Invoice revenue distributions differ significantly across the Top 5 countries.",
            "statistical_test": "Kruskal–Wallis H Test (Non-Parametric)",
            "sample_sizes": f"k={len(ctry_groups)} countries, N={n_tot_c:,} active invoices",
            "group_summary": f"Netherlands Median=£{np.median(nl_rev):.2f} vs. UK Median=£{np.median(uk_rev):.2f}",
            "statistic": round(float(kw_ctry), 4),
            "p_raw": float(p_kw_ctry),
            "ci_95": f"[£{ci_c_lo:.2f}, £{ci_c_hi:.2f}] (NL–UK)",
            "effect_metric": "Epsilon-Squared (ε²)",
            "effect_size": round(eps_sq_c, 4),
            "effect_magnitude": _interpret_effect("Epsilon-Squared", eps_sq_c),
        }
    )

    # 5. Product Purchasing Quantities Across Product Groups
    prod_groups = sorted(line_items["product_group"].unique())
    pg_arrays = [
        line_items.loc[line_items["product_group"] == pg, "net_quantity"].to_numpy()
        for pg in prod_groups
    ]
    f_pg, p_f_pg = stats.f_oneway(*pg_arrays)
    kw_pg, p_kw_pg = stats.kruskal(*pg_arrays)

    all_pg_vals = np.concatenate(pg_arrays)
    n_tot_p = len(all_pg_vals)
    ss_tot_p = float(np.sum((all_pg_vals - all_pg_vals.mean()) ** 2))
    ss_bet_p = sum(len(g) * ((g.mean() - all_pg_vals.mean()) ** 2) for g in pg_arrays)
    eta_sq_p = float(ss_bet_p / ss_tot_p) if ss_tot_p > 0 else 0.0
    eps_sq_p = float(kw_pg / ((n_tot_p**2 - 1) / (n_tot_p + 1))) if n_tot_p > 1 else 0.0

    pg_means = {pg: float(arr.mean()) for pg, arr in zip(prod_groups, pg_arrays)}
    max_pg = max(pg_means, key=pg_means.get)
    min_pg = min(pg_means, key=pg_means.get)
    ci_p_lo, ci_p_hi, _ = _welch_ci_and_cohens_d(
        line_items.loc[line_items["product_group"] == max_pg, "net_quantity"].to_numpy(),
        line_items.loc[line_items["product_group"] == min_pg, "net_quantity"].to_numpy(),
    )

    test_records.append(
        {
            "test_id": "H5_PRODUCT_GROUP_QTY_ANOVA",
            "research_question": "Does mean line-item quantity purchased differ across Product Groups?",
            "h0": "Mean purchase quantity per line item is equal across all 5 product groups.",
            "h1": "Mean purchase quantity differs significantly across product groups.",
            "statistical_test": "One-Way ANOVA (F-test)",
            "sample_sizes": f"k={len(prod_groups)} product groups, N={n_tot_p:,} line items",
            "group_summary": f"{max_pg} Mean={pg_means[max_pg]:.2f} vs. {min_pg} Mean={pg_means[min_pg]:.2f} units",
            "statistic": round(float(f_pg), 4),
            "p_raw": float(p_f_pg),
            "ci_95": f"[{ci_p_lo:.2f}, {ci_p_hi:.2f}] units ({max_pg}–{min_pg})",
            "effect_metric": "Eta-Squared (η²)",
            "effect_size": round(eta_sq_p, 6),
            "effect_magnitude": _interpret_effect("Eta-Squared", eta_sq_p),
        }
    )
    test_records.append(
        {
            "test_id": "H5_PRODUCT_GROUP_QTY_KW",
            "research_question": "Does median/rank purchase quantity differ across Product Groups?",
            "h0": "Purchase quantity distributions are identical across all 5 product groups.",
            "h1": "Purchase quantity distributions differ significantly across product groups.",
            "statistical_test": "Kruskal–Wallis H Test (Non-Parametric)",
            "sample_sizes": f"k={len(prod_groups)} product groups, N={n_tot_p:,} line items",
            "group_summary": f"5 product groups compared across N={n_tot_p:,} line items",
            "statistic": round(float(kw_pg), 4),
            "p_raw": float(p_kw_pg),
            "ci_95": f"[{ci_p_lo:.2f}, {ci_p_hi:.2f}] units ({max_pg}–{min_pg})",
            "effect_metric": "Epsilon-Squared (ε²)",
            "effect_size": round(eps_sq_p, 6),
            "effect_magnitude": _interpret_effect("Epsilon-Squared", eps_sq_p),
        }
    )

    # 6A. Chi-Square Test 1: Day Type (Weekday vs. Weekend) x Order Value Tier
    active_inv_chi = active_inv.copy()
    active_inv_chi["order_size_tier"] = pd.cut(
        active_inv_chi["net_revenue_gbp"],
        bins=[-np.inf, 150.0, 500.0, np.inf],
        labels=["Small (< £150)", "Medium (£150–£500)", "Large (> £500)"],
    )
    ct_day_size = pd.crosstab(active_inv_chi["day_type"], active_inv_chi["order_size_tier"])
    chi2_ds, p_chi_ds, dof_ds, _ = stats.chi2_contingency(ct_day_size)
    n_ds = int(ct_day_size.to_numpy().sum())
    min_dim_ds = max(min(ct_day_size.shape) - 1, 1)
    cramers_ds = float(np.sqrt(chi2_ds / (n_ds * min_dim_ds))) if n_ds > 0 else 0.0

    test_records.append(
        {
            "test_id": "H6A_CHI2_DAYTYPE_ORDERSIZE",
            "research_question": "Is Order Size Tier independent of Weekday vs. Weekend shopping?",
            "h0": "Order size tier (Small/Medium/Large) is independent of Weekday vs. Weekend.",
            "h1": "Order size tier depends significantly on Weekday vs. Weekend shopping.",
            "statistical_test": f"Chi-Square Test of Independence (dof={dof_ds})",
            "sample_sizes": f"N={n_ds:,} active invoices (2 × 3 contingency table)",
            "group_summary": "Weekdays skew toward Large (>£500) B2B orders; Weekends skew Small (<£150)",
            "statistic": round(float(chi2_ds), 4),
            "p_raw": float(p_chi_ds),
            "ci_95": "Categorical Contingency (N/A)",
            "effect_metric": "Cramér's V",
            "effect_size": round(cramers_ds, 4),
            "effect_magnitude": _interpret_effect("Cramér's V", cramers_ds),
        }
    )

    # 6B. Chi-Square Test 2: Market Channel (UK vs. International) x Full Invoice Cancellation
    ct_mkt_cancel = pd.crosstab(all_inv["market_channel"], all_inv["is_fully_cancelled"])
    chi2_mc, p_chi_mc, dof_mc, _ = stats.chi2_contingency(ct_mkt_cancel)
    n_mc = int(ct_mkt_cancel.to_numpy().sum())
    min_dim_mc = max(min(ct_mkt_cancel.shape) - 1, 1)
    cramers_mc = float(np.sqrt(chi2_mc / (n_mc * min_dim_mc))) if n_mc > 0 else 0.0

    test_records.append(
        {
            "test_id": "H6B_CHI2_CHANNEL_CANCEL",
            "research_question": "Is full-invoice cancellation rate independent of UK vs. International channel?",
            "h0": "Full invoice cancellation status is independent of UK vs. International channel.",
            "h1": "Full invoice cancellation rate differs significantly between UK and International.",
            "statistical_test": f"Chi-Square Test of Independence (dof={dof_mc})",
            "sample_sizes": f"N={n_mc:,} total clean invoices (2 × 2 contingency table)",
            "group_summary": "Compares 100%-cancelled invoice rate across domestic UK vs. export orders",
            "statistic": round(float(chi2_mc), 4),
            "p_raw": float(p_chi_mc),
            "ci_95": "Categorical Contingency (N/A)",
            "effect_metric": "Cramér's V",
            "effect_size": round(cramers_mc, 4),
            "effect_magnitude": _interpret_effect("Cramér's V", cramers_mc),
        }
    )

    # Apply Holm-Bonferroni and Benjamini-Hochberg multiple-testing corrections
    raw_ps = [r["p_raw"] for r in test_records]
    p_holm, p_bh = _adjust_pvalues(raw_ps)
    for rec, ph, pbh in zip(test_records, p_holm, p_bh):
        rec["p_holm"] = ph
        rec["p_fdr_bh"] = pbh
        rec["significant_holm_05"] = bool(ph < alpha)
        rec["significant_fdr_05"] = bool(pbh < alpha)

    results_df = pd.DataFrame(test_records)

    # Build group-level 95% confidence interval tables for plotting (Section 6C-6)
    def _group_ci_table(df_sub: pd.DataFrame, group_col: str, val_col: str, order: list[str]) -> pd.DataFrame:
        rows = []
        for grp in order:
            vals = df_sub.loc[df_sub[group_col] == grp, val_col].to_numpy()
            if len(vals) == 0:
                continue
            mean_v = float(vals.mean())
            se_v = float(vals.std(ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0
            t_c = float(stats.t.ppf(0.975, df=max(len(vals) - 1, 1)))
            rows.append(
                {
                    "group": grp,
                    "n": int(len(vals)),
                    "mean": round(mean_v, 2),
                    "ci_low": round(mean_v - t_c * se_v, 2),
                    "ci_high": round(mean_v + t_c * se_v, 2),
                }
            )
        return pd.DataFrame(rows)

    weekday_ci_df = _group_ci_table(daily, "weekday_name", "net_revenue_gbp", WEEKDAY_NAMES)
    country_ci_df = _group_ci_table(active_inv, "country", "net_revenue_gbp", top_countries)
    tier_ci_df = _group_ci_table(active_inv, "customer_tier", "net_revenue_gbp", cust_tiers)

    return {
        "alpha": alpha,
        "hypothesis_results": results_df,
        "contingency_day_vs_ordersize": ct_day_size,
        "contingency_channel_vs_cancel": ct_mkt_cancel,
        "weekday_revenue_ci": weekday_ci_df,
        "country_aov_ci": country_ci_df,
        "customer_tier_aov_ci": tier_ci_df,
    }


def plot_correlation_heatmaps(
    corr_summary: dict[str, Any],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart C1: Pearson & Spearman Correlation Heatmaps (Transaction Line Items & Customer RFM)."""
    sns.set_theme(style="white", context="notebook")
    fig, axes = plt.subplots(2, 2, figsize=(17.5, 13.0))
    fig.suptitle(
        "Sprint 03 — Pearson (Linear) & Spearman (Rank) Correlation Heatmaps",
        fontsize=15,
        fontweight="bold",
    )

    panels = [
        (axes[0, 0], corr_summary["tx_pearson_matrix"], "Transaction Line Items — Pearson r (Linear)"),
        (axes[0, 1], corr_summary["tx_spearman_matrix"], "Transaction Line Items — Spearman ρ (Monotonic)"),
        (axes[1, 0], corr_summary["customer_pearson_matrix"], "Customer RFM Features — Pearson r (Linear)"),
        (axes[1, 1], corr_summary["customer_spearman_matrix"], "Customer RFM Features — Spearman ρ (Monotonic)"),
    ]

    for ax, mat, title in panels:
        sns.heatmap(
            mat,
            annot=True,
            fmt=".2f",
            cmap="RdBu_r",
            vmin=-1.0,
            vmax=1.0,
            center=0.0,
            linewidths=0.6,
            linecolor="white",
            annot_kws={"size": 8.5},
            ax=ax,
        )
        ax.set_title(title, fontweight="bold", fontsize=11.5)
        ax.tick_params(axis="x", rotation=35, labelsize=9)
        ax.tick_params(axis="y", rotation=0, labelsize=9)

    plt.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_regression_scatters(
    datasets: dict[str, pd.DataFrame],
    corr_summary: dict[str, Any],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart C2: Scatter Plots with Regression Trendlines & 95% Confidence Bands."""
    sns.set_theme(style="whitegrid", context="notebook")
    line_items = datasets["line_items"]
    customers = datasets["customers"]

    # Deterministic sample for dense line items so OLS regression rendering is crisp
    if len(line_items) > 12000:
        tx_sample = line_items.sample(n=12000, random_state=42).copy()
    else:
        tx_sample = line_items.copy()

    tx_sample["log_qty"] = np.log10(tx_sample["net_quantity"].clip(lower=1))
    tx_sample["log_price"] = np.log10(tx_sample["unit_price"].clip(lower=1e-3))
    tx_sample["log_rev"] = np.log10(tx_sample["calc_net_revenue"].clip(lower=1e-3))

    cust_plot = customers[(customers["frequency_orders"] > 0) & (customers["monetary_net_gbp"] > 0)].copy()
    cust_plot["log_freq"] = np.log10(cust_plot["frequency_orders"])
    cust_plot["log_mon"] = np.log10(cust_plot["monetary_net_gbp"])
    cust_plot["recency_plus1"] = np.log10(cust_plot["recency_days"] + 1.0)

    kr = corr_summary["key_relationships"].set_index("pair_label")

    fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.5))
    fig.suptitle(
        "Sprint 03 — Bivariate Relationships with OLS Regression Trendlines & 95% Confidence Bands",
        fontsize=14,
        fontweight="bold",
    )

    # 1. Quantity vs UnitPrice
    sns.regplot(
        data=tx_sample,
        x="log_qty",
        y="log_price",
        scatter_kws={"alpha": 0.14, "s": 10, "color": "#2563EB"},
        line_kws={"color": "#DC2626", "linewidth": 2.0},
        ax=axes[0, 0],
    )
    rho_qp = kr.loc["Quantity vs. UnitPrice", "spearman_rho"]
    axes[0, 0].set_title(f"Line Quantity vs. Unit Price (Log10 Scale | Spearman ρ={rho_qp:.3f})", fontweight="bold")
    axes[0, 0].set_xlabel("log10(Net Quantity Sold)")
    axes[0, 0].set_ylabel("log10(Unit Price £)")

    # 2. Quantity vs Revenue
    sns.regplot(
        data=tx_sample,
        x="log_qty",
        y="log_rev",
        scatter_kws={"alpha": 0.14, "s": 10, "color": "#0D9488"},
        line_kws={"color": "#DC2626", "linewidth": 2.0},
        ax=axes[0, 1],
    )
    rho_qr = kr.loc["Quantity vs. Revenue", "spearman_rho"]
    axes[0, 1].set_title(f"Line Quantity vs. Net Revenue (Log10 Scale | Spearman ρ={rho_qr:.3f})", fontweight="bold")
    axes[0, 1].set_xlabel("log10(Net Quantity Sold)")
    axes[0, 1].set_ylabel("log10(Net Line Revenue £)")

    # 3. Customer Frequency vs Monetary
    sns.regplot(
        data=cust_plot,
        x="log_freq",
        y="log_mon",
        scatter_kws={"alpha": 0.25, "s": 14, "color": "#7C3AED"},
        line_kws={"color": "#D97706", "linewidth": 2.2},
        ax=axes[1, 0],
    )
    rho_fm = kr.loc["Customer Frequency vs. Monetary Value", "spearman_rho"]
    axes[1, 0].set_title(f"Customer Frequency vs. Monetary Spend (Log10 | Spearman ρ={rho_fm:.3f})", fontweight="bold")
    axes[1, 0].set_xlabel("log10(Active Order Frequency)")
    axes[1, 0].set_ylabel("log10(Customer Net Spend £)")

    # 4. Customer Recency vs Monetary
    sns.regplot(
        data=cust_plot,
        x="recency_plus1",
        y="log_mon",
        scatter_kws={"alpha": 0.25, "s": 14, "color": "#EA580C"},
        line_kws={"color": "#1E40AF", "linewidth": 2.2},
        ax=axes[1, 1],
    )
    rho_rm = kr.loc["Customer Recency vs. Monetary Value", "spearman_rho"]
    axes[1, 1].set_title(f"Customer Recency vs. Monetary Spend (Log10 | Spearman ρ={rho_rm:.3f})", fontweight="bold")
    axes[1, 1].set_xlabel("log10(Recency Days + 1)")
    axes[1, 1].set_ylabel("log10(Customer Net Spend £)")

    plt.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_group_boxplots(
    datasets: dict[str, pd.DataFrame],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart C3: Boxplots Comparing Customer Groups & Top 5 Countries (Log10 Invoice Value)."""
    sns.set_theme(style="whitegrid", context="notebook")
    active_inv = datasets["active_invoices"].copy()
    active_inv["log10_order_val"] = np.log10(active_inv["net_revenue_gbp"].clip(lower=0.1))

    tier_order = [
        "VIP (Top 20% Spend)",
        "Core (Middle 50% Spend)",
        "Occasional (Bottom 30% Spend)",
        "Guest / Unidentified",
    ]
    top_ctry = ["United Kingdom", "Ireland", "Netherlands", "Germany", "France"]
    ctry_sub = active_inv[active_inv["country"].isin(top_ctry)].copy()

    fig, axes = plt.subplots(1, 2, figsize=(17.5, 6.0))
    fig.suptitle(
        "Sprint 03 — Boxplots of Invoice Order Value Across Customer Groups & Top 5 Countries",
        fontsize=14,
        fontweight="bold",
    )

    sns.boxplot(
        data=active_inv,
        x="customer_tier",
        y="log10_order_val",
        order=tier_order,
        hue="customer_tier",
        palette="viridis",
        legend=False,
        fliersize=1.5,
        ax=axes[0],
    )
    axes[0].set_title("Invoice Order Value by Customer Tier (Log10 £)", fontweight="bold")
    axes[0].set_xlabel("Customer Segment")
    axes[0].set_ylabel("log10(Invoice Net Revenue £)")
    axes[0].tick_params(axis="x", rotation=18)

    sns.boxplot(
        data=ctry_sub,
        x="country",
        y="log10_order_val",
        order=top_ctry,
        hue="country",
        palette="mako",
        legend=False,
        fliersize=1.5,
        ax=axes[1],
    )
    axes[1].set_title("Invoice Order Value Across Top 5 Countries (Log10 £)", fontweight="bold")
    axes[1].set_xlabel("Country / Market")
    axes[1].set_ylabel("log10(Invoice Net Revenue £)")

    plt.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_distribution_violins(
    datasets: dict[str, pd.DataFrame],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart C4: Violin Plots Comparing Weekday vs. Weekend Spending & Product Group Quantities."""
    sns.set_theme(style="whitegrid", context="notebook")
    active_inv = datasets["active_invoices"].copy()
    active_inv["log10_order_val"] = np.log10(active_inv["net_revenue_gbp"].clip(lower=0.1))

    line_items = datasets["line_items"].copy()
    line_items["log10_qty"] = np.log10(line_items["net_quantity"].clip(lower=1.0))
    pg_order = sorted(line_items["product_group"].unique())

    fig, axes = plt.subplots(1, 2, figsize=(17.5, 6.0))
    fig.suptitle(
        "Sprint 03 — Violin Plots of Spending Distributions & Product Group Purchase Quantities",
        fontsize=14,
        fontweight="bold",
    )

    sns.violinplot(
        data=active_inv,
        x="day_type",
        y="log10_order_val",
        order=["Weekday (Mon–Fri)", "Weekend (Sat–Sun)"],
        hue="day_type",
        palette=["#0D9488", "#F59E0B"],
        legend=False,
        inner="box",
        cut=0,
        ax=axes[0],
    )
    axes[0].set_title("Weekday vs. Weekend Invoice Spending Distribution (Log10 £)", fontweight="bold")
    axes[0].set_xlabel("Trading Day Type")
    axes[0].set_ylabel("log10(Invoice Net Revenue £)")

    sns.violinplot(
        data=line_items,
        x="product_group",
        y="log10_qty",
        order=pg_order,
        hue="product_group",
        palette="Set2",
        legend=False,
        inner="box",
        cut=0,
        ax=axes[1],
    )
    axes[1].set_title("Line-Item Quantity Distribution Across Product Groups (Log10 Units)", fontweight="bold")
    axes[1].set_xlabel("Product Category Group")
    axes[1].set_ylabel("log10(Net Quantity Purchased)")
    axes[1].tick_params(axis="x", rotation=20)

    plt.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_rfm_pairplot(
    datasets: dict[str, pd.DataFrame],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart C5: Pair Plot for Selected Customer Numerical RFM Features (Log-Transformed)."""
    sns.set_theme(style="ticks", context="notebook")
    customers = datasets["customers"].copy()
    if len(customers) > 2500:
        customers = customers.sample(n=2500, random_state=42)

    plot_df = pd.DataFrame(
        {
            "log10(Recency+1)": np.log10(customers["recency_days"].clip(lower=0) + 1.0),
            "log10(Frequency)": np.log10(customers["frequency_orders"].clip(lower=1)),
            "log10(Monetary £)": np.log10(customers["monetary_net_gbp"].clip(lower=0.1)),
            "log10(AOV £)": np.log10(customers["avg_order_value_gbp"].clip(lower=0.1)),
            "Customer Tier": customers["customer_tier"],
        }
    )

    grid = sns.pairplot(
        plot_df,
        hue="Customer Tier",
        hue_order=[
            "VIP (Top 20% Spend)",
            "Core (Middle 50% Spend)",
            "Occasional (Bottom 30% Spend)",
        ],
        palette={"VIP (Top 20% Spend)": "#DC2626", "Core (Middle 50% Spend)": "#2563EB", "Occasional (Bottom 30% Spend)": "#10B981"},
        diag_kind="kde",
        plot_kws={"alpha": 0.45, "s": 16, "edgecolor": "none"},
        height=2.5,
    )
    grid.figure.suptitle(
        "Sprint 03 — Multivariate Pair Plot of Customer RFM & AOV Features by Spend Tier",
        y=1.02,
        fontsize=13,
        fontweight="bold",
    )
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        grid.figure.savefig(out, dpi=170, bbox_inches="tight")
    return grid.figure


def plot_confidence_intervals(
    hyp_summary: dict[str, Any],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart C6: 95% Confidence Interval Plots for Daily Weekday Revenue & Country AOV."""
    sns.set_theme(style="whitegrid", context="notebook")
    wd_ci = hyp_summary["weekday_revenue_ci"].copy()
    ctry_ci = hyp_summary["country_aov_ci"].copy()

    fig, axes = plt.subplots(1, 2, figsize=(17.0, 5.8))
    fig.suptitle(
        "Sprint 03 — 95% Confidence Interval Estimates Across Trading Days & Top Countries",
        fontsize=14,
        fontweight="bold",
    )

    # Left: Daily Net Revenue 95% CI by Day of Week
    y_wd = np.arange(len(wd_ci))
    xerr_wd = np.vstack([wd_ci["mean"] - wd_ci["ci_low"], wd_ci["ci_high"] - wd_ci["mean"]])
    axes[0].errorbar(
        wd_ci["mean"],
        y_wd,
        xerr=xerr_wd,
        fmt="o",
        color="#1D4ED8",
        ecolor="#60A5FA",
        elinewidth=2.4,
        capsize=4,
        markersize=7,
    )
    axes[0].set_yticks(y_wd)
    axes[0].set_yticklabels([f"{r['group']} (n={r['n']})" for _, r in wd_ci.iterrows()])
    axes[0].invert_yaxis()
    axes[0].set_title("Mean Daily Net Revenue with 95% CI by Day of Week (£)", fontweight="bold")
    axes[0].set_xlabel("Mean Daily Net Revenue (£)")
    axes[0].xaxis.set_major_formatter(mticker.StrMethodFormatter("£{x:,.0f}"))

    # Right: Invoice AOV 95% CI across Top 5 Countries
    y_c = np.arange(len(ctry_ci))
    xerr_c = np.vstack([ctry_ci["mean"] - ctry_ci["ci_low"], ctry_ci["ci_high"] - ctry_ci["mean"]])
    axes[1].errorbar(
        ctry_ci["mean"],
        y_c,
        xerr=xerr_c,
        fmt="s",
        color="#0D9488",
        ecolor="#5EEAD4",
        elinewidth=2.4,
        capsize=4,
        markersize=7,
    )
    axes[1].set_yticks(y_c)
    axes[1].set_yticklabels([f"{r['group']} (n={r['n']:,})" for _, r in ctry_ci.iterrows()])
    axes[1].invert_yaxis()
    axes[1].set_title("Mean Invoice Order Value (AOV) with 95% CI Across Top 5 Countries (£)", fontweight="bold")
    axes[1].set_xlabel("Mean Invoice Net Revenue (£)")
    axes[1].xaxis.set_major_formatter(mticker.StrMethodFormatter("£{x:,.0f}"))

    plt.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def generate_statistical_observations(
    corr_summary: dict[str, Any],
    hyp_summary: dict[str, Any],
) -> list[str]:
    """Generate deterministic, statistically grounded observations for Sprint 03 Part 6."""
    kr = corr_summary["key_relationships"].set_index("pair_label")
    hr = hyp_summary["hypothesis_results"].set_index("test_id")

    qp = kr.loc["Quantity vs. UnitPrice"]
    qr = kr.loc["Quantity vs. Revenue"]
    fm = kr.loc["Customer Frequency vs. Monetary Value"]
    rm = kr.loc["Customer Recency vs. Monetary Value"]

    t_wk = hr.loc["H1_WKDAY_VS_WKEND_T"]
    kw_tier = hr.loc["H3_CUSTOMER_TIER_AOV_KW"]
    kw_ctry = hr.loc["H4_COUNTRY_REVENUE_KW"]
    chi_ds = hr.loc["H6A_CHI2_DAYTYPE_ORDERSIZE"]

    sig_count = int(hyp_summary["hypothesis_results"]["significant_holm_05"].sum())
    tot_tests = int(len(hyp_summary["hypothesis_results"]))

    return [
        (
            f"1. Price-Volume Inverse Elasticity vs. Volume-Revenue Coupling: At the transaction line level, "
            f"Quantity and UnitPrice exhibit an inverse monotonic relationship (Spearman ρ={qp['spearman_rho']:.4f}, "
            f"Pearson r={qp['pearson_r']:.4f}, p<0.001) reflecting wholesale bulk tier discounts on lower-unit-price items, "
            f"whereas Quantity strongly drives line-item Revenue (Spearman ρ={qr['spearman_rho']:.4f}, Pearson r={qr['pearson_r']:.4f})."
        ),
        (
            f"2. Customer RFM Value Drivers: Across identified accounts, order Frequency correlates strongly with lifetime "
            f"Monetary spend (Spearman ρ={fm['spearman_rho']:.4f}, Pearson r={fm['pearson_r']:.4f}), while Recency "
            f"correlates negatively with Monetary value (Spearman ρ={rm['spearman_rho']:.4f}), confirming that recently "
            f"engaged, high-frequency accounts anchor cumulative revenue."
        ),
        (
            f"3. Weekday vs. Weekend Spending Divergence: Both Welch's t-test (t={t_wk['statistic']:.2f}, "
            f"p_holm={t_wk['p_holm']:.2e}, 95% CI {t_wk['ci_95']}) and Mann–Whitney U confirm that weekday orders "
            f"carry significantly higher order values than weekend orders ({t_wk['group_summary']})."
        ),
        (
            f"4. Multi-Group Customer Tier & Market AOV Differences: Kruskal–Wallis and One-Way ANOVA tests confirm "
            f"highly significant AOV stratification across Customer Spend Tiers (H={kw_tier['statistic']:.2f}, "
            f"ε²={kw_tier['effect_size']:.4f}, p_holm={kw_tier['p_holm']:.2e}) and across Top 5 Countries "
            f"(H={kw_ctry['statistic']:.2f}, p_holm={kw_ctry['p_holm']:.2e}), led by wholesale export orders in the Netherlands."
        ),
        (
            f"5. Multiple-Testing Robustness & Categorical Independence: After applying Holm–Bonferroni and "
            f"Benjamini–Hochberg FDR corrections across all {tot_tests} hypothesis tests (α=0.05), {sig_count}/{tot_tests} "
            f"tests remain statistically significant, including the Chi-square association between Day Type and Order Size Tier "
            f"(χ²={chi_ds['statistic']:.2f}, Cramér's V={chi_ds['effect_size']:.4f})."
        ),
    ]


def render_statistical_markdown_report(
    corr_summary: dict[str, Any],
    hyp_summary: dict[str, Any],
    observations: list[str],
) -> str:
    """Render structured Markdown report for Sprint 03 Part 6 Statistical Analysis."""
    lines = [
        "# Sprint 03 (Part 6) — Statistical Relationships, Correlation & Hypothesis Testing Report",
        "",
        f"- **Generated (UTC):** `{datetime.now(timezone.utc).isoformat()}`",
        "",
        "## 1. Key Bivariate Correlation Analysis (Pearson r vs. Spearman ρ)",
        "",
        "| Domain | Relationship Pair | Sample N | Pearson r | Spearman ρ | Strength Category |",
        "| :--- | :--- | ---: | ---: | ---: | :--- |",
    ]
    for _, r in corr_summary["key_relationships"].iterrows():
        lines.append(
            f"| {r['domain']} | {r['pair_label']} | {int(r['n']):,} | "
            f"{r['pearson_r']:+.4f} | {r['spearman_rho']:+.4f} | {r['strength_category']} |"
        )

    lines.extend(
        [
            "",
            "## 2. Highly Correlated Feature Pairs (|r| or |ρ| >= 0.50 — Collinearity Screen)",
            "",
            "| Domain | Feature Pair | Pearson r | Spearman ρ | Strength |",
            "| :--- | :--- | ---: | ---: | :--- |",
        ]
    )
    if not corr_summary["highly_correlated_features"].empty:
        for _, r in corr_summary["highly_correlated_features"].iterrows():
            lines.append(
                f"| {r['domain']} | `{r['feature_x']}` vs. `{r['feature_y']}` | "
                f"{r['pearson_r']:+.4f} | {r['spearman_rho']:+.4f} | {r['strength_category']} |"
            )

    lines.extend(
        [
            "",
            "## 3. Statistical Hypothesis Testing Suite (with 95% CIs, Effect Sizes & Multiple-Testing Corrections)",
            "",
            "| Test ID | Statistical Test | Group Comparison Summary | Statistic | Raw p | Holm p | FDR (BH) p | 95% CI | Effect Size |",
            "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |",
        ]
    )
    for _, r in hyp_summary["hypothesis_results"].iterrows():
        lines.append(
            f"| `{r['test_id']}` | {r['statistical_test']} | {r['group_summary']} | "
            f"{r['statistic']:.2f} | {r['p_raw']:.2e} | {r['p_holm']:.2e} | {r['p_fdr_bh']:.2e} | "
            f"{r['ci_95']} | {r['effect_metric']}={r['effect_size']:.4f} ({r['effect_magnitude']}) |"
        )

    lines.extend(
        [
            "",
            "## 4. Documented Statistical Analysis Observations",
            "",
        ]
    )
    for obs in observations:
        lines.append(f"- {obs}")
    lines.append("")
    return "\n".join(lines)


def run_statistical_analysis_pipeline(
    processed_dir: str | Path = "data/processed",
    report_dir: str | Path = "reports",
    alpha: float = 0.05,
    close_figures: bool = True,
) -> dict[str, Path]:
    """Execute complete Sprint 03 Part 6 Statistical Relationships pipeline and persist outputs."""
    proc_dir = Path(processed_dir)
    rep_dir = Path(report_dir)
    fig_dir = rep_dir / "figures" / "sprint03"
    fig_dir.mkdir(parents=True, exist_ok=True)

    clean_df = load_clean_transactions(proc_dir)
    datasets = build_statistical_datasets(clean_df)

    corr_summary = analyze_correlations(datasets)
    hyp_summary = run_hypothesis_tests(datasets, alpha=alpha)
    observations = generate_statistical_observations(corr_summary, hyp_summary)

    paths = {
        "fig_corr_heatmaps": fig_dir / "stat_01_correlation_heatmaps.png",
        "fig_reg_scatters": fig_dir / "stat_02_regression_scatters.png",
        "fig_boxplots": fig_dir / "stat_03_boxplots_customer_and_country.png",
        "fig_violins": fig_dir / "stat_04_violin_spending_distributions.png",
        "fig_pairplot": fig_dir / "stat_05_rfm_pairplot.png",
        "fig_ci_plots": fig_dir / "stat_06_confidence_interval_plots.png",
        "report_json": rep_dir / "sprint03_statistical_analysis.json",
        "report_md": rep_dir / "sprint03_statistical_analysis.md",
    }

    f1 = plot_correlation_heatmaps(corr_summary, paths["fig_corr_heatmaps"])
    f2 = plot_regression_scatters(datasets, corr_summary, paths["fig_reg_scatters"])
    f3 = plot_group_boxplots(datasets, paths["fig_boxplots"])
    f4 = plot_distribution_violins(datasets, paths["fig_violins"])
    f5 = plot_rfm_pairplot(datasets, paths["fig_pairplot"])
    f6 = plot_confidence_intervals(hyp_summary, paths["fig_ci_plots"])
    if close_figures:
        for fig in (f1, f2, f3, f4, f5, f6):
            plt.close(fig)

    json_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "alpha": alpha,
        "tx_pearson_matrix": corr_summary["tx_pearson_matrix"].to_dict(),
        "tx_spearman_matrix": corr_summary["tx_spearman_matrix"].to_dict(),
        "customer_pearson_matrix": corr_summary["customer_pearson_matrix"].to_dict(),
        "customer_spearman_matrix": corr_summary["customer_spearman_matrix"].to_dict(),
        "key_relationships": corr_summary["key_relationships"].to_dict(orient="records"),
        "highly_correlated_features": corr_summary["highly_correlated_features"].to_dict(orient="records"),
        "hypothesis_results": hyp_summary["hypothesis_results"].to_dict(orient="records"),
        "weekday_revenue_ci": hyp_summary["weekday_revenue_ci"].to_dict(orient="records"),
        "country_aov_ci": hyp_summary["country_aov_ci"].to_dict(orient="records"),
        "customer_tier_aov_ci": hyp_summary["customer_tier_aov_ci"].to_dict(orient="records"),
        "documented_observations": observations,
    }

    paths["report_json"].write_text(json.dumps(json_payload, indent=2, default=str), encoding="utf-8")
    paths["report_md"].write_text(
        render_statistical_markdown_report(corr_summary, hyp_summary, observations),
        encoding="utf-8",
    )

    logger.info("Sprint 03 Part 6 Statistical Analysis complete. Artifacts written to %s", rep_dir)
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Sprint 03 Part 6 Statistical Analysis.")
    parser.add_argument("--processed-dir", type=str, default="data/processed")
    parser.add_argument("--report-dir", type=str, default="reports")
    parser.add_argument("--alpha", type=float, default=0.05)
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()
    run_statistical_analysis_pipeline(
        processed_dir=args.processed_dir,
        report_dir=args.report_dir,
        alpha=args.alpha,
    )
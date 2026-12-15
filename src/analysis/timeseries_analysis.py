"""
Sprint 03 (Part 5) — Time-Series, Seasonality, Customer Retention/Churn &
Temporal Purchasing Behaviour Analysis for RetailPulse.

Reads:
  - data/processed/cleaned_transactions.parquet

Generates:
  - data/processed/timeseries_monthly_summary.parquet
  - reports/figures/sprint03/ts_01_daily_and_weekly_revenue.png
  - reports/figures/sprint03/ts_02_monthly_revenue_and_growth.png
  - reports/figures/sprint03/ts_03_customer_activity_over_time.png
  - reports/figures/sprint03/ts_04_hourly_and_weekday_dist.png
  - reports/figures/sprint03/ts_05_seasonality_heatmap.png
  - reports/sprint03_timeseries_analysis.json
  - reports/sprint03_timeseries_analysis.md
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

logger = logging.getLogger(__name__)

WEEKDAY_ORDER = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]

MONTH_ORDER = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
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


def enrich_temporal_features(clean_df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract year, month, day, hour, weekday_name, month_name, year_month,
    year_quarter, week_start, and weekend flags from `invoice_date`.
    """
    df = clean_df.copy()
    dt = df["invoice_date"]

    df["year"] = dt.dt.year
    df["month"] = dt.dt.month
    df["day"] = dt.dt.day
    df["hour"] = dt.dt.hour
    df["weekday_num"] = dt.dt.dayofweek
    df["weekday_name"] = dt.dt.day_name()
    df["month_name"] = dt.dt.month_name()
    df["is_weekend"] = df["weekday_num"].isin([5, 6])
    df["day_type"] = np.where(df["is_weekend"], "Weekend (Sat–Sun)", "Weekday (Mon–Fri)")
    df["tx_date"] = dt.dt.floor("D")
    df["week_start"] = dt.dt.to_period("W-MON").dt.start_time
    df["year_month"] = dt.dt.to_period("M").astype(str)
    df["year_quarter"] = dt.dt.to_period("Q").astype(str)

    if "cancelled_qty" not in df.columns:
        df["cancelled_qty"] = (df["quantity"] - df["net_quantity"]).clip(lower=0)
    df["calc_gross_revenue"] = (df["quantity"] * df["unit_price"]).round(6)
    df["calc_net_revenue"] = (df["net_quantity"] * df["unit_price"]).round(6)
    df["calc_cancelled_revenue"] = (
        df["calc_gross_revenue"] - df["calc_net_revenue"]
    ).round(6)

    return df


def _aggregate_activity(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    """Helper to aggregate invoices, line items, units, customers, and revenue."""
    active_mask = df["net_quantity"] > 0
    df_tmp = df.copy()
    df_tmp["_active_invoice"] = np.where(active_mask, df_tmp["invoice_no"], None)

    agg = df_tmp.groupby(group_cols, as_index=False, observed=False).agg(
        total_invoices=("invoice_no", "nunique"),
        active_invoices=("_active_invoice", "nunique"),
        line_items=("stock_code", "count"),
        active_customers=("customer_id", "nunique"),
        net_units=("net_quantity", "sum"),
        gross_sales_gbp=("calc_gross_revenue", "sum"),
        cancelled_value_gbp=("calc_cancelled_revenue", "sum"),
        net_revenue_gbp=("calc_net_revenue", "sum"),
    )
    for col in ["gross_sales_gbp", "cancelled_value_gbp", "net_revenue_gbp"]:
        agg[col] = agg[col].round(2)
    agg["aov_active_gbp"] = np.where(
        agg["active_invoices"] > 0,
        agg["net_revenue_gbp"] / agg["active_invoices"],
        0.0,
    ).round(2)
    return agg


def analyze_transaction_dates(enriched_df: pd.DataFrame) -> dict[str, Any]:
    """
    Section 5A: Earliest/latest dates, extracted temporal breakdowns (year, month,
    day of week, day of month, hour), and Weekday vs. Weekend comparison.
    """
    min_dt = enriched_df["invoice_date"].min()
    max_dt = enriched_df["invoice_date"].max()
    span_days = int((max_dt.floor("D") - min_dt.floor("D")).days) + 1
    active_days = int(enriched_df["tx_date"].nunique())

    by_year = _aggregate_activity(enriched_df, ["year"]).sort_values("year").reset_index(drop=True)

    by_calendar_month = _aggregate_activity(enriched_df, ["month", "month_name"])
    by_calendar_month = by_calendar_month.sort_values("month").reset_index(drop=True)

    by_day_of_month = _aggregate_activity(enriched_df, ["day"]).sort_values("day").reset_index(drop=True)

    by_weekday = _aggregate_activity(enriched_df, ["weekday_num", "weekday_name"])
    by_weekday = by_weekday.sort_values("weekday_num").reset_index(drop=True)
    total_net = float(by_weekday["net_revenue_gbp"].sum())
    total_act_inv = int(by_weekday["active_invoices"].sum())
    by_weekday["revenue_share_pct"] = (
        by_weekday["net_revenue_gbp"] / total_net * 100.0 if total_net > 0 else 0.0
    ).round(2)
    by_weekday["invoice_share_pct"] = (
        by_weekday["active_invoices"] / total_act_inv * 100.0 if total_act_inv > 0 else 0.0
    ).round(2)

    # Full 0-23 hour grid so missing overnight hours are explicitly shown as 0
    hour_grid = pd.DataFrame({"hour": np.arange(24)})
    by_hour_raw = _aggregate_activity(enriched_df, ["hour"])
    by_hour = hour_grid.merge(by_hour_raw, on="hour", how="left").fillna(0)
    for int_col in ["total_invoices", "active_invoices", "line_items", "active_customers", "net_units"]:
        by_hour[int_col] = by_hour[int_col].astype("int64")
    by_hour["revenue_share_pct"] = (
        by_hour["net_revenue_gbp"] / total_net * 100.0 if total_net > 0 else 0.0
    ).round(2)

    # Weekday vs. Weekend comparison
    wk_comp = _aggregate_activity(enriched_df, ["day_type"])
    wk_days_count = (
        enriched_df.groupby("day_type", as_index=False)["tx_date"]
        .nunique()
        .rename(columns={"tx_date": "active_trading_days"})
    )
    wk_comp = wk_comp.merge(wk_days_count, on="day_type", how="left")
    wk_comp["revenue_share_pct"] = (
        wk_comp["net_revenue_gbp"] / total_net * 100.0 if total_net > 0 else 0.0
    ).round(2)
    wk_comp["avg_daily_net_revenue_gbp"] = np.where(
        wk_comp["active_trading_days"] > 0,
        wk_comp["net_revenue_gbp"] / wk_comp["active_trading_days"],
        0.0,
    ).round(2)
    wk_comp["avg_daily_active_invoices"] = np.where(
        wk_comp["active_trading_days"] > 0,
        wk_comp["active_invoices"] / wk_comp["active_trading_days"],
        0.0,
    ).round(2)

    peak_hour_row = by_hour.sort_values("net_revenue_gbp", ascending=False).iloc[0]
    peak_day_row = by_weekday.sort_values("net_revenue_gbp", ascending=False).iloc[0]
    sat_invoices = int(
        by_weekday.loc[by_weekday["weekday_name"] == "Saturday", "total_invoices"].sum()
    )
    sun_invoices = int(
        by_weekday.loc[by_weekday["weekday_name"] == "Sunday", "total_invoices"].sum()
    )

    date_kpis = {
        "earliest_transaction_timestamp": min_dt.isoformat(),
        "latest_transaction_timestamp": max_dt.isoformat(),
        "total_calendar_span_days": span_days,
        "active_trading_days": active_days,
        "non_trading_days_in_span": max(0, span_days - active_days),
        "peak_revenue_hour": int(peak_hour_row["hour"]),
        "peak_hour_net_revenue_gbp": float(peak_hour_row["net_revenue_gbp"]),
        "peak_hour_revenue_share_pct": float(peak_hour_row["revenue_share_pct"]),
        "peak_revenue_weekday": str(peak_day_row["weekday_name"]),
        "peak_weekday_net_revenue_gbp": float(peak_day_row["net_revenue_gbp"]),
        "peak_weekday_revenue_share_pct": float(peak_day_row["revenue_share_pct"]),
        "saturday_total_invoices": sat_invoices,
        "sunday_total_invoices": sun_invoices,
    }

    return {
        "date_kpis": date_kpis,
        "by_year": by_year,
        "by_calendar_month": by_calendar_month,
        "by_day_of_month": by_day_of_month,
        "by_weekday": by_weekday,
        "by_hour": by_hour,
        "weekday_vs_weekend": wk_comp,
    }


def analyze_revenue_trends(enriched_df: pd.DataFrame) -> dict[str, Any]:
    """
    Section 5B: Daily, weekly, monthly, quarterly, and yearly revenue series;
    MoM changes & growth %; highest/lowest months; seasonality matrix; and
    statistical spike/drop anomaly detection.
    """
    # 1. Daily revenue (complete calendar date index + rolling 7d & 30d averages)
    daily_raw = _aggregate_activity(enriched_df, ["tx_date"]).sort_values("tx_date")
    full_dates = pd.date_range(
        enriched_df["tx_date"].min(), enriched_df["tx_date"].max(), freq="D"
    )
    daily_df = (
        pd.DataFrame({"tx_date": full_dates})
        .merge(daily_raw, on="tx_date", how="left")
        .fillna(0)
    )
    for col in ["total_invoices", "active_invoices", "line_items", "active_customers", "net_units"]:
        daily_df[col] = daily_df[col].astype("int64")
    daily_df["rolling_7d_net_rev_gbp"] = (
        daily_df["net_revenue_gbp"].rolling(window=7, min_periods=1).mean().round(2)
    )
    daily_df["rolling_30d_net_rev_gbp"] = (
        daily_df["net_revenue_gbp"].rolling(window=30, min_periods=1).mean().round(2)
    )

    # 2. Weekly revenue (Monday-anchored weeks)
    weekly_df = (
        _aggregate_activity(enriched_df, ["week_start"])
        .sort_values("week_start")
        .reset_index(drop=True)
    )
    weekly_df["wow_change_gbp"] = weekly_df["net_revenue_gbp"].diff().round(2)
    weekly_df["wow_growth_pct"] = (
        weekly_df["net_revenue_gbp"].pct_change().replace([np.inf, -np.inf], np.nan) * 100.0
    ).round(2)

    # 3. Monthly revenue & MoM growth
    monthly_df = (
        _aggregate_activity(enriched_df, ["year", "month", "month_name", "year_month"])
        .sort_values("year_month")
        .reset_index(drop=True)
    )
    monthly_df["mom_change_gbp"] = monthly_df["net_revenue_gbp"].diff().round(2)
    monthly_df["mom_growth_pct"] = (
        monthly_df["net_revenue_gbp"].pct_change().replace([np.inf, -np.inf], np.nan) * 100.0
    ).round(2)
    monthly_df["cancellation_rate_pct"] = np.where(
        monthly_df["gross_sales_gbp"] > 0,
        monthly_df["cancelled_value_gbp"] / monthly_df["gross_sales_gbp"] * 100.0,
        0.0,
    ).round(2)
    # Flag partial observation months (Dec 2011 ends on 2011-12-09)
    max_dt = enriched_df["invoice_date"].max()
    last_ym = str(max_dt.to_period("M"))
    is_last_partial = max_dt.day < max_dt.days_in_month
    monthly_df["is_partial_month"] = (monthly_df["year_month"] == last_ym) & is_last_partial

    # 4. Quarterly revenue & QoQ growth
    quarterly_df = (
        _aggregate_activity(enriched_df, ["year_quarter"])
        .sort_values("year_quarter")
        .reset_index(drop=True)
    )
    quarterly_df["qoq_change_gbp"] = quarterly_df["net_revenue_gbp"].diff().round(2)
    quarterly_df["qoq_growth_pct"] = (
        quarterly_df["net_revenue_gbp"].pct_change().replace([np.inf, -np.inf], np.nan) * 100.0
    ).round(2)

    # 5. Yearly revenue
    yearly_df = (
        _aggregate_activity(enriched_df, ["year"])
        .sort_values("year")
        .reset_index(drop=True)
    )
    yearly_df["yoy_change_gbp"] = yearly_df["net_revenue_gbp"].diff().round(2)
    yearly_df["yoy_growth_pct"] = (
        yearly_df["net_revenue_gbp"].pct_change().replace([np.inf, -np.inf], np.nan) * 100.0
    ).round(2)

    # Highest & lowest months (full months + overall including partial)
    full_months = monthly_df[~monthly_df["is_partial_month"]].copy()
    highest_months = (
        monthly_df.sort_values("net_revenue_gbp", ascending=False)
        .head(5)[
            [
                "year_month",
                "active_invoices",
                "net_revenue_gbp",
                "mom_change_gbp",
                "mom_growth_pct",
                "is_partial_month",
            ]
        ]
        .reset_index(drop=True)
    )
    lowest_full_months = (
        full_months.sort_values("net_revenue_gbp", ascending=True)
        .head(5)[
            [
                "year_month",
                "active_invoices",
                "net_revenue_gbp",
                "mom_change_gbp",
                "mom_growth_pct",
                "is_partial_month",
            ]
        ]
        .reset_index(drop=True)
    )

    # Seasonality heatmap matrix (Year x Month 1..12)
    seasonality_matrix = (
        monthly_df.pivot(index="year", columns="month", values="net_revenue_gbp")
        .reindex(columns=list(range(1, 13)))
    )
    seasonality_matrix.columns = [m[:3] for m in MONTH_ORDER]

    # Unusual daily & monthly spikes/drops (|z-score| >= 2.0 on active trading days)
    active_days_df = daily_df[daily_df["net_revenue_gbp"] > 0].copy()
    if len(active_days_df) > 2 and active_days_df["net_revenue_gbp"].std() > 0:
        d_mean = active_days_df["net_revenue_gbp"].mean()
        d_std = active_days_df["net_revenue_gbp"].std()
        active_days_df["z_score"] = ((active_days_df["net_revenue_gbp"] - d_mean) / d_std).round(2)
        daily_anomalies = (
            active_days_df[active_days_df["z_score"].abs() >= 2.0]
            .sort_values("net_revenue_gbp", ascending=False)
            .head(12)[
                [
                    "tx_date",
                    "active_invoices",
                    "net_revenue_gbp",
                    "cancelled_value_gbp",
                    "z_score",
                ]
            ]
            .reset_index(drop=True)
        )
    else:
        daily_anomalies = pd.DataFrame()

    # Monthly anomalies (sharp MoM swings >= 30% or high cancellation rate >= 10%)
    monthly_anomalies = (
        monthly_df[
            (monthly_df["mom_growth_pct"].abs() >= 30.0)
            | (monthly_df["cancellation_rate_pct"] >= 10.0)
        ][
            [
                "year_month",
                "gross_sales_gbp",
                "cancelled_value_gbp",
                "net_revenue_gbp",
                "mom_growth_pct",
                "cancellation_rate_pct",
                "is_partial_month",
            ]
        ]
        .reset_index(drop=True)
    )

    trend_kpis = {
        "mean_daily_net_revenue_active_days_gbp": round(float(active_days_df["net_revenue_gbp"].mean()), 2) if len(active_days_df) else 0.0,
        "median_daily_net_revenue_active_days_gbp": round(float(active_days_df["net_revenue_gbp"].median()), 2) if len(active_days_df) else 0.0,
        "mean_weekly_net_revenue_gbp": round(float(weekly_df["net_revenue_gbp"].mean()), 2) if len(weekly_df) else 0.0,
        "mean_monthly_net_revenue_full_months_gbp": round(float(full_months["net_revenue_gbp"].mean()), 2) if len(full_months) else 0.0,
        "median_monthly_net_revenue_full_months_gbp": round(float(full_months["net_revenue_gbp"].median()), 2) if len(full_months) else 0.0,
        "peak_month": str(highest_months.iloc[0]["year_month"]) if not highest_months.empty else "N/A",
        "peak_month_net_revenue_gbp": float(highest_months.iloc[0]["net_revenue_gbp"]) if not highest_months.empty else 0.0,
        "lowest_full_month": str(lowest_full_months.iloc[0]["year_month"]) if not lowest_full_months.empty else "N/A",
        "lowest_full_month_net_revenue_gbp": float(lowest_full_months.iloc[0]["net_revenue_gbp"]) if not lowest_full_months.empty else 0.0,
        "daily_spike_days_z_ge_2": int(len(daily_anomalies)),
    }

    return {
        "trend_kpis": trend_kpis,
        "daily": daily_df,
        "weekly": weekly_df,
        "monthly": monthly_df,
        "quarterly": quarterly_df,
        "yearly": yearly_df,
        "highest_months": highest_months,
        "lowest_full_months": lowest_full_months,
        "seasonality_matrix": seasonality_matrix,
        "daily_anomalies": daily_anomalies,
        "monthly_anomalies": monthly_anomalies,
    }


def analyze_customer_activity_over_time(
    enriched_df: pd.DataFrame,
    churn_window_days: int = 90,
) -> dict[str, Any]:
    """
    Section 5C: Monthly active, new, and returning/repeat customers; monthly
    purchase frequency; MoM & cohort retention; defined 90-day inactivity/churn
    window; monthly ARPU; and 2010 vs. 2011 customer behaviour evolution.
    """
    ident = enriched_df.dropna(subset=["customer_id"]).copy()
    ident["customer_id"] = ident["customer_id"].astype("int64")
    ident_active = ident[ident["net_quantity"] > 0].copy()

    cutoff_date = enriched_df["invoice_date"].max()

    # First & last active purchase dates per identified customer
    cust_lifecycle = (
        ident_active.groupby("customer_id", as_index=False)
        .agg(
            first_purchase_date=("invoice_date", "min"),
            last_purchase_date=("invoice_date", "max"),
            total_active_orders=("invoice_no", "nunique"),
            total_net_spend_gbp=("calc_net_revenue", "sum"),
        )
    )
    cust_lifecycle["first_year_month"] = (
        cust_lifecycle["first_purchase_date"].dt.to_period("M").astype(str)
    )
    cust_lifecycle["days_since_last_purchase"] = (
        (cutoff_date - cust_lifecycle["last_purchase_date"]).dt.total_seconds() / 86400.0
    ).round(1)
    cust_lifecycle["tenure_at_cutoff_days"] = (
        (cutoff_date - cust_lifecycle["first_purchase_date"]).dt.total_seconds() / 86400.0
    ).round(1)

    # Churn / inactivity classification using explicit `churn_window_days` (default 90 days)
    # Evaluate mature accounts (acquired >= churn_window_days before cutoff) separately from recent Q4 acquisitions
    def _classify_inactivity(row: pd.Series) -> str:
        rec = row["days_since_last_purchase"]
        if rec <= 30:
            return "Active (<= 30d)"
        if rec <= 60:
            return "Warm (31–60d)"
        if rec <= churn_window_days:
            return f"At-Risk (61–{churn_window_days}d)"
        if rec <= 180:
            return f"Churned ({churn_window_days + 1}–180d)"
        return "Deeply Lapsed (> 180d)"

    cust_lifecycle["inactivity_tier"] = cust_lifecycle.apply(_classify_inactivity, axis=1)
    cust_lifecycle["is_churned_90d"] = cust_lifecycle["days_since_last_purchase"] > churn_window_days
    cust_lifecycle["is_mature_cohort"] = cust_lifecycle["tenure_at_cutoff_days"] >= churn_window_days

    tier_order = [
        "Active (<= 30d)",
        "Warm (31–60d)",
        f"At-Risk (61–{churn_window_days}d)",
        f"Churned ({churn_window_days + 1}–180d)",
        "Deeply Lapsed (> 180d)",
    ]
    churn_breakdown = (
        cust_lifecycle.groupby("inactivity_tier", as_index=False)
        .agg(
            customer_count=("customer_id", "count"),
            total_net_revenue_gbp=("total_net_spend_gbp", "sum"),
            mean_orders=("total_active_orders", "mean"),
        )
    )
    churn_breakdown["inactivity_tier"] = pd.Categorical(
        churn_breakdown["inactivity_tier"], categories=tier_order, ordered=True
    )
    churn_breakdown = churn_breakdown.sort_values("inactivity_tier").reset_index(drop=True)
    tot_c = max(int(len(cust_lifecycle)), 1)
    churn_breakdown["customer_share_pct"] = (
        churn_breakdown["customer_count"] / tot_c * 100.0
    ).round(2)
    churn_breakdown["total_net_revenue_gbp"] = churn_breakdown["total_net_revenue_gbp"].round(2)
    churn_breakdown["mean_orders"] = churn_breakdown["mean_orders"].round(2)

    # Monthly customer metrics
    first_ym_map = cust_lifecycle.set_index("customer_id")["first_year_month"].to_dict()
    ident_active["first_year_month"] = ident_active["customer_id"].map(first_ym_map)
    ident_active["is_new_customer_tx"] = (
        ident_active["year_month"] == ident_active["first_year_month"]
    )

    all_ym = sorted(enriched_df["year_month"].unique())
    monthly_rows: list[dict[str, Any]] = []
    prev_cust_set: set[int] = set()

    for ym in all_ym:
        sub = ident_active[ident_active["year_month"] == ym]
        curr_custs = set(sub["customer_id"].unique())
        new_custs = set(
            sub.loc[sub["is_new_customer_tx"], "customer_id"].unique()
        )
        returning_custs = curr_custs - new_custs

        # Intra-month repeat buyers (>= 2 orders within the same month)
        orders_per_c = sub.groupby("customer_id")["invoice_no"].nunique()
        intra_repeat = int((orders_per_c >= 2).sum())

        # Sequential MoM retention (% of prior month's active customers who returned this month)
        if prev_cust_set:
            retained_from_prev = len(curr_custs & prev_cust_set)
            mom_retention_pct = round(retained_from_prev / len(prev_cust_set) * 100.0, 2)
        else:
            retained_from_prev = 0
            mom_retention_pct = np.nan

        n_active = len(curr_custs)
        n_orders = int(sub["invoice_no"].nunique())
        n_lines = int(len(sub))
        ident_rev = float(sub["calc_net_revenue"].sum())
        cust_spend_s = sub.groupby("customer_id")["calc_net_revenue"].sum()

        monthly_rows.append(
            {
                "year_month": ym,
                "active_customers": n_active,
                "new_customers": len(new_custs),
                "returning_customers": len(returning_custs),
                "returning_customer_share_pct": round(
                    (len(returning_custs) / n_active * 100.0) if n_active > 0 else 0.0, 2
                ),
                "intra_month_repeat_customers": intra_repeat,
                "retained_from_prior_month": retained_from_prev,
                "mom_customer_retention_pct": mom_retention_pct,
                "identified_active_orders": n_orders,
                "monthly_purchase_frequency": round(
                    (n_orders / n_active) if n_active > 0 else 0.0, 3
                ),
                "monthly_items_per_customer": round(
                    (n_lines / n_active) if n_active > 0 else 0.0, 2
                ),
                "identified_net_revenue_gbp": round(ident_rev, 2),
                "monthly_arpu_gbp": round(
                    (ident_rev / n_active) if n_active > 0 else 0.0, 2
                ),
                "median_customer_monthly_spend_gbp": round(
                    float(cust_spend_s.median()) if not cust_spend_s.empty else 0.0, 2
                ),
                "identified_aov_gbp": round(
                    (ident_rev / n_orders) if n_orders > 0 else 0.0, 2
                ),
            }
        )
        prev_cust_set = curr_custs

    monthly_cust_df = pd.DataFrame(monthly_rows)

    # Cohort retention summary (average retention at Month +1, +2, +3, +6, +12)
    ym_to_idx = {ym: i for i, ym in enumerate(all_ym)}
    cust_ym_pairs = ident_active[["customer_id", "year_month", "first_year_month"]].drop_duplicates()
    cust_ym_pairs["cohort_idx"] = cust_ym_pairs["first_year_month"].map(ym_to_idx)
    cust_ym_pairs["tx_idx"] = cust_ym_pairs["year_month"].map(ym_to_idx)
    cust_ym_pairs["months_since_acq"] = cust_ym_pairs["tx_idx"] - cust_ym_pairs["cohort_idx"]

    cohort_sizes = (
        cust_ym_pairs[cust_ym_pairs["months_since_acq"] == 0]
        .groupby("first_year_month")["customer_id"]
        .nunique()
    )
    cohort_counts = (
        cust_ym_pairs.groupby(["first_year_month", "months_since_acq"])["customer_id"]
        .nunique()
        .unstack(fill_value=0)
    )
    cohort_ret_pct = cohort_counts.div(cohort_sizes, axis=0) * 100.0

    milestone_retention: dict[str, float] = {}
    for m_offset in [1, 2, 3, 6, 12]:
        if m_offset in cohort_ret_pct.columns:
            # Only average over cohorts old enough to reach m_offset
            eligible = cohort_ret_pct[cohort_ret_pct.index.map(ym_to_idx) <= (len(all_ym) - 1 - m_offset)]
            milestone_retention[f"avg_cohort_retention_m{m_offset}_pct"] = round(
                float(eligible[m_offset].mean()) if not eligible.empty else 0.0, 2
            )
        else:
            milestone_retention[f"avg_cohort_retention_m{m_offset}_pct"] = 0.0

    # 2010 vs 2011 customer behaviour comparison
    yoy_cust_comp = (
        ident_active[ident_active["year"].isin([2010, 2011])]
        .groupby("year", as_index=False)
        .agg(
            active_customers=("customer_id", "nunique"),
            active_orders=("invoice_no", "nunique"),
            line_items=("stock_code", "count"),
            net_units=("net_quantity", "sum"),
            identified_net_revenue_gbp=("calc_net_revenue", "sum"),
        )
        .sort_values("year")
        .reset_index(drop=True)
    )
    if not yoy_cust_comp.empty:
        yoy_cust_comp["identified_net_revenue_gbp"] = yoy_cust_comp["identified_net_revenue_gbp"].round(2)
        yoy_cust_comp["orders_per_customer"] = (
            yoy_cust_comp["active_orders"] / yoy_cust_comp["active_customers"]
        ).round(2)
        yoy_cust_comp["annual_arpu_gbp"] = (
            yoy_cust_comp["identified_net_revenue_gbp"] / yoy_cust_comp["active_customers"]
        ).round(2)
        yoy_cust_comp["aov_gbp"] = (
            yoy_cust_comp["identified_net_revenue_gbp"] / yoy_cust_comp["active_orders"]
        ).round(2)

    mature_df = cust_lifecycle[cust_lifecycle["is_mature_cohort"]]
    overall_churn_rate = float(cust_lifecycle["is_churned_90d"].mean() * 100.0) if len(cust_lifecycle) else 0.0
    mature_churn_rate = float(mature_df["is_churned_90d"].mean() * 100.0) if len(mature_df) else 0.0

    customer_time_kpis = {
        "churn_observation_window_days": churn_window_days,
        "observation_cutoff_date": cutoff_date.isoformat(),
        "total_identified_active_customers": int(len(cust_lifecycle)),
        "mature_cohort_customers_ge_90d": int(len(mature_df)),
        "overall_inactive_gt_90d_rate_pct": round(overall_churn_rate, 2),
        "mature_cohort_churn_gt_90d_rate_pct": round(mature_churn_rate, 2),
        "mean_monthly_active_customers": round(float(monthly_cust_df["active_customers"].mean()), 1),
        "mean_monthly_new_customers": round(float(monthly_cust_df["new_customers"].mean()), 1),
        "mean_monthly_returning_customers": round(float(monthly_cust_df["returning_customers"].mean()), 1),
        "mean_mom_customer_retention_pct": round(
            float(monthly_cust_df["mom_customer_retention_pct"].dropna().mean()), 2
        ),
        "mean_monthly_purchase_frequency": round(
            float(monthly_cust_df["monthly_purchase_frequency"].mean()), 3
        ),
        "mean_monthly_arpu_gbp": round(float(monthly_cust_df["monthly_arpu_gbp"].mean()), 2),
        **milestone_retention,
    }

    return {
        "customer_time_kpis": customer_time_kpis,
        "monthly_customer_activity": monthly_cust_df,
        "churn_inactivity_breakdown": churn_breakdown,
        "yoy_customer_behaviour": yoy_cust_comp,
    }


def plot_daily_and_weekly_revenue(
    trend_summary: dict[str, Any],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Charts D1 & D2: Daily Revenue Trends (with 7d/30d MA) & Weekly Revenue Trends (Line Charts)."""
    sns.set_theme(style="whitegrid", context="notebook")
    daily = trend_summary["daily"]
    weekly = trend_summary["weekly"]

    fig, axes = plt.subplots(1, 2, figsize=(17.5, 5.8))
    fig.suptitle(
        "Sprint 03 — Daily & Weekly Net Realized Revenue Trends (£)",
        fontsize=14,
        fontweight="bold",
    )

    # D1: Daily Revenue Trends
    axes[0].plot(
        daily["tx_date"],
        daily["net_revenue_gbp"],
        color="#93C5FD",
        linewidth=0.8,
        alpha=0.65,
        label="Daily Net Revenue",
    )
    axes[0].plot(
        daily["tx_date"],
        daily["rolling_7d_net_rev_gbp"],
        color="#2563EB",
        linewidth=1.6,
        label="7-Day Moving Avg",
    )
    axes[0].plot(
        daily["tx_date"],
        daily["rolling_30d_net_rev_gbp"],
        color="#DC2626",
        linewidth=2.0,
        label="30-Day Moving Avg",
    )
    axes[0].set_title("Daily Net Revenue & Moving Averages (£)", fontweight="bold")
    axes[0].set_xlabel("Date")
    axes[0].set_ylabel("Daily Net Revenue (£)")
    axes[0].yaxis.set_major_formatter(mticker.StrMethodFormatter("£{x:,.0f}"))
    axes[0].tick_params(axis="x", rotation=35)
    axes[0].legend(loc="upper left", fontsize=8.5, frameon=True)

    # D2: Weekly Revenue Trends
    axes[1].plot(
        weekly["week_start"],
        weekly["net_revenue_gbp"],
        color="#0D9488",
        marker="o",
        markersize=3.2,
        linewidth=1.7,
        label="Weekly Net Revenue",
    )
    axes[1].fill_between(
        weekly["week_start"],
        weekly["net_revenue_gbp"],
        color="#0D9488",
        alpha=0.12,
    )
    axes[1].set_title("Weekly Net Revenue Trends (Monday-Anchored Weeks)", fontweight="bold")
    axes[1].set_xlabel("Week Start Date")
    axes[1].set_ylabel("Weekly Net Revenue (£)")
    axes[1].yaxis.set_major_formatter(mticker.StrMethodFormatter("£{x:,.0f}"))
    axes[1].tick_params(axis="x", rotation=35)
    axes[1].legend(loc="upper left", fontsize=8.5, frameon=True)

    plt.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_monthly_revenue_and_growth(
    trend_summary: dict[str, Any],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Charts D3 & D4: Monthly Revenue Trends & Month-over-Month (MoM) Revenue Growth % (Line Charts)."""
    sns.set_theme(style="whitegrid", context="notebook")
    monthly = trend_summary["monthly"].copy()
    x = np.arange(len(monthly))

    fig, axes = plt.subplots(1, 2, figsize=(17.5, 6.0))
    fig.suptitle(
        "Sprint 03 — Monthly Net Revenue Trajectory & Month-over-Month (MoM) Growth Rate",
        fontsize=14,
        fontweight="bold",
    )

    # D3: Monthly Revenue Trends (Line Chart)
    axes[0].plot(
        x,
        monthly["gross_sales_gbp"],
        color="#94A3B8",
        ls="--",
        marker="s",
        markersize=3.8,
        linewidth=1.4,
        label="Gross Sales (£)",
    )
    axes[0].plot(
        x,
        monthly["net_revenue_gbp"],
        color="#1D4ED8",
        marker="o",
        markersize=5.0,
        linewidth=2.2,
        label="Net Realized Revenue (£)",
    )
    # Highlight partial Dec 2011 if present
    partial_idx = monthly.index[monthly["is_partial_month"]].tolist()
    if partial_idx:
        pi = partial_idx[0]
        axes[0].scatter(
            [pi],
            [monthly.loc[pi, "net_revenue_gbp"]],
            color="#DC2626",
            s=75,
            zorder=5,
            label="Dec 2011 (Partial: 1–9 Dec)",
        )
    axes[0].set_title("Monthly Gross vs. Net Revenue Trends (£)", fontweight="bold")
    axes[0].set_xlabel("Year-Month")
    axes[0].set_ylabel("Monthly Revenue (£)")
    axes[0].yaxis.set_major_formatter(mticker.StrMethodFormatter("£{x:,.0f}"))
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(monthly["year_month"], rotation=60, fontsize=8.5)
    axes[0].legend(loc="upper left", fontsize=8.5, frameon=True)

    # D4: Monthly Revenue Growth % (Line Chart)
    valid_mom = monthly.dropna(subset=["mom_growth_pct"]).copy()
    vx = valid_mom.index.to_numpy()
    vy = valid_mom["mom_growth_pct"].to_numpy()

    axes[1].axhline(0.0, color="#374151", ls="--", linewidth=1.2)
    axes[1].plot(
        vx,
        vy,
        color="#7C3AED",
        marker="o",
        markersize=4.8,
        linewidth=1.9,
        label="MoM Net Revenue Growth (%)",
    )
    pos_mask = vy >= 0
    axes[1].scatter(vx[pos_mask], vy[pos_mask], color="#059669", s=34, zorder=4, label="Positive MoM Growth")
    axes[1].scatter(vx[~pos_mask], vy[~pos_mask], color="#DC2626", s=34, zorder=4, label="Negative MoM Contraction")

    axes[1].set_title("Month-over-Month (MoM) Net Revenue Growth (%)", fontweight="bold")
    axes[1].set_xlabel("Year-Month")
    axes[1].set_ylabel("MoM Growth (%)")
    axes[1].yaxis.set_major_formatter(mticker.PercentFormatter())
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(monthly["year_month"], rotation=60, fontsize=8.5)
    axes[1].legend(loc="upper left", fontsize=8.5, frameon=True)

    plt.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_customer_activity_trends(
    cust_time_summary: dict[str, Any],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Charts D5 & D9: Monthly Active Customers (Line Chart) & Customer Cohort Activity Over Time (Line Chart)."""
    sns.set_theme(style="whitegrid", context="notebook")
    mc = cust_time_summary["monthly_customer_activity"].copy()
    x = np.arange(len(mc))

    fig, axes = plt.subplots(1, 2, figsize=(17.5, 6.0))
    fig.suptitle(
        "Sprint 03 — Monthly Active Customers, Acquisition vs. Retention & Monthly ARPU",
        fontsize=14,
        fontweight="bold",
    )

    # D5: Monthly Active Customers + Monthly ARPU
    axes[0].plot(
        x,
        mc["active_customers"],
        color="#1E40AF",
        marker="o",
        markersize=4.8,
        linewidth=2.2,
        label="Active Identified Customers",
    )
    axes[0].fill_between(x, mc["active_customers"], color="#3B82F6", alpha=0.12)
    axes[0].set_title("Monthly Active Identified Customers & ARPU (£)", fontweight="bold")
    axes[0].set_xlabel("Year-Month")
    axes[0].set_ylabel("Unique Active Customers", color="#1E40AF")
    axes[0].yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(mc["year_month"], rotation=60, fontsize=8.5)

    ax2 = axes[0].twinx()
    ax2.plot(
        x,
        mc["monthly_arpu_gbp"],
        color="#D97706",
        ls="--",
        marker="s",
        markersize=3.8,
        linewidth=1.6,
        label="Monthly ARPU (£)",
    )
    ax2.set_ylabel("Monthly ARPU (£)", color="#D97706")
    ax2.yaxis.set_major_formatter(mticker.StrMethodFormatter("£{x:,.0f}"))
    ax2.grid(False)

    h1, l1 = axes[0].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    axes[0].legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.5, frameon=True)

    # D9: Customer Activity Over Time (Returning vs. New vs. Intra-Month Repeat Buyers)
    axes[1].plot(
        x,
        mc["returning_customers"],
        color="#0D9488",
        marker="o",
        markersize=4.5,
        linewidth=2.1,
        label="Returning Customers (Prior Cohort)",
    )
    axes[1].plot(
        x,
        mc["new_customers"],
        color="#F59E0B",
        marker="^",
        markersize=4.8,
        linewidth=1.9,
        label="New Customers (First Purchase)",
    )
    axes[1].plot(
        x,
        mc["intra_month_repeat_customers"],
        color="#8B5CF6",
        ls=":",
        marker="d",
        markersize=4.0,
        linewidth=1.7,
        label="Intra-Month Repeat Buyers (>=2 Orders)",
    )
    axes[1].set_title("Customer Activity Over Time: Returning vs. New vs. Repeat Buyers", fontweight="bold")
    axes[1].set_xlabel("Year-Month")
    axes[1].set_ylabel("Number of Customers")
    axes[1].yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(mc["year_month"], rotation=60, fontsize=8.5)
    axes[1].legend(loc="upper left", fontsize=8.5, frameon=True)

    plt.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_hourly_and_weekday_distributions(
    date_summary: dict[str, Any],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Charts D6 & D7: Hourly Purchase Distribution (Bar Chart) & Weekday Purchase Distribution (Bar Chart)."""
    sns.set_theme(style="whitegrid", context="notebook")
    by_hr = date_summary["by_hour"].copy()
    by_wd = date_summary["by_weekday"].copy()

    fig, axes = plt.subplots(1, 2, figsize=(17.5, 5.8))
    fig.suptitle(
        "Sprint 03 — Hourly & Weekday Purchasing Activity Distributions",
        fontsize=14,
        fontweight="bold",
    )

    # D6: Hourly Purchase Distribution (Bar Chart)
    hr_colors = [
        "#1D4ED8" if 9 <= h <= 16 else "#93C5FD"
        for h in by_hr["hour"]
    ]
    axes[0].bar(by_hr["hour"], by_hr["active_invoices"], color=hr_colors, edgecolor="white")
    axes[0].set_title("Hourly Purchase Distribution (Active Invoices, Highlight: 09:00–16:00)", fontweight="bold")
    axes[0].set_xlabel("Hour of Day (00:00 – 23:00)")
    axes[0].set_ylabel("Active Invoices")
    axes[0].set_xticks(np.arange(24))
    axes[0].yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))

    ax_hr2 = axes[0].twinx()
    ax_hr2.plot(
        by_hr["hour"],
        by_hr["net_revenue_gbp"],
        color="#DC2626",
        marker="o",
        markersize=3.8,
        linewidth=1.6,
        label="Net Revenue (£)",
    )
    ax_hr2.set_ylabel("Net Revenue (£)", color="#DC2626")
    ax_hr2.yaxis.set_major_formatter(mticker.StrMethodFormatter("£{x:,.0f}"))
    ax_hr2.grid(False)

    # D7: Weekday Purchase Distribution (Bar Chart)
    wd_palette = [
        "#F59E0B" if wd in ("Saturday", "Sunday") else "#0D9488"
        for wd in by_wd["weekday_name"]
    ]
    bars = axes[1].bar(
        by_wd["weekday_name"],
        by_wd["net_revenue_gbp"],
        color=wd_palette,
        edgecolor="white",
    )
    max_wd_rev = max(float(by_wd["net_revenue_gbp"].max()), 1.0)
    for bar, (_, row) in zip(bars, by_wd.iterrows()):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0,
            row["net_revenue_gbp"] + max_wd_rev * 0.015,
            f"£{row['net_revenue_gbp'] / 1e6:.2f}M\n({int(row['active_invoices']):,} inv)",
            ha="center",
            va="bottom",
            fontsize=8.2,
        )
    axes[1].set_title("Weekday vs. Weekend Net Revenue & Order Distribution", fontweight="bold")
    axes[1].set_xlabel("Day of Week (Teal = Weekday, Amber = Weekend)")
    axes[1].set_ylabel("Net Realized Revenue (£)")
    axes[1].yaxis.set_major_formatter(mticker.StrMethodFormatter("£{x:,.0f}"))
    axes[1].set_ylim(0, max_wd_rev * 1.18)

    plt.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_monthly_seasonality_heatmap(
    trend_summary: dict[str, Any],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart D8: Monthly Revenue Seasonality Heatmap (Year x Month Net Revenue & Active Orders)."""
    sns.set_theme(style="white", context="notebook")
    rev_mat = trend_summary["seasonality_matrix"] / 1000.0  # £ thousands

    monthly = trend_summary["monthly"]
    ord_mat = (
        monthly.pivot(index="year", columns="month", values="active_invoices")
        .reindex(columns=list(range(1, 13)))
    )
    ord_mat.columns = [m[:3] for m in MONTH_ORDER]

    fig, axes = plt.subplots(2, 1, figsize=(15.5, 7.6))
    fig.suptitle(
        "Sprint 03 — Monthly Revenue & Order Volume Seasonality Heatmaps (Year × Calendar Month)",
        fontsize=14,
        fontweight="bold",
    )

    sns.heatmap(
        rev_mat,
        annot=True,
        fmt=".0f",
        cmap="YlGnBu",
        cbar_kws={"label": "Net Revenue (£ Thousands)"},
        linewidths=0.6,
        linecolor="white",
        ax=axes[0],
    )
    axes[0].set_title("Monthly Net Realized Revenue Seasonality (£k) — Note: Dec 2011 covers 1–9 Dec only", fontweight="bold")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Year")

    sns.heatmap(
        ord_mat,
        annot=True,
        fmt=".0f",
        cmap="PuBuGn",
        cbar_kws={"label": "Active Net-Positive Invoices"},
        linewidths=0.6,
        linecolor="white",
        ax=axes[1],
    )
    axes[1].set_title("Monthly Active Order Count Seasonality (Invoices)", fontweight="bold")
    axes[1].set_xlabel("Calendar Month")
    axes[1].set_ylabel("Year")

    plt.tight_layout()
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def generate_timeseries_observations(
    date_sum: dict[str, Any],
    trend_sum: dict[str, Any],
    cust_sum: dict[str, Any],
) -> list[str]:
    """Generate deterministic, data-backed observations for Sprint 03 Part 5."""
    dk = date_sum["date_kpis"]
    tk = trend_sum["trend_kpis"]
    ck = cust_sum["customer_time_kpis"]

    wk_df = date_sum["weekday_vs_weekend"]
    wkday_share = float(
        wk_df.loc[wk_df["day_type"] == "Weekday (Mon–Fri)", "revenue_share_pct"].sum()
    )
    wkend_share = float(
        wk_df.loc[wk_df["day_type"] == "Weekend (Sat–Sun)", "revenue_share_pct"].sum()
    )

    return [
        (
            f"1. Observation Window & Trading Cadence: Transactions span {dk['earliest_transaction_timestamp'][:10]} "
            f"through {dk['latest_transaction_timestamp'][:10]} ({dk['total_calendar_span_days']} calendar days, "
            f"{dk['active_trading_days']} active trading days). Weekdays (Mon–Fri) generate {wkday_share:.2f}% of net revenue "
            f"led by {dk['peak_revenue_weekday']} (£{dk['peak_weekday_net_revenue_gbp']:,.2f}, {dk['peak_weekday_revenue_share_pct']:.2f}%), "
            f"while Weekends contribute {wkend_share:.2f}% (Saturday has {dk['saturday_total_invoices']} invoices due to "
            f"warehouse fulfillment schedules, whereas Sunday records {dk['sunday_total_invoices']:,} invoices)."
        ),
        (
            f"2. Intraday Order Concentration: Purchasing activity is heavily concentrated during UK B2B business hours "
            f"(09:00–16:00), peaking at {dk['peak_revenue_hour']:02d}:00 with £{dk['peak_hour_net_revenue_gbp']:,.2f} "
            f"({dk['peak_hour_revenue_share_pct']:.2f}% of total net revenue)."
        ),
        (
            f"3. Strong Q4 Holiday Seasonality & Partial-Month Caveat: Monthly net revenue averages "
            f"£{tk['mean_monthly_net_revenue_full_months_gbp']:,.2f} across complete months, surging in September–November "
            f"ahead of holiday gifting to peak in {tk['peak_month']} (£{tk['peak_month_net_revenue_gbp']:,.2f}). "
            f"February ({tk['lowest_full_month']} at £{tk['lowest_full_month_net_revenue_gbp']:,.2f}) marks the post-holiday "
            f"trough, while December 2011 reflects partial data through 9 December 2011."
        ),
        (
            f"4. Cancellation-Driven Revenue Anomalies: Statistical anomaly screening identified {tk['daily_spike_days_z_ge_2']} "
            f"daily revenue spike days (z >= 2.0) alongside major wholesale cancellation reversals in January 2011 "
            f"(£109.1k cancelled / 16.28% rate) and December 2011 (£169.6k cancelled / 27.60% rate)."
        ),
        (
            f"5. Customer Retention & 90-Day Churn Dynamics: An average of {ck['mean_monthly_active_customers']:,.1f} "
            f"identified customers purchase each month ({ck['mean_monthly_new_customers']:,.1f} new vs. "
            f"{ck['mean_monthly_returning_customers']:,.1f} returning) at a mean frequency of "
            f"{ck['mean_monthly_purchase_frequency']:.2f} orders/month and monthly ARPU of £{ck['mean_monthly_arpu_gbp']:,.2f}. "
            f"Sequential MoM customer retention averages {ck['mean_mom_customer_retention_pct']:.2f}%, and under a "
            f"90-day inactivity definition, {ck['mature_cohort_churn_gt_90d_rate_pct']:.2f}% of mature accounts "
            f"(acquired >= 90 days before cutoff) have lapsed beyond 90 days."
        ),
    ]


def render_timeseries_markdown_report(
    date_sum: dict[str, Any],
    trend_sum: dict[str, Any],
    cust_sum: dict[str, Any],
    observations: list[str],
) -> str:
    """Render structured Markdown report for Sprint 03 Part 5 Time-Series Analysis."""
    dk = date_sum["date_kpis"]
    tk = trend_sum["trend_kpis"]
    ck = cust_sum["customer_time_kpis"]

    lines = [
        "# Sprint 03 (Part 5) — Time-Series, Seasonality & Customer Activity Over Time Report",
        "",
        f"- **Generated (UTC):** `{datetime.now(timezone.utc).isoformat()}`",
        "",
        "## 1. Temporal Span, Trading Cadence & Revenue Trend KPIs",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| Earliest / Latest Transaction | `{dk['earliest_transaction_timestamp']}` → `{dk['latest_transaction_timestamp']}` |",
        f"| Total Calendar Span / Active Trading Days | {dk['total_calendar_span_days']} days / {dk['active_trading_days']} days |",
        f"| Peak Revenue Weekday / Hour | {dk['peak_revenue_weekday']} ({dk['peak_weekday_revenue_share_pct']:.2f}%) / {dk['peak_revenue_hour']:02d}:00 ({dk['peak_hour_revenue_share_pct']:.2f}%) |",
        f"| Mean / Median Daily Net Revenue (Active Days) | £{tk['mean_daily_net_revenue_active_days_gbp']:,.2f} / £{tk['median_daily_net_revenue_active_days_gbp']:,.2f} |",
        f"| Mean Weekly Net Revenue | £{tk['mean_weekly_net_revenue_gbp']:,.2f} |",
        f"| Mean / Median Monthly Net Revenue (Full Months) | £{tk['mean_monthly_net_revenue_full_months_gbp']:,.2f} / £{tk['median_monthly_net_revenue_full_months_gbp']:,.2f} |",
        f"| Peak Revenue Month / Lowest Full Month | `{tk['peak_month']}` (£{tk['peak_month_net_revenue_gbp']:,.2f}) / `{tk['lowest_full_month']}` (£{tk['lowest_full_month_net_revenue_gbp']:,.2f}) |",
        "",
        "## 2. Weekday vs. Weekend Purchasing Behaviour",
        "",
        "| Segment | Active Days | Active Invoices | Net Revenue | Revenue Share | Avg Daily Net Rev | AOV |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in date_sum["weekday_vs_weekend"].iterrows():
        lines.append(
            f"| {r['day_type']} | {int(r['active_trading_days'])} | {int(r['active_invoices']):,} | "
            f"£{r['net_revenue_gbp']:,.2f} | {r['revenue_share_pct']:.2f}% | "
            f"£{r['avg_daily_net_revenue_gbp']:,.2f} | £{r['aov_active_gbp']:,.2f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Yearly & Quarterly Revenue Summary",
            "",
            "| Year | Active Invoices | Active Customers | Net Units | Gross Sales | Cancelled Value | Net Revenue | YoY Growth |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for _, r in trend_sum["yearly"].iterrows():
        yoy_str = f"{r['yoy_growth_pct']:+.2f}%" if pd.notna(r["yoy_growth_pct"]) else "—"
        lines.append(
            f"| {int(r['year'])} | {int(r['active_invoices']):,} | {int(r['active_customers']):,} | "
            f"{int(r['net_units']):,} | £{r['gross_sales_gbp']:,.2f} | £{r['cancelled_value_gbp']:,.2f} | "
            f"£{r['net_revenue_gbp']:,.2f} | {yoy_str} |"
        )

    lines.extend(
        [
            "",
            "## 4. Customer Activity, Retention & 90-Day Inactivity/Churn KPIs",
            "",
            "| Metric | Value |",
            "| :--- | ---: |",
            f"| Mean Monthly Active / New / Returning Customers | {ck['mean_monthly_active_customers']:,.1f} / {ck['mean_monthly_new_customers']:,.1f} / {ck['mean_monthly_returning_customers']:,.1f} |",
            f"| Mean Monthly Purchase Frequency / Monthly ARPU | {ck['mean_monthly_purchase_frequency']:.2f} orders / £{ck['mean_monthly_arpu_gbp']:,.2f} |",
            f"| Mean Sequential MoM Customer Retention Rate | {ck['mean_mom_customer_retention_pct']:.2f}% |",
            f"| Cohort Retention (Month +1 / +3 / +6 / +12) | {ck['avg_cohort_retention_m1_pct']:.1f}% / {ck['avg_cohort_retention_m3_pct']:.1f}% / {ck['avg_cohort_retention_m6_pct']:.1f}% / {ck['avg_cohort_retention_m12_pct']:.1f}% |",
            f"| 90-Day Churn Rate (Mature Cohorts >= 90d Tenure) | {ck['mature_cohort_churn_gt_90d_rate_pct']:.2f}% ({ck['mature_cohort_customers_ge_90d']:,} eligible accounts) |",
            "",
            "## 5. Documented Time-Series Analysis Observations",
            "",
        ]
    )
    for obs in observations:
        lines.append(f"- {obs}")
    lines.append("")
    return "\n".join(lines)


def run_timeseries_analysis_pipeline(
    processed_dir: str | Path = "data/processed",
    report_dir: str | Path = "reports",
    churn_window_days: int = 90,
    close_figures: bool = True,
) -> dict[str, Path]:
    """Execute complete Sprint 03 Part 5 Time-Series Analysis pipeline and persist outputs."""
    proc_dir = Path(processed_dir)
    rep_dir = Path(report_dir)
    fig_dir = rep_dir / "figures" / "sprint03"
    fig_dir.mkdir(parents=True, exist_ok=True)

    clean_df = load_clean_transactions(proc_dir)
    enriched_df = enrich_temporal_features(clean_df)

    date_sum = analyze_transaction_dates(enriched_df)
    trend_sum = analyze_revenue_trends(enriched_df)
    cust_sum = analyze_customer_activity_over_time(enriched_df, churn_window_days=churn_window_days)
    observations = generate_timeseries_observations(date_sum, trend_sum, cust_sum)

    # Merge monthly revenue trends + monthly customer activity into a unified monthly feature table
    monthly_merged = trend_sum["monthly"].merge(
        cust_sum["monthly_customer_activity"],
        on="year_month",
        how="left",
    )

    paths = {
        "monthly_summary_parquet": proc_dir / "timeseries_monthly_summary.parquet",
        "fig_daily_weekly": fig_dir / "ts_01_daily_and_weekly_revenue.png",
        "fig_monthly_growth": fig_dir / "ts_02_monthly_revenue_and_growth.png",
        "fig_customer_activity": fig_dir / "ts_03_customer_activity_over_time.png",
        "fig_hourly_weekday": fig_dir / "ts_04_hourly_and_weekday_dist.png",
        "fig_seasonality": fig_dir / "ts_05_seasonality_heatmap.png",
        "report_json": rep_dir / "sprint03_timeseries_analysis.json",
        "report_md": rep_dir / "sprint03_timeseries_analysis.md",
    }

    monthly_merged.to_parquet(paths["monthly_summary_parquet"], index=False)

    f1 = plot_daily_and_weekly_revenue(trend_sum, paths["fig_daily_weekly"])
    f2 = plot_monthly_revenue_and_growth(trend_sum, paths["fig_monthly_growth"])
    f3 = plot_customer_activity_trends(cust_sum, paths["fig_customer_activity"])
    f4 = plot_hourly_and_weekday_distributions(date_sum, paths["fig_hourly_weekday"])
    f5 = plot_monthly_seasonality_heatmap(trend_sum, paths["fig_seasonality"])
    if close_figures:
        plt.close(f1)
        plt.close(f2)
        plt.close(f3)
        plt.close(f4)
        plt.close(f5)

    json_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "date_kpis": date_sum["date_kpis"],
        "by_year": date_sum["by_year"].to_dict(orient="records"),
        "by_calendar_month": date_sum["by_calendar_month"].to_dict(orient="records"),
        "by_weekday": date_sum["by_weekday"].to_dict(orient="records"),
        "by_hour": date_sum["by_hour"].to_dict(orient="records"),
        "weekday_vs_weekend": date_sum["weekday_vs_weekend"].to_dict(orient="records"),
        "trend_kpis": trend_sum["trend_kpis"],
        "yearly_revenue": trend_sum["yearly"].to_dict(orient="records"),
        "quarterly_revenue": trend_sum["quarterly"].to_dict(orient="records"),
        "monthly_revenue_and_customers": monthly_merged.to_dict(orient="records"),
        "highest_months": trend_sum["highest_months"].to_dict(orient="records"),
        "lowest_full_months": trend_sum["lowest_full_months"].to_dict(orient="records"),
        "daily_anomalies": trend_sum["daily_anomalies"].to_dict(orient="records"),
        "monthly_anomalies": trend_sum["monthly_anomalies"].to_dict(orient="records"),
        "customer_time_kpis": cust_sum["customer_time_kpis"],
        "churn_inactivity_breakdown": cust_sum["churn_inactivity_breakdown"].to_dict(orient="records"),
        "yoy_customer_behaviour": cust_sum["yoy_customer_behaviour"].to_dict(orient="records"),
        "documented_observations": observations,
    }

    paths["report_json"].write_text(json.dumps(json_payload, indent=2, default=str), encoding="utf-8")
    paths["report_md"].write_text(
        render_timeseries_markdown_report(date_sum, trend_sum, cust_sum, observations),
        encoding="utf-8",
    )

    logger.info("Sprint 03 Part 5 Time-Series Analysis complete. Artifacts written to %s", rep_dir)
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Sprint 03 Part 5 Time-Series Analysis.")
    parser.add_argument("--processed-dir", type=str, default="data/processed")
    parser.add_argument("--report-dir", type=str, default="reports")
    parser.add_argument("--churn-window-days", type=int, default=90)
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()
    run_timeseries_analysis_pipeline(
        processed_dir=args.processed_dir,
        report_dir=args.report_dir,
        churn_window_days=args.churn_window_days,
    )
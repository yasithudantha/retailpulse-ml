"""Automated unit tests for Sprint 03 Part 5 (src/analysis/timeseries_analysis.py)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.analysis.timeseries_analysis import (
    analyze_customer_activity_over_time,
    analyze_revenue_trends,
    analyze_transaction_dates,
    enrich_temporal_features,
    run_timeseries_analysis_pipeline,
)


@pytest.fixture()
def synthetic_timeseries_transactions() -> pd.DataFrame:
    """Create deterministic multi-month, weekday/weekend, retention & churn dataset."""
    rows = [
        # Month 1 (2011-01, Monday): Customer 1001 & 1002
        ("INV01", "SKU_1", "LAMP", 10, "2011-01-10 10:00:00", 10.0, 1001, "United Kingdom", 100.0, 0, 10, 100.0),
        ("INV02", "SKU_2", "BAG", 20, "2011-01-10 14:00:00", 5.0, 1002, "United Kingdom", 100.0, 0, 20, 100.0),
        # Month 2 (2011-02, Sunday weekend): Customer 1001 returns + new Customer 1003
        ("INV03", "SKU_1", "LAMP", 15, "2011-02-13 11:00:00", 10.0, 1001, "United Kingdom", 150.0, 0, 15, 150.0),
        ("INV04", "SKU_2", "BAG", 30, "2011-02-13 15:00:00", 5.0, 1003, "Germany", 150.0, 0, 30, 150.0),
        # Month 6 (2011-06, Wednesday): Customer 1003 returns + new Customer 1004 (within 90d of cutoff)
        ("INV05", "SKU_1", "LAMP", 40, "2011-06-15 12:00:00", 10.0, 1003, "Germany", 400.0, 0, 40, 400.0),
        ("INV06", "SKU_2", "BAG", 20, "2011-06-20 12:00:00", 5.0, 1004, "France", 100.0, 0, 20, 100.0),
    ]
    df = pd.DataFrame(
        rows,
        columns=[
            "invoice_no",
            "stock_code",
            "description",
            "quantity",
            "invoice_date",
            "unit_price",
            "customer_id",
            "country",
            "line_total",
            "cancelled_qty",
            "net_quantity",
            "net_line_total",
        ],
    )
    df["invoice_date"] = pd.to_datetime(df["invoice_date"])
    return df


def test_temporal_enrichment_and_date_analysis(
    synthetic_timeseries_transactions: pd.DataFrame,
) -> None:
    enriched = enrich_temporal_features(synthetic_timeseries_transactions)
    assert {"year", "month", "day", "hour", "weekday_name", "month_name", "is_weekend"} <= set(enriched.columns)

    date_sum = analyze_transaction_dates(enriched)
    assert date_sum["date_kpis"]["active_trading_days"] == 4
    assert date_sum["date_kpis"]["sunday_total_invoices"] == 2
    assert date_sum["date_kpis"]["saturday_total_invoices"] == 0

    wk_comp = date_sum["weekday_vs_weekend"].set_index("day_type")
    assert wk_comp.loc["Weekday (Mon–Fri)", "net_revenue_gbp"] == pytest.approx(700.0)
    assert wk_comp.loc["Weekend (Sat–Sun)", "net_revenue_gbp"] == pytest.approx(300.0)


def test_revenue_trends_and_customer_lifecycle(
    synthetic_timeseries_transactions: pd.DataFrame,
) -> None:
    enriched = enrich_temporal_features(synthetic_timeseries_transactions)
    trends = analyze_revenue_trends(enriched)
    monthly = trends["monthly"].set_index("year_month")

    assert monthly.loc["2011-01", "net_revenue_gbp"] == pytest.approx(200.0)
    assert monthly.loc["2011-02", "net_revenue_gbp"] == pytest.approx(300.0)
    assert monthly.loc["2011-02", "mom_growth_pct"] == pytest.approx(50.0)

    cust_time = analyze_customer_activity_over_time(enriched, churn_window_days=90)
    mc = cust_time["monthly_customer_activity"].set_index("year_month")
    assert mc.loc["2011-02", "active_customers"] == 2
    assert mc.loc["2011-02", "new_customers"] == 1
    assert mc.loc["2011-02", "returning_customers"] == 1
    assert mc.loc["2011-02", "mom_customer_retention_pct"] == pytest.approx(50.0)

    # Cutoff is 2011-06-20; Customer 1001 & 1002 last bought in Feb/Jan (>90d ago -> churned)
    assert cust_time["customer_time_kpis"]["overall_inactive_gt_90d_rate_pct"] == pytest.approx(50.0)


def test_end_to_end_timeseries_pipeline(
    tmp_path: Path, synthetic_timeseries_transactions: pd.DataFrame
) -> None:
    proc_dir = tmp_path / "processed"
    rep_dir = tmp_path / "reports"
    proc_dir.mkdir()
    synthetic_timeseries_transactions.to_parquet(
        proc_dir / "cleaned_transactions.parquet", index=False
    )

    artifacts = run_timeseries_analysis_pipeline(processed_dir=proc_dir, report_dir=rep_dir)
    for path in artifacts.values():
        assert path.exists()
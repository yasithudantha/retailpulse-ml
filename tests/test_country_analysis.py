"""Automated unit tests for Sprint 03 Part 7 (src/analysis/country_analysis.py)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.analysis.country_analysis import (
    build_country_metrics,
    build_country_monthly_trends,
    run_country_analysis_pipeline,
    summarize_country_rankings,
)


@pytest.fixture()
def synthetic_country_transactions() -> pd.DataFrame:
    """Create multi-country, multi-month clean dataset for country analysis tests."""
    rows = [
        # United Kingdom: 3 customers, 4 active invoices + 1 cancelled
        ("INV01", "22423", "REGENCY CAKESTAND", 10, "2011-01-15 10:00:00", 12.0, 1001, "United Kingdom", 120.0, 0, 10, 120.0),
        ("INV02", "85099B", "JUMBO BAG RED", 20, "2011-02-10 11:00:00", 2.0, 1001, "United Kingdom", 40.0, 0, 20, 40.0),
        ("INV03", "85123A", "T-LIGHT HOLDER", 15, "2011-02-18 12:00:00", 3.0, 1002, "United Kingdom", 45.0, 0, 15, 45.0),
        ("INV04", "47566", "PARTY BUNTING", 5, "2011-03-05 14:00:00", 5.0, 1003, "United Kingdom", 25.0, 0, 5, 25.0),
        ("INV05", "22423", "REGENCY CAKESTAND", 10, "2011-03-08 15:00:00", 12.0, 1002, "United Kingdom", 120.0, 10, 0, 0.0),
        # Netherlands: 1 high-spend wholesale customer, 2 active invoices
        ("INV06", "22423", "REGENCY CAKESTAND", 50, "2011-01-20 09:30:00", 12.0, 2001, "Netherlands", 600.0, 0, 50, 600.0),
        ("INV07", "85099B", "JUMBO BAG RED", 100, "2011-03-12 10:15:00", 2.0, 2001, "Netherlands", 200.0, 0, 100, 200.0),
        # Germany: 2 customers, 2 active invoices
        ("INV08", "47566", "PARTY BUNTING", 30, "2011-02-14 13:00:00", 5.0, 3001, "Germany", 150.0, 0, 30, 150.0),
        ("INV09", "85123A", "T-LIGHT HOLDER", 40, "2011-03-20 16:00:00", 3.0, 3002, "Germany", 120.0, 0, 40, 120.0),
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


def test_country_metrics_and_rankings(synthetic_country_transactions: pd.DataFrame) -> None:
    metrics = build_country_metrics(synthetic_country_transactions)
    assert metrics["unique_countries_all"] == 3
    assert metrics["unique_countries_active"] == 3

    cdf = metrics["country_summary"].set_index("country")
    assert cdf.loc["Netherlands", "net_revenue_gbp"] == pytest.approx(800.0)
    assert cdf.loc["Netherlands", "aov_gbp"] == pytest.approx(400.0)
    assert cdf.loc["United Kingdom", "identified_customers"] == 3
    assert cdf.loc["United Kingdom", "active_invoices"] == 4
    assert cdf.loc["United Kingdom", "cancelled_invoices"] == 1

    rankings = summarize_country_rankings(metrics["country_summary"], min_customers_for_rate=1)
    assert rankings["top10_revenue"].iloc[0]["country"] == "Netherlands"
    assert rankings["top10_volume"].iloc[0]["country"] == "Netherlands"


def test_country_monthly_trends(synthetic_country_transactions: pd.DataFrame) -> None:
    monthly = build_country_monthly_trends(synthetic_country_transactions, top_n_countries=2)
    seasonality = monthly["top10_country_seasonality"].set_index("country")
    assert seasonality.loc["Netherlands", "peak_month"] == "2011-01"
    assert seasonality.loc["Netherlands", "peak_month_revenue_gbp"] == pytest.approx(600.0)
    assert len(monthly["uk_vs_intl_monthly"]) == 3


def test_end_to_end_country_pipeline(
    tmp_path: Path, synthetic_country_transactions: pd.DataFrame
) -> None:
    proc_dir = tmp_path / "processed"
    rep_dir = tmp_path / "reports"
    proc_dir.mkdir()
    synthetic_country_transactions.to_parquet(
        proc_dir / "cleaned_transactions.parquet", index=False
    )

    artifacts = run_country_analysis_pipeline(processed_dir=proc_dir, report_dir=rep_dir)
    for path in artifacts.values():
        assert path.exists()
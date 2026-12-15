"""Automated unit tests for Sprint 03 Part 4 (src/analysis/revenue_analysis.py)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.analysis.revenue_analysis import (
    analyze_overall_revenue,
    analyze_revenue_contributions,
    build_revenue_tables,
    compute_pareto_metrics,
    run_revenue_analysis_pipeline,
)


@pytest.fixture()
def synthetic_revenue_transactions() -> pd.DataFrame:
    """Create deterministic multi-invoice, multi-customer, multi-country dataset."""
    rows = [
        # Customer 1001 (UK): 2 invoices, high spend
        ("INV01", "SKU_1", "CAKESTAND", 10, "2011-01-10 10:00:00", 12.0, 1001, "United Kingdom", 120.0, 0, 10, 120.0),
        ("INV02", "SKU_1", "CAKESTAND", 25, "2011-02-15 11:00:00", 12.0, 1001, "United Kingdom", 300.0, 5, 20, 240.0),
        # Customer 1002 (Germany): 1 invoice
        ("INV03", "SKU_2", "JUMBO BAG", 50, "2011-03-12 14:00:00", 2.0, 1002, "Germany", 100.0, 0, 50, 100.0),
        # Customer 1003 (France): 1 invoice
        ("INV04", "SKU_3", "NIGHT LIGHT", 10, "2011-04-05 09:30:00", 4.0, 1003, "France", 40.0, 0, 10, 40.0),
        # Guest checkout (NaN customer_id, UK)
        ("INV05", "SKU_2", "JUMBO BAG", 20, "2011-04-20 16:00:00", 2.0, None, "United Kingdom", 40.0, 0, 20, 40.0),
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


def test_gross_to_net_reconciliation_and_kpis(
    synthetic_revenue_transactions: pd.DataFrame,
) -> None:
    tables = build_revenue_tables(synthetic_revenue_transactions)
    overall = analyze_overall_revenue(tables)
    ok = overall["overall_kpis"]

    assert ok["total_gross_sales_gbp"] == pytest.approx(600.0)
    assert ok["total_cancellation_value_gbp"] == pytest.approx(60.0)
    assert ok["total_net_revenue_gbp"] == pytest.approx(540.0)
    assert ok["reconciliation_discrepancy_gbp"] == pytest.approx(0.0)
    assert ok["aov_active_invoices_gbp"] == pytest.approx(108.0)
    assert ok["median_order_value_active_invoices_gbp"] == pytest.approx(100.0)


def test_contributions_and_pareto_metrics(
    synthetic_revenue_transactions: pd.DataFrame,
) -> None:
    tables = build_revenue_tables(synthetic_revenue_transactions)
    contrib = analyze_revenue_contributions(tables)

    assert contrib["top_10_customers"].iloc[0]["customer_id"] == 1001
    assert contrib["top_10_customers"].iloc[0]["net_revenue_gbp"] == pytest.approx(360.0)
    assert contrib["top_10_products"].iloc[0]["stock_code"] == "SKU_1"
    assert contrib["top_15_countries"].iloc[0]["country"] == "United Kingdom"
    assert contrib["top_15_countries"].iloc[0]["net_revenue_gbp"] == pytest.approx(400.0)

    pareto_c = compute_pareto_metrics(pd.Series([360.0, 100.0, 40.0]), "Customers")
    assert pareto_c["entities_for_80pct_rev_count"] == 2
    assert 0.0 < pareto_c["gini_coefficient"] < 1.0


def test_end_to_end_revenue_pipeline(
    tmp_path: Path, synthetic_revenue_transactions: pd.DataFrame
) -> None:
    proc_dir = tmp_path / "processed"
    rep_dir = tmp_path / "reports"
    proc_dir.mkdir()
    synthetic_revenue_transactions.to_parquet(
        proc_dir / "cleaned_transactions.parquet", index=False
    )

    artifacts = run_revenue_analysis_pipeline(processed_dir=proc_dir, report_dir=rep_dir)
    for path in artifacts.values():
        assert path.exists()
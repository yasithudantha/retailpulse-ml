"""Automated unit tests for Sprint 03 Part 10 (src/analysis/business_findings_synthesis.py)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.analysis.business_findings_synthesis import (
    analyze_concentration_and_cross_sell,
    analyze_customer_pillars,
    analyze_product_pillars,
    analyze_temporal_geo_retention,
    build_risk_and_recommendations,
    run_business_findings_pipeline,
)


@pytest.fixture()
def synthetic_executive_transactions() -> pd.DataFrame:
    """Create multi-quarter dataset covering VIP, declining, one-time, and low-performing SKUs."""
    rows = [
        # VIP Champion Customer 1001 (active in both H1 and H2)
        ("INV01", "22423", "REGENCY CAKESTAND 3 TIER", 20, "2011-01-15 10:00:00", 12.75, 1001, "United Kingdom", 255.0, 0, 20, 255.0),
        ("INV02", "85123A", "WHITE HANGING HEART T-LIGHT HOLDER", 50, "2011-03-10 11:00:00", 2.95, 1001, "United Kingdom", 147.5, 0, 50, 147.5),
        ("INV03", "22423", "REGENCY CAKESTAND 3 TIER", 30, "2011-09-20 14:00:00", 12.75, 1001, "United Kingdom", 382.5, 0, 30, 382.5),
        ("INV04", "85123A", "WHITE HANGING HEART T-LIGHT HOLDER", 60, "2011-11-18 15:00:00", 2.95, 1001, "United Kingdom", 177.0, 0, 60, 177.0),
        # Declining Repeat Customer 1002 (strong H1, dropped in H2)
        ("INV05", "85099B", "JUMBO BAG RED RETROSPOT", 100, "2011-01-20 09:30:00", 2.08, 1002, "Netherlands", 208.0, 0, 100, 208.0),
        ("INV06", "22386", "JUMBO BAG PINK POLKADOT", 100, "2011-02-15 10:30:00", 2.08, 1002, "Netherlands", 208.0, 0, 100, 208.0),
        ("INV07", "85099B", "JUMBO BAG RED RETROSPOT", 10, "2011-08-10 12:00:00", 2.08, 1002, "Netherlands", 20.8, 0, 10, 20.8),
        # One-Time Customer 1003 buying a low-performing SKU
        ("INV08", "99999", "RARE NOVELTY ITEM", 2, "2011-06-05 16:00:00", 4.50, 1003, "Germany", 9.0, 0, 2, 9.0),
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


def test_customer_and_product_pillars(synthetic_executive_transactions: pd.DataFrame) -> None:
    cust_res = analyze_customer_pillars(synthetic_executive_transactions)
    assert cust_res["metrics"]["identified_customers"] == 3
    assert cust_res["metrics"]["repeat_customers"] == 2
    assert cust_res["metrics"]["onetime_customers"] == 1
    assert cust_res["metrics"]["declining_repeat_customers"] == 1
    assert int(cust_res["declining_customers_df"].iloc[0]["customer_id"]) == 1002

    prod_res = analyze_product_pillars(synthetic_executive_transactions)
    assert prod_res["top10_revenue"].iloc[0]["stock_code"] == "22423"
    assert "99999" in set(prod_res["low_performing_df"]["stock_code"])
    assert "margin_proxy_index" in prod_res["top10_margin_proxy"].columns


def test_end_to_end_executive_synthesis_pipeline(
    tmp_path: Path, synthetic_executive_transactions: pd.DataFrame
) -> None:
    proc_dir = tmp_path / "processed"
    rep_dir = tmp_path / "reports"
    proc_dir.mkdir()
    synthetic_executive_transactions.to_parquet(
        proc_dir / "cleaned_transactions.parquet", index=False
    )

    artifacts = run_business_findings_pipeline(
        processed_dir=proc_dir,
        report_dir=rep_dir,
    )
    for path in artifacts.values():
        assert path.exists()

    md_text = artifacts["report_md"].read_text(encoding="utf-8")
    assert "Executive Summary of Findings" in md_text
    assert "Enterprise Business Risk Register" in md_text
    assert "Actionable Business Recommendations" in md_text
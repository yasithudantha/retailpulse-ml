"""Automated unit tests for Sprint 03 Part 2 (src/analysis/customer_analysis.py)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.analysis.customer_analysis import (
    analyze_purchasing_behaviour,
    analyze_purchasing_frequency,
    analyze_spending_behaviour,
    build_customer_master_table,
    compute_rfm_segmentation,
    run_customer_analysis_pipeline,
)


@pytest.fixture()
def synthetic_cust_transactions() -> pd.DataFrame:
    """Create deterministic multi-customer transaction history covering repeat, one-time, and cancelled buyers."""
    rows = [
        # Customer 1001: 3 regular orders spaced exactly 30 days apart -> £300 total
        ("INV01", "85123A", "ITEM A", 10, "2011-01-01 10:00:00", 10.0, 1001, "United Kingdom", 100.0, 0, 10, 100.0),
        ("INV02", "85123A", "ITEM A", 10, "2011-01-31 10:00:00", 10.0, 1001, "United Kingdom", 100.0, 0, 10, 100.0),
        ("INV03", "22423", "ITEM B", 5, "2011-03-02 10:00:00", 20.0, 1001, "United Kingdom", 100.0, 0, 5, 100.0),
        # Customer 1002: 2 orders with a 200-day gap -> £80 total
        ("INV04", "85123A", "ITEM A", 4, "2011-01-10 10:00:00", 10.0, 1002, "Ireland", 40.0, 0, 4, 40.0),
        ("INV05", "85123A", "ITEM A", 4, "2011-07-29 10:00:00", 10.0, 1002, "Ireland", 40.0, 0, 4, 40.0),
        # Customer 1003: 1 one-time order -> £25 total
        ("INV06", "22423", "ITEM B", 1, "2011-02-15 10:00:00", 25.0, 1003, "France", 25.0, 0, 1, 25.0),
        # Customer 1004: 1 order that was 100% cancelled -> net_quantity=0
        ("INV07", "23843", "ITEM C", 50, "2011-03-01 10:00:00", 5.0, 1004, "United Kingdom", 250.0, 50, 0, 0.0),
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
    df["customer_id"] = df["customer_id"].astype("Int64")
    return df


def test_customer_master_and_gaps(synthetic_cust_transactions: pd.DataFrame) -> None:
    master, snap = build_customer_master_table(synthetic_cust_transactions)
    assert len(master) == 4
    assert snap == pd.Timestamp("2011-07-30 10:00:00")

    c1001 = master.loc[master["customer_id"] == 1001].iloc[0]
    assert c1001["frequency"] == 3
    assert c1001["monetary"] == pytest.approx(300.0)
    assert c1001["avg_order_value"] == pytest.approx(100.0)
    assert c1001["mean_gap_days"] == pytest.approx(30.0)
    assert bool(c1001["is_regular_buyer"]) is True

    c1002 = master.loc[master["customer_id"] == 1002].iloc[0]
    assert c1002["max_gap_days"] == pytest.approx(200.0)
    assert bool(c1002["is_long_gap_buyer"]) is True

    c1004 = master.loc[master["customer_id"] == 1004].iloc[0]
    assert c1004["frequency"] == 0
    assert c1004["monetary"] == pytest.approx(0.0)
    assert bool(c1004["is_fully_cancelled_account"]) is True


def test_behav_freq_spend_and_rfm(synthetic_cust_transactions: pd.DataFrame) -> None:
    master, _ = build_customer_master_table(synthetic_cust_transactions)
    behav = analyze_purchasing_behaviour(master)
    freq = analyze_purchasing_frequency(master)
    spend = analyze_spending_behaviour(master)
    rfm_df, rfm_meta = compute_rfm_segmentation(master)

    assert behav["summary_kpis"]["total_unique_customers_all"] == 4
    assert behav["summary_kpis"]["active_customers_with_net_orders"] == 3
    assert behav["summary_kpis"]["fully_cancelled_only_customers"] == 1

    # 2 repeat buyers (1001, 1002) and 1 one-time buyer (1003) among 3 active customers
    assert freq["frequency_kpis"]["repeat_customers"] == 2
    assert freq["frequency_kpis"]["one_time_customers"] == 1
    assert spend["frequency_revenue_relationship"]["spearman_rho"] == pytest.approx(1.0)
    assert "rfm_segment" in rfm_df.columns
    assert not rfm_meta["segment_profile_table"].empty


def test_end_to_end_customer_pipeline(
    tmp_path: Path, synthetic_cust_transactions: pd.DataFrame
) -> None:
    proc_dir = tmp_path / "processed"
    rep_dir = tmp_path / "reports"
    proc_dir.mkdir()
    synthetic_cust_transactions.to_parquet(
        proc_dir / "cleaned_customer_transactions.parquet", index=False
    )

    artifacts = run_customer_analysis_pipeline(processed_dir=proc_dir, report_dir=rep_dir)
    for path in artifacts.values():
        assert path.exists()
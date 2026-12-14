"""Automated unit tests for Sprint 03 Part 1 (src/analysis/descriptive_stats.py)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.analysis.descriptive_stats import (
    compute_categorical_summary,
    compute_entity_and_volume_kpis,
    compute_numerical_summary,
    compute_transaction_frequency,
    run_descriptive_stats_pipeline,
)


@pytest.fixture()
def sample_clean_dfs() -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.DataFrame(
        [
            {
                "invoice_no": "500001",
                "stock_code": "85123A",
                "description": "WHITE HANGING HEART T-LIGHT HOLDER",
                "quantity": 6,
                "invoice_date": pd.Timestamp("2011-01-20 10:00:00"),
                "unit_price": 2.55,
                "customer_id": pd.Series([13085], dtype="Int64").iloc[0],
                "country": "United Kingdom",
                "line_total": 15.30,
                "is_cancellation": False,
                "invoice_year": 2011,
                "invoice_month": 1,
                "cancelled_qty": 0,
                "net_quantity": 6,
                "net_line_total": 15.30,
                "is_fully_cancelled": False,
            },
            {
                "invoice_no": "500001",
                "stock_code": "22423",
                "description": "REGENCY CAKESTAND 3 TIER",
                "quantity": 2,
                "invoice_date": pd.Timestamp("2011-01-10 10:00:00"),
                "unit_price": 12.75,
                "customer_id": pd.Series([13085], dtype="Int64").iloc[0],
                "country": "United Kingdom",
                "line_total": 25.50,
                "is_cancellation": False,
                "invoice_year": 2011,
                "invoice_month": 1,
                "cancelled_qty": 0,
                "net_quantity": 2,
                "net_line_total": 25.50,
                "is_fully_cancelled": False,
            },
            {
                "invoice_no": "500002",
                "stock_code": "85123A",
                "description": "WHITE HANGING HEART T-LIGHT HOLDER",
                "quantity": 12,
                "invoice_date": pd.Timestamp("2011-01-20 10:00:00"),
                "unit_price": 2.55,
                "customer_id": pd.Series([13085], dtype="Int64").iloc[0],
                "country": "United Kingdom",
                "line_total": 30.60,
                "is_cancellation": False,
                "invoice_year": 2011,
                "invoice_month": 1,
                "cancelled_qty": 2,
                "net_quantity": 10,
                "net_line_total": 25.50,
                "is_fully_cancelled": False,
            },
            {
                "invoice_no": "500003",
                "stock_code": "84879",
                "description": "ASSORTED COLOUR BIRD ORNAMENT",
                "quantity": 100,
                "invoice_date": pd.Timestamp("2011-02-05 11:15:00"),
                "unit_price": 1.45,
                "customer_id": pd.NA,
                "country": "Ireland",
                "line_total": 145.00,
                "is_cancellation": False,
                "invoice_year": 2011,
                "invoice_month": 2,
                "cancelled_qty": 0,
                "net_quantity": 100,
                "net_line_total": 145.00,
                "is_fully_cancelled": False,
            },
        ]
    )
    df["customer_id"] = df["customer_id"].astype("Int64")
    cust_df = df[df["customer_id"].notna()].reset_index(drop=True)
    return df, cust_df


def test_numerical_summary_metrics(sample_clean_dfs: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    clean_df, _ = sample_clean_dfs
    num_df = compute_numerical_summary(clean_df)
    qty_row = num_df.loc[num_df["feature"] == "quantity"].iloc[0]

    # quantities: [2, 6, 12, 100] -> mean=30.0, median=9.0, Q1=5.0, Q3=34.0, IQR=29.0
    assert qty_row["mean"] == pytest.approx(30.0)
    assert qty_row["median"] == pytest.approx(9.0)
    assert qty_row["q1"] == pytest.approx(5.0)
    assert qty_row["q3"] == pytest.approx(34.0)
    assert qty_row["iqr"] == pytest.approx(29.0)
    assert bool(qty_row["is_highly_skewed"]) is True


def test_kpis_and_frequency_calculations(sample_clean_dfs: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    clean_df, cust_df = sample_clean_dfs
    kpis = compute_entity_and_volume_kpis(clean_df, cust_df)
    freq = compute_transaction_frequency(clean_df, cust_df)
    cat = compute_categorical_summary(clean_df)

    assert kpis["unique_entities"]["unique_identified_customers"] == 1
    assert kpis["unique_entities"]["unique_products_stock_code"] == 3
    assert kpis["unique_entities"]["unique_invoices_all"] == 3
    assert kpis["transaction_records"]["total_clean_records"] == 4
    assert kpis["purchased_quantities"]["total_gross_units_purchased"] == 120
    assert kpis["purchased_quantities"]["total_net_units_purchased"] == 118
    assert kpis["average_quantity_per_transaction"]["mean_qty_per_line_item_gross"] == pytest.approx(30.0)
    assert kpis["average_quantity_per_transaction"]["mean_qty_per_invoice_basket_gross"] == pytest.approx(40.0)

    # Customer 13085 ordered on Jan 10 and Jan 20 -> 10.0 days inter-purchase interval
    assert freq["customer_frequency_summary"]["repeat_buyers"] == 1
    assert freq["customer_frequency_summary"]["mean_interpurchase_days_repeat_buyers"] == pytest.approx(10.0)
    assert len(cat["country_distribution"]) == 2


def test_end_to_end_pipeline(tmp_path: Path, sample_clean_dfs: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    clean_df, cust_df = sample_clean_dfs
    proc_dir = tmp_path / "processed"
    rep_dir = tmp_path / "reports"
    proc_dir.mkdir()
    clean_df.to_parquet(proc_dir / "cleaned_transactions.parquet", index=False)
    cust_df.to_parquet(proc_dir / "cleaned_customer_transactions.parquet", index=False)

    artifacts = run_descriptive_stats_pipeline(processed_dir=proc_dir, report_dir=rep_dir)
    for path in artifacts.values():
        assert path.exists()
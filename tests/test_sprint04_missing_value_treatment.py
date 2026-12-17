"""Automated unit tests for Sprint 04 Part 03 (src/preprocessing/missing_value_treatment.py)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.preprocessing.missing_value_treatment import (
    apply_retailpulse_missing_policy,
    assess_missing_values,
    run_imputation_experiments,
    run_sprint04_missing_value_treatment,
)


@pytest.fixture()
def synthetic_missing_transactions() -> pd.DataFrame:
    """Create dataset with missing CustomerIDs and recoverable UNKNOWN Descriptions."""
    rows = [
        ("INV001", "85123A", "WHITE HANGING HEART T-LIGHT HOLDER", 6, "2011-05-10 10:00:00", 2.95, 12345, "United Kingdom", 17.70, 0, 6, 17.70),
        ("INV002", "85123A", "WHITE HANGING HEART T-LIGHT HOLDER", 12, "2011-05-11 11:00:00", 2.55, 12346, "United Kingdom", 30.60, 0, 12, 30.60),
        # Guest checkout (CustomerID is None) + UNKNOWN description recoverable from StockCode 85123A
        ("INV003", "85123A", "UNKNOWN", 3, "2011-05-12 12:00:00", 2.95, None, "United Kingdom", 8.85, 0, 3, 8.85),
        # Guest checkout + unmapped StockCode
        ("INV004", "99999Z", "UNKNOWN", 2, "2011-05-13 13:00:00", 5.00, None, "France", 10.00, 0, 2, 10.00),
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
    df["quantity_raw"] = df["quantity"].astype(float)
    df["net_quantity_raw"] = df["net_quantity"].astype(float)
    df["unit_price_raw"] = df["unit_price"].astype(float)
    df["net_line_revenue_raw"] = df["net_line_total"].astype(float)
    df["is_non_merchandise"] = False
    df["is_return_or_cancellation"] = False
    df["is_b2b_bulk_outlier"] = False
    return df


def test_missing_assessment_imputation_and_retailpulse_policy(
    synthetic_missing_transactions: pd.DataFrame,
) -> None:
    audit_df, rel_df = assess_missing_values(synthetic_missing_transactions)
    cust_row = audit_df[audit_df["column_name"] == "customer_id"].iloc[0]
    assert int(cust_row["true_null_count"]) == 2
    assert cust_row["effective_missing_pct"] == 50.0

    bench_df, _ = run_imputation_experiments(synthetic_missing_transactions, sample_size=4, mask_fraction=0.25)
    assert len(bench_df) == 5  # Ground truth + Mean + Median + Constant + KNN

    tx_out, cust_out, stats_dict = apply_retailpulse_missing_policy(synthetic_missing_transactions)
    # 1. All 4 transactions retained in transaction table; CustomerIDs NEVER invented
    assert len(tx_out) == 4
    assert int(tx_out["customer_id"].isna().sum()) == 2
    assert int(tx_out["is_missing_customer_id"].sum()) == 2
    assert (tx_out.loc[tx_out["is_missing_customer_id"], "customer_id_segment"] == "UNIDENTIFIED_GUEST").all()

    # 2. Unidentified guest rows excluded from customer-level table
    assert len(cust_out) == 2
    assert int(cust_out["customer_id"].isna().sum()) == 0

    # 3. Description recovered from valid StockCode 85123A, unmapped labeled UNMAPPED_PRODUCT
    assert tx_out.loc[2, "description"] == "WHITE HANGING HEART T-LIGHT HOLDER"
    assert bool(tx_out.loc[2, "is_description_recovered"]) is True
    assert tx_out.loc[3, "description"] == "UNMAPPED_PRODUCT"
    assert stats_dict["descriptions_recovered_via_stock_code"] == 1


def test_end_to_end_missing_value_pipeline(
    tmp_path: Path, synthetic_missing_transactions: pd.DataFrame
) -> None:
    proc_dir = tmp_path / "processed"
    rep_dir = tmp_path / "reports"
    proc_dir.mkdir()
    synthetic_missing_transactions.to_parquet(
        proc_dir / "transactions_outlier_treated.parquet", index=False
    )

    artifacts = run_sprint04_missing_value_treatment(
        processed_dir=proc_dir,
        report_dir=rep_dir,
    )
    for path in artifacts.values():
        assert path.exists()
"""Automated unit and invariant tests for src/data/clean_data.py."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.clean_data import (
    build_quality_report,
    partition_transactions,
    recover_missing_descriptions,
    remove_exact_duplicates,
    run_cleaning_pipeline,
    standardize_schema_and_types,
)


@pytest.fixture()
def synthetic_raw_df() -> pd.DataFrame:
    """Create a realistic synthetic dataset covering every Online Retail II edge case."""
    rows = [
        # 1 & 2: Exact cross-sheet duplicate (should collapse to 1 row)
        {
            "Invoice": 489434,
            "StockCode": 85048,
            "Description": "  15CM CHRISTMAS   GLASS BALL  ",
            "Quantity": 12,
            "InvoiceDate": "2010-12-05 10:00:00",
            "Price": 6.95,
            "Customer ID": 13085.0,
            "Country": "United Kingdom ",
        },
        {
            "Invoice": 489434,
            "StockCode": 85048,
            "Description": "  15CM CHRISTMAS   GLASS BALL  ",
            "Quantity": 12,
            "InvoiceDate": "2010-12-05 10:00:00",
            "Price": 6.95,
            "Customer ID": 13085.0,
            "Country": "United Kingdom ",
        },
        # 3 & 4: Same (Invoice, StockCode, Customer ID) with DIFFERENT quantities (must BOTH be kept)
        {
            "Invoice": 489488,
            "StockCode": "22125",
            "Description": "UNION JACK HOT WATER BOTTLE",
            "Quantity": 2,
            "InvoiceDate": "2010-12-06 11:00:00",
            "Price": 5.95,
            "Customer ID": 17238.0,
            "Country": "United Kingdom",
        },
        {
            "Invoice": 489488,
            "StockCode": "22125",
            "Description": "UNION JACK HOT WATER BOTTLE",
            "Quantity": 1,
            "InvoiceDate": "2010-12-06 11:00:00",
            "Price": 5.95,
            "Customer ID": 17238.0,
            "Country": "United Kingdom",
        },
        # 5: Guest purchase with missing Description that CAN be recovered from SKU 85048
        {
            "Invoice": 489500,
            "StockCode": 85048,
            "Description": np.nan,
            "Quantity": 4,
            "InvoiceDate": "2010-12-07 12:00:00",
            "Price": 6.95,
            "Customer ID": np.nan,
            "Country": "France",
        },
        # 6: Valid 'C'-prefixed customer cancellation
        {
            "Invoice": "c489501",
            "StockCode": "85048",
            "Description": "15CM CHRISTMAS GLASS BALL",
            "Quantity": -2,
            "InvoiceDate": "2010-12-08 13:00:00",
            "Price": 6.95,
            "Customer ID": 13085.0,
            "Country": "United Kingdom",
        },
        # 7: Non-'C' negative quantity (warehouse damage/shrinkage -> quarantine)
        {
            "Invoice": 489502,
            "StockCode": "22125",
            "Description": "damaged",
            "Quantity": -10,
            "InvoiceDate": "2010-12-08 14:00:00",
            "Price": 0.0,
            "Customer ID": np.nan,
            "Country": "United Kingdom",
        },
        # 8: Zero unit price promotional item (-> quarantine)
        {
            "Invoice": 489503,
            "StockCode": "22125",
            "Description": "UNION JACK HOT WATER BOTTLE",
            "Quantity": 1,
            "InvoiceDate": "2010-12-08 15:00:00",
            "Price": 0.0,
            "Customer ID": 17238.0,
            "Country": "United Kingdom",
        },
        # 9: Non-product StockCode POST (-> quarantine)
        {
            "Invoice": 489504,
            "StockCode": "POST",
            "Description": "POSTAGE",
            "Quantity": 1,
            "InvoiceDate": "2010-12-08 16:00:00",
            "Price": 18.0,
            "Customer ID": 12680.0,
            "Country": "France",
        },
        # 10: 'A'-prefixed bad debt adjustment with negative price (-> quarantine)
        {
            "Invoice": "A563185",
            "StockCode": "B",
            "Description": "Adjust bad debt",
            "Quantity": 1,
            "InvoiceDate": "2011-08-12 14:50:00",
            "Price": -11062.06,
            "Customer ID": np.nan,
            "Country": "United Kingdom",
        },
    ]
    return pd.DataFrame(rows)


def test_standardize_schema_and_types(synthetic_raw_df: pd.DataFrame) -> None:
    typed = standardize_schema_and_types(synthetic_raw_df)

    assert list(typed.columns) == [
        "invoice_no",
        "stock_code",
        "description",
        "quantity",
        "invoice_date",
        "unit_price",
        "customer_id",
        "country",
    ]
    assert pd.api.types.is_string_dtype(typed["invoice_no"])
    assert pd.api.types.is_string_dtype(typed["stock_code"])
    assert typed["customer_id"].dtype == pd.Int64Dtype()
    assert typed.loc[0, "description"] == "15CM CHRISTMAS GLASS BALL"
    assert typed.loc[0, "country"] == "United Kingdom"
    assert typed.loc[5, "invoice_no"] == "C489501"


def test_deduplication_preserves_split_basket_lines(synthetic_raw_df: pd.DataFrame) -> None:
    typed = standardize_schema_and_types(synthetic_raw_df)
    deduped, removed = remove_exact_duplicates(typed)

    assert removed == 1
    assert len(deduped) == 9
    # Both split lines on invoice 489488 must remain intact
    inv_489488 = deduped[deduped["invoice_no"] == "489488"]
    assert len(inv_489488) == 2
    assert sorted(inv_489488["quantity"].tolist()) == [1, 2]


def test_description_imputation_and_partitioning(synthetic_raw_df: pd.DataFrame) -> None:
    typed = standardize_schema_and_types(synthetic_raw_df)
    deduped, removed = remove_exact_duplicates(typed)
    imputed, recovered = recover_missing_descriptions(deduped)

    assert recovered == 1
    assert imputed["description"].isna().sum() == 0

    clean_df, cancels_df, quarantine_df, breakdown = partition_transactions(imputed)

    # Row conservation check: 10 raw = 1 dup + 4 clean + 1 valid cancel + 4 quarantined
    assert len(clean_df) == 4
    assert len(cancels_df) == 1
    assert len(quarantine_df) == 4
    assert removed + len(clean_df) + len(cancels_df) + len(quarantine_df) == len(synthetic_raw_df)

    # Verify clean invariants
    assert (clean_df["quantity"] > 0).all()
    assert (clean_df["unit_price"] > 0).all()
    assert (~clean_df["is_cancellation"]).all()

    # Verify quarantine reasons
    assert breakdown == {
        "non_cancellation_non_positive_qty": 1,
        "zero_unit_price": 1,
        "non_product_stock_code": 1,
        "bad_debt_or_negative_price": 1,
    }


def test_end_to_end_pipeline_and_parquet_serialization(
    tmp_path: Path, synthetic_raw_df: pd.DataFrame
) -> None:
    excel_file = tmp_path / "online_retail_II.xlsx"
    with pd.ExcelWriter(excel_file) as writer:
        synthetic_raw_df.iloc[:5].to_excel(writer, sheet_name="Year 2009-2010", index=False)
        synthetic_raw_df.iloc[5:].to_excel(writer, sheet_name="Year 2010-2011", index=False)

    out_dir = tmp_path / "processed"
    rep_dir = tmp_path / "reports"

    artifacts = run_cleaning_pipeline(
        input_path=excel_file,
        output_dir=out_dir,
        report_dir=rep_dir,
    )

    for artifact_path in artifacts.values():
        assert artifact_path.exists(), f"Missing expected artifact: {artifact_path}"

    # Verify Parquet round-trip succeeds without mixed-type Arrow errors
    clean_loaded = pd.read_parquet(artifacts["clean_transactions"])
    cust_loaded = pd.read_parquet(artifacts["clean_customer_transactions"])
    assert len(clean_loaded) == 4
    assert len(cust_loaded) == 3  # Excludes the 1 guest order

    report = json.loads(artifacts["quality_report_json"].read_text(encoding="utf-8"))
    assert report["row_reconciliation"]["row_conservation_verified"] is True
    assert report["clean_dataset_kpis"]["gross_merchandise_value_gbp"] == pytest.approx(
        12 * 6.95 + 2 * 5.95 + 1 * 5.95 + 4 * 6.95, rel=1e-4
    )
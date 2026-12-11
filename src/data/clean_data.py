"""
Production Data Cleaning & Quality Audit Module for UCI Online Retail II.

Produces:
  1. cleaned_transactions.parquet          - All valid positive-quantity product sales (incl. guest checkouts)
  2. cleaned_customer_transactions.parquet - Valid product sales with non-null Customer ID (for RFM/CLV/churn)
  3. cancellations.parquet                 - Valid 'C'-prefixed customer cancellation records
  4. quarantine_invalid.parquet            - Quarantined anomalies (shrinkage, bad debt, zero price, non-SKU)
  5. data_quality_report.json & .md        - Deterministic step-by-step audit ledger & schema summary
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

EXPECTED_RAW_COLUMNS = [
    "Invoice",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "Price",
    "Customer ID",
    "Country",
]

SHEET_NAMES = ["Year 2009-2010", "Year 2010-2011"]

# Explicit non-product / service / fee / accounting StockCodes in UCI Online Retail II
NON_PRODUCT_STOCK_CODES = frozenset(
    {
        "POST",          # Postage
        "DOT",           # Dotcom Postage
        "M",             # Manual entry
        "D",             # Discount
        "S",             # Samples
        "C2",            # Carriage
        "C3",            # Carriage
        "BANK CHARGES",  # Bank charges
        "AMAZONFEE",     # Amazon marketplace fee
        "CRUK",          # CRUK Commission
        "B",             # Adjust bad debt
        "PADS",          # Nominal £0.001 pad adjustment
    }
)

NON_PRODUCT_REGEX = re.compile(r"^(TEST|GIFT_|ADJUST)", re.IGNORECASE)


def load_raw_retail_data(input_path: str | Path) -> tuple[pd.DataFrame, dict[str, int]]:
    """Load both worksheets from UCI Online Retail II and validate schema parity."""
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Raw dataset not found at: {path}")

    logger.info("Loading Excel workbook from %s", path)
    sheets = pd.read_excel(path, sheet_name=SHEET_NAMES)
    df_09_10 = sheets["Year 2009-2010"]
    df_10_11 = sheets["Year 2010-2011"]

    if list(df_09_10.columns) != list(df_10_11.columns):
        raise ValueError(
            f"Schema mismatch between sheets: {list(df_09_10.columns)} vs {list(df_10_11.columns)}"
        )
    if list(df_09_10.columns) != EXPECTED_RAW_COLUMNS:
        raise ValueError(
            f"Unexpected columns: {list(df_09_10.columns)}; expected {EXPECTED_RAW_COLUMNS}"
        )

    sheet_counts = {
        "Year 2009-2010": int(len(df_09_10)),
        "Year 2010-2011": int(len(df_10_11)),
    }
    raw_df = pd.concat([df_09_10, df_10_11], ignore_index=True)
    return raw_df, sheet_counts


def standardize_schema_and_types(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize column names to snake_case, eliminate mixed int/str object columns,
    trim whitespace, and cast Customer ID to nullable Int64.
    """
    out = df.copy()
    out = out.rename(
        columns={
            "Invoice": "invoice_no",
            "StockCode": "stock_code",
            "Description": "description",
            "Quantity": "quantity",
            "InvoiceDate": "invoice_date",
            "Price": "unit_price",
            "Customer ID": "customer_id",
            "Country": "country",
        }
    )

    # Eliminate mixed Python int/str types in identifier columns
    out["invoice_no"] = out["invoice_no"].astype("string").str.strip().str.upper()
    out["stock_code"] = out["stock_code"].astype("string").str.strip().str.upper()

    # Clean Description while preserving true nulls (<NA>)
    desc_series = out["description"].astype("string").str.strip()
    desc_series = desc_series.str.replace(r"\s+", " ", regex=True)
    out["description"] = desc_series.replace({"": pd.NA, "NAN": pd.NA, "NONE": pd.NA})

    out["country"] = out["country"].astype("string").str.strip()
    out["quantity"] = pd.to_numeric(out["quantity"], errors="raise").astype("int64")
    out["unit_price"] = pd.to_numeric(out["unit_price"], errors="raise").astype("float64")
    out["invoice_date"] = pd.to_datetime(out["invoice_date"], errors="raise")

    # Cast float Customer IDs (e.g., 13085.0) to nullable Int64 (13085 / <NA>)
    cust_num = pd.to_numeric(out["customer_id"], errors="coerce")
    out["customer_id"] = cust_num.round().astype("Int64")

    return out


def remove_exact_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """
    Remove exact row-level duplicates (primarily the Dec 1-9, 2010 cross-sheet overlap)
    while preserving distinct line items that share (invoice_no, stock_code, customer_id)
    but differ in quantity or price.
    """
    before = len(df)
    deduped = df.drop_duplicates(keep="first").reset_index(drop=True)
    removed = before - len(deduped)
    return deduped, int(removed)


def recover_missing_descriptions(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """
    Impute missing product descriptions deterministically using the modal non-null
    description per stock_code (excluding non-product SKUs).
    """
    out = df.copy()
    missing_before = int(out["description"].isna().sum())
    if missing_before == 0:
        return out, 0

    is_non_product = out["stock_code"].isin(NON_PRODUCT_STOCK_CODES) | out[
        "stock_code"
    ].str.contains(NON_PRODUCT_REGEX, na=False)

    valid_pairs = out.loc[out["description"].notna() & ~is_non_product, ["stock_code", "description"]]
    if valid_pairs.empty:
        return out, 0

    modal_desc_map = (
        valid_pairs.groupby("stock_code")["description"]
        .agg(lambda s: s.mode().iloc[0])
    )

    fill_mask = out["description"].isna() & ~is_non_product
    out.loc[fill_mask, "description"] = out.loc[fill_mask, "stock_code"].map(modal_desc_map)
    missing_after = int(out["description"].isna().sum())
    recovered = missing_before - missing_after
    return out, recovered


def partition_transactions(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """
    Deterministically partition deduplicated records into three mutually exclusive sets:
      1. clean_transactions: Valid product purchases (quantity > 0, unit_price > 0)
      2. cancellations:      Valid 'C'-prefixed cancellation invoices (quantity < 0, unit_price > 0)
      3. quarantine:         Invalid / non-product / accounting adjustment rows with explicit reason
    """
    work = df.copy()
    work["line_total"] = (work["quantity"] * work["unit_price"]).round(4)
    work["is_cancellation"] = work["invoice_no"].str.startswith("C", na=False)

    is_debt_adj = work["invoice_no"].str.startswith("A", na=False) | (work["unit_price"] < 0)
    is_non_product_sku = work["stock_code"].isin(NON_PRODUCT_STOCK_CODES) | work[
        "stock_code"
    ].str.contains(NON_PRODUCT_REGEX, na=False)
    is_valid_cancellation = (
        work["is_cancellation"]
        & (work["quantity"] < 0)
        & (work["unit_price"] > 0)
        & ~is_non_product_sku
    )
    is_malformed_cancellation = work["is_cancellation"] & ~is_valid_cancellation
    is_non_cancel_non_pos_qty = ~work["is_cancellation"] & (work["quantity"] <= 0)
    is_zero_price = work["unit_price"] == 0
    is_missing_desc = work["description"].isna()

    # Priority-ordered mutually exclusive quarantine reasons
    quarantine_reason = pd.Series(pd.NA, index=work.index, dtype="string")
    quarantine_reason = quarantine_reason.mask(is_debt_adj, "bad_debt_or_negative_price")
    quarantine_reason = quarantine_reason.mask(
        quarantine_reason.isna() & is_malformed_cancellation, "malformed_or_non_product_cancellation"
    )
    quarantine_reason = quarantine_reason.mask(
        quarantine_reason.isna() & is_non_cancel_non_pos_qty, "non_cancellation_non_positive_qty"
    )
    quarantine_reason = quarantine_reason.mask(
        quarantine_reason.isna() & is_zero_price, "zero_unit_price"
    )
    quarantine_reason = quarantine_reason.mask(
        quarantine_reason.isna() & is_non_product_sku, "non_product_stock_code"
    )
    quarantine_reason = quarantine_reason.mask(
        quarantine_reason.isna() & is_missing_desc, "unrecoverable_missing_description"
    )

    quarantine_mask = quarantine_reason.notna()
    cancellation_mask = ~quarantine_mask & is_valid_cancellation
    clean_mask = ~quarantine_mask & ~cancellation_mask

    # Final defensive assertions on clean dataset
    clean_df = work.loc[clean_mask].copy().reset_index(drop=True)
    assert (clean_df["quantity"] > 0).all(), "Clean dataset contains non-positive quantity!"
    assert (clean_df["unit_price"] > 0).all(), "Clean dataset contains non-positive unit_price!"
    assert (~clean_df["is_cancellation"]).all(), "Clean dataset contains cancellation rows!"
    assert clean_df["description"].notna().all(), "Clean dataset contains null descriptions!"

    # Add temporal helper columns for downstream feature engineering
    clean_df["invoice_year"] = clean_df["invoice_date"].dt.year.astype("int32")
    clean_df["invoice_month"] = clean_df["invoice_date"].dt.month.astype("int32")

    cancellations_df = work.loc[cancellation_mask].copy().reset_index(drop=True)
    quarantine_df = (
        work.loc[quarantine_mask]
        .assign(quarantine_reason=quarantine_reason.loc[quarantine_mask])
        .reset_index(drop=True)
    )

    quarantine_breakdown = (
        quarantine_df["quarantine_reason"].value_counts().astype(int).to_dict()
    )

    return clean_df, cancellations_df, quarantine_df, quarantine_breakdown


def build_quality_report(
    sheet_counts: dict[str, int],
    raw_df: pd.DataFrame,
    exact_duplicates_removed: int,
    descriptions_recovered: int,
    clean_df: pd.DataFrame,
    clean_customer_df: pd.DataFrame,
    cancellations_df: pd.DataFrame,
    quarantine_df: pd.DataFrame,
    quarantine_breakdown: dict[str, int],
) -> dict[str, Any]:
    """Build structured JSON-serializable Data Quality & Row Reconciliation Report."""
    raw_rows = int(len(raw_df))
    accounted_rows = (
        exact_duplicates_removed
        + len(clean_df)
        + len(cancellations_df)
        + len(quarantine_df)
    )
    if raw_rows != accounted_rows:
        raise AssertionError(
            f"Row conservation failed: raw={raw_rows} vs accounted={accounted_rows}"
        )

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "UCI Online Retail II",
        "source_sheets": sheet_counts,
        "date_range": {
            "min": str(clean_df["invoice_date"].min()),
            "max": str(clean_df["invoice_date"].max()),
        },
        "row_reconciliation": {
            "raw_total_rows": raw_rows,
            "exact_duplicates_removed": int(exact_duplicates_removed),
            "clean_all_transactions": int(len(clean_df)),
            "clean_identified_customer_transactions": int(len(clean_customer_df)),
            "clean_guest_transactions": int(len(clean_df) - len(clean_customer_df)),
            "valid_cancellations_separated": int(len(cancellations_df)),
            "quarantined_invalid_rows": int(len(quarantine_df)),
            "row_conservation_verified": True,
        },
        "imputation_summary": {
            "descriptions_recovered_via_stock_code": int(descriptions_recovered),
        },
        "quarantine_breakdown": quarantine_breakdown,
        "clean_dataset_kpis": {
            "unique_invoices": int(clean_df["invoice_no"].nunique()),
            "unique_products": int(clean_df["stock_code"].nunique()),
            "unique_identified_customers": int(clean_customer_df["customer_id"].nunique()),
            "unique_countries": int(clean_df["country"].nunique()),
            "total_units_sold": int(clean_df["quantity"].sum()),
            "gross_merchandise_value_gbp": round(float(clean_df["line_total"].sum()), 2),
            "identified_customer_gmv_gbp": round(float(clean_customer_df["line_total"].sum()), 2),
            "valid_cancellation_gmv_gbp": round(float(cancellations_df["line_total"].sum()), 2),
        },
        "clean_schema_dtypes": {col: str(dtype) for col, dtype in clean_df.dtypes.items()},
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    """Render human-readable Markdown summary for repository documentation."""
    rec = report["row_reconciliation"]
    kpi = report["clean_dataset_kpis"]
    lines = [
        "# Sprint 02 — Data Cleaning & Quality Audit Report",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Clean Date Range:** `{report['date_range']['min']}` to `{report['date_range']['max']}`",
        f"- **Row Conservation Check:** `{'PASSED' if rec['row_conservation_verified'] else 'FAILED'}`",
        "",
        "## 1. Row Reconciliation Ledger",
        "",
        "| Pipeline Stage | Row Count | Share of Raw |",
        "| :--- | ---: | ---: |",
        f"| Raw Combined Input | {rec['raw_total_rows']:,} | 100.00% |",
        f"| Exact Duplicates Removed | -{rec['exact_duplicates_removed']:,} | {rec['exact_duplicates_removed'] / rec['raw_total_rows']:.2%} |",
        f"| Valid Cancellations Separated (`C` prefix) | -{rec['valid_cancellations_separated']:,} | {rec['valid_cancellations_separated'] / rec['raw_total_rows']:.2%} |",
        f"| Quarantined Invalid / Non-Product Rows | -{rec['quarantined_invalid_rows']:,} | {rec['quarantined_invalid_rows'] / rec['raw_total_rows']:.2%} |",
        f"| **Clean All Transactions (incl. Guest)** | **{rec['clean_all_transactions']:,}** | **{rec['clean_all_transactions'] / rec['raw_total_rows']:.2%}** |",
        f"| Clean Customer-Identified Transactions | {rec['clean_identified_customer_transactions']:,} | {rec['clean_identified_customer_transactions'] / rec['raw_total_rows']:.2%} |",
        "",
        "## 2. Quarantine Breakdown",
        "",
        "| Quarantine Reason | Row Count |",
        "| :--- | ---: |",
    ]
    for reason, count in report["quarantine_breakdown"].items():
        lines.append(f"| `{reason}` | {count:,} |")

    lines.extend(
        [
            "",
            "## 3. Clean Dataset Financial & Entity KPIs",
            "",
            "| Metric | Value |",
            "| :--- | ---: |",
            f"| Unique Clean Invoices | {kpi['unique_invoices']:,} |",
            f"| Unique Clean SKUs | {kpi['unique_products']:,} |",
            f"| Unique Identified Customers | {kpi['unique_identified_customers']:,} |",
            f"| Unique Countries | {kpi['unique_countries']:,} |",
            f"| Total Units Sold | {kpi['total_units_sold']:,} |",
            f"| Gross Merchandise Value (All Clean) | £{kpi['gross_merchandise_value_gbp']:,.2f} |",
            f"| Gross Merchandise Value (Identified Customers) | £{kpi['identified_customer_gmv_gbp']:,.2f} |",
            f"| Valid Cancellation Value | £{kpi['valid_cancellation_gmv_gbp']:,.2f} |",
            "",
        ]
    )
    return "\n".join(lines)


def run_cleaning_pipeline(
    input_path: str | Path = "data/raw/online_retail_II.xlsx",
    output_dir: str | Path = "data/processed",
    report_dir: str | Path = "reports",
) -> dict[str, Path]:
    """Execute full deterministic Sprint 02 cleaning pipeline and persist artifacts."""
    out_dir = Path(output_dir)
    rep_dir = Path(report_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)

    raw_df, sheet_counts = load_raw_retail_data(input_path)
    typed_df = standardize_schema_and_types(raw_df)
    deduped_df, dups_removed = remove_exact_duplicates(typed_df)
    imputed_df, desc_recovered = recover_missing_descriptions(deduped_df)
    clean_df, cancellations_df, quarantine_df, quarantine_breakdown = partition_transactions(
        imputed_df
    )

    clean_customer_df = clean_df[clean_df["customer_id"].notna()].copy().reset_index(drop=True)

    report = build_quality_report(
        sheet_counts=sheet_counts,
        raw_df=raw_df,
        exact_duplicates_removed=dups_removed,
        descriptions_recovered=desc_recovered,
        clean_df=clean_df,
        clean_customer_df=clean_customer_df,
        cancellations_df=cancellations_df,
        quarantine_df=quarantine_df,
        quarantine_breakdown=quarantine_breakdown,
    )

    paths = {
        "clean_transactions": out_dir / "cleaned_transactions.parquet",
        "clean_customer_transactions": out_dir / "cleaned_customer_transactions.parquet",
        "cancellations": out_dir / "cancellations.parquet",
        "quarantine_invalid": out_dir / "quarantine_invalid.parquet",
        "quality_report_json": rep_dir / "data_quality_report.json",
        "quality_report_md": rep_dir / "data_quality_report.md",
    }

    clean_df.to_parquet(paths["clean_transactions"], index=False)
    clean_customer_df.to_parquet(paths["clean_customer_transactions"], index=False)
    cancellations_df.to_parquet(paths["cancellations"], index=False)
    quarantine_df.to_parquet(paths["quarantine_invalid"], index=False)

    paths["quality_report_json"].write_text(json.dumps(report, indent=2), encoding="utf-8")
    paths["quality_report_md"].write_text(render_markdown_report(report), encoding="utf-8")

    logger.info(
        "Cleaning complete: %s clean rows (%s customer-linked), %s cancellations, %s quarantined.",
        f"{len(clean_df):,}",
        f"{len(clean_customer_df):,}",
        f"{len(cancellations_df):,}",
        f"{len(quarantine_df):,}",
    )
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Sprint 02 data cleaning and audit pipeline.")
    parser.add_argument(
        "--input",
        type=str,
        default="data/raw/online_retail_II.xlsx",
        help="Path to raw UCI Online Retail II Excel workbook.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/processed",
        help="Directory for cleaned Parquet datasets.",
    )
    parser.add_argument(
        "--report-dir",
        type=str,
        default="reports",
        help="Directory for JSON and Markdown data quality reports.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()
    run_cleaning_pipeline(
        input_path=args.input,
        output_dir=args.output_dir,
        report_dir=args.report_dir,
    )
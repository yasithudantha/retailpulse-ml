"""
Production Data Cleaning & Quality Audit Module for RetailPulse (UCI Online Retail II).

Produces:
  1. cleaned_transactions.parquet          - All valid positive-quantity product sales (gross + net reconciled)
  2. cleaned_customer_transactions.parquet - Valid customer-linked product sales (for RFM/CLV/churn/demand)
  3. cancellations.parquet                 - Valid 'C'-prefixed customer cancellations with match audit status
  4. quarantine_invalid.parquet            - Quarantined anomalies (shrinkage, bad debt, zero price, non-SKU)
  5. data_quality_report.json & .md        - Deterministic step-by-step audit ledger & schema summary
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections import defaultdict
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
        "GIFT",          # Generic gift voucher code
    }
)

# Non-capturing regex avoids pandas UserWarning while catching TEST*, GIFT_*, ADJUST*
NON_PRODUCT_REGEX = re.compile(r"^(?:TEST|GIFT_|ADJUST)", re.IGNORECASE)

COUNTRY_CANONICAL_MAP = {
    "EIRE": "Ireland",
    "RSA": "South Africa",
}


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
    trim whitespace, canonicalize country labels, and cast Customer ID to nullable Int64.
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

    out["invoice_no"] = out["invoice_no"].astype("string").str.strip().str.upper()
    out["stock_code"] = out["stock_code"].astype("string").str.strip().str.upper()

    desc_series = out["description"].astype("string").str.strip()
    desc_series = desc_series.str.replace(r"\s+", " ", regex=True)
    out["description"] = desc_series.replace({"": pd.NA, "NAN": pd.NA, "NONE": pd.NA})

    out["country"] = (
        out["country"].astype("string").str.strip().replace(COUNTRY_CANONICAL_MAP)
    )
    out["quantity"] = pd.to_numeric(out["quantity"], errors="raise").astype("int64")
    out["unit_price"] = pd.to_numeric(out["unit_price"], errors="raise").astype("float64")
    out["invoice_date"] = pd.to_datetime(out["invoice_date"], errors="raise")

    cust_num = pd.to_numeric(out["customer_id"], errors="coerce")
    out["customer_id"] = cust_num.round().astype("Int64")

    return out


def remove_exact_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """
    Remove exact row-level duplicates (primarily the Dec 1-9, 2010 cross-sheet overlap)
    while preserving distinct split basket lines that differ in quantity or price.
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

    valid_pairs = out.loc[
        out["description"].notna() & ~is_non_product, ["stock_code", "description"]
    ]
    if valid_pairs.empty:
        return out, 0

    modal_desc_map = valid_pairs.groupby("stock_code")["description"].agg(
        lambda s: s.mode().iloc[0]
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

    quarantine_reason = pd.Series(pd.NA, index=work.index, dtype="string")
    quarantine_reason = quarantine_reason.mask(is_debt_adj, "bad_debt_or_negative_price")
    quarantine_reason = quarantine_reason.mask(
        quarantine_reason.isna() & is_malformed_cancellation,
        "malformed_or_non_product_cancellation",
    )
    quarantine_reason = quarantine_reason.mask(
        quarantine_reason.isna() & is_non_cancel_non_pos_qty,
        "non_cancellation_non_positive_qty",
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

    clean_df = (
        work.loc[clean_mask]
        .sort_values(["invoice_date", "invoice_no"], kind="mergesort")
        .reset_index(drop=True)
    )
    assert (clean_df["quantity"] > 0).all(), "Clean dataset contains non-positive quantity!"
    assert (clean_df["unit_price"] > 0).all(), "Clean dataset contains non-positive unit_price!"
    assert (~clean_df["is_cancellation"]).all(), "Clean dataset contains cancellation rows!"
    assert clean_df["description"].notna().all(), "Clean dataset contains null descriptions!"

    clean_df["invoice_year"] = clean_df["invoice_date"].dt.year.astype("int32")
    clean_df["invoice_month"] = clean_df["invoice_date"].dt.month.astype("int32")

    cancellations_df = (
        work.loc[cancellation_mask]
        .sort_values(["invoice_date", "invoice_no"], kind="mergesort")
        .reset_index(drop=True)
    )
    quarantine_df = (
        work.loc[quarantine_mask]
        .assign(quarantine_reason=quarantine_reason.loc[quarantine_mask])
        .reset_index(drop=True)
    )

    quarantine_breakdown = (
        quarantine_df["quarantine_reason"].value_counts().astype(int).to_dict()
    )

    return clean_df, cancellations_df, quarantine_df, quarantine_breakdown


def reconcile_cancellations(
    clean_df: pd.DataFrame,
    cancellations_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """
    Deterministically match 'C'-prefixed cancellations back to prior purchase lines
    for the same (customer_id, stock_code):
      Pass 1: Exact full-line quantity match (most recent prior uncancelled line).
      Pass 2: Partial / multi-line LIFO quantity allocation across prior lines.

    Adds to clean_df:
      - cancelled_qty (int64)
      - net_quantity (int64)
      - net_line_total (float64)
      - is_fully_cancelled (bool)
    """
    clean_out = clean_df.copy()
    cancels_out = cancellations_df.copy()

    n_clean = len(clean_out)
    n_cancels = len(cancels_out)

    cancelled_qty = np.zeros(n_clean, dtype=np.int64)
    clean_qty = clean_out["quantity"].to_numpy(dtype=np.int64)
    clean_dates = clean_out["invoice_date"].to_numpy()
    clean_cust = clean_out["customer_id"]
    clean_sku = clean_out["stock_code"].astype(str).to_numpy()

    # Build index lookup only for customer-linked purchase rows
    purchase_lookup: dict[tuple[int, str], list[int]] = defaultdict(list)
    valid_cust_mask = clean_cust.notna().to_numpy()
    cust_int_vals = clean_cust.fillna(-1).to_numpy(dtype=np.int64)

    for idx in np.flatnonzero(valid_cust_mask):
        purchase_lookup[(int(cust_int_vals[idx]), clean_sku[idx])].append(int(idx))

    c_matched_qty = np.zeros(n_cancels, dtype=np.int64)
    c_match_status = np.full(n_cancels, "unmatched_no_customer_id", dtype=object)

    c_qty_arr = cancels_out["quantity"].to_numpy(dtype=np.int64)
    c_dates_arr = cancels_out["invoice_date"].to_numpy()
    c_cust_series = cancels_out["customer_id"]
    c_sku_arr = cancels_out["stock_code"].astype(str).to_numpy()
    c_valid_cust = c_cust_series.notna().to_numpy()
    c_cust_int = c_cust_series.fillna(-1).to_numpy(dtype=np.int64)

    for c_idx in range(n_cancels):
        if not c_valid_cust[c_idx]:
            continue

        key = (int(c_cust_int[c_idx]), c_sku_arr[c_idx])
        need = int(abs(c_qty_arr[c_idx]))
        c_time = c_dates_arr[c_idx]

        candidates = [
            p
            for p in purchase_lookup.get(key, ())
            if clean_dates[p] <= c_time and (clean_qty[p] - cancelled_qty[p]) > 0
        ]
        if not candidates:
            c_match_status[c_idx] = "unmatched_pre_window_or_no_prior"
            continue

        # Pass 1: Exact single-line full match (most recent prior order first)
        exact_matched = False
        for p in reversed(candidates):
            if cancelled_qty[p] == 0 and clean_qty[p] == need:
                cancelled_qty[p] = need
                c_matched_qty[c_idx] = need
                c_match_status[c_idx] = "exact_full_line"
                exact_matched = True
                break

        if exact_matched:
            continue

        # Pass 2: Partial or multi-line LIFO allocation
        remaining = need
        for p in reversed(candidates):
            avail = int(clean_qty[p] - cancelled_qty[p])
            if avail <= 0:
                continue
            alloc = min(avail, remaining)
            cancelled_qty[p] += alloc
            remaining -= alloc
            if remaining == 0:
                break

        matched = need - remaining
        c_matched_qty[c_idx] = matched
        if remaining == 0:
            c_match_status[c_idx] = "partial_or_multi_line"
        elif matched > 0:
            c_match_status[c_idx] = "partially_reconciled"
        else:
            c_match_status[c_idx] = "unmatched_pre_window_or_no_prior"

    clean_out["cancelled_qty"] = cancelled_qty
    clean_out["net_quantity"] = clean_out["quantity"] - clean_out["cancelled_qty"]
    clean_out["net_line_total"] = (clean_out["net_quantity"] * clean_out["unit_price"]).round(4)
    clean_out["is_fully_cancelled"] = clean_out["net_quantity"] == 0

    assert (clean_out["cancelled_qty"] >= 0).all(), "Negative cancelled_qty detected!"
    assert (clean_out["net_quantity"] >= 0).all(), "Negative net_quantity detected!"

    cancels_out["matched_qty"] = c_matched_qty
    cancels_out["unmatched_qty"] = cancels_out["quantity"].abs() - cancels_out["matched_qty"]
    cancels_out["match_status"] = pd.Series(c_match_status, dtype="string")

    reconciliation_summary = {
        "total_cancellation_rows": int(n_cancels),
        "cancellation_match_status_counts": (
            cancels_out["match_status"].value_counts().astype(int).to_dict()
        ),
        "total_cancelled_units_reconciled": int(clean_out["cancelled_qty"].sum()),
        "fully_cancelled_order_lines": int(clean_out["is_fully_cancelled"].sum()),
        "partially_cancelled_order_lines": int(
            ((clean_out["cancelled_qty"] > 0) & (~clean_out["is_fully_cancelled"])).sum()
        ),
        "reconciled_cancellation_value_gbp": round(
            float((clean_out["cancelled_qty"] * clean_out["unit_price"]).sum()), 2
        ),
    }

    return clean_out, cancels_out, reconciliation_summary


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
    reconciliation_summary: dict[str, Any],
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
        "cancellation_reconciliation": reconciliation_summary,
        "clean_dataset_kpis": {
            "unique_invoices": int(clean_df["invoice_no"].nunique()),
            "unique_products": int(clean_df["stock_code"].nunique()),
            "unique_identified_customers": int(clean_customer_df["customer_id"].nunique()),
            "unique_countries": int(clean_df["country"].nunique()),
            "gross_units_sold": int(clean_df["quantity"].sum()),
            "net_units_sold": int(clean_df["net_quantity"].sum()),
            "gross_merchandise_value_gbp": round(float(clean_df["line_total"].sum()), 2),
            "net_merchandise_value_gbp": round(float(clean_df["net_line_total"].sum()), 2),
            "identified_customer_gross_gmv_gbp": round(
                float(clean_customer_df["line_total"].sum()), 2
            ),
            "identified_customer_net_gmv_gbp": round(
                float(clean_customer_df["net_line_total"].sum()), 2
            ),
            "valid_cancellation_raw_value_gbp": round(
                float(cancellations_df["line_total"].sum()), 2
            ),
        },
        "clean_schema_dtypes": {col: str(dtype) for col, dtype in clean_df.dtypes.items()},
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    """Render human-readable Markdown summary for repository documentation."""
    rec = report["row_reconciliation"]
    kpi = report["clean_dataset_kpis"]
    can = report["cancellation_reconciliation"]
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
            "## 3. Order-to-Cancellation Reconciliation",
            "",
            "| Reconciliation Metric | Value |",
            "| :--- | ---: |",
            f"| Fully Cancelled Order Lines (`net_quantity == 0`) | {can['fully_cancelled_order_lines']:,} |",
            f"| Partially Cancelled Order Lines | {can['partially_cancelled_order_lines']:,} |",
            f"| Total Reconciled Cancelled Units | {can['total_cancelled_units_reconciled']:,} |",
            f"| Reconciled Cancellation Value | £{can['reconciled_cancellation_value_gbp']:,.2f} |",
            "",
            "## 4. Clean Dataset Financial & Entity KPIs",
            "",
            "| Metric | Value |",
            "| :--- | ---: |",
            f"| Unique Clean Invoices | {kpi['unique_invoices']:,} |",
            f"| Unique Clean SKUs | {kpi['unique_products']:,} |",
            f"| Unique Identified Customers | {kpi['unique_identified_customers']:,} |",
            f"| Unique Canonical Countries | {kpi['unique_countries']:,} |",
            f"| Gross Units Sold / Net Units Sold | {kpi['gross_units_sold']:,} / {kpi['net_units_sold']:,} |",
            f"| Gross Merchandise Value (All Clean) | £{kpi['gross_merchandise_value_gbp']:,.2f} |",
            f"| **Net Realized GMV (All Clean, post-cancellations)** | **£{kpi['net_merchandise_value_gbp']:,.2f}** |",
            f"| Identified Customer Gross GMV | £{kpi['identified_customer_gross_gmv_gbp']:,.2f} |",
            f"| **Identified Customer Net GMV (for RFM/CLV)** | **£{kpi['identified_customer_net_gmv_gbp']:,.2f}** |",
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
    clean_df, cancellations_df, reconciliation_summary = reconcile_cancellations(
        clean_df, cancellations_df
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
        reconciliation_summary=reconciliation_summary,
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
        "Cleaning complete: %s clean rows (%s customer-linked), %s cancellations (%s fully cancelled lines), %s quarantined.",
        f"{len(clean_df):,}",
        f"{len(clean_customer_df):,}",
        f"{len(cancellations_df):,}",
        f"{reconciliation_summary['fully_cancelled_order_lines']:,}",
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
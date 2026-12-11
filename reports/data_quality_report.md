# Sprint 02 — Data Cleaning & Quality Audit Report

- **Generated (UTC):** `2026-12-11T12:47:50.650051+00:00`
- **Clean Date Range:** `2009-12-01 07:45:00` to `2011-12-09 12:50:00`
- **Row Conservation Check:** `PASSED`

## 1. Row Reconciliation Ledger

| Pipeline Stage | Row Count | Share of Raw |
| :--- | ---: | ---: |
| Raw Combined Input | 1,067,371 | 100.00% |
| Exact Duplicates Removed | -34,335 | 3.22% |
| Valid Cancellations Separated (`C` prefix) | -17,914 | 1.68% |
| Quarantined Invalid / Non-Product Rows | -11,782 | 1.10% |
| **Clean All Transactions (incl. Guest)** | **1,003,340** | **94.00%** |
| Clean Customer-Identified Transactions | 776,579 | 72.76% |

## 2. Quarantine Breakdown

| Quarantine Reason | Row Count |
| :--- | ---: |
| `non_product_stock_code` | 4,572 |
| `non_cancellation_non_positive_qty` | 3,393 |
| `zero_unit_price` | 2,621 |
| `malformed_or_non_product_cancellation` | 1,190 |
| `bad_debt_or_negative_price` | 6 |

## 3. Order-to-Cancellation Reconciliation

| Reconciliation Metric | Value |
| :--- | ---: |
| Fully Cancelled Order Lines (`net_quantity == 0`) | 6,678 |
| Partially Cancelled Order Lines | 9,004 |
| Total Reconciled Cancelled Units | 450,259 |
| Reconciled Cancellation Value | £730,653.14 |

## 4. Clean Dataset Financial & Entity KPIs

| Metric | Value |
| :--- | ---: |
| Unique Clean Invoices | 39,516 |
| Unique Clean SKUs | 4,724 |
| Unique Identified Customers | 5,852 |
| Unique Canonical Countries | 43 |
| Gross Units Sold / Net Units Sold | 11,188,044 / 10,737,785 |
| Gross Merchandise Value (All Clean) | £19,643,861.62 |
| **Net Realized GMV (All Clean, post-cancellations)** | **£18,913,208.48** |
| Identified Customer Gross GMV | £17,068,582.72 |
| **Identified Customer Net GMV (for RFM/CLV)** | **£16,337,929.58** |

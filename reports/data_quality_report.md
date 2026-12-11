# Sprint 02 — Data Cleaning & Quality Audit Report

- **Generated (UTC):** `2026-12-11T12:19:59.153648+00:00`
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

## 3. Clean Dataset Financial & Entity KPIs

| Metric | Value |
| :--- | ---: |
| Unique Clean Invoices | 39,516 |
| Unique Clean SKUs | 4,724 |
| Unique Identified Customers | 5,852 |
| Unique Countries | 43 |
| Total Units Sold | 11,188,044 |
| Gross Merchandise Value (All Clean) | £19,643,861.62 |
| Gross Merchandise Value (Identified Customers) | £17,068,582.72 |
| Valid Cancellation Value | £-716,425.97 |

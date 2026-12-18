# Sprint 03 (Part 1) — Descriptive Statistics & Distribution Analysis Report

- **Generated (UTC):** `2026-12-14T14:23:52.747727+00:00`

## 1. Entity Counts, Volume & Average KPIs

| Metric | Value |
| :--- | ---: |
| Total Clean Transaction Records (Line Items) | 1,003,340 |
| Identified-Customer Records / Guest Records | 776,579 (77.40%) / 226,761 (22.60%) |
| Unique Identified Customers | 5,852 |
| Unique Products (`stock_code`) | 4,724 |
| Unique Invoices (All / Customer-Linked / Guest) | 39,516 / 36,594 / 2,922 |
| Total Purchased Quantities (Gross / Net Reconciled) | 11,188,044 / 10,737,785 |
| Avg Quantity per Line Item (Gross Mean / Median) | 11.15 / 4.00 |
| Avg Quantity per Invoice Basket (Net Mean / Gross Median) | 271.73 / 148.00 |
| Avg Unit Price (Unweighted Mean / Median / Volume-Weighted ASP) | £3.34 / £2.10 / £1.76 |

## 2. Numerical Feature Descriptive Statistics & Skewness Diagnostics

| Feature | Mean | Median | Mode | Std Dev | Variance | Min | Q1 | Q3 | Max | IQR | Skewness | Kurtosis | Log1p Skew | Classification |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `quantity` | 11.15 | 4.00 | 1.00 | 128.74 | 16,573.73 | 1.00 | 1.00 | 12.00 | 80,995.00 | 11.00 | 453.21 | 267324.73 | 1.05 | Severely Right-Skewed (Heavy-Tailed) |
| `unit_price` | 3.34 | 2.10 | 1.25 | 4.75 | 22.61 | 0.03 | 1.25 | 4.13 | 1,157.15 | 2.88 | 41.09 | 5991.46 | 0.72 | Severely Right-Skewed (Heavy-Tailed) |
| `line_total` | 19.58 | 10.08 | 15.00 | 199.98 | 39,993.35 | 0.06 | 4.13 | 17.70 | 168,469.60 | 13.57 | 661.73 | 525303.69 | 0.54 | Severely Right-Skewed (Heavy-Tailed) |
| `net_quantity` | 10.70 | 3.00 | 1.00 | 63.79 | 4,069.08 | 0.00 | 1.00 | 11.00 | 19,152.00 | 10.00 | 107.72 | 19831.65 | 1.01 | Severely Right-Skewed (Heavy-Tailed) |
| `net_line_total` | 18.85 | 9.95 | 15.00 | 61.16 | 3,741.07 | 0.00 | 3.90 | 17.70 | 8,925.00 | 13.80 | 30.52 | 1873.34 | 0.47 | Severely Right-Skewed (Heavy-Tailed) |

## 3. Categorical Cardinality & Modal Dominance

| Feature | Non-Null | Missing (%) | Unique | Mode | Mode Share (%) | Top-5 Share (%) |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: |
| `country` | 1,003,340 | 0.00% | 43 | `United Kingdom` | 92.05% | 97.12% |
| `stock_code` | 1,003,340 | 0.00% | 4,724 | `85123A` | 0.56% | 1.98% |
| `description` | 1,003,340 | 0.00% | 5,325 | `WHITE HANGING HEART T-LIGHT HOLDER` | 0.56% | 1.84% |
| `invoice_no` | 1,003,340 | 0.00% | 39,516 | `573585` | 0.11% | 0.40% |
| `customer_id` | 776,579 | 22.60% | 5,852 | `17841` | 1.60% | 5.32% |

## 4. Transaction Frequency Summary

| Frequency Dimension | Metric | Value |
| :--- | :--- | ---: |
| Temporal Cadence | Mean / Median Invoices per Active Day | 65.42 / 62.00 |
| Temporal Cadence | Peak Trading Month | `2011-11` (2,751 invoices) |
| Customer Retention | Repeat Buyers vs. One-Time Buyers | 72.35% (4,234) vs. 27.65% (1,618) |
| Customer Frequency | Mean / Median Orders per Customer | 6.25 / 3.00 |
| Inter-Purchase Time | Mean / Median Days Between Orders (Repeat) | 103.4 / 72.9 days |
| Basket Depth | Mean / Median Line Items per Invoice | 25.39 / 15.00 |

## 5. Documented Statistical Observations

- 1. Extreme Right-Skewness Across All Numerical Features: Every numerical feature exceeds the |skewness| >= 1.0 threshold — gross quantity (skew=453.21, kurtosis=267324.73), unit_price (skew=41.09), and net_line_total (skew=30.52). Applying log1p() reduces quantity skewness from 453.21 to 1.05 and unit_price skewness from 41.09 to 0.72, confirming that log-transformation is mandatory before distance-based clustering (K-Means) or parametric regression.
- 2. Impact of Order-to-Cancellation Reconciliation on Tail Stability: Gross quantity exhibits extreme kurtosis (267,324.73, max=80,995) driven by bulk orders later cancelled (such as 80,995 units). On reconciled net_quantity, kurtosis drops to 19,831.65 (max=19,152), preventing cancelled mega-orders from distorting demand and CLV models.
- 3. Multi-Granularity Basket & Pricing Structure: While median line-item quantity is 4 unit (IQR=11, mode=1 at 27.4% of rows), the average invoice contains 25.4 line items (median=15) and 271.7 net units (median=148). Unweighted line-item unit price averages £3.34 (median £2.10), whereas volume-weighted ASP is £1.76, confirming higher unit volumes concentrate in lower-priced items.
- 4. Geographic & SKU Pareto Concentration: United Kingdom accounts for 92.05% of transactions (85.39% of net revenue) across 43 countries. Across 4,724 unique SKUs, the top 20% generate 77.70% of net revenue, led by 'REGENCY CAKESTAND 3 TIER' (£314,132.62).
- 5. Customer Retention & Temporal Cadence: Among 5,852 identified customers (77.40% of clean rows), 72.35% (4,234) are repeat buyers placing a mean of 6.25 orders (median=3) with a median inter-purchase interval of 72.9 days. Trading averages 65.4 invoices/day across 604 active days, peaking in 2011-11 (2,751 invoices), with zero Saturday dispatch activity.

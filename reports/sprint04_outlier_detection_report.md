# Sprint 04 (Part 01) — Statistical Outlier Detection & Feature Investigation Report

- **Generated (UTC):** `2026-12-15T09:19:57.689632+00:00`
- **Active Merchandise/Service Lines Evaluated:** `996,662`
- **Extreme Line-Item Revenue Fence (`Q3 + 3.0 × IQR`):** `£58.41`

## 1. Numerical Feature Selection & Granularity Scope

| Feature Key | Feature Label | Granularity | Status | Analytical Rationale |
| :--- | :--- | :--- | :--- | :--- |
| `line_net_quantity` | Line Net Quantity (Units) | Transaction Line | **Included** | Core unit demand volume per SKU line; detects wholesale bulk quantities vs. erroneous entries. |
| `unit_price` | Unit Price (£) | Transaction Line | **Included** | Realized unit selling price (£); detects luxury/furniture catalog items vs. fee/pricing anomalies. |
| `line_net_revenue` | Line Net Revenue (£) | Transaction Line | **Included** | Extended line revenue (net_quantity × unit_price); drives SKU-level revenue skew. |
| `invoice_net_revenue` | Invoice Net Revenue (£) | Order / Invoice | **Included** | Basket-level order value (£); separates B2B restock orders from retail orders. |
| `customer_lifetime_spend` | Customer Lifetime Spend (£) | Customer Account | **Included** | Cumulative net spend (£) per identified CustomerID; identifies VIP key accounts. |
| `customer_purchase_frequency` | Customer Purchase Frequency (Orders) | Customer Account | **Included** | Total distinct active invoices per CustomerID; identifies high-cadence B2B buyers. |
| `customer_total_units` | Customer Total Purchase Quantity (Units) | Customer Account | **Included** | Cumulative net units purchased per CustomerID; flags bulk volume buyers. |
| `invoice_no / customer_id` | Entity Identifiers | Identifier | **Excluded** | Nominal surrogate keys; magnitude carries no quantitative scale. |
| `cancelled_qty` | Cancelled Quantity | Sparse Auxiliary | **Excluded** | Zero-inflated (>98% zeros) return counter; analyzed separately in return rate diagnostics. |
| `year / month / day / hour` | Calendar Components | Temporal Discrete | **Excluded** | Bounded cyclical calendar integers; evaluated via seasonality profiling. |

## 2. Core Statistical Metrics (Min, Max, Mean, Median, SD, Variance, Q1–Q3 & IQR)

| Numerical Feature | Count | Min | Max | Mean | Median (Q2) | SD | Variance | Q1 | Q3 | IQR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Line Net Quantity (Units) | 996,662 | 1.00 | 19,152.00 | 10.77 | 4.00 | 64.00 | 4,095.57 | 1.00 | 11.00 | 10.00 |
| Unit Price (£) | 996,662 | 0.03 | 1,157.15 | 3.33 | 2.10 | 4.58 | 20.98 | 1.25 | 4.13 | 2.88 |
| Line Net Revenue (£) | 996,662 | 0.06 | 8,925.00 | 18.98 | 10.00 | 61.35 | 3,763.74 | 4.13 | 17.70 | 13.57 |
| Invoice Net Revenue (£) | 39,225 | 0.19 | 52,940.94 | 482.17 | 295.20 | 1,091.85 | 1,192,138.13 | 148.50 | 477.68 | 329.18 |
| Customer Lifetime Spend (£) | 5,839 | 2.90 | 578,408.64 | 2,798.07 | 844.86 | 13,821.77 | 191,041,324.29 | 334.81 | 2,180.02 | 1,845.21 |
| Customer Purchase Frequency (Orders) | 5,839 | 1.00 | 370.00 | 6.22 | 3.00 | 12.63 | 159.42 | 1.00 | 7.00 | 6.00 |
| Customer Total Purchase Quantity (Units) | 5,839 | 1.00 | 364,956.00 | 1,720.92 | 478.00 | 8,558.01 | 73,239,544.60 | 187.00 | 1,336.00 | 1,149.00 |

## 3. Outlier Detection Method Comparison (Tukey IQR vs. Z-Score vs. Modified MAD Z-Score)

| Numerical Feature | IQR Upper Fence | IQR Outliers (Count / %) | Extreme 3×IQR (Count / %) | Z-Score Threshold | Z-Score Outliers (Count / %) | Mod MAD Z Outliers (Count / %) | Raw Skew |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Line Net Quantity (Units) | 26.00 | 52,514 (5.27%) | 37,299 (3.74%) | 202.76 | 3,821 (0.38%) | 117,058 (11.75%) | 107.39 |
| Unit Price (£) | 8.45 | 73,862 (7.41%) | 19,931 (2.00%) | 17.07 | 7,115 (0.71%) | 58,178 (5.84%) | 40.35 |
| Line Net Revenue (£) | 38.05 | 80,217 (8.05%) | 50,808 (5.10%) | 203.02 | 8,175 (0.82%) | 66,602 (6.68%) | 30.44 |
| Invoice Net Revenue (£) | 971.45 | 3,450 (8.80%) | 1,845 (4.70%) | 3,757.72 | 456 (1.16%) | 2,831 (7.22%) | 18.45 |
| Customer Lifetime Spend (£) | 4,947.83 | 617 (10.57%) | 367 (6.29%) | 44,263.38 | 35 (0.60%) | 783 (13.41%) | 26.87 |
| Customer Purchase Frequency (Orders) | 16.00 | 421 (7.21%) | 203 (3.48%) | 44.10 | 62 (1.06%) | 556 (9.52%) | 12.00 |
| Customer Total Purchase Quantity (Units) | 3,059.50 | 601 (10.29%) | 338 (5.79%) | 27,394.96 | 34 (0.58%) | 800 (13.70%) | 23.32 |

## 4. Before vs. After Outlier Treatment Comparison

| Numerical Feature | Treatment Method | Mean | Median | SD | Skewness | Kurtosis | Z Outliers % | Retained Volume % |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Line Net Quantity (Units) | 1. Raw (Untreated) | 10.774 | 4.000 | 63.997 | 107.39 | 19706.59 | 0.38% | 100.00% |
| Line Net Quantity (Units) | 2. P99 Upper Winsorization (1% Cap) | 8.867 | 4.000 | 15.385 | 4.06 | 19.03 | 2.32% | 82.30% |
| Line Net Quantity (Units) | 3. Tukey Upper Fence Cap (Q3 + 1.5×IQR) | 6.927 | 4.000 | 7.570 | 1.43 | 0.91 | 0.00% | 64.29% |
| Line Net Quantity (Units) | 4. Log1p Transformation [log(1 + x)] | 1.719 | 1.609 | 0.993 | 1.04 | 1.20 | 0.95% | 100.00% |
| Unit Price (£) | 1. Raw (Untreated) | 3.326 | 2.100 | 4.580 | 40.35 | 6428.44 | 0.71% | 100.00% |
| Unit Price (£) | 2. P99 Upper Winsorization (1% Cap) | 3.229 | 2.100 | 3.143 | 2.11 | 4.99 | 3.00% | 97.11% |
| Unit Price (£) | 3. Tukey Upper Fence Cap (Q3 + 1.5×IQR) | 2.977 | 2.100 | 2.384 | 1.11 | 0.16 | 0.00% | 89.53% |
| Unit Price (£) | 4. Log1p Transformation [log(1 + x)] | 1.243 | 1.131 | 0.616 | 0.72 | 0.47 | 0.50% | 100.00% |
| Line Net Revenue (£) | 1. Raw (Untreated) | 18.977 | 10.000 | 61.349 | 30.44 | 1862.98 | 0.82% | 100.00% |
| Line Net Revenue (£) | 2. P99 Upper Winsorization (1% Cap) | 16.663 | 10.000 | 25.789 | 4.18 | 20.34 | 2.53% | 87.81% |
| Line Net Revenue (£) | 3. Tukey Upper Fence Cap (Q3 + 1.5×IQR) | 12.790 | 10.000 | 10.871 | 1.06 | 0.19 | 0.00% | 67.40% |
| Line Net Revenue (£) | 4. Log1p Transformation [log(1 + x)] | 2.347 | 2.398 | 0.996 | 0.53 | 0.87 | 0.78% | 100.00% |
| Invoice Net Revenue (£) | 1. Raw (Untreated) | 482.172 | 295.200 | 1,091.851 | 18.45 | 608.17 | 1.16% | 100.00% |
| Invoice Net Revenue (£) | 2. P99 Upper Winsorization (1% Cap) | 442.679 | 295.200 | 589.000 | 3.81 | 17.48 | 2.50% | 91.81% |
| Invoice Net Revenue (£) | 3. Tukey Upper Fence Cap (Q3 + 1.5×IQR) | 356.810 | 295.200 | 277.543 | 0.98 | 0.01 | 0.00% | 74.00% |
| Invoice Net Revenue (£) | 4. Log1p Transformation [log(1 + x)] | 5.526 | 5.691 | 1.196 | -0.78 | 2.24 | 1.67% | 100.00% |
| Customer Lifetime Spend (£) | 1. Raw (Untreated) | 2,798.070 | 844.860 | 13,821.770 | 26.87 | 943.01 | 0.60% | 100.00% |
| Customer Lifetime Spend (£) | 2. P99 Upper Winsorization (1% Cap) | 2,195.477 | 844.860 | 3,949.164 | 3.98 | 18.53 | 2.48% | 78.46% |
| Customer Lifetime Spend (£) | 3. Tukey Upper Fence Cap (Q3 + 1.5×IQR) | 1,526.933 | 844.860 | 1,582.657 | 1.17 | 0.00 | 0.00% | 54.57% |
| Customer Lifetime Spend (£) | 4. Log1p Transformation [log(1 + x)] | 6.787 | 6.740 | 1.377 | 0.24 | 0.44 | 0.60% | 100.00% |
| Customer Purchase Frequency (Orders) | 1. Raw (Untreated) | 6.217 | 3.000 | 12.626 | 12.00 | 239.03 | 1.06% | 100.00% |
| Customer Purchase Frequency (Orders) | 2. P99 Upper Winsorization (1% Cap) | 5.732 | 3.000 | 7.549 | 3.02 | 10.71 | 2.72% | 92.19% |
| Customer Purchase Frequency (Orders) | 3. Tukey Upper Fence Cap (Q3 + 1.5×IQR) | 4.868 | 3.000 | 4.600 | 1.30 | 0.53 | 0.00% | 78.30% |
| Customer Purchase Frequency (Orders) | 4. Log1p Transformation [log(1 + x)] | 1.544 | 1.386 | 0.806 | 1.01 | 0.98 | 0.89% | 100.00% |
| Customer Total Purchase Quantity (Units) | 1. Raw (Untreated) | 1,720.925 | 478.000 | 8,558.011 | 23.32 | 748.18 | 0.58% | 100.00% |
| Customer Total Purchase Quantity (Units) | 2. P99 Upper Winsorization (1% Cap) | 1,299.533 | 478.000 | 2,369.229 | 4.01 | 18.88 | 2.60% | 75.51% |
| Customer Total Purchase Quantity (Units) | 3. Tukey Upper Fence Cap (Q3 + 1.5×IQR) | 912.663 | 478.000 | 978.802 | 1.20 | 0.09 | 0.00% | 53.03% |
| Customer Total Purchase Quantity (Units) | 4. Log1p Transformation [log(1 + x)] | 6.196 | 6.172 | 1.478 | 0.02 | 0.64 | 0.89% | 100.00% |

## 5. Business Events vs. Non-Merchandise / Operational Anomalies

| Classification Category | Event vs. Error | Extreme Lines | Share of Extreme Lines | Net Revenue (£) | Share of Total Revenue | Preprocessing Decision |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| Genuine B2B Wholesale Bulk Transactions | **Genuine Business Event** | 50,458 | 99.31% | £7,834,295.59 | 41.42% | Retain; stabilize scale with log1p / separate B2B segment flag (do NOT delete). |
| Genuine High-Ticket Physical Catalog Items | **Genuine Business Event** | 350 | 0.69% | £55,384.33 | 0.29% | Retain; valid premium giftware/furniture tier. |
| Non-Merchandise Fees, Postage & Manual Overrides | **Operational / Non-SKU Anomaly** | 0 | 0.00% | £0.00 | 0.00% | Exclude from SKU-level demand & price elasticity feature matrices. |

## 6. Key Analytical Conclusions for Sprint 04 Part 02 (Outlier Treatment)

- **Do NOT Delete Extreme Wholesale Observations:** 99.3%+ of extreme transaction revenues represent genuine B2B wholesale bulk restocking (£7.83M+); deleting them would destroy revenue forecasting accuracy.
- **Prefer `log1p` Transformation Over Hard Trimming:** `log(1 + x)` preserves 100% of true business volume while reducing skewness by >95%, whereas hard IQR capping truncates ~22–35% of genuine wholesale revenue.
- **Dual-Track Modeling Strategy:** Use `log1p` features for linear/distance/neural models, and retain raw scale + binary `is_b2b_bulk_outlier` indicator flags for tree-based ensembles (LightGBM / XGBoost / Random Forest).

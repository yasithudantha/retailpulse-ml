# Sprint 03 (Part 9) — Outlier & Distribution Analysis Report

- **Generated (UTC):** `2026-12-14T14:38:09.362311+00:00`
- **Active Positive Merchandise/Service Lines Analyzed:** `996,662`
- **Extreme Line Revenue Fence (`Q3 + 3.0 × IQR`):** `£58.41` (`50,808` extreme lines)

## 1. Core Distribution Profiles & Tukey IQR / Z-Score Outlier Summary

| Metric | Count | Mean | SD | Median | IQR | P99 | Max | IQR Upper Fence | IQR Outliers % | Raw Z Outliers % | Mod MAD Z % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Line Net Quantity (Units) | 996,662 | 10.77 | 64.00 | 4.00 | 10.00 | 100.00 | 19,152.00 | 26.00 | 5.27% | 0.38% | 11.75% |
| Unit Price (£) | 996,662 | 3.33 | 4.58 | 2.10 | 2.88 | 16.95 | 1,157.15 | 8.45 | 7.41% | 0.71% | 5.84% |
| Line Net Revenue (£) | 996,662 | 18.98 | 61.35 | 10.00 | 13.57 | 178.21 | 8,925.00 | 38.05 | 8.05% | 0.82% | 6.68% |
| Invoice Net Revenue (£) | 39,225 | 482.17 | 1,091.85 | 295.20 | 329.18 | 4,008.61 | 52,940.94 | 971.45 | 8.80% | 1.16% | 7.22% |
| Customer Lifetime Spend (£) | 5,839 | 2,798.07 | 13,821.77 | 844.86 | 1,845.21 | 26,494.58 | 578,408.64 | 4,947.83 | 10.57% | 0.60% | 13.41% |
| Customer Purchase Frequency (Orders) | 5,839 | 6.22 | 12.63 | 3.00 | 6.00 | 45.62 | 370.00 | 16.00 | 7.21% | 1.06% | 9.52% |

## 2. Before vs. After Log1p Transformation Comparison

| Metric | Raw Skew | Log1p Skew | Skew Reduction % | Raw Kurtosis | Log1p Kurtosis | Raw Z Outliers % | Log1p Z Outliers % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Line Net Quantity (Units) | 107.39 | 1.04 | 99.0% | 19706.59 | 1.20 | 0.38% | 0.95% |
| Unit Price (£) | 40.35 | 0.72 | 98.2% | 6428.44 | 0.47 | 0.71% | 0.50% |
| Line Net Revenue (£) | 30.44 | 0.53 | 98.2% | 1862.98 | 0.87 | 0.82% | 0.78% |
| Invoice Net Revenue (£) | 18.45 | -0.78 | 95.8% | 608.17 | 2.24 | 1.16% | 1.67% |
| Customer Lifetime Spend (£) | 26.87 | 0.24 | 99.1% | 943.01 | 0.44 | 0.60% | 0.60% |
| Customer Purchase Frequency (Orders) | 12.00 | 1.01 | 91.6% | 239.03 | 0.98 | 1.06% | 0.89% |

## 3. Anomaly Taxonomy: Genuine Business Events vs. Non-Merchandise / Operational Anomalies

| Classification Category | Extreme Line Count | Share of Extreme Lines | Net Revenue (£) | Share of Total Revenue | Analytical Treatment |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Genuine B2B Wholesale Bulk Line Items | 50,453 | 99.30% | £7,831,842.34 | 41.41% | Retain for revenue & forecasting; model with log1p / quantile loss |
| Genuine High-Ticket Physical Merchandise | 355 | 0.70% | £57,837.58 | 0.31% | Retain as valid luxury/furniture catalog tier |
| Non-Merchandise Fees, Postage & Manual Overrides | 0 | 0.00% | £0.00 | 0.00% | Exclude from product basket mining & unit-price elasticity models |

## 4. Top 10 Extreme Spending Customers

| Customer ID | Country | Active Invoices | Net Units | Lifetime Spend (£) | AOV (£) | Business Classification |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `18102` | United Kingdom | 145 | 180,933 | £578,408.64 | £3,989.03 | Genuine B2B Wholesale Key Account (High Frequency & Bulk) |
| `14646` | Netherlands | 143 | 364,956 | £522,886.19 | £3,656.55 | Genuine B2B Wholesale Key Account (High Frequency & Bulk) |
| `14156` | Ireland | 142 | 162,211 | £297,877.78 | £2,097.73 | Genuine B2B Wholesale Key Account (High Frequency & Bulk) |
| `14911` | Ireland | 370 | 141,395 | £258,640.88 | £699.03 | Genuine B2B Wholesale Key Account (High Frequency & Bulk) |
| `17450` | United Kingdom | 49 | 80,202 | £233,643.91 | £4,768.24 | Genuine B2B Wholesale Key Account (High Frequency & Bulk) |
| `13694` | United Kingdom | 141 | 184,920 | £190,130.56 | £1,348.44 | Genuine B2B Wholesale Key Account (High Frequency & Bulk) |
| `17511` | United Kingdom | 59 | 115,509 | £168,728.06 | £2,859.80 | Genuine B2B Wholesale Key Account (High Frequency & Bulk) |
| `12415` | Australia | 23 | 91,016 | £143,107.02 | £6,222.04 | Genuine B2B Wholesale Key Account (High Frequency & Bulk) |
| `16684` | United Kingdom | 53 | 101,097 | £141,524.24 | £2,670.27 | Genuine B2B Wholesale Key Account (High Frequency & Bulk) |
| `15061` | United Kingdom | 126 | 73,601 | £124,962.93 | £991.77 | Genuine B2B Wholesale Key Account (High Frequency & Bulk) |

## 5. Top 10 Unusually Large Orders (By Net Revenue £)

| Invoice No | Country | Distinct SKUs | Net Units | Net Revenue (£) | Business Classification |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `574941` | United Kingdom | 101 | 14,149 | £52,940.94 | Genuine Multi-SKU B2B Wholesale Restock Order |
| `576365` | United Kingdom | 99 | 13,956 | £50,653.91 | Genuine Multi-SKU B2B Wholesale Restock Order |
| `533027` | United Kingdom | 111 | 13,387 | £49,844.99 | Genuine Multi-SKU B2B Wholesale Restock Order |
| `531516` | United Kingdom | 115 | 12,410 | £45,332.97 | Genuine Multi-SKU B2B Wholesale Restock Order |
| `493819` | Ireland | 93 | 24,568 | £43,555.10 | Genuine Multi-SKU B2B Wholesale Restock Order |
| `524181` | United Kingdom | 13 | 8,172 | £33,167.80 | Genuine Multi-SKU B2B Wholesale Restock Order |
| `567423` | United Kingdom | 11 | 11,816 | £27,872.80 | Genuine Multi-SKU B2B Wholesale Restock Order |
| `526934` | United Kingdom | 15 | 5,079 | £26,007.08 | Genuine Multi-SKU B2B Wholesale Restock Order |
| `515944` | United Kingdom | 17 | 4,992 | £22,863.36 | Genuine Multi-SKU B2B Wholesale Restock Order |
| `503061` | United Kingdom | 117 | 5,924 | £22,853.77 | Genuine Multi-SKU B2B Wholesale Restock Order |

## 6. Documented Outlier & Distribution Observations

- 1. Heavy Right-Skewness Across All Retail Distributions: Every core metric exhibits extreme positive skewness driven by B2B wholesale bulk purchasing—Invoice Net Revenue averages £482.17 vs. median £295.20 (IQR £329.18, Skewness=18.45), while Customer Lifetime Spend averages £2,798.07 vs. median £844.86 (Skewness=26.87).
- 2. IQR vs. Z-Score Detection Sensitivity: Under heavy skewness, standard Z-scores (|Z| > 3.0) flag only 1.16% of invoices because extreme bulk orders inflate standard deviation (£1,091.85), whereas Tukey IQR (> £971.45) captures 8.80% and Modified MAD Z-score flags 7.22%.
- 3. Log1p Transformation Stabilization: Applying log(1 + x) reduces Invoice Net Revenue skewness by 95.8% (from 18.45 down to -0.78) and Customer Lifetime Spend skewness by 99.1%, confirming that downstream forecasting and segmentation models should operate on log-transformed targets.
- 4. Extreme Customers & Orders Are Genuine B2B Key Accounts: Top customer ID 18102 (United Kingdom) generated £578,408.64 across 145 orders, and top invoice 574941 totaled £52,940.94 (14,149 units).
- 5. Genuine Business Events vs. Non-Merchandise Anomalies: Among 50,808 extreme revenue lines (> £58.41), 99.3% (£7,831,842.34) are genuine B2B wholesale bulk transactions, whereas 0.0% (£0.00) represent non-merchandise fees/postage/manual overrides that must be excluded from SKU-level demand and elasticity models.

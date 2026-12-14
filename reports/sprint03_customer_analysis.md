# Sprint 03 (Part 2) — Customer Behaviour, Frequency & RFM Segmentation Report

- **Generated (UTC):** `2026-12-14T08:47:05.216865+00:00`
- **RFM Reference Snapshot Date:** `2011-12-10 12:50:00`

## 1. Customer Purchasing Behaviour & Frequency KPIs

| Metric | Value |
| :--- | ---: |
| Total Unique Identified Customers (All / Active Net Orders / Cancelled-Only) | 5,852 / 5,839 / 13 |
| Repeat Buyers vs. One-Time Buyers | 72.36% (4,225) / 27.64% (1,614) |
| Repeat Buyer Share of Net Revenue | 96.64% |
| Mean / Median Invoices per Active Customer | 6.22 / 3.00 |
| Mean / Median Unique Products per Customer | 82.34 / 45.00 |
| Mean / Median Total Units per Customer | 1,720.92 / 478.00 |
| Mean / Median Total Spend per Customer | £2,798.07 / £844.86 |
| Mean / Median Average Order Value (AOV) | £358.12 / £273.23 |
| Mean / Median Consecutive Inter-Purchase Gap | 103.9 / 57.5 days |
| Regular Buyers (`>=3` orders, `CV <= 0.50`) / Long-Gap Buyers (`>180d`) | 571 (9.78%) / 1,728 (29.59%) |

## 2. Frequency–Monetary Statistical Relationship

| Statistic | Value |
| :--- | ---: |
| Spearman Rank Correlation (`Frequency` vs. `Monetary`) | 0.8586 (p = 0.00e+00) |
| Pearson Linear Correlation (Raw) | 0.6234 (p = 0.00e+00) |
| Log10–Log10 Pearson Correlation & $R^2$ | r = 0.8548 ($R^2$ = 0.7306) |
| Log–Log Revenue Elasticity Slope ($\beta$) | 1.1520 |

## 3. Preliminary RFM Customer Segmentation Profile

| RFM Segment | Customers | Share (%) | Total Net Revenue | Rev Share (%) | Median Recency (d) | Median Orders | Median Spend | Mean AOV |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **High-Value Champions** | 1,278 | 21.89% | £11,298,481.05 | 69.15% | 16.9 | 11 | £3,851.70 | £437.56 |
| **Regular Loyalists** | 1,401 | 23.99% | £2,540,540.11 | 15.55% | 65.9 | 4 | £1,066.57 | £322.29 |
| **Occasional / Promising** | 445 | 7.62% | £240,827.90 | 1.47% | 26.9 | 1 | £364.22 | £359.28 |
| **At-Risk / Long-Gap** | 1,065 | 18.24% | £1,742,863.00 | 10.67% | 380.1 | 3 | £944.82 | £467.40 |
| **Inactive / Hibernating** | 1,650 | 28.26% | £515,217.52 | 3.15% | 396.0 | 1 | £245.31 | £256.16 |

## 4. Documented Customer Analysis Observations

- 1. Customer Base & Cancellation-Adjusted Activity: Out of 5,852 unique identified customers, 5,839 completed net-positive orders while 13 had 100% of their orders cancelled. Active customers average 6.22 orders (median=3), 82.3 distinct SKUs, and £358.12 AOV (median AOV=£273.23).
- 2. Repeat Retention & Inter-Purchase Cadence: 72.36% (4,225) are repeat buyers generating 96.64% of customer net revenue, whereas 27.64% (1,614) placed only one order. Among repeat buyers, the median consecutive gap between orders is 57.5 days (mean=103.9 days); 571 buyers exhibit highly regular cadences (CV <= 0.50), while 1,728 experienced gaps > 180 days.
- 3. Strong Super-Linear Frequency-Monetary Scaling: Customer spend is heavily right-skewed (mean=£2,798.07 vs. median=£844.86, IQR=£1,845.21, skewness=26.87). Order frequency strongly drives total revenue (Spearman rho=0.8586, log-log R²=0.7306), with a log-log elasticity slope of 1.15 (> 1.0), proving frequent buyers also expand basket size.
- 4. RFM Segment Revenue Concentration & Churn Risk: 'High-Value Champions' represent 21.89% of active customers (1,278) yet generate 69.15% (£11,298,481.05) of customer revenue (median spend £3,851.70). Conversely, 'At-Risk / Long-Gap' account for 18.24% (1,065) holding £1,742,863.00 in historical spend with a median recency of 380 days—making them the top priority target for win-back campaigns.

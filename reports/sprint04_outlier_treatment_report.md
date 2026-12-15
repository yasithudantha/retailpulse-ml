# Sprint 04 (Part 02) — Outlier Treatment Strategy & Empirical Comparison Report

- **Generated (UTC):** `2026-12-15T09:35:29.117940+00:00`
- **Core Policy:** **Zero destructive deletion** of genuine B2B wholesale bulk transactions or negative/cancelled return records. Original raw values are preserved side-by-side with `log1p`, two-sided Winsorized `[P01, P99]`, and IQR-capped representations.

## 1. Record Separation & Routing Taxonomy (Genuine Business Events vs. Operational Anomalies)

| Record Segment | Row Count | Share % | Net Revenue (£) | Selected Preprocessing Action |
| :--- | ---: | ---: | ---: | :--- |
| **Standard Retail Merchandise Lines** | 916,795 | 91.37% | £10,310,953.78 | Retain intact; standard B2C/small-trade baseline. |
| **Genuine B2B Wholesale Bulk Lines** | 72,583 | 7.23% | £8,488,180.03 | Retain 100%; preserve raw + flag + apply log1p / P99 cap for continuous models. |
| **Returns & Cancelled Merchandise Lines** | 15,682 | 1.56% | £316,961.44 | Retain 100%; never drop negative/cancelled quantities—model return propensity separately. |
| **Non-Merchandise Service / Fee Lines** | 0 | 0.00% | £0.00 | Retain for invoice totals; exclude from SKU-level demand & price elasticity matrices. |
| **Zero-Net-Quantity / Fully Reversed Lines** | 0 | 0.00% | £0.00 | Retain for audit trail; filter via net_quantity_raw > 0 for active demand training. |

## 2. Effect of Outliers on Arithmetic Mean vs. Robust Median

| Numerical Feature | Raw Mean | Raw Median | Mean Inflation % | P99 Winsorized Mean | Mean Reduction % | IQR Capped Mean |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Line Net Quantity (Units) | 10.77 | 4.00 | +169.3% | 8.87 | -17.7% | 6.93 |
| Unit Price (£) | 3.33 | 2.10 | +58.4% | 3.23 | -2.9% | 2.98 |
| Line Net Revenue (£) | 18.98 | 10.00 | +89.8% | 16.66 | -12.2% | 12.79 |
| Invoice Net Revenue (£) | 482.17 | 295.20 | +63.3% | 442.70 | -8.2% | 356.81 |
| Customer Lifetime Spend (£) | 2,798.07 | 844.86 | +231.2% | 2,195.65 | -21.5% | 1,526.93 |
| Customer Purchase Frequency (Orders) | 6.22 | 3.00 | +107.2% | 5.73 | -7.8% | 4.87 |
| Customer Total Purchase Quantity (Units) | 1,720.92 | 478.00 | +260.0% | 1,299.59 | -24.5% | 912.66 |

## 3. Outlier Removal vs. IQR Capping vs. Percentile Capping vs. Winsorization vs. Log1p

| Numerical Feature | Treatment Strategy | Rows Retained % | Volume Retained % | Mean | Median | Skewness | Kurtosis |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Line Net Quantity (Units) | 1. Raw (Untreated) | 100.00% | 100.00% | 10.77 | 4.00 | 107.39 | 19706.59 |
| Line Net Quantity (Units) | 2. Removal: Drop IQR Outliers (> Q3+1.5×IQR) | 94.73% | 51.58% | 5.87 | 3.00 | 1.61 | 1.95 |
| Line Net Quantity (Units) | 3. Removal: Drop Top 1% (> P99) | 99.02% | 73.20% | 7.96 | 3.00 | 4.03 | 21.30 |
| Line Net Quantity (Units) | 4. IQR Capping (Q3 + 1.5×IQR) | 100.00% | 64.29% | 6.93 | 4.00 | 1.43 | 0.91 |
| Line Net Quantity (Units) | 5. Percentile Capping (P95) | 100.00% | 66.24% | 7.14 | 4.00 | 1.60 | 1.58 |
| Line Net Quantity (Units) | 6. Percentile Capping (P99) | 100.00% | 82.30% | 8.87 | 4.00 | 4.06 | 19.03 |
| Line Net Quantity (Units) | 7. Winsorization [P01, P99] | 100.00% | 82.30% | 8.87 | 4.00 | 4.06 | 19.03 |
| Line Net Quantity (Units) | 8. Log1p Transformation [log(1 + x)] | 100.00% | 100.00% | 1.72 | 1.61 | 1.04 | 1.20 |
| Unit Price (£) | 1. Raw (Untreated) | 100.00% | 100.00% | 3.33 | 2.10 | 40.35 | 6428.44 |
| Unit Price (£) | 2. Removal: Drop IQR Outliers (> Q3+1.5×IQR) | 92.59% | 70.70% | 2.54 | 1.95 | 1.18 | 0.83 |
| Unit Price (£) | 3. Removal: Drop Top 1% (> P99) | 99.15% | 92.80% | 3.11 | 2.10 | 1.95 | 4.26 |
| Unit Price (£) | 4. IQR Capping (Q3 + 1.5×IQR) | 100.00% | 89.53% | 2.98 | 2.10 | 1.11 | 0.16 |
| Unit Price (£) | 5. Percentile Capping (P95) | 100.00% | 92.09% | 3.06 | 2.10 | 1.33 | 0.90 |
| Unit Price (£) | 6. Percentile Capping (P99) | 100.00% | 97.11% | 3.23 | 2.10 | 2.11 | 4.99 |
| Unit Price (£) | 7. Winsorization [P01, P99] | 100.00% | 97.13% | 3.23 | 2.10 | 2.11 | 4.99 |
| Unit Price (£) | 8. Log1p Transformation [log(1 + x)] | 100.00% | 100.00% | 1.24 | 1.13 | 0.72 | 0.47 |
| Line Net Revenue (£) | 1. Raw (Untreated) | 100.00% | 100.00% | 18.98 | 10.00 | 30.44 | 1862.98 |
| Line Net Revenue (£) | 2. Removal: Drop IQR Outliers (> Q3+1.5×IQR) | 91.95% | 51.26% | 10.58 | 8.50 | 0.94 | 0.35 |
| Line Net Revenue (£) | 3. Removal: Drop Top 1% (> P99) | 99.00% | 78.42% | 15.03 | 9.95 | 3.89 | 19.80 |
| Line Net Revenue (£) | 4. IQR Capping (Q3 + 1.5×IQR) | 100.00% | 67.40% | 12.79 | 10.00 | 1.06 | 0.19 |
| Line Net Revenue (£) | 5. Percentile Capping (P95) | 100.00% | 74.24% | 14.09 | 10.00 | 1.84 | 3.02 |
| Line Net Revenue (£) | 6. Percentile Capping (P99) | 100.00% | 87.81% | 16.66 | 10.00 | 4.18 | 20.34 |
| Line Net Revenue (£) | 7. Winsorization [P01, P99] | 100.00% | 87.82% | 16.66 | 10.00 | 4.18 | 20.34 |
| Line Net Revenue (£) | 8. Log1p Transformation [log(1 + x)] | 100.00% | 100.00% | 2.35 | 2.40 | 0.53 | 0.87 |
| Invoice Net Revenue (£) | 1. Raw (Untreated) | 100.00% | 100.00% | 482.17 | 295.20 | 18.45 | 608.17 |
| Invoice Net Revenue (£) | 2. Removal: Drop IQR Outliers (> Q3+1.5×IQR) | 91.20% | 56.28% | 297.54 | 267.13 | 0.93 | 0.50 |
| Invoice Net Revenue (£) | 3. Removal: Drop Top 1% (> P99) | 99.00% | 83.48% | 406.59 | 293.00 | 3.40 | 15.56 |
| Invoice Net Revenue (£) | 4. IQR Capping (Q3 + 1.5×IQR) | 100.00% | 74.00% | 356.81 | 295.20 | 0.98 | 0.01 |
| Invoice Net Revenue (£) | 5. Percentile Capping (P95) | 100.00% | 80.03% | 385.86 | 295.20 | 1.60 | 2.00 |
| Invoice Net Revenue (£) | 6. Percentile Capping (P99) | 100.00% | 91.81% | 442.68 | 295.20 | 3.81 | 17.48 |
| Invoice Net Revenue (£) | 7. Winsorization [P01, P99] | 100.00% | 91.81% | 442.70 | 295.20 | 3.81 | 17.48 |
| Invoice Net Revenue (£) | 8. Log1p Transformation [log(1 + x)] | 100.00% | 100.00% | 5.53 | 5.69 | -0.78 | 2.24 |
| Customer Lifetime Spend (£) | 1. Raw (Untreated) | 100.00% | 100.00% | 2,798.07 | 844.86 | 26.87 | 943.01 |
| Customer Lifetime Spend (£) | 2. Removal: Drop IQR Outliers (> Q3+1.5×IQR) | 89.43% | 35.89% | 1,122.74 | 706.78 | 1.45 | 1.40 |
| Customer Lifetime Spend (£) | 3. Removal: Drop Top 1% (> P99) | 98.99% | 68.90% | 1,947.44 | 832.77 | 3.61 | 16.61 |
| Customer Lifetime Spend (£) | 4. IQR Capping (Q3 + 1.5×IQR) | 100.00% | 54.57% | 1,526.93 | 844.86 | 1.17 | 0.00 |
| Customer Lifetime Spend (£) | 5. Percentile Capping (P95) | 100.00% | 64.98% | 1,818.30 | 844.86 | 1.93 | 2.87 |
| Customer Lifetime Spend (£) | 6. Percentile Capping (P99) | 100.00% | 78.46% | 2,195.48 | 844.86 | 3.98 | 18.53 |
| Customer Lifetime Spend (£) | 7. Winsorization [P01, P99] | 100.00% | 78.47% | 2,195.65 | 844.86 | 3.98 | 18.53 |
| Customer Lifetime Spend (£) | 8. Log1p Transformation [log(1 + x)] | 100.00% | 100.00% | 6.79 | 6.74 | 0.24 | 0.44 |
| Customer Purchase Frequency (Orders) | 1. Raw (Untreated) | 100.00% | 100.00% | 6.22 | 3.00 | 12.00 | 239.03 |
| Customer Purchase Frequency (Orders) | 2. Removal: Drop IQR Outliers (> Q3+1.5×IQR) | 92.79% | 59.74% | 4.00 | 3.00 | 1.41 | 1.32 |
| Customer Purchase Frequency (Orders) | 3. Removal: Drop Top 1% (> P99) | 98.99% | 84.78% | 5.33 | 3.00 | 2.71 | 8.95 |
| Customer Purchase Frequency (Orders) | 4. IQR Capping (Q3 + 1.5×IQR) | 100.00% | 78.30% | 4.87 | 3.00 | 1.30 | 0.53 |
| Customer Purchase Frequency (Orders) | 5. Percentile Capping (P95) | 100.00% | 82.34% | 5.12 | 3.00 | 1.61 | 1.72 |
| Customer Purchase Frequency (Orders) | 6. Percentile Capping (P99) | 100.00% | 92.19% | 5.73 | 3.00 | 3.02 | 10.71 |
| Customer Purchase Frequency (Orders) | 7. Winsorization [P01, P99] | 100.00% | 92.19% | 5.73 | 3.00 | 3.02 | 10.71 |
| Customer Purchase Frequency (Orders) | 8. Log1p Transformation [log(1 + x)] | 100.00% | 100.00% | 1.54 | 1.39 | 1.01 | 0.98 |
| Customer Total Purchase Quantity (Units) | 1. Raw (Untreated) | 100.00% | 100.00% | 1,720.92 | 478.00 | 23.32 | 748.18 |
| Customer Total Purchase Quantity (Units) | 2. Removal: Drop IQR Outliers (> Q3+1.5×IQR) | 89.71% | 34.73% | 666.34 | 393.00 | 1.48 | 1.47 |
| Customer Total Purchase Quantity (Units) | 3. Removal: Drop Top 1% (> P99) | 98.99% | 66.10% | 1,149.17 | 469.00 | 3.58 | 16.40 |
| Customer Total Purchase Quantity (Units) | 4. IQR Capping (Q3 + 1.5×IQR) | 100.00% | 53.03% | 912.66 | 478.00 | 1.20 | 0.09 |
| Customer Total Purchase Quantity (Units) | 5. Percentile Capping (P95) | 100.00% | 62.05% | 1,067.86 | 478.00 | 1.88 | 2.67 |
| Customer Total Purchase Quantity (Units) | 6. Percentile Capping (P99) | 100.00% | 75.51% | 1,299.53 | 478.00 | 4.01 | 18.88 |
| Customer Total Purchase Quantity (Units) | 7. Winsorization [P01, P99] | 100.00% | 75.52% | 1,299.60 | 478.00 | 4.01 | 18.88 |
| Customer Total Purchase Quantity (Units) | 8. Log1p Transformation [log(1 + x)] | 100.00% | 100.00% | 6.20 | 6.17 | 0.02 | 0.64 |

## 4. Effect of Outlier Treatment on Downstream ML Model Features

| Feature Representation | Max Z Leverage | Freq–Spend Pearson r | OLS R² | Normalized RMSE | Downstream Modeling Suitability |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **1. Raw Untreated Features** | 41.65σ | 0.6234 | 0.7893 | 2.2671 | Extreme leverage (max Z=41.65σ); top 0.6% B2B accounts dominate gradient updates. |
| **2. Two-Sided Winsorized [P01, P99]** | 6.15σ | 0.8328 | 0.9170 | 0.5182 | Bounds max Z to 6.15σ; ideal for K-Means / RFM Euclidean distance clustering. |
| **3. Log1p Stabilized [log(1 + x)]** | 4.71σ | 0.8518 | 0.9160 | 0.0588 | Eliminates leverage spikes (max Z=4.71σ), raises Pearson r to 0.8518, cuts NRMSE by 97.4%. |

## 5. Documented Production Outlier Treatment Strategy (Model-Family Routing)

| Model Family / Task | Selected Feature Columns | Rationale |
| :--- | :--- | :--- |
| **Tree-Based Models (LightGBM, XGBoost, Random Forest)** | `*_raw` + `is_b2b_bulk_outlier` + `is_return_or_cancellation` | Decision trees are invariant to monotonic transformations and split exact wholesale bulk thresholds cleanly when guided by explicit segment flags. |
| **Regression, Forecasting & Neural Networks** | `*_log1p` (`log(1 + x)`) | Preserves 100% of observations and exact rank order while reducing skewness by >95% and eliminating extreme gradient leverage. |
| **Distance-Based Clustering (K-Means, DBSCAN, PCA)** | `*_winsorized` (`[P01, P99]`) or `*_log1p` + Robust/Standard Scaling | Prevents top 0.6% B2B accounts from stretching Euclidean centroids while preserving original scale interpretability. |
| **SKU-Level Demand & Price Elasticity Models** | Filter `is_non_merchandise == False` and `net_quantity_raw > 0` | Removes postage/manual fee distortions and isolates positive merchandise demand from return flows. |

### Persisted Reference Thresholds (Full Corpus Audit)

```json
{
  "net_quantity": {
    "iqr_upper": 26.0,
    "p01_lower": 1.0,
    "p99_upper": 100.0
  },
  "unit_price": {
    "iqr_upper": 8.45,
    "p01_lower": 0.29,
    "p99_upper": 16.95
  },
  "net_line_revenue": {
    "iqr_upper": 38.055,
    "p01_lower": 0.65,
    "p99_upper": 178.21
  },
  "customer_active_invoices": {
    "iqr_upper": 16.0,
    "p01_lower": 1.0,
    "p99_upper": 45.62
  },
  "customer_net_units": {
    "iqr_upper": 3059.5,
    "p01_lower": 12.0,
    "p99_upper": 16030.38
  },
  "customer_lifetime_spend_gbp": {
    "iqr_upper": 4947.8275,
    "p01_lower": 43.4546,
    "p99_upper": 26494.5828
  },
  "customer_aov_gbp": {
    "iqr_upper": 752.5025,
    "p01_lower": 36.383,
    "p99_upper": 1759.6318
  }
}
```

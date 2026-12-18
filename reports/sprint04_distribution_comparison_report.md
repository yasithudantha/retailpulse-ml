# Sprint 04 (Part 08) — Systematic Feature Distribution & Preprocessing Comparison Report

- **Generated (UTC):** `2026-12-17T11:50:41.726975+00:00`
- **Lineage Audit:** `transactions_normalized.parquet` `(1003340, 100)` (`548.88 MB`), `customers_normalized.parquet` `(5839, 129)` (`4.64 MB`).
- **Part 04 Overflow Columns Absent:** `True` (`[]`).
- **Non-Finite Values Detected Across Comparison Matrix:** `0` rows.

## 1. Power-Transform Optimal Lambda Summary (Pure, Unstandardized)

| Table::Feature | Box-Cox Lambda | Overflow? | Yeo-Johnson Lambda | Overflow? |
| :--- | ---: | :--- | ---: | :--- |
| `Customer::recency_days` | 0.1907 | False | 0.1724 | False |
| `Customer::purchase_frequency` | -0.2779 | False | -0.5451 | False |
| `Customer::monetary_value_gbp` | -0.0469 | False | -0.0514 | False |
| `Customer::aov_gbp` | 0.0371 | False | 0.0267 | False |
| `Customer::distinct_skus` | 0.1237 | False | 0.0779 | False |
| `Customer::total_quantity` | 0.0068 | False | -0.0044 | False |
| `Customer::return_rate` | -0.1493 | False | -58.1165 | False |
| `Transaction::net_quantity_raw` | -0.2559 | False | -0.4603 | False |
| `Transaction::unit_price_raw` | 0.0094 | False | -0.4467 | False |
| `Transaction::net_line_revenue_raw` | -0.0317 | False | -0.1678 | False |

## 2. Core Distribution Comparison Table (Original -> Treated -> Transformed -> Scaled -> Normalized)

| Table | Feature | Stage | Method | Min | Mean | SD | Max | Skew | Skew Red % |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Customer | **Recency (Days)** | 1. Original | Raw | 1.00 | 200.90 | 208.59 | 739.08 | 0.893 | 0.0% |
| Customer | **Recency (Days)** | 2. Outlier-Treated | IQR Capped (1.5x) | 1.00 | 200.90 | 208.59 | 739.08 | 0.893 | 0.0% |
| Customer | **Recency (Days)** | 2. Outlier-Treated | Winsor (P1-P99) | 1.88 | 200.83 | 208.40 | 726.89 | 0.890 | 0.3% |
| Customer | **Recency (Days)** | 3. Transformed | Log1p | 0.69 | 4.47 | 1.53 | 6.61 | -0.446 | 50.0% |
| Customer | **Recency (Days)** | 3. Transformed | Cbrt | 1.00 | 4.96 | 2.28 | 9.04 | 0.126 | 85.9% |
| Customer | **Recency (Days)** | 4. Scaled (Tx) | Cbrt + Standard | -1.74 | 0.00 | 1.00 | 1.79 | 0.126 | 85.9% |
| Customer | **Recency (Days)** | 4. Scaled (Tx) | Cbrt + MinMax | 0.00 | 0.49 | 0.28 | 1.00 | 0.126 | 85.9% |
| Customer | **Recency (Days)** | 4. Scaled (Tx) | Cbrt + Robust | -0.84 | 0.09 | 0.53 | 1.04 | 0.126 | 85.9% |
| Customer | **Recency (Days)** | 5. Normalized | Raw + L2 Norm | 0.00 | 0.30 | 0.35 | 1.00 | 0.850 | 4.9% |
| Customer | **Recency (Days)** | 5. Normalized | Tx+Std + L2 Norm | -1.00 | -0.01 | 0.65 | 1.00 | 0.062 | 93.1% |
| Customer | **Frequency (Orders)** | 1. Original | Raw | 1.00 | 6.22 | 12.63 | 370.00 | 11.998 | 0.0% |
| Customer | **Frequency (Orders)** | 2. Outlier-Treated | IQR Capped (1.5x) | 1.00 | 4.87 | 4.60 | 16.00 | 1.297 | 89.2% |
| Customer | **Frequency (Orders)** | 2. Outlier-Treated | Winsor (P1-P99) | 1.00 | 5.73 | 7.55 | 45.62 | 3.025 | 74.8% |
| Customer | **Frequency (Orders)** | 3. Transformed | Log1p | 0.69 | 1.54 | 0.81 | 5.92 | 1.006 | 91.6% |
| Customer | **Frequency (Orders)** | 3. Transformed | Cbrt | 1.00 | 1.59 | 0.62 | 7.18 | 1.831 | 84.7% |
| Customer | **Frequency (Orders)** | 4. Scaled (Tx) | Log1p + Standard | -1.06 | 0.00 | 1.00 | 5.43 | 1.006 | 91.6% |
| Customer | **Frequency (Orders)** | 4. Scaled (Tx) | Log1p + MinMax | 0.00 | 0.16 | 0.15 | 1.00 | 1.006 | 91.6% |
| Customer | **Frequency (Orders)** | 4. Scaled (Tx) | Log1p + Robust | -0.50 | 0.11 | 0.58 | 3.27 | 1.006 | 91.6% |
| Customer | **Frequency (Orders)** | 5. Normalized | Raw + L2 Norm | 0.00 | 0.00 | 0.00 | 0.07 | 6.301 | 47.5% |
| Customer | **Frequency (Orders)** | 5. Normalized | Tx+Std + L2 Norm | -1.00 | -0.05 | 0.54 | 1.00 | 0.245 | 98.0% |
| Customer | **Monetary Value (GBP)** | 1. Original | Raw | 2.90 | 2,798.07 | 13,820.59 | 578,408.64 | 26.873 | 0.0% |
| Customer | **Monetary Value (GBP)** | 2. Outlier-Treated | IQR Capped (1.5x) | 2.90 | 1,526.93 | 1,582.52 | 4,947.83 | 1.170 | 95.7% |
| Customer | **Monetary Value (GBP)** | 2. Outlier-Treated | Winsor (P1-P99) | 43.45 | 2,195.65 | 3,948.73 | 26,494.58 | 3.983 | 85.2% |
| Customer | **Monetary Value (GBP)** | 3. Transformed | Log1p | 1.36 | 6.79 | 1.38 | 13.27 | 0.242 | 99.1% |
| Customer | **Monetary Value (GBP)** | 3. Transformed | Cbrt | 1.43 | 10.72 | 5.70 | 83.32 | 2.802 | 89.6% |
| Customer | **Monetary Value (GBP)** | 4. Scaled (Tx) | Log1p + Standard | -3.94 | -0.00 | 1.00 | 4.71 | 0.242 | 99.1% |
| Customer | **Monetary Value (GBP)** | 4. Scaled (Tx) | Log1p + MinMax | 0.00 | 0.46 | 0.12 | 1.00 | 0.242 | 99.1% |
| Customer | **Monetary Value (GBP)** | 4. Scaled (Tx) | Log1p + Robust | -2.88 | 0.03 | 0.74 | 3.49 | 0.242 | 99.1% |
| Customer | **Monetary Value (GBP)** | 5. Normalized | Raw + L2 Norm | 0.00 | 0.85 | 0.25 | 1.00 | -1.673 | 93.8% |
| Customer | **Monetary Value (GBP)** | 5. Normalized | Tx+Std + L2 Norm | -0.99 | -0.01 | 0.53 | 1.00 | 0.036 | 99.9% |
| Transaction | **Tx Quantity** | 1. Original | Raw | 1.00 | 10.77 | 64.00 | 19,152.00 | 107.391 | 0.0% |
| Transaction | **Tx Quantity** | 2. Outlier-Treated | IQR Capped (1.5x) | 1.00 | 6.93 | 7.57 | 26.00 | 1.427 | 98.7% |
| Transaction | **Tx Quantity** | 2. Outlier-Treated | Winsor (P1-P99) | 1.00 | 8.87 | 15.39 | 100.00 | 4.059 | 96.2% |
| Transaction | **Tx Quantity** | 3. Transformed | Log1p | 0.69 | 1.72 | 0.99 | 9.86 | 1.041 | 99.0% |
| Transaction | **Tx Quantity** | 3. Transformed | Cbrt | 1.00 | 1.74 | 0.85 | 26.75 | 2.776 | 97.4% |
| Transaction | **Tx Quantity** | 4. Scaled (Tx) | Log1p + Standard | -1.03 | 0.00 | 1.00 | 8.20 | 1.041 | 99.0% |
| Transaction | **Tx Quantity** | 4. Scaled (Tx) | Log1p + MinMax | 0.00 | 0.11 | 0.11 | 1.00 | 1.041 | 99.0% |
| Transaction | **Tx Quantity** | 4. Scaled (Tx) | Log1p + Robust | -0.51 | 0.06 | 0.55 | 4.60 | 1.041 | 99.0% |
| Transaction | **Tx Quantity** | 5. Normalized | Raw + L2 Norm | 0.00 | 0.42 | 0.26 | 1.00 | 0.452 | 99.6% |
| Transaction | **Tx Unit Price (GBP)** | 1. Original | Raw | 0.03 | 3.33 | 4.58 | 1,157.15 | 40.348 | 0.0% |
| Transaction | **Tx Unit Price (GBP)** | 2. Outlier-Treated | IQR Capped (1.5x) | 0.03 | 2.98 | 2.38 | 8.45 | 1.112 | 97.2% |
| Transaction | **Tx Unit Price (GBP)** | 2. Outlier-Treated | Winsor (P1-P99) | 0.29 | 3.23 | 3.14 | 16.95 | 2.110 | 94.8% |
| Transaction | **Tx Unit Price (GBP)** | 3. Transformed | Log1p | 0.03 | 1.24 | 0.62 | 7.05 | 0.716 | 98.2% |
| Transaction | **Tx Unit Price (GBP)** | 3. Transformed | Cbrt | 0.31 | 1.36 | 0.43 | 10.50 | 1.034 | 97.4% |
| Transaction | **Tx Unit Price (GBP)** | 4. Scaled (Tx) | Log1p + Standard | -1.97 | -0.00 | 1.00 | 9.44 | 0.716 | 98.2% |
| Transaction | **Tx Unit Price (GBP)** | 4. Scaled (Tx) | Log1p + MinMax | 0.00 | 0.17 | 0.09 | 1.00 | 0.716 | 98.2% |
| Transaction | **Tx Unit Price (GBP)** | 4. Scaled (Tx) | Log1p + Robust | -1.34 | 0.14 | 0.75 | 7.19 | 0.716 | 98.2% |
| Transaction | **Tx Unit Price (GBP)** | 5. Normalized | Raw + L2 Norm | 0.00 | 0.31 | 0.25 | 0.71 | 0.423 | 99.0% |
| Transaction | **Tx Line Revenue (GBP)** | 1. Original | Raw | 0.06 | 18.98 | 61.35 | 8,925.00 | 30.441 | 0.0% |
| Transaction | **Tx Line Revenue (GBP)** | 2. Outlier-Treated | IQR Capped (1.5x) | 0.06 | 12.79 | 10.87 | 38.05 | 1.057 | 96.5% |
| Transaction | **Tx Line Revenue (GBP)** | 2. Outlier-Treated | Winsor (P1-P99) | 0.65 | 16.66 | 25.79 | 178.21 | 4.178 | 86.3% |
| Transaction | **Tx Line Revenue (GBP)** | 3. Transformed | Log1p | 0.06 | 2.35 | 1.00 | 9.10 | 0.532 | 98.2% |
| Transaction | **Tx Line Revenue (GBP)** | 3. Transformed | Cbrt | 0.39 | 2.23 | 0.95 | 20.74 | 2.322 | 92.4% |
| Transaction | **Tx Line Revenue (GBP)** | 4. Scaled (Tx) | Log1p + Standard | -2.30 | -0.00 | 1.00 | 6.78 | 0.532 | 98.2% |
| Transaction | **Tx Line Revenue (GBP)** | 4. Scaled (Tx) | Log1p + MinMax | 0.00 | 0.25 | 0.11 | 1.00 | 0.532 | 98.2% |
| Transaction | **Tx Line Revenue (GBP)** | 4. Scaled (Tx) | Log1p + Robust | -1.81 | -0.04 | 0.77 | 5.18 | 0.532 | 98.2% |
| Transaction | **Tx Line Revenue (GBP)** | 5. Normalized | Raw + L2 Norm | 0.03 | 0.75 | 0.17 | 1.00 | -0.929 | 97.0% |

## 3. Impact of Outlier Treatment (IQR vs. Winsorization vs. Log1p vs. Hybrid)

| Table | Feature | Treatment | Capped % | SD Red % | Skew | Skew Red % | Max Compress | Sum Retained % |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Customer | Monetary Value (GBP) | **0. Raw (Untreated)** | 0.00% | 0.0% | 26.873 | 0.0% | 1.0x | 100.0% |
| Customer | Monetary Value (GBP) | **1. IQR Cap (1.5x)** | 10.57% | 88.5% | 1.170 | 95.7% | 116.9x | 54.6% |
| Customer | Monetary Value (GBP) | **2. Winsor (P1-P99)** | 2.02% | 71.4% | 3.983 | 85.2% | 21.8x | 78.5% |
| Customer | Monetary Value (GBP) | **3. Winsor (P0.5-P99.5)** | 1.03% | 62.3% | 6.110 | 77.3% | 11.5x | 84.3% |
| Customer | Monetary Value (GBP) | **4. Log1p (No Cap)** | 0.00% | 100.0% | 0.242 | 99.1% | 43,594.1x | 100.0% |
| Customer | Monetary Value (GBP) | **5. Winsor P1-P99 + Log1p** | 2.02% | 100.0% | 0.202 | 99.2% | 56,791.7x | 78.5% |
| Customer | Frequency (Orders) | **0. Raw (Untreated)** | 0.00% | 0.0% | 11.998 | 0.0% | 1.0x | 100.0% |
| Customer | Frequency (Orders) | **1. IQR Cap (1.5x)** | 7.21% | 63.6% | 1.297 | 89.2% | 23.1x | 78.3% |
| Customer | Frequency (Orders) | **2. Winsor (P1-P99)** | 1.01% | 40.2% | 3.025 | 74.8% | 8.1x | 92.2% |
| Customer | Frequency (Orders) | **3. Winsor (P0.5-P99.5)** | 0.51% | 32.4% | 3.979 | 66.8% | 5.4x | 94.8% |
| Customer | Frequency (Orders) | **4. Log1p (No Cap)** | 0.00% | 93.6% | 1.006 | 91.6% | 62.5x | 100.0% |
| Customer | Frequency (Orders) | **5. Winsor P1-P99 + Log1p** | 1.01% | 93.8% | 0.825 | 93.1% | 96.3x | 92.2% |
| Transaction | Tx Quantity | **0. Raw (Untreated)** | 0.00% | 0.0% | 107.391 | 0.0% | 1.0x | 100.0% |
| Transaction | Tx Quantity | **1. IQR Cap (1.5x)** | 5.27% | 88.2% | 1.427 | 98.7% | 736.6x | 64.3% |
| Transaction | Tx Quantity | **2. Winsor (P1-P99)** | 0.98% | 76.0% | 4.059 | 96.2% | 191.5x | 82.3% |
| Transaction | Tx Quantity | **3. Winsor (P0.5-P99.5)** | 0.46% | 68.6% | 5.949 | 94.5% | 99.8x | 88.2% |
| Transaction | Tx Quantity | **4. Log1p (No Cap)** | 0.00% | 98.5% | 1.041 | 99.0% | 1,942.3x | 100.0% |
| Transaction | Tx Quantity | **5. Winsor P1-P99 + Log1p** | 0.98% | 98.5% | 0.837 | 99.2% | 4,149.8x | 82.3% |
| Transaction | Tx Unit Price (GBP) | **0. Raw (Untreated)** | 0.00% | 0.0% | 40.348 | 0.0% | 1.0x | 100.0% |
| Transaction | Tx Unit Price (GBP) | **1. IQR Cap (1.5x)** | 7.41% | 48.0% | 1.112 | 97.2% | 136.9x | 89.5% |
| Transaction | Tx Unit Price (GBP) | **2. Winsor (P1-P99)** | 1.59% | 31.4% | 2.110 | 94.8% | 68.3x | 97.1% |
| Transaction | Tx Unit Price (GBP) | **3. Winsor (P0.5-P99.5)** | 0.85% | 28.4% | 2.420 | 94.0% | 54.5x | 98.0% |
| Transaction | Tx Unit Price (GBP) | **4. Log1p (No Cap)** | 0.00% | 86.6% | 0.716 | 98.2% | 164.0x | 100.0% |
| Transaction | Tx Unit Price (GBP) | **5. Winsor P1-P99 + Log1p** | 1.59% | 86.8% | 0.595 | 98.5% | 400.7x | 97.1% |

## 4. End-to-End Combination Benchmark — Supervised 180d Repeat Purchase (`n=4,943`)

| Combination | Logistic Reg AUC | KNN AUC | Random Forest AUC | Best F1 (LR / KNN / RF) |
| :--- | ---: | ---: | ---: | :--- |
| **1. Raw (None)** | 0.7999 | 0.7770 | 0.8096 | 0.730 / 0.711 / 0.732 |
| **2. Raw + Standard** | 0.7999 | 0.7881 | 0.8096 | 0.729 / 0.714 / 0.733 |
| **3. Winsor(P1-P99) + Std** | 0.8024 | 0.7875 | 0.8086 | 0.731 / 0.713 / 0.730 |
| **4. Tx(Cbrt/Log1p) + Std** | 0.8070 | 0.7848 | 0.8096 | 0.727 / 0.719 / 0.733 |
| **5. Tx + MinMax** | 0.8071 | 0.7924 | 0.8096 | 0.728 / 0.726 / 0.733 |
| **6. Tx + Robust** | 0.8070 | 0.7833 | 0.8096 | 0.728 / 0.719 / 0.733 |
| **7. Winsor + Tx + Std** | 0.8074 | 0.7846 | 0.8087 | 0.727 / 0.717 / 0.731 |
| **8. Tx + Std + L2 Norm** | 0.7918 | 0.7793 | 0.7940 | 0.729 / 0.720 / 0.723 |

## 5. End-to-End Combination Benchmark — Customer K-Means (k=4)

| Combination | Sil (Euc) | Sil (Cos) | Davies-B | Largest % | Smallest n | Verdict |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **1. Raw (None)** | 0.9387 | -0.5127 | 0.4008 | 98.72% | 2 | Degenerate (>85% blob) |
| **2. Raw + Standard** | 0.5915 | 0.5550 | 0.6415 | 65.30% | 4 | Balanced segments |
| **3. Winsor(P1-P99) + Std** | 0.5249 | 0.5021 | 0.7126 | 51.17% | 197 | Balanced segments |
| **4. Tx(Cbrt/Log1p) + Std** | 0.3799 | 0.4534 | 0.9242 | 28.29% | 1,184 | Balanced segments |
| **5. Tx + MinMax** | 0.3814 | 0.4419 | 0.9210 | 32.54% | 1,148 | Balanced segments |
| **6. Tx + Robust** | 0.3642 | 0.3867 | 0.9580 | 28.36% | 1,218 | Balanced segments |
| **7. Winsor + Tx + Std** | 0.3851 | 0.4598 | 0.9245 | 28.33% | 1,185 | Balanced segments |
| **8. Tx + Std + L2 Norm** | 0.4866 | 0.6607 | 0.7655 | 34.18% | 726 | Balanced segments |

## 6. Final RetailPulse Preprocessing Selection Matrix (Sprint 05 Handoff)

| Task / Model Family | Outlier Policy | Transform | Scaling | Normalization | Encoding / Key Note |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **KPI / BI Reporting** | Preserve Raw | None | None | None | Keep true whales & returns intact |
| **Logistic Regression / Ridge** | Optional P99 Clip | Cbrt(R), Log1p(F,M,Qty) | StandardScaler | None | Grouped OHE / Cyclic sin-cos |
| **RBF SVM / Neural Net / MLP** | P1-P99 Clip | Cbrt(R), Log1p(F,M,Qty) | StandardScaler / MinMax | None | Grouped OHE / Cyclic sin-cos |
| **KNN Classifier / Distance** | P1-P99 Clip | Cbrt(R), Log1p(F,M,Qty) | MinMax / Standard | Optional L2 | Grouped OHE / Cyclic sin-cos |
| **Random Forest / XGBoost / LGBM** | None (Preserve Tail) | None (Optional Log) | None | None | Freq / Binary / OOF Target |
| **K-Means RFM (Magnitude)** | None / P99.5 | Cbrt(R), Log1p(F,M) | StandardScaler | None | Avoid raw blob (98.7%) |
| **K-Means RFM (Personas)** | None / P99.5 | Cbrt(R), Log1p(F,M) | StandardScaler | L2 Normalizer | Spherical Cos Sil = 0.661 |
| **Top-SKU Basket / RecSys** | None | None / TF-IDF | None | L2 / L1 Normalizer | Matches mix regardless of scale |

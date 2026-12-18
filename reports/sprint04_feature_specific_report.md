# Sprint 04 (Part 09) — Feature-Specific Preprocessing Rules & Verification Report

- **Generated (UTC):** `2026-12-17T14:18:56.456485+00:00`
- **InvoiceDate Extraction:** `2009-12-01T07:45:00` to `2011-12-09T12:50:00` (`738.21 days`, `0` missing=True, hours `[6, 20]`).
- **Country Cardinality:** `43` unique (`United Kingdom` = `92.1%`, `39` rare `<1%`).
- **EDA-Reference Columns Added:** Transaction `+5` (`['fs_qty_is_p99_tail', 'fs_qty_log1p_pos', 'fs_unit_price_is_p99_tail', 'fs_unit_price_p1_p99', 'fs_unit_price_log1p']`), Customer `+8` (`['fs_recency_cbrt_std', 'fs_freq_log1p_std', 'fs_monetary_log1p_robust', 'fs_aov_log1p_std', 'fs_last_weekday_sin', 'fs_last_weekday_cos', 'fs_last_month_sin', 'fs_last_month_cos']`).
- **Leakage Guard:** Sprint 05 modeling MUST fit `build_customer_feature_pipeline()` / `build_transaction_feature_pipeline()` strictly inside CV training folds.

## 1. Selected Feature-Specific Rulebook (All 10 Features)

| Feature | Granularity | Key Data Trait | Linear / Distance Rule | Tree / BI Rule | Justification |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Recency** | Customer | Mild right skew (0.89), bimodal | **Cbrt + StandardScaler** | Raw (no scaling) | Log1p over-corrects (-0.45) |
| **Frequency** | Customer | Heavy right skew (12.0), count>=1 | **Log1p + StandardScaler** | Raw / Freq count | MinMax for KNN; retains totals |
| **Monetary** | Customer | Extreme skew (26.9), B2B whales | **Log1p + RobustScaler** | Raw (keep true GBP) | Checklist pick; tail-resistant |
| **AOV** | Customer | Right skew (12.3), ratio F/M | **Log1p + StandardScaler** | Raw / Optional Log | Skew collapses 12.33 -> 0.12 |
| **Quantity** | Transaction | Extreme bulk (107.4) + returns | **P1-P99 Flag + Log1p + Std** | Raw + is_return flag | No silent drop of B2B orders |
| **UnitPrice** | Transaction | High skew (40.3), £1,157 fee tail | **P1-P99 Flag + Log1p + Robust** | Raw + non-merch flag | Raw Robust keeps skew=40.3 |
| **Country** | Tx / Cust | 43 cats, UK dominates (~90%) | **Grouped OHE (>=1% share)** | Frequency / OOF Target | Avoids sparse 1-row columns |
| **InvoiceDate** | Transaction | Raw datetime, seasonal + trend | **Extract 13 calendar/elapsed** | Same calendar features | Never pass raw epoch integer |
| **Weekday** | Tx / Cust | Periodic (0..6), Sun->Mon wrap | **Cyclical sin/cos (2 cols)** | Raw int 0..6 | Eliminates 6.0x ordinal jump |
| **Month** | Tx / Cust | Periodic (1..12), Dec->Jan wrap | **Cyclical sin/cos (2 cols)** | Raw int 1..12 | Eliminates 11.0x ordinal jump |

## 2. Customer Numeric Alternatives (Recency, Frequency, Monetary, AOV)

| Feature | Option | Min | Med | SD | Max | Skew | SD/IQR | Uni LR AUC | Uni KNN AUC |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Recency** | Raw | 1.00 | 95.98 | 208.59 | 739.08 | 0.894 | 0.589 | 0.7682 | 0.7408 |
| **Recency** | Sqrt + Std | -1.43 | -0.28 | 1.00 | 2.00 | 0.360 | 0.531 | 0.7682 | 0.7409 |
| **Recency** | Cbrt + Std [SEL] | -1.74 | -0.17 | 1.00 | 1.79 | 0.126 | 0.532 | 0.7682 | 0.7408 |
| **Recency** | Log1p + Std | -2.47 | 0.07 | 1.00 | 1.40 | -0.446 | 0.578 | 0.7682 | 0.7410 |
| **Recency** | Yeo-Johnson + Std | -2.00 | -0.06 | 1.00 | 1.61 | -0.108 | 0.542 | 0.7682 | 0.7408 |
| **Recency** | Cbrt + Robust | -0.84 | 0.00 | 0.53 | 1.04 | 0.126 | 0.532 | 0.7682 | 0.7408 |
| **Frequency** | Raw | 1.00 | 3.00 | 12.62 | 370.00 | 11.998 | 2.104 | 0.7599 | 0.7487 |
| **Frequency** | Log1p + Std [SEL] | -1.06 | -0.20 | 1.00 | 5.43 | 1.006 | 0.581 | 0.7599 | 0.7489 |
| **Frequency** | Log1p + MinMax | 0.00 | 0.13 | 0.15 | 1.00 | 1.006 | 0.581 | 0.7599 | 0.7489 |
| **Frequency** | Log1p + Robust | -0.50 | 0.00 | 0.58 | 3.27 | 1.006 | 0.581 | 0.7599 | 0.7489 |
| **Frequency** | Box-Cox + Std | -1.30 | 0.04 | 1.00 | 2.82 | 0.097 | 0.469 | 0.7599 | 0.7490 |
| **Monetary** | Raw | 2.90 | 844.86 | 13,820.59 | 578,408.64 | 26.873 | 7.49 | 0.7587 | 0.7347 |
| **Monetary** | Log1p + Std | -3.94 | -0.03 | 1.00 | 4.71 | 0.242 | 0.736 | 0.7587 | 0.7351 |
| **Monetary** | Log1p + Robust [SEL] | -2.88 | 0.00 | 0.74 | 3.49 | 0.242 | 0.736 | 0.7587 | 0.7351 |
| **Monetary** | P1-P99 + Log1p + Robust | -1.57 | 0.00 | 0.71 | 1.84 | 0.202 | 0.713 | 0.7587 | 0.7356 |
| **Monetary** | Box-Cox + Robust | -3.47 | 0.00 | 0.73 | 3.00 | -0.009 | 0.733 | 0.7587 | 0.7351 |
| **AOV** | Raw | 2.90 | 273.23 | 468.95 | 12,425.45 | 12.329 | 2.026 | 0.6168 | 0.5818 |
| **AOV** | Sqrt + Std | -2.19 | -0.14 | 1.00 | 13.05 | 3.210 | 1.036 | 0.6168 | 0.5818 |
| **AOV** | Log1p + Std [SEL] | -5.82 | 0.03 | 1.00 | 5.27 | -0.120 | 0.863 | 0.6168 | 0.5816 |
| **AOV** | Log1p + Robust | -5.04 | 0.00 | 0.86 | 4.52 | -0.120 | 0.863 | 0.6168 | 0.5816 |
| **AOV** | Yeo-Johnson + Std | -5.51 | 0.02 | 1.00 | 5.54 | 0.018 | 0.863 | 0.6168 | 0.5815 |

## 3. Quantity & UnitPrice Outlier Investigation

- **Quantity** (`n=996,662` active positive, `0` returns isolated): IQR fence `26.0` (`5.27%` above), P99 `100.0` (`0.98%` above).
- **UnitPrice** (`n=996,662` active positive, `0` <=0 isolated): IQR fence `8.45` (`7.41%` above), P99 `16.95` (`0.85%` above).

| Feature | Variant | Capped % | SD | Skew | SD/IQR | Sum Retained % |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Quantity** | 0. Raw | 0.00% | 63.997 | 107.391 | 6.4 | 100.00% |
| **Quantity** | 1. Raw + RobustScaler | 0.00% | 6.400 | 107.391 | 6.4 | 100.00% |
| **Quantity** | 2. IQR Cap (1.5x) | 5.27% | 7.570 | 1.427 | 0.757 | 64.29% |
| **Quantity** | 3. Winsor (P1-P99) | 0.98% | 15.385 | 4.059 | 1.539 | 82.30% |
| **Quantity** | 4. Winsor (P0.5-P99.5) | 0.46% | 20.102 | 5.949 | 2.01 | 88.24% |
| **Quantity** | 5. Log1p (No Cap) | 0.00% | 0.993 | 1.041 | 0.554 | 100.00% |
| **Quantity** | 6. P1-P99 + Log1p | 0.98% | 0.967 | 0.837 | 0.54 | 82.30% |
| **Quantity** | 7. Log1p + Standard | 0.00% | 1.000 | 1.041 | 0.554 | 100.00% |
| **Quantity** | 8. Log1p + Robust | 0.00% | 0.554 | 1.041 | 0.554 | 100.00% |
| **Quantity** | 9. P1-P99 + Log1p + Robust | 0.98% | 0.540 | 0.837 | 0.54 | 82.30% |
| **UnitPrice** | 0. Raw | 0.00% | 4.580 | 40.348 | 1.59 | 100.00% |
| **UnitPrice** | 1. Raw + RobustScaler | 0.00% | 1.590 | 40.348 | 1.59 | 100.00% |
| **UnitPrice** | 2. IQR Cap (1.5x) | 7.41% | 2.384 | 1.112 | 0.828 | 89.53% |
| **UnitPrice** | 3. Winsor (P1-P99) | 1.59% | 3.143 | 2.110 | 1.091 | 97.13% |
| **UnitPrice** | 4. Winsor (P0.5-P99.5) | 0.85% | 3.279 | 2.420 | 1.139 | 97.95% |
| **UnitPrice** | 5. Log1p (No Cap) | 0.00% | 0.616 | 0.716 | 0.747 | 100.00% |
| **UnitPrice** | 6. P1-P99 + Log1p | 1.59% | 0.604 | 0.595 | 0.733 | 97.13% |
| **UnitPrice** | 7. Log1p + Standard | 0.00% | 1.000 | 0.716 | 0.747 | 100.00% |
| **UnitPrice** | 8. Log1p + Robust | 0.00% | 0.747 | 0.716 | 0.747 | 100.00% |
| **UnitPrice** | 9. P1-P99 + Log1p + Robust | 1.59% | 0.733 | 0.595 | 0.733 | 97.13% |

## 4. Country Encoding Comparison (Leak-Free 5-Fold CV)

| Encoding | Cols | CV ROC-AUC | SD | Best For |
| :--- | ---: | ---: | ---: | :--- |
| **Full One-Hot** | 41 | 0.5112 | 0.0064 | Baseline (sparse rare cols) |
| **Grouped OHE (>=1%) [SEL]** | 4 | 0.5120 | 0.0052 | Linear / Neural / SVM |
| **Frequency Encoding** | 1 | 0.5043 | 0.0124 | Trees / GBDT |
| **Binary Encoding** | 6 | 0.5141 | 0.0069 | Compact high-card trees |
| **OOF Smoothed Target** | 1 | 0.5099 | 0.0067 | Trees / GBDT |

## 5. Weekday & Month Encoding (Continuity Proof + CV AUC)

- **Wrap-Around Jump Ratio:** Weekday Integer `6.0x` vs Cyclical `1.0x`; Month Integer `11.0x` vs Cyclical `1.0x`.

| Feature | Encoding | Cols | Wrap Jump | LR AUC | Tree AUC |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Weekday** | Integer (Ordinal) | 1 | 6.00x | 0.5128 | 0.5478 |
| **Weekday** | One-Hot (7) | 7 | 1.00x | 0.5478 | 0.5478 |
| **Weekday** | Cyclical sin/cos [SEL] | 2 | 1.00x | 0.5442 | 0.5478 |
| **Month** | Integer (Ordinal) | 1 | 11.00x | 0.5237 | 0.5424 |
| **Month** | One-Hot (12) | 12 | 1.00x | 0.5422 | 0.5390 |
| **Month** | Cyclical sin/cos [SEL] | 2 | 1.00x | 0.5321 | 0.5422 |

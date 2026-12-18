# Sprint 04 (Part 04) — Anomaly Refinement & Data Transformation Report

- **Generated (UTC):** `2026-12-17T05:45:33.359137+00:00`
- **Positively Skewed Raw Features (`skew > +0.5`):** `8` (Customer Monetary Value (£), Customer Purchase Frequency (Orders), Customer Recency (Days), Customer Average Order Value (£), Customer Total Quantity (Units), Product Selling Price (£), Line Transaction Revenue (£), Invoice Transaction Revenue (£))
- **Negatively Skewed Raw Features (`skew < -0.5`):** `1` (Customer Order Fulfillment Ratio (0-1))
- **Approximately Symmetric Raw Features (`[-0.5, +0.5]`):** `0` (None)

## 1. Targeted Anomaly Flag Refinements (Closing Part 01-03 Findings)

| Flag / Segment Rule | Flagged Rows | Revenue (£) | Production Decision |
| :--- | ---: | ---: | :--- |
| **Old B2B Bulk Flag (qty > 26 OR line_rev > £58.41)** | 72,583 | £8,488,180.03 | Retained for audit trail; over-flagged 10-12 unit gift lines. |
| **Refined B2B Bulk Flag (qty > 26.0 OR line_rev > £178.21 P99)** | 53,317 | £6,877,241.11 | Production flag; isolates true wholesale bulk lines. |
| **SKU Price Spike Anomaly (> £50 AND > 5.0x SKU median)** | 12 | £4,206.05 | Isolated for price-elasticity exclusion (e.g., anomalous 84016 flags). |
| **Legitimate High-Ticket Catalog (> £50, normal SKU ratio)** | 421 | £61,524.06 | Retained intact (e.g., vintage kitchen cabinets ~£295). |

### Sample Isolated SKU Price Spike Anomalies

| Invoice | StockCode | Description | Unit Price (£) | SKU Median (£) | Price/Median Ratio |
| :--- | :--- | :--- | ---: | ---: | ---: |
| `507637` | `84016` | FLAG OF ST GEORGE CAR FLAG | £1,157.15 | £0.42 | **2,755.1x** |
| `502451` | `84016` | FLAG OF ST GEORGE CAR FLAG | £867.79 | £0.42 | **2,066.2x** |
| `556446` | `22502` | PICNIC BASKET WICKER 60 PIECES | £649.50 | £5.95 | **109.2x** |
| `556444` | `22502` | PICNIC BASKET WICKER 60 PIECES | £649.50 | £5.95 | **109.2x** |
| `506571` | `84016` | FLAG OF ST GEORGE CAR FLAG | £408.40 | £0.42 | **972.4x** |
| `500315` | `84016` | FLAG OF ST GEORGE CAR FLAG | £280.75 | £0.42 | **668.5x** |

## 2. Pre-Transformation Distribution & Skewness Audit (4.A)

| Feature | Granularity | Count | Mean | Median | SD | Raw Skew | Kurtosis | Direction | Priority |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| Customer Monetary Value (£) | Customer | 5,839 | 2,798.07 | 844.86 | 13,821.77 | **+26.87** | 943.0 | Positively Skewed (> +0.5) | High — Strongly Recommended |
| Customer Purchase Frequency (Orders) | Customer | 5,839 | 6.22 | 3.00 | 12.63 | **+12.00** | 239.0 | Positively Skewed (> +0.5) | High — Strongly Recommended |
| Customer Recency (Days) | Customer | 5,839 | 200.90 | 95.98 | 208.60 | **+0.89** | -0.5 | Positively Skewed (> +0.5) | Moderate — Beneficial |
| Customer Average Order Value (£) | Customer | 5,839 | 358.12 | 273.23 | 468.99 | **+12.33** | 241.2 | Positively Skewed (> +0.5) | High — Strongly Recommended |
| Customer Total Quantity (Units) | Customer | 5,839 | 1,720.92 | 478.00 | 8,558.01 | **+23.32** | 748.2 | Positively Skewed (> +0.5) | High — Strongly Recommended |
| Product Selling Price (£) | Transaction Line | 996,662 | 3.33 | 2.10 | 4.58 | **+40.35** | 6,428.4 | Positively Skewed (> +0.5) | High — Strongly Recommended |
| Line Transaction Revenue (£) | Transaction Line | 996,662 | 18.98 | 10.00 | 61.35 | **+30.44** | 1,863.0 | Positively Skewed (> +0.5) | High — Strongly Recommended |
| Invoice Transaction Revenue (£) | Invoice / Order | 39,225 | 482.17 | 295.20 | 1,091.85 | **+18.45** | 608.2 | Positively Skewed (> +0.5) | High — Strongly Recommended |
| Customer Order Fulfillment Ratio (0-1) | Customer | 5,839 | 0.99 | 1.00 | 0.06 | **-9.27** | 113.3 | Negatively Skewed (< -0.5) | High — Strongly Recommended |

## 3. Selected Optimal Transformation Per RetailPulse Feature (4.B & 4.C)

| RetailPulse Feature | Granularity | Raw Skew | Selected Best Transform | MLE λ | Post Skew | |Skew| Reduction | Post KS vs Normal | Leakage Safeguard |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | :--- |
| **Customer Monetary Value (£)** | Customer | +26.87 | `6. Yeo-Johnson` | -0.0514 | **-0.01** | +100.0% | 0.0135 | Refit λ on train fold only in Sprint 05! |
| **Customer Purchase Frequency (Orders)** | Customer | +12.00 | `5. Box-Cox [(x^λ-1)/λ]` | -0.2779 | **+0.10** | +99.2% | 0.1797 | Refit λ on train fold only in Sprint 05! |
| **Customer Recency (Days)** | Customer | +0.89 | `4. Cube Root [cbrt(x)]` | — | **+0.13** | +85.9% | 0.1045 | Parameter-free (zero leakage risk). |
| **Customer Average Order Value (£)** | Customer | +12.33 | `6. Yeo-Johnson` | 0.0267 | **+0.02** | +99.9% | 0.0405 | Refit λ on train fold only in Sprint 05! |
| **Customer Total Quantity (Units)** | Customer | +23.32 | `2. Log1p [ln(1 + x)]` | — | **+0.02** | +99.9% | 0.0130 | Parameter-free (zero leakage risk). |
| **Product Selling Price (£)** | Transaction Line | +40.35 | `1. Log [ln(x)]` | — | **-0.01** | +100.0% | 0.0673 | Parameter-free (zero leakage risk). |
| **Line Transaction Revenue (£)** | Transaction Line | +30.44 | `6. Yeo-Johnson` | -0.1608 | **+0.00** | +100.0% | 0.0716 | Refit λ on train fold only in Sprint 05! |
| **Invoice Transaction Revenue (£)** | Invoice / Order | +18.45 | `6. Yeo-Johnson` | 0.1311 | **+0.09** | +99.5% | 0.0614 | Refit λ on train fold only in Sprint 05! |
| **Customer Order Fulfillment Ratio (0-1)** | Customer | -9.27 | `6. Yeo-Johnson` | 96.2066 | **-1.65** | +82.2% | 0.3299 | Refit λ on train fold only in Sprint 05! |

## 4. Full Transformation Experiment Matrix (Log, Log1p, Sqrt, Cbrt, Box-Cox, Yeo-Johnson)

| Feature | Method | Applicable | λ | Mean | SD | Skewness | Kurtosis | KS vs Normal |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Customer Monetary Value (£) | 0. Raw (Untreated) | Yes | — | 2798.070 | 13821.770 | +26.87 | 943.01 | 0.4199 |
| Customer Monetary Value (£) | 1. Log [ln(x)] | Yes | — | 6.785 | 1.381 | +0.23 | 0.47 | 0.0209 |
| Customer Monetary Value (£) | 2. Log1p [ln(1 + x)] | Yes | — | 6.787 | 1.377 | +0.24 | 0.44 | 0.0216 |
| Customer Monetary Value (£) | 3. Square Root [sqrt(x)] | Yes | — | 38.401 | 36.383 | +6.13 | 76.80 | 0.1847 |
| Customer Monetary Value (£) | 4. Cube Root [cbrt(x)] | Yes | — | 10.719 | 5.705 | +2.80 | 18.05 | 0.1137 |
| Customer Monetary Value (£) | 5. Box-Cox [(x^λ-1)/λ] | Yes | -0.0469 | 5.779 | 1.001 | -0.01 | 0.43 | 0.0135 |
| Customer Monetary Value (£) | 6. Yeo-Johnson | Yes | -0.0514 | 5.695 | 0.967 | -0.01 | 0.36 | 0.0135 |
| Customer Purchase Frequency (Orders) | 0. Raw (Untreated) | Yes | — | 6.217 | 12.626 | +12.00 | 239.03 | 0.3397 |
| Customer Purchase Frequency (Orders) | 1. Log [ln(x)] | Yes | — | 1.196 | 1.025 | +0.62 | -0.06 | 0.1548 |
| Customer Purchase Frequency (Orders) | 2. Log1p [ln(1 + x)] | Yes | — | 1.544 | 0.806 | +1.01 | 0.98 | 0.1494 |
| Customer Purchase Frequency (Orders) | 3. Square Root [sqrt(x)] | Yes | — | 2.102 | 1.342 | +3.02 | 18.44 | 0.2058 |
| Customer Purchase Frequency (Orders) | 4. Cube Root [cbrt(x)] | Yes | — | 1.586 | 0.616 | +1.83 | 6.36 | 0.1708 |
| Customer Purchase Frequency (Orders) | 5. Box-Cox [(x^λ-1)/λ] | Yes | -0.2779 | 0.917 | 0.705 | +0.10 | -1.06 | 0.1797 |
| Customer Purchase Frequency (Orders) | 6. Yeo-Johnson | Yes | -0.5451 | 0.975 | 0.315 | +0.17 | -1.12 | 0.1734 |
| Customer Recency (Days) | 0. Raw (Untreated) | Yes | — | 200.895 | 208.605 | +0.89 | -0.46 | 0.1949 |
| Customer Recency (Days) | 1. Log [ln(x)] | Yes | — | 4.428 | 1.594 | -0.55 | -0.61 | 0.1027 |
| Customer Recency (Days) | 2. Log1p [ln(1 + x)] | Yes | — | 4.470 | 1.530 | -0.45 | -0.85 | 0.1035 |
| Customer Recency (Days) | 3. Square Root [sqrt(x)] | Yes | — | 11.941 | 7.636 | +0.36 | -1.23 | 0.1245 |
| Customer Recency (Days) | 4. Cube Root [cbrt(x)] | Yes | — | 4.963 | 2.277 | +0.13 | -1.30 | 0.1045 |
| Customer Recency (Days) | 5. Box-Cox [(x^λ-1)/λ] | Yes | 0.1907 | 7.497 | 3.561 | -0.12 | -1.19 | 0.1052 |
| Customer Recency (Days) | 6. Yeo-Johnson | Yes | 0.1724 | 7.158 | 3.212 | -0.11 | -1.23 | 0.1062 |
| Customer Average Order Value (£) | 0. Raw (Untreated) | Yes | — | 358.118 | 468.991 | +12.33 | 241.24 | 0.2412 |
| Customer Average Order Value (£) | 1. Log [ln(x)] | Yes | — | 5.589 | 0.734 | -0.17 | 3.02 | 0.0395 |
| Customer Average Order Value (£) | 2. Log1p [ln(1 + x)] | Yes | — | 5.594 | 0.728 | -0.12 | 2.78 | 0.0390 |
| Customer Average Order Value (£) | 3. Square Root [sqrt(x)] | Yes | — | 17.501 | 7.200 | +3.21 | 25.05 | 0.1087 |
| Customer Average Order Value (£) | 4. Cube Root [cbrt(x)] | Yes | — | 6.638 | 1.694 | +1.75 | 9.68 | 0.0778 |
| Customer Average Order Value (£) | 5. Box-Cox [(x^λ-1)/λ] | Yes | 0.0371 | 6.222 | 0.901 | +0.03 | 2.86 | 0.0414 |
| Customer Average Order Value (£) | 6. Yeo-Johnson | Yes | 0.0267 | 6.041 | 0.845 | +0.02 | 2.70 | 0.0405 |
| Customer Total Quantity (Units) | 0. Raw (Untreated) | Yes | — | 1720.925 | 8558.011 | +23.32 | 748.18 | 0.4204 |
| Customer Total Quantity (Units) | 1. Log [ln(x)] | Yes | — | 6.189 | 1.492 | -0.04 | 0.83 | 0.0153 |
| Customer Total Quantity (Units) | 2. Log1p [ln(1 + x)] | Yes | — | 6.197 | 1.478 | +0.02 | 0.64 | 0.0130 |
| Customer Total Quantity (Units) | 3. Square Root [sqrt(x)] | Yes | — | 29.386 | 29.283 | +6.05 | 69.36 | 0.1827 |
| Customer Total Quantity (Units) | 4. Cube Root [cbrt(x)] | Yes | — | 8.917 | 4.982 | +2.82 | 17.64 | 0.1091 |
| Customer Total Quantity (Units) | 5. Box-Cox [(x^λ-1)/λ] | Yes | 0.0068 | 6.329 | 1.556 | +0.00 | 0.82 | 0.0149 |
| Customer Total Quantity (Units) | 6. Yeo-Johnson | Yes | -0.0044 | 6.107 | 1.438 | -0.00 | 0.64 | 0.0133 |
| Product Selling Price (£) | 0. Raw (Untreated) | Yes | — | 3.325 | 4.580 | +40.35 | 6428.44 | 0.2160 |
| Product Selling Price (£) | 1. Log [ln(x)] | Yes | — | 0.780 | 0.918 | -0.01 | -0.01 | 0.0673 |
| Product Selling Price (£) | 2. Log1p [ln(1 + x)] | Yes | — | 1.243 | 0.616 | +0.72 | 0.47 | 0.1040 |
| Product Selling Price (£) | 3. Square Root [sqrt(x)] | Yes | — | 1.640 | 0.797 | +1.99 | 16.72 | 0.1278 |
| Product Selling Price (£) | 4. Cube Root [cbrt(x)] | Yes | — | 1.359 | 0.425 | +1.03 | 3.25 | 0.1055 |
| Product Selling Price (£) | 5. Box-Cox [(x^λ-1)/λ] | Yes | 0.0049 | 0.783 | 0.921 | -0.00 | -0.01 | 0.0669 |
| Product Selling Price (£) | 6. Yeo-Johnson | Yes | -0.4472 | 0.907 | 0.337 | +0.06 | -0.60 | 0.0634 |
| Line Transaction Revenue (£) | 0. Raw (Untreated) | Yes | — | 18.977 | 61.349 | +30.44 | 1862.98 | 0.3940 |
| Line Transaction Revenue (£) | 1. Log [ln(x)] | Yes | — | 2.171 | 1.159 | +0.10 | 0.52 | 0.0648 |
| Line Transaction Revenue (£) | 2. Log1p [ln(1 + x)] | Yes | — | 2.347 | 0.996 | +0.53 | 0.87 | 0.0586 |
| Line Transaction Revenue (£) | 3. Square Root [sqrt(x)] | Yes | — | 3.527 | 2.557 | +4.77 | 52.11 | 0.1718 |
| Line Transaction Revenue (£) | 4. Cube Root [cbrt(x)] | Yes | — | 2.225 | 0.947 | +2.32 | 13.29 | 0.1174 |
| Line Transaction Revenue (£) | 5. Box-Cox [(x^λ-1)/λ] | Yes | -0.0246 | 2.099 | 1.098 | -0.00 | 0.40 | 0.0704 |
| Line Transaction Revenue (£) | 6. Yeo-Johnson | Yes | -0.1608 | 1.901 | 0.669 | +0.00 | -0.16 | 0.0716 |
| Invoice Transaction Revenue (£) | 0. Raw (Untreated) | Yes | — | 482.172 | 1091.851 | +18.45 | 608.17 | 0.3480 |
| Invoice Transaction Revenue (£) | 1. Log [ln(x)] | Yes | — | 5.513 | 1.225 | -0.92 | 2.78 | 0.0867 |
| Invoice Transaction Revenue (£) | 2. Log1p [ln(1 + x)] | Yes | — | 5.526 | 1.196 | -0.78 | 2.24 | 0.0813 |
| Invoice Transaction Revenue (£) | 3. Square Root [sqrt(x)] | Yes | — | 18.595 | 11.678 | +3.55 | 29.33 | 0.1421 |
| Invoice Transaction Revenue (£) | 4. Cube Root [cbrt(x)] | Yes | — | 6.777 | 2.633 | +1.64 | 8.42 | 0.0978 |
| Invoice Transaction Revenue (£) | 5. Box-Cox [(x^λ-1)/λ] | Yes | 0.1441 | 8.649 | 2.604 | +0.11 | 2.28 | 0.0631 |
| Invoice Transaction Revenue (£) | 6. Yeo-Johnson | Yes | 0.1311 | 8.300 | 2.394 | +0.09 | 2.10 | 0.0614 |
| Customer Order Fulfillment Ratio (0-1) | 0. Raw (Untreated) | Yes | — | 0.986 | 0.058 | -9.27 | 113.26 | 0.4047 |
| Customer Order Fulfillment Ratio (0-1) | 1. Log [ln(x)] | Yes | — | -0.020 | 0.205 | -37.07 | 1663.23 | 0.4606 |
| Customer Order Fulfillment Ratio (0-1) | 2. Log1p [ln(1 + x)] | Yes | — | 0.686 | 0.035 | -11.20 | 166.98 | 0.4141 |
| Customer Order Fulfillment Ratio (0-1) | 3. Square Root [sqrt(x)] | Yes | — | 0.992 | 0.039 | -14.00 | 267.03 | 0.4215 |
| Customer Order Fulfillment Ratio (0-1) | 4. Cube Root [cbrt(x)] | Yes | — | 0.995 | 0.032 | -17.75 | 425.83 | 0.4307 |
| Customer Order Fulfillment Ratio (0-1) | 5. Box-Cox [(x^λ-1)/λ] | Yes | 34.9166 | -0.004 | 0.008 | -1.92 | 2.64 | 0.3179 |
| Customer Order Fulfillment Ratio (0-1) | 6. Yeo-Johnson | Yes | 96.2066 | 782554509078593875419856896.000 | 281137852500451706926006272.000 | -1.65 | 1.45 | 0.3299 |

## 5. Production Integration & Data Leakage Note

- All `*_raw` columns remain preserved intact in `transactions_transformed.parquet` and `customers_transformed.parquet`.
- **Leakage Rule for Sprint 05:** `Box-Cox` and `Yeo-Johnson` MLE `λ` values reported above are exploratory full-corpus diagnostics; inside supervised modeling, fit `PowerTransformer` strictly on the **training fold only** inside a scikit-learn `Pipeline`.

# Sprint 04 (Part 03) — Missing-Value Investigation, Imputation Experiments & RetailPulse Handling Report

- **Generated (UTC):** `2026-12-17T05:14:01.475511+00:00`
- **Total Transaction Records Retained:** `1,003,340` (`100.00%` retained for transaction-level analytics)
- **Identified Customer Records:** `776,579` rows across `5,839` distinct accounts
- **Unidentified Guest Checkout Records (`CustomerID` Missing):** `226,761` rows (`22.60%`, `£2,575,278.90` net revenue)
- **Canonical `StockCode → Description` Dictionary:** `4,724` unique SKUs (`100.00%` deterministic validation recovery rate)

## 1. Missing-Value Audit Across Numerical & Categorical Features

| Feature Column | Feature Group | True Nulls | Placeholder Tokens | Effective Missing | Missing % | Severity Tier |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `customer_id` | Numerical | 226,761 | 0 | 226,761 | 22.6006% | High Missingness (>= 10%) |
| `cancelled_qty` | Numerical | 0 | 0 | 0 | 0.0000% | Complete (0.00%) |
| `country` | Categorical / Identifier | 0 | 0 | 0 | 0.0000% | Complete (0.00%) |
| `description` | Categorical / Identifier | 0 | 0 | 0 | 0.0000% | Complete (0.00%) |
| `invoice_date` | Datetime | 0 | 0 | 0 | 0.0000% | Complete (0.00%) |
| `invoice_month` | Numerical | 0 | 0 | 0 | 0.0000% | Complete (0.00%) |
| `invoice_no` | Categorical / Identifier | 0 | 0 | 0 | 0.0000% | Complete (0.00%) |
| `invoice_year` | Numerical | 0 | 0 | 0 | 0.0000% | Complete (0.00%) |
| `is_b2b_bulk_outlier` | Boolean Flag | 0 | 0 | 0 | 0.0000% | Complete (0.00%) |
| `is_cancellation` | Boolean Flag | 0 | 0 | 0 | 0.0000% | Complete (0.00%) |
| `is_extreme_price_outlier` | Boolean Flag | 0 | 0 | 0 | 0.0000% | Complete (0.00%) |
| `is_fully_cancelled` | Boolean Flag | 0 | 0 | 0 | 0.0000% | Complete (0.00%) |

## 2. Missingness Relationship Analysis (Is Missingness Related to Operational Variables?)

| Operational Segment | Total Rows | Missing CustomerID Rows | Missing Rate % | Segment Missing Revenue (£) | Share of Segment Revenue |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Geography: United Kingdom (Domestic) | 923,569 | 223,959 | 24.25% | £2,512,245.87 | 15.56% |
| Geography: International Export Markets | 79,771 | 2,802 | 3.51% | £63,033.03 | 2.28% |
| Order Type: Standard Positive Sales | 987,658 | 226,761 | 22.96% | £2,575,278.90 | 13.85% |
| Order Type: Returns & Cancellations | 15,682 | 0 | 0.00% | £0.00 | 0.00% |
| Volume Tier: Standard Retail Lines | 930,757 | 221,584 | 23.81% | £1,763,968.08 | 16.92% |
| Volume Tier: B2B Bulk Outlier Lines | 72,583 | 5,177 | 7.13% | £811,310.82 | 9.56% |

## 3. Numerical Imputation Strategy Benchmark (Mean vs. Median vs. Constant vs. KNN)

| Imputation Strategy | Masked MAE (£) | Masked RMSE (£) | Resulting Mean | Resulting Median | SD Retention % | KS Shift | Analytical Assessment |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **0. Ground Truth (Complete Reference)** | 0.0000 | 0.0000 | 3.3338 | 2.1000 | 100.00% | 0.0000 | Original unmasked empirical distribution. |
| **1. Mean Imputation** | 2.2748 | 3.1577 | 3.3451 | 2.5100 | 96.93% | 0.0654 | Unbiased mean but distorted by right-tail prices and artificially shrinks SD. |
| **2. Median Imputation** | 2.0373 | 3.3512 | 3.2252 | 2.1000 | 97.37% | 0.0477 | Preserves exact median but creates artificial point-mass spike and compresses variance. |
| **3. Constant Imputation (0.0)** | 3.2283 | 4.5144 | 3.0231 | 1.9500 | 100.04% | 0.0963 | Introduces artificial zero-mass spike; severely distorts both mean and variance. |
| **4. KNN Imputation (k=5, distance)** | 0.0205 | 0.1818 | 3.3354 | 2.1000 | 100.04% | 0.0021 | Lowest RMSE & minimal KS shift; leverages multivariate quantity/revenue structure. |

## 4. Documented RetailPulse Missing-Value Handling Decisions

| Feature / Entity | Missingness Pattern | Selected Production Strategy | Rationale & Safeguard |
| :--- | :--- | :--- | :--- |
| **`customer_id`** (`~23.6%` missing) | MAR / Structural POS Guest Checkout (heavily concentrated in UK domestic POS and return lines) | **Do NOT invent or impute IDs.** Preserve nullable `Int64` `<NA>`, add binary indicator `is_missing_customer_id`, and assign categorical label `UNIDENTIFIED_GUEST`. | Mode-imputing `customer_id` would merge `226,761` guest rows (`£2,575,278.90`) onto account `17841`, fabricating a false super-customer. |
| **Transaction-Level Tables** | Includes both identified & guest checkouts | **Retain 100% of records** (`transactions_missing_treated.parquet`). | Guest checkouts represent genuine store revenue, basket composition, and SKU demand. |
| **Customer-Level Feature Tables** | Requires valid longitudinal account identity | **Strictly exclude `is_missing_customer_id == True`** (`customers_missing_treated.parquet` has `0` missing IDs). | Prevents anonymous POS tickets from polluting RFM, churn, and CLV models. |
| **`description`** | Residual 'UNKNOWN' / unmapped labels | **Deterministic `StockCode → Description` lookup recovery**, with fallback 'UNMAPPED_PRODUCT' + `is_description_recovered` flag. | Recovers canonical SKU names using exact product codes (`100.00%` validation accuracy) without heuristic guessing. |
| **Numerical Features** | Complete (`0.00%` missing) in cleaned corpus; potential future nulls at inference | **KNN Imputation (`k=5`, distance-weighted)** for continuous predictors + missingness indicator flag. | Achieves lowest RMSE and highest variance preservation (`SD retention > 98%`) without mean/median point-mass spikes. |

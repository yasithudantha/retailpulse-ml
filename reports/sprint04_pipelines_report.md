# Sprint 04 (Part 10) — Scikit-Learn Preprocessing Pipelines & Joblib Manifest

- **Generated (UTC):** `2026-12-17T14:31:27.964554+00:00`
- **Environment:** `scikit-learn 1.9.1`, `joblib 1.6.0`, `pandas 3.1.2`, `numpy 2.4.6`
- **Customer Split Policy:** `80/20 stratified by monetary quartile (random_state=42)`
- **Transaction Split Policy:** `Chronological 80/20 split (train max invoice_date=2011-09-09T16:13:00)`
- **All Pipelines Passed Verification:** `True` (`7/7` saved)
- **End-to-End Model Smoke Test:** `passed=True`, test accuracy=`0.9914` (High-Monetary median split sanity check)
- **Leakage Guard:** Sprint 05 supervised CV must call build_*_preprocessing_pipeline() unfitted inside each training fold.

## 1. Saved Pipelines Verification & Joblib Summary

| Pipeline | Fit Rows | Dims (In->Out) | Clean | NaN/None | Unseen Cat | Outlier | Names | Joblib | Delta | Size |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: |
| **customer_linear_pipeline** | 4,671 | 7->12 | PASS | PASS | PASS | PASS | PASS | PASS | 0.0e+00 | 2.84 KB |
| **customer_distance_pipeline** | 4,671 | 7->12 | PASS | PASS | PASS | PASS | PASS | PASS | 0.0e+00 | 2.90 KB |
| **customer_tree_pipeline** | 4,671 | 7->7 | PASS | PASS | PASS | PASS | PASS | PASS | 0.0e+00 | 1.78 KB |
| **customer_kmeans_magnitude_pipeline** | 4,671 | 3->3 | PASS | PASS | PASS | PASS | PASS | PASS | 0.0e+00 | 1.59 KB |
| **customer_kmeans_personas_pipeline** | 4,671 | 3->3 | PASS | PASS | PASS | PASS | PASS | PASS | 0.0e+00 | 1.62 KB |
| **transaction_linear_pipeline** | 802,672 | 8->15 | PASS | PASS | PASS | PASS | PASS | PASS | 0.0e+00 | 2.96 KB |
| **transaction_tree_pipeline** | 802,672 | 8->8 | PASS | PASS | PASS | PASS | PASS | PASS | 0.0e+00 | 2.13 KB |

## 2. Verified Output Feature Names

- **`customer_linear_pipeline` (12 cols):** `['recency__recency_days', 'frequency__purchase_frequency', 'monetary__monetary_value_gbp', 'aov__aov_gbp', 'country__primary_country_France', 'country__primary_country_Germany', 'country__primary_country_United Kingdom', 'country__primary_country_infrequent_sklearn', 'weekday_cyc__last_weekday_sin', 'weekday_cyc__last_weekday_cos', 'month_cyc__last_month_sin', 'month_cyc__last_month_cos']`
- **`customer_distance_pipeline` (12 cols):** `['recency__recency_days', 'frequency__purchase_frequency', 'monetary__monetary_value_gbp', 'aov__aov_gbp', 'country__primary_country_France', 'country__primary_country_Germany', 'country__primary_country_United Kingdom', 'country__primary_country_infrequent_sklearn', 'weekday_cyc__last_weekday_sin', 'weekday_cyc__last_weekday_cos', 'month_cyc__last_month_sin', 'month_cyc__last_month_cos']`
- **`customer_tree_pipeline` (7 cols):** `['numeric_raw__recency_days', 'numeric_raw__purchase_frequency', 'numeric_raw__monetary_value_gbp', 'numeric_raw__aov_gbp', 'country__primary_country_freq', 'temporal_raw__last_weekday', 'temporal_raw__last_month']`
- **`customer_kmeans_magnitude_pipeline` (3 cols):** `['recency__recency_days', 'frequency__purchase_frequency', 'monetary__monetary_value_gbp']`
- **`customer_kmeans_personas_pipeline` (3 cols):** `['recency__recency_days', 'frequency__purchase_frequency', 'monetary__monetary_value_gbp']`
- **`transaction_linear_pipeline` (15 cols):** `['quantity__net_quantity_raw', 'unit_price__unit_price_raw', 'flags__is_return_flag', 'flags__is_non_merchandise', 'country__country_norm_France', 'country__country_norm_Germany', 'country__country_norm_Ireland', 'country__country_norm_United Kingdom', 'country__country_norm_infrequent_sklearn', 'weekday_cyc__fs_weekday_sin', 'weekday_cyc__fs_weekday_cos', 'month_cyc__fs_month_sin', 'month_cyc__fs_month_cos', 'hour_cyc__fs_hour_sin', 'hour_cyc__fs_hour_cos']`
- **`transaction_tree_pipeline` (8 cols):** `['numeric_raw__net_quantity_raw', 'numeric_raw__unit_price_raw', 'flags__is_return_flag', 'flags__is_non_merchandise', 'country__country_norm_freq', 'temporal_raw__fs_weekday', 'temporal_raw__fs_month', 'temporal_raw__fs_hour']`

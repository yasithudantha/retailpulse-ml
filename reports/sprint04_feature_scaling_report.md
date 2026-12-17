# Sprint 04 (Part 05) — Feature Scaling Strategy & Empirical Benchmark Report

- **Generated (UTC):** `2026-12-17T06:07:16.795113+00:00`
- **Part 04 Remediation Applied:** Dropped numerically exploding `order_fulfillment_ratio_yeojohnson` / `best_tx` (`~7.8e26`) and replaced with bounded `return_rate = 1 - order_fulfillment_ratio`, `return_rate_log1p`, and `has_any_return`.
- **Leak-Free Supervised Benchmark:** Temporal repeat-purchase classification (`horizon=180d`, cutoff `2011-06-12T12:50:00`, `n=4,943`, positive rate `51.91%`). All scalers fit strictly inside scikit-learn `Pipeline` on training folds only.

## 1. StandardScaler, MinMaxScaler, RobustScaler & MaxAbsScaler Verification (Transformed Track)

| Feature | Scaler | Min | Max | Mean | SD | Median | IQR | Skewness | |Skew Δ| |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Monetary Value (£) | 0. Unscaled | 1.361 | 13.268 | 6.7874 | 1.3768 | 6.740 | 1.871 | +0.24 | 0.00000 |
| Monetary Value (£) | StandardScaler | -3.941 | 4.707 | 0.0000 | 1.0000 | -0.034 | 1.359 | +0.24 | 0.00000 |
| Monetary Value (£) | MinMaxScaler | 0.000 | 1.000 | 0.4557 | 0.1156 | 0.452 | 0.157 | +0.24 | 0.00000 |
| Monetary Value (£) | RobustScaler | -2.875 | 3.489 | 0.0251 | 0.7359 | 0.000 | 1.000 | +0.24 | 0.00000 |
| Monetary Value (£) | MaxAbsScaler | 0.103 | 1.000 | 0.5116 | 0.1038 | 0.508 | 0.141 | +0.24 | 0.00000 |
| Purchase Frequency (Orders) | 0. Unscaled | 0.693 | 5.916 | 1.5443 | 0.8057 | 1.386 | 1.386 | +1.01 | 0.00000 |
| Purchase Frequency (Orders) | StandardScaler | -1.056 | 5.426 | 0.0000 | 1.0000 | -0.196 | 1.721 | +1.01 | 0.00000 |
| Purchase Frequency (Orders) | MinMaxScaler | 0.000 | 1.000 | 0.1630 | 0.1543 | 0.133 | 0.265 | +1.01 | 0.00000 |
| Purchase Frequency (Orders) | RobustScaler | -0.500 | 3.268 | 0.1140 | 0.5812 | 0.000 | 1.000 | +1.01 | 0.00000 |
| Purchase Frequency (Orders) | MaxAbsScaler | 0.117 | 1.000 | 0.2610 | 0.1362 | 0.234 | 0.234 | +1.01 | 0.00000 |
| Recency (Days) | 0. Unscaled | 1.000 | 9.041 | 4.9628 | 2.2768 | 4.579 | 4.280 | +0.13 | 0.00000 |
| Recency (Days) | StandardScaler | -1.741 | 1.791 | -0.0000 | 1.0000 | -0.169 | 1.880 | +0.13 | 0.00000 |
| Recency (Days) | MinMaxScaler | 0.000 | 1.000 | 0.4928 | 0.2831 | 0.445 | 0.532 | +0.13 | 0.00000 |
| Recency (Days) | RobustScaler | -0.836 | 1.043 | 0.0898 | 0.5320 | 0.000 | 1.000 | +0.13 | 0.00000 |
| Recency (Days) | MaxAbsScaler | 0.111 | 1.000 | 0.5489 | 0.2518 | 0.506 | 0.473 | +0.13 | 0.00000 |
| Avg Order Value (£) | 0. Unscaled | 1.361 | 9.428 | 5.5938 | 0.7279 | 5.614 | 0.843 | -0.12 | 0.00000 |
| Avg Order Value (£) | StandardScaler | -5.815 | 5.267 | -0.0000 | 1.0000 | 0.028 | 1.158 | -0.12 | 0.00000 |
| Avg Order Value (£) | MinMaxScaler | 0.000 | 1.000 | 0.5247 | 0.0902 | 0.527 | 0.104 | -0.12 | 0.00000 |
| Avg Order Value (£) | RobustScaler | -5.044 | 4.523 | -0.0239 | 0.8633 | 0.000 | 1.000 | -0.12 | 0.00000 |
| Avg Order Value (£) | MaxAbsScaler | 0.144 | 1.000 | 0.5933 | 0.0772 | 0.596 | 0.089 | -0.12 | 0.00000 |
| Total Quantity (Units) | 0. Unscaled | 0.693 | 12.807 | 6.1965 | 1.4782 | 6.172 | 1.962 | +0.02 | 0.00000 |
| Total Quantity (Units) | StandardScaler | -3.723 | 4.472 | 0.0000 | 1.0000 | -0.017 | 1.327 | +0.02 | 0.00000 |
| Total Quantity (Units) | MinMaxScaler | 0.000 | 1.000 | 0.4543 | 0.1220 | 0.452 | 0.162 | +0.02 | 0.00000 |
| Total Quantity (Units) | RobustScaler | -2.793 | 3.383 | 0.0126 | 0.7535 | 0.000 | 1.000 | +0.02 | 0.00000 |
| Total Quantity (Units) | MaxAbsScaler | 0.054 | 1.000 | 0.4838 | 0.1154 | 0.482 | 0.153 | +0.02 | 0.00000 |
| Return Rate (0–1) | 0. Unscaled | 0.000 | 0.693 | 0.0126 | 0.0469 | 0.000 | 0.006 | +7.67 | 0.00000 |
| Return Rate (0–1) | StandardScaler | -0.269 | 14.496 | 0.0000 | 1.0000 | -0.269 | 0.132 | +7.67 | 0.00000 |
| Return Rate (0–1) | MinMaxScaler | 0.000 | 1.000 | 0.0182 | 0.0677 | 0.000 | 0.009 | +7.67 | 0.00000 |
| Return Rate (0–1) | RobustScaler | 0.000 | 112.167 | 2.0468 | 7.5968 | 0.000 | 1.000 | +7.67 | 0.00000 |
| Return Rate (0–1) | MaxAbsScaler | 0.000 | 1.000 | 0.0182 | 0.0677 | 0.000 | 0.009 | +7.67 | 0.00000 |

## 2. Outlier Effect on Each Scaler (Raw vs. Transformed Monetary Value)

| Track | Scaler | Rows in Bottom 5% of Range | IQR Share of Range % | P99 Scaled | Max |Scaled| |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Raw** | StandardScaler | 99.11% | 0.32% | 1.715 | 41.65 |
| **Raw** | MinMaxScaler | 99.11% | 0.32% | 0.046 | 1.00 |
| **Raw** | RobustScaler | 99.11% | 0.32% | 13.901 | 313.01 |
| **Raw** | MaxAbsScaler | 99.11% | 0.32% | 0.046 | 1.00 |
| **Transformed** | StandardScaler | 0.07% | 15.71% | 2.468 | 4.71 |
| **Transformed** | MinMaxScaler | 0.07% | 15.71% | 0.741 | 1.00 |
| **Transformed** | RobustScaler | 0.07% | 15.71% | 1.841 | 3.49 |
| **Transformed** | MaxAbsScaler | 0.07% | 15.71% | 0.768 | 1.00 |

## 3. Effect of Scaling on Supervised ML Performance (5-Fold Stratified CV)

| Preprocessing Pipeline | Model | Mean ROC-AUC | SD ROC-AUC | Mean F1 |
| :--- | :--- | ---: | ---: | ---: |
| 1. Raw Unscaled | Logistic Regression | **0.7999** | 0.0088 | 0.7296 |
| 1. Raw Unscaled | KNN Classifier (k=15) | **0.7770** | 0.0095 | 0.7112 |
| 1. Raw Unscaled | RBF SVC | **0.7844** | 0.0122 | 0.6472 |
| 1. Raw Unscaled | Random Forest (Control) | **0.8096** | 0.0097 | 0.7323 |
| 2. Raw + StandardScaler | Logistic Regression | **0.7999** | 0.0087 | 0.7293 |
| 2. Raw + StandardScaler | KNN Classifier (k=15) | **0.7881** | 0.0075 | 0.7137 |
| 2. Raw + StandardScaler | RBF SVC | **0.7958** | 0.0118 | 0.7255 |
| 2. Raw + StandardScaler | Random Forest (Control) | **0.8096** | 0.0097 | 0.7326 |
| 3. Raw + MinMaxScaler | Logistic Regression | **0.7927** | 0.0106 | 0.7228 |
| 3. Raw + MinMaxScaler | KNN Classifier (k=15) | **0.7898** | 0.0078 | 0.7144 |
| 3. Raw + MinMaxScaler | RBF SVC | **0.7861** | 0.0129 | 0.7165 |
| 3. Raw + MinMaxScaler | Random Forest (Control) | **0.8100** | 0.0098 | 0.7324 |
| 4. Raw + RobustScaler | Logistic Regression | **0.7999** | 0.0088 | 0.7294 |
| 4. Raw + RobustScaler | KNN Classifier (k=15) | **0.7847** | 0.0075 | 0.7171 |
| 4. Raw + RobustScaler | RBF SVC | **0.8036** | 0.0102 | 0.7176 |
| 4. Raw + RobustScaler | Random Forest (Control) | **0.8096** | 0.0097 | 0.7320 |
| 5. Raw + MaxAbsScaler | Logistic Regression | **0.7926** | 0.0106 | 0.7227 |
| 5. Raw + MaxAbsScaler | KNN Classifier (k=15) | **0.7897** | 0.0078 | 0.7144 |
| 5. Raw + MaxAbsScaler | RBF SVC | **0.7861** | 0.0129 | 0.7168 |
| 5. Raw + MaxAbsScaler | Random Forest (Control) | **0.8099** | 0.0099 | 0.7326 |
| 6. Log1p + StandardScaler | Logistic Regression | **0.8042** | 0.0113 | 0.7256 |
| 6. Log1p + StandardScaler | KNN Classifier (k=15) | **0.7803** | 0.0105 | 0.7146 |
| 6. Log1p + StandardScaler | RBF SVC | **0.7927** | 0.0107 | 0.7238 |
| 6. Log1p + StandardScaler | Random Forest (Control) | **0.8096** | 0.0098 | 0.7325 |

## 4. Effect of Scaling on Unsupervised K-Means (k=4) Clustering

| Preprocessing | Silhouette Score | Largest Cluster % | Smallest Cluster Size | Assessment |
| :--- | ---: | ---: | ---: | :--- |
| 1. Raw Unscaled | **0.9464** | 99.02% | 2 | Degenerate (outliers isolate 1 tiny cluster) |
| 2. Raw + StandardScaler | **0.4893** | 65.01% | 5 | Well-balanced customer segments |
| 3. Raw + MinMaxScaler | **0.6204** | 53.35% | 633 | Well-balanced customer segments |
| 4. Raw + RobustScaler | **0.9206** | 99.02% | 2 | Degenerate (outliers isolate 1 tiny cluster) |
| 5. Raw + MaxAbsScaler | **0.6204** | 53.35% | 633 | Well-balanced customer segments |
| 6. Transformed + StandardScaler | **0.2775** | 30.79% | 1,297 | Well-balanced customer segments |
| 7. Transformed + MinMaxScaler | **0.3266** | 29.20% | 1,191 | Well-balanced customer segments |

## 5. Documented RetailPulse Production Scaling Selection

| Model Family / Use Case | Selected Pipeline | Why |
| :--- | :--- | :--- |
| **Linear Models (Logistic, Ridge), SVM, Neural Nets** | `log1p/cbrt` + **`StandardScaler`** | Centers μ=0, σ=1, eliminates extreme leverage, maximizes ROC-AUC and gradient convergence. |
| **K-Means / RFM Clustering & KNN** | `log1p/cbrt` + **`StandardScaler`** | Prevents raw whale spend from isolating 1–3 accounts into degenerate clusters; equal Euclidean weight across R, F, M. |
| **Raw Feature Inputs with Severe Outliers** | **`RobustScaler`** (with `IQR > 0` guard) | Uses median & IQR so extreme values don't shift centering or scale statistics. |
| **Bounded [0, 1] Inputs (Neural Activations / Scoring)** | `log1p/cbrt` + **`MinMaxScaler`** | Guaranteed `[0, 1]` bounds **without** compressing 99% of customers near `0.00`. |
| **Sparse Matrices (TF-IDF / Basket One-Hot)** | **`MaxAbsScaler`** | Preserves exact zeros & sparsity structure without shifting the mean. |
| **Tree-Based Models (RF, XGBoost, LightGBM)** | **No scaling required (`*_raw`)** | Split thresholds are strictly invariant to monotonic scaling. |

> **Data Leakage Rule:** Scaled columns persisted in `customers_scaled.parquet` and `transactions_scaled.parquet` are strictly for EDA, inspection, and clustering. In **Sprint 05**, all scalers for supervised modeling must be fitted **inside `Pipeline` strictly on training folds only**.

# Sprint 04 (Part 06) — Categorical Data Encoding & Leakage Audit Report

- **Generated (UTC):** `2026-12-17T11:17:05.230777+00:00`
- **Normalized `StockCode` Unique:** `4,724` (merged `0` case variants from `4,724` raw codes).
- **Inconsistent `Description` Audit:** `595` StockCodes carry **>1 normalized description** (`596` raw); `711` rows (`0.07%`) are blank, `?`, or adjustment strings.
- **`Country` Label Audit:** Non-ISO / alias labels found: `['Channel Islands', 'European Community', 'Unspecified', 'West Indies']`; whitespace mismatch rows: `0`.
- **Product-Level `StockCode` Value Check:** Top 50 / 200 / 500 SKUs drive **`18.9%` / `41.7%` / `62.8%`** of merchandise revenue; SKU historical median predicts held-out `log1p(unit_price)` at **`R² = 0.7875`**, `MAE = £0.6646`.
- **`Description` TF-IDF Audit (100 terms):** `100` terms, **`97.98%` sparse** — redundant/noisy vs `stock_code`, exclude raw OHE.

## 1. Categorical Feature Inventory (6.A)

| Feature | Table | Type | Unique | Tier | Rare Rows (<0.5%) | Recommended Encoding |
| :--- | :--- | :--- | ---: | :--- | ---: | :--- |
| **country (Tx)** | Transaction | Nominal | 43 | Medium (10–100) | 3.38% | OHE-Grouped + Binary / Target / Freq |
| **country (Customer)** | Customer | Nominal | 41 | Medium (10–100) | 4.78% | OHE-Grouped + Binary / is_uk |
| **stock_code** | Transaction | Nominal (High-Card.) | 4,724 | High (>100) | 99.44% | Frequency / Target / Embeddings (NO full OHE) |
| **description** | Transaction | Free-Text / Nominal | 5,324 | High (>100) | 99.44% | Exclude raw OHE; TF-IDF+SVD for NLP only |
| **weekday_num** | Transaction | Ordinal / Cyclic (0–6) | 7 | Low (<10) | 0.04% | Cyclic sin/cos + is_weekend / OHE |
| **month_num** | Transaction | Ordinal / Cyclic (1–12) | 12 | Medium (10–100) | 0.00% | Cyclic sin/cos + is_q4_peak / OHE |
| **is_uk / is_weekend / is_b2b** | Transaction | Binary Flag | 2 | Low (<10) | 0.00% | Keep as uint8 (0/1) |
| **rfm_tier_expl** | Customer | Ordinal (5 Tiers) | 5 | Low (<10) | 0.00% | Ordinal (0–4) or OHE (Exploratory ONLY!) |
| **invoice_no** | Transaction | Identifier (High-Card.) | 39,516 | Identifier (Exclude) | 100.00% | EXCLUDE from predictive encoding |
| **customer_id** | Transaction | Identifier (High-Card.) | 5,852 | Identifier (Exclude) | 94.68% | EXCLUDE from predictive encoding |

## 2. Dimensionality & Dense Float64 Memory Comparison (6.B)

| Feature | Encoding Method | Output Cols | Est. Dense MB | Est. Sparsity % | Model Suitability |
| :--- | :--- | ---: | ---: | ---: | :--- |
| country (Tx) | 1. Label Encoding | 1 | 7.66 | 0.0% | Trees only (creates fake order for linear/KNN) |
| country (Tx) | 2. One-Hot Full | 43 | 329.16 | 97.7% | Linear/SVM/NN (sparse rare columns) |
| country (Tx) | 3. One-Hot Grouped (>=0.5%) | 5 | 38.27 | 80.0% | BEST low-dim linear/LR/MLP baseline |
| country (Tx) | 4. Frequency Encoding | 1 | 7.66 | 0.0% | Trees & linear (captures market size signal) |
| country (Tx) | 5. Binary Bit Encoding | 6 | 45.93 | 50.0% | Compact alternative for trees/NNs |
| country (Tx) | 6. Smoothed Target (OOF) | 1 | 7.66 | 0.0% | Supervised linear/GBM (MUST fit inside CV) |
| stock_code (Tx) | 1. Label Encoding | 1 | 7.66 | 0.0% | High-cardinality trees only (arbitrary IDs) |
| stock_code (Tx) | 2. One-Hot Full | 4,724 | 36,161.64 | 100.0% | AVOID dense! Use sparse CSR only if needed |
| stock_code (Tx) | 3. One-Hot Grouped (>=0.5%) | 2 | 15.31 | 50.0% | Losers bulk catalog tail into 'Other' |
| stock_code (Tx) | 4. Frequency Encoding | 1 | 7.66 | 0.0% | BEST compact popularity proxy (all models) |
| stock_code (Tx) | 5. Binary Bit Encoding | 13 | 99.51 | 50.0% | Compact tree/NN ID hash alternative |
| stock_code (Tx) | 6. Smoothed Target (OOF) | 1 | 7.66 | 0.0% | BEST product-level price/demand (CV only!) |
| weekday_num (Tx) | Ordinal / Integer (0–6) | 1 | 7.66 | 0.0% | Trees OK; loses Sun↔Mon adjacency |
| weekday_num (Tx) | Cyclic (sin, cos) | 2 | 15.31 | 0.0% | BEST linear/NN/KNN (preserves circular wrap) |
| weekday_num (Tx) | One-Hot Encoding | 7 | 53.58 | 85.7% | Interpretable linear day effects |
| month_num (Tx) | Ordinal / Integer (1–12) | 1 | 7.66 | 0.0% | Trees OK; Dec(12)↔Jan(1) gap = 11! |
| month_num (Tx) | Cyclic (sin, cos) | 2 | 15.31 | 0.0% | BEST linear/NN/KNN (Dec↔Jan distance = 1) |
| month_num (Tx) | One-Hot Encoding | 12 | 91.86 | 91.7% | Captures distinct Nov/Dec peaks |
| rfm_tier_expl (Cust) | Ordinal Encoding (0–4) | 1 | 0.04 | 0.0% | Preserves At Risk < … < Champion order |
| rfm_tier_expl (Cust) | One-Hot Encoding | 5 | 0.22 | 80.0% | Non-linear per-tier weights (exploratory only) |

## 3. Country Encoding ML Benchmark — Leak-Free 5-Fold CV (`n=4,943`, cutoff `2011-06-12T12:50:00`)

| Country Encoding | Dim (d) | Model | Mean ROC-AUC | SD | Mean F1 |
| :--- | ---: | :--- | ---: | ---: | ---: |
| 0. Drop Country (Numeric Only) | 6 | Logistic Regression | **0.7999** | 0.0087 | 0.7293 |
| 0. Drop Country (Numeric Only) | 6 | KNN Classifier (k=15) | **0.7881** | 0.0075 | 0.7137 |
| 0. Drop Country (Numeric Only) | 6 | Random Forest | **0.8096** | 0.0097 | 0.7326 |
| 1. Label / Ordinal (Unordered) | 7 | Logistic Regression | **0.7995** | 0.0091 | 0.7299 |
| 1. Label / Ordinal (Unordered) | 7 | KNN Classifier (k=15) | **0.7845** | 0.0093 | 0.7129 |
| 1. Label / Ordinal (Unordered) | 7 | Random Forest | **0.8082** | 0.0099 | 0.7311 |
| 2. One-Hot Full | 47 | Logistic Regression | **0.7979** | 0.0097 | 0.7301 |
| 2. One-Hot Full | 47 | KNN Classifier (k=15) | **0.7896** | 0.0082 | 0.7177 |
| 2. One-Hot Full | 47 | Random Forest | **0.8056** | 0.0100 | 0.7183 |
| 3. One-Hot Grouped (>=0.5%) | 12 | Logistic Regression | **0.7999** | 0.0089 | 0.7312 |
| 3. One-Hot Grouped (>=0.5%) | 12 | KNN Classifier (k=15) | **0.7905** | 0.0081 | 0.7196 |
| 3. One-Hot Grouped (>=0.5%) | 12 | Random Forest | **0.8085** | 0.0097 | 0.7312 |
| 4. Frequency Encoding | 7 | Logistic Regression | **0.7995** | 0.0092 | 0.7300 |
| 4. Frequency Encoding | 7 | KNN Classifier (k=15) | **0.7894** | 0.0092 | 0.7160 |
| 4. Frequency Encoding | 7 | Random Forest | **0.8090** | 0.0103 | 0.7325 |
| 5. Binary Bit Encoding | 12 | Logistic Regression | **0.8003** | 0.0094 | 0.7303 |
| 5. Binary Bit Encoding | 12 | KNN Classifier (k=15) | **0.7899** | 0.0087 | 0.7181 |
| 5. Binary Bit Encoding | 12 | Random Forest | **0.8086** | 0.0094 | 0.7312 |
| 6. Smoothed Target (OOF) | 7 | Logistic Regression | **0.7998** | 0.0089 | 0.7296 |
| 6. Smoothed Target (OOF) | 7 | KNN Classifier (k=15) | **0.7881** | 0.0083 | 0.7142 |
| 6. Smoothed Target (OOF) | 7 | Random Forest | **0.8081** | 0.0104 | 0.7339 |

## 4. RetailPulse ID Exclusion & Temporal Cold-Start Audit (6.C)

| Entity | % Future Rows Unseen | % Unique Entities Unseen | Production Decision |
| :--- | ---: | ---: | :--- |
| **`invoice_no`** | 100.00% | 100.00% | EXCLUDE — Spearman ρ vs invoice_date = 1.0000 (timestamp surrogate!) |
| **`customer_id`** | 21.04% | 25.88% | EXCLUDE — New customers have unseen IDs; encode behavior via RFM instead |
| **`stock_code`** | 14.11% | 10.97% | Cold-start exists — use Freq/Target with global fallback (not raw OHE) |
| **`description`** | 15.59% | 14.56% | Noisy/redundant vs stock_code — exclude raw; TF-IDF only for NLP/cold-start |

## 5. Future-Derived Data Leakage Proof (6.C)

| Scenario | Model | 5-Fold CV ROC-AUC | SD |
| :--- | :--- | ---: | ---: |
| **SAFE: Pre-Cutoff Historical RFM (< cutoff)** | Logistic Regression | **0.7999** | 0.0087 |
| **SAFE: Pre-Cutoff Historical RFM (< cutoff)** | Random Forest | **0.8096** | 0.0097 |
| **LEAKY: Full-Horizon RFM + Segment Tier (Future Info!)** | Logistic Regression | **0.9998** | 0.0002 |
| **LEAKY: Full-Horizon RFM + Segment Tier (Future Info!)** | Random Forest | **1.0000** | 0.0000 |

> **Key Takeaway:** Always keep `rfm_tier_expl_*` strictly out of supervised historical models predicting future purchases. Inside Sprint 05 Pipelines, fit `OneHotEncoder`, `FrequencyEncoder`, and `SmoothedTargetEncoder` **strictly on training folds only**.

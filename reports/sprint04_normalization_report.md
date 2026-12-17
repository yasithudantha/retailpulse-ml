# Sprint 04 (Part 07) — Normalization Experiments & Distance Geometry Report

- **Generated (UTC):** `2026-12-17T11:26:42.470888+00:00`
- **Exact L2–Cosine Identity Check:** `||L2(u) − L2(v)||² == 2(1 − cos(u,v))` across `79,800` customer pairs — **max absolute error = `1.78e-15`**.
- **Core Distinction:** `MinMaxScaler`/`StandardScaler` normalize **columns** across samples (fit on train fold only). `Normalizer(l1/l2/max)` normalizes **rows** independently to unit norm (stateless, zero cross-row leakage).

## 1. Row-Norm Verification & RFM Vector Energy Share (7.A)

| Representation | Type | L1 [min,max] | L2 [min,max] | Max [min,max] | Recency % | Freq % | Monetary % |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: |
| **1. Raw RFM (Unnormalized)** | Unnormalized Baseline | [52.67, 578554.68] | [37.24, 578408.66] | [30.00, 578408.64] | 23.7% | 0.3% | 76.0% |
| **2. Raw + MinMaxScaler (Col-wise!)** | Column-wise Scaler | [0.00, 1.45] | [0.00, 1.10] | [0.00, 1.00] | 79.9% | 15.6% | 4.5% |
| **3. Raw + L1 Normalizer** | Row-wise Normalizer | [1.00, 1.00] | [0.68, 1.00] | [0.50, 1.00] | 23.7% | 0.3% | 76.0% |
| **4. Raw + L2 Normalizer** | Row-wise Normalizer | [1.00, 1.48] | [1.00, 1.00] | [0.71, 1.00] | 23.7% | 0.3% | 76.0% |
| **5. Raw + Max Normalizer** | Row-wise Normalizer | [1.00, 2.02] | [1.00, 1.41] | [1.00, 1.00] | 23.7% | 0.3% | 76.0% |
| **6. Tx + StandardScaler (Col-wise)** | Column-wise Scaler | [0.14, 11.19] | [0.09, 7.01] | [0.08, 5.43] | 38.8% | 31.2% | 30.0% |
| **7. Tx + Std + L1 Normalizer** | Row-wise Normalizer | [1.00, 1.00] | [0.58, 0.95] | [0.33, 0.95] | 38.8% | 31.2% | 30.0% |
| **8. Tx + Std + L2 Normalizer** | Row-wise Normalizer | [1.05, 1.73] | [1.00, 1.00] | [0.58, 1.00] | 38.8% | 31.2% | 30.0% |
| **9. Tx + Std + Max Normalizer** | Row-wise Normalizer | [1.06, 2.99] | [1.00, 1.73] | [1.00, 1.00] | 38.8% | 31.2% | 30.0% |

## 2. Representative Customer-Pair Distances Before & After Normalization (7.B)

| Customer Pair | Cust A (R,F,M) | Cust B (R,F,M) | Raw Euc | Tx+Std Euc | Raw+L2 Euc | Tx+Std+L2 Euc | Cos Sim (Tx+Std) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Small Active vs Whale Active** | R=26d, F=3, £334 | R=1d, F=145, £578,409 | 578,075.1 | 7.070 | 0.078 | 1.643 | -0.350 |
| **Small Active vs Churned 1-Order** | R=26d, F=3, £334 | R=565d, F=1, £10,877 | 10,557.4 | 3.546 | 0.027 | 1.900 | -0.805 |
| **Median Buyer vs Whale Active** | R=241d, F=2, £845 | R=1d, F=145, £578,409 | 577,563.8 | 7.139 | 0.277 | 1.830 | -0.675 |
| **Median Buyer vs Churned 1-Order** | R=241d, F=2, £845 | R=565d, F=1, £10,877 | 10,037.6 | 2.122 | 0.225 | 0.823 | +0.662 |

## 3. Customer K-Means (k=4) Clustering Evaluation (7.B)

| Representation | Sil (Euc) | Sil (Cos) | Calinski-H | Davies-B | Largest % | Smallest n | Assessment |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **1. Raw RFM (Unnormalized)** | 0.9387 | -0.5127 | 18,044.7 | 0.4008 | 98.72% | 2 | Degenerate (>85% blob) |
| **2. Raw + MinMaxScaler (Col-wise!)** | 0.6550 | -0.3854 | 29,018.4 | 0.4615 | 53.33% | 633 | Balanced customer segments |
| **3. Raw + L1 Normalizer** | 0.6733 | 0.7987 | 40,520.5 | 0.4768 | 52.41% | 854 | Balanced customer segments |
| **4. Raw + L2 Normalizer** | 0.6934 | 0.8224 | 41,280.9 | 0.4806 | 56.57% | 738 | Balanced customer segments |
| **5. Raw + Max Normalizer** | 0.7033 | 0.8260 | 34,961.3 | 0.4945 | 58.55% | 693 | Balanced customer segments |
| **6. Tx + StandardScaler (Col-wise)** | 0.3799 | 0.4534 | 5,336.4 | 0.9242 | 28.29% | 1,184 | Balanced customer segments |
| **7. Tx + Std + L1 Normalizer** | 0.4784 | 0.6585 | 6,353.4 | 0.8116 | 34.48% | 728 | Balanced customer segments |
| **8. Tx + Std + L2 Normalizer** | 0.4866 | 0.6607 | 7,092.2 | 0.7655 | 34.18% | 726 | Balanced customer segments |
| **9. Tx + Std + Max Normalizer** | 0.4727 | 0.6558 | 7,290.4 | 0.7678 | 33.76% | 764 | Balanced customer segments |

## 4. Magnitude-Loss Tradeoff on Supervised Repeat Purchase (`n=4,943`, cutoff `2011-06-12T12:50:00`)

| Preprocessing | Model | 5-Fold CV ROC-AUC | SD |
| :--- | :--- | ---: | ---: |
| 1. Tx + StandardScaler | Logistic Regression | **0.8050** | 0.0113 |
| 1. Tx + StandardScaler | KNN (k=15) | **0.7933** | 0.0145 |
| 2. Raw + L1 Normalizer | Logistic Regression | **0.7980** | 0.0124 |
| 2. Raw + L1 Normalizer | KNN (k=15) | **0.7796** | 0.0092 |
| 3. Raw + L2 Normalizer | Logistic Regression | **0.7976** | 0.0112 |
| 3. Raw + L2 Normalizer | KNN (k=15) | **0.7804** | 0.0108 |
| 4. Raw + Max Normalizer | Logistic Regression | **0.7979** | 0.0122 |
| 4. Raw + Max Normalizer | KNN (k=15) | **0.7807** | 0.0109 |
| 5. Tx + Std + L2 Normalizer | Logistic Regression | **0.7897** | 0.0089 |
| 5. Tx + Std + L2 Normalizer | KNN (k=15) | **0.7764** | 0.0140 |

## 5. Where L1/L2 Truly Wins — Top-100 SKU Customer Basket Matrix (k=5)

| Basket Representation | Customers | SKUs | Cosine Silhouette | Largest Cluster % | Smallest n | Assessment |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Raw Basket Spend (£)** | 5,337 | 100 | **-0.1429** | 99.64% | 1 | Degenerate (whale dominates) |
| **L1 Normalized (Spend Share %)** | 5,337 | 100 | **0.0395** | 76.34% | 219 | Meaningful product-affinity segments |
| **L2 Normalized (Cosine Affinity)** | 5,337 | 100 | **0.1259** | 54.00% | 411 | Meaningful product-affinity segments |
| **Max Normalized (Peak SKU = 1)** | 5,337 | 100 | **0.1225** | 53.19% | 441 | Meaningful product-affinity segments |

## 6. RetailPulse Production Decision Guide

- **Do NOT apply raw L1/L2/Max directly to unscaled `[Recency, Frequency, Monetary]`** — Monetary dominates vector energy and collapses Frequency toward `0.00`.
- **RFM Churn / Repeat-Purchase Models:** Keep **`Tx + StandardScaler`** (preserve magnitude!). Row-wise L1/L2 destroys order-volume scale.
- **RFM Segmentation (`k=4`):** Prefer **`Tx + StandardScaler`** (balanced clusters with magnitude intact) or **`Tx + StandardScaler + L2`** if clustering strictly on directional buyer personas.
- **Product-Affinity / Basket Recommendations / TF-IDF Text:** **ALWAYS use L1 (spend share) or L2 (cosine affinity)** normalization so small retail shops and B2B whales with the same product mix match cleanly!

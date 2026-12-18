# Sprint 04 (Part 11) — Model-Specific Preprocessing Experiments Report

- **Generated (UTC):** `2026-12-18T14:38:46.775716+00:00`

## A. Repeat Purchase Prediction (Classification)

- **Guest Orders Excluded (missing `customer_id`):** `226,761` lines (`22.75%`)
- **Benchmark Window:** `90d` (cutoff `2011-09-10T12:50:00`, `n=5,248`, positive=`43.54%`)
- **Organic Missing Feature:** `interpurchase_gap_mean_days` missing for `1,578` single-order buyers (`30.07%`) -> median imputed with missing indicator.

### Class Imbalance Across Horizons

| Horizon | Cutoff | Customers | Repeat (1) | No Repeat (0) | Pos % | Neg:Pos | Severity |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| 30d | 2011-11-09 | 5,680 | 1,483 | 4,197 | 26.11% | 2.83:1 | Moderate |
| 60d | 2011-10-10 | 5,481 | 2,029 | 3,452 | 37.02% | 1.70:1 | Mild / Balanced |
| 90d | 2011-09-10 | 5,248 | 2,285 | 2,963 | 43.54% | 1.30:1 | Mild / Balanced |
| 180d | 2011-06-12 | 4,943 | 2,566 | 2,377 | 51.91% | 0.93:1 | Mild / Balanced |

### 5-Fold Stratified CV Preprocessing Benchmark

| Preprocessing | Model | ROC-AUC | PR-AUC | F1 | Brier |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Raw + Impute + Freq | LR | 0.7974 | 0.7678 | 0.6661 | 0.1799 |
| Raw + Impute + Freq | LR_bal | 0.7973 | 0.7673 | 0.6859 | 0.1823 |
| Raw + Impute + Freq | KNN | 0.7780 | 0.7204 | 0.6584 | 0.1888 |
| Raw + Impute + Freq | RF | 0.7988 | 0.7716 | 0.6729 | 0.1791 |
| Raw + Std + GrpOHE | LR | 0.7973 | 0.7686 | 0.6694 | 0.1800 |
| Raw + Std + GrpOHE | LR_bal | 0.7973 | 0.7682 | 0.6893 | 0.1827 |
| Raw + Std + GrpOHE | KNN | 0.7868 | 0.7443 | 0.6694 | 0.1845 |
| Raw + Std + GrpOHE | RF | 0.7981 | 0.7709 | 0.6746 | 0.1795 |
| Log1p + Std + GrpOHE | LR | 0.7958 | 0.7678 | 0.6731 | 0.1808 |
| Log1p + Std + GrpOHE | LR_bal | 0.7958 | 0.7677 | 0.6896 | 0.1835 |
| Log1p + Std + GrpOHE | KNN | 0.7805 | 0.7423 | 0.6585 | 0.1869 |
| Log1p + Std + GrpOHE | RF | 0.7981 | 0.7708 | 0.6742 | 0.1795 |
| Specific + Robust + GrpOHE [SEL] | LR | 0.7982 | 0.7710 | 0.6782 | 0.1798 |
| Specific + Robust + GrpOHE [SEL] | LR_bal | 0.7981 | 0.7708 | 0.6954 | 0.1826 |
| Specific + Robust + GrpOHE [SEL] | KNN | 0.7840 | 0.7439 | 0.6656 | 0.1858 |
| Specific + Robust + GrpOHE [SEL] | RF | 0.7981 | 0.7709 | 0.6742 | 0.1795 |
| Specific + MinMax + GrpOHE | LR | 0.7985 | 0.7714 | 0.6762 | 0.1796 |
| Specific + MinMax + GrpOHE | LR_bal | 0.7985 | 0.7713 | 0.6969 | 0.1824 |
| Specific + MinMax + GrpOHE | KNN | 0.7686 | 0.7238 | 0.6529 | 0.1925 |
| Specific + MinMax + GrpOHE | RF | 0.7981 | 0.7709 | 0.6742 | 0.1795 |
| Clip(P1-P99)+Spec+Rob+GrpOHE | LR | 0.7982 | 0.7707 | 0.6780 | 0.1798 |
| Clip(P1-P99)+Spec+Rob+GrpOHE | LR_bal | 0.7981 | 0.7706 | 0.6950 | 0.1826 |
| Clip(P1-P99)+Spec+Rob+GrpOHE | KNN | 0.7843 | 0.7444 | 0.6649 | 0.1856 |
| Clip(P1-P99)+Spec+Rob+GrpOHE | RF | 0.7987 | 0.7704 | 0.6757 | 0.1793 |

## B. Next-Month Revenue Prediction (Regression)

- **Excluded Partial Month:** `2011-12` | **Test Holdout:** `2011-11` (`n_train=52,504`, `n_test=5,622`)
- **Zero-Inflation & Outliers:** `81.44%` zeros | Target P99=`£1,693.38` (buyers-only P99=`£5,896.72`, max=`£70,629.38`), top 1% = `40.27%` of revenue.
- **Target Skewness:** Raw `34.22` -> Sqrt `4.941` -> Log1p `1.737`.
- **Structural Missingness:** `rev_lag_12m` missing `44.58%`, `rev_roll_3m_std` missing `2.97%` -> median imputed with indicator.

| Config | Model | Target Tx | RMSE (GBP) | MAE (GBP) | RMSLE | R^2 | Pred/Act Sum |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Raw X + Raw y | Ridge | raw | 609.54 | 173.29 | 3.1694 | 0.5452 | 0.770 |
| Raw X + Raw y | KNN | raw | 615.75 | 169.98 | 3.1662 | 0.5359 | 0.685 |
| Raw X + Raw y | RF | raw | 619.71 | 174.07 | 3.3418 | 0.5299 | 0.792 |
| Raw X + Std + Raw y | Ridge | raw | 609.33 | 173.29 | 3.1701 | 0.5456 | 0.770 |
| Raw X + Std + Raw y | KNN | raw | 597.65 | 171.91 | 3.3181 | 0.5628 | 0.679 |
| Raw X + Std + Raw y | RF | raw | 618.83 | 173.86 | 3.3369 | 0.5313 | 0.791 |
| Log1p X + Rob + Raw y | Ridge | raw | 789.84 | 207.55 | 3.4975 | 0.2364 | 0.898 |
| Log1p X + Rob + Raw y | KNN | raw | 690.20 | 176.50 | 3.3077 | 0.4169 | 0.652 |
| Log1p X + Rob + Raw y | RF | raw | 618.96 | 173.96 | 3.3387 | 0.5311 | 0.792 |
| Log1p X + Std + Log1p y [SEL] | Ridge | log1p | 763.38 | 165.67 | 2.3398 | 0.2867 | 0.148 |
| Log1p X + Std + Log1p y [SEL] | KNN | log1p | 810.88 | 169.93 | 2.3544 | 0.1952 | 0.120 |
| Log1p X + Std + Log1p y [SEL] | RF | log1p | 781.12 | 166.34 | 2.3117 | 0.2532 | 0.148 |
| Log1p X + Rob + Log1p y | Ridge | log1p | 763.73 | 165.58 | 2.3398 | 0.2861 | 0.146 |
| Log1p X + Rob + Log1p y | KNN | log1p | 817.07 | 169.96 | 2.3532 | 0.1829 | 0.121 |
| Log1p X + Rob + Log1p y | RF | log1p | 781.29 | 166.34 | 2.3117 | 0.2529 | 0.148 |
| Log1p X + Rob + Sqrt y | Ridge | sqrt | 827.57 | 167.78 | 2.4760 | 0.1617 | 0.264 |
| Log1p X + Rob + Sqrt y | KNN | sqrt | 746.18 | 161.97 | 2.5024 | 0.3185 | 0.307 |
| Log1p X + Rob + Sqrt y | RF | sqrt | 636.49 | 155.78 | 2.4385 | 0.5041 | 0.404 |
| Log1p X + Rob + Win99(Tr) y | Ridge | raw_w99 | 851.39 | 186.71 | 3.2386 | 0.1128 | 0.529 |
| Log1p X + Rob + Win99(Tr) y | KNN | raw_w99 | 837.18 | 185.30 | 3.2984 | 0.1421 | 0.536 |
| Log1p X + Rob + Win99(Tr) y | RF | raw_w99 | 831.06 | 183.20 | 3.3065 | 0.1546 | 0.559 |

## C. Customer Segmentation (Clustering)

- **Customers:** `5,839` | **Whales (>P99 `£26,494.58`):** `59` (`31.1%` of revenue).
- **Raw RFM Skewness:** `{'recency_days': 0.894, 'purchase_frequency': 11.998, 'monetary_value_gbp': 26.873}` | **Pairwise Distance Subsample:** `n=800`.

| Strategy | Euc Sil | Cos Sil | CH | DB | Max % | n_min | Entropy | Euc CV | P99/P50 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0. Raw (Untreated) | 0.9200 | -0.5440 | 18,044.7 | 0.401 | 98.72% | 2 | 0.054 | 1.849 | 28.17x |
| 1. Raw + Standard | 0.5982 | 0.5450 | 4,722.2 | 0.641 | 65.30% | 4 | 0.497 | 0.746 | 3.94x |
| 2. Tx + Standard [SEL-Mag] | 0.3704 | 0.4273 | 5,336.4 | 0.924 | 28.29% | 1,184 | 0.994 | 0.529 | 2.72x |
| 3. Tx + Robust | 0.3546 | 0.3748 | 5,213.4 | 0.958 | 28.36% | 1,218 | 0.995 | 0.547 | 2.88x |
| 4. Tx + MinMax | 0.3837 | 0.4337 | 7,244.5 | 0.921 | 32.54% | 1,148 | 0.986 | 0.545 | 2.57x |
| 5. Tx + Std + L1 Norm | 0.4826 | 0.6617 | 6,353.4 | 0.812 | 34.48% | 728 | 0.950 | 0.461 | 1.59x |
| 6. Tx + Std + L2 Norm [SEL-Per] | 0.4927 | 0.6667 | 7,092.2 | 0.765 | 34.18% | 726 | 0.950 | 0.464 | 1.42x |
| 7. Tx + MinMax + L2 Norm | 0.4213 | 0.5843 | 11,269.0 | 0.852 | 31.10% | 1,199 | 0.992 | 0.606 | 2.65x |
| 8. P1-P99 + Tx + Standard | 0.3754 | 0.4359 | 5,691.0 | 0.924 | 28.33% | 1,185 | 0.994 | 0.524 | 2.68x |
| 9. P1-P99 + Tx + Robust | 0.3620 | 0.3854 | 5,618.2 | 0.947 | 28.29% | 1,205 | 0.995 | 0.538 | 2.80x |

### K-Sweep Summary (k = 3..6)

| Strategy | k | Euc Sil | Cos Sil |
| :--- | ---: | ---: | ---: |
| 2. Tx + Standard [SEL-Mag] | 3 | 0.3765 | 0.4706 |
| 2. Tx + Standard [SEL-Mag] | 4 | 0.3704 | 0.4273 |
| 2. Tx + Standard [SEL-Mag] | 5 | 0.3598 | 0.2903 |
| 2. Tx + Standard [SEL-Mag] | 6 | 0.3381 | 0.2129 |
| 3. Tx + Robust | 3 | 0.3559 | 0.2925 |
| 3. Tx + Robust | 4 | 0.3546 | 0.3748 |
| 3. Tx + Robust | 5 | 0.3545 | 0.1894 |
| 3. Tx + Robust | 6 | 0.3382 | 0.1577 |
| 4. Tx + MinMax | 3 | 0.4288 | 0.5443 |
| 4. Tx + MinMax | 4 | 0.3837 | 0.4337 |
| 4. Tx + MinMax | 5 | 0.3380 | 0.3695 |
| 4. Tx + MinMax | 6 | 0.3390 | 0.4193 |
| 6. Tx + Std + L2 Norm [SEL-Per] | 3 | 0.5158 | 0.6937 |
| 6. Tx + Std + L2 Norm [SEL-Per] | 4 | 0.4927 | 0.6667 |
| 6. Tx + Std + L2 Norm [SEL-Per] | 5 | 0.4585 | 0.6306 |
| 6. Tx + Std + L2 Norm [SEL-Per] | 6 | 0.4205 | 0.5862 |

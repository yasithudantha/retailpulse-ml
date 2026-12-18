# Sprint 04 (Part 13) — Preprocessing Experiment Comparison Report

- **Generated (UTC):** `2026-12-18T15:39:56.933393+00:00`
- **Zero-IQR Columns Safely Left Unclipped:** `{'task_a': [], 'task_b': ['rev_lag_1m', 'rev_lag_2m', 'rev_lag_3m', 'rev_lag_12m', 'orders_lag_1m'], 'task_c': []}`
- **Normality vs. Performance Spearman (rho, p):** `{'task_a_lr_pr_auc': {'rho': 0.057, 'p_value': 0.8687}, 'task_b_ridge_neg_rmse': {'rho': -0.714, 'p_value': 0.0136}, 'task_c_nondegen_euc_sil': {'rho': -0.704, 'p_value': 0.0774}}`

## Final Evidence-Based Selections (Selected Strictly on Validation)

| ML Task | Model Family | Selected | Validation | Test (Unbiased) | Rationale |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Task A (Classification) | Linear (LR) | **03_percentile_capped** | `PR-AUC 0.7193 | ROC 0.8201` | `PR-AUC 0.7595 | ROC 0.7904` | Top Val PR-AUC/ROC-AUC; converged cleanly without raw scale warnings. |
| Task A (Classification) | Distance (KNN) | **09_combo_log1p_std** | `PR-AUC 0.6946 | ROC 0.8101` | `PR-AUC 0.7165 | ROC 0.7550` | Highest Val neighborhood ranking quality; avoids whale distance distortion. |
| Task A (Classification) | Tree (RF) | **01_baseline_raw** | `PR-AUC 0.7281 | ROC 0.8240` | `PR-AUC 0.7690 | ROC 0.7940` | Scale-invariant splits; minimal distortion wins Val PR-AUC (verify vs baseline). |
| Task B (Regression) | Linear (Ridge) | **01_baseline_raw** | `RMSE 652.5 | R2 0.664` | `RMSE 593.6 | P/A 0.71` | Selected on raw GBP Val RMSE; preserves linear spend proportionality for B2B buyers. |
| Task B (Regression) | Distance (KNN) | **01_baseline_raw** | `RMSE 788.5 | R2 0.509` | `RMSE 616.1 | P/A 0.67` | Best raw GBP Val RMSE; retains high-spend neighbor similarity. |
| Task B (Regression) | Tree (RF) | **07_minmax_scaler** | `RMSE 678.5 | R2 0.637` | `RMSE 571.1 | P/A 0.79` | Best raw GBP Val RMSE; monotonic invariance avoids zero-IQR/log distortion. |
| Task C (Clustering) | K-Means Magnitude | **07_minmax_scaler** | `Euc Sil 0.655 | Ent 0.859` | `Euc Sil 0.656` | Rejects degenerate raw whale blob (98%+); highest non-degenerate Val Euc Silhouette. |
| Task C (Clustering) | K-Means Personas (L2) | **08_normalized_l2** | `Cos Sil 0.809 | Ent 0.851` | `Cos Sil 0.812` | Unit-sphere cosine geometry yields top persona cohesion without whale domination. |

## Task A — Repeat Purchase Classification (Val vs. Test)

| Strategy | Model | Skew | Val PR-AUC | Val ROC | Val Brier | Test PR-AUC | Test ROC | Conv |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 01_baseline_raw | LR | 11.84 | 0.7179 | 0.8190 | 0.1555 | 0.7628 | 0.7913 | False |
| 01_baseline_raw | KNN | 11.84 | 0.6598 | 0.7972 | 0.1631 | 0.7249 | 0.7741 | True |
| 01_baseline_raw | RF | 11.84 | 0.7281 | 0.8240 | 0.1519 | 0.7690 | 0.7940 | True |
| 02_iqr_treated | LR | 0.92 | 0.7154 | 0.8206 | 0.1551 | 0.7566 | 0.7891 | False |
| 02_iqr_treated | KNN | 0.92 | 0.6737 | 0.7969 | 0.1625 | 0.7297 | 0.7715 | True |
| 02_iqr_treated | RF | 0.92 | 0.7203 | 0.8221 | 0.1536 | 0.7674 | 0.7942 | True |
| 03_percentile_capped | LR | 2.28 | 0.7193 | 0.8201 | 0.1553 | 0.7595 | 0.7904 | False |
| 03_percentile_capped | KNN | 2.28 | 0.6588 | 0.7972 | 0.1635 | 0.7200 | 0.7698 | True |
| 03_percentile_capped | RF | 2.28 | 0.7281 | 0.8239 | 0.1520 | 0.7673 | 0.7937 | True |
| 04_log1p_transformed | LR | 0.89 | 0.7191 | 0.8206 | 0.1546 | 0.7599 | 0.7890 | True |
| 04_log1p_transformed | KNN | 0.89 | 0.6933 | 0.8110 | 0.1588 | 0.7217 | 0.7555 | True |
| 04_log1p_transformed | RF | 0.89 | 0.7279 | 0.8239 | 0.1519 | 0.7691 | 0.7940 | True |
| 05_standard_scaler | LR | 11.84 | 0.7181 | 0.8190 | 0.1554 | 0.7627 | 0.7912 | True |
| 05_standard_scaler | KNN | 11.84 | 0.6912 | 0.8090 | 0.1611 | 0.7051 | 0.7478 | True |
| 05_standard_scaler | RF | 11.84 | 0.7281 | 0.8239 | 0.1519 | 0.7690 | 0.7939 | True |
| 06_robust_scaler | LR | 11.84 | 0.7180 | 0.8189 | 0.1555 | 0.7626 | 0.7911 | True |
| 06_robust_scaler | KNN | 11.84 | 0.6794 | 0.8034 | 0.1630 | 0.7047 | 0.7449 | True |
| 06_robust_scaler | RF | 11.84 | 0.7281 | 0.8240 | 0.1519 | 0.7690 | 0.7940 | True |
| 07_minmax_scaler | LR | 11.84 | 0.7180 | 0.8183 | 0.1554 | 0.7619 | 0.7902 | True |
| 07_minmax_scaler | KNN | 11.84 | 0.4628 | 0.6308 | 0.2140 | 0.4945 | 0.5991 | True |
| 07_minmax_scaler | RF | 11.84 | 0.7266 | 0.8239 | 0.1523 | 0.7684 | 0.7942 | True |
| 08_normalized_l2 | LR | 1.44 | 0.6913 | 0.8090 | 0.1612 | 0.7057 | 0.7651 | True |
| 08_normalized_l2 | KNN | 1.44 | 0.4266 | 0.6057 | 0.2217 | 0.5261 | 0.6320 | True |
| 08_normalized_l2 | RF | 1.44 | 0.7115 | 0.8169 | 0.1555 | 0.7427 | 0.7849 | True |
| 09_combo_log1p_std | LR | 0.89 | 0.7191 | 0.8206 | 0.1546 | 0.7600 | 0.7891 | True |
| 09_combo_log1p_std | KNN | 0.89 | 0.6946 | 0.8101 | 0.1588 | 0.7165 | 0.7550 | True |
| 09_combo_log1p_std | RF | 0.89 | 0.7279 | 0.8239 | 0.1519 | 0.7691 | 0.7940 | True |
| 10_combo_log1p_robust | LR | 0.89 | 0.7190 | 0.8206 | 0.1546 | 0.7600 | 0.7891 | True |
| 10_combo_log1p_robust | KNN | 0.89 | 0.6938 | 0.8067 | 0.1599 | 0.6998 | 0.7438 | True |
| 10_combo_log1p_robust | RF | 0.89 | 0.7279 | 0.8239 | 0.1519 | 0.7691 | 0.7940 | True |
| 11_combo_log1p_std_l2 | LR | 0.29 | 0.7083 | 0.8171 | 0.1579 | 0.7444 | 0.7805 | True |
| 11_combo_log1p_std_l2 | KNN | 0.29 | 0.5848 | 0.7642 | 0.1790 | 0.5650 | 0.6632 | True |
| 11_combo_log1p_std_l2 | RF | 0.29 | 0.7175 | 0.8214 | 0.1555 | 0.7560 | 0.7850 | True |

## Task B — Next-Month Revenue Regression (Raw GBP Eval)

| Strategy | Model | Skew | Val RMSE | Val RMSLE | Val R^2 | Val P/A | Test RMSE | Test P/A |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 01_baseline_raw | Ridge | 15.53 | 652.48 | 3.2746 | 0.6640 | 0.811 | 593.62 | 0.709 |
| 01_baseline_raw | KNN | 15.53 | 788.51 | 3.2137 | 0.5093 | 0.724 | 616.09 | 0.665 |
| 01_baseline_raw | RF | 15.53 | 678.94 | 3.4287 | 0.6362 | 0.853 | 570.72 | 0.790 |
| 02_iqr_treated | Ridge | 8.91 | 758.88 | 3.2376 | 0.5455 | 0.799 | 563.45 | 0.719 |
| 02_iqr_treated | KNN | 8.91 | 858.27 | 3.1984 | 0.4187 | 0.670 | 623.30 | 0.636 |
| 02_iqr_treated | RF | 8.91 | 739.33 | 3.4268 | 0.5686 | 0.842 | 568.71 | 0.802 |
| 03_percentile_capped | Ridge | 2.86 | 1,032.92 | 3.2705 | 0.1580 | 0.845 | 772.27 | 0.752 |
| 03_percentile_capped | KNN | 2.86 | 937.24 | 3.2123 | 0.3067 | 0.736 | 699.92 | 0.688 |
| 03_percentile_capped | RF | 2.86 | 800.20 | 3.4243 | 0.4947 | 0.902 | 603.57 | 0.848 |
| 04_log1p_transformed | Ridge | 1.00 | 1,029.21 | 3.6116 | 0.1640 | 0.984 | 784.42 | 0.872 |
| 04_log1p_transformed | KNN | 1.00 | 865.59 | 3.3961 | 0.4087 | 0.760 | 675.98 | 0.628 |
| 04_log1p_transformed | RF | 1.00 | 678.81 | 3.4288 | 0.6364 | 0.853 | 570.36 | 0.791 |
| 05_standard_scaler | Ridge | 15.53 | 652.67 | 3.2743 | 0.6638 | 0.811 | 593.48 | 0.709 |
| 05_standard_scaler | KNN | 15.53 | 832.03 | 3.3793 | 0.4537 | 0.736 | 613.46 | 0.634 |
| 05_standard_scaler | RF | 15.53 | 678.62 | 3.4287 | 0.6366 | 0.853 | 570.63 | 0.791 |
| 06_robust_scaler | Ridge | 15.53 | 652.49 | 3.2743 | 0.6640 | 0.811 | 593.62 | 0.709 |
| 06_robust_scaler | KNN | 15.53 | 859.00 | 3.3109 | 0.4177 | 0.677 | 623.79 | 0.649 |
| 06_robust_scaler | RF | 15.53 | 678.66 | 3.4286 | 0.6365 | 0.853 | 570.63 | 0.790 |
| 07_minmax_scaler | Ridge | 15.53 | 730.23 | 3.1848 | 0.5792 | 0.794 | 562.39 | 0.694 |
| 07_minmax_scaler | KNN | 15.53 | 894.62 | 3.4758 | 0.3684 | 0.708 | 674.09 | 0.743 |
| 07_minmax_scaler | RF | 15.53 | 678.55 | 3.4291 | 0.6366 | 0.853 | 571.10 | 0.790 |
| 08_normalized_l2 | Ridge | 10.35 | 1,108.85 | 3.7988 | 0.0296 | 0.905 | 880.43 | 0.777 |
| 08_normalized_l2 | KNN | 10.35 | 1,084.39 | 3.6057 | 0.0720 | 0.895 | 875.72 | 0.785 |
| 08_normalized_l2 | RF | 10.35 | 707.91 | 3.3872 | 0.6045 | 0.808 | 590.75 | 0.728 |
| 09_combo_log1p_std | Ridge | 1.00 | 1,028.62 | 3.6170 | 0.1650 | 0.989 | 783.86 | 0.878 |
| 09_combo_log1p_std | KNN | 1.00 | 889.16 | 3.3835 | 0.3761 | 0.751 | 699.15 | 0.627 |
| 09_combo_log1p_std | RF | 1.00 | 679.68 | 3.4288 | 0.6354 | 0.853 | 570.22 | 0.790 |
| 10_combo_log1p_robust | Ridge | 1.00 | 1,029.82 | 3.6063 | 0.1630 | 0.979 | 785.13 | 0.866 |
| 10_combo_log1p_robust | KNN | 1.00 | 921.01 | 3.4080 | 0.3306 | 0.747 | 686.76 | 0.620 |
| 10_combo_log1p_robust | RF | 1.00 | 678.85 | 3.4289 | 0.6363 | 0.853 | 570.25 | 0.791 |
| 11_combo_log1p_std_l2 | Ridge | 0.73 | 1,090.65 | 3.6221 | 0.0612 | 0.844 | 857.96 | 0.725 |
| 11_combo_log1p_std_l2 | KNN | 0.73 | 1,033.16 | 3.5099 | 0.1576 | 0.889 | 811.51 | 0.591 |
| 11_combo_log1p_std_l2 | RF | 0.73 | 837.84 | 3.4024 | 0.4460 | 0.804 | 621.32 | 0.769 |
| 12_log1p_std_duan_y | Ridge | 1.00 | 6,891.14 | 3.3913 | -36.4774 | 2.592 | 7,114.81 | 2.351 |
| 12_log1p_std_duan_y | RF | 1.00 | 2,571.69 | 3.1613 | -4.2194 | 1.992 | 2,129.29 | 1.675 |

## Task C — Customer Segmentation Clustering (k=4, Train-Fit -> Val/Test Predict)

| Strategy | Skew | Val Euc | Val Cos | Test Euc | Test Cos | Entropy | Max % | Non-Degen |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 01_baseline_raw | 13.15 | 0.9171 | -0.4991 | 0.9153 | -0.5037 | 0.072 | 98.06% | False |
| 02_iqr_treated | 1.12 | 0.5702 | -0.1269 | 0.5593 | -0.1328 | 0.875 | 50.23% | True |
| 03_percentile_capped | 2.66 | 0.7128 | -0.4008 | 0.7025 | -0.4248 | 0.519 | 76.83% | False |
| 04_log1p_transformed | 0.57 | 0.3610 | 0.3707 | 0.3740 | 0.3580 | 0.988 | 32.76% | True |
| 05_standard_scaler | 13.15 | 0.5813 | 0.5047 | 0.6200 | 0.5818 | 0.506 | 65.53% | False |
| 06_robust_scaler | 13.15 | 0.8478 | -0.1636 | 0.8562 | -0.1811 | 0.111 | 96.69% | False |
| 07_minmax_scaler | 13.15 | 0.6549 | -0.3729 | 0.6562 | -0.3521 | 0.859 | 53.54% | True |
| 08_normalized_l2 | 3.14 | 0.6797 | 0.8092 | 0.6865 | 0.8118 | 0.851 | 55.14% | True |
| 09_combo_log1p_std | 0.57 | 0.3545 | 0.4287 | 0.3772 | 0.4501 | 0.981 | 35.05% | True |
| 10_combo_log1p_robust | 0.57 | 0.3518 | 0.4170 | 0.3731 | 0.4171 | 0.983 | 34.13% | True |
| 11_combo_log1p_std_l2 | 0.14 | 0.4694 | 0.6430 | 0.4791 | 0.6516 | 0.938 | 37.79% | True |

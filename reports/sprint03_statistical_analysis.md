# Sprint 03 (Part 6) — Statistical Relationships, Correlation & Hypothesis Testing Report

- **Generated (UTC):** `2026-12-14T10:34:09.488182+00:00`

## 1. Key Bivariate Correlation Analysis (Pearson r vs. Spearman ρ)

| Domain | Relationship Pair | Sample N | Pearson r | Spearman ρ | Strength Category |
| :--- | :--- | ---: | ---: | ---: | :--- |
| Transaction Line Item | Quantity vs. UnitPrice | 996,662 | -0.0575 | -0.4267 | Weak-to-Moderate (0.30–0.49) |
| Transaction Line Item | Quantity vs. Revenue | 996,662 | +0.4692 | +0.6859 | Moderate (0.50–0.69) |
| Transaction Line Item | UnitPrice vs. Revenue | 996,662 | +0.0945 | +0.3033 | Weak-to-Moderate (0.30–0.49) |
| Customer RFM | Customer Frequency vs. Monetary Value | 5,839 | +0.6234 | +0.8586 | Strong (0.70–0.89) |
| Customer RFM | Customer Recency vs. Monetary Value | 5,839 | -0.1246 | -0.5104 | Moderate (0.50–0.69) |
| Customer RFM | Customer Recency vs. Frequency | 5,839 | -0.2597 | -0.5593 | Moderate (0.50–0.69) |

## 2. Highly Correlated Feature Pairs (|r| or |ρ| >= 0.50 — Collinearity Screen)

| Domain | Feature Pair | Pearson r | Spearman ρ | Strength |
| :--- | :--- | ---: | ---: | :--- |
| Transaction Line Item | `quantity` vs. `net_quantity` | +0.9996 | +0.9987 | Very Strong (|corr| >= 0.90) |
| Transaction Line Item | `calc_gross_revenue` vs. `calc_net_revenue` | +0.9979 | +0.9983 | Very Strong (|corr| >= 0.90) |
| Customer RFM | `monetary_net_gbp` vs. `total_net_units` | +0.8763 | +0.9468 | Very Strong (|corr| >= 0.90) |
| Customer RFM | `frequency_orders` vs. `tenure_days` | +0.4483 | +0.8842 | Strong (0.70–0.89) |
| Customer RFM | `frequency_orders` vs. `monetary_net_gbp` | +0.6234 | +0.8586 | Strong (0.70–0.89) |
| Customer RFM | `frequency_orders` vs. `total_net_units` | +0.5749 | +0.8169 | Strong (0.70–0.89) |
| Customer RFM | `monetary_net_gbp` vs. `distinct_products` | +0.4094 | +0.7759 | Strong (0.70–0.89) |
| Customer RFM | `monetary_net_gbp` vs. `tenure_days` | +0.2155 | +0.7663 | Strong (0.70–0.89) |
| Customer RFM | `total_net_units` vs. `distinct_products` | +0.3952 | +0.7628 | Strong (0.70–0.89) |
| Customer RFM | `total_net_units` vs. `tenure_days` | +0.2011 | +0.7293 | Strong (0.70–0.89) |
| Customer RFM | `frequency_orders` vs. `distinct_products` | +0.6920 | +0.7218 | Strong (0.70–0.89) |
| Transaction Line Item | `quantity` vs. `calc_gross_revenue` | +0.4694 | +0.6864 | Moderate (0.50–0.69) |
| Transaction Line Item | `net_quantity` vs. `calc_net_revenue` | +0.4692 | +0.6859 | Moderate (0.50–0.69) |
| Transaction Line Item | `quantity` vs. `calc_net_revenue` | +0.4697 | +0.6858 | Moderate (0.50–0.69) |
| Transaction Line Item | `net_quantity` vs. `calc_gross_revenue` | +0.4676 | +0.6838 | Moderate (0.50–0.69) |
| Customer RFM | `distinct_products` vs. `tenure_days` | +0.4976 | +0.6580 | Moderate (0.50–0.69) |
| Customer RFM | `monetary_net_gbp` vs. `avg_order_value_gbp` | +0.3178 | +0.6494 | Moderate (0.50–0.69) |
| Customer RFM | `total_net_units` vs. `avg_order_value_gbp` | +0.3776 | +0.6122 | Moderate (0.50–0.69) |
| Customer RFM | `recency_days` vs. `tenure_days` | -0.5618 | -0.5671 | Moderate (0.50–0.69) |
| Customer RFM | `recency_days` vs. `frequency_orders` | -0.2597 | -0.5593 | Moderate (0.50–0.69) |
| Customer RFM | `recency_days` vs. `total_net_units` | -0.1088 | -0.5111 | Moderate (0.50–0.69) |
| Customer RFM | `recency_days` vs. `monetary_net_gbp` | -0.1246 | -0.5104 | Moderate (0.50–0.69) |

## 3. Statistical Hypothesis Testing Suite (with 95% CIs, Effect Sizes & Multiple-Testing Corrections)

| Test ID | Statistical Test | Group Comparison Summary | Statistic | Raw p | Holm p | FDR (BH) p | 95% CI | Effect Size |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| `H1_WKDAY_VS_WKEND_T` | Welch's Two-Sample t-test | Weekday Mean=£498.74 vs. Weekend Mean=£364.32 | 13.28 | 6.09e-40 | 3.66e-39 | 1.04e-39 | [£114.58, £154.26] | Cohen's d=0.1232 (Negligible) |
| `H1_WKDAY_VS_WKEND_MWU` | Mann–Whitney U Test (Non-Parametric) | Weekday Median=£299.55 vs. Weekend Median=£266.19 | 87241471.50 | 2.31e-08 | 9.25e-08 | 3.08e-08 | [£114.58, £154.26] (Mean Diff) | Rank-Biserial r=-0.0495 (Negligible) |
| `H2_WEEKDAY_ACTIVITY_ANOVA` | One-Way ANOVA (F-test) | Thursday Mean=78.6 orders/day vs. Friday Mean=60.0 orders/day | 8.88 | 6.27e-07 | 1.25e-06 | 6.84e-07 | [12.67, 24.61] orders (Thu–Fri) | Eta-Squared (η²)=0.0664 (Medium) |
| `H2_WEEKDAY_ACTIVITY_KW` | Kruskal–Wallis H Test (Non-Parametric) | Thursday Median=76.0 vs. Friday Median=56.0 | 38.08 | 1.08e-07 | 3.24e-07 | 1.29e-07 | [12.67, 24.61] orders (Thu–Fri) | Epsilon-Squared (ε²)=0.0757 (Medium) |
| `H3_CUSTOMER_TIER_AOV_ANOVA` | One-Way ANOVA (F-test) | VIP AOV=£579.83 vs. Occasional AOV=£157.35 | 579.23 | 2.36e-248 | 2.36e-247 | 9.44e-248 | [£406.71, £438.26] (VIP–Occasional) | Eta-Squared (η²)=0.0309 (Small) |
| `H3_CUSTOMER_TIER_AOV_KW` | Kruskal–Wallis H Test (Non-Parametric) | VIP Median=£344.15 vs. Occasional Median=£139.71 | 4017.71 | 0.00e+00 | 0.00e+00 | 0.00e+00 | [£406.71, £438.26] (VIP–Occasional) | Epsilon-Squared (ε²)=0.1107 (Medium) |
| `H4_COUNTRY_REVENUE_ANOVA` | One-Way ANOVA (F-test) | Netherlands AOV=£2550.37 vs. UK AOV=£449.45 | 254.88 | 1.67e-216 | 1.50e-215 | 5.00e-216 | [£1558.76, £2643.09] (NL–UK) | Eta-Squared (η²)=0.0261 (Small) |
| `H4_COUNTRY_REVENUE_KW` | Kruskal–Wallis H Test (Non-Parametric) | Netherlands Median=£657.08 vs. UK Median=£288.25 | 540.82 | 9.93e-116 | 7.95e-115 | 2.38e-115 | [£1558.76, £2643.09] (NL–UK) | Epsilon-Squared (ε²)=0.0142 (Small) |
| `H5_PRODUCT_GROUP_QTY_ANOVA` | One-Way ANOVA (F-test) | Lighting & Candles Mean=13.44 vs. Kitchenware & Dining Mean=9.79 units | 65.16 | 3.37e-55 | 2.36e-54 | 6.73e-55 | [3.05, 4.25] units (Lighting & Candles–Kitchenware & Dining) | Eta-Squared (η²)=0.0003 (Negligible) |
| `H5_PRODUCT_GROUP_QTY_KW` | Kruskal–Wallis H Test (Non-Parametric) | 5 product groups compared across N=996,662 line items | 4552.55 | 0.00e+00 | 0.00e+00 | 0.00e+00 | [3.05, 4.25] units (Lighting & Candles–Kitchenware & Dining) | Epsilon-Squared (ε²)=0.0046 (Negligible) |
| `H6A_CHI2_DAYTYPE_ORDERSIZE` | Chi-Square Test of Independence (dof=2) | Weekdays skew toward Large (>£500) B2B orders; Weekends skew Small (<£150) | 84.77 | 3.90e-19 | 1.95e-18 | 5.86e-19 | Categorical Contingency (N/A) | Cramér's V=0.0465 (Negligible) |
| `H6B_CHI2_CHANNEL_CANCEL` | Chi-Square Test of Independence (dof=1) | Compares 100%-cancelled invoice rate across domestic UK vs. export orders | 11.43 | 7.25e-04 | 7.25e-04 | 7.25e-04 | Categorical Contingency (N/A) | Cramér's V=0.0170 (Negligible) |

## 4. Documented Statistical Analysis Observations

- 1. Price-Volume Inverse Elasticity vs. Volume-Revenue Coupling: At the transaction line level, Quantity and UnitPrice exhibit an inverse monotonic relationship (Spearman ρ=-0.4267, Pearson r=-0.0575, p<0.001) reflecting wholesale bulk tier discounts on lower-unit-price items, whereas Quantity strongly drives line-item Revenue (Spearman ρ=0.6859, Pearson r=0.4692).
- 2. Customer RFM Value Drivers: Across identified accounts, order Frequency correlates strongly with lifetime Monetary spend (Spearman ρ=0.8586, Pearson r=0.6234), while Recency correlates negatively with Monetary value (Spearman ρ=-0.5104), confirming that recently engaged, high-frequency accounts anchor cumulative revenue.
- 3. Weekday vs. Weekend Spending Divergence: Both Welch's t-test (t=13.28, p_holm=3.66e-39, 95% CI [£114.58, £154.26]) and Mann–Whitney U confirm that weekday orders carry significantly higher order values than weekend orders (Weekday Mean=£498.74 vs. Weekend Mean=£364.32).
- 4. Multi-Group Customer Tier & Market AOV Differences: Kruskal–Wallis and One-Way ANOVA tests confirm highly significant AOV stratification across Customer Spend Tiers (H=4017.71, ε²=0.1107, p_holm=0.00e+00) and across Top 5 Countries (H=540.82, p_holm=7.95e-115), led by wholesale export orders in the Netherlands.
- 5. Multiple-Testing Robustness & Categorical Independence: After applying Holm–Bonferroni and Benjamini–Hochberg FDR corrections across all 12 hypothesis tests (α=0.05), 12/12 tests remain statistically significant, including the Chi-square association between Day Type and Order Size Tier (χ²=84.77, Cramér's V=0.0465).

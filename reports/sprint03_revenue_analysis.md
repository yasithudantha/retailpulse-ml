# Sprint 03 (Part 4) — Overall Revenue Accounting, Pareto Contribution & Visual Report

- **Generated (UTC):** `2026-12-14T09:59:12.772858+00:00`

## 1. Gross-to-Net Revenue Accounting & Overall KPIs

| Metric | Value |
| :--- | ---: |
| Total Gross Sales (`Quantity * UnitPrice`) | £19,643,861.62 |
| Total Cancellation Value | £730,653.14 (3.72%) |
| Total Net Realized Revenue | £18,913,208.48 |
| Identified vs. Guest Net Revenue Share | 86.38% / 13.62% |
| Average Order Value (AOV — Active / All Clean Invoices) | £482.17 / £478.62 |
| Median Order Value (Active / All Clean Invoices) | £295.20 / £293.75 |
| Average / Median Net Revenue per Customer (ARPU) | £2,791.85 / £842.40 |
| Average / Median Net Revenue per Active Product | £4,011.28 / £1,092.71 |
| Average / Median Net Revenue per Country | £439,842.06 / £13,158.16 |
| Mean / Median Transaction Line Net Revenue | £18.98 / £10.00 |

## 2. Multi-Dimensional Pareto (80/20) Concentration Summary

| Dimension | Active Entities | Top 1% Share | Top 20% Share | Entities for 50% Rev | Entities for 80% Rev | Gini |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Customers (Identified) | 5,839 | 31.10% | 76.65% | 275 (4.7%) | 1,381 (23.6%) | 0.7353 |
| Products (Active SKUs) | 4,715 | 18.45% | 77.74% | 291 (6.2%) | 1,042 (22.1%) | 0.7441 |
| Countries / Markets | 43 | 85.39% | 97.28% | 1 (2.3%) | 1 (2.3%) | 0.9407 |

## 3. Top 10 Revenue-Generating Customers

| Rank | Customer ID | Country | Active Orders | Net Revenue | % of Total Net Rev | % of Identified Rev |
| ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| 1 | `18102` | United Kingdom | 145 | £578,408.64 | 3.06% | 3.54% |
| 2 | `14646` | Netherlands | 143 | £522,886.19 | 2.76% | 3.20% |
| 3 | `14156` | Ireland | 142 | £297,877.78 | 1.57% | 1.82% |
| 4 | `14911` | Ireland | 370 | £258,640.88 | 1.37% | 1.58% |
| 5 | `17450` | United Kingdom | 49 | £233,643.91 | 1.24% | 1.43% |
| 6 | `13694` | United Kingdom | 141 | £190,130.56 | 1.01% | 1.16% |
| 7 | `17511` | United Kingdom | 59 | £168,728.06 | 0.89% | 1.03% |
| 8 | `12415` | Australia | 23 | £143,107.02 | 0.76% | 0.88% |
| 9 | `16684` | United Kingdom | 53 | £141,524.24 | 0.75% | 0.87% |
| 10 | `15061` | United Kingdom | 126 | £124,962.93 | 0.66% | 0.76% |

## 4. Top 10 Revenue-Generating Products

| Rank | Stock Code | Description | Net Units | Net Revenue | % of Total Net Rev | Cumulative % |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: |
| 1 | `22423` | REGENCY CAKESTAND 3 TIER | 25,036 | £314,132.62 | 1.66% | 1.66% |
| 2 | `85123A` | WHITE HANGING HEART T-LIGHT HOLDER | 91,113 | £251,875.83 | 1.33% | 2.99% |
| 3 | `85099B` | JUMBO BAG RED RETROSPOT | 96,015 | £180,595.64 | 0.95% | 3.95% |
| 4 | `47566` | PARTY BUNTING | 27,925 | £147,121.03 | 0.78% | 4.73% |
| 5 | `84879` | ASSORTED COLOUR BIRD ORNAMENT | 79,612 | £128,621.39 | 0.68% | 5.41% |
| 6 | `22086` | PAPER CHAIN KIT 50'S CHRISTMAS | 34,616 | £116,556.49 | 0.62% | 6.02% |
| 7 | `79321` | CHILLI LIGHTS | 15,719 | £80,003.58 | 0.42% | 6.44% |
| 8 | `22197` | SMALL POPCORN HOLDER | 87,698 | £78,922.16 | 0.42% | 6.86% |
| 9 | `22386` | JUMBO BAG PINK POLKADOT | 38,956 | £75,458.11 | 0.40% | 7.26% |
| 10 | `20725` | LUNCH BAG RED RETROSPOT | 39,409 | £69,761.89 | 0.37% | 7.63% |

## 5. Top 10 Revenue-Generating Countries

| Rank | Country | Active Orders | Net Revenue | % of Total Net Rev | Cumulative % | AOV |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 1 | United Kingdom | 35,934 | £16,150,415.46 | 85.39% | 85.39% | £449.45 |
| 2 | Ireland | 576 | £604,586.45 | 3.20% | 88.59% | £1,049.63 |
| 3 | Netherlands | 214 | £545,778.88 | 2.89% | 91.47% | £2,550.37 |
| 4 | Germany | 752 | £375,004.03 | 1.98% | 93.46% | £498.68 |
| 5 | France | 595 | £294,463.42 | 1.56% | 95.01% | £494.90 |
| 6 | Australia | 86 | £166,528.50 | 0.88% | 95.89% | £1,936.38 |
| 7 | Switzerland | 82 | £92,922.56 | 0.49% | 96.39% | £1,133.20 |
| 8 | Spain | 141 | £84,833.16 | 0.45% | 96.83% | £601.65 |
| 9 | Sweden | 98 | £84,359.87 | 0.45% | 97.28% | £860.82 |
| 10 | Denmark | 42 | £63,423.19 | 0.34% | 97.62% | £1,510.08 |

## 6. Documented Revenue Analysis Observations

- 1. Gross-to-Net Revenue Accounting Reconciliation: Total gross sales (Quantity * UnitPrice) reached £19,643,861.62, offset by £730,653.14 in cancellations (3.72% cancellation rate), yielding £18,913,208.48 in net realized revenue (discrepancy = £0.00).
- 2. Order Value Skew & Customer/Channel Split: Across 39,225 active net-positive invoices, Average Order Value (AOV) is £482.17 versus a median order value of £295.20 (skewness=18.45). Identified accounts generate 86.38% (£16,337,929.58) of net revenue, while guest/unidentified checkouts account for 13.62% (£2,575,278.90).
- 3. Multi-Dimensional Pareto (80/20) Concentration: Revenue concentration follows classic power-law dynamics across all three business dimensions — the top 20% of identified customers generate 76.65% of customer revenue (Gini=0.7353; 1,381 accounts drive 80%), the top 20% of active SKUs generate 77.74% of product revenue (Gini=0.7441; 1,042 SKUs drive 80%), and United Kingdom alone contributes 85.39% (£16,150,415.46) of global net revenue.
- 4. Top Entity Revenue Anchors: Single largest revenue customer is Account 18102 (United Kingdom) at £578,408.64 (3.06% of total net revenue), and top revenue product is 'REGENCY CAKESTAND 3 TIER' (22423) at £314,132.62 (1.66% of total net revenue).
- 5. Volume vs. Price Revenue Drivers: At the individual line-item level, net revenue correlates more strongly with net quantity sold (Spearman rho=0.6859) than with unit price (Spearman rho=0.3033), confirming that multi-unit basket depth and wholesale case quantities are the primary engines of line-item revenue expansion.

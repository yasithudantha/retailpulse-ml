# Sprint 03 (Part 10) — Executive Business Findings, Risk Register & Strategic Insights Report

- **Generated (UTC):** `2026-12-14T15:00:25.577125+00:00`
- **Scope:** Comprehensive business synthesis across Sprint 03 Parts 1–9 (Descriptive Statistics, Customer RFM & Retention, Product Portfolio, Gross-to-Net Revenue, Time-Series Seasonality, Statistical Hypothesis Testing, Geographic Markets, Market Basket Mining, and Outlier Diagnostics).

## 1. Executive Summary of Findings

RetailPulse operates a **hybrid B2B-wholesale and B2C-giftware commerce engine** that generated **£18,913,208.48** in active net revenue across **25 months** and **43 countries**. While **5,326 domestic UK customers** anchor **85.39%** (£16,150,415.46) of net revenue, **42 international export markets** contribute **£2,762,793.02 (14.61%)** at nearly double the average order value due to cross-border wholesale bulk restocking.

Revenue exhibits strong Pareto concentration: **repeat buyers (4,225 accounts, 72.4% of identified customers)** generate **96.64%** of attributed revenue, whereas **1,614 one-time buyers (27.6%)** contribute only **3.36%**. Simultaneously, **1,881 previously active repeat accounts** contracted by **£2,350,656.24** in the second half of the observation window, representing the single highest-ROI retention recovery target alongside high-lift product bundling (up to **44.7x lift**).

## 2. Sprint 03 Executive KPI Scorecard

| KPI Pillar | Headline Metric | Analytical Context |
| :--- | :--- | :--- |
| **Total Active Net Revenue (£)** | £18,913,208.48 | 100% reconciled across 25-month clean corpus |
| **Identified Customer Base & Revenue** | 5,839 customers (£16,337,929.58) | 86.38% attributed; £2,575,278.90 (13.62%) guest |
| **Repeat vs. One-Time Buyers** | 4,225 repeat (72.4%) vs. 1,614 one-time | Repeat buyers generate 96.64% of identified revenue |
| **Declining Repeat Customer Watchlist** | 1,881 accounts | -£2,350,656.24 H2 revenue contraction vs. H1 baseline |
| **Median Customer Reorder Cadence** | 25.3 days | Mean gap 52.5 days across multi-order accounts |
| **Active Merchandise Catalog & Long Tail** | 4,715 active SKUs | 449 low-performing SKUs (9.5%) yield 0.10% of sales |
| **Pareto Concentration (Top 20% Share)** | Customers: 76.7% | SKUs: 77.7% | Customer Gini=0.74 | Product Gini=0.74 |
| **Geographic Revenue Split** | UK: £16,150,415.46 (85.39%) | 42 Export Markets: £2,762,793.02 (14.61%) |
| **Peak Monthly Revenue** | 2011-11: £1,435,311.43 | 25-month monthly mean: £756,528.34 |

## 3. Customer Value, Repeat Behaviour, One-Time Buyers & Declining Activity

### 3.1 Customer Lifecycle Breakdown

| Lifecycle Segment | Customers | Share % | Total Orders | Net Revenue (£) | Share of ID Rev % | Mean Spend (£) | Median Recency (Days) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| VIP / Champion Repeat | 541 | 9.3% | 14,784 | £9,630,097.59 | 58.94% | £17,800.55 | 11.9 |
| Declining / At-Risk Repeat | 1,945 | 33.3% | 9,571 | £3,145,903.67 | 19.26% | £1,617.43 | 247.1 |
| Active Core Repeat | 1,739 | 29.8% | 10,334 | £3,012,598.87 | 18.44% | £1,732.37 | 26.0 |
| One-Time Buyers (1 Order) | 1,614 | 27.6% | 1,614 | £549,329.45 | 3.36% | £340.35 | 385.8 |

### 3.2 Top 10 Highest-Value Customers (VIP Key Accounts)

| Customer ID | Country | Active Orders | Net Units | Net Revenue (£) | Share of ID Rev % | AOV (£) | Recency (Days) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `18102` | United Kingdom | 145 | 180,933 | £578,408.64 | 3.54% | £3,989.03 | 0.0 |
| `14646` | Netherlands | 143 | 364,956 | £522,886.19 | 3.20% | £3,656.55 | 1.0 |
| `14156` | Ireland | 142 | 162,211 | £297,877.78 | 1.82% | £2,097.73 | 9.1 |
| `14911` | Ireland | 370 | 141,395 | £258,640.88 | 1.58% | £699.03 | 0.9 |
| `17450` | United Kingdom | 49 | 80,202 | £233,643.91 | 1.43% | £4,768.24 | 8.0 |
| `13694` | United Kingdom | 141 | 184,920 | £190,130.56 | 1.16% | £1,348.44 | 3.1 |
| `17511` | United Kingdom | 59 | 115,509 | £168,728.06 | 1.03% | £2,859.80 | 2.1 |
| `12415` | Australia | 23 | 91,016 | £143,107.02 | 0.88% | £6,222.04 | 23.9 |
| `16684` | United Kingdom | 53 | 101,097 | £141,524.24 | 0.87% | £2,670.27 | 3.9 |
| `15061` | United Kingdom | 126 | 73,601 | £124,962.93 | 0.76% | £991.77 | 3.0 |

### 3.3 Top 10 Declining Repeat Customers (H2 Contraction Watchlist)

| Customer ID | Country | Total Orders | H1 Revenue (£) | H2 Revenue (£) | Contracted Rev (£) | H2 vs. H1 % | Recency (Days) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `13694` | United Kingdom | 141 | £127,905.54 | £62,225.02 | £65,680.52 | -51.4% | 3.1 |
| `15061` | United Kingdom | 126 | £80,117.53 | £44,845.40 | £35,272.13 | -44.0% | 3.0 |
| `16754` | United Kingdom | 27 | £54,641.70 | £0.00 | £54,641.70 | -100.0% | 371.8 |
| `17850` | United Kingdom | 155 | £50,659.85 | £0.00 | £50,659.85 | -100.0% | 371.9 |
| `13093` | United Kingdom | 55 | £46,345.28 | £6,998.18 | £39,347.10 | -84.9% | 275.0 |
| `13902` | Denmark | 5 | £30,392.46 | £0.00 | £30,392.46 | -100.0% | 632.0 |
| `16705` | United Kingdom | 42 | £28,707.01 | £13,953.97 | £14,753.04 | -51.4% | 0.0 |
| `17940` | United Kingdom | 14 | £26,237.40 | £2,152.18 | £24,085.22 | -91.8% | 49.0 |
| `14031` | United Kingdom | 42 | £23,168.50 | £12,986.61 | £10,181.89 | -43.9% | 6.8 |
| `16779` | United Kingdom | 53 | £22,099.33 | £10,436.05 | £11,663.28 | -52.8% | 1.9 |

## 4. Product Portfolio: Popularity, Revenue Leaders, Low Performers & Cost-Agnostic Margin Proxies

> **Methodological Note on Profitability:** Unit wholesale cost (COGS) is not recorded in the UCI Online Retail dataset. Rather than assuming arbitrary margins, margin-accretive potential is evaluated via a transparent **Margin-Proxy Contribution Index (0–100)** combining realized unit price tier (`30%`), net revenue scale (`35%`), invoice breadth (`20%`), and low cancellation erosion (`15%`).

### 4.1 Top 10 Highest Revenue-Generating Products

| Stock Code | Product Description | Active Invoices | Net Units | Net Revenue (£) | Share % | Mean Price (£) | Cancel Rate % |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `22423` | REGENCY CAKESTAND 3 TIER | 3,794 | 25,036 | £314,132.62 | 1.66% | £14.24 | 5.45% |
| `85123A` | WHITE HANGING HEART T-LIGHT HOLDER | 5,432 | 91,113 | £251,875.83 | 1.33% | £3.14 | 3.81% |
| `85099B` | JUMBO BAG RED RETROSPOT | 3,979 | 96,015 | £180,595.64 | 0.95% | £2.35 | 1.19% |
| `47566` | PARTY BUNTING | 2,660 | 27,925 | £147,121.03 | 0.78% | £5.72 | 0.98% |
| `84879` | ASSORTED COLOUR BIRD ORNAMENT | 2,800 | 79,612 | £128,621.39 | 0.68% | £1.86 | 0.59% |
| `22086` | PAPER CHAIN KIT 50'S CHRISTMAS | 2,006 | 34,616 | £116,556.49 | 0.62% | £3.37 | 1.33% |
| `79321` | CHILLI LIGHTS | 1,129 | 15,719 | £80,003.58 | 0.42% | £6.30 | 0.77% |
| `22197` | SMALL POPCORN HOLDER | 2,318 | 87,698 | £78,922.16 | 0.42% | £1.03 | 0.91% |
| `22386` | JUMBO BAG PINK POLKADOT | 2,234 | 38,956 | £75,458.11 | 0.40% | £2.42 | 1.22% |
| `20725` | LUNCH BAG RED RETROSPOT | 3,039 | 39,409 | £69,761.89 | 0.37% | £2.06 | 2.25% |

### 4.2 Top 10 Cost-Agnostic Margin-Proxy Revenue Contributors

| Stock Code | Product Description | Margin-Proxy Score | Mean Price (£) | Active Invoices | Net Revenue (£) | Cancel Rate % |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `21621` | VINTAGE UNION JACK BUNTING | **96.5** | £9.31 | 1,285 | £59,742.04 | 0.93% |
| `21523` | DOORMAT FANCY FONT HOME SWEET HOME | **96.3** | £8.91 | 1,119 | £46,036.17 | 0.09% |
| `48194` | DOORMAT HEARTS | **96.2** | £8.59 | 1,344 | £48,554.39 | 0.32% |
| `48138` | DOORMAT UNION FLAG | **96.1** | £8.04 | 1,655 | £66,665.30 | 0.49% |
| `20685` | DOORMAT RED RETROSPOT | **96.0** | £8.41 | 1,715 | £65,788.24 | 0.93% |
| `48187` | DOORMAT NEW ENGLAND | **95.9** | £8.07 | 1,277 | £46,335.69 | 0.12% |
| `21524` | DOORMAT SPOTTY HOME SWEET HOME | **95.7** | £8.47 | 1,147 | £35,906.54 | 0.11% |
| `82484` | WOOD BLACK BOARD ANT WHITE FINISH | **95.6** | £7.82 | 1,171 | £56,458.33 | 0.47% |
| `21217` | RED RETROSPOT ROUND CAKE TINS | **95.5** | £11.70 | 911 | £29,294.69 | 1.69% |
| `22624` | IVORY KITCHEN SCALES | **95.5** | £9.34 | 1,213 | £27,069.38 | 0.82% |

### 4.3 Low-Performing Catalog Tail Summary

- **Slow-Moving / Low-Performing SKUs (`<= 2` active invoices or `< £50` lifetime revenue):** `449` SKUs (`9.52%` of active merchandise catalog) generating only **£18,088.66 (0.10%)** of total merchandise revenue.

## 5. Geographic Markets, Seasonality, Concentration & Cross-Selling Opportunities

### 5.1 Pareto Revenue Concentration Summary

| Analytical Dimension | Total Entities | Top 1% Rev Share | Top 10% Rev Share | Top 20% Rev Share | Bottom 50% Rev Share | Gini Coefficient |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Identified Customers | 5,839 | 31.1% | 63.1% | 76.7% | 6.64% | 0.74 |
| Active Merchandise SKUs | 4,715 | 18.4% | 61.4% | 77.7% | 4.65% | 0.74 |

### 5.2 Top Cross-Selling & Product Bundling Opportunities

| Anchor Product | Recommended Add-On | Co-Occurrence Baskets | Support % | Confidence % | Lift |
| :--- | :--- | ---: | ---: | ---: | ---: |
| POPPY'S PLAYHOUSE LIVINGROOM | POPPY'S PLAYHOUSE KITCHEN | 473 | 1.21% | 84.2% | **44.7x** |
| POPPY'S PLAYHOUSE BEDROOM | POPPY'S PLAYHOUSE KITCHEN | 555 | 1.41% | 79.2% | **42.0x** |
| SET/10 BLUE SPOTTY PARTY CANDLES | SET/10 PINK POLKADOT PARTY CANDLES | 486 | 1.24% | 77.5% | **37.8x** |
| PINK POLKADOT CUP | BLUE POLKADOT CUP | 518 | 1.32% | 69.3% | **35.6x** |
| SET/20 RED RETROSPOT PAPER NAPKINS + SET/6 RED SPOTTY PAPER CUPS | SET/6 RED SPOTTY PAPER PLATES | 483 | 1.23% | 87.0% | **34.7x** |
| WOODEN STAR CHRISTMAS SCANDINAVIAN | WOODEN HEART CHRISTMAS SCANDINAVIAN | 551 | 1.40% | 71.8% | **33.9x** |
| KEY FOB , BACK DOOR | KEY FOB , SHED | 481 | 1.23% | 69.9% | **32.8x** |
| GARDENERS KNEELING PAD CUP OF TEA | GARDENERS KNEELING PAD KEEP CALM | 543 | 1.38% | 72.0% | **31.1x** |

## 6. Enterprise Business Risk Register

| Risk ID | Business Risk | Severity | Impact (0–10) | Empirical Evidence | Business Consequence |
| :--- | :--- | :--- | ---: | :--- | :--- |
| `R1` | **B2B Key-Account & Customer Concentration Risk** | High | 9.0 | Top 10% customers = 63.1% of identified revenue; Gini = 0.74 | Loss of 2–3 wholesale accounts (e.g., IDs 18102, 14646, 14156) would immediately erase >£1.3M in annual revenue. |
| `R2` | **Single-Market Geographic & Export Account Dependency** | High | 8.2 | UK = 85.4% (£16,150,415); Ireland (#2 market) relies on 3 B2B buyers | Domestic UK macroeconomic slowdowns or export logistics disruptions directly impact core cash flow. |
| `R3` | **Unidentified Guest Checkout Attribution Blindness** | Medium | 7.5 | £2,575,279 (13.6% of net revenue) lacks CustomerID | Prevents cohort retention tracking, automated reorder reminders, and personalized cross-selling on nearly one-sixth of sales. |
| `R4` | **Declining Repeat Accounts & One-Time Buyer Churn** | High | 8.6 | 1,881 declining repeat accounts (-£2,350,656 H2 contraction) + 27.6% one-time buyers | Silent B2B account attrition erodes baseline recurring revenue if win-back interventions are delayed past 120 days. |
| `R5` | **Long-Tail SKU Bloat & Inventory Carrying Drag** | Medium | 6.8 | 449 low-performing SKUs (9.5% of catalog) yield only 0.10% of revenue | Ties up warehouse space and working capital in slow-moving stock while Top 10% SKUs generate {prod_top10_pct:.1f}% of sales. |
| `R6` | **Extreme Q4 Holiday Fulfillment & Cancellation Spike** | Medium | 7.4 | Peak month (2011-11) reaches £1,435,311 (~2.1x Q1 monthly average) | Warehouse capacity bottlenecks during Sep–Nov peak restocking increase stockouts and bulk order cancellations. |

## 7. Actionable Business Recommendations

| Action ID | Priority | Strategic Initiative | Target Segment | Concrete Execution Action | Expected Business Impact | Owner |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `ACT-01` | P1 — Immediate | **VIP B2B Key-Account Protection & Dedicated SLA Program** | Top 50 B2B Accounts & High-AOV Export Buyers (UK, NL, IE, DE, AU) | Assign dedicated account managers, tiered volume rebates, and pre-season inventory reservations for top accounts generating >£25k/yr. | Protect £6M+ core B2B base and lift repeat order frequency by 8–12%. | B2B Key Accounts & Commercial Team |
| `ACT-02` | P1 — Immediate | **Automated 60/90/120-Day B2B Win-Back & Reorder Playbook** | 1,881 Declining Repeat Customers (£2,350,656 contracted spend) | Trigger automated reorder prompts at median inter-purchase cadence (~47 days) and escalate accounts with >=40% H2 spend contraction to outbound sales. | Recover 15–25% of contracted H2 revenue (£150k–£350k+ annualized recovery). | CRM & Lifecycle Marketing |
| `ACT-03` | P1 — Immediate | **High-Lift Product Bundling & Cart Cross-Sell Deployment** | Multi-Item Checkout & Wholesale Product Pages | Deploy 'Frequently Bought Together' 1-click bundles for Poppy's Playhouse sets (44.7x lift), Red Spotty Party Tableware 3-packs (34.7x lift), and Jumbo Bag 3-packs (6.2x lift). | Lift multi-item AOV by 6–10% across 36,000+ multi-item orders. | E-Commerce Merchandising & Product |
| `ACT-04` | P2 — Near-Term | **Second-Order Onboarding Nurture for One-Time Buyers** | 1,614 One-Time Buyers (27.6% of identified base) | Launch a 30-day post-purchase replenishment sequence offering free shipping or 5% bundle credit on their second order. | Converting 15% of one-time buyers at £340 AOV adds ~£82,399 incremental revenue. | Growth & Retention Marketing |
| `ACT-05` | P2 — Near-Term | **Mandatory B2B Account Registration & Guest Checkout Capture** | Unidentified Guest Orders (£2,575,279 / 13.6% of revenue) | Require lightweight account ID creation at checkout for wholesale/invoice tracking and unify historical guest invoices via email/postcode matching. | Increase customer attribution coverage from 84.3% to >96%. | Platform Engineering & Checkout UX |
| `ACT-06` | P2 — Near-Term | **Long-Tail Catalog Rationalization & Margin-Proxy Tiering** | 449 Low-Performing SKUs (9.5% of catalog) | Clear bottom-decile SKUs (<=2 orders) via seasonal mystery bundles and reallocate warehouse safety stock toward top Margin-Proxy anchor SKUs. | Reduce slow-moving SKU count by 25–35% while protecting >99.5% of gross revenue. | Inventory Planning & Supply Chain |
| `ACT-07` | P3 — Strategic | **Continental EU Export Expansion (Germany, France, Netherlands, Nordics)** | International Markets (Currently 14.6% of revenue; 1.87x higher AOV than UK) | Replicate Dutch/Irish wholesale distributor model in Germany (107 active buyers) and France (93 buyers) with localized Q3 pre-holiday bulk catalogs. | Grow international revenue share from 14.6% toward 20%+ over two holiday cycles. | International Trade & Expansion |

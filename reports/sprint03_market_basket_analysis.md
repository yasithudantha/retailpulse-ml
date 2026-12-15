# Sprint 03 (Part 8) — Purchase Behaviour & Market Basket Analysis Report

- **Generated (UTC):** `2026-12-14T14:11:25.988225+00:00`
- **Active Merchandise Baskets Analyzed:** `39,225` (from `39,225` active invoices)
- **Multi-Item Baskets (>= 2 Distinct SKUs):** `36,097` (`92.03%`, generating `97.36%` of revenue)
- **Basket Size Stats:** Mean `25.12` SKUs | Median `15.0` | IQR `22.0` | P90 `51.0` | Max `1106`
- **Mining Thresholds:** `min_support = 0.0120` (`>= 471` baskets), `min_confidence = 0.30`, `min_lift = 1.50`
- **Algorithm Parity & Runtime:** Apriori `47.916s` vs. FP-Growth `11.436s` | Frequent Itemsets: `930` | Exact Parity: `True`

## 1. Top 15 Frequently Co-Occurring Product Pairs

| Rank | SKU A | Product A | SKU B | Product B | Co-Occurrence | Support % | Jaccard | Lift |
| ---: | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| 1 | `22386` | JUMBO BAG PINK POLKADOT | `85099B` | JUMBO BAG RED RETROSPOT | 1,411 | 3.60% | 0.2938 | 6.23x |
| 2 | `21931` | JUMBO STORAGE BAG SUKI | `85099B` | JUMBO BAG RED RETROSPOT | 1,315 | 3.35% | 0.2641 | 5.60x |
| 3 | `21733` | RED HANGING HEART T-LIGHT HOLDER | `85123A` | WHITE HANGING HEART T-LIGHT HOLDER | 1,235 | 3.15% | 0.2076 | 5.09x |
| 4 | `20725` | LUNCH BAG RED RETROSPOT | `20727` | LUNCH BAG BLACK SKULL. | 1,195 | 3.05% | 0.2856 | 6.59x |
| 5 | `21212` | PACK OF 72 RETROSPOT CAKE CASES | `84991` | 60 TEATIME FAIRY CAKE CASES | 1,188 | 3.03% | 0.2944 | 7.08x |
| 6 | `85099B` | JUMBO BAG RED RETROSPOT | `85099F` | JUMBO BAG STRAWBERRY | 1,173 | 2.99% | 0.2520 | 6.25x |
| 7 | `20725` | LUNCH BAG RED RETROSPOT | `22383` | LUNCH BAG SUKI DESIGN | 1,170 | 2.98% | 0.2748 | 6.32x |
| 8 | `22411` | JUMBO SHOPPER VINTAGE RED PAISLEY | `85099B` | JUMBO BAG RED RETROSPOT | 1,154 | 2.94% | 0.2305 | 5.22x |
| 9 | `20725` | LUNCH BAG RED RETROSPOT | `22384` | LUNCH BAG PINK POLKADOT | 1,146 | 2.92% | 0.2874 | 7.06x |
| 10 | `21212` | PACK OF 72 RETROSPOT CAKE CASES | `21977` | PACK OF 60 PINK PAISLEY CAKE CASES | 1,107 | 2.82% | 0.2781 | 7.05x |
| 11 | `82482` | WOODEN PICTURE FRAME WHITE FINISH | `82494L` | WOODEN FRAME ANTIQUE WHITE | 1,104 | 2.81% | 0.3760 | 10.61x |
| 12 | `85099B` | JUMBO BAG RED RETROSPOT | `85099C` | JUMBO BAG BAROQUE BLACK WHITE | 1,101 | 2.81% | 0.2319 | 5.80x |
| 13 | `21231` | SWEETHEART CERAMIC TRINKET BOX | `21232` | STRAWBERRY CERAMIC TRINKET BOX | 1,100 | 2.80% | 0.3934 | 12.09x |
| 14 | `20725` | LUNCH BAG RED RETROSPOT | `85099B` | JUMBO BAG RED RETROSPOT | 1,092 | 2.78% | 0.1843 | 3.54x |
| 15 | `20724` | RED RETROSPOT CHARLOTTE BAG | `22356` | CHARLOTTE BAG PINK POLKADOT | 1,070 | 2.73% | 0.4234 | 13.18x |

## 2. Top 15 Strong Association Rules (Ranked by Lift & Confidence)

| Rule # | Antecedent (If Bought) | Consequent (Also Bought) | Baskets | Support % | Confidence % | Lift | Leverage | Conviction |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | POPPY'S PLAYHOUSE LIVINGROOM | POPPY'S PLAYHOUSE KITCHEN | 473 | 1.21% | 84.16% | 44.67x | 0.01179 | 6.20 |
| 2 | POPPY'S PLAYHOUSE KITCHEN | POPPY'S PLAYHOUSE LIVINGROOM | 473 | 1.21% | 64.01% | 44.67x | 0.01179 | 2.74 |
| 3 | POPPY'S PLAYHOUSE BEDROOM | POPPY'S PLAYHOUSE KITCHEN | 555 | 1.41% | 79.17% | 42.02x | 0.01381 | 4.71 |
| 4 | POPPY'S PLAYHOUSE KITCHEN | POPPY'S PLAYHOUSE BEDROOM | 555 | 1.41% | 75.10% | 42.02x | 0.01381 | 3.94 |
| 5 | SET/10 BLUE SPOTTY PARTY CANDLES | SET/10 PINK POLKADOT PARTY CANDLES | 486 | 1.24% | 77.51% | 37.82x | 0.01206 | 4.36 |
| 6 | SET/10 PINK POLKADOT PARTY CANDLES | SET/10 BLUE SPOTTY PARTY CANDLES | 486 | 1.24% | 60.45% | 37.82x | 0.01206 | 2.49 |
| 7 | PINK POLKADOT CUP | BLUE POLKADOT CUP | 518 | 1.32% | 69.34% | 35.56x | 0.01283 | 3.20 |
| 8 | BLUE POLKADOT CUP | PINK POLKADOT CUP | 518 | 1.32% | 67.71% | 35.56x | 0.01283 | 3.04 |
| 9 | SET/20 RED RETROSPOT PAPER NAPKINS + SET/6 RED SPOTTY PAPER CUPS | SET/6 RED SPOTTY PAPER PLATES | 483 | 1.23% | 87.03% | 34.73x | 0.01196 | 7.52 |
| 10 | SET/6 RED SPOTTY PAPER PLATES | SET/20 RED RETROSPOT PAPER NAPKINS + SET/6 RED SPOTTY PAPER CUPS | 483 | 1.23% | 49.14% | 34.73x | 0.01196 | 1.94 |
| 11 | WOODEN STAR CHRISTMAS SCANDINAVIAN | WOODEN HEART CHRISTMAS SCANDINAVIAN | 551 | 1.40% | 71.84% | 33.91x | 0.01363 | 3.48 |
| 12 | WOODEN HEART CHRISTMAS SCANDINAVIAN | WOODEN STAR CHRISTMAS SCANDINAVIAN | 551 | 1.40% | 66.31% | 33.91x | 0.01363 | 2.91 |
| 13 | SET/20 RED RETROSPOT PAPER NAPKINS + SET/6 RED SPOTTY PAPER PLATES | SET/6 RED SPOTTY PAPER CUPS | 483 | 1.23% | 70.72% | 32.98x | 0.01194 | 3.34 |
| 14 | SET/6 RED SPOTTY PAPER CUPS | SET/20 RED RETROSPOT PAPER NAPKINS + SET/6 RED SPOTTY PAPER PLATES | 483 | 1.23% | 57.43% | 32.98x | 0.01194 | 2.31 |
| 15 | KEY FOB , BACK DOOR | KEY FOB , SHED | 481 | 1.23% | 69.91% | 32.84x | 0.01189 | 3.25 |

## 3. Recommended Cross-Selling & Product Bundling Opportunities

| Bundle # | Anchor Product | Recommended Add-On | Co-Occurrence | Confidence % | Lift | Merchandising Strategy |
| ---: | :--- | :--- | ---: | ---: | ---: | :--- |
| 1 | POPPY'S PLAYHOUSE LIVINGROOM | POPPY'S PLAYHOUSE KITCHEN | 473 | 84.16% | 44.67x | Frequently Bought Together Checkout Widget & Wholesale Case Pack |
| 2 | POPPY'S PLAYHOUSE BEDROOM | POPPY'S PLAYHOUSE KITCHEN | 555 | 79.17% | 42.02x | Frequently Bought Together Checkout Widget & Wholesale Case Pack |
| 3 | SET/10 BLUE SPOTTY PARTY CANDLES | SET/10 PINK POLKADOT PARTY CANDLES | 486 | 77.51% | 37.82x | Frequently Bought Together Checkout Widget & Wholesale Case Pack |
| 4 | PINK POLKADOT CUP | BLUE POLKADOT CUP | 518 | 69.34% | 35.56x | Frequently Bought Together Checkout Widget & Wholesale Case Pack |
| 5 | SET/20 RED RETROSPOT PAPER NAPKINS + SET/6 RED SPOTTY PAPER CUPS | SET/6 RED SPOTTY PAPER PLATES | 483 | 87.03% | 34.73x | Frequently Bought Together Checkout Widget & Wholesale Case Pack |
| 6 | WOODEN STAR CHRISTMAS SCANDINAVIAN | WOODEN HEART CHRISTMAS SCANDINAVIAN | 551 | 71.84% | 33.91x | Frequently Bought Together Checkout Widget & Wholesale Case Pack |
| 7 | KEY FOB , BACK DOOR | KEY FOB , SHED | 481 | 69.91% | 32.84x | Frequently Bought Together Checkout Widget & Wholesale Case Pack |
| 8 | GARDENERS KNEELING PAD CUP OF TEA | GARDENERS KNEELING PAD KEEP CALM | 543 | 72.02% | 31.11x | Frequently Bought Together Checkout Widget & Wholesale Case Pack |

## 4. Documented Market Basket Analysis Observations

- 1. Multi-Item Basket Dominance: Out of 39,225 active merchandise invoices spanning 4,715 unique retail SKUs, 36,097 (92.03%) are multi-item baskets generating 97.36% of merchandise revenue (mean 25.1 SKUs/order, median 15 SKUs/order).
- 2. Apriori vs. FP-Growth Algorithmic Cross-Validation: Both Apriori (47.916s) and FP-Growth (11.436s) converged with 100% exact support-count parity (True), validating candidate-pruned and FP-Tree conditional pattern mining across the full invoice corpus.
- 3. Highest-Frequency Co-Occurring Product Pair: 'JUMBO BAG PINK POLKADOT' (22386) and 'JUMBO BAG RED RETROSPOT' (85099B) co-occur in 1,411 invoices (3.60% support, Jaccard=0.2938, Lift=6.23x).
- 4. Strongest Association Rule by Lift: 'POPPY'S PLAYHOUSE LIVINGROOM' → 'POPPY'S PLAYHOUSE KITCHEN' achieves Lift=44.67x with 84.16% confidence across 473 baskets (Support=1.21%).
- 5. Primary Cross-Selling & Bundling Opportunity: Packaging 'POPPY'S PLAYHOUSE LIVINGROOM' with 'POPPY'S PLAYHOUSE KITCHEN' (84.2% attachment rate, 44.7x lift) represents the highest-conversion product bundle (Frequently Bought Together Checkout Widget & Wholesale Case Pack).

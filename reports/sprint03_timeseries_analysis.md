# Sprint 03 (Part 5) — Time-Series, Seasonality & Customer Activity Over Time Report

- **Generated (UTC):** `2026-12-14T14:25:50.653501+00:00`

## 1. Temporal Span, Trading Cadence & Revenue Trend KPIs

| Metric | Value |
| :--- | ---: |
| Earliest / Latest Transaction | `2009-12-01T07:45:00` → `2011-12-09T12:50:00` |
| Total Calendar Span / Active Trading Days | 739 days / 604 days |
| Peak Revenue Weekday / Hour | Thursday (20.54%) / 12:00 (14.32%) |
| Mean / Median Daily Net Revenue (Active Days) | £31,313.26 / £27,524.28 |
| Mean Weekly Net Revenue | £180,125.80 |
| Mean / Median Monthly Net Revenue (Full Months) | £769,513.43 / £681,085.76 |
| Peak Revenue Month / Lowest Full Month | `2011-11` (£1,435,311.43) / `2011-02` (£501,047.87) |

## 2. Weekday vs. Weekend Purchasing Behaviour

| Segment | Active Days | Active Invoices | Net Revenue | Revenue Share | Avg Daily Net Rev | AOV |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Weekday (Mon–Fri) | 504 | 34,391 | £17,152,095.51 | 90.69% | £34,031.94 | £498.74 |
| Weekend (Sat–Sun) | 100 | 4,834 | £1,761,112.97 | 9.31% | £17,611.13 | £364.32 |

## 3. Yearly & Quarterly Revenue Summary

| Year | Active Invoices | Active Customers | Net Units | Gross Sales | Cancelled Value | Net Revenue | YoY Growth |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2009 | 1,657 | 951 | 419,142 | £797,901.16 | £14,665.99 | £783,235.17 | — |
| 2010 | 19,470 | 4,205 | 5,357,432 | £9,374,379.50 | £246,866.20 | £9,127,513.30 | +1065.36% |
| 2011 | 18,098 | 4,214 | 4,961,211 | £9,471,580.96 | £469,120.95 | £9,002,460.01 | -1.37% |

## 4. Customer Activity, Retention & 90-Day Inactivity/Churn KPIs

| Metric | Value |
| :--- | ---: |
| Mean Monthly Active / New / Returning Customers | 1,017.0 / 233.6 / 783.5 |
| Mean Monthly Purchase Frequency / Monthly ARPU | 1.42 orders / £636.00 |
| Mean Sequential MoM Customer Retention Rate | 37.75% |
| Cohort Retention (Month +1 / +3 / +6 / +12) | 20.9% / 21.7% / 17.9% / 18.2% |
| 90-Day Churn Rate (Mature Cohorts >= 90d Tenure) | 56.46% (5,248 eligible accounts) |

## 5. Documented Time-Series Analysis Observations

- 1. Observation Window & Trading Cadence: Transactions span 2009-12-01 through 2011-12-09 (739 calendar days, 604 active trading days). Weekdays (Mon–Fri) generate 90.69% of net revenue led by Thursday (£3,884,546.86, 20.54%), while Weekends contribute 9.31% (Saturday has 30 invoices due to warehouse fulfillment schedules, whereas Sunday records 4,824 invoices).
- 2. Intraday Order Concentration: Purchasing activity is heavily concentrated during UK B2B business hours (09:00–16:00), peaking at 12:00 with £2,708,805.21 (14.32% of total net revenue).
- 3. Strong Q4 Holiday Seasonality & Partial-Month Caveat: Monthly net revenue averages £769,513.43 across complete months, surging in September–November ahead of holiday gifting to peak in 2011-11 (£1,435,311.43). February (2011-02 at £501,047.87) marks the post-holiday trough, while December 2011 reflects partial data through 9 December 2011.
- 4. Cancellation-Driven Revenue Anomalies: Statistical anomaly screening identified 12 daily revenue spike days (z >= 2.0) alongside major wholesale cancellation reversals in January 2011 (£109.1k cancelled / 16.28% rate) and December 2011 (£169.6k cancelled / 27.60% rate).
- 5. Customer Retention & 90-Day Churn Dynamics: An average of 1,017.0 identified customers purchase each month (233.6 new vs. 783.5 returning) at a mean frequency of 1.42 orders/month and monthly ARPU of £636.00. Sequential MoM customer retention averages 37.75%, and under a 90-day inactivity definition, 56.46% of mature accounts (acquired >= 90 days before cutoff) have lapsed beyond 90 days.

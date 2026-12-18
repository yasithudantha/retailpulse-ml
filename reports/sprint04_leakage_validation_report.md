# Sprint 04 (Part 12) — Data Leakage Prevention & Preprocessing Validation Report

- **Generated (UTC):** `2026-12-18T15:00:15.471805+00:00`
- **Gates Passed:** `12/12` (`all_gates_passed=True`)
- **Task A Cohort Positive Rates (%):** `{'train': 35.23, 'val': 32.19, 'test': 43.54}`
- **Task B Monthly Holdout:** `val=['2011-10']`, `test=['2011-11']`, excluded partial=`2011-12`
- **Task A Min Cutoff Buffer:** `480.0s` (`last_dt < cutoff` enforced)

## 12-Gate Verification Scorecard

| Gate | Checklist Item | Status | Empirical Metric | Proof Detail |
| :--- | :--- | :---: | :--- | :--- |
| **G01** | Define Train / Val / Test Datasets | **PASS** | `A:4575/4943/5248 | B:47103/5401/5622 | C:4087/876/876` | Customer ID overlap in Task C splits = 0 |
| **G02** | Chronological Splitting (Time-Dependent) | **PASS** | `A=True, B=True, Tx=True` | Task A 90d disjoint horizons; Task B val=2011-10, test=2011-11; Tx boundary timestamp ties=0/26 |
| **G03** | Fit Imputers Using Train Data Only | **PASS** | `state_diffs=0, gap_med_delta=0.0e+00` | Fitted Task A gap median=57.170d == Train median=57.170d (Val/Test poisoned with 1e9) |
| **G04** | Fit Scalers Using Train Data Only | **PASS** | `poison_delta=0.0e+00, val_|mean|=0.0232` | Scaler mean_/scale_/center_ invariant under 1e9 Val/Test poisoning; Val not re-centered to 0 |
| **G05** | Fit Encoders Using Train Data Only | **PASS** | `cat_diffs=0, unseen_leaked=False, val_only=0` | OHE learned 40 Train categories only; '__POISON_UNSEEN_ZEPPELIN__' mapped safely to infrequent bucket |
| **G06** | Fit Transform Params on Train Only | **PASS** | `clip_diffs=0, yj_lambda_delta=0.0e+00` | NamedPercentileClipper bounds & Yeo-Johnson lambdas_ invariant under 1e9 poisoning |
| **G07** | Apply Fitted Transforms to Val & Test | **PASS** | `dA=0.720, dB=1.475, dC=0.326` | Non-zero delta vs fresh fit_transform proves Train parameters applied without refitting Val/Test |
| **G08** | Prevent Target Leakage in Features | **PASS** | `banned=0, max|r| A=0.465, B=0.675` | Zero banned target/future substrings; no degenerate proxy feature (|r| < 0.99) |
| **G09** | No Future Tx in Historical Features | **PASS** | `dA=0.0e+00, dB=0.0e+00, cat_diff=0` | 999x corruption of future tx mutated Task B target (True) while leaving ALL X_test features bit-exact identical |
| **G10** | Correct Customer Observation Window | **PASS** | `A_min_buf=480s, B_min_rec=1m` | All history < cutoff; tenure >= recency; partial month '2011-12' excluded across Train/Val/Test |
| **G11** | Train / Val / Test Structural Consistency | **PASS** | `A:12->18 | B:16->24 | C_mag:3->3 | C_per:3->3` | Identical feature dims, unique prefixed names, zero NaN/Inf across all 4 pipelines x 3 splits |
| **G12** | Test Pipeline on Unseen / Edge Data | **PASS** | `4/4 pipelines passed batch & 1-row` | Survived cold-start, all-NaN/None, unseen countries ('Wakanda'/'Atlantis'), 100x whales & cyclical edges |

## Sprint 05 Handoff Rule

- Load explicit 3-way splits from `data/processed/splits/` or fit unfitted `build_task_*_pipeline()` factories strictly inside each CV training fold.
- For Task B next-month revenue forecasting, compare raw-GBP regression / Tweedie / Hurdle two-stage models against `Log1p y` with Duan smearing bias correction (do **not** deploy bare `expm1(Log1p y)` due to Part 11B `pred/act = 0.148`).

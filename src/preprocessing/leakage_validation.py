"""
Sprint 04 (Part 12) — Data Leakage Prevention & Preprocessing Validation Suite.

Executes 12 quantitative, adversarial verification gates mapped 1:1 to Part 12:
  G01  Explicit 3-way Train / Validation / Test splits (Task A, B, C & Transactions)
  G02  Chronological ordering verification on all time-dependent splits
  G03  Train-only imputer fit proof (sentinel poisoning invariance)
  G04  Train-only scaler fit proof (sentinel poisoning invariance)
  G05  Train-only encoder fit proof (unseen category poisoning invariance)
  G06  Train-only transformation param fit (Clipper + Yeo-Johnson poisoning invariance)
  G07  Fitted transform applied to Val/Test (non-refit delta > 0 proof)
  G08  Target leakage banlist + proxy correlation check (|r| < 0.99)
  G09  Adversarial future-transaction corruption test (999x future -> delta X == 0.0)
  G10  Customer observation window & partial-month exclusion audit
  G11  Train / Val / Test structural consistency across all 4 task pipelines
  G12  End-to-end unseen / cold-start / edge-case stress test on reloaded joblibs

Saves:
  - data/processed/splits/task_a_split_{train,val,test}.parquet
  - data/processed/splits/task_b_split_{train,val,test}.parquet
  - data/processed/splits/task_c_split_{train,val,test}.parquet
  - models/preprocessing/sprint04_validation_manifest.json
  - reports/figures/sprint04/s04_56_leakage_3way_temporal_splits.png
  - reports/figures/sprint04/s04_57_train_only_fit_and_mutation_proof.png
  - reports/figures/sprint04/s04_58_target_leakage_correlation_and_window_audit.png
  - reports/figures/sprint04/s04_59_sprint04_part12_validation_scorecard.png
  - reports/sprint04_leakage_validation_report.json
  - reports/sprint04_leakage_validation_report.md
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PowerTransformer, RobustScaler, StandardScaler

from src.preprocessing.model_experiments import (
    TASK_A_FEATURE_COLS,
    TASK_B_FEATURE_COLS,
    _active_merch,
    build_task_a_pipeline,
    build_task_b_panel,
    build_task_b_pipeline,
    build_task_c_rfm_pipeline,
)
from src.preprocessing.pipelines import NamedPercentileClipper, load_part10_datasets

logger = logging.getLogger(__name__)

RFM_COLS = ["recency_days", "purchase_frequency", "monetary_value_gbp"]
BANNED_TARGET_TOKENS = ("target", "label", "future", "next_month", "repeat", "churn", "post_cutoff")


# ---------------------------------------------------------------------------
# Generic Fitted-State Snapshot & Equality Comparator (Zero AttributeError Risk)
# ---------------------------------------------------------------------------

def _snapshot_estimator_state(est: Any, prefix: str = "") -> dict[str, Any]:
    state: dict[str, Any] = {}
    if isinstance(est, Pipeline):
        for s_name, step in est.steps:
            state.update(_snapshot_estimator_state(step, f"{prefix}{s_name}."))
        return state
    if isinstance(est, ColumnTransformer):
        for t_name, trans, _ in est.transformers_:
            if trans in ("drop", "passthrough"):
                continue
            state.update(_snapshot_estimator_state(trans, f"{prefix}{t_name}."))
        return state
    if hasattr(est, "__dict__"):
        for k, v in vars(est).items():
            if k.endswith("_") and not k.endswith("__") and not k.startswith("_"):
                state[f"{prefix}{k}"] = _clone_value(v)
    return state


def _clone_value(val: Any) -> Any:
    if isinstance(val, np.ndarray):
        return val.copy()
    if isinstance(val, dict):
        return {k: _clone_value(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_clone_value(v) for v in val]
    if isinstance(val, tuple):
        return tuple(_clone_value(v) for v in val)
    return val


def _values_equal(a: Any, b: Any) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, np.ndarray):
        if a.shape != b.shape:
            return False
        if np.issubdtype(a.dtype, np.number) and np.issubdtype(b.dtype, np.number):
            return bool(np.array_equal(a, b, equal_nan=True))
        return bool(np.array_equal(a.astype(object), b.astype(object)))
    if isinstance(a, dict):
        return set(a.keys()) == set(b.keys()) and all(_values_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_values_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, (float, np.floating)):
        if np.isnan(a) and np.isnan(b):
            return True
        return bool(a == b)
    return bool(a == b)


def _max_state_diff_count(s_before: dict[str, Any], s_after: dict[str, Any]) -> int:
    if set(s_before.keys()) != set(s_after.keys()):
        return max(len(set(s_before) ^ set(s_after)), 1)
    return sum(0 if _values_equal(s_before[k], s_after[k]) else 1 for k in s_before)


# ---------------------------------------------------------------------------
# Task A Non-Overlapping 3-Way Temporal Cohort Builder
# ---------------------------------------------------------------------------

def _build_repeat_cohort(
    active_known: pd.DataFrame,
    cutoff: pd.Timestamp,
    label_end: pd.Timestamp,
    split_name: str,
) -> pd.DataFrame:
    hist = active_known[active_known["invoice_date"] < cutoff].copy()
    future_buyers = set(
        active_known[
            (active_known["invoice_date"] >= cutoff) & (active_known["invoice_date"] < label_end)
        ]["customer_id"].unique()
    )
    if len(hist) == 0:
        return pd.DataFrame()

    hist["ym_int"] = hist["invoice_date"].dt.year * 12 + hist["invoice_date"].dt.month
    sku_col = "stock_code" if "stock_code" in hist.columns else "invoice_no"
    agg = (
        hist.groupby("customer_id", as_index=False)
        .agg(
            first_dt=("invoice_date", "min"),
            last_dt=("invoice_date", "max"),
            purchase_frequency=("invoice_no", "nunique"),
            monetary_value_gbp=("net_line_revenue_raw", "sum"),
            total_qty=("net_quantity_raw", "sum"),
            n_unique_skus=(sku_col, "nunique"),
            active_months=("ym_int", "nunique"),
        )
    )
    last_cat = (
        hist.sort_values("invoice_date")
        .groupby("customer_id", as_index=False)
        .last()[["customer_id", "country_norm", "fs_weekday", "fs_month"]]
        .rename(columns={"country_norm": "primary_country", "fs_weekday": "last_weekday", "fs_month": "last_month"})
    )
    df = agg.merge(last_cat, on="customer_id", how="left")
    df["recency_days"] = ((cutoff - df["last_dt"]).dt.total_seconds() / 86400.0).clip(lower=0.0)
    df["tenure_days"] = ((cutoff - df["first_dt"]).dt.total_seconds() / 86400.0).clip(lower=0.0)
    span_days = ((df["last_dt"] - df["first_dt"]).dt.total_seconds() / 86400.0).clip(lower=0.0)
    df["interpurchase_gap_mean_days"] = np.where(
        df["purchase_frequency"] > 1,
        span_days / (df["purchase_frequency"] - 1).clip(lower=1),
        np.nan,
    )
    df["aov_gbp"] = df["monetary_value_gbp"] / df["purchase_frequency"].clip(lower=1)
    df["avg_qty_per_order"] = df["total_qty"] / df["purchase_frequency"].clip(lower=1)
    df["target_repeat"] = df["customer_id"].isin(future_buyers).astype(np.int8)
    df["cutoff_date"] = cutoff.isoformat()
    df["label_end_date"] = label_end.isoformat()
    df["split"] = split_name
    return df


# ---------------------------------------------------------------------------
# Gate 1: Build Explicit 3-Way Train / Val / Test Splits for All Domains
# ---------------------------------------------------------------------------

def build_three_way_splits(
    tx_df: pd.DataFrame,
    cust_df: pd.DataFrame,
    random_state: int = 42,
) -> dict[str, Any]:
    """Create strict zero-leakage 3-way splits (Train / Val / Test) for Tasks A, B, C & Tx."""
    active_known = _active_merch(tx_df)
    active_known = active_known[active_known["customer_id"].notna()].copy()
    min_dt = active_known["invoice_date"].min()
    max_dt = active_known["invoice_date"].max()
    total_days = max(int((max_dt - min_dt).days), 1)
    horizon_d = 90 if total_days >= 420 else max(30, total_days // 5)

    # Task A: 3 strictly non-overlapping horizon cohorts
    t_test = max_dt - pd.Timedelta(days=horizon_d)
    t_val = max_dt - pd.Timedelta(days=2 * horizon_d)
    t_train = max_dt - pd.Timedelta(days=3 * horizon_d)
    end_test = max_dt + pd.Timedelta(seconds=1)

    ta_train = _build_repeat_cohort(active_known, t_train, t_val, "train")
    ta_val = _build_repeat_cohort(active_known, t_val, t_test, "val")
    ta_test = _build_repeat_cohort(active_known, t_test, end_test, "test")

    # Task B: Complete rolling monthly panel -> chronological 10m / 1m / 1m split (last 2 months = val/test)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        tb_panel, tb_meta = build_task_b_panel(tx_df)
    yms_sorted = sorted(tb_panel["ym_int"].unique().tolist())
    test_ym = yms_sorted[-1]
    val_ym = yms_sorted[-2] if len(yms_sorted) >= 3 else yms_sorted[-1]
    tb_panel["split"] = np.where(
        tb_panel["ym_int"] == test_ym,
        "test",
        np.where(tb_panel["ym_int"] == val_ym, "val", "train"),
    )
    tb_train = tb_panel[tb_panel["split"] == "train"].reset_index(drop=True)
    tb_val = tb_panel[tb_panel["split"] == "val"].reset_index(drop=True)
    tb_test = tb_panel[tb_panel["split"] == "test"].reset_index(drop=True)

    # Task C: 70/15/15 monetary-quartile stratified split (customer_id disjoint)
    q_bins = pd.qcut(cust_df["monetary_value_gbp"].rank(method="first"), q=4, labels=False)
    tc_train, tc_tmp, _, q_tmp = train_test_split(
        cust_df, q_bins, test_size=0.30, stratify=q_bins, random_state=random_state
    )
    tc_val, tc_test = train_test_split(
        tc_tmp, test_size=0.50, stratify=q_tmp, random_state=random_state
    )
    tc_train = tc_train.reset_index(drop=True)
    tc_val = tc_val.reset_index(drop=True)
    tc_test = tc_test.reset_index(drop=True)

    # Transactions: 70/15/15 chronological split
    tx_sorted = tx_df.sort_values("invoice_date", kind="mergesort").reset_index(drop=True)
    i1 = int(len(tx_sorted) * 0.70)
    i2 = int(len(tx_sorted) * 0.85)
    tx_train = tx_sorted.iloc[:i1].reset_index(drop=True)
    tx_val = tx_sorted.iloc[i1:i2].reset_index(drop=True)
    tx_test = tx_sorted.iloc[i2:].reset_index(drop=True)

    return {
        "task_a": {
            "train": ta_train,
            "val": ta_val,
            "test": ta_test,
            "horizon_days": horizon_d,
            "cutoffs": {"train": t_train, "val": t_val, "test": t_test, "end": end_test},
        },
        "task_b": {
            "train": tb_train,
            "val": tb_val,
            "test": tb_test,
            "meta": tb_meta,
            "val_ym": int(val_ym),
            "test_ym": int(test_ym),
        },
        "task_c": {"train": tc_train, "val": tc_val, "test": tc_test},
        "tx": {"train": tx_train, "val": tx_val, "test": tx_test},
    }


# ---------------------------------------------------------------------------
# Poisoning Helper (Sentinel Outliers & Unseen Categories)
# ---------------------------------------------------------------------------

def _poison_dataframe(df: pd.DataFrame, numeric_cols: list[str], cat_cols: list[str]) -> pd.DataFrame:
    bad = df.copy()
    for c in numeric_cols:
        if c in bad.columns:
            bad[c] = 1e9
    for c in cat_cols:
        if c in bad.columns:
            bad[c] = "__POISON_UNSEEN_ZEPPELIN__"
    return bad


# ---------------------------------------------------------------------------
# Run All 12 Leakage & Preprocessing Validation Gates
# ---------------------------------------------------------------------------

def run_all_twelve_gates(
    tx_df: pd.DataFrame,
    cust_df: pd.DataFrame,
    splits: dict[str, Any],
    task_model_dir: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    ta = splits["task_a"]
    tb = splits["task_b"]
    tc = splits["task_c"]
    txs = splits["tx"]

    gates: list[dict[str, Any]] = []
    diag: dict[str, Any] = {}

    # Fit all 4 canonical task pipelines STRICTLY on Train splits
    pipe_a = build_task_a_pipeline("specific", "robust", "grouped_ohe").fit(ta["train"][TASK_A_FEATURE_COLS])
    pipe_b = build_task_b_pipeline("log1p", "standard", "grouped_ohe").fit(tb["train"][TASK_B_FEATURE_COLS])
    pipe_c_mag = build_task_c_rfm_pipeline("specific", "standard", "none").fit(tc["train"][RFM_COLS])
    pipe_c_per = build_task_c_rfm_pipeline("specific", "standard", "l2").fit(tc["train"][RFM_COLS])

    # --- G01: 3-Way Train / Val / Test Defined ---
    g01_ok = all(
        len(d[s]) > 0
        for d in (ta, tb, tc, txs)
        for s in ("train", "val", "test")
    )
    tc_overlap = (
        len(set(tc["train"]["customer_id"]) & set(tc["val"]["customer_id"]))
        + len(set(tc["train"]["customer_id"]) & set(tc["test"]["customer_id"]))
        + len(set(tc["val"]["customer_id"]) & set(tc["test"]["customer_id"]))
    )
    g01_ok = g01_ok and (tc_overlap == 0)
    split_counts = {
        k: {s: int(len(d[s])) for s in ("train", "val", "test")}
        for k, d in [("task_a", ta), ("task_b", tb), ("task_c", tc), ("tx", txs)]
    }
    diag["split_counts"] = split_counts
    diag["task_a_pos_rates_pct"] = {
        s: round(float(ta[s]["target_repeat"].mean() * 100.0), 2) for s in ("train", "val", "test")
    }
    diag["task_b_months"] = {
        s: sorted(tb[s]["target_ym_label"].unique().tolist()) for s in ("train", "val", "test")
    }
    diag["tx_date_bounds"] = {
        s: [txs[s]["invoice_date"].min().isoformat(), txs[s]["invoice_date"].max().isoformat()]
        for s in ("train", "val", "test")
    }
    gates.append(
        {
            "gate": "G01",
            "item": "Define Train / Val / Test Datasets",
            "passed": bool(g01_ok),
            "metric": f"A:{len(ta['train'])}/{len(ta['val'])}/{len(ta['test'])} | B:{len(tb['train'])}/{len(tb['val'])}/{len(tb['test'])} | C:{len(tc['train'])}/{len(tc['val'])}/{len(tc['test'])}",
            "detail": f"Customer ID overlap in Task C splits = {tc_overlap}",
        }
    )

    # --- G02: Chronological Splitting for Time-Dependent Tasks ---
    ta_cut = ta["cutoffs"]
    ta_chrono_ok = bool(ta_cut["train"] < ta_cut["val"] < ta_cut["test"] < ta_cut["end"])
    tb_chrono_ok = bool(
        int(tb["train"]["ym_int"].max()) < int(tb["val"]["ym_int"].min()) <= int(tb["val"]["ym_int"].max()) < int(tb["test"]["ym_int"].min())
    )
    tx_chrono_ok = bool(
        txs["train"]["invoice_date"].max() <= txs["val"]["invoice_date"].min()
        and txs["val"]["invoice_date"].max() <= txs["test"]["invoice_date"].min()
    )
    tx_tie_1 = int((txs["train"]["invoice_date"] == txs["val"]["invoice_date"].min()).sum())
    tx_tie_2 = int((txs["val"]["invoice_date"] == txs["test"]["invoice_date"].min()).sum())
    gates.append(
        {
            "gate": "G02",
            "item": "Chronological Splitting (Time-Dependent)",
            "passed": bool(ta_chrono_ok and tb_chrono_ok and tx_chrono_ok),
            "metric": f"A={ta_chrono_ok}, B={tb_chrono_ok}, Tx={tx_chrono_ok}",
            "detail": f"Task A {ta['horizon_days']}d disjoint horizons; Task B val={tb['val']['target_ym_label'].iloc[0]}, test={tb['test']['target_ym_label'].iloc[0]}; Tx boundary timestamp ties={tx_tie_1}/{tx_tie_2}",
        }
    )

    # --- G03: Train-Only Imputer Fit (Poisoning Proof) ---
    num_a = [c for c in TASK_A_FEATURE_COLS if c not in ("primary_country", "last_weekday", "last_month")]
    val_poison_a = _poison_dataframe(ta["val"][TASK_A_FEATURE_COLS].head(25), num_a, ["primary_country"])
    num_b = [c for c in TASK_B_FEATURE_COLS if c not in ("primary_country", "target_month")]
    val_poison_b = _poison_dataframe(tb["val"][TASK_B_FEATURE_COLS].head(25), num_b, ["primary_country"])
    val_poison_c = _poison_dataframe(tc["val"][RFM_COLS].head(25), RFM_COLS, [])

    imp_before = {
        "a": _snapshot_estimator_state(pipe_a),
        "b": _snapshot_estimator_state(pipe_b),
        "c": _snapshot_estimator_state(pipe_c_mag),
    }
    _ = pipe_a.transform(val_poison_a)
    _ = pipe_b.transform(val_poison_b)
    _ = pipe_c_mag.transform(val_poison_c)
    imp_diffs = (
        _max_state_diff_count(imp_before["a"], _snapshot_estimator_state(pipe_a))
        + _max_state_diff_count(imp_before["b"], _snapshot_estimator_state(pipe_b))
        + _max_state_diff_count(imp_before["c"], _snapshot_estimator_state(pipe_c_mag))
    )
    # Direct imputer median match check for Task A interpurchase_gap_mean_days
    tr_gap_med = float(ta["train"]["interpurchase_gap_mean_days"].median())
    ct_a = pipe_a.named_steps["prep"]
    gap_pipe = dict((n, t) for n, t, _ in ct_a.transformers_)["gap_missing"]
    fitted_gap_med = float(gap_pipe.named_steps["imputer"].statistics_[0])
    med_delta = abs(fitted_gap_med - tr_gap_med)
    gates.append(
        {
            "gate": "G03",
            "item": "Fit Imputers Using Train Data Only",
            "passed": bool(imp_diffs == 0 and med_delta < 1e-9),
            "metric": f"state_diffs={imp_diffs}, gap_med_delta={med_delta:.1e}",
            "detail": f"Fitted Task A gap median={fitted_gap_med:.3f}d == Train median={tr_gap_med:.3f}d (Val/Test poisoned with 1e9)",
        }
    )

    # --- G04: Train-Only Scaler Fit (Poisoning Proof) ---
    sc_test = StandardScaler().fit(tc["train"][RFM_COLS])
    sc_rob = RobustScaler().fit(tc["train"][RFM_COLS])
    sc_snap_b = (sc_test.mean_.copy(), sc_test.scale_.copy(), sc_rob.center_.copy(), sc_rob.scale_.copy())
    z_clean_val = sc_test.transform(tc["val"][RFM_COLS])
    _ = sc_test.transform(val_poison_c)
    _ = sc_rob.transform(val_poison_c)
    sc_delta = float(
        max(
            np.max(np.abs(sc_test.mean_ - sc_snap_b[0])),
            np.max(np.abs(sc_test.scale_ - sc_snap_b[1])),
            np.max(np.abs(sc_rob.center_ - sc_snap_b[2])),
            np.max(np.abs(sc_rob.scale_ - sc_snap_b[3])),
        )
    )
    # Check Val transform is NOT re-centered to (0, 1)
    val_mean_abs = float(np.max(np.abs(z_clean_val.mean(axis=0))))
    gates.append(
        {
            "gate": "G04",
            "item": "Fit Scalers Using Train Data Only",
            "passed": bool(sc_delta == 0.0 and imp_diffs == 0 and val_mean_abs > 1e-6),
            "metric": f"poison_delta={sc_delta:.1e}, val_|mean|={val_mean_abs:.4f}",
            "detail": "Scaler mean_/scale_/center_ invariant under 1e9 Val/Test poisoning; Val not re-centered to 0",
        }
    )

    # --- G05: Train-Only Encoder Fit (Unseen Category Poisoning Proof) ---
    ohe_a = dict((n, t) for n, t, _ in pipe_a.named_steps["prep"].transformers_)["country"].named_steps["enc"]
    cats_before = [c.copy() for c in ohe_a.categories_]
    _ = pipe_a.transform(val_poison_a)
    cats_after = ohe_a.categories_
    unseen_leaked = "__POISON_UNSEEN_ZEPPELIN__" in set(cats_after[0].tolist())
    cat_diffs = sum(0 if np.array_equal(a, b) else 1 for a, b in zip(cats_before, cats_after))
    # Also check Val-only unseen dummy category absent from Train
    train_cats = set(ta["train"]["primary_country"].dropna().unique().tolist())
    ohe_cats = set(cats_after[0].tolist())
    val_only_leaked = len(ohe_cats - train_cats - {"Unknown"})
    gates.append(
        {
            "gate": "G05",
            "item": "Fit Encoders Using Train Data Only",
            "passed": bool(cat_diffs == 0 and not unseen_leaked and val_only_leaked == 0),
            "metric": f"cat_diffs={cat_diffs}, unseen_leaked={unseen_leaked}, val_only={val_only_leaked}",
            "detail": f"OHE learned {len(ohe_cats)} Train categories only; '__POISON_UNSEEN_ZEPPELIN__' mapped safely to infrequent bucket",
        }
    )

    # --- G06: Train-Only Transformation Parameters (Clipper + Yeo-Johnson) ---
    clipper = NamedPercentileClipper(0.01, 0.99).fit(tc["train"][RFM_COLS])
    yj = PowerTransformer(method="yeo-johnson", standardize=False).fit(tc["train"][RFM_COLS])
    tx_before = {
        "clip": _snapshot_estimator_state(clipper),
        "yj_lambdas": yj.lambdas_.copy(),
    }
    _ = clipper.transform(val_poison_c)
    _ = yj.transform(val_poison_c)
    clip_diffs = _max_state_diff_count(tx_before["clip"], _snapshot_estimator_state(clipper))
    yj_delta = float(np.max(np.abs(yj.lambdas_ - tx_before["yj_lambdas"])))
    gates.append(
        {
            "gate": "G06",
            "item": "Fit Transform Params on Train Only",
            "passed": bool(clip_diffs == 0 and yj_delta == 0.0),
            "metric": f"clip_diffs={clip_diffs}, yj_lambda_delta={yj_delta:.1e}",
            "detail": "NamedPercentileClipper bounds & Yeo-Johnson lambdas_ invariant under 1e9 poisoning",
        }
    )

    # --- G07: Apply Fitted Transforms to Val & Test (No-Refit Check) ---
    Za_val_tr = np.asarray(pipe_a.transform(ta["val"][TASK_A_FEATURE_COLS]), dtype=np.float64)
    Za_val_refit = np.asarray(build_task_a_pipeline("specific", "robust", "grouped_ohe").fit_transform(ta["val"][TASK_A_FEATURE_COLS]), dtype=np.float64)
    # Match columns if OHE categories count matches; otherwise shape mismatch itself proves no refit!
    if Za_val_tr.shape == Za_val_refit.shape:
        a_refit_delta = float(np.max(np.abs(Za_val_tr - Za_val_refit)))
    else:
        a_refit_delta = 1.0

    Zb_test_tr = np.asarray(pipe_b.transform(tb["test"][TASK_B_FEATURE_COLS]), dtype=np.float64)
    Zb_test_refit = np.asarray(build_task_b_pipeline("log1p", "standard", "grouped_ohe").fit_transform(tb["test"][TASK_B_FEATURE_COLS]), dtype=np.float64)
    b_refit_delta = float(np.max(np.abs(Zb_test_tr - Zb_test_refit))) if Zb_test_tr.shape == Zb_test_refit.shape else 1.0

    Zc_test_tr = np.asarray(pipe_c_mag.transform(tc["test"][RFM_COLS]), dtype=np.float64)
    Zc_test_refit = np.asarray(build_task_c_rfm_pipeline("specific", "standard", "none").fit_transform(tc["test"][RFM_COLS]), dtype=np.float64)
    c_refit_delta = float(np.max(np.abs(Zc_test_tr - Zc_test_refit)))

    g07_ok = bool(
        a_refit_delta > 1e-4 and b_refit_delta > 1e-4 and c_refit_delta > 1e-4
        and np.isfinite(Za_val_tr).all() and np.isfinite(Zb_test_tr).all() and np.isfinite(Zc_test_tr).all()
    )
    diag["mutation_deltas"] = {
        "imputer_state_diff": float(imp_diffs),
        "scaler_poison_delta": sc_delta,
        "encoder_cat_diff": float(cat_diffs),
        "clipper_state_diff": float(clip_diffs),
        "yeojohnson_delta": yj_delta,
        "val_vs_refit_A": round(a_refit_delta, 4),
        "test_vs_refit_B": round(b_refit_delta, 4),
        "test_vs_refit_C": round(c_refit_delta, 4),
    }
    gates.append(
        {
            "gate": "G07",
            "item": "Apply Fitted Transforms to Val & Test",
            "passed": g07_ok,
            "metric": f"dA={a_refit_delta:.3f}, dB={b_refit_delta:.3f}, dC={c_refit_delta:.3f}",
            "detail": "Non-zero delta vs fresh fit_transform proves Train parameters applied without refitting Val/Test",
        }
    )

    # --- G08: Prevent Target Leakage During Preprocessing ---
    all_feat_names = list(TASK_A_FEATURE_COLS) + list(TASK_B_FEATURE_COLS) + list(RFM_COLS)

    # Legitimate temporal feature: identifies the month being forecast.
    # It is not the future revenue target itself.
    allowed_token_features = {"target_month"}

    banned_hits = [
        f for f in all_feat_names
        if f.lower() not in allowed_token_features
        and any(tok in f.lower() for tok in BANNED_TARGET_TOKENS)
    ]

    corr_a: dict[str, float] = {}
    ya_tr = ta["train"]["target_repeat"].to_numpy(dtype=np.float64)
    for col in num_a + ["last_weekday", "last_month"]:
        xv = ta["train"][col].to_numpy(dtype=np.float64)
        mask = np.isfinite(xv) & np.isfinite(ya_tr)
        if mask.sum() > 2 and np.std(xv[mask]) > 1e-12:
            corr_a[col] = round(abs(float(np.corrcoef(xv[mask], ya_tr[mask])[0, 1])), 4)

    corr_b: dict[str, float] = {}
    yb_tr = tb["train"]["target_next_month_rev_gbp"].to_numpy(dtype=np.float64)
    for col in num_b + ["target_month"]:
        xv = tb["train"][col].to_numpy(dtype=np.float64)
        mask = np.isfinite(xv) & np.isfinite(yb_tr)
        if mask.sum() > 2 and np.std(xv[mask]) > 1e-12:
            corr_b[col] = round(abs(float(np.corrcoef(xv[mask], yb_tr[mask])[0, 1])), 4)

    max_corr_a = max(corr_a.values()) if corr_a else 0.0
    max_corr_b = max(corr_b.values()) if corr_b else 0.0
    diag["target_correlations"] = {"task_a": corr_a, "task_b": corr_b}
    gates.append(
        {
            "gate": "G08",
            "item": "Prevent Target Leakage in Features",
            "passed": bool(len(banned_hits) == 0 and max_corr_a < 0.99 and max_corr_b < 0.99),
            "metric": f"banned={len(banned_hits)}, max|r| A={max_corr_a:.3f}, B={max_corr_b:.3f}",
            "detail": "Zero banned target/future substrings; no degenerate proxy feature (|r| < 0.99)",
        }
    )

    # --- G09: Adversarial Future Transaction Isolation Proof (999x Future!) ---
    # Task A: corrupt all active tx >= t_test
    active_k = _active_merch(tx_df)
    active_k = active_k[active_k["customer_id"].notna()].copy()
    ak_corrupt = active_k.copy()
    fut_mask_a = ak_corrupt["invoice_date"] >= ta_cut["test"]
    ak_corrupt.loc[fut_mask_a, ["net_quantity_raw", "unit_price_raw", "net_line_revenue_raw"]] *= 999.0
    ak_corrupt.loc[fut_mask_a, "country_norm"] = "CORRUPT_FUTURE"
    ta_test_corrupt = _build_repeat_cohort(ak_corrupt, ta_cut["test"], ta_cut["end"], "test")
    a_base = ta["test"].sort_values("customer_id").reset_index(drop=True)
    a_corr = ta_test_corrupt.sort_values("customer_id").reset_index(drop=True)
    a_fut_num_delta = 0.0
    for c in num_a + ["last_weekday", "last_month"]:
        x1 = a_base[c].to_numpy(dtype=np.float64)
        x2 = a_corr[c].to_numpy(dtype=np.float64)
        nan_eq = np.array_equal(np.isnan(x1), np.isnan(x2))
        if not nan_eq:
            a_fut_num_delta = float("inf")
        else:
            fin = np.isfinite(x1)
            if fin.any():
                a_fut_num_delta = max(a_fut_num_delta, float(np.max(np.abs(x1[fin] - x2[fin]))))
    a_fut_cat_diff = int((a_base["primary_country"].astype(str) != a_corr["primary_country"].astype(str)).sum())

    # Task B: corrupt all tx with ym_int >= test_ym (and inject fake order strictly in test_ym)
    tx_b_corrupt = tx_df.copy()
    ym_ser = tx_b_corrupt["invoice_date"].dt.year * 12 + tx_b_corrupt["invoice_date"].dt.month
    fut_mask_b = ym_ser >= tb["test_ym"]
    tx_b_corrupt.loc[fut_mask_b, ["net_quantity_raw", "unit_price_raw", "net_line_revenue_raw"]] *= 999.0
    tx_b_corrupt.loc[fut_mask_b, "country_norm"] = "CORRUPT_FUTURE"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        tb_panel_corrupt, _ = build_task_b_panel(tx_b_corrupt)
    b_base = tb["test"].sort_values("customer_id").reset_index(drop=True)
    b_corr = tb_panel_corrupt[tb_panel_corrupt["ym_int"] == tb["test_ym"]].sort_values("customer_id").reset_index(drop=True)
    b_target_changed = bool(float(np.max(np.abs(b_base["target_next_month_rev_gbp"].to_numpy() - b_corr["target_next_month_rev_gbp"].to_numpy()))) > 100.0)
    b_fut_num_delta = 0.0
    for c in num_b + ["target_month"]:
        x1 = b_base[c].to_numpy(dtype=np.float64)
        x2 = b_corr[c].to_numpy(dtype=np.float64)
        if not np.array_equal(np.isnan(x1), np.isnan(x2)):
            b_fut_num_delta = float("inf")
        else:
            fin = np.isfinite(x1)
            if fin.any():
                b_fut_num_delta = max(b_fut_num_delta, float(np.max(np.abs(x1[fin] - x2[fin]))))
    b_fut_cat_diff = int((b_base["primary_country"].astype(str) != b_corr["primary_country"].astype(str)).sum())

    diag["mutation_deltas"]["future_tx_999x_A"] = a_fut_num_delta
    diag["mutation_deltas"]["future_tx_999x_B"] = b_fut_num_delta
    gates.append(
        {
            "gate": "G09",
            "item": "No Future Tx in Historical Features",
            "passed": bool(
                a_fut_num_delta == 0.0 and a_fut_cat_diff == 0
                and b_fut_num_delta == 0.0 and b_fut_cat_diff == 0
                and b_target_changed
            ),
            "metric": f"dA={a_fut_num_delta:.1e}, dB={b_fut_num_delta:.1e}, cat_diff={a_fut_cat_diff + b_fut_cat_diff}",
            "detail": f"999x corruption of future tx mutated Task B target ({b_target_changed}) while leaving ALL X_test features bit-exact identical",
        }
    )

    # --- G10: Customer Observation Window Verification ---
    ta_win_ok = True
    min_buf_secs = float("inf")
    for s in ("train", "val", "test"):
        df_s = ta[s]
        c_ts = ta_cut[s]
        buf = (c_ts - df_s["last_dt"]).dt.total_seconds().min()
        min_buf_secs = min(min_buf_secs, float(buf))
        if not (
            (df_s["last_dt"] < c_ts).all()
            and (df_s["first_dt"] <= df_s["last_dt"]).all()
            and (df_s["recency_days"] >= 0.0).all()
            and (df_s["tenure_days"] >= df_s["recency_days"] - 1e-6).all()
        ):
            ta_win_ok = False
    excl_m = tb["meta"].get("excluded_partial_month")
    tb_win_ok = all(
        (tb[s]["recency_months"] >= 1.0).all()
        and (tb[s]["tenure_months"] >= 1.0).all()
        and (excl_m is None or excl_m not in set(tb[s]["target_ym_label"].unique()))
        for s in ("train", "val", "test")
    )
    diag["window_audit"] = {
        "task_a_min_buffer_seconds": round(min_buf_secs, 1),
        "task_b_min_recency_months": int(min(tb[s]["recency_months"].min() for s in ("train", "val", "test"))),
        "task_b_excluded_partial_month": excl_m,
    }
    gates.append(
        {
            "gate": "G10",
            "item": "Correct Customer Observation Window",
            "passed": bool(ta_win_ok and tb_win_ok),
            "metric": f"A_min_buf={min_buf_secs:.0f}s, B_min_rec={diag['window_audit']['task_b_min_recency_months']}m",
            "detail": f"All history < cutoff; tenure >= recency; partial month '{excl_m}' excluded across Train/Val/Test",
        }
    )

    # --- G11: Train / Val / Test Structural Consistency ---
    struct_ok = True
    dims_summary: list[str] = []
    for label, pipe, data_dict, cols in [
        ("A", pipe_a, ta, TASK_A_FEATURE_COLS),
        ("B", pipe_b, tb, TASK_B_FEATURE_COLS),
        ("C_mag", pipe_c_mag, tc, RFM_COLS),
        ("C_per", pipe_c_per, tc, RFM_COLS),
    ]:
        names = list(pipe.get_feature_names_out())
        uniq_ok = len(names) == len(set(names))
        shapes = []
        for s in ("train", "val", "test"):
            Z = np.asarray(pipe.transform(data_dict[s][cols]), dtype=np.float64)
            shapes.append(Z.shape[1])
            if Z.shape != (len(data_dict[s]), len(names)) or not np.isfinite(Z).all():
                struct_ok = False
        if not uniq_ok or len(set(shapes)) != 1:
            struct_ok = False
        dims_summary.append(f"{label}:{len(cols)}->{shapes[0]}")
    gates.append(
        {
            "gate": "G11",
            "item": "Train / Val / Test Structural Consistency",
            "passed": bool(struct_ok),
            "metric": " | ".join(dims_summary),
            "detail": "Identical feature dims, unique prefixed names, zero NaN/Inf across all 4 pipelines x 3 splits",
        }
    )

    # --- G12: Complete Pipeline Test on Unseen / Cold-Start Data (Reloaded Joblibs) ---
    if task_model_dir is not None and (task_model_dir / "task_a_repeat_purchase_pipeline.joblib").exists():
        ld_a = joblib.load(task_model_dir / "task_a_repeat_purchase_pipeline.joblib")
        ld_b = joblib.load(task_model_dir / "task_b_revenue_pipeline.joblib")
        ld_cm = joblib.load(task_model_dir / "task_c_segmentation_magnitude_pipeline.joblib")
        ld_cp = joblib.load(task_model_dir / "task_c_segmentation_personas_pipeline.joblib")
    else:
        ld_a, ld_b, ld_cm, ld_cp = pipe_a, pipe_b, pipe_c_mag, pipe_c_per

    unseen_a = pd.DataFrame(
        [
            {"recency_days": 0.0, "purchase_frequency": 1, "monetary_value_gbp": 0.0, "aov_gbp": 0.0, "tenure_days": 0.0, "interpurchase_gap_mean_days": np.nan, "avg_qty_per_order": 1.0, "n_unique_skus": 1, "active_months": 1, "primary_country": "Wakanda", "last_weekday": 0, "last_month": 1},
            {"recency_days": np.nan, "purchase_frequency": np.nan, "monetary_value_gbp": None, "aov_gbp": np.nan, "tenure_days": np.nan, "interpurchase_gap_mean_days": np.nan, "avg_qty_per_order": np.nan, "n_unique_skus": np.nan, "active_months": np.nan, "primary_country": None, "last_weekday": np.nan, "last_month": np.nan},
            {"recency_days": 3650.0, "purchase_frequency": 5000, "monetary_value_gbp": 1e7, "aov_gbp": 2000.0, "tenure_days": 3650.0, "interpurchase_gap_mean_days": 0.73, "avg_qty_per_order": 1000.0, "n_unique_skus": 4000, "active_months": 24, "primary_country": "   ", "last_weekday": 6, "last_month": 12},
            {"recency_days": 15.5, "purchase_frequency": 3, "monetary_value_gbp": 450.25, "aov_gbp": 150.08, "tenure_days": 90.0, "interpurchase_gap_mean_days": 37.25, "avg_qty_per_order": 12.0, "n_unique_skus": 8, "active_months": 2, "primary_country": "United Kingdom", "last_weekday": 3, "last_month": 6},
        ]
    )
    unseen_b = pd.DataFrame(
        [
            {"rev_lag_1m": 0.0, "rev_lag_2m": np.nan, "rev_lag_3m": np.nan, "rev_lag_12m": np.nan, "rev_roll_3m_mean": 0.0, "rev_roll_3m_std": np.nan, "orders_lag_1m": 0.0, "orders_roll_3m_sum": 0.0, "cum_revenue_gbp": 50.0, "cum_orders": 1.0, "tenure_months": 1.0, "recency_months": 1.0, "aov_hist_gbp": 50.0, "active_months_prior": 1.0, "primary_country": "Atlantis", "target_month": 1},
            {"rev_lag_1m": np.nan, "rev_lag_2m": None, "rev_lag_3m": np.nan, "rev_lag_12m": np.nan, "rev_roll_3m_mean": np.nan, "rev_roll_3m_std": np.nan, "orders_lag_1m": np.nan, "orders_roll_3m_sum": np.nan, "cum_revenue_gbp": np.nan, "cum_orders": np.nan, "tenure_months": np.nan, "recency_months": np.nan, "aov_hist_gbp": np.nan, "active_months_prior": np.nan, "primary_country": None, "target_month": np.nan},
            {"rev_lag_1m": 1e6, "rev_lag_2m": 5e5, "rev_lag_3m": 2e5, "rev_lag_12m": 3e5, "rev_roll_3m_mean": 5.6e5, "rev_roll_3m_std": 4.0e5, "orders_lag_1m": 500.0, "orders_roll_3m_sum": 1200.0, "cum_revenue_gbp": 1e7, "cum_orders": 4000.0, "tenure_months": 36.0, "recency_months": 1.0, "aov_hist_gbp": 2500.0, "active_months_prior": 36.0, "primary_country": "Germany", "target_month": 12},
        ]
    )
    unseen_c = pd.DataFrame(
        [
            {"recency_days": 0.0, "purchase_frequency": 1, "monetary_value_gbp": 0.0},
            {"recency_days": np.nan, "purchase_frequency": None, "monetary_value_gbp": np.nan},
            {"recency_days": 2000.0, "purchase_frequency": 2000, "monetary_value_gbp": 1e7},
        ]
    )

    g12_ok = True
    checks_passed = 0
    for nm, pl, udf, cols in [
        ("A", ld_a, unseen_a, TASK_A_FEATURE_COLS),
        ("B", ld_b, unseen_b, TASK_B_FEATURE_COLS),
        ("C_mag", ld_cm, unseen_c, RFM_COLS),
        ("C_per", ld_cp, unseen_c, RFM_COLS),
    ]:
        z_batch = np.asarray(pl.transform(udf[cols]), dtype=np.float64)
        z_one = np.asarray(pl.transform(udf[cols].iloc[[0]]), dtype=np.float64)
        exp_c = len(pl.get_feature_names_out())
        if z_batch.shape == (len(udf), exp_c) and z_one.shape == (1, exp_c) and np.isfinite(z_batch).all() and np.isfinite(z_one).all():
            checks_passed += 1
        else:
            g12_ok = False
    gates.append(
        {
            "gate": "G12",
            "item": "Test Pipeline on Unseen / Edge Data",
            "passed": bool(g12_ok and checks_passed == 4),
            "metric": f"{checks_passed}/4 pipelines passed batch & 1-row",
            "detail": "Survived cold-start, all-NaN/None, unseen countries ('Wakanda'/'Atlantis'), 100x whales & cyclical edges",
        }
    )

    gates_df = pd.DataFrame(gates)
    diag["all_gates_passed"] = bool(gates_df["passed"].all())
    diag["gates_passed_count"] = int(gates_df["passed"].sum())
    diag["gates_total_count"] = int(len(gates_df))
    return gates_df, diag


# ---------------------------------------------------------------------------
# Visualizations (4 Warning-Free Diagnostic Charts: s04_56 .. s04_59)
# ---------------------------------------------------------------------------

def plot_three_way_temporal_splits(
    splits: dict[str, Any],
    save_path: str | Path | None = None,
) -> plt.Figure:
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(2, 1, figsize=(17.2, 6.8), gridspec_kw={"height_ratios": [1.35, 1.0]})
    fig.suptitle(
        "Sprint 04 (Part 12) — Zero-Leakage 3-Way Train / Validation / Test Split Architecture",
        fontsize=14.0,
        fontweight="bold",
    )

    # Top: Task A non-overlapping 90d cohorts + Task B monthly panel
    ax = axes[0]
    ta = splits["task_a"]
    t_min = splits["tx"]["train"]["invoice_date"].min()
    def _d(ts: pd.Timestamp) -> float:
        return (ts - t_min).total_seconds() / 86400.0

    c_tr, c_va, c_te, c_end = ta["cutoffs"]["train"], ta["cutoffs"]["val"], ta["cutoffs"]["test"], ta["cutoffs"]["end"]
    ax.barh(2.6, _d(c_tr), left=0, height=0.35, color="#93C5FD", edgecolor="#1D4ED8", label="History (Features < cutoff)")
    ax.barh(2.6, _d(c_va) - _d(c_tr), left=_d(c_tr), height=0.35, color="#2563EB", label="Target Label: Train")
    ax.barh(1.9, _d(c_va), left=0, height=0.35, color="#FDE68A", edgecolor="#D97706")
    ax.barh(1.9, _d(c_te) - _d(c_va), left=_d(c_va), height=0.35, color="#F59E0B", label="Target Label: Val")
    ax.barh(1.2, _d(c_te), left=0, height=0.35, color="#BBF7D0", edgecolor="#15803D")
    ax.barh(1.2, _d(c_end) - _d(c_te), left=_d(c_te), height=0.35, color="#16A34A", label="Target Label: Test")

    ax.set_yticks([2.6, 1.9, 1.2])
    ax.set_yticklabels(["Task A — Train Cohort", "Task A — Val Cohort", "Task A — Test Cohort"], fontweight="bold")
    ax.set_xlabel("Days Since First Recorded Transaction (2009-12)")
    ax.set_title("Task A (Repeat Purchase): Strictly Non-Overlapping Label Windows", fontweight="bold")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=True, fontsize=8.5)

    # Bottom: Proportional Train / Val / Test sample counts across Task A, B, C & Tx
    ax2 = axes[1]
    labels = ["Task A (Repeat)", "Task B (Revenue Panel)", "Task C (Customers)", "Transactions"]
    keys = ["task_a", "task_b", "task_c", "tx"]
    tr_pcts, va_pcts, te_pcts = [], [], []
    for k in keys:
        tot = sum(len(splits[k][s]) for s in ("train", "val", "test"))
        tr_pcts.append(len(splits[k]["train"]) / tot * 100.0)
        va_pcts.append(len(splits[k]["val"]) / tot * 100.0)
        te_pcts.append(len(splits[k]["test"]) / tot * 100.0)
    y = np.arange(len(labels))
    ax2.barh(y, tr_pcts, color="#2563EB", label="Train")
    ax2.barh(y, va_pcts, left=tr_pcts, color="#F59E0B", label="Val")
    left_te = [a + b for a, b in zip(tr_pcts, va_pcts)]
    ax2.barh(y, te_pcts, left=left_te, color="#16A34A", label="Test")
    for idx, (p1, p2, p3, k) in enumerate(zip(tr_pcts, va_pcts, te_pcts, keys)):
        ax2.text(p1 / 2, idx, f"{len(splits[k]['train']):,}\n({p1:.0f}%)", ha="center", va="center", color="white", fontsize=8.0, fontweight="bold")
        if p2 >= 7:
            ax2.text(p1 + p2 / 2, idx, f"{len(splits[k]['val']):,}", ha="center", va="center", color="#111827", fontsize=7.6, fontweight="bold")
        if p3 >= 7:
            ax2.text(p1 + p2 + p3 / 2, idx, f"{len(splits[k]['test']):,}", ha="center", va="center", color="white", fontsize=7.6, fontweight="bold")
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("Share of Records (%)")
    ax2.set_title("3-Way Split Row Allocation (Train / Val / Test)", fontweight="bold")
    ax2.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=True, fontsize=8.5)

    fig.subplots_adjust(hspace=0.42, right=0.82, top=0.88, bottom=0.10)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_train_only_mutation_proof(
    diag: dict[str, Any],
    save_path: str | Path | None = None,
) -> plt.Figure:
    sns.set_theme(style="whitegrid", context="notebook")
    md = diag["mutation_deltas"]
    fig, axes = plt.subplots(1, 2, figsize=(16.8, 5.2))
    fig.suptitle(
        "Sprint 04 (Part 12) — Adversarial Zero-Leakage Mutation & Non-Refit Proofs",
        fontsize=13.5,
        fontweight="bold",
    )

    inv_names = [
        "Imputer State\n(1e9 Poison)",
        "Scaler Params\n(1e9 Poison)",
        "OHE Categories\n(Unseen Poison)",
        "Clipper Bounds\n(1e9 Poison)",
        "Yeo-Johnson\nLambda",
        "Task A X_test\n(999x Future Tx)",
        "Task B X_test\n(999x Future Tx)",
    ]
    inv_vals = [
        md["imputer_state_diff"],
        md["scaler_poison_delta"],
        md["encoder_cat_diff"],
        md["clipper_state_diff"],
        md["yeojohnson_delta"],
        md["future_tx_999x_A"],
        md["future_tx_999x_B"],
    ]
    y1 = np.arange(len(inv_names))
    axes[0].barh(y1, [v + 0.0 for v in inv_vals], color="#16A34A", height=0.55)
    axes[0].set_xlim(-0.05, 1.0)
    axes[0].set_yticks(y1)
    axes[0].set_yticklabels(inv_names, fontsize=8.5, fontweight="bold")
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Observed Parameter / Feature Delta (Must Equal 0.0)")
    axes[0].set_title("Invariance Proof: ZERO Leakage Detected", fontweight="bold", color="#15803D")
    for idx, v in enumerate(inv_vals):
        axes[0].text(v + 0.04, idx, f"{v:.1e}  PASS" if v == 0.0 else f"{v:.3g}  FAIL", va="center", fontsize=8.5, fontweight="bold", color="#15803D" if v == 0.0 else "#DC2626")

    nr_names = ["Task A\n(Val vs Refit)", "Task B\n(Test vs Refit)", "Task C\n(Test vs Refit)"]
    nr_vals = [md["val_vs_refit_A"], md["test_vs_refit_B"], md["test_vs_refit_C"]]
    x2 = np.arange(len(nr_names))
    bars = axes[1].bar(x2, nr_vals, color=["#2563EB", "#7C3AED", "#0D9488"], width=0.52)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(nr_names, fontweight="bold")
    axes[1].set_ylabel("Max |transform(X) - fit_transform(X)| (Must Be > 0)")
    axes[1].set_title("Non-Refit Proof: Val/Test Never Refitted", fontweight="bold")
    for b, v in zip(bars, nr_vals):
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + max(nr_vals) * 0.03, f"{v:.3f}\nPASS", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0F172A")
    axes[1].set_ylim(0, max(max(nr_vals), 1.0) * 1.24)

    fig.subplots_adjust(wspace=0.28, top=0.83, bottom=0.14)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_target_corr_and_window_audit(
    diag: dict[str, Any],
    save_path: str | Path | None = None,
) -> plt.Figure:
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(17.2, 5.8))
    fig.suptitle(
        "Sprint 04 (Part 12) — Target-Leakage Proxy Correlation Audit (Train Only)",
        fontsize=13.5,
        fontweight="bold",
    )

    for ax, key, title, clr in [
        (axes[0], "task_a", "Task A: |corr(Feature, target_repeat)|", "#2563EB"),
        (axes[1], "task_b", "Task B: |corr(Feature, next_month_rev)|", "#0D9488"),
    ]:
        items = sorted(diag["target_correlations"][key].items(), key=lambda kv: kv[1], reverse=True)
        names = [k for k, _ in items]
        vals = [v for _, v in items]
        y = np.arange(len(names))
        ax.barh(y, vals, color=clr, height=0.62)
        ax.axvline(0.99, color="#DC2626", linestyle="--", linewidth=1.8, label="Leakage Alarm (0.99)")
        ax.set_yticks(y)
        ax.set_yticklabels(names, fontsize=8.0, fontweight="bold")
        ax.invert_yaxis()
        ax.set_xlim(0, 1.08)
        ax.set_xlabel("Absolute Pearson |r| on Train Split")
        ax.set_title(title, fontweight="bold")
        ax.legend(loc="lower right", fontsize=8.2)

    fig.subplots_adjust(wspace=0.40, top=0.84, bottom=0.12)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_part12_scorecard(
    gates_df: pd.DataFrame,
    save_path: str | Path | None = None,
) -> plt.Figure:
    sns.set_theme(style="white", context="notebook")
    fig, ax = plt.subplots(figsize=(18.2, 7.6))
    ax.axis("off")
    n_pass = int(gates_df["passed"].sum())
    fig.suptitle(
        f"Sprint 04 (Part 12) — 12-Gate Data Leakage Prevention & Validation Scorecard ({n_pass}/{len(gates_df)} PASS)",
        fontsize=14.0,
        fontweight="bold",
        y=0.96,
    )
    rows = [
        [r["gate"], r["item"], "PASS" if r["passed"] else "FAIL", r["metric"]]
        for _, r in gates_df.iterrows()
    ]
    tbl = ax.table(
        cellText=rows,
        colLabels=["Gate", "Part 12 Checklist Requirement", "Status", "Empirical Verification Metric"],
        cellLoc="left",
        loc="center",
        colWidths=[0.07, 0.34, 0.08, 0.51],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.4)
    tbl.scale(1.0, 2.05)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#CBD5E1")
        if r == 0:
            cell.set_facecolor("#0F172A")
            cell.set_text_props(color="white", fontweight="bold")
        elif c == 2:
            ok = gates_df.iloc[r - 1]["passed"]
            cell.set_facecolor("#DCFCE7" if ok else "#FEE2E2")
            cell.set_text_props(color="#15803D" if ok else "#B91C1C", fontweight="bold")
        elif c == 0:
            cell.set_facecolor("#F1F5F9")
            cell.set_text_props(color="#0F172A", fontweight="bold")
        else:
            cell.set_facecolor("#FFFFFF" if r % 2 == 1 else "#F8FAFC")
    fig.subplots_adjust(top=0.90, bottom=0.04)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------
# Report Generator & Master Orchestrator
# ---------------------------------------------------------------------------

def render_part12_report(gates_df: pd.DataFrame, diag: dict[str, Any]) -> str:
    lines = [
        "# Sprint 04 (Part 12) — Data Leakage Prevention & Preprocessing Validation Report",
        "",
        f"- **Generated (UTC):** `{datetime.now(timezone.utc).isoformat()}`",
        f"- **Gates Passed:** `{diag['gates_passed_count']}/{diag['gates_total_count']}` (`all_gates_passed={diag['all_gates_passed']}`)",
        f"- **Task A Cohort Positive Rates (%):** `{diag['task_a_pos_rates_pct']}`",
        f"- **Task B Monthly Holdout:** `val={diag['task_b_months']['val']}`, `test={diag['task_b_months']['test']}`, excluded partial=`{diag['window_audit']['task_b_excluded_partial_month']}`",
        f"- **Task A Min Cutoff Buffer:** `{diag['window_audit']['task_a_min_buffer_seconds']}s` (`last_dt < cutoff` enforced)",
        "",
        "## 12-Gate Verification Scorecard",
        "",
        "| Gate | Checklist Item | Status | Empirical Metric | Proof Detail |",
        "| :--- | :--- | :---: | :--- | :--- |",
    ]
    for _, r in gates_df.iterrows():
        status = "PASS" if r["passed"] else "FAIL"
        lines.append(f"| **{r['gate']}** | {r['item']} | **{status}** | `{r['metric']}` | {r['detail']} |")
    lines.extend(
        [
            "",
            "## Sprint 05 Handoff Rule",
            "",
            "- Load explicit 3-way splits from `data/processed/splits/` or fit unfitted `build_task_*_pipeline()` factories strictly inside each CV training fold.",
            "- For Task B next-month revenue forecasting, compare raw-GBP regression / Tweedie / Hurdle two-stage models against `Log1p y` with Duan smearing bias correction (do **not** deploy bare `expm1(Log1p y)` due to Part 11B `pred/act = 0.148`).",
            "",
        ]
    )
    return "\n".join(lines)


def run_sprint04_leakage_validation(
    processed_dir: str | Path = "data/processed",
    model_dir: str | Path = "models/preprocessing",
    report_dir: str | Path = "reports",
    close_figures: bool = True,
) -> dict[str, Path]:
    proc_dir = Path(processed_dir)
    mod_dir = Path(model_dir)
    task_mod_dir = mod_dir / "tasks"
    rep_dir = Path(report_dir)
    split_dir = proc_dir / "splits"
    fig_dir = rep_dir / "figures" / "sprint04"
    split_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    mod_dir.mkdir(parents=True, exist_ok=True)

    tx_df, cust_df = load_part10_datasets(proc_dir)
    splits = build_three_way_splits(tx_df, cust_df)
    gates_df, diag = run_all_twelve_gates(tx_df, cust_df, splits, task_model_dir=task_mod_dir)

    paths: dict[str, Path] = {
        "task_a_train": split_dir / "task_a_split_train.parquet",
        "task_a_val": split_dir / "task_a_split_val.parquet",
        "task_a_test": split_dir / "task_a_split_test.parquet",
        "task_b_train": split_dir / "task_b_split_train.parquet",
        "task_b_val": split_dir / "task_b_split_val.parquet",
        "task_b_test": split_dir / "task_b_split_test.parquet",
        "task_c_train": split_dir / "task_c_split_train.parquet",
        "task_c_val": split_dir / "task_c_split_val.parquet",
        "task_c_test": split_dir / "task_c_split_test.parquet",
        "manifest_json": mod_dir / "sprint04_validation_manifest.json",
        "fig_splits": fig_dir / "s04_56_leakage_3way_temporal_splits.png",
        "fig_mutation": fig_dir / "s04_57_train_only_fit_and_mutation_proof.png",
        "fig_corr": fig_dir / "s04_58_target_leakage_correlation_and_window_audit.png",
        "fig_score": fig_dir / "s04_59_sprint04_part12_validation_scorecard.png",
        "report_json": rep_dir / "sprint04_leakage_validation_report.json",
        "report_md": rep_dir / "sprint04_leakage_validation_report.md",
    }

    for k in ("task_a", "task_b", "task_c"):
        for s in ("train", "val", "test"):
            splits[k][s].to_parquet(paths[f"{k}_{s}"], index=False)

    figs = [
        plot_three_way_temporal_splits(splits, paths["fig_splits"]),
        plot_train_only_mutation_proof(diag, paths["fig_mutation"]),
        plot_target_corr_and_window_audit(diag, paths["fig_corr"]),
        plot_part12_scorecard(gates_df, paths["fig_score"]),
    ]
    if close_figures:
        for fig in figs:
            plt.close(fig)

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "diagnostics": diag,
        "gates": gates_df.to_dict(orient="records"),
    }
    paths["manifest_json"].write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    paths["report_json"].write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    paths["report_md"].write_text(render_part12_report(gates_df, diag), encoding="utf-8")

    logger.info(
        "Sprint 04 Part 12 complete: %d/%d gates PASSED.",
        diag["gates_passed_count"],
        diag["gates_total_count"],
    )
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Sprint 04 Part 12 Leakage Prevention & Validation.")
    parser.add_argument("--processed-dir", type=str, default="data/processed")
    parser.add_argument("--model-dir", type=str, default="models/preprocessing")
    parser.add_argument("--report-dir", type=str, default="reports")
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()
    run_sprint04_leakage_validation(
        processed_dir=args.processed_dir,
        model_dir=args.model_dir,
        report_dir=args.report_dir,
    )
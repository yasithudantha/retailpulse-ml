"""
Sprint 04 (Part 04) — Anomaly Flag Refinement & Comprehensive Data Transformation
Pipeline for RetailPulse.

Covers:
  - Targeted Anomaly Refinements from Parts 01-03 audit:
      1. `is_b2b_bulk_refined` (fixes £58.41 over-flagging on 10-12 unit gift lines)
      2. `is_sku_price_spike_anomaly` (isolates SKU-relative spikes like 84016 car flag
         at £1,157 without flagging legitimate £295 kitchen cabinets)
  - 4.A Distribution & Skewness Analysis (Positive / Symmetric / Negative)
  - 4.B Transformation Experiments:
      Log, Log1p, Square Root, Cube Root, Box-Cox (where x > 0), Yeo-Johnson
  - 4.C RetailPulse-Specific Features:
      Monetary Value, Purchase Frequency, Recency (days), Average Order Value (AOV),
      Total Quantity Purchased, Product Selling Price, Transaction Revenue (Line & Invoice),
      plus Customer Order Fulfillment Ratio (natural negatively skewed feature check)

Reads:
  - data/processed/transactions_missing_treated.parquet (fallback: transactions_outlier_treated.parquet)

Generates:
  - data/processed/transactions_transformed.parquet
  - data/processed/customers_transformed.parquet
  - data/processed/sprint04_anomaly_refinement_audit.parquet
  - data/processed/sprint04_pre_transform_distribution.parquet
  - data/processed/sprint04_transformation_experiments.parquet
  - data/processed/sprint04_selected_transformations.parquet
  - reports/figures/sprint04/s04_14_pre_vs_post_skewness.png
  - reports/figures/sprint04/s04_15_transformation_skewness_heatmap.png
  - reports/figures/sprint04/s04_16_retailpulse_customer_transforms_grid.png
  - reports/figures/sprint04/s04_17_price_rev_and_anomaly_refinement.png
  - reports/figures/sprint04/s04_18_qq_normality_before_after.png
  - reports/sprint04_data_transformation_report.json
  - reports/sprint04_data_transformation_report.md
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

logger = logging.getLogger(__name__)


def load_missing_treated_transactions(
    processed_dir: str | Path = "data/processed",
) -> pd.DataFrame:
    """Load Sprint 04 Part 03 transaction table (with safe fallbacks for unit tests)."""
    proc = Path(processed_dir)
    for fname in (
        "transactions_missing_treated.parquet",
        "transactions_outlier_treated.parquet",
        "cleaned_transactions.parquet",
    ):
        fpath = proc / fname
        if fpath.exists():
            df = pd.read_parquet(fpath)
            break
    else:
        raise FileNotFoundError(f"No cleaned/treated transaction parquet found in {proc}.")

    df["invoice_date"] = pd.to_datetime(df["invoice_date"])
    if "net_quantity_raw" not in df.columns:
        df["net_quantity_raw"] = df["net_quantity"].astype(float)
    if "unit_price_raw" not in df.columns:
        df["unit_price_raw"] = df["unit_price"].astype(float)
    if "net_line_revenue_raw" not in df.columns:
        df["net_line_revenue_raw"] = (df["net_quantity_raw"] * df["unit_price_raw"]).round(6)
    if "is_non_merchandise" not in df.columns:
        df["is_non_merchandise"] = False
    if "is_return_or_cancellation" not in df.columns:
        df["is_return_or_cancellation"] = (df["quantity"] < 0) | (df["cancelled_qty"] > 0)
    if "is_b2b_bulk_outlier" not in df.columns:
        df["is_b2b_bulk_outlier"] = False
    if "is_missing_customer_id" not in df.columns:
        df["is_missing_customer_id"] = df["customer_id"].isna()
    return df


def refine_anomaly_flags(
    tx_df: pd.DataFrame,
    price_spike_ratio_thresh: float = 5.0,
    price_spike_abs_floor_gbp: float = 50.0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Execute the two targeted anomaly flag refinements surfaced in Parts 01-03:
      1. `is_sku_price_spike_anomaly`: isolates lines priced > 5x that SKU's own median
         and > £50 (e.g., 84016 car flag at £1,157), preserving legitimate high-ticket
         furniture items whose price ratio is ~1.0x (e.g., 22655/22656 cabinets at £295).
      2. `is_b2b_bulk_refined`: replaces the over-broad £58.41 line-revenue trigger with
         `net_quantity_raw > IQR_upper (26)` OR `net_line_revenue_raw > P99 (£178.21)`.
    """
    tx = tx_df.copy()
    tx["stock_code"] = tx["stock_code"].astype(str).str.strip().str.upper()

    active_mask = (
        (~tx["is_non_merchandise"])
        & (tx["net_quantity_raw"] > 0)
        & (tx["unit_price_raw"] > 0)
    )
    active = tx.loc[active_mask]

    if len(active) > 0:
        sku_stats = (
            active.groupby("stock_code")["unit_price_raw"]
            .agg(sku_median_price="median", sku_obs_count="count")
        )
        tx["sku_median_price_ref"] = tx["stock_code"].map(sku_stats["sku_median_price"]).fillna(tx["unit_price_raw"])
        tx["sku_obs_count_ref"] = tx["stock_code"].map(sku_stats["sku_obs_count"]).fillna(1).astype(int)

        q1_q, q3_q = float(active["net_quantity_raw"].quantile(0.25)), float(active["net_quantity_raw"].quantile(0.75))
        qty_iqr_up = q3_q + 1.5 * (q3_q - q1_q)
        rev_p99 = float(active["net_line_revenue_raw"].quantile(0.99))
    else:
        tx["sku_median_price_ref"] = tx["unit_price_raw"]
        tx["sku_obs_count_ref"] = 1
        qty_iqr_up, rev_p99 = 26.0, 178.21

    tx["price_to_sku_median_ratio"] = np.where(
        tx["sku_median_price_ref"] > 0,
        (tx["unit_price_raw"] / tx["sku_median_price_ref"]).round(2),
        1.0,
    )

    tx["is_sku_price_spike_anomaly"] = (
        (~tx["is_non_merchandise"])
        & (tx["unit_price_raw"] > price_spike_abs_floor_gbp)
        & (tx["price_to_sku_median_ratio"] > price_spike_ratio_thresh)
        & (tx["sku_obs_count_ref"] >= 2)
    )

    tx["is_b2b_bulk_refined"] = (
        (~tx["is_non_merchandise"])
        & (tx["net_quantity_raw"] > 0)
        & ((tx["net_quantity_raw"] > qty_iqr_up) | (tx["net_line_revenue_raw"] > rev_p99))
    )

    # Audit comparison table
    old_bulk_cnt = int(tx["is_b2b_bulk_outlier"].sum())
    new_bulk_cnt = int(tx["is_b2b_bulk_refined"].sum())
    old_bulk_rev = float(tx.loc[tx["is_b2b_bulk_outlier"], "net_line_revenue_raw"].sum())
    new_bulk_rev = float(tx.loc[tx["is_b2b_bulk_refined"], "net_line_revenue_raw"].sum())

    spike_cnt = int(tx["is_sku_price_spike_anomaly"].sum())
    spike_rev = float(tx.loc[tx["is_sku_price_spike_anomaly"], "net_line_revenue_raw"].sum())
    legit_ht_mask = (~tx["is_non_merchandise"]) & (tx["unit_price_raw"] > price_spike_abs_floor_gbp) & (~tx["is_sku_price_spike_anomaly"])

    audit_df = pd.DataFrame(
        [
            {
                "flag_rule": "Old B2B Bulk Flag (qty > 26 OR line_rev > £58.41)",
                "flagged_rows": old_bulk_cnt,
                "flagged_revenue_gbp": round(old_bulk_rev, 2),
                "action_note": "Retained for audit trail; over-flagged 10-12 unit gift lines.",
            },
            {
                "flag_rule": f"Refined B2B Bulk Flag (qty > {qty_iqr_up:.1f} OR line_rev > £{rev_p99:,.2f} P99)",
                "flagged_rows": new_bulk_cnt,
                "flagged_revenue_gbp": round(new_bulk_rev, 2),
                "action_note": "Production flag; isolates true wholesale bulk lines.",
            },
            {
                "flag_rule": f"SKU Price Spike Anomaly (> £{price_spike_abs_floor_gbp:.0f} AND > {price_spike_ratio_thresh:.1f}x SKU median)",
                "flagged_rows": spike_cnt,
                "flagged_revenue_gbp": round(spike_rev, 2),
                "action_note": "Isolated for price-elasticity exclusion (e.g., anomalous 84016 flags).",
            },
            {
                "flag_rule": f"Legitimate High-Ticket Catalog (> £{price_spike_abs_floor_gbp:.0f}, normal SKU ratio)",
                "flagged_rows": int(legit_ht_mask.sum()),
                "flagged_revenue_gbp": round(float(tx.loc[legit_ht_mask, "net_line_revenue_raw"].sum()), 2),
                "action_note": "Retained intact (e.g., vintage kitchen cabinets ~£295).",
            },
        ]
    )

    top_spikes_df = (
        tx.loc[tx["is_sku_price_spike_anomaly"], [
            "invoice_no", "invoice_date", "stock_code", "description",
            "customer_id", "net_quantity_raw", "unit_price_raw",
            "sku_median_price_ref", "price_to_sku_median_ratio",
        ]]
        .sort_values("unit_price_raw", ascending=False)
        .head(10)
        .reset_index(drop=True)
    )

    return tx, audit_df, top_spikes_df


def build_retailpulse_feature_sets(
    tx_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, Any]]]:
    """
    Build all 7 RetailPulse-specific features (+ Invoice Revenue & Order Fulfillment Ratio):
      1. customer_monetary_value_gbp
      2. customer_purchase_frequency
      3. customer_recency_days
      4. customer_aov_gbp
      5. customer_total_quantity
      6. product_selling_price_gbp
      7. line_transaction_revenue_gbp
      8. invoice_transaction_revenue_gbp
      9. customer_order_fulfillment_ratio (supplementary negatively skewed ratio check)
    """
    active = tx_df[
        (~tx_df["is_non_merchandise"])
        & (tx_df["net_quantity_raw"] > 0)
        & (tx_df["unit_price_raw"] > 0)
    ].copy()

    # Invoice-level revenue
    invoice_df = (
        active.groupby("invoice_no", as_index=False)
        .agg(invoice_revenue_gbp=("net_line_revenue_raw", "sum"))
    )

    # Customer-level RFM + Quantity + AOV + Fulfillment Ratio (identified accounts only)
    snapshot_date = tx_df["invoice_date"].max() + pd.Timedelta(days=1)
    ident_active = active[active["customer_id"].notna()].copy()
    ident_all = tx_df[(~tx_df["is_non_merchandise"]) & (tx_df["customer_id"].notna())].copy()

    cust_df = (
        ident_active.groupby("customer_id", as_index=False)
        .agg(
            country=("country", "first"),
            last_purchase_date=("invoice_date", "max"),
            purchase_frequency=("invoice_no", "nunique"),
            distinct_skus=("stock_code", "nunique"),
            total_quantity=("net_quantity_raw", "sum"),
            monetary_value_gbp=("net_line_revenue_raw", "sum"),
            b2b_bulk_refined_lines=("is_b2b_bulk_refined", "sum"),
            price_spike_lines=("is_sku_price_spike_anomaly", "sum"),
        )
        .sort_values("monetary_value_gbp", ascending=False)
        .reset_index(drop=True)
    )

    cancel_agg = (
        ident_all.groupby("customer_id", as_index=False)
        .agg(
            total_cancelled_qty=("cancelled_qty", "sum"),
            total_net_qty_all=("net_quantity_raw", "sum"),
        )
    )
    cust_df = cust_df.merge(cancel_agg, on="customer_id", how="left")
    cust_df["total_cancelled_qty"] = cust_df["total_cancelled_qty"].fillna(0.0)
    cust_df["total_net_qty_all"] = cust_df["total_net_qty_all"].fillna(cust_df["total_quantity"])

    cust_df["recency_days"] = (
        (snapshot_date - cust_df["last_purchase_date"]).dt.total_seconds() / 86400.0
    ).round(2)
    cust_df["monetary_value_gbp"] = cust_df["monetary_value_gbp"].round(2)
    cust_df["aov_gbp"] = (
        cust_df["monetary_value_gbp"] / cust_df["purchase_frequency"].clip(lower=1)
    ).round(2)
    denom = (cust_df["total_net_qty_all"] + cust_df["total_cancelled_qty"]).clip(lower=1e-9)
    cust_df["order_fulfillment_ratio"] = (cust_df["total_net_qty_all"] / denom).clip(0.0, 1.0).round(6)

    feature_meta: dict[str, dict[str, Any]] = {
        "customer_monetary_value_gbp": {
            "label": "Customer Monetary Value (£)",
            "granularity": "Customer",
            "series": cust_df["monetary_value_gbp"].astype(float),
        },
        "customer_purchase_frequency": {
            "label": "Customer Purchase Frequency (Orders)",
            "granularity": "Customer",
            "series": cust_df["purchase_frequency"].astype(float),
        },
        "customer_recency_days": {
            "label": "Customer Recency (Days)",
            "granularity": "Customer",
            "series": cust_df["recency_days"].astype(float),
        },
        "customer_aov_gbp": {
            "label": "Customer Average Order Value (£)",
            "granularity": "Customer",
            "series": cust_df["aov_gbp"].astype(float),
        },
        "customer_total_quantity": {
            "label": "Customer Total Quantity (Units)",
            "granularity": "Customer",
            "series": cust_df["total_quantity"].astype(float),
        },
        "product_selling_price_gbp": {
            "label": "Product Selling Price (£)",
            "granularity": "Transaction Line",
            "series": active["unit_price_raw"].astype(float),
        },
        "line_transaction_revenue_gbp": {
            "label": "Line Transaction Revenue (£)",
            "granularity": "Transaction Line",
            "series": active["net_line_revenue_raw"].astype(float),
        },
        "invoice_transaction_revenue_gbp": {
            "label": "Invoice Transaction Revenue (£)",
            "granularity": "Invoice / Order",
            "series": invoice_df["invoice_revenue_gbp"].astype(float),
        },
        "customer_order_fulfillment_ratio": {
            "label": "Customer Order Fulfillment Ratio (0-1)",
            "granularity": "Customer",
            "series": cust_df["order_fulfillment_ratio"].astype(float),
        },
    }

    return cust_df, invoice_df, feature_meta


def _safe_skew(arr: np.ndarray) -> float:
    arr = arr[np.isfinite(arr)]
    if len(arr) < 3 or np.std(arr) < 1e-12:
        return 0.0
    return float(stats.skew(arr, bias=False))


def _safe_kurtosis(arr: np.ndarray) -> float:
    arr = arr[np.isfinite(arr)]
    if len(arr) < 4 or np.std(arr) < 1e-12:
        return 0.0
    return float(stats.kurtosis(arr, bias=False))


def _safe_ks_normal(arr: np.ndarray, max_n: int = 10000, seed: int = 42) -> float:
    arr = arr[np.isfinite(arr)]
    if len(arr) < 5:
        return 0.0
    sd = float(np.std(arr))
    if sd < 1e-12:
        return 1.0
    if len(arr) > max_n:
        rng = np.random.default_rng(seed)
        arr = rng.choice(arr, size=max_n, replace=False)
    z = (arr - float(np.mean(arr))) / float(np.std(arr))
    return float(stats.kstest(z, "norm").statistic)


def analyze_pre_transform_distributions(
    feature_meta: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    """4.A Pre-transformation distribution profiling and skewness classification."""
    rows: list[dict[str, Any]] = []
    for fkey, meta in feature_meta.items():
        arr = meta["series"].dropna().to_numpy(dtype=float)
        if len(arr) == 0:
            continue
        sk = _safe_skew(arr)
        kurt = _safe_kurtosis(arr)
        ks_norm = _safe_ks_normal(arr)
        q1, med, q3 = np.quantile(arr, [0.25, 0.50, 0.75])

        if sk > 0.5:
            direction = "Positively Skewed (> +0.5)"
        elif sk < -0.5:
            direction = "Negatively Skewed (< -0.5)"
        else:
            direction = "Approximately Symmetric [-0.5, +0.5]"

        if abs(sk) > 1.0:
            priority = "High — Strongly Recommended"
        elif abs(sk) > 0.5:
            priority = "Moderate — Beneficial"
        else:
            priority = "Low — Near Symmetric"

        rows.append(
            {
                "feature_key": fkey,
                "feature_label": meta["label"],
                "granularity": meta["granularity"],
                "count": int(len(arr)),
                "min": round(float(np.min(arr)), 4),
                "max": round(float(np.max(arr)), 4),
                "has_zeros": bool(np.any(arr == 0)),
                "mean": round(float(np.mean(arr)), 4),
                "median": round(float(med), 4),
                "sd": round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 4),
                "iqr": round(float(q3 - q1), 4),
                "raw_skewness": round(sk, 4),
                "raw_kurtosis": round(kurt, 4),
                "raw_ks_vs_normal": round(ks_norm, 4),
                "skew_direction": direction,
                "transformation_priority": priority,
            }
        )
    return pd.DataFrame(rows)


def run_transformation_experiments(
    feature_meta: dict[str, dict[str, Any]],
    sample_cap_for_plots: int = 40000,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, np.ndarray]]]:
    """
    4.B Apply & benchmark all 6 mathematical transformations on every RetailPulse feature:
      - Log [ln(x)] (strictly x > 0)
      - Log1p [ln(1 + x)] (x >= 0)
      - Square Root [sqrt(x)] (x >= 0)
      - Cube Root [cbrt(x)] (all reals)
      - Box-Cox [(x^λ - 1)/λ] (strictly x > 0)
      - Yeo-Johnson (all reals)

    Returns:
      - exp_df: full comparison table (features × methods)
      - selected_df: best recommended transform per feature (with parsimony tie-breaker)
      - plot_arrays: subsampled dict[feature_key][method_key] -> np.ndarray for crisp charting
    """
    exp_rows: list[dict[str, Any]] = []
    sel_rows: list[dict[str, Any]] = []
    plot_arrays: dict[str, dict[str, np.ndarray]] = {}
    rng = np.random.default_rng(seed)

    param_free_keys = {"log", "log1p", "sqrt", "cbrt"}

    for fkey, meta in feature_meta.items():
        raw = meta["series"].dropna().to_numpy(dtype=float)
        if len(raw) == 0:
            continue
        raw_skew = _safe_skew(raw)
        is_strictly_pos = bool(np.all(raw > 0))
        is_non_neg = bool(np.all(raw >= 0))
        has_variance = bool(np.std(raw) > 1e-12)

        idx = (
            rng.choice(len(raw), size=sample_cap_for_plots, replace=False)
            if len(raw) > sample_cap_for_plots
            else np.arange(len(raw))
        )
        plot_arrays[fkey] = {}

        candidates: list[tuple[str, str, np.ndarray | None, float | None, str]] = [
            ("raw", "0. Raw (Untreated)", raw, None, "Baseline"),
            ("log", "1. Log [ln(x)]", np.log(raw) if is_strictly_pos else None, None, "Requires x > 0"),
            ("log1p", "2. Log1p [ln(1 + x)]", np.log1p(raw) if is_non_neg else None, None, "Requires x >= 0"),
            ("sqrt", "3. Square Root [sqrt(x)]", np.sqrt(raw) if is_non_neg else None, None, "Requires x >= 0"),
            ("cbrt", "4. Cube Root [cbrt(x)]", np.cbrt(raw), None, "Handles any real value"),
        ]

        # Box-Cox (strictly positive + non-constant)
        if is_strictly_pos and has_variance:
            try:
                bc_arr, bc_lam = stats.boxcox(raw)
                candidates.append(("boxcox", "5. Box-Cox [(x^λ-1)/λ]", bc_arr, float(bc_lam), "MLE λ; requires x > 0"))
            except Exception as exc:  # pragma: no cover
                candidates.append(("boxcox", "5. Box-Cox [(x^λ-1)/λ]", None, None, f"Skipped: {exc}"))
        else:
            candidates.append(("boxcox", "5. Box-Cox [(x^λ-1)/λ]", None, None, "N/A (contains x <= 0)"))

        # Yeo-Johnson (any real value + non-constant)
        if has_variance:
            try:
                yj_arr, yj_lam = stats.yeojohnson(raw)
                candidates.append(("yeojohnson", "6. Yeo-Johnson", yj_arr, float(yj_lam), "MLE λ; handles zeros/negatives"))
            except Exception as exc:  # pragma: no cover
                candidates.append(("yeojohnson", "6. Yeo-Johnson", None, None, f"Skipped: {exc}"))
        else:
            candidates.append(("yeojohnson", "6. Yeo-Johnson", None, None, "N/A (constant)"))

        feat_valid_candidates: list[dict[str, Any]] = []
        for m_key, m_label, arr_out, lam, note in candidates:
            if arr_out is None:
                exp_rows.append(
                    {
                        "feature_key": fkey,
                        "feature_label": meta["label"],
                        "method_key": m_key,
                        "method_label": m_label,
                        "applicable": False,
                        "lambda_param": np.nan,
                        "mean": np.nan,
                        "median": np.nan,
                        "sd": np.nan,
                        "skewness": np.nan,
                        "abs_skewness": np.nan,
                        "kurtosis": np.nan,
                        "ks_vs_normal": np.nan,
                        "note": note,
                    }
                )
                continue

            sk_val = _safe_skew(arr_out)
            kt_val = _safe_kurtosis(arr_out)
            ks_val = _safe_ks_normal(arr_out)
            rec = {
                "feature_key": fkey,
                "feature_label": meta["label"],
                "method_key": m_key,
                "method_label": m_label,
                "applicable": True,
                "lambda_param": round(lam, 4) if lam is not None else np.nan,
                "mean": round(float(np.mean(arr_out)), 4),
                "median": round(float(np.median(arr_out)), 4),
                "sd": round(float(np.std(arr_out, ddof=1)) if len(arr_out) > 1 else 0.0, 4),
                "skewness": round(sk_val, 4),
                "abs_skewness": round(abs(sk_val), 4),
                "kurtosis": round(kt_val, 4),
                "ks_vs_normal": round(ks_val, 4),
                "note": note,
            }
            exp_rows.append(rec)
            plot_arrays[fkey][m_key] = arr_out[idx]
            if m_key != "raw":
                feat_valid_candidates.append(rec)

        # Select best transform using min |skewness| + parsimony tie-breaker
        if feat_valid_candidates:
            feat_valid_candidates.sort(key=lambda r: (r["abs_skewness"], r["ks_vs_normal"]))
            best = feat_valid_candidates[0]
            # Prefer interpretable parameter-free transform if within 0.05 |skew| and <= 0.50
            if best["method_key"] not in param_free_keys:
                for cand in feat_valid_candidates:
                    if (
                        cand["method_key"] in param_free_keys
                        and cand["abs_skewness"] <= 0.50
                        and (cand["abs_skewness"] - best["abs_skewness"]) <= 0.05
                    ):
                        best = cand
                        break

            skew_red_pct = round(
                (abs(raw_skew) - best["abs_skewness"]) / max(abs(raw_skew), 1e-9) * 100.0,
                1,
            )
            sel_rows.append(
                {
                    "feature_key": fkey,
                    "feature_label": meta["label"],
                    "granularity": meta["granularity"],
                    "raw_skewness": round(raw_skew, 4),
                    "selected_method_key": best["method_key"],
                    "selected_method_label": best["method_label"],
                    "lambda_param": best["lambda_param"],
                    "post_skewness": best["skewness"],
                    "skew_reduction_pct": skew_red_pct,
                    "post_ks_vs_normal": best["ks_vs_normal"],
                    "leakage_note": (
                        "Refit λ on train fold only in Sprint 05!"
                        if best["method_key"] in {"boxcox", "yeojohnson"}
                        else "Parameter-free (zero leakage risk)."
                    ),
                }
            )

    return pd.DataFrame(exp_rows), pd.DataFrame(sel_rows), plot_arrays


def _apply_named_transform(s: pd.Series, method_key: str) -> pd.Series:
    """Apply a single named transform safely, leaving non-valid domain rows as NaN."""
    arr = s.to_numpy(dtype=float)
    out = np.full(len(arr), np.nan, dtype=float)
    valid_finite = np.isfinite(arr)

    if method_key == "log":
        m = valid_finite & (arr > 0)
        out[m] = np.log(arr[m])
    elif method_key == "log1p":
        m = valid_finite & (arr >= 0)
        out[m] = np.log1p(arr[m])
    elif method_key == "sqrt":
        m = valid_finite & (arr >= 0)
        out[m] = np.sqrt(arr[m])
    elif method_key == "cbrt":
        out[valid_finite] = np.cbrt(arr[valid_finite])
    elif method_key == "boxcox":
        m = valid_finite & (arr > 0)
        if m.sum() > 2 and np.std(arr[m]) > 1e-12:
            out[m], _ = stats.boxcox(arr[m])
    elif method_key == "yeojohnson":
        if valid_finite.sum() > 2 and np.std(arr[valid_finite]) > 1e-12:
            out[valid_finite], _ = stats.yeojohnson(arr[valid_finite])
    else:
        out[valid_finite] = arr[valid_finite]
    return pd.Series(out, index=s.index).round(6)


def attach_transformed_columns(
    tx_df: pd.DataFrame,
    cust_df: pd.DataFrame,
    selected_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attach selected optimal transformed features alongside preserved raw columns."""
    sel_map = selected_df.set_index("feature_key")["selected_method_key"].to_dict()

    cust_out = cust_df.copy()
    cust_col_map = {
        "customer_monetary_value_gbp": "monetary_value_gbp",
        "customer_purchase_frequency": "purchase_frequency",
        "customer_recency_days": "recency_days",
        "customer_aov_gbp": "aov_gbp",
        "customer_total_quantity": "total_quantity",
        "customer_order_fulfillment_ratio": "order_fulfillment_ratio",
    }
    for fkey, col in cust_col_map.items():
        if col in cust_out.columns:
            best_m = sel_map.get(fkey, "log1p")
            cust_out[f"{col}_log1p"] = _apply_named_transform(cust_out[col], "log1p")
            cust_out[f"{col}_sqrt"] = _apply_named_transform(cust_out[col], "sqrt")
            cust_out[f"{col}_cbrt"] = _apply_named_transform(cust_out[col], "cbrt")
            cust_out[f"{col}_yeojohnson"] = _apply_named_transform(cust_out[col], "yeojohnson")
            cust_out[f"{col}_best_tx"] = _apply_named_transform(cust_out[col], best_m)

    tx_out = tx_df.copy()
    tx_col_map = {
        "product_selling_price_gbp": "unit_price_raw",
        "line_transaction_revenue_gbp": "net_line_revenue_raw",
    }
    for fkey, raw_col in tx_col_map.items():
        best_m = sel_map.get(fkey, "log1p")
        base_name = raw_col.replace("_raw", "")
        tx_out[f"{base_name}_best_tx"] = _apply_named_transform(tx_out[raw_col], best_m)

    return tx_out, cust_out


def plot_pre_vs_post_skewness(
    pre_df: pd.DataFrame,
    selected_df: pd.DataFrame,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart 1: Raw Skewness (Positive / Negative) vs. Post-Transformation Skewness."""
    sns.set_theme(style="whitegrid", context="notebook")
    merged = pre_df.merge(
        selected_df[["feature_key", "post_skewness", "selected_method_label", "skew_reduction_pct"]],
        on="feature_key",
        how="left",
    )
    labels = [l.replace("Customer ", "Cust ").replace("Transaction ", "Tx ") for l in merged["feature_label"]]
    y = np.arange(len(merged))

    fig, axes = plt.subplots(1, 2, figsize=(18.0, 6.8))
    fig.suptitle(
        "Sprint 04 (Part 04) — Pre- vs. Post-Transformation Skewness Across RetailPulse Features",
        fontsize=14,
        fontweight="bold",
    )

    # Left: Raw Skewness colored by direction
    colors_raw = [
        "#DC2626" if v > 0.5 else ("#7C3AED" if v < -0.5 else "#0D9488")
        for v in merged["raw_skewness"]
    ]
    bars_l = axes[0].barh(y, merged["raw_skewness"], color=colors_raw, alpha=0.88)
    axes[0].axvline(0, color="#111827", linewidth=1.2)
    axes[0].axvline(0.5, color="#6B7280", linestyle="--", linewidth=1.0)
    axes[0].axvline(-0.5, color="#6B7280", linestyle="--", linewidth=1.0)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontweight="bold", fontsize=9.2)
    axes[0].invert_yaxis()
    axes[0].set_xscale("symlog", linthresh=2.0)
    axes[0].set_title("BEFORE: Raw Skewness (Red=Positive, Purple=Negative)", fontweight="bold")
    axes[0].set_xlabel("Skewness (SymLog Scale)")
    for bar, v in zip(bars_l, merged["raw_skewness"]):
        offset = 0.25 if v >= 0 else -0.25
        ha = "left" if v >= 0 else "right"
        axes[0].text(v + offset, bar.get_y() + bar.get_height() / 2, f"{v:+.2f}", va="center", ha=ha, fontsize=8.0, fontweight="bold")

    # Right: Selected Best Transform Post-Skewness
    bars_r = axes[1].barh(y, merged["post_skewness"], color="#0D9488", alpha=0.90)
    axes[1].axvline(0, color="#111827", linewidth=1.2)
    axes[1].axvspan(-0.5, 0.5, color="#CCFBF1", alpha=0.45, zorder=0, label="Near-Symmetric Target [-0.5, +0.5]")
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(
        [f"{m.split('. ', 1)[-1]}" for m in merged["selected_method_label"]],
        fontweight="bold",
        fontsize=8.8,
    )
    axes[1].invert_yaxis()
    axes[1].set_xlim(-2.6, 2.6)
    axes[1].set_title("AFTER: Selected Best Transform Skewness", fontweight="bold")
    axes[1].set_xlabel("Post-Transformation Skewness")
    axes[1].legend(loc="lower right", fontsize=8.3)
    for bar, v in zip(bars_r, merged["post_skewness"]):
        ha = "left" if v >= 0 else "right"
        dx = 0.06 if v >= 0 else -0.06
        axes[1].text(v + dx, bar.get_y() + bar.get_height() / 2, f"{v:+.2f}", va="center", ha=ha, fontsize=8.2, fontweight="bold")

    fig.subplots_adjust(wspace=0.42, top=0.88)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_transformation_skewness_heatmap(
    exp_df: pd.DataFrame,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart 2: Annotated Heatmap Comparing Post-Transformation |Skewness| Across All 6 Methods."""
    sns.set_theme(style="white", context="notebook")
    order_methods = [
        "0. Raw (Untreated)",
        "1. Log [ln(x)]",
        "2. Log1p [ln(1 + x)]",
        "3. Square Root [sqrt(x)]",
        "4. Cube Root [cbrt(x)]",
        "5. Box-Cox [(x^λ-1)/λ]",
        "6. Yeo-Johnson",
    ]
    piv = exp_df.pivot(index="feature_label", columns="method_label", values="skewness")
    piv = piv[[c for c in order_methods if c in piv.columns]]
    short_cols = ["Raw", "Log\nln(x)", "Log1p\nln(1+x)", "Sqrt", "Cbrt", "Box-Cox", "Yeo-\nJohnson"]

    abs_piv = piv.abs().clip(upper=10.0)
    annot_mat = piv.map(lambda v: "N/A" if pd.isna(v) else f"{v:+.2f}")

    fig, ax = plt.subplots(figsize=(14.5, 6.8))
    sns.heatmap(
        abs_piv,
        annot=annot_mat,
        fmt="",
        cmap="RdYlGn_r",
        vmin=0.0,
        vmax=3.5,
        linewidths=0.8,
        linecolor="white",
        cbar_kws={"label": "|Skewness| (Capped at 10 for Color Scale; Green = Near 0)"},
        ax=ax,
    )
    ax.set_xticklabels(short_cols[: len(piv.columns)], fontweight="bold", rotation=0)
    ax.set_yticklabels([l.replace("Customer ", "Cust ").replace("Transaction ", "Tx ") for l in piv.index], fontweight="bold", rotation=0)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title(
        "Sprint 04 (Part 04) — Skewness Matrix Across All 6 Transformation Methods (Signed Values Shown)",
        fontsize=13.5,
        fontweight="bold",
        pad=14,
    )
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_retailpulse_customer_transforms_grid(
    plot_arrays: dict[str, dict[str, np.ndarray]],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart 3: 5×4 Distribution Grid for All Customer-Specific RetailPulse Features."""
    sns.set_theme(style="whitegrid", context="notebook")
    cust_features = [
        ("customer_monetary_value_gbp", "Monetary Value (£)"),
        ("customer_purchase_frequency", "Frequency (Orders)"),
        ("customer_recency_days", "Recency (Days)"),
        ("customer_aov_gbp", "Avg Order Value (£)"),
        ("customer_total_quantity", "Total Quantity (Units)"),
    ]
    methods = [
        ("raw", "Raw (≤P99)", "#DC2626"),
        ("log1p", "Log1p [ln(1+x)]", "#2563EB"),
        ("boxcox", "Box-Cox (MLE λ)", "#7C3AED"),
        ("yeojohnson", "Yeo-Johnson", "#0D9488"),
    ]

    fig, axes = plt.subplots(len(cust_features), len(methods), figsize=(17.5, 14.5))
    fig.suptitle(
        "Sprint 04 (Part 04) — Customer-Level RetailPulse Feature Distributions Across Transformations",
        fontsize=14,
        fontweight="bold",
    )

    for r_idx, (fkey, short_label) in enumerate(cust_features):
        for c_idx, (m_key, m_title, col) in enumerate(methods):
            ax = axes[r_idx, c_idx]
            arr = plot_arrays.get(fkey, {}).get(m_key)
            if arr is None:
                ax.text(0.5, 0.5, "N/A", ha="center", va="center", fontsize=11, color="#6B7280")
                ax.set_axis_off()
                continue
            vals = arr[arr <= np.quantile(arr, 0.99)] if m_key == "raw" else arr
            ax.hist(vals, bins=26, color=col, alpha=0.84, edgecolor="white")
            sk = _safe_skew(arr)
            if r_idx == 0:
                ax.set_title(f"{m_title}\nSkew = {sk:+.2f}", fontweight="bold", fontsize=10.0)
            else:
                ax.set_title(f"Skew = {sk:+.2f}", fontweight="bold", fontsize=9.5)
            if c_idx == 0:
                ax.set_ylabel(short_label, fontweight="bold", fontsize=9.2)
            ax.tick_params(labelsize=8.0)

    fig.subplots_adjust(hspace=0.45, wspace=0.22, top=0.92)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_price_rev_and_anomaly_refinement(
    plot_arrays: dict[str, dict[str, np.ndarray]],
    selected_df: pd.DataFrame,
    audit_df: pd.DataFrame,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart 4: Product Price / Invoice Revenue Transforms + Anomaly Flag Refinement Impact."""
    sns.set_theme(style="whitegrid", context="notebook")
    sel_map = selected_df.set_index("feature_key")["selected_method_key"].to_dict()

    fig, axes = plt.subplots(2, 2, figsize=(16.5, 10.0))
    fig.suptitle(
        "Sprint 04 (Part 04) — Transaction Price/Revenue Stabilization & Anomaly Flag Refinement",
        fontsize=14,
        fontweight="bold",
    )

    # Top-Left: Product Selling Price (Raw vs Best Transform)
    p_raw = plot_arrays["product_selling_price_gbp"]["raw"]
    p_best_key = sel_map.get("product_selling_price_gbp", "boxcox")
    p_best = plot_arrays["product_selling_price_gbp"].get(p_best_key, p_raw)
    axes[0, 0].hist(p_best, bins=30, color="#0D9488", alpha=0.86, edgecolor="white")
    axes[0, 0].set_title(
        f"Product Selling Price (£) — Best: {p_best_key.upper()}\n(Raw Skew {_safe_skew(p_raw):+.2f} → {_safe_skew(p_best):+.2f})",
        fontweight="bold",
    )
    axes[0, 0].set_ylabel("Count")

    # Top-Right: Invoice Revenue (Raw vs Best Transform)
    r_raw = plot_arrays["invoice_transaction_revenue_gbp"]["raw"]
    r_best_key = sel_map.get("invoice_transaction_revenue_gbp", "yeojohnson")
    r_best = plot_arrays["invoice_transaction_revenue_gbp"].get(r_best_key, r_raw)
    axes[0, 1].hist(r_best, bins=30, color="#2563EB", alpha=0.86, edgecolor="white")
    axes[0, 1].set_title(
        f"Invoice Transaction Revenue (£) — Best: {r_best_key.upper()}\n(Raw Skew {_safe_skew(r_raw):+.2f} → {_safe_skew(r_best):+.2f})",
        fontweight="bold",
    )

    # Bottom-Left: Customer Order Fulfillment Ratio (Negative Skew Example)
    f_raw = plot_arrays["customer_order_fulfillment_ratio"]["raw"]
    axes[1, 0].hist(f_raw, bins=25, color="#7C3AED", alpha=0.85, edgecolor="white")
    axes[1, 0].set_title(
        f"Negatively Skewed Feature: Order Fulfillment Ratio (0–1)\n(Raw Skew = {_safe_skew(f_raw):+.2f} — Tail Toward Returns)",
        fontweight="bold",
    )
    axes[1, 0].set_xlabel("Net Qty / (Net + Cancelled Qty)")
    axes[1, 0].set_ylabel("Customers")

    # Bottom-Right: Refined B2B Flag & SKU Price Spike Audit Counts
    flag_labels = [
        "Old B2B Flag\n(£58.41 threshold)",
        "Refined B2B Flag\n(P99 £178.21)",
        "SKU Price Spike\n(>5x SKU med)",
        "Legit High-Ticket\n(>£50, ~1x med)",
    ]
    counts = audit_df["flagged_rows"].tolist()
    bar_colors = ["#94A3B8", "#2563EB", "#DC2626", "#0D9488"]
    bars = axes[1, 1].bar(flag_labels, counts, color=bar_colors, width=0.52)
    axes[1, 1].yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    axes[1, 1].set_title("Anomaly Flag Refinement Impact (Transaction Lines)", fontweight="bold")
    for bar in bars:
        h = bar.get_height()
        axes[1, 1].text(bar.get_x() + bar.get_width() / 2, h + max(counts) * 0.02, f"{h:,.0f}", ha="center", va="bottom", fontweight="bold", fontsize=8.8)
    axes[1, 1].set_ylim(0, max(max(counts), 1) * 1.18)

    fig.subplots_adjust(hspace=0.35, wspace=0.24, top=0.90)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_qq_normality_before_after(
    plot_arrays: dict[str, dict[str, np.ndarray]],
    selected_df: pd.DataFrame,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart 5: Q-Q Normal Probability Plots (Before Raw vs. After Best Transform)."""
    sns.set_theme(style="whitegrid", context="notebook")
    sel_map = selected_df.set_index("feature_key")["selected_method_key"].to_dict()
    focus = [
        ("customer_monetary_value_gbp", "Monetary Value (£)"),
        ("customer_recency_days", "Recency (Days)"),
        ("customer_aov_gbp", "Avg Order Value (£)"),
        ("invoice_transaction_revenue_gbp", "Invoice Revenue (£)"),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(17.5, 8.2))
    fig.suptitle(
        "Sprint 04 (Part 04) — Normal Q-Q Plots: Before (Raw) vs. After Best Transformation",
        fontsize=14,
        fontweight="bold",
    )

    for c_idx, (fkey, label) in enumerate(focus):
        raw_arr = plot_arrays[fkey]["raw"]
        best_m = sel_map.get(fkey, "log1p")
        best_arr = plot_arrays[fkey].get(best_m, raw_arr)

        # Subsample 1500 points for crisp Q-Q rendering
        sub_r = raw_arr[:1500]
        sub_b = best_arr[:1500]

        stats.probplot(sub_r, dist="norm", plot=axes[0, c_idx])
        axes[0, c_idx].get_lines()[0].set_color("#DC2626")
        axes[0, c_idx].get_lines()[0].set_markersize(3.0)
        axes[0, c_idx].set_title(f"BEFORE (Raw): {label}", fontweight="bold", fontsize=9.6)
        axes[0, c_idx].set_xlabel("")

        stats.probplot(sub_b, dist="norm", plot=axes[1, c_idx])
        axes[1, c_idx].get_lines()[0].set_color("#0D9488")
        axes[1, c_idx].get_lines()[0].set_markersize(3.0)
        axes[1, c_idx].set_title(f"AFTER ({best_m.upper()}): {label}", fontweight="bold", fontsize=9.6)

    fig.subplots_adjust(hspace=0.38, wspace=0.28, top=0.89)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def render_transformation_report(
    audit_df: pd.DataFrame,
    top_spikes_df: pd.DataFrame,
    pre_df: pd.DataFrame,
    exp_df: pd.DataFrame,
    selected_df: pd.DataFrame,
) -> str:
    """Render comprehensive UTF-8 Markdown report for Sprint 04 Part 04."""
    pos_feats = pre_df[pre_df["raw_skewness"] > 0.5]["feature_label"].tolist()
    neg_feats = pre_df[pre_df["raw_skewness"] < -0.5]["feature_label"].tolist()
    sym_feats = pre_df[(pre_df["raw_skewness"] >= -0.5) & (pre_df["raw_skewness"] <= 0.5)]["feature_label"].tolist()

    lines = [
        "# Sprint 04 (Part 04) — Anomaly Refinement & Data Transformation Report",
        "",
        f"- **Generated (UTC):** `{datetime.now(timezone.utc).isoformat()}`",
        f"- **Positively Skewed Raw Features (`skew > +0.5`):** `{len(pos_feats)}` ({', '.join(pos_feats) if pos_feats else 'None'})",
        f"- **Negatively Skewed Raw Features (`skew < -0.5`):** `{len(neg_feats)}` ({', '.join(neg_feats) if neg_feats else 'None'})",
        f"- **Approximately Symmetric Raw Features (`[-0.5, +0.5]`):** `{len(sym_feats)}` ({', '.join(sym_feats) if sym_feats else 'None'})",
        "",
        "## 1. Targeted Anomaly Flag Refinements (Closing Part 01-03 Findings)",
        "",
        "| Flag / Segment Rule | Flagged Rows | Revenue (£) | Production Decision |",
        "| :--- | ---: | ---: | :--- |",
    ]
    for _, r in audit_df.iterrows():
        lines.append(
            f"| **{r['flag_rule']}** | {int(r['flagged_rows']):,} | £{r['flagged_revenue_gbp']:,.2f} | {r['action_note']} |"
        )

    if len(top_spikes_df) > 0:
        lines.extend(
            [
                "",
                "### Sample Isolated SKU Price Spike Anomalies",
                "",
                "| Invoice | StockCode | Description | Unit Price (£) | SKU Median (£) | Price/Median Ratio |",
                "| :--- | :--- | :--- | ---: | ---: | ---: |",
            ]
        )
        for _, r in top_spikes_df.head(6).iterrows():
            lines.append(
                f"| `{r['invoice_no']}` | `{r['stock_code']}` | {r['description']} | "
                f"£{r['unit_price_raw']:,.2f} | £{r['sku_median_price_ref']:,.2f} | **{r['price_to_sku_median_ratio']:,.1f}x** |"
            )

    lines.extend(
        [
            "",
            "## 2. Pre-Transformation Distribution & Skewness Audit (4.A)",
            "",
            "| Feature | Granularity | Count | Mean | Median | SD | Raw Skew | Kurtosis | Direction | Priority |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |",
        ]
    )
    for _, r in pre_df.iterrows():
        lines.append(
            f"| {r['feature_label']} | {r['granularity']} | {int(r['count']):,} | {r['mean']:,.2f} | {r['median']:,.2f} | "
            f"{r['sd']:,.2f} | **{r['raw_skewness']:+.2f}** | {r['raw_kurtosis']:,.1f} | {r['skew_direction']} | {r['transformation_priority']} |"
        )

    lines.extend(
        [
            "",
            "## 3. Selected Optimal Transformation Per RetailPulse Feature (4.B & 4.C)",
            "",
            "| RetailPulse Feature | Granularity | Raw Skew | Selected Best Transform | MLE λ | Post Skew | |Skew| Reduction | Post KS vs Normal | Leakage Safeguard |",
            "| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | :--- |",
        ]
    )
    for _, r in selected_df.iterrows():
        lam_str = "—" if pd.isna(r["lambda_param"]) else f"{r['lambda_param']:.4f}"
        lines.append(
            f"| **{r['feature_label']}** | {r['granularity']} | {r['raw_skewness']:+.2f} | "
            f"`{r['selected_method_label']}` | {lam_str} | **{r['post_skewness']:+.2f}** | "
            f"{r['skew_reduction_pct']:+.1f}% | {r['post_ks_vs_normal']:.4f} | {r['leakage_note']} |"
        )

    lines.extend(
        [
            "",
            "## 4. Full Transformation Experiment Matrix (Log, Log1p, Sqrt, Cbrt, Box-Cox, Yeo-Johnson)",
            "",
            "| Feature | Method | Applicable | λ | Mean | SD | Skewness | Kurtosis | KS vs Normal |",
            "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for _, r in exp_df.iterrows():
        if not r["applicable"]:
            lines.append(f"| {r['feature_label']} | {r['method_label']} | No ({r['note']}) | — | — | — | — | — | — |")
        else:
            lam_s = "—" if pd.isna(r["lambda_param"]) else f"{r['lambda_param']:.4f}"
            lines.append(
                f"| {r['feature_label']} | {r['method_label']} | Yes | {lam_s} | {r['mean']:.3f} | {r['sd']:.3f} | "
                f"{r['skewness']:+.2f} | {r['kurtosis']:.2f} | {r['ks_vs_normal']:.4f} |"
            )

    lines.extend(
        [
            "",
            "## 5. Production Integration & Data Leakage Note",
            "",
            "- All `*_raw` columns remain preserved intact in `transactions_transformed.parquet` and `customers_transformed.parquet`.",
            "- **Leakage Rule for Sprint 05:** `Box-Cox` and `Yeo-Johnson` MLE `λ` values reported above are exploratory full-corpus diagnostics; inside supervised modeling, fit `PowerTransformer` strictly on the **training fold only** inside a scikit-learn `Pipeline`.",
            "",
        ]
    )
    return "\n".join(lines)


def run_sprint04_data_transformation(
    processed_dir: str | Path = "data/processed",
    report_dir: str | Path = "reports",
    close_figures: bool = True,
) -> dict[str, Path]:
    """Execute complete Sprint 04 Part 04 Data Transformation & Anomaly Refinement pipeline."""
    proc_dir = Path(processed_dir)
    rep_dir = Path(report_dir)
    fig_dir = rep_dir / "figures" / "sprint04"
    fig_dir.mkdir(parents=True, exist_ok=True)

    tx_raw = load_missing_treated_transactions(proc_dir)
    tx_refined, audit_df, top_spikes_df = refine_anomaly_flags(tx_raw)
    cust_base, _, feature_meta = build_retailpulse_feature_sets(tx_refined)
    pre_df = analyze_pre_transform_distributions(feature_meta)
    exp_df, selected_df, plot_arrays = run_transformation_experiments(feature_meta)
    tx_transformed, cust_transformed = attach_transformed_columns(tx_refined, cust_base, selected_df)

    paths = {
        "tx_transformed_parquet": proc_dir / "transactions_transformed.parquet",
        "cust_transformed_parquet": proc_dir / "customers_transformed.parquet",
        "anomaly_refinement_parquet": proc_dir / "sprint04_anomaly_refinement_audit.parquet",
        "pre_dist_parquet": proc_dir / "sprint04_pre_transform_distribution.parquet",
        "experiments_parquet": proc_dir / "sprint04_transformation_experiments.parquet",
        "selected_parquet": proc_dir / "sprint04_selected_transformations.parquet",
        "fig_skew_compare": fig_dir / "s04_14_pre_vs_post_skewness.png",
        "fig_heatmap": fig_dir / "s04_15_transformation_skewness_heatmap.png",
        "fig_cust_grid": fig_dir / "s04_16_retailpulse_customer_transforms_grid.png",
        "fig_price_anomaly": fig_dir / "s04_17_price_rev_and_anomaly_refinement.png",
        "fig_qq": fig_dir / "s04_18_qq_normality_before_after.png",
        "report_json": rep_dir / "sprint04_data_transformation_report.json",
        "report_md": rep_dir / "sprint04_data_transformation_report.md",
    }

    tx_transformed.to_parquet(paths["tx_transformed_parquet"], index=False)
    cust_transformed.to_parquet(paths["cust_transformed_parquet"], index=False)
    audit_df.to_parquet(paths["anomaly_refinement_parquet"], index=False)
    pre_df.to_parquet(paths["pre_dist_parquet"], index=False)
    exp_df.to_parquet(paths["experiments_parquet"], index=False)
    selected_df.to_parquet(paths["selected_parquet"], index=False)

    f1 = plot_pre_vs_post_skewness(pre_df, selected_df, paths["fig_skew_compare"])
    f2 = plot_transformation_skewness_heatmap(exp_df, paths["fig_heatmap"])
    f3 = plot_retailpulse_customer_transforms_grid(plot_arrays, paths["fig_cust_grid"])
    f4 = plot_price_rev_and_anomaly_refinement(plot_arrays, selected_df, audit_df, paths["fig_price_anomaly"])
    f5 = plot_qq_normality_before_after(plot_arrays, selected_df, paths["fig_qq"])
    if close_figures:
        for fig in (f1, f2, f3, f4, f5):
            plt.close(fig)

    json_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "anomaly_refinement_audit": audit_df.to_dict(orient="records"),
        "top_sku_price_spike_anomalies": top_spikes_df.to_dict(orient="records"),
        "pre_transform_distributions": pre_df.to_dict(orient="records"),
        "transformation_experiments": exp_df.to_dict(orient="records"),
        "selected_transformations": selected_df.to_dict(orient="records"),
    }
    paths["report_json"].write_text(json.dumps(json_payload, indent=2, default=str), encoding="utf-8")
    paths["report_md"].write_text(
        render_transformation_report(audit_df, top_spikes_df, pre_df, exp_df, selected_df),
        encoding="utf-8",
    )

    logger.info("Sprint 04 Part 04 Data Transformation complete. Artifacts written to %s", rep_dir)
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Sprint 04 Part 04 Data Transformation.")
    parser.add_argument("--processed-dir", type=str, default="data/processed")
    parser.add_argument("--report-dir", type=str, default="reports")
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()
    run_sprint04_data_transformation(
        processed_dir=args.processed_dir,
        report_dir=args.report_dir,
    )
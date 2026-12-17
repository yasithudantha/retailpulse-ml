"""Automated unit tests for Sprint 04 Part 05 (src/preprocessing/feature_scaling.py)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.preprocessing.feature_scaling import (
    benchmark_scaling_on_models,
    load_and_sanitize_transformed_data,
    run_scaling_experiments,
    run_sprint04_feature_scaling,
)


@pytest.fixture()
def synthetic_transformed_pair() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create skewed multi-year synthetic transactions + customers (including 1e26 overflow bug)."""
    rng = np.random.default_rng(42)
    tx_rows = []
    cust_rows = []

    base_dt = pd.Timestamp("2010-01-01")
    for c_idx in range(60):
        cid = 10000 + c_idx
        freq = int(1 + rng.exponential(4.0))
        is_whale = c_idx == 0
        if is_whale:
            freq = 40
        total_qty = 0.0
        total_rev = 0.0
        last_dt = base_dt
        for o_idx in range(freq):
            day_offset = int(rng.integers(0, 680))
            dt = base_dt + pd.Timedelta(days=day_offset)
            if dt > last_dt:
                last_dt = dt
            qty = 500.0 if is_whale else float(rng.integers(2, 20))
            price = float(np.round(rng.lognormal(0.8, 0.5), 2))
            rev = round(qty * price, 2)
            total_qty += qty
            total_rev += rev
            tx_rows.append(
                (f"INV{c_idx}_{o_idx}", dt, "85123A", "ITEM", cid, "United Kingdom",
                 qty, price, rev, False, False)
            )
        ff = 1.0 if c_idx % 5 != 0 else 0.85
        cust_rows.append(
            (cid, "United Kingdom", last_dt, freq, max(1, freq // 2), total_qty,
             round(total_rev, 2), round(total_rev / freq, 2),
             float((pd.Timestamp("2011-12-10") - last_dt).days + 1),
             ff, 7.8e26, 7.8e26)
        )

    tx_df = pd.DataFrame(
        tx_rows,
        columns=[
            "invoice_no", "invoice_date", "stock_code", "description", "customer_id",
            "country", "net_quantity_raw", "unit_price_raw", "net_line_revenue_raw",
            "is_non_merchandise", "is_sku_price_spike_anomaly",
        ],
    )
    cust_df = pd.DataFrame(
        cust_rows,
        columns=[
            "customer_id", "country", "last_purchase_date", "purchase_frequency",
            "distinct_skus", "total_quantity", "monetary_value_gbp", "aov_gbp",
            "recency_days", "order_fulfillment_ratio",
            "order_fulfillment_ratio_yeojohnson", "order_fulfillment_ratio_best_tx",
        ],
    )
    return tx_df, cust_df


def test_overflow_fix_scaler_invariants_and_benchmarks(
    tmp_path: Path, synthetic_transformed_pair: tuple[pd.DataFrame, pd.DataFrame]
) -> None:
    tx_raw, cust_raw = synthetic_transformed_pair
    tx_raw.to_parquet(tmp_path / "transactions_transformed.parquet", index=False)
    cust_raw.to_parquet(tmp_path / "customers_transformed.parquet", index=False)

    tx_clean, cust_clean = load_and_sanitize_transformed_data(tmp_path)
    # 1. Verify Part 04 1e26 overflow columns removed & bounded return_rate added
    assert "order_fulfillment_ratio_yeojohnson" not in cust_clean.columns
    assert "order_fulfillment_ratio_best_tx" not in cust_clean.columns
    assert "return_rate" in cust_clean.columns
    assert (cust_clean["return_rate"].between(0.0, 1.0)).all()

    # 2. Verify StandardScaler mean=0/sd=1, MinMaxScaler min=0/max=1 & affine skew invariance
    summary_df, outlier_df, scaled_cust = run_scaling_experiments(cust_clean)
    mon_std = summary_df[
        (summary_df["feature_label"] == "Monetary Value (£)")
        & (summary_df["track"] == "Transformed")
        & (summary_df["scaler"] == "StandardScaler")
    ].iloc[0]
    assert abs(mon_std["mean"]) < 1e-3
    assert abs(mon_std["sd"] - 1.0) < 1e-3
    assert mon_std["skew_delta"] < 1e-3

    mon_mm = summary_df[
        (summary_df["feature_label"] == "Monetary Value (£)")
        & (summary_df["track"] == "Transformed")
        & (summary_df["scaler"] == "MinMaxScaler")
    ].iloc[0]
    assert abs(mon_mm["min"] - 0.0) < 1e-4
    assert abs(mon_mm["max"] - 1.0) < 1e-4

    # 3. Verify outlier compression lower on log1p than raw
    mon_out_raw = outlier_df[
        (outlier_df["feature_label"] == "Monetary Value (£)")
        & (outlier_df["track"] == "Raw")
        & (outlier_df["scaler"] == "MinMaxScaler")
    ].iloc[0]
    mon_out_tx = outlier_df[
        (outlier_df["feature_label"] == "Monetary Value (£)")
        & (outlier_df["track"] == "Transformed")
        & (outlier_df["scaler"] == "MinMaxScaler")
    ].iloc[0]
    assert mon_out_tx["pct_rows_in_bottom_5pct_range"] < mon_out_raw["pct_rows_in_bottom_5pct_range"]

    # 4. Verify temporal CV & K-Means benchmarks produce valid rows
    ml_df, km_df, meta = benchmark_scaling_on_models(tx_clean, cust_clean, n_splits=3)
    assert len(ml_df) > 0
    assert len(km_df) == 7
    assert "cutoff_date" in meta


def test_end_to_end_scaling_pipeline(
    tmp_path: Path, synthetic_transformed_pair: tuple[pd.DataFrame, pd.DataFrame]
) -> None:
    proc_dir = tmp_path / "processed"
    rep_dir = tmp_path / "reports"
    proc_dir.mkdir()
    tx_raw, cust_raw = synthetic_transformed_pair
    tx_raw.to_parquet(proc_dir / "transactions_transformed.parquet", index=False)
    cust_raw.to_parquet(proc_dir / "customers_transformed.parquet", index=False)

    artifacts = run_sprint04_feature_scaling(processed_dir=proc_dir, report_dir=rep_dir)
    for path in artifacts.values():
        assert path.exists()

    cust_out = pd.read_parquet(artifacts["cust_scaled_parquet"])
    assert "monetary_value_gbp_tx_standard" in cust_out.columns
    assert "monetary_value_gbp_tx_minmax" in cust_out.columns
    assert "monetary_value_gbp_tx_robust" in cust_out.columns
    assert "monetary_value_gbp_tx_maxabs" in cust_out.columns
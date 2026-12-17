"""Automated unit tests for Sprint 04 Part 08 (src/preprocessing/distribution_comparison.py)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.preprocessing.distribution_comparison import (
    PercentileClipper,
    analyze_outlier_treatment_impact,
    build_master_comparison_table,
    load_normalized_datasets,
    run_sprint04_distribution_comparison,
)


@pytest.fixture()
def synthetic_normalized_pair() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create right-skewed transactions + customers with a heavy whale outlier."""
    rng = np.random.default_rng(99)
    tx_rows = []
    cust_rows = []
    base_dt = pd.Timestamp("2010-01-01")
    for c_idx in range(60):
        cid = 40000 + c_idx
        is_whale = c_idx == 0
        freq = 28 if is_whale else int(1 + rng.integers(1, 8))
        tot_rev = 0.0
        last_dt = base_dt
        for o_idx in range(freq):
            dt = base_dt + pd.Timedelta(days=int(rng.integers(0, 680)))
            last_dt = max(last_dt, dt)
            qty = 500.0 if is_whale else float(rng.integers(1, 14))
            price = float(np.round(rng.uniform(0.8, 12.0), 2))
            rev = round(qty * price, 2)
            tot_rev += rev
            tx_rows.append((f"INV{c_idx}_{o_idx}", dt, f"S{o_idx % 8}", cid, qty, price, rev, False))
        rec = float((pd.Timestamp("2011-12-10") - last_dt).days + 1)
        cust_rows.append((cid, rec, freq, round(tot_rev, 2)))

    tx_df = pd.DataFrame(
        tx_rows,
        columns=[
            "invoice_no", "invoice_date", "stock_code_norm", "customer_id",
            "net_quantity_raw", "unit_price_raw", "net_line_revenue_raw", "is_non_merchandise",
        ],
    )
    cust_df = pd.DataFrame(
        cust_rows,
        columns=["customer_id", "recency_days", "purchase_frequency", "monetary_value_gbp"],
    )
    return tx_df, cust_df


def test_percentile_clipper_leak_free_and_skew_invariance(
    tmp_path: Path, synthetic_normalized_pair: tuple[pd.DataFrame, pd.DataFrame]
) -> None:
    X_tr = np.array([[1.0], [2.0], [3.0], [4.0], [5.0], [100.0]])
    X_te = np.array([[500.0], [-10.0]])
    clipper = PercentileClipper(0.10, 0.90).fit(X_tr)
    te_out = clipper.transform(X_te)
    assert te_out[0, 0] == clipper.high_[0] and te_out[0, 0] < 500.0
    assert te_out[1, 0] == clipper.low_[0] and te_out[1, 0] > -10.0

    tx_raw, cust_raw = synthetic_normalized_pair
    tx_raw.to_parquet(tmp_path / "transactions_normalized.parquet", index=False)
    cust_raw.to_parquet(tmp_path / "customers_normalized.parquet", index=False)

    tx_l, cust_l, lineage = load_normalized_datasets(tmp_path)
    assert len(lineage["forbidden_overflow_cols_present"]) == 0
    master_df, _, _, _ = build_master_comparison_table(tx_l, cust_l)

    # Confirm affine scaling preserves skewness identically on Monetary Value
    raw_sk = master_df[(master_df["feature"] == "Monetary Value (GBP)") & (master_df["method"] == "Raw")]["skewness"].iloc[0]
    std_sk = master_df[(master_df["feature"] == "Monetary Value (GBP)") & (master_df["method"] == "Raw + Standard")]["skewness"].iloc[0]
    assert abs(raw_sk - std_sk) < 1e-3

    # Confirm Log1p cuts extreme skewness dramatically
    log_sk = master_df[(master_df["feature"] == "Monetary Value (GBP)") & (master_df["method"] == "Log1p")]["skewness"].iloc[0]
    assert abs(log_sk) < abs(raw_sk)

    # Confirm outlier impact table flags whale sum loss on winsorizing vs 100% on Log1p (no cap)
    out_df = analyze_outlier_treatment_impact(tx_l, cust_l)
    mon_w = out_df[(out_df["feature"] == "Monetary Value (GBP)") & (out_df["treatment"] == "2. Winsor (P1-P99)")].iloc[0]
    assert mon_w["max_compression_x"] > 1.0 and mon_w["total_sum_retained_pct"] < 100.0


def test_end_to_end_distribution_comparison_pipeline(
    tmp_path: Path, synthetic_normalized_pair: tuple[pd.DataFrame, pd.DataFrame]
) -> None:
    proc_dir = tmp_path / "processed"
    rep_dir = tmp_path / "reports"
    proc_dir.mkdir()
    tx_raw, cust_raw = synthetic_normalized_pair
    tx_raw.to_parquet(proc_dir / "transactions_normalized.parquet", index=False)
    cust_raw.to_parquet(proc_dir / "customers_normalized.parquet", index=False)

    artifacts = run_sprint04_distribution_comparison(processed_dir=proc_dir, report_dir=rep_dir)
    for path in artifacts.values():
        assert path.exists()

    recs = pd.read_parquet(artifacts["recs_parquet"])
    assert len(recs) == 8
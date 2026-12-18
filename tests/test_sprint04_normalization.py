"""Automated unit tests for Sprint 04 Part 07 (src/preprocessing/normalization.py)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.preprocessing.normalization import (
    analyze_distances_and_similarity,
    analyze_normalized_distributions,
    build_rfm_representations,
    load_encoded_datasets,
    run_sprint04_normalization,
)


@pytest.fixture()
def synthetic_encoded_pair() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create skewed customers + zero-vector edge case + multi-SKU transactions."""
    rng = np.random.default_rng(123)
    skus = [f"SKU_{i:02d}" for i in range(20)]
    tx_rows = []
    cust_rows = []
    base_dt = pd.Timestamp("2010-01-01")

    for c_idx in range(60):
        cid = 30000 + c_idx
        is_whale = c_idx == 0
        freq = 25 if is_whale else int(1 + rng.integers(1, 8))
        tot_rev = 0.0
        last_dt = base_dt
        for o_idx in range(freq):
            dt = base_dt + pd.Timedelta(days=int(rng.integers(0, 680)))
            last_dt = max(last_dt, dt)
            sku = skus[c_idx % 5 + int(rng.integers(0, 3))]
            qty = 300.0 if is_whale else float(rng.integers(1, 12))
            price = float(np.round(rng.uniform(1.0, 10.0), 2))
            rev = round(qty * price, 2)
            tot_rev += rev
            tx_rows.append(
                (f"INV{c_idx}_{o_idx}", dt, sku, cid, qty, price, rev, False)
            )
        rec = float((pd.Timestamp("2011-12-10") - last_dt).days + 1)
        # Edge case: row 59 is exact [0, 0, 0] to verify zero-norm safety
        if c_idx == 59:
            rec, freq_c, tot_rev = 0.0, 0, 0.0
        else:
            freq_c = freq
        cust_rows.append((cid, rec, freq_c, round(tot_rev, 2)))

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


def test_row_norms_zero_safety_and_l2_cosine_identity(
    tmp_path: Path, synthetic_encoded_pair: tuple[pd.DataFrame, pd.DataFrame]
) -> None:
    tx_raw, cust_raw = synthetic_encoded_pair
    tx_raw.to_parquet(tmp_path / "transactions_encoded.parquet", index=False)
    cust_raw.to_parquet(tmp_path / "customers_encoded.parquet", index=False)

    _, cust_df = load_encoded_datasets(tmp_path)
    reps = build_rfm_representations(cust_df)
    _, norm_df = analyze_normalized_distributions(reps)

    # Zero-norm row safety: zero NaNs/infs across all 9 representations
    assert not norm_df["has_nan_or_inf"].any()

    # Exact unit-norm guarantees for L1, L2, Max Normalizers
    l1_row = norm_df[norm_df["representation"] == "3. Raw + L1 Normalizer"].iloc[0]
    assert abs(l1_row["l1_norm_min"] - 1.0) < 1e-3 and abs(l1_row["l1_norm_max"] - 1.0) < 1e-3

    l2_row = norm_df[norm_df["representation"] == "4. Raw + L2 Normalizer"].iloc[0]
    assert abs(l2_row["l2_norm_min"] - 1.0) < 1e-3 and abs(l2_row["l2_norm_max"] - 1.0) < 1e-3

    mx_row = norm_df[norm_df["representation"] == "5. Raw + Max Normalizer"].iloc[0]
    assert abs(mx_row["max_norm_min"] - 1.0) < 1e-3 and abs(mx_row["max_norm_max"] - 1.0) < 1e-3

    # Distinction: MinMaxScaler does NOT produce constant unit L2 row norms
    mm_row = norm_df[norm_df["representation"] == "2. Raw + MinMaxScaler (Col-wise!)"].iloc[0]
    assert (mm_row["l2_norm_max"] - mm_row["l2_norm_min"]) > 0.5

    # Exact algebraic identity: ||L2(u) - L2(v)||^2 == 2*(1 - cos(u,v))
    _, _, nn_ov, _, id_meta = analyze_distances_and_similarity(cust_df, reps, sample_size=60, nn_sample_size=60)
    assert id_meta["max_sq_euc_vs_2_cosine_err"] < 1e-10
    assert nn_ov.shape == (7, 7)


def test_end_to_end_normalization_pipeline(
    tmp_path: Path, synthetic_encoded_pair: tuple[pd.DataFrame, pd.DataFrame]
) -> None:
    proc_dir = tmp_path / "processed"
    rep_dir = tmp_path / "reports"
    proc_dir.mkdir()
    tx_raw, cust_raw = synthetic_encoded_pair
    tx_raw.to_parquet(proc_dir / "transactions_encoded.parquet", index=False)
    cust_raw.to_parquet(proc_dir / "customers_encoded.parquet", index=False)

    artifacts = run_sprint04_normalization(processed_dir=proc_dir, report_dir=rep_dir)
    for path in artifacts.values():
        assert path.exists()

    cust_out = pd.read_parquet(artifacts["cust_norm_parquet"])
    tx_out = pd.read_parquet(artifacts["tx_norm_parquet"])
    assert "rfm_monetary_raw_l1" in cust_out.columns
    assert "rfm_recency_tx_std_l2" in cust_out.columns
    assert "line_rev_l1_share" in tx_out.columns
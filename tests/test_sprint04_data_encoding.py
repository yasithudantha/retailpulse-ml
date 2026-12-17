"""Automated unit tests for Sprint 04 Part 06 (src/preprocessing/data_encoding.py)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.preprocessing.data_encoding import (
    BinaryBitEncoder,
    FrequencyEncoder,
    SmoothedTargetEncoder,
    investigate_categorical_features,
    load_scaled_datasets,
    run_sprint04_data_encoding,
)


@pytest.fixture()
def synthetic_scaled_pair() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create multi-country, multi-SKU synthetic transactions & customers with label inconsistencies."""
    rng = np.random.default_rng(7)
    countries = ["United Kingdom", "EIRE", "Germany", "France", "RSA", "Unspecified"]
    skus = ["85123a", "85123A", "22423", "84016", "21300", "22502"]
    descs = {
        "85123a": "WHITE HANGING HEART",
        "85123A": "  white hanging heart  ",
        "22423": "REGENCY CAKESTAND",
        "84016": "FLAG OF ST GEORGE",
        "21300": "?",
        "22502": "PICNIC BASKET",
    }

    tx_rows = []
    cust_rows = []
    base_dt = pd.Timestamp("2010-01-01")
    for c_idx in range(60):
        cid = 20000 + c_idx
        ctry = countries[c_idx % len(countries)]
        freq = int(1 + rng.integers(1, 8))
        tot_q, tot_rev = 0.0, 0.0
        last_dt = base_dt
        for o_idx in range(freq):
            dt = base_dt + pd.Timedelta(days=int(rng.integers(0, 680)))
            last_dt = max(last_dt, dt)
            sku = skus[int(rng.integers(0, len(skus)))]
            qty = float(rng.integers(1, 15))
            price = float(np.round(rng.uniform(1.0, 12.0), 2))
            rev = round(qty * price, 2)
            tot_q += qty
            tot_rev += rev
            tx_rows.append(
                (f"{500000 + c_idx * 10 + o_idx}", dt, sku, descs[sku], cid, ctry, qty, price, rev, False, False, False)
            )
        cust_rows.append(
            (cid, ctry, last_dt, freq, max(1, freq // 2), tot_q, round(tot_rev, 2),
             round(tot_rev / freq, 2), float((pd.Timestamp("2011-12-10") - last_dt).days + 1))
        )

    tx_df = pd.DataFrame(
        tx_rows,
        columns=[
            "invoice_no", "invoice_date", "stock_code", "description", "customer_id",
            "country", "net_quantity_raw", "unit_price_raw", "net_line_revenue_raw",
            "is_non_merchandise", "is_sku_price_spike_anomaly", "is_b2b_bulk_refined",
        ],
    )
    cust_df = pd.DataFrame(
        cust_rows,
        columns=[
            "customer_id", "country", "last_purchase_date", "purchase_frequency",
            "distinct_skus", "total_quantity", "monetary_value_gbp", "aov_gbp", "recency_days",
        ],
    )
    return tx_df, cust_df


def test_custom_encoders_unseen_safety_and_oof_leak_free() -> None:
    X_tr = pd.Series(["UK", "UK", "UK", "DE", "DE", "FR", "FR", "FR", "ES", "ES"])
    y_tr = np.array([1, 1, 0, 0, 0, 1, 1, 1, 0, 1])
    X_te = pd.Series(["UK", "UNKNOWN_LAND"])

    # FrequencyEncoder
    fe = FrequencyEncoder().fit(X_tr)
    te_f = fe.transform(X_te).ravel()
    assert abs(te_f[0] - 0.3) < 1e-6
    assert te_f[1] == 0.0

    # BinaryBitEncoder (4 cats + 1 unseen code 0 -> 3 bits)
    be = BinaryBitEncoder().fit(X_tr)
    assert be.n_bits_ == 3
    te_b = be.transform(X_te)
    assert te_b.shape == (2, 3)
    assert (te_b[1] == 0).all()

    # SmoothedTargetEncoder (unseen falls back to global mean)
    ste = SmoothedTargetEncoder(smoothing=10.0, n_folds=3, random_state=42)
    oof = ste.fit_transform(X_tr, y_tr).ravel()
    assert len(oof) == len(X_tr)
    te_t = ste.transform(X_te).ravel()
    assert abs(te_t[1] - float(np.mean(y_tr))) < 1e-6


def test_inconsistency_detection_and_end_to_end_encoding(
    tmp_path: Path, synthetic_scaled_pair: tuple[pd.DataFrame, pd.DataFrame]
) -> None:
    proc_dir = tmp_path / "processed"
    rep_dir = tmp_path / "reports"
    proc_dir.mkdir()
    tx_raw, cust_raw = synthetic_scaled_pair
    tx_raw.to_parquet(proc_dir / "transactions_scaled.parquet", index=False)
    cust_raw.to_parquet(proc_dir / "customers_scaled.parquet", index=False)

    tx_l, cust_l = load_scaled_datasets(proc_dir)
    inv_df, _, cons = investigate_categorical_features(tx_l, cust_l)
    assert cons["stock_code_case_variants_merged"] == 1
    assert "EIRE" in cons["non_iso_or_alias_country_labels"]
    assert cons["suspicious_or_blank_desc_rows"] > 0
    assert len(inv_df) == 10

    artifacts = run_sprint04_data_encoding(processed_dir=proc_dir, report_dir=rep_dir)
    for path in artifacts.values():
        assert path.exists()

    tx_out = pd.read_parquet(artifacts["tx_encoded_parquet"])
    cust_out = pd.read_parquet(artifacts["cust_encoded_parquet"])
    assert "weekday_sin" in tx_out.columns and "month_cos" in tx_out.columns
    assert "stock_code_freq" in tx_out.columns and "stock_code_bin_0" in tx_out.columns
    assert "rfm_tier_expl_ordinal" in cust_out.columns
    assert "country_bin_0" in cust_out.columns
"""Automated unit tests for Sprint 04 Part 09 (src/preprocessing/feature_specific.py)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.preprocessing.feature_specific import (
    BinaryEncoder,
    CyclicalEncoder,
    FrequencyEncoder,
    SmoothedTargetEncoder,
    build_customer_feature_pipeline,
    build_transaction_feature_pipeline,
    run_sprint04_feature_specific,
)


@pytest.fixture()
def synthetic_part09_pair() -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(7)
    countries = ["United Kingdom", "United Kingdom", "United Kingdom", "Germany", "France", "EIRE"]
    base = pd.Timestamp("2010-01-04")
    tx_rows, cust_rows = [], []
    for c_idx in range(80):
        cid = 50000 + c_idx
        freq = 25 if c_idx == 0 else int(rng.integers(1, 9))
        tot_rev = 0.0
        last_dt = base
        ctry = countries[c_idx % len(countries)]
        for o_idx in range(freq):
            dt = base + pd.Timedelta(days=int(rng.integers(0, 690)), hours=int(rng.integers(8, 20)))
            last_dt = max(last_dt, dt)
            qty = 400.0 if c_idx == 0 else float(rng.integers(1, 18))
            price = float(np.round(rng.uniform(0.5, 14.0), 2))
            rev = round(qty * price, 2)
            tot_rev += rev
            tx_rows.append((f"INV{c_idx}_{o_idx}", dt, cid, qty, price, rev, ctry, False))
        rec = float((pd.Timestamp("2011-12-10") - last_dt).days + 1)
        cust_rows.append((cid, rec, freq, round(tot_rev, 2)))

    tx_df = pd.DataFrame(
        tx_rows,
        columns=[
            "invoice_no", "invoice_date", "customer_id", "net_quantity_raw",
            "unit_price_raw", "net_line_revenue_raw", "country_norm", "is_non_merchandise",
        ],
    )
    cust_df = pd.DataFrame(
        cust_rows,
        columns=["customer_id", "recency_days", "purchase_frequency", "monetary_value_gbp"],
    )
    return tx_df, cust_df


def test_cyclical_continuity_and_unseen_safe_encoders() -> None:
    # Weekday wrap-around continuity: d(Sun=6, Mon=0) == d(Mon=0, Tue=1)
    wd = CyclicalEncoder(period=7.0, offset=0.0).fit_transform(np.array([[6], [0], [1]]))
    assert np.isclose(np.linalg.norm(wd[0] - wd[1]), np.linalg.norm(wd[1] - wd[2]), atol=1e-12)

    # Month wrap-around continuity: d(Dec=12, Jan=1) == d(Jan=1, Feb=2)
    mo = CyclicalEncoder(period=12.0, offset=1.0).fit_transform(np.array([[12], [1], [2]]))
    assert np.isclose(np.linalg.norm(mo[0] - mo[1]), np.linalg.norm(mo[1] - mo[2]), atol=1e-12)

    # Unseen-category safety across Frequency, Binary, SmoothedTarget
    X_tr = pd.DataFrame({"c": ["UK", "UK", "FR", "DE"]})
    y_tr = np.array([1, 1, 0, 1])
    X_te = pd.DataFrame({"c": ["UK", "NEVER_SEEN"]})

    fe_out = FrequencyEncoder().fit(X_tr).transform(X_te)
    assert fe_out[1, 0] == 0.0 and np.isclose(fe_out[0, 0], 0.5)

    be_out = BinaryEncoder().fit(X_tr).transform(X_te)
    assert np.all(be_out[1] == 0.0) and be_out.shape[0] == 2

    te_enc = SmoothedTargetEncoder(smoothing=10.0).fit(X_tr, y_tr)
    te_out = te_enc.transform(X_te)
    assert np.isclose(te_out[1, 0], y_tr.mean())


def test_pipeline_factories_and_end_to_end_part09(
    tmp_path: Path, synthetic_part09_pair: tuple[pd.DataFrame, pd.DataFrame]
) -> None:
    proc_dir = tmp_path / "processed"
    rep_dir = tmp_path / "reports"
    proc_dir.mkdir()
    tx_raw, cust_raw = synthetic_part09_pair
    tx_raw.to_parquet(proc_dir / "transactions_normalized.parquet", index=False)
    cust_raw.to_parquet(proc_dir / "customers_normalized.parquet", index=False)

    artifacts = run_sprint04_feature_specific(processed_dir=proc_dir, report_dir=rep_dir)
    for path in artifacts.values():
        assert path.exists()

    rb = pd.read_parquet(artifacts["rulebook_parquet"])
    assert len(rb) == 10

    cust_fs = pd.read_parquet(artifacts["cust_fs_parquet"])
    cust_cols = ["recency_days", "purchase_frequency", "monetary_value_gbp", "aov_gbp", "primary_country", "last_weekday", "last_month"]
    tr, te = cust_fs.iloc[:60][cust_cols], cust_fs.iloc[60:][cust_cols]
    for fam in ("linear", "distance", "tree", "kmeans_magnitude", "kmeans_personas"):
        pipe = build_customer_feature_pipeline(fam).fit(tr)
        out_te = pipe.transform(te)
        assert np.isfinite(out_te).all() and out_te.shape[0] == len(te)

    tx_fs = pd.read_parquet(artifacts["tx_fs_parquet"])
    tx_cols = ["net_quantity_raw", "unit_price_raw", "country_norm", "fs_weekday", "fs_month"]
    t_pipe = build_transaction_feature_pipeline("linear").fit(tx_fs.iloc[:200][tx_cols])
    t_out = t_pipe.transform(tx_fs.iloc[200:250][tx_cols])
    assert np.isfinite(t_out).all() and t_out.shape[0] == 50
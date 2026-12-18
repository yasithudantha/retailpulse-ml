"""Automated unit tests for Sprint 04 Part 13 (src/preprocessing/experiment_comparison.py)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.preprocessing.experiment_comparison import (
    IQRClipper,
    STRATEGIES,
    run_sprint04_experiment_comparison,
)


def test_iqr_clipper_zero_iqr_safe_and_train_only() -> None:
    X_tr = pd.DataFrame(
        {
            "sparse_lag": [0.0, 0.0, 0.0, 0.0, 0.0, 50.0, 120.0],  # Q1=0, Q3=0 -> IQR=0
            "dense_val": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 100.0],
        }
    )
    clip = IQRClipper(multiplier=1.5).fit(X_tr)
    assert clip.zero_iqr_indices_ == [0]
    bounds_before = clip.upper_.copy()

    X_te = pd.DataFrame({"sparse_lag": [0.0, 999.0], "dense_val": [2.0, 1e6]})
    out = clip.transform(X_te)
    assert np.array_equal(clip.upper_, bounds_before)
    # Sparse col preserved (not wiped to 0!); dense col capped at Q3 + 1.5*IQR
    assert out[1, 0] == 999.0
    assert out[1, 1] < 100.0


@pytest.fixture()
def synthetic_part13_pair() -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(77)
    countries = ["United Kingdom", "United Kingdom", "Germany", "France"]
    base = pd.Timestamp("2010-01-04")
    tx_rows, cust_rows = [], []

    for c_idx in range(90):
        cid = 90000 + c_idx
        freq = 18 if c_idx < 2 else int(rng.integers(2, 10))
        tot_rev = 0.0
        last_dt = base
        ctry = countries[c_idx % len(countries)]
        for o_idx in range(freq):
            day_off = int(rng.integers(0, 590))
            dt = base + pd.Timedelta(days=day_off, hours=int(rng.integers(8, 19)))
            last_dt = max(last_dt, dt)
            qty = 240.0 if c_idx < 2 else float(rng.integers(1, 12))
            price = float(np.round(rng.uniform(0.9, 10.0), 2))
            rev = round(qty * price, 2)
            tot_rev += rev
            tx_rows.append(
                (
                    f"INV{c_idx}_{o_idx}", dt, cid, f"SKU{o_idx % 8}", qty, price, rev,
                    ctry, 0, 0, int(dt.day_of_week), int(dt.month), int(dt.hour),
                )
            )
        rec = float((pd.Timestamp("2011-08-20") - last_dt).days + 1)
        cust_rows.append((cid, rec, freq, round(tot_rev, 2)))

    tx_df = pd.DataFrame(
        tx_rows,
        columns=[
            "invoice_no", "invoice_date", "customer_id", "stock_code", "net_quantity_raw",
            "unit_price_raw", "net_line_revenue_raw", "country_norm", "is_non_merchandise",
            "is_return_flag", "fs_weekday", "fs_month", "fs_hour",
        ],
    )
    cust_df = pd.DataFrame(
        cust_rows,
        columns=["customer_id", "recency_days", "purchase_frequency", "monetary_value_gbp"],
    )
    return tx_df, cust_df


def test_end_to_end_part13_comparison(
    tmp_path: Path, synthetic_part13_pair: tuple[pd.DataFrame, pd.DataFrame]
) -> None:
    proc_dir = tmp_path / "processed"
    rep_dir = tmp_path / "reports"
    proc_dir.mkdir()
    tx_raw, cust_raw = synthetic_part13_pair
    tx_raw.to_parquet(proc_dir / "transactions_feature_specific.parquet", index=False)
    cust_raw.to_parquet(proc_dir / "customers_feature_specific.parquet", index=False)

    paths = run_sprint04_experiment_comparison(processed_dir=proc_dir, report_dir=rep_dir)
    for p in paths.values():
        assert p.exists()

    iso_count = sum(1 for _, grp, *_ in STRATEGIES if grp == "isolated")
    assert iso_count == 8
    sel = pd.read_parquet(paths["selections"])
    assert len(sel) == 8
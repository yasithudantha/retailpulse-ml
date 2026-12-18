"""Automated unit tests for Sprint 04 Part 12 (src/preprocessing/leakage_validation.py)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.preprocessing.leakage_validation import (
    build_three_way_splits,
    run_all_twelve_gates,
    run_sprint04_leakage_validation,
)


@pytest.fixture()
def synthetic_part12_pair() -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(123)
    countries = ["United Kingdom", "United Kingdom", "Germany", "France", "Ireland"]
    base = pd.Timestamp("2010-01-02")
    tx_rows, cust_rows = [], []

    for c_idx in range(85):
        cid = 80000 + c_idx
        freq = 20 if c_idx == 0 else int(rng.integers(2, 10))
        tot_rev = 0.0
        last_dt = base
        ctry = countries[c_idx % len(countries)]
        for o_idx in range(freq):
            # Span ~19 months + trailing partial month (2011-08-05)
            day_off = int(rng.integers(0, 580))
            dt = base + pd.Timedelta(days=day_off, hours=int(rng.integers(8, 19)))
            last_dt = max(last_dt, dt)
            qty = 250.0 if c_idx == 0 else float(rng.integers(1, 12))
            price = float(np.round(rng.uniform(0.9, 10.0), 2))
            rev = round(qty * price, 2)
            tot_rev += rev
            tx_rows.append(
                (
                    f"INV{c_idx}_{o_idx}", dt, cid, f"SKU{o_idx % 8}", qty, price, rev,
                    ctry, 0, 0, int(dt.day_of_week), int(dt.month), int(dt.hour),
                )
            )
        rec = float((pd.Timestamp("2011-08-06") - last_dt).days + 1)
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


def test_all_twelve_leakage_gates_pass(
    synthetic_part12_pair: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    tx_raw, cust_raw = synthetic_part12_pair
    splits = build_three_way_splits(tx_raw, cust_raw)
    gates_df, diag = run_all_twelve_gates(tx_raw, cust_raw, splits)
    assert len(gates_df) == 12
    assert diag["all_gates_passed"], gates_df[~gates_df["passed"]].to_dict(orient="records")
    assert diag["mutation_deltas"]["future_tx_999x_A"] == 0.0
    assert diag["mutation_deltas"]["future_tx_999x_B"] == 0.0


def test_end_to_end_part12_artifacts(
    tmp_path: Path, synthetic_part12_pair: tuple[pd.DataFrame, pd.DataFrame]
) -> None:
    proc_dir = tmp_path / "processed"
    mod_dir = tmp_path / "models" / "preprocessing"
    rep_dir = tmp_path / "reports"
    proc_dir.mkdir()
    tx_raw, cust_raw = synthetic_part12_pair
    tx_raw.to_parquet(proc_dir / "transactions_feature_specific.parquet", index=False)
    cust_raw.to_parquet(proc_dir / "customers_feature_specific.parquet", index=False)

    paths = run_sprint04_leakage_validation(processed_dir=proc_dir, model_dir=mod_dir, report_dir=rep_dir)
    for p in paths.values():
        assert p.exists()
"""Automated unit tests for Sprint 04 Part 11 (src/preprocessing/model_experiments.py)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.preprocessing.model_experiments import (
    _safe_expm1_nonneg,
    build_task_b_panel,
    run_sprint04_model_experiments,
)


@pytest.fixture()
def synthetic_part11_pair() -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(99)
    countries = ["United Kingdom", "United Kingdom", "Germany", "France", "Ireland"]
    base = pd.Timestamp("2010-01-03")
    tx_rows, cust_rows = [], []

    for c_idx in range(75):
        cid = 70000 + c_idx
        freq = 18 if c_idx == 0 else int(rng.integers(1, 9))
        tot_rev = 0.0
        last_dt = base
        ctry = countries[c_idx % len(countries)]
        for o_idx in range(freq):
            # Span 18 full months + partial final month (2011-08-05)
            day_off = int(rng.integers(0, 560))
            dt = base + pd.Timedelta(days=day_off, hours=int(rng.integers(8, 19)))
            last_dt = max(last_dt, dt)
            qty = 300.0 if c_idx == 0 else float(rng.integers(1, 14))
            price = float(np.round(rng.uniform(0.8, 12.0), 2))
            rev = round(qty * price, 2)
            tot_rev += rev
            tx_rows.append(
                (
                    f"INV{c_idx}_{o_idx}", dt, cid, f"SKU{o_idx % 7}", qty, price, rev,
                    ctry, 0, 0, int(dt.day_of_week), int(dt.month), int(dt.hour),
                )
            )
        # Add 2 guest rows (missing customer_id)
        if c_idx < 2:
            tx_rows.append(("GUEST_" + str(c_idx), base + pd.Timedelta(days=100), np.nan, "SKU1", 3.0, 2.5, 7.5, "United Kingdom", 0, 0, 1, 4, 12))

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


def test_safe_expm1_and_partial_month_exclusion(
    synthetic_part11_pair: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    # Safe inverse never overflows or goes negative
    out = _safe_expm1_nonneg(np.array([-50.0, 0.0, 2.0, 1000.0]))
    assert np.isfinite(out).all() and (out >= 0.0).all()

    tx_raw, _ = synthetic_part11_pair
    panel, meta = build_task_b_panel(tx_raw)
    # Trailing partial month (day < 25) must be excluded from panel targets
    if meta["excluded_partial_month"] is not None:
        assert meta["excluded_partial_month"] not in set(panel["target_ym_label"].unique())
    assert set(panel["split"].unique()) == {"train", "test"}


def test_end_to_end_part11_all_three_tasks(
    tmp_path: Path, synthetic_part11_pair: tuple[pd.DataFrame, pd.DataFrame]
) -> None:
    proc_dir = tmp_path / "processed"
    mod_dir = tmp_path / "models" / "preprocessing" / "tasks"
    rep_dir = tmp_path / "reports"
    proc_dir.mkdir()
    tx_raw, cust_raw = synthetic_part11_pair
    tx_raw.to_parquet(proc_dir / "transactions_feature_specific.parquet", index=False)
    cust_raw.to_parquet(proc_dir / "customers_feature_specific.parquet", index=False)

    paths = run_sprint04_model_experiments(processed_dir=proc_dir, model_dir=mod_dir, report_dir=rep_dir)
    for p in paths.values():
        assert p.exists()

    # Task A: guest rows excluded cleanly
    ta = pd.read_parquet(paths["task_a_parquet"])
    assert ta["customer_id"].notna().all() and set(ta["target_repeat"].unique()).issubset({0, 1})

    # Task B: zero NaN target
    tb = pd.read_parquet(paths["task_b_parquet"])
    assert tb["target_next_month_rev_gbp"].notna().all() and len(tb) > 0

    # Task C: L1/L2 views finite & exact unit norms
    tc = pd.read_parquet(paths["task_c_parquet"])
    assert len(tc) == len(cust_raw)
    l2_norms = np.linalg.norm(tc[["seg_l2_r", "seg_l2_f", "seg_l2_m"]].to_numpy(), axis=1)
    assert np.allclose(l2_norms, 1.0, atol=1e-4)
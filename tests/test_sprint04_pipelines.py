"""Automated unit tests for Sprint 04 Part 10 (src/preprocessing/pipelines.py)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.preprocessing.pipelines import (
    CUSTOMER_INPUT_COLS,
    TRANSACTION_INPUT_COLS,
    build_categorical_pipeline,
    build_customer_preprocessing_pipeline,
    build_numeric_pipeline,
    build_transaction_preprocessing_pipeline,
    load_fitted_pipeline,
    run_sprint04_pipelines,
)


@pytest.fixture()
def synthetic_part10_pair() -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(123)
    countries = ["United Kingdom", "United Kingdom", "United Kingdom", "Germany", "France", "Ireland"]
    base = pd.Timestamp("2010-01-04")
    tx_rows, cust_rows = [], []
    for c_idx in range(90):
        cid = 60000 + c_idx
        freq = 20 if c_idx == 0 else int(rng.integers(1, 8))
        tot_rev = 0.0
        last_dt = base
        ctry = countries[c_idx % len(countries)]
        for o_idx in range(freq):
            dt = base + pd.Timedelta(days=int(rng.integers(0, 680)), hours=int(rng.integers(7, 20)))
            last_dt = max(last_dt, dt)
            qty = 350.0 if c_idx == 0 else float(rng.integers(1, 16))
            price = float(np.round(rng.uniform(0.5, 18.0), 2))
            rev = round(qty * price, 2)
            tot_rev += rev
            tx_rows.append(
                (
                    f"INV{c_idx}_{o_idx}", dt, cid, qty, price, rev,
                    ctry, 0, 0, int(dt.day_of_week), int(dt.month), int(dt.hour),
                )
            )
        rec = float((pd.Timestamp("2011-12-10") - last_dt).days + 1)
        aov = round(tot_rev / max(freq, 1), 2)
        cust_rows.append((cid, rec, freq, round(tot_rev, 2), aov, ctry, int(last_dt.day_of_week), int(last_dt.month)))

    tx_df = pd.DataFrame(
        tx_rows,
        columns=[
            "invoice_no", "invoice_date", "customer_id", "net_quantity_raw", "unit_price_raw",
            "net_line_revenue_raw", "country_norm", "is_non_merchandise", "is_return_flag",
            "fs_weekday", "fs_month", "fs_hour",
        ],
    )
    cust_df = pd.DataFrame(
        cust_rows,
        columns=[
            "customer_id", "recency_days", "purchase_frequency", "monetary_value_gbp",
            "aov_gbp", "primary_country", "last_weekday", "last_month",
        ],
    )
    return tx_df, cust_df


def test_subpipelines_imputation_and_oof_target() -> None:
    df_num = pd.DataFrame({"x": [1.0, 2.0, np.nan, 100.0]})
    num_pipe = build_numeric_pipeline("clipped_log1p_robust")
    out_num = num_pipe.fit_transform(df_num)
    assert out_num.shape == (4, 1) and np.isfinite(out_num).all()
    assert list(num_pipe.get_feature_names_out()) == ["x"]

    df_cat = pd.DataFrame({"c": ["UK", "UK", None, "DE", "FR"]})
    y = np.array([1, 1, 0, 1, 0])
    for enc in ("grouped_ohe", "frequency", "binary"):
        cp = build_categorical_pipeline(enc).fit(df_cat)
        res = cp.transform(pd.DataFrame({"c": [np.nan, "BRAND_NEW"]}))
        assert np.isfinite(res).all() and len(cp.get_feature_names_out()) == res.shape[1]

    oof_p = build_categorical_pipeline("oof_target", smoothing=5.0).fit(df_cat, y)
    oof_out = oof_p.transform(pd.DataFrame({"c": ["UK", "NEVER_SEEN"]}))
    assert np.isfinite(oof_out).all() and np.isclose(oof_out[1, 0], y.mean())


def test_end_to_end_part10_joblib_and_names(
    tmp_path: Path, synthetic_part10_pair: tuple[pd.DataFrame, pd.DataFrame]
) -> None:
    proc_dir = tmp_path / "processed"
    mod_dir = tmp_path / "models" / "preprocessing"
    rep_dir = tmp_path / "reports"
    proc_dir.mkdir()
    tx_raw, cust_raw = synthetic_part10_pair
    tx_raw.to_parquet(proc_dir / "transactions_feature_specific.parquet", index=False)
    cust_raw.to_parquet(proc_dir / "customers_feature_specific.parquet", index=False)

    paths = run_sprint04_pipelines(processed_dir=proc_dir, model_dir=mod_dir, report_dir=rep_dir)
    for p in paths.values():
        assert p.exists()

    verif_df = pd.read_parquet(paths["verif_parquet"])
    assert len(verif_df) == 7
    for flag in ("clean_ok", "nan_none_ok", "unseen_cat_ok", "extreme_ok", "names_ok", "joblib_ok"):
        assert verif_df[flag].all()
    assert (verif_df["roundtrip_max_delta"] == 0.0).all()

    # Reload via Sprint 05 helper & verify unseen + missing robustness
    reloaded = load_fitted_pipeline("customer_linear_pipeline", model_dir=mod_dir)
    dirty_row = cust_raw[CUSTOMER_INPUT_COLS].head(2).copy()
    dirty_row["primary_country"] = dirty_row["primary_country"].astype(object)
    dirty_row.loc[0, "primary_country"] = "UNKNOWN_MARKET"
    dirty_row.loc[1, "monetary_value_gbp"] = np.nan
    transformed = reloaded.transform(dirty_row)
    assert np.isfinite(transformed).all()
    assert transformed.shape == (2, len(reloaded.get_feature_names_out()))

    tx_pipe = build_transaction_preprocessing_pipeline("linear").fit(tx_raw[TRANSACTION_INPUT_COLS].head(200))
    tx_out = tx_pipe.transform(tx_raw[TRANSACTION_INPUT_COLS].tail(20))
    assert np.isfinite(tx_out).all() and tx_out.shape[1] == len(tx_pipe.get_feature_names_out())
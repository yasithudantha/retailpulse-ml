"""Automated unit tests for Sprint 04 Part 04 (src/preprocessing/data_transformation.py)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.preprocessing.data_transformation import (
    analyze_pre_transform_distributions,
    build_retailpulse_feature_sets,
    refine_anomaly_flags,
    run_sprint04_data_transformation,
    run_transformation_experiments,
)


@pytest.fixture()
def synthetic_transform_tx() -> pd.DataFrame:
    """Create skewed multi-customer dataset with a SKU price spike & legitimate high-ticket SKU."""
    rows = []
    # 30 normal retail customers with skewed frequency/spend
    for i in range(30):
        qty = 2 + (i % 6)
        price = 2.50
        rows.append((f"INV{i:03d}", "84016", "FLAG OF ST GEORGE CAR FLAG", qty, f"2011-05-{(i % 25) + 1:02d} 10:00:00", price, 1000 + i, "United Kingdom", qty * price, 0, qty, qty * price))
    # Moderate 10-unit gift item (£65 revenue: should NOT trigger refined P99 bulk flag when P99 > £65)
    rows.append(("INV200", "22423", "REGENCY CAKESTAND 3 TIER", 10, "2011-06-10 12:00:00", 6.50, 1001, "United Kingdom", 65.00, 0, 10, 65.00))
    # Price spike anomaly on 84016 (median £2.50 vs £1,157.15 -> > 400x!)
    rows.append(("INV201", "84016", "FLAG OF ST GEORGE CAR FLAG", 1, "2011-06-12 14:00:00", 1157.15, None, "United Kingdom", 1157.15, 0, 1, 1157.15))
    # Legitimate high-ticket furniture (~1.0x SKU median -> must NOT be flagged as spike)
    rows.append(("INV202", "22655", "VINTAGE RED KITCHEN CABINET", 1, "2011-06-15 09:00:00", 295.00, 1002, "United Kingdom", 295.00, 0, 1, 295.00))
    rows.append(("INV203", "22655", "VINTAGE RED KITCHEN CABINET", 1, "2011-06-18 11:00:00", 295.00, 1003, "United Kingdom", 295.00, 0, 1, 295.00))
    # Large wholesale bulk order + return line to produce negative skew in fulfillment ratio
    rows.append(("INV204", "85099B", "JUMBO BAG RED RETROSPOT", 500, "2011-07-01 15:00:00", 2.00, 1004, "Netherlands", 1000.00, 0, 500, 1000.00))
    rows.append(("INV205", "85099B", "JUMBO BAG RED RETROSPOT", 10, "2011-07-05 15:00:00", 2.00, 1005, "United Kingdom", 20.00, 8, 2, 4.00))

    df = pd.DataFrame(
        rows,
        columns=[
            "invoice_no", "stock_code", "description", "quantity", "invoice_date",
            "unit_price", "customer_id", "country", "line_total", "cancelled_qty",
            "net_quantity", "net_line_total",
        ],
    )
    df["invoice_date"] = pd.to_datetime(df["invoice_date"])
    df["net_quantity_raw"] = df["net_quantity"].astype(float)
    df["unit_price_raw"] = df["unit_price"].astype(float)
    df["net_line_revenue_raw"] = df["net_line_total"].astype(float)
    df["is_non_merchandise"] = False
    df["is_return_or_cancellation"] = df["cancelled_qty"] > 0
    df["is_b2b_bulk_outlier"] = df["net_line_revenue_raw"] > 58.41
    df["is_missing_customer_id"] = df["customer_id"].isna()
    return df


def test_anomaly_refinement_and_all_six_transforms(
    synthetic_transform_tx: pd.DataFrame,
) -> None:
    tx_ref, audit_df, spikes_df = refine_anomaly_flags(synthetic_transform_tx)
    # 84016 car flag £1,157.15 caught as spike anomaly
    assert int(tx_ref["is_sku_price_spike_anomaly"].sum()) == 1
    assert spikes_df.iloc[0]["stock_code"] == "84016"
    # 22655 kitchen cabinets at £295.00 NOT falsely flagged
    cab_flags = tx_ref.loc[tx_ref["stock_code"] == "22655", "is_sku_price_spike_anomaly"]
    assert not cab_flags.any()
    # Moderate 10-unit £65 line NOT flagged as B2B bulk under refined P99 rule
    assert bool(tx_ref.loc[tx_ref["invoice_no"] == "INV200", "is_b2b_bulk_refined"].iloc[0]) is False

    cust_df, _, feat_meta = build_retailpulse_feature_sets(tx_ref)
    assert len(feat_meta) == 9
    assert (cust_df["recency_days"] > 0).all()

    pre_df = analyze_pre_transform_distributions(feat_meta)
    assert len(pre_df) == 9
    # Fulfillment ratio should be negatively skewed (most customers 1.0, one customer 0.2)
    ff_row = pre_df[pre_df["feature_key"] == "customer_order_fulfillment_ratio"].iloc[0]
    assert ff_row["raw_skewness"] < -0.5

    exp_df, sel_df, _ = run_transformation_experiments(feat_meta)
    assert len(sel_df) == 9
    # Log/Box-Cox/Yeo-Johnson/Sqrt/Cbrt/Log1p/Raw = 7 rows per feature
    assert len(exp_df) == 9 * 7


def test_end_to_end_transformation_pipeline(
    tmp_path: Path, synthetic_transform_tx: pd.DataFrame
) -> None:
    proc_dir = tmp_path / "processed"
    rep_dir = tmp_path / "reports"
    proc_dir.mkdir()
    synthetic_transform_tx.to_parquet(proc_dir / "transactions_missing_treated.parquet", index=False)

    artifacts = run_sprint04_data_transformation(processed_dir=proc_dir, report_dir=rep_dir)
    for path in artifacts.values():
        assert path.exists()

    tx_out = pd.read_parquet(artifacts["tx_transformed_parquet"])
    cust_out = pd.read_parquet(artifacts["cust_transformed_parquet"])
    assert "is_sku_price_spike_anomaly" in tx_out.columns
    assert "is_b2b_bulk_refined" in tx_out.columns
    assert "monetary_value_gbp_best_tx" in cust_out.columns
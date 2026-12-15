"""Automated unit tests for Sprint 04 Part 01 (src/preprocessing/outlier_detection.py)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.preprocessing.outlier_detection import (
    build_feature_series,
    compare_outlier_treatments,
    compute_statistical_outliers,
    investigate_feature_outliers,
    run_sprint04_outlier_detection,
)


@pytest.fixture()
def synthetic_s04_transactions() -> pd.DataFrame:
    """Create skewed retail + B2B bulk dataset for Sprint 04 outlier detection tests."""
    rows = []
    # 50 normal retail lines
    for i in range(50):
        rows.append(
            (
                f"INV{i:03d}",
                "85123A",
                "WHITE HANGING HEART T-LIGHT HOLDER",
                2 + (i % 4),
                "2011-05-10 10:00:00",
                2.95,
                2000 + (i % 10),
                "United Kingdom",
                (2 + (i % 4)) * 2.95,
                0,
                2 + (i % 4),
                (2 + (i % 4)) * 2.95,
            )
        )
    # 2 extreme B2B wholesale bulk lines
    rows.append(("INV900", "85099B", "JUMBO BAG RED RETROSPOT", 1200, "2011-06-15 11:00:00", 2.08, 9999, "Netherlands", 2496.0, 0, 1200, 2496.0))
    rows.append(("INV901", "22423", "REGENCY CAKESTAND 3 TIER", 500, "2011-07-20 14:30:00", 12.75, 9999, "Netherlands", 6375.0, 0, 500, 6375.0))

    df = pd.DataFrame(
        rows,
        columns=[
            "invoice_no",
            "stock_code",
            "description",
            "quantity",
            "invoice_date",
            "unit_price",
            "customer_id",
            "country",
            "line_total",
            "cancelled_qty",
            "net_quantity",
            "net_line_total",
        ],
    )
    df["invoice_date"] = pd.to_datetime(df["invoice_date"])
    return df


def test_statistical_outlier_metrics_and_treatments(
    synthetic_s04_transactions: pd.DataFrame,
) -> None:
    feat_data = build_feature_series(synthetic_s04_transactions)
    assert len(feat_data["series_map"]) == 7

    stat_df = compute_statistical_outliers(feat_data["series_map"])
    assert len(stat_df) == 7
    expected_cols = {
        "min",
        "max",
        "mean",
        "median_q2",
        "sd",
        "variance",
        "q1",
        "q2",
        "q3",
        "iqr",
        "iqr_outlier_count",
        "iqr_outlier_pct",
        "z_outlier_count",
        "z_outlier_pct",
        "mod_z_outlier_count",
        "mod_z_outlier_pct",
    }
    assert expected_cols.issubset(set(stat_df.columns))

    # Variance must equal sd^2 within rounding tolerance
    qty_row = stat_df[stat_df["feature"] == "Line Net Quantity (Units)"].iloc[0]
    assert np.isclose(qty_row["variance"], qty_row["sd"] ** 2, rtol=1e-2)
    assert qty_row["iqr_outlier_count"] >= 2

    treat_df = compare_outlier_treatments(feat_data["series_map"])
    raw_skew = treat_df[
        (treat_df["feature"] == "Line Net Quantity (Units)")
        & (treat_df["treatment_method"].str.startswith("1. Raw"))
    ]["skewness"].iloc[0]
    log_skew = treat_df[
        (treat_df["feature"] == "Line Net Quantity (Units)")
        & (treat_df["treatment_method"].str.startswith("4. Log1p"))
    ]["skewness"].iloc[0]
    assert abs(log_skew) < abs(raw_skew)


def test_feature_specific_investigations_and_end_to_end_pipeline(
    tmp_path: Path, synthetic_s04_transactions: pd.DataFrame
) -> None:
    proc_dir = tmp_path / "processed"
    rep_dir = tmp_path / "reports"
    proc_dir.mkdir()
    synthetic_s04_transactions.to_parquet(
        proc_dir / "cleaned_transactions.parquet", index=False
    )

    feat_data = build_feature_series(synthetic_s04_transactions)
    inv_res = investigate_feature_outliers(feat_data, top_n=5)
    assert int(inv_res["top_extreme_quantities"].iloc[0]["net_quantity"]) == 1200
    assert inv_res["top_extreme_customer_quantities"].iloc[0]["customer_id_str"] == "9999"
    assert int(inv_res["top_extreme_customer_quantities"].iloc[0]["net_units"]) == 1700

    artifacts = run_sprint04_outlier_detection(
        processed_dir=proc_dir,
        report_dir=rep_dir,
    )
    for path in artifacts.values():
        assert path.exists()
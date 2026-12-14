"""Automated unit tests for Sprint 03 Part 9 (src/analysis/outlier_distribution_analysis.py)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.analysis.outlier_distribution_analysis import (
    analyze_distributions_and_outliers,
    build_distribution_series,
    investigate_extreme_entities,
    run_outlier_distribution_pipeline,
)


@pytest.fixture()
def synthetic_skewed_transactions() -> pd.DataFrame:
    """Create 12 typical small retail lines plus 2 extreme B2B bulk and 1 manual fee outlier."""
    rows = []
    for i in range(1, 13):
        rows.append(
            (
                f"INV{i:03d}",
                "85123A",
                "WHITE HANGING HEART T-LIGHT HOLDER",
                6,
                f"2011-06-{i:02d} 10:00:00",
                2.95,
                1000 + i,
                "United Kingdom",
                17.70,
                0,
                6,
                17.70,
            )
        )
    # Extreme B2B wholesale bulk order
    rows.append(
        (
            "INV901",
            "23166",
            "MEDIUM CERAMIC TOP STORAGE JAR",
            2400,
            "2011-06-15 11:00:00",
            1.04,
            9001,
            "United Kingdom",
            2496.00,
            0,
            2400,
            2496.00,
        )
    )
    # Extreme non-merchandise manual fee
    rows.append(
        (
            "INV902",
            "M",
            "Manual",
            1,
            "2011-06-16 12:00:00",
            950.00,
            9002,
            "United Kingdom",
            950.00,
            0,
            1,
            950.00,
        )
    )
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


def test_iqr_zscore_and_log1p_reduction(synthetic_skewed_transactions: pd.DataFrame) -> None:
    dist_data = build_distribution_series(synthetic_skewed_transactions)
    summary_df, log_comp_df = analyze_distributions_and_outliers(dist_data["series_map"])

    assert len(summary_df) == 6
    qty_row = summary_df[summary_df["metric"] == "Line Net Quantity (Units)"].iloc[0]
    assert qty_row["iqr_outlier_count"] >= 1
    assert qty_row["z_outlier_count"] >= 1

    qty_log = log_comp_df[log_comp_df["metric"] == "Line Net Quantity (Units)"].iloc[0]
    assert qty_log["skewness_reduction_pct"] > 20.0


def test_anomaly_classification_and_pipeline(
    tmp_path: Path, synthetic_skewed_transactions: pd.DataFrame
) -> None:
    dist_data = build_distribution_series(synthetic_skewed_transactions)
    ext_info = investigate_extreme_entities(dist_data, top_n=5)
    assert ext_info["top_extreme_orders"].iloc[0]["invoice_no"] == "INV901"
    assert "Non-Merchandise" in ext_info["top_extreme_prices"].iloc[0]["classification"]

    proc_dir = tmp_path / "processed"
    rep_dir = tmp_path / "reports"
    proc_dir.mkdir()
    synthetic_skewed_transactions.to_parquet(
        proc_dir / "cleaned_transactions.parquet", index=False
    )

    artifacts = run_outlier_distribution_pipeline(
        processed_dir=proc_dir,
        report_dir=rep_dir,
    )
    for path in artifacts.values():
        assert path.exists()
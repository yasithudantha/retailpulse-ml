"""Automated unit tests for Sprint 04 Part 02 (src/preprocessing/outlier_treatment.py)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.preprocessing.outlier_treatment import (
    analyze_mean_median_shift,
    apply_iqr_capping,
    apply_selected_treatments,
    classify_and_flag_records,
    compare_removal_vs_capping,
    evaluate_model_feature_impact,
    experiment_percentile_capping,
    experiment_winsorization,
    run_sprint04_outlier_treatment,
)


@pytest.fixture()
def synthetic_treatment_transactions() -> pd.DataFrame:
    """Create dataset containing retail lines, B2B bulk orders, returns, and non-merchandise fees."""
    rows = []
    for i in range(40):
        rows.append(
            (
                f"INV{i:03d}",
                "85123A",
                "WHITE HANGING HEART T-LIGHT HOLDER",
                3 + (i % 5),
                "2011-05-12 10:00:00",
                2.95,
                3000 + (i % 12),
                "United Kingdom",
                (3 + (i % 5)) * 2.95,
                0,
                3 + (i % 5),
                (3 + (i % 5)) * 2.95,
            )
        )
    # Genuine B2B wholesale bulk order
    rows.append(("INV901", "85099B", "JUMBO BAG RED RETROSPOT", 1500, "2011-06-15 11:00:00", 2.08, 8888, "Netherlands", 3120.0, 0, 1500, 3120.0))
    # Legitimate customer return / cancellation (must NOT be removed)
    rows.append(("CINV902", "85123A", "WHITE HANGING HEART T-LIGHT HOLDER", -5, "2011-06-18 14:00:00", 2.95, 3001, "United Kingdom", -14.75, 5, 0, 0.0))
    # Non-merchandise postage fee
    rows.append(("INV903", "POST", "POSTAGE", 1, "2011-06-20 09:00:00", 18.00, 8888, "Netherlands", 18.00, 0, 1, 18.00))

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


def test_capping_winsorization_and_zero_deletion(
    synthetic_treatment_transactions: pd.DataFrame,
) -> None:
    flagged_df, audit_df = classify_and_flag_records(synthetic_treatment_transactions)
    # Zero rows deleted — returns and bulk orders preserved
    assert len(flagged_df) == len(synthetic_treatment_transactions)
    assert flagged_df["is_b2b_bulk_outlier"].sum() >= 1
    assert flagged_df["is_return_or_cancellation"].sum() == 1
    assert flagged_df["is_non_merchandise"].sum() == 1

    tx_treated, cust_treated, _ = apply_selected_treatments(flagged_df)
    # Original raw values preserved side-by-side
    assert np.allclose(tx_treated["net_quantity_raw"], synthetic_treatment_transactions["net_quantity"])
    assert "net_quantity_iqr_capped" in tx_treated.columns
    assert "net_quantity_p99_capped" in tx_treated.columns
    assert "net_quantity_winsorized" in tx_treated.columns
    assert "net_quantity_log1p" in tx_treated.columns

    s = pd.Series([1.0, 2.0, 3.0, 4.0, 100.0])
    iqr_s, _, _ = apply_iqr_capping(s)
    p99_s, _ = experiment_percentile_capping(s, 0.90)
    wins_s, _, _ = experiment_winsorization(s, 0.10, 0.90)
    assert iqr_s.max() < 100.0
    assert p99_s.max() < 100.0
    assert wins_s.min() >= 1.0 and wins_s.max() < 100.0


def test_end_to_end_treatment_pipeline(
    tmp_path: Path, synthetic_treatment_transactions: pd.DataFrame
) -> None:
    proc_dir = tmp_path / "processed"
    rep_dir = tmp_path / "reports"
    proc_dir.mkdir()
    synthetic_treatment_transactions.to_parquet(
        proc_dir / "cleaned_transactions.parquet", index=False
    )

    artifacts = run_sprint04_outlier_treatment(
        processed_dir=proc_dir,
        report_dir=rep_dir,
    )
    for path in artifacts.values():
        assert path.exists()

    tx_out = pd.read_parquet(artifacts["tx_treated_parquet"])
    assert len(tx_out) == len(synthetic_treatment_transactions)
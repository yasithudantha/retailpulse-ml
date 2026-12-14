"""Automated unit tests for Sprint 03 Part 6 (src/analysis/statistical_analysis.py)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.analysis.statistical_analysis import (
    analyze_correlations,
    build_statistical_datasets,
    run_hypothesis_tests,
    run_statistical_analysis_pipeline,
)


@pytest.fixture()
def synthetic_statistical_transactions() -> pd.DataFrame:
    """Create deterministic multi-customer, multi-country, multi-day dataset for statistical tests."""
    rows = [
        # Weekday UK high-spend VIP customer 1001
        ("INV01", "22423", "REGENCY CAKESTAND", 20, "2011-05-02 10:00:00", 12.0, 1001, "United Kingdom", 240.0, 0, 20, 240.0),
        ("INV02", "85099B", "JUMBO BAG RED", 50, "2011-05-03 11:00:00", 2.0, 1001, "United Kingdom", 100.0, 0, 50, 100.0),
        ("INV03", "85123A", "WHITE T-LIGHT HOLDER", 40, "2011-05-04 12:00:00", 3.0, 1001, "United Kingdom", 120.0, 0, 40, 120.0),
        # Weekday Netherlands wholesale customer 1002
        ("INV04", "22423", "REGENCY CAKESTAND", 30, "2011-05-05 13:00:00", 12.0, 1002, "Netherlands", 360.0, 0, 30, 360.0),
        ("INV05", "47566", "PARTY BUNTING", 60, "2011-05-06 14:00:00", 5.0, 1002, "Netherlands", 300.0, 0, 60, 300.0),
        # Weekend UK occasional customer 1003 & 1004 (smaller baskets)
        ("INV06", "16218", "PENCIL SHARPENER", 2, "2011-05-08 11:00:00", 1.0, 1003, "United Kingdom", 2.0, 0, 2, 2.0),
        ("INV07", "20725", "LUNCH BAG RED", 3, "2011-05-08 14:00:00", 2.0, 1004, "Germany", 6.0, 0, 3, 6.0),
        # Fully cancelled invoice
        ("INV08", "22423", "REGENCY CAKESTAND", 10, "2011-05-09 10:00:00", 12.0, 1003, "France", 120.0, 10, 0, 0.0),
    ]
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


def test_correlations_and_key_pairs(synthetic_statistical_transactions: pd.DataFrame) -> None:
    datasets = build_statistical_datasets(synthetic_statistical_transactions)
    corr_sum = analyze_correlations(datasets)

    kr = corr_sum["key_relationships"].set_index("pair_label")
    assert "Quantity vs. UnitPrice" in kr.index
    assert "Quantity vs. Revenue" in kr.index
    assert "Customer Frequency vs. Monetary Value" in kr.index
    assert "Customer Recency vs. Monetary Value" in kr.index
    assert kr.loc["Customer Frequency vs. Monetary Value", "spearman_rho"] > 0.5


def test_hypothesis_tests_and_multiple_testing_corrections(
    synthetic_statistical_transactions: pd.DataFrame,
) -> None:
    datasets = build_statistical_datasets(synthetic_statistical_transactions)
    hyp_sum = run_hypothesis_tests(datasets, alpha=0.05)
    hr = hyp_sum["hypothesis_results"]

    expected_ids = {
        "H1_WKDAY_VS_WKEND_T",
        "H1_WKDAY_VS_WKEND_MWU",
        "H2_WEEKDAY_ACTIVITY_ANOVA",
        "H2_WEEKDAY_ACTIVITY_KW",
        "H3_CUSTOMER_TIER_AOV_ANOVA",
        "H3_CUSTOMER_TIER_AOV_KW",
        "H4_COUNTRY_REVENUE_ANOVA",
        "H4_COUNTRY_REVENUE_KW",
        "H5_PRODUCT_GROUP_QTY_ANOVA",
        "H5_PRODUCT_GROUP_QTY_KW",
        "H6A_CHI2_DAYTYPE_ORDERSIZE",
        "H6B_CHI2_CHANNEL_CANCEL",
    }
    assert expected_ids <= set(hr["test_id"])
    # Only compare tests that produced valid raw p-values.
    valid = hr["p_raw"].notna()

    assert valid.any(), "No hypothesis tests produced valid p-values."

    # Adjusted p-values must be valid for every test with a valid raw p-value.
    assert hr.loc[valid, "p_holm"].notna().all()
    assert hr.loc[valid, "p_fdr_bh"].notna().all()

    # Multiple-testing corrections must not reduce valid raw p-values.
    assert (
        hr.loc[valid, "p_holm"] >= hr.loc[valid, "p_raw"] - 1e-12
    ).all()

    assert (
        hr.loc[valid, "p_fdr_bh"] >= hr.loc[valid, "p_raw"] - 1e-12
    ).all()

    # Adjusted p-values must remain within [0, 1].
    assert hr.loc[valid, "p_holm"].between(0, 1).all()
    assert hr.loc[valid, "p_fdr_bh"].between(0, 1).all()

def test_end_to_end_statistical_pipeline(
    tmp_path: Path, synthetic_statistical_transactions: pd.DataFrame
) -> None:
    proc_dir = tmp_path / "processed"
    rep_dir = tmp_path / "reports"
    proc_dir.mkdir()
    synthetic_statistical_transactions.to_parquet(
        proc_dir / "cleaned_transactions.parquet", index=False
    )

    artifacts = run_statistical_analysis_pipeline(processed_dir=proc_dir, report_dir=rep_dir)
    for path in artifacts.values():
        assert path.exists()
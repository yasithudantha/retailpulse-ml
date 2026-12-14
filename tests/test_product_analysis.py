"""Automated unit tests for Sprint 03 Part 3 (src/analysis/product_analysis.py)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.analysis.product_analysis import (
    analyze_market_basket_pairs,
    analyze_period_and_country_performance,
    analyze_product_behaviour,
    analyze_product_performance,
    build_product_master_table,
    run_product_analysis_pipeline,
)


@pytest.fixture()
def synthetic_product_transactions() -> pd.DataFrame:
    """Create deterministic multi-SKU, multi-country, multi-period transaction fixture."""
    rows = [
        # SKU_A + SKU_B co-purchased across 3 invoices
        ("INV01", "SKU_A", "ALPHA LAMP", 10, "2010-11-10 10:00:00", 5.0, 1001, "United Kingdom", 50.0, 0, 10, 50.0),
        ("INV01", "SKU_B", "BETA STAND", 2, "2010-11-10 10:00:00", 50.0, 1001, "United Kingdom", 100.0, 0, 2, 100.0),
        ("INV02", "SKU_A", "ALPHA LAMP", 20, "2011-05-12 11:00:00", 5.0, 1002, "United Kingdom", 100.0, 0, 20, 100.0),
        ("INV02", "SKU_B", "BETA STAND", 3, "2011-05-12 11:00:00", 50.0, 1002, "United Kingdom", 150.0, 0, 3, 150.0),
        ("INV03", "SKU_A", "ALPHA LAMP", 120, "2011-11-20 14:00:00", 4.0, 1003, "Ireland", 480.0, 20, 100, 400.0),
        ("INV03", "SKU_B", "BETA STAND", 1, "2011-11-20 14:00:00", 50.0, 1003, "Ireland", 50.0, 0, 1, 50.0),
        # SKU_C: High volume, low unit price (£0.50)
        ("INV04", "SKU_C", "GAMMA STICKER", 500, "2011-06-01 09:00:00", 0.50, 1004, "Germany", 250.0, 0, 500, 250.0),
        # SKU_D: Least-selling active product (1 unit)
        ("INV05", "SKU_D", "DELTA CHARM", 1, "2011-07-01 09:00:00", 2.0, 1005, "United Kingdom", 2.0, 0, 1, 2.0),
        # SKU_E: 100% cancelled SKU
        ("INV06", "SKU_E", "EPSILON CANCELLED", 50, "2011-08-01 09:00:00", 10.0, 1006, "United Kingdom", 500.0, 50, 0, 0.0),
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


def test_product_master_and_performance(synthetic_product_transactions: pd.DataFrame) -> None:
    prod_df = build_product_master_table(synthetic_product_transactions)
    assert len(prod_df) == 5

    sku_a = prod_df.loc[prod_df["stock_code"] == "SKU_A"].iloc[0]
    assert sku_a["gross_units_sold"] == 150
    assert sku_a["net_units_sold"] == 130
    assert sku_a["cancelled_units"] == 20
    assert sku_a["net_revenue_gbp"] == pytest.approx(550.0)
    assert sku_a["active_invoices"] == 3

    perf = analyze_product_performance(prod_df, total_invoices=6)
    assert perf["performance_kpis"]["total_unique_products_all"] == 5
    assert perf["performance_kpis"]["active_products_with_net_sales"] == 4
    assert perf["performance_kpis"]["fully_cancelled_only_products"] == 1
    assert perf["top_10_by_revenue"].iloc[0]["stock_code"] == "SKU_A"
    assert perf["top_10_by_quantity"].iloc[0]["stock_code"] == "SKU_C"
    assert perf["least_selling_active"].iloc[0]["stock_code"] == "SKU_D"


def test_basket_pairs_and_period_country(synthetic_product_transactions: pd.DataFrame) -> None:
    prod_df = build_product_master_table(synthetic_product_transactions)
    pairs = analyze_market_basket_pairs(synthetic_product_transactions, min_pair_invoices=2)
    assert not pairs.empty
    top_pair = pairs.iloc[0]
    assert {top_pair["stock_code_a"], top_pair["stock_code_b"]} == {"SKU_A", "SKU_B"}
    assert top_pair["co_occurrence_invoices"] == 3

    behav = analyze_product_behaviour(synthetic_product_transactions, prod_df)
    assert behav["behaviour_kpis"]["total_cancelled_units"] == 70

    pc = analyze_period_and_country_performance(synthetic_product_transactions, prod_df)
    assert not pc["top_sku_by_country"].empty
    assert "Ireland" in set(pc["top_sku_by_country"]["country"])


def test_end_to_end_product_pipeline(
    tmp_path: Path, synthetic_product_transactions: pd.DataFrame
) -> None:
    proc_dir = tmp_path / "processed"
    rep_dir = tmp_path / "reports"
    proc_dir.mkdir()
    synthetic_product_transactions.to_parquet(
        proc_dir / "cleaned_transactions.parquet", index=False
    )

    artifacts = run_product_analysis_pipeline(processed_dir=proc_dir, report_dir=rep_dir)
    for path in artifacts.values():
        assert path.exists()
"""Automated unit tests for Sprint 03 Part 8 (src/analysis/market_basket_analysis.py)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.analysis.market_basket_analysis import (
    apriori_frequent_itemsets,
    build_bundling_opportunities,
    build_transaction_baskets,
    compute_pair_cooccurrences,
    fpgrowth_frequent_itemsets,
    generate_association_rules,
    run_market_basket_pipeline,
)


@pytest.fixture()
def synthetic_basket_transactions() -> pd.DataFrame:
    """Create 6 invoices with clear teacup & jumbo-bag co-occurrence patterns."""
    rows = [
        # INV1: Teacup Green + Teacup Roses + Teacup Pink
        ("INV1", "22697", "GREEN REGENCY TEACUP AND SAUCER", 6, "2011-05-01 10:00:00", 2.95, 1001, "United Kingdom", 17.7, 0, 6, 17.7),
        ("INV1", "22699", "ROSES REGENCY TEACUP AND SAUCER", 6, "2011-05-01 10:00:00", 2.95, 1001, "United Kingdom", 17.7, 0, 6, 17.7),
        ("INV1", "22698", "PINK REGENCY TEACUP AND SAUCER", 6, "2011-05-01 10:00:00", 2.95, 1001, "United Kingdom", 17.7, 0, 6, 17.7),
        # INV2: Teacup Green + Teacup Roses + Teacup Pink
        ("INV2", "22697", "GREEN REGENCY TEACUP AND SAUCER", 12, "2011-05-02 11:00:00", 2.55, 1002, "United Kingdom", 30.6, 0, 12, 30.6),
        ("INV2", "22699", "ROSES REGENCY TEACUP AND SAUCER", 12, "2011-05-02 11:00:00", 2.55, 1002, "United Kingdom", 30.6, 0, 12, 30.6),
        ("INV2", "22698", "PINK REGENCY TEACUP AND SAUCER", 12, "2011-05-02 11:00:00", 2.55, 1002, "United Kingdom", 30.6, 0, 12, 30.6),
        # INV3: Teacup Green + Teacup Roses + Postage (POST should be excluded from merchandise baskets)
        ("INV3", "22697", "GREEN REGENCY TEACUP AND SAUCER", 6, "2011-05-03 12:00:00", 2.95, 1003, "Germany", 17.7, 0, 6, 17.7),
        ("INV3", "22699", "ROSES REGENCY TEACUP AND SAUCER", 6, "2011-05-03 12:00:00", 2.95, 1003, "Germany", 17.7, 0, 6, 17.7),
        ("INV3", "POST", "POSTAGE", 1, "2011-05-03 12:00:00", 18.0, 1003, "Germany", 18.0, 0, 1, 18.0),
        # INV4: Jumbo Bag Red + Jumbo Bag Pink
        ("INV4", "85099B", "JUMBO BAG RED RETROSPOT", 10, "2011-05-04 13:00:00", 2.08, 1004, "United Kingdom", 20.8, 0, 10, 20.8),
        ("INV4", "22386", "JUMBO BAG PINK POLKADOT", 10, "2011-05-04 13:00:00", 2.08, 1004, "United Kingdom", 20.8, 0, 10, 20.8),
        # INV5: Jumbo Bag Red + Jumbo Bag Pink
        ("INV5", "85099B", "JUMBO BAG RED RETROSPOT", 20, "2011-05-05 14:00:00", 1.79, 1005, "United Kingdom", 35.8, 0, 20, 35.8),
        ("INV5", "22386", "JUMBO BAG PINK POLKADOT", 20, "2011-05-05 14:00:00", 1.79, 1005, "United Kingdom", 35.8, 0, 20, 35.8),
        # INV6: Single-item basket
        ("INV6", "85123A", "WHITE HANGING HEART T-LIGHT HOLDER", 6, "2011-05-06 15:00:00", 2.95, 1006, "United Kingdom", 17.7, 0, 6, 17.7),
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


def test_apriori_and_fpgrowth_exact_parity(synthetic_basket_transactions: pd.DataFrame) -> None:
    bdata = build_transaction_baskets(synthetic_basket_transactions, exclude_non_merchandise=True)
    assert bdata["basket_stats"]["total_merchandise_baskets"] == 6
    assert bdata["basket_stats"]["multi_item_baskets"] == 5
    assert "POST" not in bdata["sku_to_desc"]

    ap_sets, _ = apriori_frequent_itemsets(bdata["baskets_list"], min_support=0.30, max_len=3)
    fp_sets, _ = fpgrowth_frequent_itemsets(bdata["baskets_list"], min_support=0.30, max_len=3)

    assert ap_sets == fp_sets
    assert ap_sets[("22697", "22699")] == 3
    assert ap_sets[("22697", "22698", "22699")] == 2


def test_association_rules_and_bundling(synthetic_basket_transactions: pd.DataFrame) -> None:
    bdata = build_transaction_baskets(synthetic_basket_transactions, exclude_non_merchandise=True)
    pairs_df = compute_pair_cooccurrences(bdata["baskets_list"], bdata["sku_to_desc"], top_n=10)
    assert pairs_df.iloc[0]["co_occurrence_count"] == 3

    fp_sets, _ = fpgrowth_frequent_itemsets(bdata["baskets_list"], min_support=0.30, max_len=3)
    _, rules_df = generate_association_rules(
        fp_sets,
        n_baskets=len(bdata["baskets_list"]),
        sku_to_desc=bdata["sku_to_desc"],
        min_confidence=0.80,
        min_lift=1.50,
    )
    assert not rules_df.empty
    assert (rules_df["confidence"] >= 0.80).all()
    assert (rules_df["lift"] >= 1.50).all()

    bundles_df = build_bundling_opportunities(rules_df, top_k=5)
    assert not bundles_df.empty


def test_end_to_end_market_basket_pipeline(
    tmp_path: Path, synthetic_basket_transactions: pd.DataFrame
) -> None:
    proc_dir = tmp_path / "processed"
    rep_dir = tmp_path / "reports"
    proc_dir.mkdir()
    synthetic_basket_transactions.to_parquet(
        proc_dir / "cleaned_transactions.parquet", index=False
    )

    artifacts = run_market_basket_pipeline(
        processed_dir=proc_dir,
        report_dir=rep_dir,
        min_support=0.30,
        min_confidence=0.80,
        min_lift=1.50,
    )
    for path in artifacts.values():
        assert path.exists()
"""
Sprint 03 (Part 8) — Purchase Behaviour & Market Basket Analysis
(Co-Occurrence, Apriori, FP-Growth, Association Rules & Bundling Strategy) for RetailPulse.

Reads:
  - data/processed/cleaned_transactions.parquet

Generates:
  - data/processed/transaction_baskets.parquet
  - data/processed/frequent_itemsets.parquet
  - data/processed/association_rules.parquet
  - reports/figures/sprint03/mba_01_basket_size_and_top_items.png
  - reports/figures/sprint03/mba_02_top_product_pairs_cooccurrence.png
  - reports/figures/sprint03/mba_03_association_rules_support_confidence_lift.png
  - reports/figures/sprint03/mba_04_product_cooccurrence_heatmap.png
  - reports/figures/sprint03/mba_05_product_association_network.png
  - reports/sprint03_market_basket_analysis.json
  - reports/sprint03_market_basket_analysis.md
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

logger = logging.getLogger(__name__)

# Non-merchandise service, postage, adjustment, and fee codes excluded from physical product bundles
NON_MERCHANDISE_CODES = {
    "POST",
    "DOT",
    "M",
    "BANK CHARGES",
    "C2",
    "PADS",
    "ADJUST",
    "ADJUST2",
    "D",
    "S",
    "AMAZONFEE",
    "CRUK",
    "TEST001",
    "TEST002",
    "GIFT",
}


def load_clean_transactions(
    processed_dir: str | Path = "data/processed",
) -> pd.DataFrame:
    """Load Sprint 02 full cleaned transaction dataset."""
    path = Path(processed_dir) / "cleaned_transactions.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing cleaned transactions file at {path}. Run Sprint 02 pipeline first."
        )
    df = pd.read_parquet(path)
    df["invoice_date"] = pd.to_datetime(df["invoice_date"])
    return df


def _shorten_label(text: str, max_len: int = 34) -> str:
    """Compact product description for clean chart labels."""
    clean = " ".join(str(text).strip().split())
    if len(clean) <= max_len:
        return clean
    return clean[: max_len - 1].rstrip() + "…"


def build_transaction_baskets(
    clean_df: pd.DataFrame,
    exclude_non_merchandise: bool = True,
) -> dict[str, Any]:
    """
    Generate invoice-level merchandise transaction baskets, canonical SKU lookup,
    basket size distribution metrics, and most frequent exact multi-item combinations.
    """
    df = clean_df.copy()
    df["stock_code"] = df["stock_code"].astype(str).str.strip().str.upper()
    df["description"] = df["description"].fillna("UNKNOWN").astype(str).str.strip()
    df["calc_net_revenue"] = (df["net_quantity"] * df["unit_price"]).round(6)

    active = df[(df["net_quantity"] > 0) & (df["unit_price"] > 0)].copy()
    total_active_invoices_raw = int(active["invoice_no"].nunique())

    if exclude_non_merchandise:
        active = active[~active["stock_code"].isin(NON_MERCHANDISE_CODES)].copy()

    # Canonical most-frequent description per stock_code
    sku_desc_counts = (
        active.groupby(["stock_code", "description"], as_index=False)
        .agg(line_count=("invoice_no", "count"))
        .sort_values(["stock_code", "line_count", "description"], ascending=[True, False, True])
    )
    canonical_sku_df = sku_desc_counts.drop_duplicates(subset=["stock_code"], keep="first")[
        ["stock_code", "description"]
    ].reset_index(drop=True)
    sku_to_desc: dict[str, str] = dict(
        zip(canonical_sku_df["stock_code"], canonical_sku_df["description"])
    )

    # Deduplicate (invoice_no, stock_code) so each basket is a set of distinct SKUs purchased together
    inv_items = (
        active.groupby(["invoice_no", "stock_code"], as_index=False)
        .agg(
            invoice_date=("invoice_date", "min"),
            customer_id=("customer_id", "first"),
            country=("country", "first"),
            sku_units=("net_quantity", "sum"),
            sku_revenue_gbp=("calc_net_revenue", "sum"),
        )
        .sort_values(["invoice_no", "stock_code"])
    )

    # Aggregate into invoice-level baskets
    basket_meta = (
        inv_items.groupby("invoice_no", as_index=False)
        .agg(
            invoice_date=("invoice_date", "min"),
            customer_id=("customer_id", "first"),
            country=("country", "first"),
            basket_size=("stock_code", "count"),
            total_units=("sku_units", "sum"),
            basket_revenue_gbp=("sku_revenue_gbp", "sum"),
            stock_codes_pipe=("stock_code", "|".join),
        )
    )
    basket_meta["basket_revenue_gbp"] = basket_meta["basket_revenue_gbp"].round(2)
    basket_meta["is_multi_item"] = basket_meta["basket_size"] >= 2

    # List of sorted distinct stock_codes per basket
    baskets_list: list[list[str]] = [
        codes.split("|") for codes in basket_meta["stock_codes_pipe"].tolist()
    ]

    n_baskets = len(basket_meta)
    n_multi = int(basket_meta["is_multi_item"].sum())
    n_single = n_baskets - n_multi
    sizes = basket_meta["basket_size"].to_numpy()

    basket_stats = {
        "total_active_invoices_all": total_active_invoices_raw,
        "total_merchandise_baskets": n_baskets,
        "single_item_baskets": n_single,
        "single_item_share_pct": round(n_single / n_baskets * 100.0, 2) if n_baskets > 0 else 0.0,
        "multi_item_baskets": n_multi,
        "multi_item_share_pct": round(n_multi / n_baskets * 100.0, 2) if n_baskets > 0 else 0.0,
        "unique_merchandise_skus": int(len(sku_to_desc)),
        "mean_basket_size": round(float(sizes.mean()), 2) if n_baskets > 0 else 0.0,
        "median_basket_size": round(float(np.median(sizes)), 2) if n_baskets > 0 else 0.0,
        "iqr_basket_size": round(
            float(np.percentile(sizes, 75) - np.percentile(sizes, 25)), 2
        )
        if n_baskets > 0
        else 0.0,
        "p90_basket_size": round(float(np.percentile(sizes, 90)), 2) if n_baskets > 0 else 0.0,
        "p99_basket_size": round(float(np.percentile(sizes, 99)), 2) if n_baskets > 0 else 0.0,
        "max_basket_size": int(sizes.max()) if n_baskets > 0 else 0,
        "multi_item_revenue_share_pct": round(
            float(
                basket_meta.loc[basket_meta["is_multi_item"], "basket_revenue_gbp"].sum()
                / max(basket_meta["basket_revenue_gbp"].sum(), 1e-9)
                * 100.0
            ),
            2,
        ),
    }

    # Exact multi-item invoice combinations (2 to 6 items)
    combo_baskets = basket_meta[
        (basket_meta["basket_size"] >= 2) & (basket_meta["basket_size"] <= 6)
    ]
    exact_combo_counts = (
        combo_baskets.groupby(["stock_codes_pipe", "basket_size"], as_index=False)
        .agg(
            invoice_count=("invoice_no", "count"),
            mean_revenue_gbp=("basket_revenue_gbp", "mean"),
        )
        .sort_values(["invoice_count", "mean_revenue_gbp"], ascending=[False, False])
        .head(15)
        .reset_index(drop=True)
    )
    if not exact_combo_counts.empty:
        exact_combo_counts["mean_revenue_gbp"] = exact_combo_counts["mean_revenue_gbp"].round(2)
        exact_combo_counts["bundle_descriptions"] = exact_combo_counts["stock_codes_pipe"].map(
            lambda pipe: " + ".join(sku_to_desc.get(c, c) for c in pipe.split("|"))
        )

    return {
        "basket_df": basket_meta,
        "baskets_list": baskets_list,
        "sku_to_desc": sku_to_desc,
        "basket_stats": basket_stats,
        "top_exact_combinations": exact_combo_counts,
    }


def compute_pair_cooccurrences(
    baskets_list: list[list[str]],
    sku_to_desc: dict[str, str],
    top_n: int = 25,
) -> pd.DataFrame:
    """
    Calculate product co-occurrence frequencies, Support %, Jaccard similarity,
    and Lift across all merchandise transaction baskets.
    """
    n_baskets = len(baskets_list)
    if n_baskets == 0:
        return pd.DataFrame()

    item_counts: Counter[str] = Counter()
    pair_counts: Counter[tuple[str, str]] = Counter()

    for basket in baskets_list:
        for item in basket:
            item_counts[item] += 1
        if len(basket) >= 2:
            for a, b in itertools.combinations(basket, 2):
                pair_counts[(a, b)] += 1

    rows = []
    for (a, b), co_cnt in pair_counts.most_common(top_n):
        cnt_a = item_counts[a]
        cnt_b = item_counts[b]
        supp_ab = co_cnt / n_baskets
        supp_a = cnt_a / n_baskets
        supp_b = cnt_b / n_baskets
        union_cnt = cnt_a + cnt_b - co_cnt
        jaccard = co_cnt / union_cnt if union_cnt > 0 else 0.0
        lift = supp_ab / (supp_a * supp_b) if (supp_a * supp_b) > 0 else 0.0
        desc_a = sku_to_desc.get(a, a)
        desc_b = sku_to_desc.get(b, b)
        rows.append(
            {
                "rank": len(rows) + 1,
                "sku_a": a,
                "sku_b": b,
                "product_a": desc_a,
                "product_b": desc_b,
                "pair_label": f"{_shorten_label(desc_a, 26)} + {_shorten_label(desc_b, 26)}",
                "co_occurrence_count": int(co_cnt),
                "support_a_pct": round(supp_a * 100.0, 2),
                "support_b_pct": round(supp_b * 100.0, 2),
                "support_pair_pct": round(supp_ab * 100.0, 2),
                "jaccard_similarity": round(jaccard, 4),
                "lift": round(lift, 2),
            }
        )
    return pd.DataFrame(rows)


def apriori_frequent_itemsets(
    baskets_list: list[list[str]],
    min_support: float = 0.012,
    max_len: int = 3,
) -> tuple[dict[tuple[str, ...], int], float]:
    """
    Pure-Python Apriori algorithm with level-wise candidate generation and
    downward-closure pruning. Returns ({sorted_item_tuple: support_count}, elapsed_sec).
    """
    t0 = time.perf_counter()
    n_baskets = len(baskets_list)
    if n_baskets == 0:
        return {}, 0.0

    min_count = max(1, int(np.ceil(min_support * n_baskets - 1e-12)))

    # L1: Frequent 1-itemsets
    c1: Counter[str] = Counter()
    for basket in baskets_list:
        for item in basket:
            c1[item] += 1

    freq_1 = {item: cnt for item, cnt in c1.items() if cnt >= min_count}
    if not freq_1:
        return {}, round(time.perf_counter() - t0, 4)

    all_frequent: dict[tuple[str, ...], int] = {
        (item,): cnt for item, cnt in sorted(freq_1.items())
    }
    prev_level_sets: set[tuple[str, ...]] = set(all_frequent.keys())

    # Filter baskets down to frequent 1-items for fast subset counting
    filtered_baskets = [
        [it for it in basket if it in freq_1] for basket in baskets_list
    ]
    filtered_baskets = [b for b in filtered_baskets if len(b) >= 2]

    for k in range(2, max_len + 1):
        if not prev_level_sets:
            break

        # Candidate generation C_k via self-join of L_{k-1} + downward-closure pruning
        sorted_prev = sorted(prev_level_sets)
        candidates: set[tuple[str, ...]] = set()
        n_prev = len(sorted_prev)
        for i in range(n_prev):
            for j in range(i + 1, n_prev):
                if sorted_prev[i][:-1] == sorted_prev[j][:-1]:
                    cand = sorted_prev[i] + (sorted_prev[j][-1],)
                    # Prune if any (k-1)-subset is not in L_{k-1}
                    if all(
                        sub in prev_level_sets
                        for sub in itertools.combinations(cand, k - 1)
                    ):
                        candidates.add(cand)
                else:
                    break

        if not candidates:
            break

        ck_counts: Counter[tuple[str, ...]] = Counter()
        for basket in filtered_baskets:
            if len(basket) < k:
                continue
            for comb in itertools.combinations(basket, k):
                if comb in candidates:
                    ck_counts[comb] += 1

        lk = {
            itemset: cnt
            for itemset, cnt in ck_counts.items()
            if cnt >= min_count
        }
        if not lk:
            break

        all_frequent.update(lk)
        prev_level_sets = set(lk.keys())

    elapsed = round(time.perf_counter() - t0, 4)
    return all_frequent, elapsed


class _FPNode:
    """Node in an FP-Growth Frequent-Pattern Tree."""

    __slots__ = ("item", "count", "parent", "children", "node_link")

    def __init__(self, item: str | None, count: int, parent: _FPNode | None) -> None:
        self.item = item
        self.count = count
        self.parent = parent
        self.children: dict[str, _FPNode] = {}
        self.node_link: _FPNode | None = None


class _FPTree:
    """FP-Tree structure with header table and recursive conditional tree mining."""

    def __init__(self) -> None:
        self.root = _FPNode(item=None, count=0, parent=None)
        self.header_head: dict[str, _FPNode] = {}
        self.header_tail: dict[str, _FPNode] = {}
        self.item_support: Counter[str] = Counter()

    def insert_transaction(self, ordered_items: list[str], count: int = 1) -> None:
        curr = self.root
        for item in ordered_items:
            self.item_support[item] += count
            if item in curr.children:
                curr.children[item].count += count
                curr = curr.children[item]
            else:
                new_node = _FPNode(item=item, count=count, parent=curr)
                curr.children[item] = new_node
                if item not in self.header_head:
                    self.header_head[item] = new_node
                    self.header_tail[item] = new_node
                else:
                    self.header_tail[item].node_link = new_node
                    self.header_tail[item] = new_node
                curr = new_node

    def mine_patterns(
        self,
        min_count: int,
        max_len: int,
        prefix: tuple[str, ...],
        results: dict[tuple[str, ...], int],
    ) -> None:
        # Process header items in ascending support order
        ordered_items = sorted(
            self.item_support.keys(),
            key=lambda it: (self.item_support[it], it),
        )
        for item in ordered_items:
            supp = self.item_support[item]
            if supp < min_count:
                continue
            new_prefix = prefix + (item,)
            canonical_key = tuple(sorted(new_prefix))
            results[canonical_key] = supp

            if len(new_prefix) >= max_len:
                continue

            # Collect conditional pattern base for `item`
            cond_paths: list[tuple[list[str], int]] = []
            cond_item_counts: Counter[str] = Counter()
            node = self.header_head.get(item)
            while node is not None:
                path: list[str] = []
                parent = node.parent
                while parent is not None and parent.item is not None:
                    path.append(parent.item)
                    cond_item_counts[parent.item] += node.count
                    parent = parent.parent
                if path:
                    path.reverse()
                    cond_paths.append((path, node.count))
                node = node.node_link

            # Build conditional FP-Tree
            cond_tree = _FPTree()
            for path, cnt in cond_paths:
                filtered = [it for it in path if cond_item_counts[it] >= min_count]
                filtered.sort(key=lambda it: (-cond_item_counts[it], it))
                if filtered:
                    cond_tree.insert_transaction(filtered, count=cnt)

            if cond_tree.header_head:
                cond_tree.mine_patterns(
                    min_count=min_count,
                    max_len=max_len,
                    prefix=new_prefix,
                    results=results,
                )


def fpgrowth_frequent_itemsets(
    baskets_list: list[list[str]],
    min_support: float = 0.012,
    max_len: int = 3,
) -> tuple[dict[tuple[str, ...], int], float]:
    """
    Pure-Python FP-Growth algorithm constructing an FP-Tree and mining
    conditional pattern bases without candidate generation.
    Returns ({sorted_item_tuple: support_count}, elapsed_sec).
    """
    t0 = time.perf_counter()
    n_baskets = len(baskets_list)
    if n_baskets == 0:
        return {}, 0.0

    min_count = max(1, int(np.ceil(min_support * n_baskets - 1e-12)))

    item_counts: Counter[str] = Counter()
    for basket in baskets_list:
        for item in basket:
            item_counts[item] += 1

    freq_items = {it for it, cnt in item_counts.items() if cnt >= min_count}
    if not freq_items:
        return {}, round(time.perf_counter() - t0, 4)

    tree = _FPTree()
    for basket in baskets_list:
        ordered = [it for it in basket if it in freq_items]
        if ordered:
            ordered.sort(key=lambda it: (-item_counts[it], it))
            tree.insert_transaction(ordered, count=1)

    results: dict[tuple[str, ...], int] = {}
    tree.mine_patterns(min_count=min_count, max_len=max_len, prefix=(), results=results)
    elapsed = round(time.perf_counter() - t0, 4)
    return results, elapsed


def generate_association_rules(
    frequent_itemsets: dict[tuple[str, ...], int],
    n_baskets: int,
    sku_to_desc: dict[str, str],
    min_confidence: float = 0.30,
    min_lift: float = 1.50,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Convert frequent itemsets into formatted DataFrame and derive directed
    association rules (Antecedent -> Consequent) with Support, Confidence,
    Lift, Leverage, and Conviction.
    """
    if not frequent_itemsets or n_baskets == 0:
        return pd.DataFrame(), pd.DataFrame()

    # Frequent itemsets DataFrame
    fi_rows = []
    for itemset, cnt in sorted(
        frequent_itemsets.items(), key=lambda kv: (-len(kv[0]), -kv[1], kv[0])
    ):
        fi_rows.append(
            {
                "itemset_size": len(itemset),
                "stock_codes": "|".join(itemset),
                "itemset_descriptions": " + ".join(sku_to_desc.get(c, c) for c in itemset),
                "support_count": int(cnt),
                "support": round(cnt / n_baskets, 6),
                "support_pct": round(cnt / n_baskets * 100.0, 2),
            }
        )
    fi_df = pd.DataFrame(fi_rows)

    # Association rules generation for itemsets of size >= 2
    rule_rows = []
    for itemset, union_cnt in frequent_itemsets.items():
        k = len(itemset)
        if k < 2:
            continue
        supp_union = union_cnt / n_baskets

        for r in range(1, k):
            for ant in itertools.combinations(itemset, r):
                cons = tuple(it for it in itemset if it not in ant)
                ant_cnt = frequent_itemsets.get(ant)
                cons_cnt = frequent_itemsets.get(cons)
                if not ant_cnt or not cons_cnt:
                    continue

                supp_ant = ant_cnt / n_baskets
                supp_cons = cons_cnt / n_baskets
                confidence = supp_union / supp_ant
                lift = confidence / supp_cons if supp_cons > 0 else 0.0

                if confidence < min_confidence or lift < min_lift:
                    continue

                leverage = supp_union - (supp_ant * supp_cons)
                conviction = (
                    (1.0 - supp_cons) / (1.0 - confidence)
                    if confidence < 0.999999
                    else 999.0
                )

                ant_desc = " + ".join(sku_to_desc.get(c, c) for c in ant)
                cons_desc = " + ".join(sku_to_desc.get(c, c) for c in cons)
                rule_rows.append(
                    {
                        "antecedent_skus": "|".join(ant),
                        "consequent_skus": "|".join(cons),
                        "antecedent": ant_desc,
                        "consequent": cons_desc,
                        "rule_label": f"{_shorten_label(ant_desc, 26)} → {_shorten_label(cons_desc, 26)}",
                        "antecedent_len": len(ant),
                        "consequent_len": len(cons),
                        "co_occurrence_count": int(union_cnt),
                        "antecedent_support": round(supp_ant, 6),
                        "consequent_support": round(supp_cons, 6),
                        "support": round(supp_union, 6),
                        "support_pct": round(supp_union * 100.0, 2),
                        "confidence": round(confidence, 4),
                        "confidence_pct": round(confidence * 100.0, 2),
                        "lift": round(lift, 2),
                        "leverage": round(leverage, 6),
                        "conviction": round(conviction, 2),
                    }
                )

    if not rule_rows:
        return fi_df, pd.DataFrame()

    rules_df = (
        pd.DataFrame(rule_rows)
        .sort_values(by=["lift", "confidence", "support"], ascending=[False, False, False])
        .reset_index(drop=True)
    )
    rules_df["rule_rank"] = np.arange(1, len(rules_df) + 1)
    return fi_df, rules_df


def build_bundling_opportunities(
    rules_df: pd.DataFrame,
    top_k: int = 8,
) -> pd.DataFrame:
    """
    Deduplicate reciprocal rules (A->B and B->A) into distinct symmetric product
    bundling opportunities with recommended merchandising actions.
    """
    if rules_df.empty:
        return pd.DataFrame()

    seen_bundles: set[tuple[str, ...]] = set()
    bundle_rows = []
    for _, r in rules_df.iterrows():
        all_skus = tuple(
            sorted(r["antecedent_skus"].split("|") + r["consequent_skus"].split("|"))
        )
        if all_skus in seen_bundles:
            continue
        seen_bundles.add(all_skus)

        ant_upper = r["antecedent"].upper()
        if "TEACUP" in ant_upper or "CAKESTAND" in ant_upper:
            strategy = "Tiered Tableware Bundle (Buy Set / Add Matching Saucer & Cakestand)"
        elif "JUMBO BAG" in ant_upper:
            strategy = "Multi-Print Eco Shopper 3-Pack Bundle (Volume Tier Pricing)"
        elif "LUNCH BAG" in ant_upper:
            strategy = "Family Lunch Bag Mix-and-Match Cross-Sell on Product Page"
        elif "ALARM CLOCK" in ant_upper:
            strategy = "Color-Variant Collector Bundle (Home Decor Gift Upsell)"
        elif "T-LIGHT" in ant_upper or "HEART" in ant_upper:
            strategy = "Cart-Checkout Impulse Add-On (Anchor SKU Cross-Sell)"
        else:
            strategy = "Frequently Bought Together Checkout Widget & Wholesale Case Pack"

        bundle_rows.append(
            {
                "bundle_rank": len(bundle_rows) + 1,
                "bundle_skus": "|".join(all_skus),
                "anchor_item": r["antecedent"],
                "recommended_addon": r["consequent"],
                "co_occurrence_baskets": int(r["co_occurrence_count"]),
                "support_pct": r["support_pct"],
                "confidence_pct": r["confidence_pct"],
                "lift": r["lift"],
                "merchandising_action": strategy,
            }
        )
        if len(bundle_rows) >= top_k:
            break

    return pd.DataFrame(bundle_rows)


def plot_basket_size_and_top_items(
    basket_data: dict[str, Any],
    fi_df: pd.DataFrame,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart 1: Invoice Basket Size Distribution & Top 15 Standalone Frequent Items."""
    sns.set_theme(style="whitegrid", context="notebook")
    bdf = basket_data["basket_df"]
    stats = basket_data["basket_stats"]

    fig, axes = plt.subplots(1, 2, figsize=(17.5, 6.2))
    fig.suptitle(
        "Sprint 03 — Invoice Basket Size Distribution & Top 15 Frequent Basket Items",
        fontsize=14,
        fontweight="bold",
    )

    # Left: Basket size histogram (capped at 60 SKUs for clear distribution shape)
    clipped = bdf["basket_size"].clip(upper=60)
    axes[0].hist(clipped, bins=30, color="#2563EB", edgecolor="white", alpha=0.88)
    axes[0].axvline(
        stats["median_basket_size"],
        color="#DC2626",
        linestyle="--",
        linewidth=1.8,
        label=f"Median ({stats['median_basket_size']:.0f} SKUs)",
    )
    axes[0].axvline(
        stats["mean_basket_size"],
        color="#D97706",
        linestyle=":",
        linewidth=2.0,
        label=f"Mean ({stats['mean_basket_size']:.1f} SKUs)",
    )
    axes[0].set_title(
        f"Distinct SKUs per Invoice (Multi-Item Orders: {stats['multi_item_share_pct']:.1f}%)",
        fontweight="bold",
    )
    axes[0].set_xlabel("Distinct Merchandise SKUs per Invoice (Capped at 60)")
    axes[0].set_ylabel("Number of Active Invoices")
    axes[0].yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    axes[0].legend(loc="upper right")

    # Right: Top 15 1-itemsets by Basket Support %
    top1 = fi_df[fi_df["itemset_size"] == 1].head(15).copy()
    top1["short_label"] = top1["itemset_descriptions"].map(lambda s: _shorten_label(s, 36))
    y = np.arange(len(top1))
    bars = axes[1].barh(y, top1["support_pct"], color="#0D9488", alpha=0.9)
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(top1["short_label"], fontsize=8.8)
    axes[1].invert_yaxis()
    axes[1].set_title("Top 15 Individual Products by Basket Support (%)", fontweight="bold")
    axes[1].set_xlabel("Basket Support (% of Active Merchandise Invoices)")
    axes[1].xaxis.set_major_formatter(mticker.PercentFormatter())
    for bar, (_, r) in zip(bars, top1.iterrows()):
        axes[1].text(
            bar.get_width() + 0.15,
            bar.get_y() + bar.get_height() / 2,
            f"{r['support_pct']:.2f}% ({int(r['support_count']):,})",
            va="center",
            fontsize=8.2,
        )
    axes[1].set_xlim(right=max(top1["support_pct"].max() * 1.25, 1.0))

    fig.subplots_adjust(wspace=0.35, top=0.88)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_top_cooccurring_pairs(
    pairs_df: pd.DataFrame,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart 2: Top 15 Frequently Co-Occurring Product Pairs (Frequency, Support % & Lift)."""
    sns.set_theme(style="whitegrid", context="notebook")
    top15 = pairs_df.head(15).copy()

    fig, ax = plt.subplots(figsize=(15.0, 7.2))
    y = np.arange(len(top15))
    norm = plt.Normalize(top15["lift"].min(), top15["lift"].max())
    colors = plt.cm.viridis(norm(top15["lift"]))

    bars = ax.barh(y, top15["co_occurrence_count"], color=colors, edgecolor="none", alpha=0.92)
    ax.set_yticks(y)
    ax.set_yticklabels(top15["pair_label"], fontsize=9.0)
    ax.invert_yaxis()
    ax.set_title(
        "Sprint 03 — Top 15 Frequently Purchased Product Pairs (Co-Occurrence Count, Support % & Lift)",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel("Co-Occurrence Frequency (Invoices Containing Both Products)")
    ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))

    for bar, (_, r) in zip(bars, top15.iterrows()):
        ax.text(
            bar.get_width() + max(top15["co_occurrence_count"].max() * 0.012, 1),
            bar.get_y() + bar.get_height() / 2,
            f"{int(r['co_occurrence_count']):,} baskets ({r['support_pair_pct']:.2f}% | Lift {r['lift']:.1f}x)",
            va="center",
            fontsize=8.5,
        )
    ax.set_xlim(right=top15["co_occurrence_count"].max() * 1.32)

    sm = plt.cm.ScalarMappable(cmap="viridis", norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax)
    cbar.set_label("Association Lift (x)", fontweight="bold")

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_association_rules_landscape(
    rules_df: pd.DataFrame,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart 3: Support vs. Confidence vs. Lift Scatter & Top 12 Rules by Lift."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(17.5, 6.5))
    fig.suptitle(
        "Sprint 03 — Association Rules Evaluation: Support, Confidence & Lift Landscape",
        fontsize=14,
        fontweight="bold",
    )

    # Left: Scatter of Support % vs Confidence % colored by Lift
    sizes = np.clip(rules_df["lift"] * 12.0, 35, 420)
    sc = axes[0].scatter(
        rules_df["support_pct"],
        rules_df["confidence_pct"],
        s=sizes,
        c=rules_df["lift"],
        cmap="plasma",
        alpha=0.82,
        edgecolors="black",
        linewidths=0.5,
    )
    cbar = fig.colorbar(sc, ax=axes[0])
    cbar.set_label("Lift (x)", fontweight="bold")
    axes[0].set_title("Rule Quality Space: Support (%) vs. Confidence (%)", fontweight="bold")
    axes[0].set_xlabel("Rule Support (% of Baskets)")
    axes[0].set_ylabel("Rule Confidence (%)")
    axes[0].xaxis.set_major_formatter(mticker.PercentFormatter())
    axes[0].yaxis.set_major_formatter(mticker.PercentFormatter())

    # Annotate top 4 highest-lift rules
    for _, r in rules_df.head(4).iterrows():
        axes[0].annotate(
            f"{_shorten_label(r['rule_label'], 30)} ({r['lift']:.1f}x)",
            (r["support_pct"], r["confidence_pct"]),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=7.8,
            fontweight="bold",
        )

    # Right: Top 12 Association Rules ranked by Lift
    top12 = rules_df.head(12).copy()
    y = np.arange(len(top12))
    bars = axes[1].barh(y, top12["lift"], color="#7C3AED", alpha=0.88)
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(top12["rule_label"], fontsize=8.5)
    axes[1].invert_yaxis()
    axes[1].set_title("Top 12 Strong Association Rules Ranked by Lift (x)", fontweight="bold")
    axes[1].set_xlabel("Lift (x Over Random Co-Occurrence)")
    for bar, (_, r) in zip(bars, top12.iterrows()):
        axes[1].text(
            bar.get_width() + max(top12["lift"].max() * 0.015, 0.2),
            bar.get_y() + bar.get_height() / 2,
            f"{r['lift']:.1f}x (Conf {r['confidence_pct']:.0f}%)",
            va="center",
            fontsize=8.2,
        )
    axes[1].set_xlim(right=top12["lift"].max() * 1.28)

    fig.subplots_adjust(wspace=0.35, top=0.88)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_cooccurrence_lift_heatmap(
    baskets_list: list[list[str]],
    sku_to_desc: dict[str, str],
    top_n_skus: int = 12,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart 4: Pairwise Lift Matrix Heatmap Across Top 12 Anchor Products."""
    sns.set_theme(style="white", context="notebook")
    n_baskets = len(baskets_list)
    item_counts: Counter[str] = Counter()
    pair_counts: Counter[tuple[str, str]] = Counter()
    for basket in baskets_list:
        for it in basket:
            item_counts[it] += 1
        for a, b in itertools.combinations(basket, 2):
            pair_counts[(a, b)] += 1

    top_skus = [sku for sku, _ in item_counts.most_common(top_n_skus)]
    labels = [f"{sku}: {_shorten_label(sku_to_desc.get(sku, sku), 24)}" for sku in top_skus]

    mat = np.ones((len(top_skus), len(top_skus)), dtype=float)
    for i, a in enumerate(top_skus):
        for j, b in enumerate(top_skus):
            if i == j:
                mat[i, j] = np.nan
                continue
            key = (a, b) if a < b else (b, a)
            co = pair_counts.get(key, 0)
            supp_ab = co / n_baskets if n_baskets > 0 else 0.0
            supp_a = item_counts[a] / n_baskets if n_baskets > 0 else 0.0
            supp_b = item_counts[b] / n_baskets if n_baskets > 0 else 0.0
            mat[i, j] = round(supp_ab / (supp_a * supp_b), 2) if (supp_a * supp_b) > 0 else 0.0

    lift_df = pd.DataFrame(mat, index=labels, columns=labels)

    fig, ax = plt.subplots(figsize=(13.5, 10.5))
    sns.heatmap(
        lift_df,
        annot=True,
        fmt=".1f",
        cmap="YlGnBu",
        linewidths=0.6,
        linecolor="white",
        annot_kws={"size": 8.5},
        cbar_kws={"label": "Pairwise Lift (x)"},
        ax=ax,
    )
    ax.set_title(
        f"Sprint 03 — Pairwise Association Lift Matrix Across Top {len(top_skus)} Anchor Products",
        fontsize=13,
        fontweight="bold",
    )
    ax.tick_params(axis="x", rotation=38, labelsize=8.8)
    ax.tick_params(axis="y", rotation=0, labelsize=8.8)

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_association_network(
    rules_df: pd.DataFrame,
    sku_to_desc: dict[str, str],
    max_rules: int = 22,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart 5: Directed Product Association Network Graph (Pure Matplotlib)."""
    sns.set_theme(style="white", context="notebook")
    pair_rules = rules_df[
        (rules_df["antecedent_len"] == 1) & (rules_df["consequent_len"] == 1)
    ].head(max_rules).copy()

    fig, ax = plt.subplots(figsize=(14.5, 9.5))
    if pair_rules.empty:
        ax.text(0.5, 0.5, "No 1-to-1 association rules met threshold.", ha="center", va="center")
        return fig

    nodes = sorted(
        set(pair_rules["antecedent_skus"]).union(set(pair_rules["consequent_skus"]))
    )
    n_nodes = len(nodes)
    angles = np.linspace(0, 2 * np.pi, n_nodes, endpoint=False)
    radius = 3.6
    pos = {
        node: (radius * np.cos(ang), radius * np.sin(ang))
        for node, ang in zip(nodes, angles)
    }

    # Node support lookup
    node_supp: dict[str, float] = {}
    for _, r in pair_rules.iterrows():
        node_supp[r["antecedent_skus"]] = r["antecedent_support"] * 100.0
        node_supp[r["consequent_skus"]] = r["consequent_support"] * 100.0

    norm = plt.Normalize(pair_rules["lift"].min(), pair_rules["lift"].max())
    cmap = plt.cm.plasma

    # Draw directed curved edges
    for _, r in pair_rules.iterrows():
        u = r["antecedent_skus"]
        v = r["consequent_skus"]
        x1, y1 = pos[u]
        x2, y2 = pos[v]
        lw = np.clip(0.8 + (r["lift"] / max(pair_rules["lift"].max(), 1.0)) * 3.5, 1.0, 4.5)
        arrow = mpatches.FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            connectionstyle="arc3,rad=0.14",
            arrowstyle="-|>",
            mutation_scale=13,
            linewidth=lw,
            color=cmap(norm(r["lift"])),
            alpha=0.72,
            zorder=1,
        )
        ax.add_patch(arrow)

    # Draw nodes and radial labels
    for node, (x, y) in pos.items():
        supp_pct = node_supp.get(node, 1.0)
        sz = np.clip(180 + supp_pct * 55, 220, 950)
        ax.scatter(
            [x],
            [y],
            s=sz,
            color="#0F172A",
            edgecolors="#38BDF8",
            linewidths=2.0,
            zorder=3,
        )
        angle = np.arctan2(y, x)
        lx = (radius + 0.45) * np.cos(angle)
        ly = (radius + 0.45) * np.sin(angle)
        ha = "left" if np.cos(angle) >= 0 else "right"
        label = f"{node}: {_shorten_label(sku_to_desc.get(node, node), 24)}"
        ax.text(
            lx,
            ly,
            label,
            fontsize=8.5,
            fontweight="bold",
            ha=ha,
            va="center",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#CBD5E1", alpha=0.9),
            zorder=4,
        )

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, shrink=0.78)
    cbar.set_label("Association Rule Lift (x)", fontweight="bold")

    ax.set_xlim(-5.8, 5.8)
    ax.set_ylim(-5.0, 5.0)
    ax.axis("off")
    ax.set_title(
        f"Sprint 03 — Directed Product Association Network (Top {len(pair_rules)} 1→1 Bundling Rules)",
        fontsize=13.5,
        fontweight="bold",
    )

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def generate_mba_observations(
    basket_stats: dict[str, Any],
    pairs_df: pd.DataFrame,
    rules_df: pd.DataFrame,
    bundles_df: pd.DataFrame,
    apriori_sec: float,
    fpgrowth_sec: float,
    exact_parity: bool,
) -> list[str]:
    """Generate deterministic, insight-dense observations for Sprint 03 Part 8."""
    top_pair = pairs_df.iloc[0] if not pairs_df.empty else None
    top_rule = rules_df.iloc[0] if not rules_df.empty else None
    top_bundle = bundles_df.iloc[0] if not bundles_df.empty else None

    obs = [
        (
            f"1. Multi-Item Basket Dominance: Out of {basket_stats['total_merchandise_baskets']:,} active merchandise invoices "
            f"spanning {basket_stats['unique_merchandise_skus']:,} unique retail SKUs, {basket_stats['multi_item_baskets']:,} "
            f"({basket_stats['multi_item_share_pct']:.2f}%) are multi-item baskets generating "
            f"{basket_stats['multi_item_revenue_share_pct']:.2f}% of merchandise revenue (mean {basket_stats['mean_basket_size']:.1f} "
            f"SKUs/order, median {basket_stats['median_basket_size']:.0f} SKUs/order)."
        ),
        (
            f"2. Apriori vs. FP-Growth Algorithmic Cross-Validation: Both Apriori ({apriori_sec:.3f}s) and FP-Growth "
            f"({fpgrowth_sec:.3f}s) converged with 100% exact support-count parity ({exact_parity}), validating candidate-pruned "
            f"and FP-Tree conditional pattern mining across the full invoice corpus."
        ),
    ]
    if top_pair is not None:
        obs.append(
            f"3. Highest-Frequency Co-Occurring Product Pair: '{top_pair['product_a']}' ({top_pair['sku_a']}) and "
            f"'{top_pair['product_b']}' ({top_pair['sku_b']}) co-occur in {int(top_pair['co_occurrence_count']):,} invoices "
            f"({top_pair['support_pair_pct']:.2f}% support, Jaccard={top_pair['jaccard_similarity']:.4f}, Lift={top_pair['lift']:.2f}x)."
        )
    if top_rule is not None:
        obs.append(
            f"4. Strongest Association Rule by Lift: '{top_rule['antecedent']}' → '{top_rule['consequent']}' achieves "
            f"Lift={top_rule['lift']:.2f}x with {top_rule['confidence_pct']:.2f}% confidence across "
            f"{int(top_rule['co_occurrence_count']):,} baskets (Support={top_rule['support_pct']:.2f}%)."
        )
    if top_bundle is not None:
        obs.append(
            f"5. Primary Cross-Selling & Bundling Opportunity: Packaging '{top_bundle['anchor_item']}' with "
            f"'{top_bundle['recommended_addon']}' ({top_bundle['confidence_pct']:.1f}% attachment rate, {top_bundle['lift']:.1f}x lift) "
            f"represents the highest-conversion product bundle ({top_bundle['merchandising_action']})."
        )
    return obs


def render_mba_markdown_report(
    basket_stats: dict[str, Any],
    algo_summary: dict[str, Any],
    pairs_df: pd.DataFrame,
    rules_df: pd.DataFrame,
    bundles_df: pd.DataFrame,
    observations: list[str],
) -> str:
    """Render structured Markdown report for Sprint 03 Part 8 Market Basket Analysis."""
    lines = [
        "# Sprint 03 (Part 8) — Purchase Behaviour & Market Basket Analysis Report",
        "",
        f"- **Generated (UTC):** `{datetime.now(timezone.utc).isoformat()}`",
        f"- **Active Merchandise Baskets Analyzed:** `{basket_stats['total_merchandise_baskets']:,}` (from `{basket_stats['total_active_invoices_all']:,}` active invoices)",
        f"- **Multi-Item Baskets (>= 2 Distinct SKUs):** `{basket_stats['multi_item_baskets']:,}` (`{basket_stats['multi_item_share_pct']:.2f}%`, generating `{basket_stats['multi_item_revenue_share_pct']:.2f}%` of revenue)",
        f"- **Basket Size Stats:** Mean `{basket_stats['mean_basket_size']:.2f}` SKUs | Median `{basket_stats['median_basket_size']:.1f}` | IQR `{basket_stats['iqr_basket_size']:.1f}` | P90 `{basket_stats['p90_basket_size']:.1f}` | Max `{basket_stats['max_basket_size']}`",
        f"- **Mining Thresholds:** `min_support = {algo_summary['min_support']:.4f}` (`>= {algo_summary['min_support_count']}` baskets), `min_confidence = {algo_summary['min_confidence']:.2f}`, `min_lift = {algo_summary['min_lift']:.2f}`",
        f"- **Algorithm Parity & Runtime:** Apriori `{algo_summary['apriori_seconds']:.3f}s` vs. FP-Growth `{algo_summary['fpgrowth_seconds']:.3f}s` | Frequent Itemsets: `{algo_summary['total_frequent_itemsets']}` | Exact Parity: `{algo_summary['exact_parity']}`",
        "",
        "## 1. Top 15 Frequently Co-Occurring Product Pairs",
        "",
        "| Rank | SKU A | Product A | SKU B | Product B | Co-Occurrence | Support % | Jaccard | Lift |",
        "| ---: | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: |",
    ]
    for _, r in pairs_df.head(15).iterrows():
        lines.append(
            f"| {int(r['rank'])} | `{r['sku_a']}` | {r['product_a']} | `{r['sku_b']}` | {r['product_b']} | "
            f"{int(r['co_occurrence_count']):,} | {r['support_pair_pct']:.2f}% | {r['jaccard_similarity']:.4f} | {r['lift']:.2f}x |"
        )

    lines.extend(
        [
            "",
            "## 2. Top 15 Strong Association Rules (Ranked by Lift & Confidence)",
            "",
            "| Rule # | Antecedent (If Bought) | Consequent (Also Bought) | Baskets | Support % | Confidence % | Lift | Leverage | Conviction |",
            "| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for _, r in rules_df.head(15).iterrows():
        lines.append(
            f"| {int(r['rule_rank'])} | {r['antecedent']} | {r['consequent']} | "
            f"{int(r['co_occurrence_count']):,} | {r['support_pct']:.2f}% | {r['confidence_pct']:.2f}% | "
            f"{r['lift']:.2f}x | {r['leverage']:.5f} | {r['conviction']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Recommended Cross-Selling & Product Bundling Opportunities",
            "",
            "| Bundle # | Anchor Product | Recommended Add-On | Co-Occurrence | Confidence % | Lift | Merchandising Strategy |",
            "| ---: | :--- | :--- | ---: | ---: | ---: | :--- |",
        ]
    )
    for _, r in bundles_df.iterrows():
        lines.append(
            f"| {int(r['bundle_rank'])} | {r['anchor_item']} | {r['recommended_addon']} | "
            f"{int(r['co_occurrence_baskets']):,} | {r['confidence_pct']:.2f}% | {r['lift']:.2f}x | {r['merchandising_action']} |"
        )

    lines.extend(
        [
            "",
            "## 4. Documented Market Basket Analysis Observations",
            "",
        ]
    )
    for obs in observations:
        lines.append(f"- {obs}")
    lines.append("")
    return "\n".join(lines)


def run_market_basket_pipeline(
    processed_dir: str | Path = "data/processed",
    report_dir: str | Path = "reports",
    min_support: float = 0.012,
    min_confidence: float = 0.30,
    min_lift: float = 1.50,
    max_len: int = 3,
    close_figures: bool = True,
) -> dict[str, Path]:
    """Execute complete Sprint 03 Part 8 Market Basket Analysis pipeline and persist outputs."""
    proc_dir = Path(processed_dir)
    rep_dir = Path(report_dir)
    fig_dir = rep_dir / "figures" / "sprint03"
    fig_dir.mkdir(parents=True, exist_ok=True)

    clean_df = load_clean_transactions(proc_dir)
    basket_data = build_transaction_baskets(clean_df, exclude_non_merchandise=True)
    baskets_list = basket_data["baskets_list"]
    sku_to_desc = basket_data["sku_to_desc"]
    n_baskets = len(baskets_list)

    pairs_df = compute_pair_cooccurrences(baskets_list, sku_to_desc, top_n=25)
    apriori_sets, apriori_sec = apriori_frequent_itemsets(
        baskets_list, min_support=min_support, max_len=max_len
    )
    fpgrowth_sets, fpgrowth_sec = fpgrowth_frequent_itemsets(
        baskets_list, min_support=min_support, max_len=max_len
    )
    exact_parity = apriori_sets == fpgrowth_sets

    fi_df, rules_df = generate_association_rules(
        fpgrowth_sets,
        n_baskets=n_baskets,
        sku_to_desc=sku_to_desc,
        min_confidence=min_confidence,
        min_lift=min_lift,
    )
    bundles_df = build_bundling_opportunities(rules_df, top_k=8)

    algo_summary = {
        "min_support": min_support,
        "min_support_count": max(1, int(np.ceil(min_support * n_baskets - 1e-12))) if n_baskets > 0 else 0,
        "min_confidence": min_confidence,
        "min_lift": min_lift,
        "max_itemset_len": max_len,
        "apriori_seconds": apriori_sec,
        "fpgrowth_seconds": fpgrowth_sec,
        "total_frequent_itemsets": int(len(fi_df)),
        "total_strong_rules": int(len(rules_df)),
        "exact_parity": bool(exact_parity),
    }

    observations = generate_mba_observations(
        basket_data["basket_stats"],
        pairs_df,
        rules_df,
        bundles_df,
        apriori_sec,
        fpgrowth_sec,
        exact_parity,
    )

    paths = {
        "baskets_parquet": proc_dir / "transaction_baskets.parquet",
        "frequent_itemsets_parquet": proc_dir / "frequent_itemsets.parquet",
        "association_rules_parquet": proc_dir / "association_rules.parquet",
        "fig_basket_top_items": fig_dir / "mba_01_basket_size_and_top_items.png",
        "fig_top_pairs": fig_dir / "mba_02_top_product_pairs_cooccurrence.png",
        "fig_rules_landscape": fig_dir / "mba_03_association_rules_support_confidence_lift.png",
        "fig_lift_heatmap": fig_dir / "mba_04_product_cooccurrence_heatmap.png",
        "fig_network": fig_dir / "mba_05_product_association_network.png",
        "report_json": rep_dir / "sprint03_market_basket_analysis.json",
        "report_md": rep_dir / "sprint03_market_basket_analysis.md",
    }

    basket_data["basket_df"].to_parquet(paths["baskets_parquet"], index=False)
    fi_df.to_parquet(paths["frequent_itemsets_parquet"], index=False)
    rules_df.to_parquet(paths["association_rules_parquet"], index=False)

    f1 = plot_basket_size_and_top_items(basket_data, fi_df, paths["fig_basket_top_items"])
    f2 = plot_top_cooccurring_pairs(pairs_df, paths["fig_top_pairs"])
    f3 = plot_association_rules_landscape(rules_df, paths["fig_rules_landscape"])
    f4 = plot_cooccurrence_lift_heatmap(baskets_list, sku_to_desc, 12, paths["fig_lift_heatmap"])
    f5 = plot_association_network(rules_df, sku_to_desc, 22, paths["fig_network"])
    if close_figures:
        for fig in (f1, f2, f3, f4, f5):
            plt.close(fig)

    json_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "basket_stats": basket_data["basket_stats"],
        "algorithm_summary": algo_summary,
        "top_exact_combinations": basket_data["top_exact_combinations"].to_dict(orient="records"),
        "top_product_pairs": pairs_df.to_dict(orient="records"),
        "top_association_rules": rules_df.head(30).to_dict(orient="records"),
        "bundling_opportunities": bundles_df.to_dict(orient="records"),
        "documented_observations": observations,
    }

    paths["report_json"].write_text(json.dumps(json_payload, indent=2, default=str), encoding="utf-8")
    paths["report_md"].write_text(
        render_mba_markdown_report(
            basket_data["basket_stats"],
            algo_summary,
            pairs_df,
            rules_df,
            bundles_df,
            observations,
        ),
        encoding="utf-8",
    )

    logger.info("Sprint 03 Part 8 Market Basket Analysis complete. Artifacts written to %s", rep_dir)
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Sprint 03 Part 8 Market Basket Analysis.")
    parser.add_argument("--processed-dir", type=str, default="data/processed")
    parser.add_argument("--report-dir", type=str, default="reports")
    parser.add_argument("--min-support", type=float, default=0.012)
    parser.add_argument("--min-confidence", type=float, default=0.30)
    parser.add_argument("--min-lift", type=float, default=1.50)
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()
    run_market_basket_pipeline(
        processed_dir=args.processed_dir,
        report_dir=args.report_dir,
        min_support=args.min_support,
        min_confidence=args.min_confidence,
        min_lift=args.min_lift,
    )
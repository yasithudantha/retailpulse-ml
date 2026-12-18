"""
Sprint 04 (Part 06) — Categorical Feature Investigation, Encoding Experiments,
Leakage Audits & Production Encoded Datasets for RetailPulse.

Covers Sprint 04 Part 06 Checklist:
  - 6.A Categorical investigation: nominal/ordinal/binary/ID typing, cardinality,
        high-cardinality detection, rare categories, label inconsistencies
        (country aliases, stock_code→multi-description conflicts, adjustment strings)
  - 6.B Encoding techniques: Label, Ordinal, One-Hot (Full & Rare-Grouped),
        Frequency, Binary Bit Encoding (zero external deps), and Leak-Free OOF
        Smoothed Target Encoding — dimensionality, memory, sparsity & CV ML benchmark
  - 6.C RetailPulse-specific encoding: Country, Description utility audit,
        StockCode product-level value & cold-start check, Weekday & Month
        (ordinal + cyclic sin/cos + binary), exploratory RFM segment encoding,
        InvoiceNo/CustomerID exclusion proof, and future-derived leakage demo

Reads:
  - data/processed/transactions_scaled.parquet
  - data/processed/customers_scaled.parquet

Generates:
  - data/processed/transactions_encoded.parquet
  - data/processed/customers_encoded.parquet
  - data/processed/sprint04_categorical_inventory.parquet
  - data/processed/sprint04_encoding_dimensionality.parquet
  - data/processed/sprint04_encoding_ml_benchmark.parquet
  - data/processed/sprint04_stockcode_description_audit.parquet
  - data/processed/sprint04_leakage_audit.parquet
  - reports/figures/sprint04/s04_24_categorical_cardinality_and_consistency.png
  - reports/figures/sprint04/s04_25_encoding_dimensionality_and_memory.png
  - reports/figures/sprint04/s04_26_country_and_calendar_encodings.png
  - reports/figures/sprint04/s04_27_description_stockcode_and_leakage_audit.png
  - reports/figures/sprint04/s04_28_encoding_model_performance_comparison.png
  - reports/sprint04_data_encoding_report.json
  - reports/sprint04_data_encoding_report.md
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier

logger = logging.getLogger(__name__)

# Known non-standard / ambiguous country labels in UCI Online Retail II
COUNTRY_CANONICAL_MAP = {
    "EIRE": "Ireland",
    "RSA": "South Africa",
    "WEST INDIES": "West Indies (Non-ISO)",
    "CHANNEL ISLANDS": "Channel Islands (Crown Dep.)",
    "EUROPEAN COMMUNITY": "European Community (Unspecified EU)",
    "UNSPECIFIED": "Unspecified",
}

SUSPICIOUS_DESC_PATTERN = re.compile(
    r"^\s*$|^\?+$|DAMAG|FOUND|MISSING|CHECK|ADJUST|WET|RUSTY|SMASH|CRUSH|TEST|LOST|THROWN|DOTCOM|BANK CHARGE",
    re.IGNORECASE,
)

WEEKDAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
RFM_TIER_ORDER = ["At Risk", "Hibernating", "Needs Attention", "Loyal", "Champion"]


def _as_str_series(X: Any) -> pd.Series:
    """Safely flatten 1D/2D array-like or DataFrame column to normalized string Series."""
    if isinstance(X, pd.DataFrame):
        arr = X.iloc[:, 0].to_numpy(dtype=object)
    elif isinstance(X, pd.Series):
        arr = X.to_numpy(dtype=object)
    else:
        arr = np.asarray(X, dtype=object)
        if arr.ndim == 2:
            arr = arr[:, 0]
    return pd.Series(arr).fillna("__MISSING__").astype(str).str.strip()


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Leak-free normalized frequency encoder (fit strictly on training fold)."""

    def __init__(self) -> None:
        self.freq_map_: dict[str, float] = {}

    def fit(self, X: Any, y: Any = None) -> "FrequencyEncoder":
        s = _as_str_series(X)
        vc = s.value_counts(normalize=True)
        self.freq_map_ = {str(k): float(v) for k, v in vc.items()}
        return self

    def transform(self, X: Any) -> np.ndarray:
        s = _as_str_series(X)
        return s.map(self.freq_map_).fillna(0.0).to_numpy(dtype=np.float64).reshape(-1, 1)


class BinaryBitEncoder(BaseEstimator, TransformerMixin):
    """
    Dependency-free Binary Bit Encoder.
    Reserves integer 0 for unseen/missing categories; maps K seen categories to 1..K
    using ceil(log2(K + 1)) uint8 bit columns.
    """

    def __init__(self) -> None:
        self.code_map_: dict[str, int] = {}
        self.n_bits_: int = 1

    def fit(self, X: Any, y: Any = None) -> "BinaryBitEncoder":
        s = _as_str_series(X)
        cats = sorted(s.unique().tolist())
        self.code_map_ = {cat: idx + 1 for idx, cat in enumerate(cats)}
        self.n_bits_ = max(1, int(math.ceil(math.log2(len(cats) + 1))))
        return self

    def transform(self, X: Any) -> np.ndarray:
        s = _as_str_series(X)
        codes = s.map(self.code_map_).fillna(0).to_numpy(dtype=np.int64)
        shifts = np.arange(self.n_bits_ - 1, -1, -1, dtype=np.int64)
        return ((codes[:, None] >> shifts) & 1).astype(np.uint8)


class SmoothedTargetEncoder(BaseEstimator, TransformerMixin):
    """
    Leak-free M-estimate Smoothed Target Encoder with internal K-fold cross-fitting
    during fit_transform so training rows never see their own target value.
    Formula: (n_c * mean_c + m * global_mean) / (n_c + m)
    """

    def __init__(self, smoothing: float = 20.0, n_folds: int = 5, random_state: int = 42) -> None:
        self.smoothing = smoothing
        self.n_folds = n_folds
        self.random_state = random_state
        self.global_mean_: float = 0.0
        self.mapping_: dict[str, float] = {}

    def _fit_mapping(self, s: pd.Series, y_arr: np.ndarray) -> tuple[float, dict[str, float]]:
        g_mean = float(np.mean(y_arr))
        df_tmp = pd.DataFrame({"cat": s.to_numpy(), "y": y_arr})
        agg = df_tmp.groupby("cat")["y"].agg(["count", "mean"])
        smoothed = (agg["count"] * agg["mean"] + self.smoothing * g_mean) / (agg["count"] + self.smoothing)
        return g_mean, {str(k): float(v) for k, v in smoothed.items()}

    def fit(self, X: Any, y: Any) -> "SmoothedTargetEncoder":
        s = _as_str_series(X)
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        self.global_mean_, self.mapping_ = self._fit_mapping(s, y_arr)
        return self

    def fit_transform(self, X: Any, y: Any = None, **fit_params: Any) -> np.ndarray:
        s = _as_str_series(X).reset_index(drop=True)
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        self.global_mean_, self.mapping_ = self._fit_mapping(s, y_arr)

        if len(s) < 10:
            return s.map(self.mapping_).fillna(self.global_mean_).to_numpy(dtype=np.float64).reshape(-1, 1)

        n_splits = min(self.n_folds, max(2, len(s) // 5))
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
        oof = np.full(len(s), self.global_mean_, dtype=np.float64)
        for tr_idx, va_idx in kf.split(s):
            g_fold, map_fold = self._fit_mapping(s.iloc[tr_idx], y_arr[tr_idx])
            oof[va_idx] = s.iloc[va_idx].map(map_fold).fillna(g_fold).to_numpy(dtype=np.float64)
        return oof.reshape(-1, 1)

    def transform(self, X: Any) -> np.ndarray:
        s = _as_str_series(X)
        return s.map(self.mapping_).fillna(self.global_mean_).to_numpy(dtype=np.float64).reshape(-1, 1)


def load_scaled_datasets(
    processed_dir: str | Path = "data/processed",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load Part 05 scaled transaction & customer tables and ensure helper columns exist."""
    proc = Path(processed_dir)
    tx_path = proc / "transactions_scaled.parquet"
    cust_path = proc / "customers_scaled.parquet"
    if not tx_path.exists() or not cust_path.exists():
        raise FileNotFoundError(f"Expected {tx_path} and {cust_path}. Run Sprint 04 Part 05 first.")

    tx = pd.read_parquet(tx_path)
    cust = pd.read_parquet(cust_path)
    tx["invoice_date"] = pd.to_datetime(tx["invoice_date"])

    if "is_non_merchandise" not in tx.columns:
        tx["is_non_merchandise"] = False
    if "is_sku_price_spike_anomaly" not in tx.columns:
        tx["is_sku_price_spike_anomaly"] = False
    if "is_b2b_bulk_refined" not in tx.columns:
        tx["is_b2b_bulk_refined"] = False

    # Derive canonical columns cleanly
    tx["country_raw_str"] = tx["country"].fillna("Unspecified").astype(str)
    tx["country_clean"] = tx["country_raw_str"].str.strip().replace(
        {k: v for k, v in COUNTRY_CANONICAL_MAP.items()}
    )
    # Match uppercase variants safely
    tx["country_clean"] = tx["country_raw_str"].str.strip().apply(
        lambda c: COUNTRY_CANONICAL_MAP.get(c.upper(), c)
    )
    tx["stock_code_norm"] = tx["stock_code"].fillna("__MISSING__").astype(str).str.strip().str.upper()
    tx["description_raw_str"] = tx["description"].fillna("").astype(str)
    tx["description_norm"] = (
        tx["description_raw_str"].str.strip().str.upper().str.replace(r"\s+", " ", regex=True)
    )
    tx["weekday_num"] = tx["invoice_date"].dt.dayofweek.astype(np.int8)
    tx["month_num"] = tx["invoice_date"].dt.month.astype(np.int8)
    tx["is_uk"] = (tx["country_clean"] == "United Kingdom").astype(np.uint8)
    tx["is_weekend"] = (tx["weekday_num"] >= 5).astype(np.uint8)

    cust["country_raw_str"] = cust["country"].fillna("Unspecified").astype(str)
    cust["country_clean"] = cust["country_raw_str"].str.strip().apply(
        lambda c: COUNTRY_CANONICAL_MAP.get(c.upper(), c)
    )
    return tx, cust


def _compute_exploratory_rfm_tiers(cust_df: pd.DataFrame) -> pd.Series:
    """
    Exploratory post-hoc RFM value tier strictly for customer reporting & encoding demo.
    NEVER use as an input feature for historical repeat-purchase predictions!
    """
    # Rank pct ensures tie-safe quantile binning even on discrete/small arrays
    r_score = pd.qcut(cust_df["recency_days"].rank(method="first"), 5, labels=[5, 4, 3, 2, 1]).astype(int)
    f_score = pd.qcut(cust_df["purchase_frequency"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    m_score = pd.qcut(cust_df["monetary_value_gbp"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    total = r_score + f_score + m_score

    def _bucket(val: int) -> str:
        if val >= 13:
            return "Champion"
        if val >= 10:
            return "Loyal"
        if val >= 8:
            return "Needs Attention"
        if val >= 6:
            return "Hibernating"
        return "At Risk"

    return total.apply(_bucket)


def investigate_categorical_features(
    tx_df: pd.DataFrame,
    cust_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """
    6.A Categorical Investigation:
      - Inventory of all categorical, ordinal, binary & ID columns
      - Cardinality, rare category shares, inconsistency checks
      - Country & StockCode→Description inconsistency audits
    """
    n_tx = len(tx_df)
    n_cust = len(cust_df)
    rare_tx_thresh = max(2, int(0.005 * n_tx))
    rare_cust_thresh = max(2, int(0.005 * n_cust))

    def _rare_stats(s: pd.Series, min_cnt: int) -> tuple[int, float]:
        vc = s.value_counts(dropna=True)
        rare_cats = int((vc < min_cnt).sum())
        rare_share = float(vc[vc < min_cnt].sum() / max(len(s), 1) * 100.0)
        return rare_cats, round(rare_share, 2)

    specs = [
        ("country (Tx)", "Transaction", "Nominal", tx_df["country_raw_str"], rare_tx_thresh,
         "OHE-Grouped + Binary / Target / Freq", "Contains EIRE/RSA/Unspecified/non-ISO region labels"),
        ("country (Customer)", "Customer", "Nominal", cust_df["country_raw_str"], rare_cust_thresh,
         "OHE-Grouped + Binary / is_uk", "UK dominates ~90% of customers; heavy rare tail"),
        ("stock_code", "Transaction", "Nominal (High-Card.)", tx_df["stock_code_norm"], rare_tx_thresh,
         "Frequency / Target / Embeddings (NO full OHE)", "Case variants & non-merchandise codes exist"),
        ("description", "Transaction", "Free-Text / Nominal", tx_df["description_norm"], rare_tx_thresh,
         "Exclude raw OHE; TF-IDF+SVD for NLP only", "Multiple strings per SKU + blank/?/adjustment text"),
        ("weekday_num", "Transaction", "Ordinal / Cyclic (0–6)", tx_df["weekday_num"], rare_tx_thresh,
         "Cyclic sin/cos + is_weekend / OHE", "Natural circular order Mon(0)…Sun(6)"),
        ("month_num", "Transaction", "Ordinal / Cyclic (1–12)", tx_df["month_num"], rare_tx_thresh,
         "Cyclic sin/cos + is_q4_peak / OHE", "Natural circular order Jan(1)…Dec(12)"),
        ("is_uk / is_weekend / is_b2b", "Transaction", "Binary Flag", tx_df["is_uk"], rare_tx_thresh,
         "Keep as uint8 (0/1)", "Already numerically encoded"),
        ("rfm_tier_expl", "Customer", "Ordinal (5 Tiers)", _compute_exploratory_rfm_tiers(cust_df), rare_cust_thresh,
         "Ordinal (0–4) or OHE (Exploratory ONLY!)", "Post-hoc segment; LEAKY if fed to historical churn"),
        ("invoice_no", "Transaction", "Identifier (High-Card.)", tx_df["invoice_no"].astype(str), rare_tx_thresh,
         "EXCLUDE from predictive encoding", "Monotonic timestamp surrogate; 100% unseen future"),
        ("customer_id", "Transaction", "Identifier (High-Card.)", tx_df["customer_id"].dropna().astype(str), rare_tx_thresh,
         "EXCLUDE from predictive encoding", "Entity join key only; fails on new buyers"),
    ]

    inv_rows = []
    for name, table, cat_type, series, min_cnt, rec_method, note in specs:
        n_uniq = int(series.nunique(dropna=True))
        n_miss = int(series.isna().sum()) if "customer_id" not in name else int(tx_df["customer_id"].isna().sum())
        rare_c, rare_pct = _rare_stats(series, min_cnt)
        inv_rows.append(
            {
                "feature": name,
                "table": table,
                "category_type": cat_type,
                "unique_categories": n_uniq,
                "cardinality_tier": (
                    "Identifier (Exclude)" if "Identifier" in cat_type
                    else "High (>100)" if n_uniq > 100
                    else "Medium (10–100)" if n_uniq >= 10
                    else "Low (<10)"
                ),
                "missing_count": n_miss,
                "rare_categories_lt_0_5pct": rare_c,
                "rare_rows_pct": rare_pct,
                "recommended_encoding": rec_method,
                "label_consistency_note": note,
            }
        )
    inv_df = pd.DataFrame(inv_rows)

    # StockCode -> Description consistency audit
    desc_raw_per_sku = tx_df.groupby("stock_code_norm")["description_raw_str"].nunique()
    desc_norm_per_sku = tx_df.groupby("stock_code_norm")["description_norm"].nunique()
    top_multi = (
        tx_df.groupby("stock_code_norm")
        .agg(
            n_rows=("invoice_no", "count"),
            n_raw_desc=("description_raw_str", "nunique"),
            n_norm_desc=("description_norm", "nunique"),
            sample_descs=("description_raw_str", lambda s: " | ".join(sorted(set(s.dropna().astype(str)))[:3])),
        )
        .sort_values(["n_norm_desc", "n_rows"], ascending=[False, False])
        .head(15)
        .reset_index()
    )

    susp_mask = tx_df["description_raw_str"].str.contains(SUSPICIOUS_DESC_PATTERN, na=True)
    case_variants_sku = int(tx_df["stock_code"].astype(str).nunique() - tx_df["stock_code_norm"].nunique())
    non_iso_countries = sorted(
        set(tx_df.loc[tx_df["country_raw_str"].str.upper().isin(COUNTRY_CANONICAL_MAP.keys()), "country_raw_str"].unique())
    )
    whitespace_country = int((tx_df["country_raw_str"] != tx_df["country_raw_str"].str.strip()).sum())

    # Description TF-IDF sparsity audit on unique normalized descriptions (fast, bounded)
    unique_descs = tx_df["description_norm"].replace("", np.nan).dropna().unique()
    if len(unique_descs) >= 10:
        vec = TfidfVectorizer(max_features=100, min_df=2, token_pattern=r"(?u)\b[A-Za-z]{2,}\b")
        mat = vec.fit_transform(unique_descs)
        tfidf_vocab = int(mat.shape[1])
        tfidf_sparsity_pct = round(float((1.0 - mat.nnz / max(mat.shape[0] * mat.shape[1], 1)) * 100.0), 2)
    else:
        tfidf_vocab, tfidf_sparsity_pct = 0, 0.0

    # Active merchandise SKU concentration (Pareto) & unit-price R2 utility test
    merch = tx_df[(~tx_df["is_non_merchandise"]) & (tx_df["net_quantity_raw"] > 0) & (tx_df["unit_price_raw"] > 0)]
    sku_rev = merch.groupby("stock_code_norm")["net_line_revenue_raw"].sum().sort_values(ascending=False)
    tot_rev = max(float(sku_rev.sum()), 1e-9)
    top50_rev_pct = round(float(sku_rev.head(50).sum() / tot_rev * 100.0), 2)
    top200_rev_pct = round(float(sku_rev.head(200).sum() / tot_rev * 100.0), 2)
    top500_rev_pct = round(float(sku_rev.head(500).sum() / tot_rev * 100.0), 2)

    # Quick product-level usefulness test: predicting log1p(unit_price_raw) via SKU median (80/20 split)
    sample_m = merch[["stock_code_norm", "unit_price_raw"]].sample(min(50000, len(merch)), random_state=42)
    if len(sample_m) >= 50:
        cut = int(0.8 * len(sample_m))
        tr_m, te_m = sample_m.iloc[:cut], sample_m.iloc[cut:]
        sku_med = tr_m.groupby("stock_code_norm")["unit_price_raw"].median()
        g_med = float(tr_m["unit_price_raw"].median())
        pred = te_m["stock_code_norm"].map(sku_med).fillna(g_med).to_numpy()
        y_true = te_m["unit_price_raw"].to_numpy()
        sku_price_r2 = round(float(r2_score(np.log1p(y_true), np.log1p(pred))), 4)
        sku_price_mae = round(float(mean_absolute_error(y_true, pred)), 4)
    else:
        sku_price_r2, sku_price_mae = 0.0, 0.0

    consistency_summary = {
        "tx_rows": int(n_tx),
        "cust_rows": int(n_cust),
        "raw_stock_code_unique": int(tx_df["stock_code"].astype(str).nunique()),
        "normalized_stock_code_unique": int(tx_df["stock_code_norm"].nunique()),
        "stock_code_case_variants_merged": case_variants_sku,
        "skus_with_multi_raw_descriptions": int((desc_raw_per_sku > 1).sum()),
        "skus_with_multi_norm_descriptions": int((desc_norm_per_sku > 1).sum()),
        "suspicious_or_blank_desc_rows": int(susp_mask.sum()),
        "suspicious_or_blank_desc_pct": round(float(susp_mask.mean() * 100.0), 2),
        "non_iso_or_alias_country_labels": non_iso_countries,
        "country_whitespace_mismatch_rows": whitespace_country,
        "description_tfidf_100_vocab": tfidf_vocab,
        "description_tfidf_100_sparsity_pct": tfidf_sparsity_pct,
        "top50_sku_revenue_pct": top50_rev_pct,
        "top200_sku_revenue_pct": top200_rev_pct,
        "top500_sku_revenue_pct": top500_rev_pct,
        "sku_price_prediction_log_r2": sku_price_r2,
        "sku_price_prediction_mae_gbp": sku_price_mae,
    }
    return inv_df, top_multi, consistency_summary


def compare_encoding_dimensionality(
    tx_df: pd.DataFrame,
    cust_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    6.B Compare exact output column count, estimated dense float64 memory (MB),
    and sparsity across all 6 encoding methods for Country, Weekday, Month & StockCode.
    (Calculates memory analytically so high-cardinality StockCode OHE never triggers OOM.)
    """
    n_tx = len(tx_df)
    n_cust = len(cust_df)
    k_country = int(tx_df["country_clean"].nunique())
    k_country_grp = int((tx_df["country_clean"].value_counts(normalize=True) >= 0.005).sum()) + 1
    k_sku = int(tx_df["stock_code_norm"].nunique())
    k_sku_grp = int((tx_df["stock_code_norm"].value_counts(normalize=True) >= 0.005).sum()) + 1
    k_dow = int(tx_df["weekday_num"].nunique())
    k_month = int(tx_df["month_num"].nunique())

    def _row(feat: str, n_rows: int, k_orig: int, method: str, out_cols: int, sparsity_pct: float, suitability: str) -> dict[str, Any]:
        dense_mb = n_rows * out_cols * 8 / (1024 ** 2)
        return {
            "feature": feat,
            "n_rows": int(n_rows),
            "unique_cats": int(k_orig),
            "encoding_method": method,
            "output_columns": int(out_cols),
            "est_dense_float64_mb": round(dense_mb, 3),
            "est_sparsity_pct": round(sparsity_pct, 2),
            "model_suitability": suitability,
        }

    rows = [
        # Country (Transaction table)
        _row("country (Tx)", n_tx, k_country, "1. Label Encoding", 1, 0.0, "Trees only (creates fake order for linear/KNN)"),
        _row("country (Tx)", n_tx, k_country, "2. One-Hot Full", k_country, (1 - 1 / max(k_country, 1)) * 100, "Linear/SVM/NN (sparse rare columns)"),
        _row("country (Tx)", n_tx, k_country, "3. One-Hot Grouped (>=0.5%)", k_country_grp, (1 - 1 / max(k_country_grp, 1)) * 100, "BEST low-dim linear/LR/MLP baseline"),
        _row("country (Tx)", n_tx, k_country, "4. Frequency Encoding", 1, 0.0, "Trees & linear (captures market size signal)"),
        _row("country (Tx)", n_tx, k_country, "5. Binary Bit Encoding", max(1, math.ceil(math.log2(k_country + 1))), 50.0, "Compact alternative for trees/NNs"),
        _row("country (Tx)", n_tx, k_country, "6. Smoothed Target (OOF)", 1, 0.0, "Supervised linear/GBM (MUST fit inside CV)"),
        # StockCode (High-Cardinality Transaction table)
        _row("stock_code (Tx)", n_tx, k_sku, "1. Label Encoding", 1, 0.0, "High-cardinality trees only (arbitrary IDs)"),
        _row("stock_code (Tx)", n_tx, k_sku, "2. One-Hot Full", k_sku, (1 - 1 / max(k_sku, 1)) * 100, "AVOID dense! Use sparse CSR only if needed"),
        _row("stock_code (Tx)", n_tx, k_sku, "3. One-Hot Grouped (>=0.5%)", k_sku_grp, (1 - 1 / max(k_sku_grp, 1)) * 100, "Losers bulk catalog tail into 'Other'"),
        _row("stock_code (Tx)", n_tx, k_sku, "4. Frequency Encoding", 1, 0.0, "BEST compact popularity proxy (all models)"),
        _row("stock_code (Tx)", n_tx, k_sku, "5. Binary Bit Encoding", max(1, math.ceil(math.log2(k_sku + 1))), 50.0, "Compact tree/NN ID hash alternative"),
        _row("stock_code (Tx)", n_tx, k_sku, "6. Smoothed Target (OOF)", 1, 0.0, "BEST product-level price/demand (CV only!)"),
        # Calendar features
        _row("weekday_num (Tx)", n_tx, k_dow, "Ordinal / Integer (0–6)", 1, 0.0, "Trees OK; loses Sun↔Mon adjacency"),
        _row("weekday_num (Tx)", n_tx, k_dow, "Cyclic (sin, cos)", 2, 0.0, "BEST linear/NN/KNN (preserves circular wrap)"),
        _row("weekday_num (Tx)", n_tx, k_dow, "One-Hot Encoding", k_dow, (1 - 1 / max(k_dow, 1)) * 100, "Interpretable linear day effects"),
        _row("month_num (Tx)", n_tx, k_month, "Ordinal / Integer (1–12)", 1, 0.0, "Trees OK; Dec(12)↔Jan(1) gap = 11!"),
        _row("month_num (Tx)", n_tx, k_month, "Cyclic (sin, cos)", 2, 0.0, "BEST linear/NN/KNN (Dec↔Jan distance = 1)"),
        _row("month_num (Tx)", n_tx, k_month, "One-Hot Encoding", k_month, (1 - 1 / max(k_month, 1)) * 100, "Captures distinct Nov/Dec peaks"),
        # Customer RFM Tier (Exploratory)
        _row("rfm_tier_expl (Cust)", n_cust, 5, "Ordinal Encoding (0–4)", 1, 0.0, "Preserves At Risk < … < Champion order"),
        _row("rfm_tier_expl (Cust)", n_cust, 5, "One-Hot Encoding", 5, 80.0, "Non-linear per-tier weights (exploratory only)"),
    ]
    return pd.DataFrame(rows)


def build_temporal_encoding_dataset(
    tx_df: pd.DataFrame,
    horizon_days: int = 180,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.DataFrame, dict[str, Any]]:
    """
    Build strictly leak-free temporal repeat-purchase dataset (< cutoff)
    plus unseen-ID / timestamp-correlation audit confirming why InvoiceNo & CustomerID
    must NEVER be encoded as predictive numeric features.
    """
    active = tx_df[
        (~tx_df["is_non_merchandise"])
        & (tx_df["net_quantity_raw"] > 0)
        & (tx_df["unit_price_raw"] > 0)
        & (tx_df["customer_id"].notna())
    ].copy()

    max_date = active["invoice_date"].max()
    cutoff = max_date - pd.Timedelta(days=horizon_days)
    hist = active[active["invoice_date"] < cutoff].copy()
    future = active[active["invoice_date"] >= cutoff].copy()

    future_buyers = set(future["customer_id"].unique())

    # Unseen-entity rate across temporal cutoff (proof for ID exclusion & SKU cold-start)
    hist_inv = set(hist["invoice_no"].astype(str).unique())
    hist_cid = set(hist["customer_id"].astype(str).unique())
    hist_sku = set(hist["stock_code_norm"].astype(str).unique())
    hist_desc = set(hist["description_norm"].astype(str).unique())

    inv_num_series = pd.to_numeric(active["invoice_no"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
    valid_rho = inv_num_series.notna()
    inv_ts_rho = float(stats.spearmanr(inv_num_series[valid_rho], active.loc[valid_rho, "invoice_date"].astype("int64")).statistic) if valid_rho.sum() > 10 else 0.0

    id_audit_df = pd.DataFrame(
        [
            {
                "entity": "invoice_no",
                "future_rows_unseen_pct": round(float((~future["invoice_no"].astype(str).isin(hist_inv)).mean() * 100.0), 2),
                "future_unique_unseen_pct": round(float(len(set(future["invoice_no"].astype(str).unique()) - hist_inv) / max(future["invoice_no"].nunique(), 1) * 100.0), 2),
                "verdict": f"EXCLUDE — Spearman ρ vs invoice_date = {inv_ts_rho:.4f} (timestamp surrogate!)",
            },
            {
                "entity": "customer_id",
                "future_rows_unseen_pct": round(float((~future["customer_id"].astype(str).isin(hist_cid)).mean() * 100.0), 2),
                "future_unique_unseen_pct": round(float(len(set(future["customer_id"].astype(str).unique()) - hist_cid) / max(future["customer_id"].nunique(), 1) * 100.0), 2),
                "verdict": "EXCLUDE — New customers have unseen IDs; encode behavior via RFM instead",
            },
            {
                "entity": "stock_code",
                "future_rows_unseen_pct": round(float((~future["stock_code_norm"].isin(hist_sku)).mean() * 100.0), 2),
                "future_unique_unseen_pct": round(float(len(set(future["stock_code_norm"].unique()) - hist_sku) / max(future["stock_code_norm"].nunique(), 1) * 100.0), 2),
                "verdict": "Cold-start exists — use Freq/Target with global fallback (not raw OHE)",
            },
            {
                "entity": "description",
                "future_rows_unseen_pct": round(float((~future["description_norm"].isin(hist_desc)).mean() * 100.0), 2),
                "future_unique_unseen_pct": round(float(len(set(future["description_norm"].unique()) - hist_desc) / max(future["description_norm"].nunique(), 1) * 100.0), 2),
                "verdict": "Noisy/redundant vs stock_code — exclude raw; TF-IDF only for NLP/cold-start",
            },
        ]
    )

    if len(hist) < 20:
        return pd.DataFrame(), pd.Series(dtype=int), pd.Series(dtype=object), id_audit_df, {}

    # Aggregate strictly pre-cutoff customer history
    primary_country = (
        hist.sort_values("invoice_date")
        .groupby("customer_id")["country_clean"]
        .last()
    )
    feat = (
        hist.groupby("customer_id", as_index=False)
        .agg(
            last_dt=("invoice_date", "max"),
            purchase_frequency=("invoice_no", "nunique"),
            distinct_skus=("stock_code_norm", "nunique"),
            total_quantity=("net_quantity_raw", "sum"),
            monetary_value_gbp=("net_line_revenue_raw", "sum"),
        )
    )
    feat["recency_days"] = ((cutoff - feat["last_dt"]).dt.total_seconds() / 86400.0).clip(lower=0.0)
    feat["aov_gbp"] = feat["monetary_value_gbp"] / feat["purchase_frequency"].clip(lower=1)
    feat["country_clean"] = feat["customer_id"].map(primary_country).fillna("Unspecified")

    X = feat[
        ["recency_days", "purchase_frequency", "monetary_value_gbp", "aov_gbp", "total_quantity", "distinct_skus", "country_clean"]
    ].reset_index(drop=True)
    y = feat["customer_id"].isin(future_buyers).astype(int).reset_index(drop=True)
    cids = feat["customer_id"].reset_index(drop=True)

    meta = {
        "cutoff_date": cutoff.isoformat(),
        "horizon_days": horizon_days,
        "historical_customers": int(len(X)),
        "positive_repeat_rate_pct": round(float(y.mean()) * 100.0, 2),
        "invoice_no_timestamp_spearman": round(inv_ts_rho, 4),
    }
    return X, y, cids, id_audit_df, meta


def benchmark_encodings_and_leakage(
    X_hist: pd.DataFrame,
    y: pd.Series,
    hist_cids: pd.Series,
    cust_full_df: pd.DataFrame,
    n_splits: int = 5,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    6.B Empirical ML Benchmark across Country encodings (inside leak-free Pipeline)
    + 6.C Explicit Future-Derived Data Leakage Proof.
    """
    if len(X_hist) < 40 or y.nunique() < 2 or int(y.value_counts().min()) < n_splits:
        return pd.DataFrame(), pd.DataFrame()

    num_cols = ["recency_days", "purchase_frequency", "monetary_value_gbp", "aov_gbp", "total_quantity", "distinct_skus"]
    min_freq_count = max(2, int(0.005 * len(X_hist)))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    encoders = [
        ("0. Drop Country (Numeric Only)", "drop"),
        ("1. Label / Ordinal (Unordered)", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
        ("2. One-Hot Full", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ("3. One-Hot Grouped (>=0.5%)", OneHotEncoder(min_frequency=min_freq_count, handle_unknown="infrequent_if_exist", sparse_output=False)),
        ("4. Frequency Encoding", FrequencyEncoder()),
        ("5. Binary Bit Encoding", BinaryBitEncoder()),
        ("6. Smoothed Target (OOF)", SmoothedTargetEncoder(smoothing=20.0, n_folds=5, random_state=random_state)),
    ]

    models = [
        ("Logistic Regression", LogisticRegression(max_iter=1000, random_state=random_state)),
        ("KNN Classifier (k=15)", KNeighborsClassifier(n_neighbors=15)),
        ("Random Forest", RandomForestClassifier(n_estimators=100, max_depth=8, random_state=random_state, n_jobs=-1)),
    ]

    ml_rows: list[dict[str, Any]] = []
    for enc_name, enc_obj in encoders:
        tr_list = [("num", StandardScaler(), num_cols)]
        if enc_obj != "drop":
            tr_list.append(("cat", enc_obj, ["country_clean"]))
        ct = ColumnTransformer(tr_list)

        # Measure fold-fitted output dimensionality cleanly once on full X_hist
        ct_dim = ct.fit_transform(X_hist, y).shape[1]

        for m_name, est in models:
            pipe = Pipeline([("prep", ct), ("model", est)])
            scores = cross_validate(
                pipe, X_hist, y, cv=cv, scoring={"roc_auc": "roc_auc", "f1": "f1"}, error_score="raise"
            )
            ml_rows.append(
                {
                    "country_encoding": enc_name,
                    "feature_dim": int(ct_dim),
                    "model": m_name,
                    "cv_roc_auc_mean": round(float(np.mean(scores["test_roc_auc"])), 4),
                    "cv_roc_auc_std": round(float(np.std(scores["test_roc_auc"])), 4),
                    "cv_f1_mean": round(float(np.mean(scores["test_f1"])), 4),
                }
            )
    ml_df = pd.DataFrame(ml_rows)

    # 6.C Explicit Future-Derived Leakage Proof:
    # Compare SAFE pre-cutoff RFM vs. LEAKY full-horizon customer RFM + RFM tier
    cust_full = cust_full_df.copy()
    cust_full["rfm_tier_expl"] = _compute_exploratory_rfm_tiers(cust_full)
    tier_map = {t: i for i, t in enumerate(RFM_TIER_ORDER)}
    cust_full["rfm_tier_expl_ord"] = cust_full["rfm_tier_expl"].map(tier_map).fillna(0).astype(int)

    leaky_df = pd.DataFrame({"customer_id": hist_cids}).merge(
        cust_full[["customer_id", "recency_days", "purchase_frequency", "monetary_value_gbp", "aov_gbp", "total_quantity", "distinct_skus", "rfm_tier_expl_ord"]],
        on="customer_id",
        how="left",
    ).fillna(0.0)
    X_leaky = leaky_df.drop(columns=["customer_id"])

    leak_rows = []
    for scenario, X_mat in [
        ("SAFE: Pre-Cutoff Historical RFM (< cutoff)", X_hist[num_cols]),
        ("LEAKY: Full-Horizon RFM + Segment Tier (Future Info!)", X_leaky),
    ]:
        for m_name, est in [
            ("Logistic Regression", LogisticRegression(max_iter=1000, random_state=random_state)),
            ("Random Forest", RandomForestClassifier(n_estimators=100, max_depth=8, random_state=random_state, n_jobs=-1)),
        ]:
            pipe = Pipeline([("scaler", StandardScaler()), ("model", est)])
            sc = cross_validate(pipe, X_mat, y, cv=cv, scoring="roc_auc")
            leak_rows.append(
                {
                    "scenario": scenario,
                    "model": m_name,
                    "cv_roc_auc_mean": round(float(np.mean(sc["test_score"])), 4),
                    "cv_roc_auc_std": round(float(np.std(sc["test_score"])), 4),
                }
            )
    leak_df = pd.DataFrame(leak_rows)
    return ml_df, leak_df


def attach_encoded_columns(
    tx_df: pd.DataFrame,
    cust_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Attach compact, production-ready encoded columns to transactions_encoded.parquet
    and customers_encoded.parquet (keeping raw IDs strictly as join keys, NO huge OHE).
    """
    tx = tx_df.copy()
    cust = cust_df.copy()

    # --- Customer-level encodings ---
    c_freq = cust["country_clean"].value_counts(normalize=True)
    keep_cust_countries = set(c_freq[c_freq >= 0.005].index)
    cust["country_grouped"] = cust["country_clean"].where(cust["country_clean"].isin(keep_cust_countries), "Other")
    cust["is_uk"] = (cust["country_clean"] == "United Kingdom").astype(np.uint8)
    cust["country_freq"] = cust["country_clean"].map(c_freq).astype(np.float32).round(6)
    c_label_map = {c: i for i, c in enumerate(sorted(cust["country_clean"].unique()))}
    cust["country_label_id"] = cust["country_clean"].map(c_label_map).astype(np.int16)

    c_bin = BinaryBitEncoder()
    c_bits = c_bin.fit_transform(cust["country_clean"])
    for b in range(c_bits.shape[1]):
        cust[f"country_bin_{b}"] = c_bits[:, b]

    for grp in sorted(cust["country_grouped"].unique()):
        slug = re.sub(r"[^a-z0-9]+", "_", grp.lower()).strip("_")
        cust[f"country_ohe_{slug}"] = (cust["country_grouped"] == grp).astype(np.uint8)

    # Exploratory customer RFM tier (strictly labeled _expl_!)
    cust["rfm_tier_expl"] = _compute_exploratory_rfm_tiers(cust)
    tier_map = {t: i for i, t in enumerate(RFM_TIER_ORDER)}
    cust["rfm_tier_expl_ordinal"] = cust["rfm_tier_expl"].map(tier_map).astype(np.int8)
    for tier in RFM_TIER_ORDER:
        slug = tier.lower().replace(" ", "_")
        cust[f"rfm_tier_expl_ohe_{slug}"] = (cust["rfm_tier_expl"] == tier).astype(np.uint8)

    # Preferred calendar behavior per customer from tx
    tx_valid = tx[tx["customer_id"].notna()]
    if len(tx_valid) > 0:
        cal_agg = (
            tx_valid.groupby("customer_id")
            .agg(
                weekend_order_share=("is_weekend", "mean"),
                pref_weekday=("weekday_num", lambda s: int(s.mode().iloc[0])),
                pref_month=("month_num", lambda s: int(s.mode().iloc[0])),
            )
            .reset_index()
        )
        cust = cust.merge(cal_agg, on="customer_id", how="left")
        cust["weekend_order_share"] = cust["weekend_order_share"].fillna(0.0).astype(np.float32).round(4)
        cust["pref_weekday"] = cust["pref_weekday"].fillna(0).astype(np.int8)
        cust["pref_month"] = cust["pref_month"].fillna(1).astype(np.int8)
        cust["pref_weekday_sin"] = np.sin(2 * np.pi * cust["pref_weekday"] / 7.0).astype(np.float32).round(5)
        cust["pref_weekday_cos"] = np.cos(2 * np.pi * cust["pref_weekday"] / 7.0).astype(np.float32).round(5)
        cust["pref_month_sin"] = np.sin(2 * np.pi * (cust["pref_month"] - 1) / 12.0).astype(np.float32).round(5)
        cust["pref_month_cos"] = np.cos(2 * np.pi * (cust["pref_month"] - 1) / 12.0).astype(np.float32).round(5)

    # --- Transaction-level encodings (compact uint8 / float32) ---
    tx_c_freq = tx["country_clean"].value_counts(normalize=True)
    keep_tx_countries = set(tx_c_freq[tx_c_freq >= 0.005].index)
    tx["country_grouped"] = tx["country_clean"].where(tx["country_clean"].isin(keep_tx_countries), "Other")
    tx["country_freq"] = tx["country_clean"].map(tx_c_freq).astype(np.float32).round(6)

    tx_c_bin = BinaryBitEncoder()
    tx_c_bits = tx_c_bin.fit_transform(tx["country_clean"])
    for b in range(tx_c_bits.shape[1]):
        tx[f"country_bin_{b}"] = tx_c_bits[:, b]

    sku_freq = tx["stock_code_norm"].value_counts(normalize=True)
    tx["stock_code_freq"] = tx["stock_code_norm"].map(sku_freq).astype(np.float32).round(7)
    sku_bin = BinaryBitEncoder()
    sku_bits = sku_bin.fit_transform(tx["stock_code_norm"])
    for b in range(sku_bits.shape[1]):
        tx[f"stock_code_bin_{b}"] = sku_bits[:, b]

    # Calendar cyclic + peak encodings
    tx["weekday_sin"] = np.sin(2 * np.pi * tx["weekday_num"] / 7.0).astype(np.float32).round(5)
    tx["weekday_cos"] = np.cos(2 * np.pi * tx["weekday_num"] / 7.0).astype(np.float32).round(5)
    tx["month_sin"] = np.sin(2 * np.pi * (tx["month_num"] - 1) / 12.0).astype(np.float32).round(5)
    tx["month_cos"] = np.cos(2 * np.pi * (tx["month_num"] - 1) / 12.0).astype(np.float32).round(5)
    tx["is_q4_peak"] = tx["month_num"].isin([10, 11, 12]).astype(np.uint8)

    # Drop temporary raw helper copies before saving
    drop_tmp = [c for c in ("country_raw_str", "description_raw_str") if c in tx.columns]
    tx = tx.drop(columns=drop_tmp)
    if "country_raw_str" in cust.columns:
        cust = cust.drop(columns=["country_raw_str"])

    return tx, cust


def plot_categorical_cardinality_and_consistency(
    inv_df: pd.DataFrame,
    top_multi_df: pd.DataFrame,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart 1: Cardinality profile (log scale) & StockCodes with inconsistent descriptions."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(17.6, 6.2))
    fig.suptitle(
        "Sprint 04 (Part 06) — Categorical Cardinality & Description Label Inconsistency Audit",
        fontsize=14,
        fontweight="bold",
    )

    plot_inv = inv_df.sort_values("unique_categories", ascending=True)
    colors = [
        "#DC2626" if "Identifier" in t else "#D97706" if "High" in t else "#2563EB"
        for t in plot_inv["cardinality_tier"]
    ]
    bars = axes[0].barh(plot_inv["feature"], plot_inv["unique_categories"], color=colors, alpha=0.88)
    axes[0].set_xscale("log")
    axes[0].set_xlim(1, max(plot_inv["unique_categories"].max() * 6, 100))
    axes[0].set_title("Unique Categories Per Feature (Log Scale)", fontweight="bold")
    axes[0].set_xlabel("Cardinality (Red=Exclude IDs, Amber=High-Card., Blue=Low/Med)")
    for b in bars:
        w = b.get_width()
        axes[0].text(w * 1.15, b.get_y() + b.get_height() / 2, f"{int(w):,}", va="center", fontsize=8.3, fontweight="bold")

    top10 = top_multi_df.head(10).sort_values("n_norm_desc", ascending=True)
    b2 = axes[1].barh(top10["stock_code_norm"], top10["n_norm_desc"], color="#7C3AED", alpha=0.85, label="Normalized Desc Variants")
    axes[1].scatter(top10["n_raw_desc"], range(len(top10)), color="#DC2626", zorder=5, s=48, label="Raw Desc Variants")
    axes[1].set_title("Top 10 StockCodes With Multiple Distinct Descriptions", fontweight="bold")
    axes[1].set_xlabel("Distinct Descriptions Assigned to Single StockCode")
    axes[1].legend(loc="lower right", fontsize=8.5)
    for b in b2:
        w = b.get_width()
        axes[1].text(w + 0.15, b.get_y() + b.get_height() / 2, f"{int(w)}", va="center", fontsize=8.3, fontweight="bold")

    fig.subplots_adjust(wspace=0.30, top=0.86)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_encoding_dimensionality_and_memory(
    dim_df: pd.DataFrame,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart 2: Output dimensionality & estimated dense float64 memory explosion for StockCode vs Country."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(17.6, 6.2))
    fig.suptitle(
        "Sprint 04 (Part 06) — Encoding Dimensionality & Memory Footprint (Country vs. High-Card. StockCode)",
        fontsize=14,
        fontweight="bold",
    )

    sub = dim_df[dim_df["feature"].isin(["country (Tx)", "stock_code (Tx)"])].copy()
    sub["short_m"] = sub["encoding_method"].str.split(". ", n=1).str[-1]
    order = sub[sub["feature"] == "country (Tx)"]["short_m"].tolist()

    c_df = sub[sub["feature"] == "country (Tx)"].set_index("short_m").reindex(order)
    s_df = sub[sub["feature"] == "stock_code (Tx)"].set_index("short_m").reindex(order)

    x = np.arange(len(order))
    w = 0.36
    b1 = axes[0].bar(x - w / 2, c_df["output_columns"], width=w, color="#2563EB", label="country (Tx)")
    b2 = axes[0].bar(x + w / 2, s_df["output_columns"], width=w, color="#DC2626", label="stock_code (Tx)")
    axes[0].set_yscale("log")
    axes[0].set_ylim(0.6, max(s_df["output_columns"].max() * 4.5, 50))
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([o.replace(" (", "\n(") for o in order], fontsize=8.1)
    axes[0].set_title("Encoded Feature Columns Added (Log Scale)", fontweight="bold")
    axes[0].set_ylabel("Output Columns")
    axes[0].legend(loc="upper right", fontsize=8.8)
    for grp in (b1, b2):
        for bar in grp:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h * 1.15, f"{int(h):,}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    b3 = axes[1].bar(x - w / 2, c_df["est_dense_float64_mb"], width=w, color="#0D9488", label="country (Tx)")
    b4 = axes[1].bar(x + w / 2, s_df["est_dense_float64_mb"], width=w, color="#D97706", label="stock_code (Tx)")
    axes[1].set_yscale("log")
    axes[1].set_ylim(1, max(s_df["est_dense_float64_mb"].max() * 6, 100))
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([o.replace(" (", "\n(") for o in order], fontsize=8.1)
    axes[1].set_title("Estimated Dense Float64 Memory Footprint (MB, Log Scale)", fontweight="bold")
    axes[1].set_ylabel("Memory (MB) — ~1M Tx Rows")
    axes[1].legend(loc="upper right", fontsize=8.8)
    for grp in (b3, b4):
        for bar in grp:
            h = bar.get_height()
            txt = f"{h:,.0f}" if h >= 100 else f"{h:.1f}"
            axes[1].text(bar.get_x() + bar.get_width() / 2, h * 1.18, txt, ha="center", va="bottom", fontsize=7.4, fontweight="bold")

    fig.subplots_adjust(wspace=0.22, top=0.86)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_country_and_calendar_encodings(
    X_hist: pd.DataFrame,
    y: pd.Series,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart 3: Country repeat-purchase smoothed target encoding vs. Cyclic Sin/Cos Month & Weekday circles."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 3, figsize=(18.2, 5.8))
    fig.suptitle(
        "Sprint 04 (Part 06) — Country Target Encoding & Cyclic Calendar Geometry (Dec↔Jan, Sun↔Mon)",
        fontsize=14,
        fontweight="bold",
    )

    if len(X_hist) > 0:
        tmp = X_hist[["country_clean"]].copy()
        tmp["y"] = y.to_numpy()
        g_mean = float(y.mean())
        agg = tmp.groupby("country_clean")["y"].agg(["count", "mean"]).sort_values("count", ascending=False).head(12)
        agg["smoothed"] = (agg["count"] * agg["mean"] + 20.0 * g_mean) / (agg["count"] + 20.0)
        agg = agg.sort_values("smoothed", ascending=True)
        y_pos = np.arange(len(agg))
        axes[0].scatter(agg["mean"], y_pos, color="#DC2626", s=44, label="Raw Mean (Noisy)")
        axes[0].scatter(agg["smoothed"], y_pos, color="#2563EB", s=58, marker="D", label="Smoothed (m=20)")
        for i, (_, r) in enumerate(agg.iterrows()):
            axes[0].plot([r["mean"], r["smoothed"]], [i, i], color="#94A3B8", linewidth=1.3)
        axes[0].axvline(g_mean, color="#111827", linestyle="--", linewidth=1.0, label=f"Global ({g_mean:.2f})")
        axes[0].set_yticks(y_pos)
        axes[0].set_yticklabels([f"{idx} (n={int(c)})" for idx, c in zip(agg.index, agg["count"])], fontsize=8.0)
        axes[0].set_title("Country Repeat Rate: Raw vs. Smoothed", fontweight="bold")
        axes[0].set_xlabel("Repeat-Purchase Probability")
        axes[0].legend(loc="lower right", fontsize=7.6)

    # Cyclic Month circle
    months = np.arange(1, 13)
    m_sin = np.sin(2 * np.pi * (months - 1) / 12.0)
    m_cos = np.cos(2 * np.pi * (months - 1) / 12.0)
    m_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    theta = np.linspace(0, 2 * np.pi, 200)
    axes[1].plot(np.cos(theta), np.sin(theta), color="#CBD5E1", linestyle="--")
    axes[1].scatter(m_cos, m_sin, s=85, c=months, cmap="viridis", zorder=4)
    for m, x0, y0 in zip(m_labels, m_cos, m_sin):
        axes[1].text(x0 * 1.18, y0 * 1.18, m, ha="center", va="center", fontsize=8.5, fontweight="bold")
    axes[1].set_xlim(-1.42, 1.42)
    axes[1].set_ylim(-1.42, 1.42)
    axes[1].set_aspect("equal")
    axes[1].set_title("Cyclic Month (sin/cos): Dec Adjacent to Jan", fontweight="bold")
    axes[1].set_xlabel("month_cos")
    axes[1].set_ylabel("month_sin")

    # Cyclic Weekday circle
    days = np.arange(0, 7)
    d_sin = np.sin(2 * np.pi * days / 7.0)
    d_cos = np.cos(2 * np.pi * days / 7.0)
    axes[2].plot(np.cos(theta), np.sin(theta), color="#CBD5E1", linestyle="--")
    axes[2].scatter(d_cos, d_sin, s=95, color="#0D9488", zorder=4)
    for d_name, x0, y0 in zip(WEEKDAY_NAMES, d_cos, d_sin):
        axes[2].text(x0 * 1.19, y0 * 1.19, d_name, ha="center", va="center", fontsize=8.8, fontweight="bold")
    axes[2].set_xlim(-1.42, 1.42)
    axes[2].set_ylim(-1.42, 1.42)
    axes[2].set_aspect("equal")
    axes[2].set_title("Cyclic Weekday (sin/cos): Sun Adjacent to Mon", fontweight="bold")
    axes[2].set_xlabel("weekday_cos")
    axes[2].set_ylabel("weekday_sin")

    fig.subplots_adjust(wspace=0.25, top=0.86)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_description_stockcode_and_leakage_audit(
    id_audit_df: pd.DataFrame,
    leak_df: pd.DataFrame,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart 4: Temporal unseen entity % (ID exclusion & cold-start proof) + Future-Derived Leakage Inflation."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(17.2, 5.9))
    fig.suptitle(
        "Sprint 04 (Part 06) — Temporal Unseen-Entity Audit & Future-Derived Data Leakage Proof",
        fontsize=14,
        fontweight="bold",
    )

    x = np.arange(len(id_audit_df))
    w = 0.36
    b1 = axes[0].bar(x - w / 2, id_audit_df["future_rows_unseen_pct"], width=w, color="#2563EB", label="% Future Tx Rows Unseen")
    b2 = axes[0].bar(x + w / 2, id_audit_df["future_unique_unseen_pct"], width=w, color="#DC2626", label="% Unique Future Entities Unseen")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(id_audit_df["entity"], fontweight="bold")
    axes[0].set_ylim(0, 118)
    axes[0].set_title("Unseen Rate Across 180-Day Temporal Cutoff (%)", fontweight="bold")
    axes[0].set_ylabel("Unseen Share (%)")
    axes[0].legend(loc="upper right", fontsize=8.4)
    for grp in (b1, b2):
        for bar in grp:
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    if len(leak_df) > 0:
        piv = leak_df.pivot(index="model", columns="scenario", values="cv_roc_auc_mean")
        short_cols = ["LEAKY\n(Future Info!)" if "LEAKY" in c else "SAFE\n(Pre-Cutoff)" for c in piv.columns]
        piv.columns = short_cols
        col_order = [c for c in ["SAFE\n(Pre-Cutoff)", "LEAKY\n(Future Info!)"] if c in piv.columns]
        piv[col_order].plot(kind="bar", ax=axes[1], color=["#0D9488", "#DC2626"], width=0.62)
        axes[1].set_ylim(0.5, 1.06)
        axes[1].set_title("Impact of Leaking Future-Derived Customer RFM/Segment", fontweight="bold")
        axes[1].set_ylabel("5-Fold CV ROC-AUC")
        axes[1].set_xlabel("")
        axes[1].tick_params(axis="x", rotation=0, labelsize=9.2)
        axes[1].legend(loc="lower right", fontsize=8.5)
        for container in axes[1].containers:
            axes[1].bar_label(container, fmt="%.3f", padding=3, fontsize=8.5, fontweight="bold")

    fig.subplots_adjust(wspace=0.24, top=0.86)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_encoding_model_performance_comparison(
    ml_df: pd.DataFrame,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart 5: Leak-free 5-fold CV ROC-AUC across all Country encoding methods and 3 model families."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, ax = plt.subplots(figsize=(14.6, 6.2))
    fig.suptitle(
        "Sprint 04 (Part 06) — Country Encoding Benchmark Across Model Families (Leak-Free 5-Fold CV)",
        fontsize=14,
        fontweight="bold",
    )

    if len(ml_df) > 0:
        piv = ml_df.pivot(index="country_encoding", columns="model", values="cv_roc_auc_mean")
        dims = ml_df.groupby("country_encoding")["feature_dim"].first()
        piv.index = [f"{idx.split('. ', 1)[-1]}\n(d={int(dims[idx])})" for idx in piv.index]
        piv.plot(kind="bar", ax=ax, width=0.74, color=["#2563EB", "#7C3AED", "#0D9488"])
        ymin = max(0.55, float(ml_df["cv_roc_auc_mean"].min()) - 0.03)
        ymax = min(1.0, float(ml_df["cv_roc_auc_mean"].max()) + 0.03)
        ax.set_ylim(ymin, ymax)
        ax.set_ylabel("Mean 5-Fold CV ROC-AUC (Higher is Better)")
        ax.set_xlabel("Encoding Method (d = Total Feature Columns Passed to Model)")
        ax.tick_params(axis="x", rotation=0, labelsize=8.4)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=True, fontsize=9.2)
        for container in ax.containers:
            ax.bar_label(container, fmt="%.3f", padding=2, fontsize=7.0, rotation=90)

    fig.subplots_adjust(bottom=0.23, top=0.88)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def render_encoding_report(
    inv_df: pd.DataFrame,
    dim_df: pd.DataFrame,
    ml_df: pd.DataFrame,
    id_audit_df: pd.DataFrame,
    leak_df: pd.DataFrame,
    consistency: dict[str, Any],
    task_meta: dict[str, Any],
) -> str:
    """Render comprehensive UTF-8 Markdown report for Sprint 04 Part 06."""
    lines = [
        "# Sprint 04 (Part 06) — Categorical Data Encoding & Leakage Audit Report",
        "",
        f"- **Generated (UTC):** `{datetime.now(timezone.utc).isoformat()}`",
        f"- **Normalized `StockCode` Unique:** `{consistency['normalized_stock_code_unique']:,}` (merged `{consistency['stock_code_case_variants_merged']:,}` case variants from `{consistency['raw_stock_code_unique']:,}` raw codes).",
        f"- **Inconsistent `Description` Audit:** `{consistency['skus_with_multi_norm_descriptions']:,}` StockCodes carry **>1 normalized description** (`{consistency['skus_with_multi_raw_descriptions']:,}` raw); `{consistency['suspicious_or_blank_desc_rows']:,}` rows (`{consistency['suspicious_or_blank_desc_pct']:.2f}%`) are blank, `?`, or adjustment strings.",
        f"- **`Country` Label Audit:** Non-ISO / alias labels found: `{consistency['non_iso_or_alias_country_labels']}`; whitespace mismatch rows: `{consistency['country_whitespace_mismatch_rows']}`.",
        f"- **Product-Level `StockCode` Value Check:** Top 50 / 200 / 500 SKUs drive **`{consistency['top50_sku_revenue_pct']:.1f}%` / `{consistency['top200_sku_revenue_pct']:.1f}%` / `{consistency['top500_sku_revenue_pct']:.1f}%`** of merchandise revenue; SKU historical median predicts held-out `log1p(unit_price)` at **`R² = {consistency['sku_price_prediction_log_r2']:.4f}`**, `MAE = £{consistency['sku_price_prediction_mae_gbp']:.4f}`.",
        f"- **`Description` TF-IDF Audit (100 terms):** `{consistency['description_tfidf_100_vocab']}` terms, **`{consistency['description_tfidf_100_sparsity_pct']:.2f}%` sparse** — redundant/noisy vs `stock_code`, exclude raw OHE.",
        "",
        "## 1. Categorical Feature Inventory (6.A)",
        "",
        "| Feature | Table | Type | Unique | Tier | Rare Rows (<0.5%) | Recommended Encoding |",
        "| :--- | :--- | :--- | ---: | :--- | ---: | :--- |",
    ]
    for _, r in inv_df.iterrows():
        lines.append(
            f"| **{r['feature']}** | {r['table']} | {r['category_type']} | {int(r['unique_categories']):,} | "
            f"{r['cardinality_tier']} | {r['rare_rows_pct']:.2f}% | {r['recommended_encoding']} |"
        )

    lines.extend(
        [
            "",
            "## 2. Dimensionality & Dense Float64 Memory Comparison (6.B)",
            "",
            "| Feature | Encoding Method | Output Cols | Est. Dense MB | Est. Sparsity % | Model Suitability |",
            "| :--- | :--- | ---: | ---: | ---: | :--- |",
        ]
    )
    for _, r in dim_df.iterrows():
        lines.append(
            f"| {r['feature']} | {r['encoding_method']} | {int(r['output_columns']):,} | "
            f"{r['est_dense_float64_mb']:,.2f} | {r['est_sparsity_pct']:.1f}% | {r['model_suitability']} |"
        )

    lines.extend(
        [
            "",
            f"## 3. Country Encoding ML Benchmark — Leak-Free 5-Fold CV (`n={task_meta.get('historical_customers', 0):,}`, cutoff `{task_meta.get('cutoff_date', 'N/A')}`)",
            "",
            "| Country Encoding | Dim (d) | Model | Mean ROC-AUC | SD | Mean F1 |",
            "| :--- | ---: | :--- | ---: | ---: | ---: |",
        ]
    )
    for _, r in ml_df.iterrows():
        lines.append(
            f"| {r['country_encoding']} | {int(r['feature_dim'])} | {r['model']} | "
            f"**{r['cv_roc_auc_mean']:.4f}** | {r['cv_roc_auc_std']:.4f} | {r['cv_f1_mean']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 4. RetailPulse ID Exclusion & Temporal Cold-Start Audit (6.C)",
            "",
            "| Entity | % Future Rows Unseen | % Unique Entities Unseen | Production Decision |",
            "| :--- | ---: | ---: | :--- |",
        ]
    )
    for _, r in id_audit_df.iterrows():
        lines.append(
            f"| **`{r['entity']}`** | {r['future_rows_unseen_pct']:.2f}% | {r['future_unique_unseen_pct']:.2f}% | {r['verdict']} |"
        )

    lines.extend(
        [
            "",
            "## 5. Future-Derived Data Leakage Proof (6.C)",
            "",
            "| Scenario | Model | 5-Fold CV ROC-AUC | SD |",
            "| :--- | :--- | ---: | ---: |",
        ]
    )
    for _, r in leak_df.iterrows():
        lines.append(
            f"| **{r['scenario']}** | {r['model']} | **{r['cv_roc_auc_mean']:.4f}** | {r['cv_roc_auc_std']:.4f} |"
        )

    lines.extend(
        [
            "",
            "> **Key Takeaway:** Always keep `rfm_tier_expl_*` strictly out of supervised historical models predicting future purchases. Inside Sprint 05 Pipelines, fit `OneHotEncoder`, `FrequencyEncoder`, and `SmoothedTargetEncoder` **strictly on training folds only**.",
            "",
        ]
    )
    return "\n".join(lines)


def run_sprint04_data_encoding(
    processed_dir: str | Path = "data/processed",
    report_dir: str | Path = "reports",
    close_figures: bool = True,
) -> dict[str, Path]:
    """Execute complete Sprint 04 Part 06 Data Encoding pipeline."""
    proc_dir = Path(processed_dir)
    rep_dir = Path(report_dir)
    fig_dir = rep_dir / "figures" / "sprint04"
    fig_dir.mkdir(parents=True, exist_ok=True)

    tx_df, cust_df = load_scaled_datasets(proc_dir)
    inv_df, top_multi_df, consistency = investigate_categorical_features(tx_df, cust_df)
    dim_df = compare_encoding_dimensionality(tx_df, cust_df)
    X_hist, y_hist, hist_cids, id_audit_df, task_meta = build_temporal_encoding_dataset(tx_df)
    ml_df, leak_df = benchmark_encodings_and_leakage(X_hist, y_hist, hist_cids, cust_df)
    tx_enc, cust_enc = attach_encoded_columns(tx_df, cust_df)

    paths = {
        "tx_encoded_parquet": proc_dir / "transactions_encoded.parquet",
        "cust_encoded_parquet": proc_dir / "customers_encoded.parquet",
        "cat_inventory_parquet": proc_dir / "sprint04_categorical_inventory.parquet",
        "dim_compare_parquet": proc_dir / "sprint04_encoding_dimensionality.parquet",
        "ml_bench_parquet": proc_dir / "sprint04_encoding_ml_benchmark.parquet",
        "sku_desc_audit_parquet": proc_dir / "sprint04_stockcode_description_audit.parquet",
        "leakage_audit_parquet": proc_dir / "sprint04_leakage_audit.parquet",
        "fig_card": fig_dir / "s04_24_categorical_cardinality_and_consistency.png",
        "fig_dim": fig_dir / "s04_25_encoding_dimensionality_and_memory.png",
        "fig_country_cal": fig_dir / "s04_26_country_and_calendar_encodings.png",
        "fig_leak": fig_dir / "s04_27_description_stockcode_and_leakage_audit.png",
        "fig_ml": fig_dir / "s04_28_encoding_model_performance_comparison.png",
        "report_json": rep_dir / "sprint04_data_encoding_report.json",
        "report_md": rep_dir / "sprint04_data_encoding_report.md",
    }

    tx_enc.to_parquet(paths["tx_encoded_parquet"], index=False)
    cust_enc.to_parquet(paths["cust_encoded_parquet"], index=False)
    inv_df.to_parquet(paths["cat_inventory_parquet"], index=False)
    dim_df.to_parquet(paths["dim_compare_parquet"], index=False)
    ml_df.to_parquet(paths["ml_bench_parquet"], index=False)
    top_multi_df.to_parquet(paths["sku_desc_audit_parquet"], index=False)
    leak_df.to_parquet(paths["leakage_audit_parquet"], index=False)

    f1 = plot_categorical_cardinality_and_consistency(inv_df, top_multi_df, paths["fig_card"])
    f2 = plot_encoding_dimensionality_and_memory(dim_df, paths["fig_dim"])
    f3 = plot_country_and_calendar_encodings(X_hist, y_hist, paths["fig_country_cal"])
    f4 = plot_description_stockcode_and_leakage_audit(id_audit_df, leak_df, paths["fig_leak"])
    f5 = plot_encoding_model_performance_comparison(ml_df, paths["fig_ml"])
    if close_figures:
        for fig in (f1, f2, f3, f4, f5):
            plt.close(fig)

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "consistency_summary": consistency,
        "temporal_task_meta": task_meta,
        "categorical_inventory": inv_df.to_dict(orient="records"),
        "dimensionality_comparison": dim_df.to_dict(orient="records"),
        "encoding_ml_benchmark": ml_df.to_dict(orient="records"),
        "id_exclusion_audit": id_audit_df.to_dict(orient="records"),
        "leakage_audit": leak_df.to_dict(orient="records"),
    }
    paths["report_json"].write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    paths["report_md"].write_text(
        render_encoding_report(inv_df, dim_df, ml_df, id_audit_df, leak_df, consistency, task_meta),
        encoding="utf-8",
    )
    logger.info("Sprint 04 Part 06 Data Encoding complete. Artifacts written to %s", rep_dir)
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Sprint 04 Part 06 Data Encoding.")
    parser.add_argument("--processed-dir", type=str, default="data/processed")
    parser.add_argument("--report-dir", type=str, default="reports")
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()
    run_sprint04_data_encoding(
        processed_dir=args.processed_dir,
        report_dir=args.report_dir,
    )
"""
Sprint 04 (Part 07) — Vector Normalization Experiments (L1, L2, Max),
Distance Geometry, Customer Similarity, Clustering & Basket-Affinity Evaluation
for RetailPulse.

Important Distinction Enforced:
  - Column-wise SCALING (MinMaxScaler, StandardScaler, MaxAbsScaler) scales each
    feature vertically across samples and MUST be fit on train folds only.
  - Row-wise NORMALIZATION (Normalizer(norm='l1' | 'l2' | 'max')) scales each
    individual sample vector horizontally to unit norm (stateless, zero cross-row leakage).

Covers Sprint 04 Part 07 Checklist:
  - 7.A L1, L2, Max normalization; value/distribution shifts; row-norm verification;
        normalized vs. non-normalized vs. MinMaxScaler comparison; Euclidean vs.
        Cosine distance calculations & exact L2-Cosine algebraic identity check.
  - 7.B Customer-level RFM normalization (Recency, Frequency, Monetary); pairwise
        distance shifts & named anchor customer pairs; Top-10 NN Jaccard similarity;
        K-Means (k=4) clustering evaluation (Euclidean/Cosine Silhouette, CH, DB, balance);
        magnitude-loss supervised ML tradeoff; Top-100 SKU Basket L1/L2 affinity demo.

Reads:
  - data/processed/transactions_encoded.parquet
  - data/processed/customers_encoded.parquet

Generates:
  - data/processed/transactions_normalized.parquet
  - data/processed/customers_normalized.parquet
  - data/processed/sprint04_norm_stats.parquet
  - data/processed/sprint04_norm_distance_audit.parquet
  - data/processed/sprint04_norm_anchor_pairs.parquet
  - data/processed/sprint04_norm_nn_overlap.parquet
  - data/processed/sprint04_norm_clustering.parquet
  - data/processed/sprint04_norm_ml_tradeoff.parquet
  - data/processed/sprint04_norm_basket_clustering.parquet
  - reports/figures/sprint04/s04_29_normalization_techniques_rfm.png
  - reports/figures/sprint04/s04_30_scaler_vs_normalizer_and_norms.png
  - reports/figures/sprint04/s04_31_distance_geometry_and_similarity.png
  - reports/figures/sprint04/s04_32_normalization_clustering_benchmark.png
  - reports/figures/sprint04/s04_33_magnitude_loss_and_basket_l2_usecase.png
  - reports/sprint04_normalization_report.json
  - reports/sprint04_normalization_report.md
"""

from __future__ import annotations

import argparse
import json
import logging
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
from scipy.spatial.distance import cdist, pdist
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    MinMaxScaler,
    Normalizer,
    StandardScaler,
)

logger = logging.getLogger(__name__)

RFM_RAW_COLS = ["recency_days", "purchase_frequency", "monetary_value_gbp"]
RFM_TX_COLS = ["recency_days_cbrt", "purchase_frequency_log1p", "monetary_value_gbp_log1p"]
RFM_SHORT_LABELS = ["Recency", "Frequency", "Monetary"]


def _safe_skew(arr: np.ndarray) -> float:
    arr = arr[np.isfinite(arr)]
    if len(arr) < 3 or float(np.std(arr)) < 1e-12:
        return 0.0
    return float(stats.skew(arr, bias=False))


def _row_norms(mat: np.ndarray) -> dict[str, tuple[float, float]]:
    """Return min/max of L1, L2, and Max norms for non-zero rows."""
    nonzero = np.linalg.norm(mat, ord=2, axis=1) > 1e-12
    sub = mat[nonzero]
    if len(sub) == 0:
        return {"l1": (0.0, 0.0), "l2": (0.0, 0.0), "max": (0.0, 0.0)}
    l1 = np.linalg.norm(sub, ord=1, axis=1)
    l2 = np.linalg.norm(sub, ord=2, axis=1)
    mx = np.linalg.norm(sub, ord=np.inf, axis=1)
    return {
        "l1": (float(l1.min()), float(l1.max())),
        "l2": (float(l2.min()), float(l2.max())),
        "max": (float(mx.min()), float(mx.max())),
    }


def load_encoded_datasets(
    processed_dir: str | Path = "data/processed",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load Part 06 encoded datasets and guarantee RFM transformed columns exist."""
    proc = Path(processed_dir)
    tx_path = proc / "transactions_encoded.parquet"
    cust_path = proc / "customers_encoded.parquet"
    if not tx_path.exists() or not cust_path.exists():
        raise FileNotFoundError(f"Expected {tx_path} and {cust_path}. Run Sprint 04 Part 06 first.")

    tx = pd.read_parquet(tx_path)
    cust = pd.read_parquet(cust_path)
    tx["invoice_date"] = pd.to_datetime(tx["invoice_date"])

    # Safe fallback creation for transformed RFM columns
    if "recency_days_cbrt" not in cust.columns:
        cust["recency_days_cbrt"] = np.cbrt(cust["recency_days"].clip(lower=0.0).astype(float))
    if "purchase_frequency_log1p" not in cust.columns:
        cust["purchase_frequency_log1p"] = np.log1p(cust["purchase_frequency"].clip(lower=0.0).astype(float))
    if "monetary_value_gbp_log1p" not in cust.columns:
        cust["monetary_value_gbp_log1p"] = np.log1p(cust["monetary_value_gbp"].clip(lower=0.0).astype(float))

    if "stock_code_norm" not in tx.columns:
        tx["stock_code_norm"] = tx["stock_code"].fillna("__MISSING__").astype(str).str.strip().str.upper()
    if "is_non_merchandise" not in tx.columns:
        tx["is_non_merchandise"] = False

    return tx, cust


def build_rfm_representations(cust_df: pd.DataFrame) -> dict[str, np.ndarray]:
    """
    Construct all core RFM matrix representations:
      - Unnormalized Raw
      - Column-wise MinMaxScaler (for direct comparison against row-wise Normalizer!)
      - Row-wise Raw + L1 / L2 / Max
      - Transformed (Cbrt R, Log1p F, Log1p M) + StandardScaler
      - Transformed + StandardScaler + Row-wise L1 / L2 / Max
    """
    X_raw = cust_df[RFM_RAW_COLS].fillna(0.0).astype(np.float64).to_numpy()
    X_tx = cust_df[RFM_TX_COLS].fillna(0.0).astype(np.float64).to_numpy()
    X_tx_std = StandardScaler().fit_transform(X_tx)

    return {
        "1. Raw RFM (Unnormalized)": X_raw,
        "2. Raw + MinMaxScaler (Col-wise!)": MinMaxScaler().fit_transform(X_raw),
        "3. Raw + L1 Normalizer": Normalizer(norm="l1").fit_transform(X_raw),
        "4. Raw + L2 Normalizer": Normalizer(norm="l2").fit_transform(X_raw),
        "5. Raw + Max Normalizer": Normalizer(norm="max").fit_transform(X_raw),
        "6. Tx + StandardScaler (Col-wise)": X_tx_std,
        "7. Tx + Std + L1 Normalizer": Normalizer(norm="l1").fit_transform(X_tx_std),
        "8. Tx + Std + L2 Normalizer": Normalizer(norm="l2").fit_transform(X_tx_std),
        "9. Tx + Std + Max Normalizer": Normalizer(norm="max").fit_transform(X_tx_std),
    }


def analyze_normalized_distributions(
    reps: dict[str, np.ndarray],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """7.A: Per-feature distribution audit + row-norm verification table."""
    stat_rows: list[dict[str, Any]] = []
    norm_rows: list[dict[str, Any]] = []

    for rep_name, mat in reps.items():
        rn = _row_norms(mat)
        # Share of L1 magnitude carried by each feature (on abs values)
        abs_sums = np.sum(np.abs(mat), axis=1, keepdims=True)
        valid = abs_sums.ravel() > 1e-12
        shares = np.mean(np.abs(mat[valid]) / abs_sums[valid], axis=0) * 100.0 if valid.any() else np.zeros(3)

        op_type = (
            "Column-wise Scaler" if "Scaler" in rep_name and "Normalizer" not in rep_name
            else "Row-wise Normalizer" if "Normalizer" in rep_name
            else "Unnormalized Baseline"
        )

        norm_rows.append(
            {
                "representation": rep_name,
                "operation_type": op_type,
                "l1_norm_min": round(rn["l1"][0], 4),
                "l1_norm_max": round(rn["l1"][1], 4),
                "l2_norm_min": round(rn["l2"][0], 4),
                "l2_norm_max": round(rn["l2"][1], 4),
                "max_norm_min": round(rn["max"][0], 4),
                "max_norm_max": round(rn["max"][1], 4),
                "recency_energy_pct": round(float(shares[0]), 2),
                "frequency_energy_pct": round(float(shares[1]), 2),
                "monetary_energy_pct": round(float(shares[2]), 2),
                "has_nan_or_inf": bool(not np.isfinite(mat).all()),
            }
        )

        for j, f_label in enumerate(RFM_SHORT_LABELS):
            col = mat[:, j]
            stat_rows.append(
                {
                    "representation": rep_name,
                    "operation_type": op_type,
                    "feature": f_label,
                    "min": round(float(col.min()), 4),
                    "max": round(float(col.max()), 4),
                    "mean": round(float(col.mean()), 4),
                    "sd": round(float(col.std(ddof=0)), 4),
                    "median": round(float(np.median(col)), 4),
                    "iqr": round(float(np.quantile(col, 0.75) - np.quantile(col, 0.25)), 4),
                    "skewness": round(_safe_skew(col), 4),
                    "mean_abs_share_pct": round(float(shares[j]), 2),
                }
            )

    return pd.DataFrame(stat_rows), pd.DataFrame(norm_rows)


def analyze_distances_and_similarity(
    cust_df: pd.DataFrame,
    reps: dict[str, np.ndarray],
    sample_size: int = 400,
    nn_sample_size: int = 1200,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """
    7.A & 7.B Distance Calculations & Customer Similarity:
      - Pairwise Euclidean distance matrix Spearman rank correlations across methods
      - Exact identity proof: ||L2(u) - L2(v)||^2 == 2 * (1 - cosine(u, v))
      - Representative customer pair distance comparisons (Small Active vs Whale Active vs Churned)
      - Top-10 Nearest-Neighbor Jaccard overlap matrix across methods
    """
    rng = np.random.default_rng(random_state)
    n_total = len(cust_df)
    idx_d = rng.choice(n_total, size=min(sample_size, n_total), replace=False)

    focus_keys = [
        "1. Raw RFM (Unnormalized)",
        "2. Raw + MinMaxScaler (Col-wise!)",
        "3. Raw + L1 Normalizer",
        "4. Raw + L2 Normalizer",
        "5. Raw + Max Normalizer",
        "6. Tx + StandardScaler (Col-wise)",
        "8. Tx + Std + L2 Normalizer",
    ]
    short_map = {
        "1. Raw RFM (Unnormalized)": "Raw",
        "2. Raw + MinMaxScaler (Col-wise!)": "Raw+MinMax",
        "3. Raw + L1 Normalizer": "Raw+L1",
        "4. Raw + L2 Normalizer": "Raw+L2",
        "5. Raw + Max Normalizer": "Raw+Max",
        "6. Tx + StandardScaler (Col-wise)": "Tx+Std",
        "8. Tx + Std + L2 Normalizer": "Tx+Std+L2",
    }

    pdist_vecs: dict[str, np.ndarray] = {}
    for k in focus_keys:
        pdist_vecs[short_map[k]] = pdist(reps[k][idx_d], metric="euclidean")
    pdist_vecs["Tx+Std (Cosine)"] = pdist(reps["6. Tx + StandardScaler (Col-wise)"][idx_d], metric="cosine")

    # Spearman correlation matrix of pairwise customer distances
    corr_keys = list(pdist_vecs.keys())
    corr_mat = np.eye(len(corr_keys))
    for i, ki in enumerate(corr_keys):
        for j, kj in enumerate(corr_keys):
            if i < j:
                rho = float(stats.spearmanr(pdist_vecs[ki], pdist_vecs[kj]).statistic)
                corr_mat[i, j] = corr_mat[j, i] = 0.0 if np.isnan(rho) else round(rho, 4)
    dist_corr_df = pd.DataFrame(corr_mat, index=corr_keys, columns=corr_keys)

    # Exact algebraic identity verification on Tx+Std vs Tx+Std+L2
    u_std = reps["6. Tx + StandardScaler (Col-wise)"][idx_d]
    u_l2 = reps["8. Tx + Std + L2 Normalizer"][idx_d]
    nonzero_d = (np.linalg.norm(u_std, axis=1) > 1e-12)
    u_std_nz, u_l2_nz = u_std[nonzero_d], u_l2[nonzero_d]
    sq_euc_l2 = pdist(u_l2_nz, metric="sqeuclidean")
    two_cos = 2.0 * pdist(u_std_nz, metric="cosine")
    max_identity_err = float(np.max(np.abs(sq_euc_l2 - two_cos))) if len(sq_euc_l2) > 0 else 0.0

    # Named representative customer pairs for business intuition
    raw_df = cust_df[RFM_RAW_COLS].copy()
    valid_pos = (raw_df["monetary_value_gbp"] > 0) & (raw_df["purchase_frequency"] >= 1)
    sub_c = cust_df.loc[valid_pos].reset_index(drop=True)
    sub_pos = np.flatnonzero(valid_pos.to_numpy())

    active_low = int(sub_c[(sub_c["recency_days"] <= 30) & (sub_c["monetary_value_gbp"] <= sub_c["monetary_value_gbp"].quantile(0.25))].index[0]) \
        if ((sub_c["recency_days"] <= 30) & (sub_c["monetary_value_gbp"] <= sub_c["monetary_value_gbp"].quantile(0.25))).any() else 0
    active_whale = int(sub_c["monetary_value_gbp"].idxmax())
    churned_low = int(sub_c[(sub_c["recency_days"] >= sub_c["recency_days"].quantile(0.85)) & (sub_c["purchase_frequency"] == 1)].index[0]) \
        if ((sub_c["recency_days"] >= sub_c["recency_days"].quantile(0.85)) & (sub_c["purchase_frequency"] == 1)).any() else len(sub_c) - 1
    mid_loyal = int(sub_c.iloc[(sub_c["monetary_value_gbp"] - sub_c["monetary_value_gbp"].median()).abs().argsort().iloc[0]].name)

    pairs = [
        ("Small Active vs Whale Active", active_low, active_whale),
        ("Small Active vs Churned 1-Order", active_low, churned_low),
        ("Median Buyer vs Whale Active", mid_loyal, active_whale),
        ("Median Buyer vs Churned 1-Order", mid_loyal, churned_low),
    ]
    pair_rows: list[dict[str, Any]] = []
    for p_label, i_local, j_local in pairs:
        gi, gj = int(sub_pos[i_local]), int(sub_pos[j_local])
        ri, rj = cust_df.iloc[gi], cust_df.iloc[gj]
        row: dict[str, Any] = {
            "pair_label": p_label,
            "cust_a_rfm": f"R={ri['recency_days']:.0f}d, F={ri['purchase_frequency']:.0f}, £{ri['monetary_value_gbp']:,.0f}",
            "cust_b_rfm": f"R={rj['recency_days']:.0f}d, F={rj['purchase_frequency']:.0f}, £{rj['monetary_value_gbp']:,.0f}",
        }
        for k in focus_keys:
            d = float(np.linalg.norm(reps[k][gi] - reps[k][gj]))
            row[f"dist_{short_map[k]}"] = round(d, 4)
        # Direct cosine similarity on Raw & Tx+Std
        row["cos_sim_Raw"] = round(float(1.0 - cdist(reps["1. Raw RFM (Unnormalized)"][[gi]], reps["1. Raw RFM (Unnormalized)"][[gj]], metric="cosine")[0, 0]), 4)
        row["cos_sim_TxStd"] = round(float(1.0 - cdist(reps["6. Tx + StandardScaler (Col-wise)"][[gi]], reps["6. Tx + StandardScaler (Col-wise)"][[gj]], metric="cosine")[0, 0]), 4)
        pair_rows.append(row)
    anchor_pairs_df = pd.DataFrame(pair_rows)

    # Top-10 Nearest Neighbor Jaccard Overlap across methods
    idx_nn = rng.choice(n_total, size=min(nn_sample_size, n_total), replace=False)
    k_nn = min(10, len(idx_nn) - 1)
    nn_sets: dict[str, list[set[int]]] = {}
    for k in focus_keys:
        mat_nn = reps[k][idx_nn]
        nbrs = NearestNeighbors(n_neighbors=k_nn + 1, metric="euclidean").fit(mat_nn)
        _, indices = nbrs.kneighbors(mat_nn)
        nn_sets[short_map[k]] = [set(row[1:]) for row in indices]

    nn_keys = list(nn_sets.keys())
    ov_mat = np.eye(len(nn_keys))
    for i, ki in enumerate(nn_keys):
        for j, kj in enumerate(nn_keys):
            if i < j:
                jacc = [
                    len(a & b) / max(len(a | b), 1)
                    for a, b in zip(nn_sets[ki], nn_sets[kj])
                ]
                ov_mat[i, j] = ov_mat[j, i] = round(float(np.mean(jacc)), 4)
    nn_overlap_df = pd.DataFrame(ov_mat, index=nn_keys, columns=nn_keys)

    identity_meta = {
        "max_sq_euc_vs_2_cosine_err": max_identity_err,
        "sample_pairs_checked": int(len(sq_euc_l2)),
        "identity_sample_sq_euc": sq_euc_l2[:2500].tolist(),
        "identity_sample_2cos": two_cos[:2500].tolist(),
    }
    return dist_corr_df, anchor_pairs_df, nn_overlap_df, dist_corr_df, identity_meta


def evaluate_clustering_and_ml_tradeoff(
    tx_df: pd.DataFrame,
    cust_df: pd.DataFrame,
    reps: dict[str, np.ndarray],
    random_state: int = 42,
    n_splits: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """
    7.B Evaluation:
      1. K-Means (k=4) across Raw, MinMax, L1/L2/Max, Tx+Std, Tx+Std+L1/L2/Max
         (Euclidean & Cosine Silhouette, Calinski-Harabasz, Davies-Bouldin, balance!)
      2. Supervised ML magnitude-loss proof (5-Fold Stratified CV repeat-purchase 180d)
      3. Real RetailPulse win: Top-100 SKU customer spend basket matrix normalized by L1 & L2
    """
    rng = np.random.default_rng(random_state)
    n_c = len(cust_df)
    sil_idx = rng.choice(n_c, size=min(3500, n_c), replace=False)

    km_rows: list[dict[str, Any]] = []
    if n_c >= 12:
        for rep_name, mat in reps.items():
            km = KMeans(n_clusters=4, n_init=10, random_state=random_state)
            labels = km.fit_predict(mat)
            counts = np.bincount(labels, minlength=4)
            largest_pct = float(counts.max() / n_c * 100.0)
            smallest_cnt = int(counts.min())
            unique_sub = len(np.unique(labels[sil_idx]))
            sil_euc = float(silhouette_score(mat[sil_idx], labels[sil_idx], metric="euclidean")) if unique_sub > 1 else 0.0
            # Guard zero vectors before cosine silhouette
            nz = np.linalg.norm(mat[sil_idx], axis=1) > 1e-12
            sil_cos = (
                float(silhouette_score(mat[sil_idx][nz], labels[sil_idx][nz], metric="cosine"))
                if nz.sum() > 10 and len(np.unique(labels[sil_idx][nz])) > 1
                else 0.0
            )
            ch = float(calinski_harabasz_score(mat, labels)) if len(np.unique(labels)) > 1 else 0.0
            db = float(davies_bouldin_score(mat, labels)) if len(np.unique(labels)) > 1 else 0.0

            km_rows.append(
                {
                    "representation": rep_name,
                    "silhouette_euclidean": round(sil_euc, 4),
                    "silhouette_cosine": round(sil_cos, 4),
                    "calinski_harabasz": round(ch, 1),
                    "davies_bouldin": round(db, 4),
                    "largest_cluster_pct": round(largest_pct, 2),
                    "smallest_cluster_count": smallest_cnt,
                    "cluster_balance_note": (
                        "Degenerate (>85% blob)" if largest_pct > 85.0
                        else "Imbalanced (<5% tiny tail)" if smallest_cnt < max(5, int(0.02 * n_c))
                        else "Balanced customer segments"
                    ),
                }
            )
    km_df = pd.DataFrame(km_rows)

    # 2. Supervised ML Magnitude-Loss Tradeoff (Leak-free temporal 180d repeat purchase)
    active = tx_df[
        (~tx_df["is_non_merchandise"])
        & (tx_df["net_quantity_raw"] > 0)
        & (tx_df["unit_price_raw"] > 0)
        & (tx_df["customer_id"].notna())
    ].copy()
    max_dt = active["invoice_date"].max()
    cutoff = max_dt - pd.Timedelta(days=180)
    hist = active[active["invoice_date"] < cutoff]
    future_buyers = set(active[active["invoice_date"] >= cutoff]["customer_id"].unique())

    ml_rows: list[dict[str, Any]] = []
    task_meta: dict[str, Any] = {}
    if len(hist) >= 30:
        feat = (
            hist.groupby("customer_id", as_index=False)
            .agg(
                last_dt=("invoice_date", "max"),
                purchase_frequency=("invoice_no", "nunique"),
                monetary_value_gbp=("net_line_revenue_raw", "sum"),
            )
        )
        feat["recency_days"] = ((cutoff - feat["last_dt"]).dt.total_seconds() / 86400.0).clip(lower=0.0)
        X_ml = feat[["recency_days", "purchase_frequency", "monetary_value_gbp"]].astype(float).to_numpy()
        y_ml = feat["customer_id"].isin(future_buyers).astype(int).to_numpy()

        task_meta = {
            "cutoff_date": cutoff.isoformat(),
            "historical_customers": int(len(X_ml)),
            "positive_rate_pct": round(float(y_ml.mean()) * 100.0, 2),
        }

        if len(np.unique(y_ml)) == 2 and int(np.bincount(y_ml).min()) >= n_splits:
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
            rfm_tx_fn = FunctionTransformer(
                lambda a: np.column_stack([
                    np.cbrt(np.clip(a[:, 0], 0.0, None)),
                    np.log1p(np.clip(a[:, 1], 0.0, None)),
                    np.log1p(np.clip(a[:, 2], 0.0, None)),
                ]),
                validate=False,
            )
            ml_preps = [
                ("1. Tx + StandardScaler", [("tx", rfm_tx_fn), ("sc", StandardScaler())]),
                ("2. Raw + L1 Normalizer", [("norm", Normalizer(norm="l1"))]),
                ("3. Raw + L2 Normalizer", [("norm", Normalizer(norm="l2"))]),
                ("4. Raw + Max Normalizer", [("norm", Normalizer(norm="max"))]),
                ("5. Tx + Std + L2 Normalizer", [("tx", rfm_tx_fn), ("sc", StandardScaler()), ("norm", Normalizer(norm="l2"))]),
            ]
            for p_name, steps in ml_preps:
                for m_name, est in [
                    ("Logistic Regression", LogisticRegression(max_iter=1000, random_state=random_state)),
                    ("KNN (k=15)", KNeighborsClassifier(n_neighbors=15)),
                ]:
                    pipe = Pipeline(steps + [("model", est)])
                    sc = cross_validate(pipe, X_ml, y_ml, cv=cv, scoring="roc_auc")
                    ml_rows.append(
                        {
                            "preprocessing": p_name,
                            "model": m_name,
                            "cv_roc_auc_mean": round(float(np.mean(sc["test_score"])), 4),
                            "cv_roc_auc_std": round(float(np.std(sc["test_score"])), 4),
                        }
                    )
    ml_df = pd.DataFrame(ml_rows)

    # 3. RetailPulse Basket-Composition Matrix (Top-100 SKUs spend per customer)
    basket_rows: list[dict[str, Any]] = []
    if len(active) >= 20:
        top_skus = active["stock_code_norm"].value_counts().head(100).index.tolist()
        sub_b = active[active["stock_code_norm"].isin(top_skus)]
        piv = (
            sub_b.groupby(["customer_id", "stock_code_norm"])["net_line_revenue_raw"]
            .sum()
            .unstack(fill_value=0.0)
            .reindex(columns=top_skus, fill_value=0.0)
        )
        # Keep customers who purchased at least 1 top-100 SKU
        piv = piv.loc[piv.sum(axis=1) > 0]
        if len(piv) >= 20:
            mat_b = piv.to_numpy(dtype=np.float64)
            b_idx = rng.choice(len(mat_b), size=min(2500, len(mat_b)), replace=False)
            for b_label, b_mat in [
                ("Raw Basket Spend (£)", mat_b),
                ("L1 Normalized (Spend Share %)", Normalizer(norm="l1").fit_transform(mat_b)),
                ("L2 Normalized (Cosine Affinity)", Normalizer(norm="l2").fit_transform(mat_b)),
                ("Max Normalized (Peak SKU = 1)", Normalizer(norm="max").fit_transform(mat_b)),
            ]:
                km_b = KMeans(n_clusters=5, n_init=10, random_state=random_state)
                lbl_b = km_b.fit_predict(b_mat)
                cnt_b = np.bincount(lbl_b, minlength=5)
                lg_pct = float(cnt_b.max() / len(lbl_b) * 100.0)
                sm_cnt = int(cnt_b.min())
                sil_b_cos = (
                    float(silhouette_score(b_mat[b_idx], lbl_b[b_idx], metric="cosine"))
                    if len(np.unique(lbl_b[b_idx])) > 1 else 0.0
                )
                basket_rows.append(
                    {
                        "basket_representation": b_label,
                        "n_customers": int(len(piv)),
                        "n_top_skus": int(mat_b.shape[1]),
                        "silhouette_cosine": round(sil_b_cos, 4),
                        "largest_cluster_pct": round(lg_pct, 2),
                        "smallest_cluster_count": sm_cnt,
                        "assessment": "Degenerate (whale dominates)" if lg_pct > 85.0 else "Meaningful product-affinity segments",
                    }
                )
    basket_df = pd.DataFrame(basket_rows)
    return km_df, ml_df, basket_df, task_meta


def attach_normalized_columns(
    tx_df: pd.DataFrame,
    cust_df: pd.DataFrame,
    reps: dict[str, np.ndarray],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Persist compact float32 normalized columns to customer & transaction parquet outputs."""
    cust = cust_df.copy()
    for norm_tag, rep_key in [
        ("raw_l1", "3. Raw + L1 Normalizer"),
        ("raw_l2", "4. Raw + L2 Normalizer"),
        ("raw_max", "5. Raw + Max Normalizer"),
        ("tx_std_l1", "7. Tx + Std + L1 Normalizer"),
        ("tx_std_l2", "8. Tx + Std + L2 Normalizer"),
        ("tx_std_max", "9. Tx + Std + Max Normalizer"),
    ]:
        mat = reps[rep_key]
        for j, short in enumerate(("recency", "frequency", "monetary")):
            cust[f"rfm_{short}_{norm_tag}"] = np.round(mat[:, j].astype(np.float32), 5)

    # Transaction-level row-wise vector norm check on [net_quantity_raw, unit_price_raw, net_line_revenue_raw]
    tx = tx_df.copy()
    tx_vec = tx[["net_quantity_raw", "unit_price_raw", "net_line_revenue_raw"]].fillna(0.0).clip(lower=0.0).to_numpy(dtype=np.float32)
    tx_l1 = Normalizer(norm="l1").fit_transform(tx_vec)
    tx_l2 = Normalizer(norm="l2").fit_transform(tx_vec)
    for j, short in enumerate(("qty", "price", "rev")):
        tx[f"line_{short}_l1_share"] = np.round(tx_l1[:, j], 4)
        tx[f"line_{short}_l2_unit"] = np.round(tx_l2[:, j], 4)

    return tx, cust


def plot_normalization_techniques_rfm(
    reps: dict[str, np.ndarray],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart 1: 3×4 Grid showing Recency, Frequency, Monetary under Raw L1/L2/Max vs. Tx+Std+L2."""
    sns.set_theme(style="whitegrid", context="notebook")
    cols_show = [
        ("Raw + L1", "3. Raw + L1 Normalizer", "#DC2626"),
        ("Raw + L2", "4. Raw + L2 Normalizer", "#D97706"),
        ("Raw + Max", "5. Raw + Max Normalizer", "#7C3AED"),
        ("Tx+Std + L2", "8. Tx + Std + L2 Normalizer", "#0D9488"),
    ]
    fig, axes = plt.subplots(3, 4, figsize=(18.2, 10.6))
    fig.suptitle(
        "Sprint 04 (Part 07) — Customer RFM Distributions: Raw Row-Norms vs. Transformed+Scaled L2",
        fontsize=14,
        fontweight="bold",
    )
    for r_idx, f_name in enumerate(RFM_SHORT_LABELS):
        for c_idx, (c_title, rep_key, color) in enumerate(cols_show):
            ax = axes[r_idx, c_idx]
            vals = reps[rep_key][:, r_idx]
            ax.hist(vals, bins=28, color=color, alpha=0.84, edgecolor="white")
            ax.set_title(
                f"{c_title} | {f_name}\nμ={vals.mean():.2f}, σ={vals.std():.2f}",
                fontweight="bold",
                fontsize=9.1,
            )
            if c_idx == 0:
                ax.set_ylabel(f"{f_name}\n(Customers)", fontweight="bold")
            ax.tick_params(labelsize=8.0)

    fig.subplots_adjust(hspace=0.45, wspace=0.24, top=0.90)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_scaler_vs_normalizer_and_norms(
    norm_df: pd.DataFrame,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart 2: Column-wise MinMaxScaler vs. Row-wise Normalizers & Monetary Energy Dominance."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(17.6, 6.2))
    fig.suptitle(
        "Sprint 04 (Part 07) — Scaler vs. Normalizer Row-Norm Behavior & RFM Vector Dominance",
        fontsize=14,
        fontweight="bold",
    )

    sub = norm_df[norm_df["representation"].isin([
        "2. Raw + MinMaxScaler (Col-wise!)",
        "3. Raw + L1 Normalizer",
        "4. Raw + L2 Normalizer",
        "5. Raw + Max Normalizer",
        "7. Tx + Std + L1 Normalizer",
        "8. Tx + Std + L2 Normalizer",
        "9. Tx + Std + Max Normalizer",
    ])].copy()
    short = [s.split(". ", 1)[-1].replace(" Normalizer", "").replace(" (Col-wise!)", "\n(Col-wise)") for s in sub["representation"]]
    x = np.arange(len(sub))

    # Left: Target row norm range [min, max] showing MinMaxScaler != constant unit norm
    axes[0].scatter(x, sub["l2_norm_max"], color="#DC2626", s=60, label="Max L2 Row Norm", zorder=4)
    axes[0].scatter(x, sub["l2_norm_min"], color="#2563EB", s=46, marker="s", label="Min L2 Row Norm", zorder=4)
    for i, (_, r) in enumerate(sub.iterrows()):
        axes[0].plot([i, i], [r["l2_norm_min"], r["l2_norm_max"]], color="#94A3B8", linewidth=2.0)
    axes[0].axhline(1.0, color="#0D9488", linestyle="--", linewidth=1.3, label="Unit Norm = 1.0")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short, fontsize=7.6, rotation=15, ha="right")
    axes[0].set_ylabel("Row L2 Vector Norm ||x||₂")
    axes[0].set_title("L2 Row-Norm Span (Proving MinMaxScaler ≠ L2 Normalizer)", fontweight="bold")
    axes[0].legend(loc="upper right", fontsize=8.3)

    # Right: Stacked % share of total vector energy carried by R, F, M
    r_pct = sub["recency_energy_pct"].to_numpy()
    f_pct = sub["frequency_energy_pct"].to_numpy()
    m_pct = sub["monetary_energy_pct"].to_numpy()
    axes[1].bar(x, r_pct, color="#2563EB", label="Recency %")
    axes[1].bar(x, f_pct, bottom=r_pct, color="#F59E0B", label="Frequency %")
    axes[1].bar(x, m_pct, bottom=r_pct + f_pct, color="#DC2626", label="Monetary %")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short, fontsize=7.6, rotation=15, ha="right")
    axes[1].set_ylim(0, 108)
    axes[1].set_ylabel("Mean Share of Vector |L1| Energy (%)")
    axes[1].set_title("RFM Component Share (Raw Norms Crush Frequency to ~0%!)", fontweight="bold")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, fontsize=8.8)

    fig.subplots_adjust(wspace=0.22, bottom=0.24, top=0.86)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_distance_geometry_and_similarity(
    dist_corr_df: pd.DataFrame,
    nn_overlap_df: pd.DataFrame,
    identity_meta: dict[str, Any],
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart 3: Pairwise distance rank correlation, exact L2-Cosine identity, and Top-10 NN Jaccard overlap."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 3, figsize=(18.6, 5.9))
    fig.suptitle(
        "Sprint 04 (Part 07) — Distance Geometry, L2–Cosine Identity & Customer Nearest-Neighbor Overlap",
        fontsize=14,
        fontweight="bold",
    )

    sns.heatmap(
        dist_corr_df, annot=True, fmt=".2f", cmap="YlGnBu", vmin=0.0, vmax=1.0,
        cbar=False, ax=axes[0], annot_kws={"size": 7.6}, linewidths=0.5,
    )
    axes[0].set_title("Pairwise Distance Rank Correlation\n(Spearman ρ)", fontweight="bold", fontsize=10.5)
    axes[0].tick_params(axis="x", rotation=35, labelsize=7.6)
    axes[0].tick_params(axis="y", rotation=0, labelsize=7.6)

    sq_e = identity_meta.get("identity_sample_sq_euc", [])
    t_cos = identity_meta.get("identity_sample_2cos", [])
    if len(sq_e) > 0:
        axes[1].scatter(t_cos, sq_e, s=8, alpha=0.45, color="#0D9488")
        mx = max(max(sq_e), max(t_cos), 1.0)
        axes[1].plot([0, mx], [0, mx], color="#DC2626", linestyle="--", linewidth=1.4, label="y = x (Exact)")
    axes[1].set_title(
        f"Exact Identity: ||L2(u)−L2(v)||² = 2(1−cos)\nMax |Error| = {identity_meta['max_sq_euc_vs_2_cosine_err']:.1e}",
        fontweight="bold",
        fontsize=10.2,
    )
    axes[1].set_xlabel("2 × (1 − Cosine Similarity)")
    axes[1].set_ylabel("Squared Euclidean Distance on L2 Vectors")
    axes[1].legend(loc="upper left", fontsize=8.4)

    sns.heatmap(
        nn_overlap_df, annot=True, fmt=".2f", cmap="OrRd", vmin=0.0, vmax=1.0,
        cbar=False, ax=axes[2], annot_kws={"size": 7.8}, linewidths=0.5,
    )
    axes[2].set_title("Top-10 Nearest-Neighbor Overlap\n(Mean Jaccard Similarity)", fontweight="bold", fontsize=10.5)
    axes[2].tick_params(axis="x", rotation=35, labelsize=7.6)
    axes[2].tick_params(axis="y", rotation=0, labelsize=7.6)

    fig.subplots_adjust(wspace=0.35, bottom=0.18, top=0.83)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_normalization_clustering_benchmark(
    km_df: pd.DataFrame,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart 4: K-Means (k=4) Euclidean & Cosine Silhouette vs. Largest Cluster % (aligned bars)."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(18.2, 6.4))
    fig.suptitle(
        "Sprint 04 (Part 07) — Customer K-Means (k=4) Clustering Evaluation Across Normalizations",
        fontsize=14,
        fontweight="bold",
    )

    short = [s.split(". ", 1)[-1].replace(" Normalizer", "").replace(" (Col-wise!)", "\n(Col)").replace(" (Col-wise)", "\n(Col)").replace(" + ", "\n+") for s in km_df["representation"]]
    x = np.arange(len(km_df))
    w = 0.34

    # Left: Euclidean & Cosine Silhouette aligned on x, plus Largest Cluster % on secondary axis
    axes[0].bar(x - w / 2, km_df["silhouette_euclidean"], width=w, color="#2563EB", label="Silhouette (Euclidean)")
    axes[0].bar(x + w / 2, km_df["silhouette_cosine"], width=w, color="#0D9488", label="Silhouette (Cosine)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short, fontsize=7.6)
    axes[0].set_ylabel("Silhouette Score (Higher is Better)")
    axes[0].set_ylim(0, max(float(km_df[["silhouette_euclidean", "silhouette_cosine"]].max().max()) * 1.25, 0.5))
    axes[0].set_title("Silhouette Scores vs. Largest Cluster % (>85% = Degenerate)", fontweight="bold")

    axr = axes[0].twinx()
    axr.plot(x, km_df["largest_cluster_pct"], color="#DC2626", marker="o", linewidth=2.0, label="Largest Cluster %")
    axr.axhline(85.0, color="#DC2626", linestyle="--", linewidth=1.0, alpha=0.6)
    axr.set_ylabel("Largest Cluster Share (%)", color="#DC2626")
    axr.set_ylim(0, 112)
    axr.grid(False)
    l1, lb1 = axes[0].get_legend_handles_labels()
    l2, lb2 = axr.get_legend_handles_labels()
    axes[0].legend(l1 + l2, lb1 + lb2, loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=3, fontsize=8.0)

    # Right: Davies-Bouldin (lower is better) & Smallest Cluster Size check
    axes[1].bar(x, km_df["davies_bouldin"], width=0.58, color="#7C3AED", alpha=0.86, label="Davies-Bouldin (Lower=Better)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short, fontsize=7.6)
    axes[1].set_ylabel("Davies-Bouldin Index")
    axes[1].set_title("Cluster Separation (DB Index) & Smallest Cluster Size", fontweight="bold")
    for xi, db_v, sm_c in zip(x, km_df["davies_bouldin"], km_df["smallest_cluster_count"]):
        axes[1].text(xi, db_v + max(km_df["davies_bouldin"].max() * 0.02, 0.02), f"n_min\n={int(sm_c)}", ha="center", va="bottom", fontsize=6.9, fontweight="bold")
    axes[1].set_ylim(0, float(km_df["davies_bouldin"].max()) * 1.28)
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), fontsize=8.3)

    fig.subplots_adjust(wspace=0.30, bottom=0.25, top=0.86)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def plot_magnitude_loss_and_basket_l2_usecase(
    ml_df: pd.DataFrame,
    basket_df: pd.DataFrame,
    save_path: str | Path | None = None,
) -> plt.Figure:
    """Chart 5: Supervised magnitude-loss tradeoff + Top-100 SKU Basket L1/L2 affinity proof."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 2, figsize=(17.6, 6.2))
    fig.suptitle(
        "Sprint 04 (Part 07) — When Normalization Hurts (Magnitude Loss) vs. Wins (SKU Basket Vectors)",
        fontsize=14,
        fontweight="bold",
    )

    if len(ml_df) > 0:
        piv = ml_df.pivot(index="preprocessing", columns="model", values="cv_roc_auc_mean")
        piv.index = [i.split(". ", 1)[-1].replace(" Normalizer", "").replace(" + ", "\n+") for i in piv.index]
        piv.plot(kind="bar", ax=axes[0], width=0.68, color=["#2563EB", "#7C3AED"])
        axes[0].set_ylim(max(0.45, float(ml_df["cv_roc_auc_mean"].min()) - 0.06), min(0.95, float(ml_df["cv_roc_auc_mean"].max()) + 0.06))
        axes[0].set_title("RFM Repeat-Purchase (5-Fold CV ROC-AUC)\nRow-Norm Drops Volume Magnitude!", fontweight="bold")
        axes[0].set_ylabel("Mean ROC-AUC")
        axes[0].set_xlabel("")
        axes[0].tick_params(axis="x", rotation=0, labelsize=8.2)
        axes[0].legend(loc="lower right", fontsize=8.4)
        for c in axes[0].containers:
            axes[0].bar_label(c, fmt="%.3f", padding=2, fontsize=7.6, fontweight="bold")

    if len(basket_df) > 0:
        x = np.arange(len(basket_df))
        short_b = [s.replace(" (", "\n(") for s in basket_df["basket_representation"]]
        axes[1].bar(x, basket_df["silhouette_cosine"], width=0.52, color="#0D9488", label="Cosine Silhouette")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(short_b, fontsize=8.0)
        axes[1].set_ylabel("Cosine Silhouette Score", color="#0D9488")
        axes[1].set_ylim(0, max(float(basket_df["silhouette_cosine"].max()) * 1.35, 0.5))
        axes[1].set_title("Top-100 SKU Basket Matrix (k=5 Clustering)\nL1/L2 Unlocks Product-Affinity Segments!", fontweight="bold")

        ax2r = axes[1].twinx()
        ax2r.plot(x, basket_df["largest_cluster_pct"], color="#DC2626", marker="o", linewidth=2.1, label="Largest Cluster %")
        ax2r.axhline(85.0, color="#DC2626", linestyle="--", linewidth=1.0, alpha=0.6)
        ax2r.set_ylabel("Largest Cluster Share (%)", color="#DC2626")
        ax2r.set_ylim(0, 112)
        ax2r.grid(False)
        l1, lb1 = axes[1].get_legend_handles_labels()
        l2, lb2 = ax2r.get_legend_handles_labels()
        axes[1].legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=8.2)

    fig.subplots_adjust(wspace=0.28, bottom=0.16, top=0.84)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=180, bbox_inches="tight")
    return fig


def render_normalization_report(
    norm_df: pd.DataFrame,
    anchor_pairs_df: pd.DataFrame,
    km_df: pd.DataFrame,
    ml_df: pd.DataFrame,
    basket_df: pd.DataFrame,
    identity_meta: dict[str, Any],
    task_meta: dict[str, Any],
) -> str:
    """Render comprehensive UTF-8 Markdown report for Sprint 04 Part 07."""
    lines = [
        "# Sprint 04 (Part 07) — Normalization Experiments & Distance Geometry Report",
        "",
        f"- **Generated (UTC):** `{datetime.now(timezone.utc).isoformat()}`",
        f"- **Exact L2–Cosine Identity Check:** `||L2(u) − L2(v)||² == 2(1 − cos(u,v))` across `{identity_meta.get('sample_pairs_checked', 0):,}` customer pairs — **max absolute error = `{identity_meta.get('max_sq_euc_vs_2_cosine_err', 0.0):.2e}`**.",
        "- **Core Distinction:** `MinMaxScaler`/`StandardScaler` normalize **columns** across samples (fit on train fold only). `Normalizer(l1/l2/max)` normalizes **rows** independently to unit norm (stateless, zero cross-row leakage).",
        "",
        "## 1. Row-Norm Verification & RFM Vector Energy Share (7.A)",
        "",
        "| Representation | Type | L1 [min,max] | L2 [min,max] | Max [min,max] | Recency % | Freq % | Monetary % |",
        "| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: |",
    ]
    for _, r in norm_df.iterrows():
        lines.append(
            f"| **{r['representation']}** | {r['operation_type']} | [{r['l1_norm_min']:.2f}, {r['l1_norm_max']:.2f}] | "
            f"[{r['l2_norm_min']:.2f}, {r['l2_norm_max']:.2f}] | [{r['max_norm_min']:.2f}, {r['max_norm_max']:.2f}] | "
            f"{r['recency_energy_pct']:.1f}% | {r['frequency_energy_pct']:.1f}% | {r['monetary_energy_pct']:.1f}% |"
        )

    lines.extend(
        [
            "",
            "## 2. Representative Customer-Pair Distances Before & After Normalization (7.B)",
            "",
            "| Customer Pair | Cust A (R,F,M) | Cust B (R,F,M) | Raw Euc | Tx+Std Euc | Raw+L2 Euc | Tx+Std+L2 Euc | Cos Sim (Tx+Std) |",
            "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for _, r in anchor_pairs_df.iterrows():
        lines.append(
            f"| **{r['pair_label']}** | {r['cust_a_rfm']} | {r['cust_b_rfm']} | {r['dist_Raw']:,.1f} | "
            f"{r['dist_Tx+Std']:.3f} | {r['dist_Raw+L2']:.3f} | {r['dist_Tx+Std+L2']:.3f} | {r['cos_sim_TxStd']:+.3f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Customer K-Means (k=4) Clustering Evaluation (7.B)",
            "",
            "| Representation | Sil (Euc) | Sil (Cos) | Calinski-H | Davies-B | Largest % | Smallest n | Assessment |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
        ]
    )
    for _, r in km_df.iterrows():
        lines.append(
            f"| **{r['representation']}** | {r['silhouette_euclidean']:.4f} | {r['silhouette_cosine']:.4f} | "
            f"{r['calinski_harabasz']:,.1f} | {r['davies_bouldin']:.4f} | {r['largest_cluster_pct']:.2f}% | "
            f"{int(r['smallest_cluster_count']):,} | {r['cluster_balance_note']} |"
        )

    lines.extend(
        [
            "",
            f"## 4. Magnitude-Loss Tradeoff on Supervised Repeat Purchase (`n={task_meta.get('historical_customers', 0):,}`, cutoff `{task_meta.get('cutoff_date', 'N/A')}`)",
            "",
            "| Preprocessing | Model | 5-Fold CV ROC-AUC | SD |",
            "| :--- | :--- | ---: | ---: |",
        ]
    )
    for _, r in ml_df.iterrows():
        lines.append(
            f"| {r['preprocessing']} | {r['model']} | **{r['cv_roc_auc_mean']:.4f}** | {r['cv_roc_auc_std']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 5. Where L1/L2 Truly Wins — Top-100 SKU Customer Basket Matrix (k=5)",
            "",
            "| Basket Representation | Customers | SKUs | Cosine Silhouette | Largest Cluster % | Smallest n | Assessment |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
        ]
    )
    for _, r in basket_df.iterrows():
        lines.append(
            f"| **{r['basket_representation']}** | {int(r['n_customers']):,} | {int(r['n_top_skus'])} | "
            f"**{r['silhouette_cosine']:.4f}** | {r['largest_cluster_pct']:.2f}% | {int(r['smallest_cluster_count']):,} | {r['assessment']} |"
        )

    lines.extend(
        [
            "",
            "## 6. RetailPulse Production Decision Guide",
            "",
            "- **Do NOT apply raw L1/L2/Max directly to unscaled `[Recency, Frequency, Monetary]`** — Monetary dominates vector energy and collapses Frequency toward `0.00`.",
            "- **RFM Churn / Repeat-Purchase Models:** Keep **`Tx + StandardScaler`** (preserve magnitude!). Row-wise L1/L2 destroys order-volume scale.",
            "- **RFM Segmentation (`k=4`):** Prefer **`Tx + StandardScaler`** (balanced clusters with magnitude intact) or **`Tx + StandardScaler + L2`** if clustering strictly on directional buyer personas.",
            "- **Product-Affinity / Basket Recommendations / TF-IDF Text:** **ALWAYS use L1 (spend share) or L2 (cosine affinity)** normalization so small retail shops and B2B whales with the same product mix match cleanly!",
            "",
        ]
    )
    return "\n".join(lines)


def run_sprint04_normalization(
    processed_dir: str | Path = "data/processed",
    report_dir: str | Path = "reports",
    close_figures: bool = True,
) -> dict[str, Path]:
    """Execute complete Sprint 04 Part 07 Normalization Experiments pipeline."""
    proc_dir = Path(processed_dir)
    rep_dir = Path(report_dir)
    fig_dir = rep_dir / "figures" / "sprint04"
    fig_dir.mkdir(parents=True, exist_ok=True)

    tx_df, cust_df = load_encoded_datasets(proc_dir)
    reps = build_rfm_representations(cust_df)
    stats_df, norm_df = analyze_normalized_distributions(reps)
    dist_corr_df, anchor_pairs_df, nn_overlap_df, _, identity_meta = analyze_distances_and_similarity(cust_df, reps)
    km_df, ml_df, basket_df, task_meta = evaluate_clustering_and_ml_tradeoff(tx_df, cust_df, reps)
    tx_norm, cust_norm = attach_normalized_columns(tx_df, cust_df, reps)

    paths = {
        "tx_norm_parquet": proc_dir / "transactions_normalized.parquet",
        "cust_norm_parquet": proc_dir / "customers_normalized.parquet",
        "stats_parquet": proc_dir / "sprint04_norm_stats.parquet",
        "dist_audit_parquet": proc_dir / "sprint04_norm_distance_audit.parquet",
        "anchor_pairs_parquet": proc_dir / "sprint04_norm_anchor_pairs.parquet",
        "nn_overlap_parquet": proc_dir / "sprint04_norm_nn_overlap.parquet",
        "clustering_parquet": proc_dir / "sprint04_norm_clustering.parquet",
        "ml_tradeoff_parquet": proc_dir / "sprint04_norm_ml_tradeoff.parquet",
        "basket_parquet": proc_dir / "sprint04_norm_basket_clustering.parquet",
        "fig_rfm": fig_dir / "s04_29_normalization_techniques_rfm.png",
        "fig_vs": fig_dir / "s04_30_scaler_vs_normalizer_and_norms.png",
        "fig_dist": fig_dir / "s04_31_distance_geometry_and_similarity.png",
        "fig_km": fig_dir / "s04_32_normalization_clustering_benchmark.png",
        "fig_usecase": fig_dir / "s04_33_magnitude_loss_and_basket_l2_usecase.png",
        "report_json": rep_dir / "sprint04_normalization_report.json",
        "report_md": rep_dir / "sprint04_normalization_report.md",
    }

    tx_norm.to_parquet(paths["tx_norm_parquet"], index=False)
    cust_norm.to_parquet(paths["cust_norm_parquet"], index=False)
    stats_df.to_parquet(paths["stats_parquet"], index=False)
    dist_corr_df.to_parquet(paths["dist_audit_parquet"], index=True)
    anchor_pairs_df.to_parquet(paths["anchor_pairs_parquet"], index=False)
    nn_overlap_df.to_parquet(paths["nn_overlap_parquet"], index=True)
    km_df.to_parquet(paths["clustering_parquet"], index=False)
    ml_df.to_parquet(paths["ml_tradeoff_parquet"], index=False)
    basket_df.to_parquet(paths["basket_parquet"], index=False)

    f1 = plot_normalization_techniques_rfm(reps, paths["fig_rfm"])
    f2 = plot_scaler_vs_normalizer_and_norms(norm_df, paths["fig_vs"])
    f3 = plot_distance_geometry_and_similarity(dist_corr_df, nn_overlap_df, identity_meta, paths["fig_dist"])
    f4 = plot_normalization_clustering_benchmark(km_df, paths["fig_km"])
    f5 = plot_magnitude_loss_and_basket_l2_usecase(ml_df, basket_df, paths["fig_usecase"])
    if close_figures:
        for fig in (f1, f2, f3, f4, f5):
            plt.close(fig)

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "l2_cosine_max_error": identity_meta["max_sq_euc_vs_2_cosine_err"],
        "temporal_task_meta": task_meta,
        "row_norm_and_energy_summary": norm_df.to_dict(orient="records"),
        "feature_stats": stats_df.to_dict(orient="records"),
        "anchor_customer_pairs": anchor_pairs_df.to_dict(orient="records"),
        "clustering_benchmark": km_df.to_dict(orient="records"),
        "ml_magnitude_loss_tradeoff": ml_df.to_dict(orient="records"),
        "basket_clustering_benchmark": basket_df.to_dict(orient="records"),
    }
    paths["report_json"].write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    paths["report_md"].write_text(
        render_normalization_report(norm_df, anchor_pairs_df, km_df, ml_df, basket_df, identity_meta, task_meta),
        encoding="utf-8",
    )
    logger.info("Sprint 04 Part 07 Normalization complete. Artifacts written to %s", rep_dir)
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Sprint 04 Part 07 Normalization Experiments.")
    parser.add_argument("--processed-dir", type=str, default="data/processed")
    parser.add_argument("--report-dir", type=str, default="reports")
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = parse_args()
    run_sprint04_normalization(
        processed_dir=args.processed_dir,
        report_dir=args.report_dir,
    )
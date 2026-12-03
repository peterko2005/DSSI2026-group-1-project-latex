"""
Course ML vs Champion Statistical Benchmark Engine (Round 7).

Conducts a strict, 100% apples-to-apples empirical comparison of EVERY ML method
taught in `Data_Science_and_Social_Inquiry_note.tex` (W1-W4, W11, W12 + Modern
GBDT & PyTorch Deep Learning) against our parsimonious statistical champion
`P3_LowRank2_NoPol (K=288) + F5_Adaptive_HQ_PG` on the exact same dataset,
2024 Train -> 2025 OOS split (120 common stations + 3 cold-start stations = 123 total),
and evaluation protocol (both RAW and + locked F5_Adaptive_HQ_PG).

Strict Boundaries:
  - READ-ONLY with respect to `econ-5166-student-kit/`, `benchmark_engine.py`,
    `swarm_component_lab.py`, `shock_resilience_engine.py`, and all prior notebooks.
  - All outputs written exclusively inside `outputs_benchmark/ml_artifacts/`.

Zero-Leakage Guarantee:
  - W12 PCA, W11 Clustering (K-Means, Ward Hierarchical, GMM-EM), and ALL
    supervised models + hyperparameters (CART depth, RF mtry, GBDT depth/lr,
    PyTorch wd/epochs, SuperBlend weights) are fitted/tuned STRICTLY on 2024
    temporal CV (Train <= 2024-09-30 -> Val 2024 Q4). ZERO 2025 leakage!
  - Locked `F5_Adaptive_HQ_PG` parameters are loaded directly from Round 6's
    2024-Q4 tuned `shock_artifacts/shock_summary.json` for bit-for-bit parity.
"""
from __future__ import annotations

import json
import math
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize, sparse, stats
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import cdist

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

TEST_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent
ML_DIR = OUT_DIR / "ml_artifacts"
ML_DIR.mkdir(parents=True, exist_ok=True)
SHOCK_DIR = OUT_DIR / "shock_artifacts"

for p in (str(TEST_DIR), str(OUT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import benchmark_engine as be  # noqa: E402
import shock_resilience_engine as sre  # noqa: E402
import swarm_component_lab as lab  # noqa: E402


# ---------------------------------------------------------------------------
# 1. W11 Unsupervised Station Clustering (K-Means, Ward Hierarchical, GMM-EM)
#    & W12 PCA (Spectral Decomposition) — STRICTLY TRAIN-ONLY!
# ---------------------------------------------------------------------------

CORE_HOURLY_COLS = [
    # Temporal / Diurnal
    "hour", "sin_hr1", "cos_hr1", "sin_hr2", "cos_hr2",
    "day_of_week", "weekday", "is_friday_work", "is_sunday_off",
    # Academic & Calendar (ZERO policy_ramp / ZERO time trend -> policy-blind!)
    "semester_raw", "opening", "midterm", "final_exam",
    "sem_buffer_pre", "sem_buffer_post", "sem_progress",
    "is_summer_break", "is_winter_break",
    "is_national_holiday", "is_cny", "is_typhoon", "is_makeup_workday", "is_long_weekend",
    "sin_doy1", "cos_doy1",
    # Causal Weather (Round 5 winning causal weather signals)
    "Temp", "temp_cold_hinge", "temp_hot_hinge", "HUMD", "humd_muggy_70",
    "log1p_Precip", "is_rain", "rain_mem_tau2", "rain_mem_tau4",
    "morn_lockin_1mm", "midday_solar_heat", "cold_front_24h",
]

CORE_STATION_COLS = [
    "PositionLat", "PositionLon",
    "dist_campus_core_m", "dist_nearest_mrt_m", "dist_sports_center_m",
    "om_campus", "om_mrt", "om_venue", "om_dorm",
    "u_svd_1", "u_svd_2", "u_svd_3", "u_svd_4",
    "u_wd_we", "u_tidal", "u_log_vol",
]


def _add_diurnal_harmonics(df: pd.DataFrame) -> pd.DataFrame:
    if "sin_hr1" in df.columns:
        return df
    ang = 2.0 * np.pi * df["hour"].to_numpy(dtype=np.float64) / 24.0
    out = df.copy()
    out["sin_hr1"] = np.sin(ang)
    out["cos_hr1"] = np.cos(ang)
    out["sin_hr2"] = np.sin(2.0 * ang)
    out["cos_hr2"] = np.cos(2.0 * ang)
    return out


def _silhouette_score_exact(Z: np.ndarray, labels: np.ndarray) -> float:
    """Exact mean silhouette coefficient on small station matrix (N ~ 120)."""
    uniq = np.unique(labels)
    if len(uniq) < 2 or len(uniq) >= len(Z):
        return 0.0
    D = cdist(Z, Z, metric="euclidean")
    n = len(Z)
    s = np.zeros(n, dtype=np.float64)
    for i in range(n):
        c_i = labels[i]
        same = (labels == c_i)
        n_same = int(same.sum())
        if n_same <= 1:
            s[i] = 0.0
            continue
        a_i = float(D[i, same].sum() / (n_same - 1))
        b_i = min(float(D[i, labels == c].mean()) for c in uniq if c != c_i)
        s[i] = (b_i - a_i) / max(a_i, b_i, 1e-12)
    return float(s.mean())


def _adjusted_rand_index(l1: np.ndarray, l2: np.ndarray) -> float:
    """Exact Adjusted Rand Index between two clusterings."""
    u1, idx1 = np.unique(l1, return_inverse=True)
    u2, idx2 = np.unique(l2, return_inverse=True)
    C = np.zeros((len(u1), len(u2)), dtype=np.int64)
    np.add.at(C, (idx1, idx2), 1)
    comb2 = lambda x: x * (x - 1) / 2.0
    sum_c = float(comb2(C).sum())
    sum_r = float(comb2(C.sum(axis=1)).sum())
    sum_k = float(comb2(C.sum(axis=0)).sum())
    tot = float(comb2(len(l1)))
    exp_idx = (sum_r * sum_k) / max(tot, 1.0)
    max_idx = 0.5 * (sum_r + sum_k)
    return float((sum_c - exp_idx) / max(max_idx - exp_idx, 1e-12))


def _fit_kmeans(Z: np.ndarray, K: int, n_init: int = 25, max_iter: int = 100, seed: int = 42) -> tuple[np.ndarray, np.ndarray, float]:
    """Lloyd's K-Means with K-Means++ seeding."""
    rng = np.random.default_rng(seed + K * 13)
    n, d = Z.shape
    best_wcss = np.inf
    best_labels = np.zeros(n, dtype=np.int32)
    best_centers = np.zeros((K, d), dtype=np.float64)

    for _ in range(n_init):
        # K-Means++ initialization
        centers = np.empty((K, d), dtype=np.float64)
        centers[0] = Z[rng.integers(0, n)]
        for k in range(1, K):
            d2 = np.min(cdist(Z, centers[:k], metric="sqeuclidean"), axis=1)
            probs = d2 / max(d2.sum(), 1e-12)
            centers[k] = Z[rng.choice(n, p=probs)]

        labels = np.zeros(n, dtype=np.int32)
        for _it in range(max_iter):
            dist2 = cdist(Z, centers, metric="sqeuclidean")
            new_labels = np.argmin(dist2, axis=1).astype(np.int32)
            if np.array_equal(new_labels, labels) and _it > 0:
                break
            labels = new_labels
            for k in range(K):
                m = labels == k
                if np.any(m):
                    centers[k] = Z[m].mean(axis=0)
                else:
                    centers[k] = Z[rng.integers(0, n)]

        wcss = float(np.sum((Z - centers[labels]) ** 2))
        if wcss < best_wcss:
            best_wcss = wcss
            best_labels = labels.copy()
            best_centers = centers.copy()

    # Deterministic ordering by first PC coordinate of centroid
    order = np.argsort(best_centers[:, 0])
    inv = np.argsort(order)
    return inv[best_labels], best_centers[order], best_wcss


def _fit_gmm_em(
    Z: np.ndarray, K: int, n_init: int = 12, max_iter: int = 120, cov_reg: float = 0.15, seed: int = 42
) -> dict[str, Any]:
    """
    Gaussian Mixture Model via exact EM algorithm with regularized diagonal+full covariance.
    Uses regularized diagonal covariance for clean identifiability & stable BIC on N~120, D=18.
    """
    rng = np.random.default_rng(seed + K * 31)
    n, d = Z.shape
    best_ll = -np.inf
    best_res: dict[str, Any] = {}

    # Also seed restart 0 with K-Means solution for fast reliable convergence
    km_lab, km_cen, _ = _fit_kmeans(Z, K, n_init=10, seed=seed)

    for r in range(n_init):
        if r == 0:
            means = km_cen.copy()
            pi = np.array([max(np.mean(km_lab == k), 1e-3) for k in range(K)], dtype=np.float64)
            pi /= pi.sum()
            vars_k = np.array([
                np.var(Z[km_lab == k], axis=0) + cov_reg if np.sum(km_lab == k) > 1 else np.ones(d)
                for k in range(K)
            ], dtype=np.float64)
        else:
            idx = rng.choice(n, size=K, replace=False)
            means = Z[idx].copy()
            pi = np.full(K, 1.0 / K, dtype=np.float64)
            vars_k = np.ones((K, d), dtype=np.float64)

        prev_ll = -np.inf
        gamma = np.full((n, K), 1.0 / K, dtype=np.float64)
        ll = -np.inf

        for _it in range(max_iter):
            # E-step: log N(z_i | mu_k, diag(var_k)) + log pi_k
            log_p = np.empty((n, K), dtype=np.float64)
            for k in range(K):
                diff = Z - means[k]
                v_k = np.maximum(vars_k[k], cov_reg)
                log_det = float(np.sum(np.log(2.0 * np.pi * v_k)))
                mahal = np.sum((diff * diff) / v_k, axis=1)
                log_p[:, k] = math.log(max(pi[k], 1e-12)) - 0.5 * (log_det + mahal)
            m_max = np.max(log_p, axis=1, keepdims=True)
            lse = m_max + np.log(np.sum(np.exp(log_p - m_max), axis=1, keepdims=True))
            ll = float(np.sum(lse))
            gamma = np.exp(log_p - lse)

            if abs(ll - prev_ll) < 1e-6:
                break
            prev_ll = ll

            # M-step
            nk = np.maximum(gamma.sum(axis=0), 1e-6)
            pi = nk / n
            means = (gamma.T @ Z) / nk[:, None]
            for k in range(K):
                diff = Z - means[k]
                vars_k[k] = (gamma[:, k] @ (diff * diff)) / nk[k] + cov_reg

        if ll > best_ll:
            best_ll = ll
            order = np.argsort(means[:, 0])
            gamma_o = gamma[:, order]
            labels_o = np.argmax(gamma_o, axis=1).astype(np.int32)
            means_o = means[order]
            wcss = float(np.sum((Z - means_o[labels_o]) ** 2))
            # Diagonal GMM params: (K-1) weights + K*d means + K*d diagonal variances
            n_params = (K - 1) + 2 * K * d
            bic = -2.0 * ll + n_params * math.log(n)
            aic = -2.0 * ll + 2.0 * n_params
            best_res = {
                "K": K, "ll": ll, "bic": bic, "aic": aic, "wcss": wcss,
                "labels": labels_o, "gamma": gamma_o, "means": means_o, "vars": vars_k[order], "pi": pi[order],
                "silhouette": _silhouette_score_exact(Z, labels_o),
            }
    return best_res


def fit_unsupervised_course_features(
    train_panel: pd.DataFrame,
    stn_train: pd.DataFrame,
    save_tables: bool = False,
) -> dict[str, Any]:
    """
    Fit W11 Unsupervised Station Clustering (K-Means, Ward Hierarchical, GMM-EM)
    and W12 PCA (Spectral Decomposition) STRICTLY on `train_panel` (2024 only!).
    Cold-start stations receive continuous 320m Gaussian geo-interpolation.
    """
    tr_r = train_panel[train_panel["valid_rent"]]
    tr_f = train_panel[train_panel["valid_ret"]]
    active_sids = sorted(set(tr_r["station_id"].unique()) | set(tr_f["station_id"].unique()))
    st_idx = stn_train.set_index("station_id")

    # 1. Build 18-dim station behavioral profile strictly from train_panel
    def _block_prof(df_s: pd.DataFrame, y_c: str, e_c: str) -> np.ndarray:
        hr = df_s["hour"].to_numpy()
        wd = df_s["weekday"].to_numpy()
        blk = np.where(
            wd == 1,
            np.where((hr >= 7) & (hr <= 11), 0,
            np.where((hr >= 12) & (hr <= 16), 1,
            np.where((hr >= 17) & (hr <= 21), 2, 3))),
            np.where((hr >= 7) & (hr <= 19), 4, 5),
        )
        tmp = pd.DataFrame({"sid": df_s["station_id"].to_numpy(), "b": blk,
                            "y": df_s[y_c].to_numpy(), "e": df_s[e_c].to_numpy()})
        g = tmp.groupby(["sid", "b"])[["y", "e"]].sum()
        rt = (g["y"] / np.maximum(g["e"], 1.0)).unstack(fill_value=0.0).reindex(index=active_sids, columns=range(6), fill_value=0.0)
        arr = rt.to_numpy(dtype=np.float64)
        return arr / np.maximum(arr.sum(axis=1, keepdims=True), 1e-6)

    prof_r = _block_prof(tr_r, "y_rent", "exp_rent_eff")
    prof_f = _block_prof(tr_f, "y_ret", "exp_ret_eff")
    extra_st = st_idx.loc[active_sids, ["u_wd_we", "u_tidal", "u_log_vol", "om_campus", "om_mrt", "om_venue"]].to_numpy(dtype=np.float64)
    X_st_raw = np.hstack([prof_r, prof_f, extra_st])
    mu_st = X_st_raw.mean(axis=0, keepdims=True)
    sd_st = np.maximum(X_st_raw.std(axis=0, keepdims=True), 1e-8)
    Z_st = (X_st_raw - mu_st) / sd_st

    # W11: K-Means, Ward Hierarchical, GMM-EM across K=2..8
    Z_ward = linkage(Z_st, method="ward")
    clust_rows = []
    gmm_by_k: dict[int, dict[str, Any]] = {}
    km_by_k: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}

    for K in range(2, 9):
        km_lab, km_cen, km_wcss = _fit_kmeans(Z_st, K, n_init=25, seed=42)
        km_sil = _silhouette_score_exact(Z_st, km_lab)
        km_by_k[K] = (km_lab, km_cen, km_wcss)

        ward_lab = fcluster(Z_ward, t=K, criterion="maxclust") - 1
        ward_cen = np.vstack([Z_st[ward_lab == k].mean(axis=0) for k in range(K)])
        ward_wcss = float(np.sum((Z_st - ward_cen[ward_lab]) ** 2))
        ward_sil = _silhouette_score_exact(Z_st, ward_lab)
        ari_km_ward = _adjusted_rand_index(km_lab, ward_lab)

        gmm = _fit_gmm_em(Z_st, K, n_init=12, cov_reg=0.15, seed=42)
        gmm_by_k[K] = gmm
        ari_km_gmm = _adjusted_rand_index(km_lab, gmm["labels"])

        clust_rows.append({
            "K": K,
            "KMeans_WCSS": km_wcss,
            "KMeans_Silhouette": km_sil,
            "Ward_WCSS": ward_wcss,
            "Ward_Silhouette": ward_sil,
            "GMM_LogLik": gmm["ll"],
            "GMM_BIC": gmm["bic"],
            "GMM_AIC": gmm["aic"],
            "GMM_WCSS": gmm["wcss"],
            "GMM_Silhouette": gmm["silhouette"],
            "ARI_KMeans_Ward": ari_km_ward,
            "ARI_KMeans_GMM": ari_km_gmm,
        })

    df_clust = pd.DataFrame(clust_rows)
    # Select K* via GMM BIC among K in [3..6] (avoid trivial K=2)
    cand_k = df_clust[(df_clust["K"] >= 3) & (df_clust["K"] <= 6)]
    K_star = int(cand_k.loc[cand_k["GMM_BIC"].idxmin(), "K"])
    gmm_star = gmm_by_k[K_star]
    km_star_lab = km_by_k[K_star][0]
    ward_star_lab = fcluster(Z_ward, t=K_star, criterion="maxclust") - 1

    # Attach station cluster features to stn_aug (with 320m geo-interpolation for cold-start!)
    stn_aug = stn_train.copy()
    gmm_cols = [f"gmm_p{k+1}" for k in range(K_star)]
    act_cl = pd.DataFrame({"station_id": active_sids, "km_cluster": km_star_lab.astype(float), "ward_cluster": ward_star_lab.astype(float)})
    for k in range(K_star):
        act_cl[gmm_cols[k]] = gmm_star["gamma"][:, k]
    stn_aug = stn_aug.merge(act_cl, on="station_id", how="left")

    cold_mask = stn_aug["gmm_p1"].isna().to_numpy()
    if np.any(cold_mask):
        cold_sids = stn_aug.loc[cold_mask, "station_id"].tolist()
        W_c = be._cold_start_geo_weights(stn_aug, cold_sids, active_sids, length_scale_m=320.0)
        g_act = stn_aug.set_index("station_id").loc[active_sids, gmm_cols].to_numpy(dtype=np.float64)
        g_cold = W_c @ g_act
        g_cold = g_cold / np.maximum(g_cold.sum(axis=1, keepdims=True), 1e-12)
        c_idx = np.flatnonzero(cold_mask)
        for k in range(K_star):
            stn_aug.iloc[c_idx, stn_aug.columns.get_loc(gmm_cols[k])] = g_cold[:, k]
        stn_aug.iloc[c_idx, stn_aug.columns.get_loc("km_cluster")] = np.argmax(g_cold, axis=1).astype(float)
        stn_aug.iloc[c_idx, stn_aug.columns.get_loc("ward_cluster")] = np.argmax(g_cold, axis=1).astype(float)

    # 2. W12 PCA: Spectral Decomposition (eigh) on standardized 2024 hourly+spatial feature matrix
    # Sample up to 150k stratified rows from train_panel for ultra-fast exact covariance
    tr_pca_df = _add_diurnal_harmonics(train_panel[train_panel["valid_rent"] | train_panel["valid_ret"]])
    if len(tr_pca_df) > 150000:
        tr_pca_df = tr_pca_df.iloc[:: max(1, len(tr_pca_df) // 150000)]
    st_map_base = stn_aug.set_index("station_id")[CORE_STATION_COLS]
    joined_pca = tr_pca_df.join(st_map_base, on="station_id")
    pca_input_cols = CORE_HOURLY_COLS + CORE_STATION_COLS
    X_pca_raw = joined_pca[pca_input_cols].to_numpy(dtype=np.float64)
    pca_mu = X_pca_raw.mean(axis=0)
    pca_sd = np.maximum(X_pca_raw.std(axis=0), 1e-8)
    Z_pca = (X_pca_raw - pca_mu) / pca_sd

    # Exact Spectral Decomposition of Sample Covariance Matrix S = (1/(n-1)) Z^T Z
    cov_mat = (Z_pca.T @ Z_pca) / max(len(Z_pca) - 1, 1)
    eigvals, eigvecs = np.linalg.eigh(cov_mat)
    ord_e = np.argsort(eigvals)[::-1]
    eigvals = np.maximum(eigvals[ord_e], 0.0)
    eigvecs = eigvecs[:, ord_e]  # columns are principal axes v_j
    tot_var = float(np.sum(eigvals))
    pve = eigvals / max(tot_var, 1e-12)
    cum_pve = np.cumsum(pve)
    q85 = int(np.searchsorted(cum_pve, 0.85) + 1)
    q90 = int(np.searchsorted(cum_pve, 0.90) + 1)
    q_use = min(max(q90, 12), len(pca_input_cols))

    pca_rows = []
    for j in range(len(pca_input_cols)):
        v = eigvecs[:, j]
        top3_idx = np.argsort(np.abs(v))[::-1][:3]
        top3_str = "; ".join(f"{pca_input_cols[i]}({v[i]:+.2f})" for i in top3_idx)
        pca_rows.append({
            "PC": f"PC{j+1}",
            "pc_idx": j + 1,
            "eigenvalue": float(eigvals[j]),
            "PVE": float(pve[j]),
            "Cum_PVE": float(cum_pve[j]),
            "in_q85": bool(j + 1 <= q85),
            "in_q90": bool(j + 1 <= q90),
            "top3_loadings": top3_str,
        })
    df_pca = pd.DataFrame(pca_rows)

    if save_tables:
        df_pca.to_csv(ML_DIR / "ml_01_pca_scree_pve.csv", index=False)
        df_clust.to_csv(ML_DIR / "ml_02_clustering_elbow_gmm.csv", index=False)

    return {
        "stn_aug": stn_aug,
        "K_star": K_star,
        "gmm_cols": gmm_cols,
        "pca_input_cols": pca_input_cols,
        "pca_mu": pca_mu,
        "pca_sd": pca_sd,
        "eigvecs": eigvecs,
        "q85": q85,
        "q90": q90,
        "q_use": q_use,
        "df_pca": df_pca,
        "df_clust": df_clust,
    }


def build_ml_feature_matrix(
    df: pd.DataFrame,
    unsup: dict[str, Any],
    include_w11_w12: bool = True,
    n_pca_for_trees: int = 8,
) -> tuple[np.ndarray, list[str]]:
    """Build clean float32 feature matrix with optional W11 GMM soft clusters + W12 top PCs."""
    d_h = _add_diurnal_harmonics(df)
    stn_aug = unsup["stn_aug"]
    gmm_cols = unsup["gmm_cols"]
    st_take = CORE_STATION_COLS + (gmm_cols + ["km_cluster"] if include_w11_w12 else [])
    joined = d_h.join(stn_aug.set_index("station_id")[st_take], on="station_id")

    base_cols = CORE_HOURLY_COLS + CORE_STATION_COLS
    X_base = joined[base_cols].to_numpy(dtype=np.float64)
    if not include_w11_w12:
        return X_base.astype(np.float32), list(base_cols)

    Z_pca = (X_base - unsup["pca_mu"]) / unsup["pca_sd"]
    n_pc = min(n_pca_for_trees, unsup["eigvecs"].shape[1])
    X_pcs = Z_pca @ unsup["eigvecs"][:, :n_pc]
    X_gmm = joined[gmm_cols + ["km_cluster"]].to_numpy(dtype=np.float64)
    X_full = np.hstack([X_base, X_gmm, X_pcs]).astype(np.float32)
    names = list(base_cols) + list(gmm_cols) + ["km_cluster"] + [f"W12_PC{k+1}" for k in range(n_pc)]
    return X_full, names


def compute_pca_scores(df: pd.DataFrame, unsup: dict[str, Any], q: int) -> np.ndarray:
    d_h = _add_diurnal_harmonics(df)
    joined = d_h.join(unsup["stn_aug"].set_index("station_id")[CORE_STATION_COLS], on="station_id")
    X_base = joined[unsup["pca_input_cols"]].to_numpy(dtype=np.float64)
    Z_pca = (X_base - unsup["pca_mu"]) / unsup["pca_sd"]
    return Z_pca @ unsup["eigvecs"][:, :q]


# ---------------------------------------------------------------------------
# 2. Quantizer & Fast Vectorized Histogram CART / Bagging / Random Forest
# ---------------------------------------------------------------------------

def quantize_features(
    X_tr: np.ndarray, X_list: list[np.ndarray], n_bins: int = 32
) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
    N, F = X_tr.shape
    edges_list: list[np.ndarray] = []
    B_tr = np.zeros((N, F), dtype=np.uint8)
    B_others = [np.zeros((X.shape[0], F), dtype=np.uint8) for X in X_list]
    for j in range(F):
        col = X_tr[:, j]
        uniq = np.unique(col)
        if len(uniq) <= n_bins:
            edges = (uniq[:-1] + uniq[1:]) / 2.0 if len(uniq) > 1 else np.array([], dtype=np.float32)
        else:
            qs = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
            edges = np.unique(np.quantile(col, qs).astype(np.float32))
        edges_list.append(edges)
        B_tr[:, j] = np.searchsorted(edges, col).astype(np.uint8)
        for k, Xo in enumerate(X_list):
            B_others[k][:, j] = np.searchsorted(edges, Xo[:, j]).astype(np.uint8)
    return B_tr, B_others, edges_list


class _TreeNode:
    __slots__ = ("feat", "thresh", "val", "left", "right")
    def __init__(self, val: float = 0.0):
        self.feat: int = -1
        self.thresh: int = -1
        self.val: float = val
        self.left: _TreeNode | None = None
        self.right: _TreeNode | None = None


def _fit_single_hist_tree(
    B_T: np.ndarray,
    num_vec: np.ndarray,
    den_vec: np.ndarray,
    nb_per_feat: np.ndarray,
    row_idx: np.ndarray,
    max_depth: int,
    mtry: int,
    min_leaf_den: float,
    reg_lambda: float,
    val_clip: tuple[float, float],
    min_gain: float,
    seed: int,
    residual_sign: float = 1.0,  # +1 for direct rate S_y/W, -1 for Newton step -G/(H+lam)
) -> tuple[_TreeNode, np.ndarray]:
    """
    Ultra-fast vectorized Histogram CART tree using feature-major B_T (F, N) for
    cache-friendly contiguous gathers. Supports both:
      - Standalone exposure-weighted SSE/Poisson rate tree (num=y, den=exp, sign=+1)
      - Hybrid P3 Poisson Newton log-residual tree (num=g=w*(mu-y), den=h=w*mu, sign=-1)
    Returns (root_node, mdi_gain_per_feature).
    """
    rng = np.random.default_rng(seed)
    F = B_T.shape[0]
    mdi = np.zeros(F, dtype=np.float64)

    def _build(idx: np.ndarray, depth: int) -> _TreeNode:
        s_sub = num_vec[idx]
        w_sub = den_vec[idx]
        S_tot = float(s_sub.sum())
        W_tot = float(w_sub.sum())
        raw_val = residual_sign * S_tot / max(W_tot + reg_lambda, 1e-12)
        node = _TreeNode(val=float(np.clip(raw_val, val_clip[0], val_clip[1])))
        if depth >= max_depth or W_tot < 2.0 * min_leaf_den or len(idx) < 120:
            return node

        parent_score = (S_tot * S_tot) / max(W_tot + reg_lambda, 1e-12)
        best_gain = 0.0
        best_f = -1
        best_b = -1

        feat_cand = np.arange(F) if mtry >= F else rng.choice(F, size=mtry, replace=False)

        for j in feat_cand:
            nb = int(nb_per_feat[j])
            if nb <= 1:
                continue
            bj = B_T[j, idx]
            hs = np.bincount(bj, weights=s_sub, minlength=nb)
            hw = np.bincount(bj, weights=w_sub, minlength=nb)
            cs = np.cumsum(hs)[:-1]
            cw = np.cumsum(hw)[:-1]
            rs = S_tot - cs
            rw = W_tot - cw
            valid = (cw >= min_leaf_den) & (rw >= min_leaf_den)
            if not np.any(valid):
                continue
            gains = (cs * cs) / (cw + reg_lambda) + (rs * rs) / (rw + reg_lambda) - parent_score
            gains = np.where(valid, gains, -1.0)
            b_i = int(np.argmax(gains))
            if gains[b_i] > best_gain:
                best_gain = float(gains[b_i])
                best_f = int(j)
                best_b = b_i

        if best_f < 0 or best_gain < min_gain:
            return node

        mdi[best_f] += best_gain
        node.feat = best_f
        node.thresh = best_b
        ml = B_T[best_f, idx] <= best_b
        node.left = _build(idx[ml], depth + 1)
        node.right = _build(idx[~ml], depth + 1)
        return node

    root = _build(row_idx, 0)
    return root, mdi


def _predict_single_tree(root: _TreeNode, B_T: np.ndarray) -> np.ndarray:
    out = np.empty(B_T.shape[1], dtype=np.float64)
    stack = [(root, np.arange(B_T.shape[1], dtype=np.int32))]
    while stack:
        nd, ix = stack.pop()
        if nd.feat < 0:
            out[ix] = nd.val
        else:
            ml = B_T[nd.feat, ix] <= nd.thresh
            if np.any(ml):
                stack.append((nd.left, ix[ml]))
            if np.any(~ml):
                stack.append((nd.right, ix[~ml]))
    return out


def fit_forest_ensemble(
    B_tr: np.ndarray,
    B_evals: list[np.ndarray],
    num_vec: np.ndarray,
    den_vec: np.ndarray,
    nb_per_feat: np.ndarray,
    y_tr: np.ndarray,
    exp_tr: np.ndarray,
    n_trees: int,
    max_depth: int,
    mtry: int,
    min_leaf_den: float,
    reg_lambda: float,
    val_clip: tuple[float, float],
    min_gain: float,
    residual_sign: float = 1.0,
    anchor_tr: np.ndarray | None = None,
    shrink_eta: float = 1.0,
    compute_mda: bool = False,
    seed: int = 42,
    n_workers: int = 6,
    max_boot_samples: int = 300000,
) -> dict[str, Any]:
    """
    Breiman Bagging (mtry=F) or Random Forest (mtry<F) with exact OOB error,
    exact MDI (weighted impurity decrease), and optional exact MDA (OOB permutation)!
    Uses feature-major B_T (F, N) for ~4x faster cache-local splits & predictions.
    """
    N, F = B_tr.shape
    B_T_tr = np.ascontiguousarray(B_tr.T)
    B_T_evals = [np.ascontiguousarray(Be.T) for Be in B_evals]
    rng_master = np.random.default_rng(seed)
    tree_seeds = rng_master.integers(1, 10**7, size=n_trees).tolist()
    n_boot = N if n_trees == 1 else min(N, max_boot_samples)

    boot_indices: list[np.ndarray] = []
    oob_indices: list[np.ndarray] = []
    for b in range(n_trees):
        rb = np.random.default_rng(tree_seeds[b])
        if n_trees == 1:
            b_idx = np.arange(N, dtype=np.int32)
            oob_i = np.empty(0, dtype=np.int32)
        else:
            b_idx = rb.integers(0, N, size=n_boot, dtype=np.int32)
            in_bag = np.zeros(N, dtype=bool)
            in_bag[b_idx] = True
            oob_i = np.flatnonzero(~in_bag).astype(np.int32)
        boot_indices.append(b_idx)
        oob_indices.append(oob_i)

    def _run_tree(b: int):
        root, mdi = _fit_single_hist_tree(
            B_T_tr, num_vec, den_vec, nb_per_feat, boot_indices[b],
            max_depth=max_depth, mtry=mtry, min_leaf_den=min_leaf_den,
            reg_lambda=reg_lambda, val_clip=val_clip, min_gain=min_gain,
            seed=tree_seeds[b] + 999, residual_sign=residual_sign,
        )
        p_tr_b = _predict_single_tree(root, B_T_tr)
        p_ev_b = [_predict_single_tree(root, BeT) for BeT in B_T_evals]
        return root, mdi, p_tr_b, p_ev_b

    if n_trees == 1 or n_workers <= 1:
        res_list = [_run_tree(b) for b in range(n_trees)]
    else:
        with ThreadPoolExecutor(max_workers=min(n_workers, n_trees)) as ex:
            res_list = list(ex.map(_run_tree, range(n_trees)))

    roots = [r[0] for r in res_list]
    mdi_tot = np.sum([r[1] for r in res_list], axis=0) / max(n_trees, 1)
    pred_tr_raw = np.mean([r[2] for r in res_list], axis=0)
    preds_eval = [np.mean([r[3][k] for r in res_list], axis=0) for k in range(len(B_evals))]

    # Exact OOB evaluation
    oob_wrmse = np.nan
    oob_mse = np.nan
    mda_vals = np.zeros(F, dtype=np.float64)
    if n_trees > 1:
        oob_sum = np.zeros(N, dtype=np.float64)
        oob_cnt = np.zeros(N, dtype=np.float64)
        for b in range(n_trees):
            oi = oob_indices[b]
            if len(oi) > 0:
                oob_sum[oi] += res_list[b][2][oi]
                oob_cnt[oi] += 1.0
        has_oob = oob_cnt > 0
        oob_raw = np.zeros(N, dtype=np.float64)
        oob_raw[has_oob] = oob_sum[has_oob] / oob_cnt[has_oob]
        if anchor_tr is not None:
            oob_rate = anchor_tr * np.exp(np.clip(shrink_eta * oob_raw, -2.0, 2.0))
        else:
            oob_rate = np.clip(oob_raw, 0.0, 500.0)
        obs_r = y_tr[has_oob] / exp_tr[has_oob]
        w_o = exp_tr[has_oob]
        base_oob_wmse = float(np.sum(w_o * (obs_r - oob_rate[has_oob]) ** 2) / np.sum(w_o))
        oob_wrmse = math.sqrt(base_oob_wmse)
        oob_mse = float(np.mean((y_tr[has_oob] - oob_rate[has_oob] * exp_tr[has_oob]) ** 2))

        if compute_mda:
            rng_p = np.random.default_rng(seed + 7777)
            n_t_mda = min(n_trees, 8)
            eval_sub_idx = np.flatnonzero(has_oob)
            if len(eval_sub_idx) > 35000:
                eval_sub_idx = rng_p.choice(eval_sub_idx, size=35000, replace=False)
                eval_sub_idx.sort()
            B_T_sub = np.ascontiguousarray(B_T_tr[:, eval_sub_idx])
            y_sub = y_tr[eval_sub_idx]
            e_sub = exp_tr[eval_sub_idx]
            obs_sub = y_sub / e_sub
            anc_sub = anchor_tr[eval_sub_idx] if anchor_tr is not None else None

            p_base_arr = np.mean([_predict_single_tree(roots[b], B_T_sub) for b in range(n_t_mda)], axis=0)
            r_base = anc_sub * np.exp(np.clip(shrink_eta * p_base_arr, -2.0, 2.0)) if anc_sub is not None else np.clip(p_base_arr, 0.0, 500.0)
            wmse_base = float(np.sum(e_sub * (obs_sub - r_base) ** 2) / np.sum(e_sub))

            active_feats = np.flatnonzero(mdi_tot > 0.0)
            for j in active_feats:
                orig_row = B_T_sub[j].copy()
                B_T_sub[j] = orig_row[rng_p.permutation(len(orig_row))]
                p_perm = np.mean([_predict_single_tree(roots[b], B_T_sub) for b in range(n_t_mda)], axis=0)
                r_perm = anc_sub * np.exp(np.clip(shrink_eta * p_perm, -2.0, 2.0)) if anc_sub is not None else np.clip(p_perm, 0.0, 500.0)
                wmse_perm = float(np.sum(e_sub * (obs_sub - r_perm) ** 2) / np.sum(e_sub))
                mda_vals[j] = max(0.0, wmse_perm - wmse_base)
                B_T_sub[j] = orig_row

    return {
        "pred_tr_raw": pred_tr_raw,
        "preds_eval": preds_eval,
        "oob_wrmse": oob_wrmse,
        "oob_mse": oob_mse,
        "mdi": mdi_tot,
        "mda": mda_vals,
    }


# ---------------------------------------------------------------------------
# 3. Mode A1: Exposure-Weighted Linear / Ridge OLS with Exact FWL FE Absorption
# ---------------------------------------------------------------------------

def fit_predict_ols_fe_ridge(
    tr_df: pd.DataFrame,
    eval_dfs: list[pd.DataFrame],
    unsup: dict[str, Any],
    y_col: str,
    exp_col: str,
    ridge_lam: float = 50.0,
) -> dict[str, Any]:
    """
    W1-W2 Exposure-Weighted Linear Ridge Regression on rate r = y / exp with
    exact station_hour_wd Fixed Effects (Frisch-Waugh-Lovell weighted demeaning).
    Demonstrates linear-rate OLS structural limitations (negative raw predictions,
    additive instead of multiplicative weather/academic scaling).
    """
    X_tr, fnames = build_ml_feature_matrix(tr_df, unsup, include_w11_w12=True, n_pca_for_trees=8)
    # Remove purely station-static columns (collinear with station_hour_wd FE) & hour harmonics
    keep_cols = [c for c in fnames if c not in CORE_STATION_COLS and c not in ("hour", "sin_hr1", "cos_hr1", "sin_hr2", "cos_hr2", "weekday", "km_cluster") and not c.startswith("gmm_p")]
    k_idx = [fnames.index(c) for c in keep_cols]
    X = X_tr[:, k_idx].astype(np.float64)
    mu_x = X.mean(axis=0, keepdims=True)
    sd_x = np.maximum(X.std(axis=0, keepdims=True), 1e-6)
    X = (X - mu_x) / sd_x

    y = tr_df[y_col].to_numpy(dtype=np.float64)
    w = tr_df[exp_col].to_numpy(dtype=np.float64)
    r = y / w

    fe_key = be._make_fe_key(tr_df, "station_hour_wd")
    fe_cats, g_idx = np.unique(fe_key.to_numpy(), return_inverse=True)
    G = len(fe_cats)
    N, K = X.shape

    # Exact weighted group means for FWL demeaning
    w_g = np.bincount(g_idx, weights=w, minlength=G)
    r_g = np.bincount(g_idx, weights=w * r, minlength=G) / np.maximum(w_g, 1e-12)
    r_dm = r - r_g[g_idx]

    X_g = np.zeros((G, K), dtype=np.float64)
    for j in range(K):
        X_g[:, j] = np.bincount(g_idx, weights=w * X[:, j], minlength=G) / np.maximum(w_g, 1e-12)
    X_dm = X - X_g[g_idx]

    # Solve (X_dm^T W X_dm + lam I) beta = X_dm^T W r_dm
    WX = X_dm * w[:, None]
    A = X_dm.T @ WX + ridge_lam * np.eye(K)
    b = WX.T @ r_dm
    beta = np.linalg.solve(A, b)
    alpha_g = r_g - X_g @ beta
    alpha_map = dict(zip(fe_cats, alpha_g))

    # Build 48-slot station_hour_wd matrix for 320m geo-interpolation on cold-start stations
    station_order = sorted(tr_df["station_id"].unique().tolist())
    glob_r = float(y.sum() / w.sum())
    hw_mat = np.full((len(station_order), 48), glob_r, dtype=np.float64)
    for si, sid in enumerate(station_order):
        for h in range(24):
            for wv in (0, 1):
                pk = f"{sid}_{h:02d}_{wv}"
                if pk in alpha_map:
                    hw_mat[si, h + 24 * wv] = alpha_map[pk]
    tr_sids = set(station_order)

    def _pred(d_in: pd.DataFrame) -> tuple[np.ndarray, float]:
        Xi_full, _ = build_ml_feature_matrix(d_in, unsup, include_w11_w12=True, n_pca_for_trees=8)
        Xi = (Xi_full[:, k_idx].astype(np.float64) - mu_x) / sd_x
        lin = Xi @ beta
        fk = be._make_fe_key(d_in, "station_hour_wd")
        av = fk.map(alpha_map).to_numpy(dtype=np.float64, copy=True)
        miss = np.isnan(av)
        if np.any(miss):
            m_idx = np.flatnonzero(miss)
            cold_sids = sorted([s for s in d_in["station_id"].iloc[m_idx].unique().tolist() if s not in tr_sids])
            c_map: dict[str, np.ndarray] = {}
            if cold_sids:
                W_c = be._cold_start_geo_weights(unsup["stn_aug"], cold_sids, station_order, length_scale_m=320.0)
                cold_hw = W_c @ hw_mat
                c_map = {cs: cold_hw[i] for i, cs in enumerate(cold_sids)}
            hrs_m = d_in["hour"].iloc[m_idx].to_numpy(dtype=np.int32)
            wds_m = d_in["weekday"].iloc[m_idx].to_numpy(dtype=np.int32)
            sids_m = d_in["station_id"].iloc[m_idx].to_numpy()
            for kp, ri in enumerate(m_idx):
                av[ri] = c_map[sids_m[kp]][hrs_m[kp] + 24 * wds_m[kp]] if sids_m[kp] in c_map else glob_r
        raw_r = av + lin
        neg_pct = float(np.mean(raw_r < 0.0) * 100.0)
        return np.clip(raw_r, 1e-4, 500.0), neg_pct

    p_tr, neg_tr = _pred(tr_df)
    ev_out = [_pred(de) for de in eval_dfs]
    return {
        "K": K, "G": G,
        "pred_tr": p_tr,
        "preds_eval": [e[0] for e in ev_out],
        "neg_pred_pct_tr": neg_tr,
        "neg_pred_pct_eval0": ev_out[0][1] if ev_out else 0.0,
    }


# ---------------------------------------------------------------------------
# 4. Mode A5: W12 PCA + W11 GMM Soft Cluster -> Poisson QMLE with FE
# ---------------------------------------------------------------------------

def fit_predict_pca_gmm_glm(
    tr_df: pd.DataFrame,
    eval_dfs: list[pd.DataFrame],
    unsup: dict[str, Any],
    y_col: str,
    exp_col: str,
    recency_hl: float = 60.0,
    zero_fe_floor: float = 1e-4,
) -> dict[str, Any]:
    """W12 PCA (q_90 components) + W11 GMM soft clusters x key regimes -> Poisson QMLE."""
    q = unsup["q_use"]
    gmm_cols = unsup["gmm_cols"]
    K_gmm = len(gmm_cols)

    def _design(d_in: pd.DataFrame) -> np.ndarray:
        pcs = compute_pca_scores(d_in, unsup, q)
        g_mat = d_in.join(unsup["stn_aug"].set_index("station_id")[gmm_cols], on="station_id")[gmm_cols].to_numpy(dtype=np.float64)
        # Interact GMM soft responsibilities (K-1 non-collinear) with core regimes: semester, rain, AM/PM weekday
        g_sub = g_mat[:, : max(K_gmm - 1, 1)]
        hr = d_in["hour"].to_numpy()
        wd = d_in["weekday"].to_numpy(dtype=np.float64)
        sem = d_in["semester_raw"].to_numpy(dtype=np.float64)
        rain = d_in["log1p_Precip"].to_numpy(dtype=np.float64)
        am = ((hr >= 7) & (hr <= 11)).astype(np.float64) * wd
        pm = ((hr >= 16) & (hr <= 20)).astype(np.float64) * wd
        inter = np.hstack([
            g_sub * sem[:, None],
            g_sub * (sem * am)[:, None],
            g_sub * (sem * pm)[:, None],
            g_sub * rain[:, None],
        ])
        return np.hstack([pcs, inter])

    tr = tr_df.copy()
    tr["fe_key"] = be._make_fe_key(tr, "station_hour_wd")
    fe_sum = tr.groupby("fe_key")[y_col].transform("sum")
    zero_fe = set(tr.loc[fe_sum == 0, "fe_key"].unique())
    est = tr[fe_sum > 0].reset_index(drop=True)
    fe_cats, g_idx = np.unique(est["fe_key"].to_numpy(), return_inverse=True)
    G, N = len(fe_cats), len(est)
    Z = sparse.csc_matrix((np.ones(N), (np.arange(N), g_idx)), shape=(N, G))
    y = est[y_col].to_numpy(dtype=np.float64)
    off = np.log(est[exp_col].to_numpy(dtype=np.float64))

    d_max = float(est["days_from_2024_01_01"].max())
    age = d_max - est["days_from_2024_01_01"].to_numpy(dtype=np.float64)
    obs_w = np.exp(-np.log(2.0) * age / recency_hl)
    obs_w = obs_w * (len(obs_w) / np.sum(obs_w))

    X_est = _design(est)
    K = X_est.shape[1]
    X_sp = sparse.csc_matrix(X_est)
    P_th = np.eye(K) * 1.0
    theta, psi, _, _, _ = be.fit_penalized_glm_fe_core(
        y, X_sp, off, g_idx, G, 0.0, Z=Z, P_theta=P_th, obs_w=obs_w, max_iter=35, tol=1e-7
    )
    psi_map = dict(zip(fe_cats, psi))
    station_order = sorted(tr["station_id"].unique().tolist())
    glob_fb = math.log(max(tr[y_col].sum(), 1e-6) / max(tr[exp_col].sum(), 1e-6))
    hw_mat = np.full((len(station_order), 48), glob_fb, dtype=np.float64)
    for si, sid in enumerate(station_order):
        for h in range(24):
            for wv in (0, 1):
                pk = f"{sid}_{h:02d}_{wv}"
                if pk in psi_map:
                    hw_mat[si, h + 24 * wv] = psi_map[pk]
    tr_sids = set(station_order)

    def _pred(d_in: pd.DataFrame) -> np.ndarray:
        lin = _design(d_in) @ theta
        fk = be._make_fe_key(d_in, "station_hour_wd")
        is_z = fk.isin(zero_fe).to_numpy()
        pv = fk.map(psi_map).to_numpy(dtype=np.float64, copy=True)
        miss = np.isnan(pv) & (~is_z)
        if np.any(miss):
            m_idx = np.flatnonzero(miss)
            cold_sids = sorted([s for s in d_in["station_id"].iloc[m_idx].unique().tolist() if s not in tr_sids])
            c_map: dict[str, np.ndarray] = {}
            if cold_sids:
                W_c = be._cold_start_geo_weights(unsup["stn_aug"], cold_sids, station_order, length_scale_m=320.0)
                cold_hw = W_c @ hw_mat
                c_map = {cs: cold_hw[i] for i, cs in enumerate(cold_sids)}
            hrs_m = d_in["hour"].iloc[m_idx].to_numpy(dtype=np.int32)
            wds_m = d_in["weekday"].iloc[m_idx].to_numpy(dtype=np.int32)
            sids_m = d_in["station_id"].iloc[m_idx].to_numpy()
            for kp, ri in enumerate(m_idx):
                pv[ri] = c_map[sids_m[kp]][hrs_m[kp] + 24 * wds_m[kp]] if sids_m[kp] in c_map else glob_fb
        return np.where(is_z, zero_fe_floor, np.exp(np.clip(pv + lin, -20.0, 8.0)))

    return {"K": K, "G": G, "pred_tr": _pred(tr_df), "preds_eval": [_pred(de) for de in eval_dfs]}


# ---------------------------------------------------------------------------
# 5. Histogram Poisson GBDT (Enhanced with W11/W12 & multi-eval prediction)
# ---------------------------------------------------------------------------

def fit_predict_hist_pois_gbdt_multi(
    B_tr: np.ndarray,
    B_evals: list[np.ndarray],
    nb_per_feat: np.ndarray,
    tr_df: pd.DataFrame,
    y_col: str,
    exp_col: str,
    init_tr: np.ndarray,
    init_evals: list[np.ndarray],
    n_trees: int = 75,
    max_depth: int = 4,
    lr: float = 0.06,
    reg_lambda: float = 40.0,
    min_child_hess: float = 150.0,
    recency_hl: float | None = 60.0,
    subsample_frac: float = 0.65,
    colsample_frac: float = 0.70,
    seed: int = 42,
) -> dict[str, Any]:
    """Fast vectorized Exposure-Offset Histogram Poisson GBDT on any anchor (S0_BaseFE or P3)."""
    rng = np.random.default_rng(seed)
    N, F = B_tr.shape
    y = tr_df[y_col].to_numpy(dtype=np.float64)
    exp_tr = tr_df[exp_col].to_numpy(dtype=np.float64)
    off_tr = np.log(exp_tr)

    if recency_hl is not None and recency_hl > 0:
        d_max = float(tr_df["days_from_2024_01_01"].max())
        age = d_max - tr_df["days_from_2024_01_01"].to_numpy(dtype=np.float64)
        obs_w = np.exp(-np.log(2.0) * age / recency_hl)
        obs_w = obs_w * (len(obs_w) / np.sum(obs_w))
    else:
        obs_w = np.ones(N, dtype=np.float64)

    B_T_tr = np.ascontiguousarray(B_tr.T)
    B_T_evals = [np.ascontiguousarray(Be.T) for Be in B_evals]
    f_tr = np.log(np.maximum(init_tr, 1e-6))
    f_evals = [np.log(np.maximum(ie, 1e-6)) for ie in init_evals]
    act_tr = init_tr > 0.0
    act_evals = [ie > 0.0 for ie in init_evals]
    act_idx = np.flatnonzero(act_tr).astype(np.int32)
    n_sub = min(int(len(act_idx) * subsample_frac), 280000)
    mtry = max(1, int(F * colsample_frac))
    gain_tot = np.zeros(F, dtype=np.float64)

    B_T_tr_act = np.ascontiguousarray(B_T_tr[:, act_tr])
    B_T_ev_acts = [np.ascontiguousarray(B_T_evals[k][:, act_evals[k]]) for k in range(len(B_evals))]

    for t in range(n_trees):
        mu = np.exp(np.clip(off_tr + f_tr, -20.0, 12.0))
        g = obs_w * (mu - y)
        h = obs_w * mu
        sub_ix = rng.choice(act_idx, size=min(n_sub, len(act_idx)), replace=False)
        root, mdi_t = _fit_single_hist_tree(
            B_T_tr, g, h, nb_per_feat, sub_ix,
            max_depth=max_depth, mtry=mtry, min_leaf_den=min_child_hess,
            reg_lambda=reg_lambda, val_clip=(-1.0, 1.0), min_gain=10.0,
            seed=seed + t * 17, residual_sign=-1.0,
        )
        gain_tot += mdi_t
        f_tr[act_tr] += lr * _predict_single_tree(root, B_T_tr_act)
        for k in range(len(B_evals)):
            f_evals[k][act_evals[k]] += lr * _predict_single_tree(root, B_T_ev_acts[k])

    pred_tr = np.where(act_tr, np.exp(np.clip(f_tr, -15.0, 6.0)), 1e-4)
    preds_eval = [np.where(act_evals[k], np.exp(np.clip(f_evals[k], -15.0, 6.0)), 1e-4) for k in range(len(B_evals))]
    return {"K": n_trees, "pred_tr": pred_tr, "preds_eval": preds_eval, "feat_gain": gain_tot}


# ---------------------------------------------------------------------------
# 6. PyTorch SpatioTemporalNet (Standalone EmbedNet & Bounded 0.7*tanh Residual)
# ---------------------------------------------------------------------------

def fit_predict_pytorch_multi(
    tr_df: pd.DataFrame,
    eval_dfs: list[pd.DataFrame],
    unsup: dict[str, Any],
    y_col: str,
    exp_col: str,
    init_tr: np.ndarray | None = None,
    init_evals: list[np.ndarray] | None = None,
    epochs: int = 10,
    batch_size: int = 8192,
    lr: float = 3e-3,
    weight_decay: float = 1e-3,
    recency_hl: float | None = 60.0,
    seed: int = 42,
) -> dict[str, Any]:
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(4)

    station_order = sorted(tr_df["station_id"].unique().tolist())
    sid_to_i = {s: i for i, s in enumerate(station_order)}
    n_st = len(station_order)

    X_tr_raw, _ = build_ml_feature_matrix(tr_df, unsup, include_w11_w12=True, n_pca_for_trees=8)
    X_ev_raws = [build_ml_feature_matrix(de, unsup, include_w11_w12=True, n_pca_for_trees=8)[0] for de in eval_dfs]
    mu_x = X_tr_raw.mean(axis=0, keepdims=True)
    sd_x = np.maximum(X_tr_raw.std(axis=0, keepdims=True), 1e-6)
    X_tr = np.ascontiguousarray(((X_tr_raw - mu_x) / sd_x).astype(np.float32))
    X_evs = [np.ascontiguousarray(((Xe - mu_x) / sd_x).astype(np.float32)) for Xe in X_ev_raws]

    st_tr = tr_df["station_id"].map(sid_to_i).to_numpy(dtype=np.int64, copy=True)
    hr_tr = tr_df["hour"].to_numpy(dtype=np.int64, copy=True)
    dw_tr = (tr_df["day_of_week"].to_numpy(dtype=np.int64, copy=True) - 1)
    wd_tr = tr_df["weekday"].to_numpy(dtype=np.int64, copy=True)

    # Collect any unseen cold-start stations across all eval_dfs
    cold_set: set[str] = set()
    for de in eval_dfs:
        for s in de["station_id"].unique().tolist():
            if s not in sid_to_i:
                cold_set.add(s)
    cold_sids = sorted(cold_set)
    full_map = dict(sid_to_i)
    for ci, cs in enumerate(cold_sids):
        full_map[cs] = n_st + ci
    cold_W = be._cold_start_geo_weights(unsup["stn_aug"], cold_sids, station_order, length_scale_m=320.0) if cold_sids else None

    y_tr = tr_df[y_col].to_numpy(dtype=np.float32, copy=True)
    off_tr = np.log(tr_df[exp_col].to_numpy(dtype=np.float32, copy=True))
    is_res = init_tr is not None
    base_tr = np.log(np.maximum(init_tr, 1e-6)).astype(np.float32) if is_res else np.zeros(len(tr_df), dtype=np.float32)

    if recency_hl is not None and recency_hl > 0:
        d_max = float(tr_df["days_from_2024_01_01"].max())
        age = d_max - tr_df["days_from_2024_01_01"].to_numpy(dtype=np.float32, copy=True)
        w_tr = np.exp(-math.log(2.0) * age / recency_hl).astype(np.float32)
        w_tr = w_tr * (len(w_tr) / float(w_tr.sum()))
    else:
        w_tr = np.ones(len(tr_df), dtype=np.float32)

    class SpatioTemporalNet(nn.Module):
        def __init__(self, n_stations: int, n_cont: int, residual_mode: bool):
            super().__init__()
            self.residual_mode = residual_mode
            self.emb_st = nn.Embedding(n_stations, 16)
            self.emb_hr = nn.Embedding(24, 10)
            self.emb_dw = nn.Embedding(7, 4)
            self.st_hr_u = nn.Embedding(n_stations, 12)
            self.hr_wd_v = nn.Embedding(48, 12)
            in_dim = 16 + 10 + 4 + n_cont
            hidden = 96 if not residual_mode else 64
            self.net = nn.Sequential(
                nn.Linear(in_dim, hidden),
                nn.LayerNorm(hidden),
                nn.SiLU(),
                nn.Dropout(0.18 if residual_mode else 0.10),
                nn.Linear(hidden, hidden),
                nn.LayerNorm(hidden),
                nn.SiLU(),
                nn.Dropout(0.18 if residual_mode else 0.10),
                nn.Linear(hidden, 1),
            )
            if residual_mode:
                nn.init.zeros_(self.net[-1].weight)
                nn.init.zeros_(self.net[-1].bias)

        def forward(self, st, hr, dw, wd, x):
            h_in = torch.cat([self.emb_st(st), self.emb_hr(hr), self.emb_dw(dw), x], dim=-1)
            out = self.net(h_in).squeeze(-1)
            if not self.residual_mode:
                hw = hr + 24 * wd
                out = out + (self.st_hr_u(st) * self.hr_wd_v(hw)).sum(dim=-1)
            else:
                out = 0.7 * torch.tanh(out)
            return out

    model = SpatioTemporalNet(n_st, X_tr.shape[1], is_res)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    t_st = torch.from_numpy(st_tr)
    t_hr = torch.from_numpy(hr_tr)
    t_dw = torch.from_numpy(dw_tr)
    t_wd = torch.from_numpy(wd_tr)
    t_x = torch.from_numpy(X_tr)
    t_y = torch.from_numpy(y_tr)
    t_off = torch.from_numpy(off_tr + base_tr)
    t_w = torch.from_numpy(w_tr)
    N = len(tr_df)

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(N)
        for s0 in range(0, N, batch_size):
            b = perm[s0 : s0 + batch_size]
            opt.zero_grad(set_to_none=True)
            eta_res = model(t_st[b], t_hr[b], t_dw[b], t_wd[b], t_x[b])
            eta = torch.clamp(t_off[b] + eta_res, -18.0, 12.0)
            mu = torch.exp(eta)
            nll = mu - t_y[b] * eta
            loss = (t_w[b] * nll).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()

    model.eval()
    n_params = int(sum(p.numel() for p in model.parameters()))

    # Extend embeddings via continuous 320m geo-interpolation for any unseen cold-start stations
    if cold_sids and cold_W is not None:
        with torch.no_grad():
            W_t = torch.from_numpy(cold_W.astype(np.float32))
            for attr_name in ("emb_st", "st_hr_u"):
                old_e = getattr(model, attr_name)
                w_tr_e = old_e.weight.data[:n_st]
                new_e = nn.Embedding(n_st + len(cold_sids), old_e.embedding_dim)
                new_e.weight.data[:n_st] = w_tr_e
                new_e.weight.data[n_st:] = W_t @ w_tr_e
                setattr(model, attr_name, new_e)

    def _pred_one(df_in: pd.DataFrame, X_in: np.ndarray, base_in: np.ndarray) -> np.ndarray:
        st_a = df_in["station_id"].map(full_map).to_numpy(dtype=np.int64, copy=True)
        hr_a = df_in["hour"].to_numpy(dtype=np.int64, copy=True)
        dw_a = (df_in["day_of_week"].to_numpy(dtype=np.int64, copy=True) - 1)
        wd_a = df_in["weekday"].to_numpy(dtype=np.int64, copy=True)
        out = np.empty(len(df_in), dtype=np.float64)
        with torch.no_grad():
            for s0 in range(0, len(df_in), 32768):
                s1 = min(s0 + 32768, len(df_in))
                eta_r = model(
                    torch.from_numpy(st_a[s0:s1]),
                    torch.from_numpy(hr_a[s0:s1]),
                    torch.from_numpy(dw_a[s0:s1]),
                    torch.from_numpy(wd_a[s0:s1]),
                    torch.from_numpy(X_in[s0:s1]),
                ).numpy()
                out[s0:s1] = np.exp(np.clip(base_in[s0:s1] + eta_r, -15.0, 6.0))
        return out

    pred_tr = _pred_one(tr_df, X_tr, base_tr)
    preds_eval = []
    for k, de in enumerate(eval_dfs):
        bk = np.log(np.maximum(init_evals[k], 1e-6)).astype(np.float32) if (is_res and init_evals is not None) else np.zeros(len(de), dtype=np.float32)
        preds_eval.append(_pred_one(de, X_evs[k], bk))

    return {"K": n_params, "pred_tr": pred_tr, "preds_eval": preds_eval}


# ---------------------------------------------------------------------------
# 7. Exact S0_BaseFE Anchor (Pure station_hour_wd Empirical Rate + Geo Cold-Start)
# ---------------------------------------------------------------------------

def fit_predict_s0_base_fe(
    tr_df: pd.DataFrame,
    eval_dfs: list[pd.DataFrame],
    stn_df: pd.DataFrame,
    y_col: str,
    exp_col: str,
    recency_hl: float = 60.0,
    zero_fe_floor: float = 1e-4,
) -> dict[str, Any]:
    d_max = float(tr_df["days_from_2024_01_01"].max())
    age = d_max - tr_df["days_from_2024_01_01"].to_numpy(dtype=np.float64)
    ow = np.exp(-np.log(2.0) * age / recency_hl)

    tmp = pd.DataFrame({
        "fk": be._make_fe_key(tr_df, "station_hour_wd").to_numpy(),
        "wy": ow * tr_df[y_col].to_numpy(dtype=np.float64),
        "we": ow * tr_df[exp_col].to_numpy(dtype=np.float64),
        "y": tr_df[y_col].to_numpy(dtype=np.float64),
    })
    agg = tmp.groupby("fk").sum()
    zero_fe = set(agg.index[agg["y"] == 0.0].tolist())
    rate_map = (agg["wy"] / np.maximum(agg["we"], 1e-6)).to_dict()
    G = int((agg["y"] > 0.0).sum())

    station_order = sorted(tr_df["station_id"].unique().tolist())
    glob_r = float(agg["wy"].sum() / max(agg["we"].sum(), 1e-6))
    hw_mat = np.full((len(station_order), 48), math.log(max(glob_r, zero_fe_floor)), dtype=np.float64)
    for si, sid in enumerate(station_order):
        for h in range(24):
            for wv in (0, 1):
                pk = f"{sid}_{h:02d}_{wv}"
                if pk in rate_map and rate_map[pk] > 0:
                    hw_mat[si, h + 24 * wv] = math.log(max(rate_map[pk], zero_fe_floor))
    tr_sids = set(station_order)

    def _pred(d_in: pd.DataFrame) -> np.ndarray:
        fk = be._make_fe_key(d_in, "station_hour_wd")
        is_z = fk.isin(zero_fe).to_numpy()
        rv = fk.map(rate_map).to_numpy(dtype=np.float64, copy=True)
        miss = np.isnan(rv) & (~is_z)
        if np.any(miss):
            m_idx = np.flatnonzero(miss)
            cold_sids = sorted([s for s in d_in["station_id"].iloc[m_idx].unique().tolist() if s not in tr_sids])
            c_map: dict[str, np.ndarray] = {}
            if cold_sids:
                W_c = be._cold_start_geo_weights(stn_df, cold_sids, station_order, length_scale_m=320.0)
                cold_hw = np.exp(W_c @ hw_mat)
                c_map = {cs: cold_hw[i] for i, cs in enumerate(cold_sids)}
            hrs_m = d_in["hour"].iloc[m_idx].to_numpy(dtype=np.int32)
            wds_m = d_in["weekday"].iloc[m_idx].to_numpy(dtype=np.int32)
            sids_m = d_in["station_id"].iloc[m_idx].to_numpy()
            for kp, ri in enumerate(m_idx):
                rv[ri] = c_map[sids_m[kp]][hrs_m[kp] + 24 * wds_m[kp]] if sids_m[kp] in c_map else glob_r
        return np.where(is_z, zero_fe_floor, np.maximum(rv, zero_fe_floor))

    return {"G": G, "pred_tr": _pred(tr_df), "preds_eval": [_pred(de) for de in eval_dfs]}


# ---------------------------------------------------------------------------
# 8. Daily Paired Diebold-Mariano HAC Test (Newey-West Bartlett lag=7)
# ---------------------------------------------------------------------------

def diebold_mariano_daily_hac(
    df: pd.DataFrame,
    y_col: str,
    exp_col: str,
    pred_cand: np.ndarray,
    pred_ref: np.ndarray,
    max_lag: int = 7,
) -> tuple[float, float]:
    """
    Two-sided daily paired Diebold-Mariano HAC test on daily exposure-weighted MSE.
    Negative z => candidate has LOWER loss (beats reference); Positive z => worse than ref.
    """
    y = df[y_col].to_numpy(dtype=np.float64)
    exp = df[exp_col].to_numpy(dtype=np.float64)
    obs = y / exp
    e_c = exp * (obs - pred_cand) ** 2
    e_r = exp * (obs - pred_ref) ** 2

    day_df = pd.DataFrame({"date": df["date"].to_numpy(), "ec": e_c, "er": e_r, "exp": exp}).groupby("date", sort=True).sum()
    L_c = day_df["ec"].to_numpy() / np.maximum(day_df["exp"].to_numpy(), 1e-12)
    L_r = day_df["er"].to_numpy() / np.maximum(day_df["exp"].to_numpy(), 1e-12)
    d = L_c - L_r
    T = len(d)
    if T < 10:
        return 0.0, 1.0
    d_bar = float(np.mean(d))
    dc = d - d_bar
    gamma0 = float(np.dot(dc, dc) / T)
    hac = gamma0
    for lag in range(1, min(max_lag, T - 1) + 1):
        w_b = 1.0 - lag / (max_lag + 1.0)
        g_l = float(np.dot(dc[lag:], dc[:-lag]) / T)
        hac += 2.0 * w_b * g_l
    se = math.sqrt(max(hac / T, 1e-24))
    if se <= 1e-15 or abs(d_bar) <= 1e-15:
        return 0.0, 1.0
    z = d_bar / se
    p = float(2.0 * (1.0 - stats.norm.cdf(abs(z))))
    return float(z), p


# ---------------------------------------------------------------------------
# 9. Master Pipeline Execution
# ---------------------------------------------------------------------------

def _pack_comparison_row(
    side: str,
    model: str,
    mode_group: str,
    filter_track: str,
    K_val: int,
    G_val: int,
    oob_wrmse: float,
    mt_tr: dict[str, Any],
    mt_te: dict[str, Any],
    ref_p3_f5_wrmse: float,
    dm_z: float,
    dm_p: float,
) -> dict[str, Any]:
    delta_pct = (mt_te["wRMSE_rate"] / max(ref_p3_f5_wrmse, 1e-12) - 1.0) * 100.0
    return {
        "side": side,
        "model": model,
        "mode_group": mode_group,
        "filter_track": filter_track,
        "K": int(K_val),
        "G": int(G_val),
        "OOB_wRMSE": oob_wrmse,
        "TR24_wRMSE": mt_tr["wRMSE_rate"],
        "TR24_MSE_cnt": mt_tr["MSE_count"],
        "TR24_MAE_cnt": mt_tr["MAE_count"],
        "TR24_wR2": mt_tr["wR2_rate"],
        "TR24_PoisDev": mt_tr["Pois_Dev"],
        "TE25_wRMSE": mt_te["wRMSE_rate"],
        "TE25_wMAE": mt_te["wMAE_rate"],
        "TE25_wR2": mt_te["wR2_rate"],
        "TE25_MSE_cnt": mt_te["MSE_count"],
        "TE25_MAE_cnt": mt_te["MAE_count"],
        "TE25_PoisDev": mt_te["Pois_Dev"],
        "TE25_Bias_pct": mt_te["Bias_pct"],
        "TE25_Peak_wRMSE": mt_te["Peak_wRMSE"],
        "TE25_Rain_wRMSE": mt_te["Rain_wRMSE"],
        "delta_vs_P3_F5_pct": delta_pct,
        "DM_HAC_z_vs_P3_F5": dm_z,
        "DM_HAC_p_vs_P3_F5": dm_p,
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== Course ML vs Champion Statistical Benchmark Engine (Round 7) ===")

    # Load Round 6 locked 2024-Q4 tuned F5 parameters (ZERO 2025 leakage!)
    with open(SHOCK_DIR / "shock_summary.json", "r", encoding="utf-8") as f:
        r6_summary = json.load(f)
    r6_base_df = pd.read_csv(SHOCK_DIR / "shock_01_baseline_2025_oos.csv")
    f5_params_by_side = {
        s: r6_summary["tuned_params"][s]["F5_Adaptive_HQ_PG"]
        for s in ("Rent Y+", "Return Y-")
    }

    print("Loading derived datasets & augmenting strictly causal weather...")
    panel = pd.read_parquet(TEST_DIR / "derived_data" / "panel_minute_floored_2024_2025.parquet")
    panel = lab.augment_causal_weather(panel)
    panel = _add_diurnal_harmonics(panel)
    stn_raw = pd.read_csv(TEST_DIR / "derived_data" / "station_continuous_features.csv", dtype={"station_id": str})

    p24 = panel[panel["year"] == 2024]
    p24_cvtr = panel[panel["date"] <= "2024-09-30"]
    p24_q4 = panel[(panel["date"] >= "2024-10-01") & (panel["date"] <= "2024-12-31")]
    p25_all = panel[panel["year"] == 2025]
    normop_25 = p25_all[
        p25_all["is_full_normal_op"] & (~p25_all["is_tdx_blackout"]) & p25_all["has_complete_weather"]
    ].reset_index(drop=True)

    # Strictly train-only station SVD + W11 Clustering + W12 PCA (separate for CV vs Full 2024!)
    print("Fitting W11 Unsupervised Clustering (K-Means, Ward, GMM-EM) & W12 PCA strictly on 2024...")
    stn_24_base = lab.build_train_only_station_svd(p24, stn_raw, semester_only=False)
    stn_cv_base = lab.build_train_only_station_svd(p24_cvtr, stn_raw, semester_only=False)

    unsup_cv = fit_unsupervised_course_features(p24_cvtr, stn_cv_base, save_tables=False)
    unsup_24 = fit_unsupervised_course_features(p24, stn_24_base, save_tables=True)
    print(f"  Full-2024 W11 GMM optimal K*={unsup_24['K_star']} | W12 PCA q85={unsup_24['q85']}, q90={unsup_24['q90']} (q_use={unsup_24['q_use']})")

    # Master collectors
    tuning_rows: list[dict[str, Any]] = []
    cart_cv_rows: list[dict[str, Any]] = []
    rf_imp_rows: list[dict[str, Any]] = []
    grand_rows: list[dict[str, Any]] = []
    exante60_rows: list[dict[str, Any]] = []
    resilience_rows: list[dict[str, Any]] = []
    best_pred_frames: list[pd.DataFrame] = []
    summary_meta: dict[str, Any] = {
        "n_stations_total": int(panel["station_id"].nunique()),
        "n_stations_stn_features": int(stn_raw["station_id"].nunique()),
        "W11_K_star": unsup_24["K_star"],
        "W12_q85": unsup_24["q85"],
        "W12_q90": unsup_24["q90"],
        "W12_q_use": unsup_24["q_use"],
        "sides": {},
    }

    for side in ("Rent Y+", "Return Y-"):
        ts_side = time.perf_counter()
        print(f"\n==================== {side} ====================")
        y_col = "y_rent" if side == "Rent Y+" else "y_ret"
        exp_col = "exp_rent_eff" if side == "Rent Y+" else "exp_ret_eff"
        v_col = "valid_rent" if side == "Rent Y+" else "valid_ret"
        f5_prm = f5_params_by_side[side]

        # Strict splits (identical to Round 6 shock_resilience_engine.py!)
        cv_tr = p24_cvtr[p24_cvtr[v_col]].reset_index(drop=True)
        cv_sids = set(cv_tr["station_id"].unique())
        cv_val = p24_q4[p24_q4[v_col] & p24_q4["station_id"].isin(cv_sids)].reset_index(drop=True)

        tr24 = p24[p24[v_col]].reset_index(drop=True)
        common_sids = set(tr24["station_id"].unique())
        te25_common = p25_all[p25_all[v_col] & p25_all["station_id"].isin(common_sids)].reset_index(drop=True)
        te25_all = p25_all[p25_all[v_col]].reset_index(drop=True)
        normop_common = normop_25[normop_25["station_id"].isin(common_sids)].reset_index(drop=True)

        y_cvtr = cv_tr[y_col].to_numpy(dtype=np.float64)
        e_cvtr = cv_tr[exp_col].to_numpy(dtype=np.float64)
        y_tr24 = tr24[y_col].to_numpy(dtype=np.float64)
        e_tr24 = tr24[exp_col].to_numpy(dtype=np.float64)

        # Recency weights (hl=60d matching P3 champion for residual learners)
        dmax_cv = float(cv_tr["days_from_2024_01_01"].max())
        ow_cv = np.exp(-np.log(2.0) * (dmax_cv - cv_tr["days_from_2024_01_01"].to_numpy(dtype=np.float64)) / sre.CHAMP_HL)
        ow_cv *= len(ow_cv) / ow_cv.sum()
        dmax_24 = float(tr24["days_from_2024_01_01"].max())
        ow_24 = np.exp(-np.log(2.0) * (dmax_24 - tr24["days_from_2024_01_01"].to_numpy(dtype=np.float64)) / sre.CHAMP_HL)
        ow_24 *= len(ow_24) / ow_24.sum()

        # Pre-quantize ML tabular matrices (WITH W11+W12 and WITHOUT W11+W12 for ablation!)
        X_cvtr_w, feat_names = build_ml_feature_matrix(cv_tr, unsup_cv, include_w11_w12=True, n_pca_for_trees=8)
        X_cvval_w, _ = build_ml_feature_matrix(cv_val, unsup_cv, include_w11_w12=True, n_pca_for_trees=8)
        B_cvtr, [B_cvval], edges_cv = quantize_features(X_cvtr_w, [X_cvval_w], n_bins=32)
        nb_cv = np.array([len(e) + 1 for e in edges_cv], dtype=np.int32)

        X_cvtr_no, _ = build_ml_feature_matrix(cv_tr, unsup_cv, include_w11_w12=False)
        X_cvval_no, _ = build_ml_feature_matrix(cv_val, unsup_cv, include_w11_w12=False)
        B_cvtr_no, [B_cvval_no], edges_cv_no = quantize_features(X_cvtr_no, [X_cvval_no], n_bins=32)
        nb_cv_no = np.array([len(e) + 1 for e in edges_cv_no], dtype=np.int32)

        X_tr24_w, feat_names_24 = build_ml_feature_matrix(tr24, unsup_24, include_w11_w12=True, n_pca_for_trees=8)
        X_te25_w, _ = build_ml_feature_matrix(te25_common, unsup_24, include_w11_w12=True, n_pca_for_trees=8)
        X_all25_w, _ = build_ml_feature_matrix(te25_all, unsup_24, include_w11_w12=True, n_pca_for_trees=8)
        X_no25_w, _ = build_ml_feature_matrix(normop_common, unsup_24, include_w11_w12=True, n_pca_for_trees=8)
        B_tr24, [B_te25, B_all25, B_no25], edges_24 = quantize_features(
            X_tr24_w, [X_te25_w, X_all25_w, X_no25_w], n_bins=32
        )
        nb_24 = np.array([len(e) + 1 for e in edges_24], dtype=np.int32)
        F_cv = B_cvtr.shape[1]
        F_tot = B_tr24.shape[1]

        # Container for ALL models: name -> dict(mode_group, K, G, oob_wrmse, pred_tr, pred_te25, pred_all25, pred_no25, cv_val_pred)
        models_out: dict[str, dict[str, Any]] = {}

        # ===================================================================
        # 1. REFERENCE STATISTICAL MODELS: Stat_P3_Champion & Stat_M02_Baseline
        # ===================================================================
        print("  [1/6] Fitting Stat_P3_Champion (CV + Full 2024), Stat_M02_Baseline, & S0_BaseFE...")
        res_p3_cv = lab.fit_custom_poisson_fe(
            cv_tr, {"CV": cv_val}, stn_cv_base, y_col, exp_col, "P3_CV", side,
            sre.CHAMP_RAIN, sre.CHAMP_TEMP, sre.CHAMP_RHYTHM, sre.CHAMP_EVENT,
            sre.CHAMP_SPATIAL, sre.CHAMP_POLICY, recency_halflife_days=sre.CHAMP_HL,
            lam_ridge=120.0, zero_fe_floor=sre.CHAMP_ZERO_FE_FLOOR, return_preds=True,
        )
        p3_cv_tr = res_p3_cv["preds"]["TRAIN"]
        p3_cv_val = res_p3_cv["preds"]["CV_RAW"]

        res_p3_24 = lab.fit_custom_poisson_fe(
            tr24, {"COMMON": te25_common, "ALL": te25_all}, stn_24_base, y_col, exp_col,
            "Stat_P3_Champion", side,
            sre.CHAMP_RAIN, sre.CHAMP_TEMP, sre.CHAMP_RHYTHM, sre.CHAMP_EVENT,
            sre.CHAMP_SPATIAL, sre.CHAMP_POLICY, recency_halflife_days=sre.CHAMP_HL,
            lam_ridge=120.0, zero_fe_floor=sre.CHAMP_ZERO_FE_FLOOR, return_preds=True,
        )
        p3_tr24 = res_p3_24["preds"]["TRAIN"]
        p3_te25 = res_p3_24["preds"]["COMMON_RAW"]
        p3_all25 = res_p3_24["preds"]["ALL_RAW"]
        p3_no25 = lab.predict_from_state(
            res_p3_24["predict_fn_state"], normop_common, stn_24_base,
            sre.CHAMP_RAIN, sre.CHAMP_TEMP, sre.CHAMP_RHYTHM, sre.CHAMP_EVENT,
            sre.CHAMP_POLICY, lam_ridge=120.0, zero_fe_floor=sre.CHAMP_ZERO_FE_FLOOR,
        )
        models_out["Stat_P3_Champion"] = {
            "mode_group": "Statistical", "K": res_p3_24["K"], "G": res_p3_24["G"], "oob_wrmse": np.nan,
            "pred_tr": p3_tr24, "pred_te25": p3_te25, "pred_all25": p3_all25, "pred_no25": p3_no25,
            "cv_val_pred": p3_cv_val,
        }

        # Stat_M02_Baseline (W2 Poisson FE, K=76)
        res_m02_c = be.fit_and_predict_glm_spec(
            tr24, te25_common, stn_raw, y_col, exp_col, spec="M03_Baseline_Poisson_FE",
            model_name="Stat_M02_Baseline", side=side, family="poisson", return_train_preds=True,
        )
        res_m02_all = be.fit_and_predict_glm_spec(
            tr24, te25_all, stn_raw, y_col, exp_col, spec="M03_Baseline_Poisson_FE",
            model_name="Stat_M02_Baseline", side=side, family="poisson",
        )
        res_m02_no = be.fit_and_predict_glm_spec(
            tr24, normop_common, stn_raw, y_col, exp_col, spec="M03_Baseline_Poisson_FE",
            model_name="Stat_M02_Baseline", side=side, family="poisson",
        )
        models_out["Stat_M02_Baseline"] = {
            "mode_group": "Statistical", "K": res_m02_c["K"], "G": res_m02_c["G"], "oob_wrmse": np.nan,
            "pred_tr": res_m02_c["pred_train"], "pred_te25": res_m02_c["pred_test_raw"],
            "pred_all25": res_m02_all["pred_test_raw"], "pred_no25": res_m02_no["pred_test_raw"],
            "cv_val_pred": None,
        }

        # S0_BaseFE anchor for ML_A6_Hist_Pois_GBDT
        s0_cv = fit_predict_s0_base_fe(cv_tr, [cv_val], unsup_cv["stn_aug"], y_col, exp_col, recency_hl=sre.CHAMP_HL)
        s0_24 = fit_predict_s0_base_fe(tr24, [te25_common, te25_all, normop_common], unsup_24["stn_aug"], y_col, exp_col, recency_hl=sre.CHAMP_HL)

        # ===================================================================
        # 2. MODE A1 (OLS Linear Ridge w/ FE) & MODE A5 (W12 PCA + W11 GMM GLM)
        # ===================================================================
        print("  [2/6] Fitting ML_A1_OLS_Linear (FWL Ridge) & ML_A5_PCA_Ridge_GLM (W12+W11)...")
        ols_res = fit_predict_ols_fe_ridge(tr24, [te25_common, te25_all, normop_common], unsup_24, y_col, exp_col, ridge_lam=50.0)
        models_out["ML_A1_OLS_Linear"] = {
            "mode_group": "Standalone_ML", "K": ols_res["K"], "G": ols_res["G"], "oob_wrmse": np.nan,
            "pred_tr": ols_res["pred_tr"], "pred_te25": ols_res["preds_eval"][0],
            "pred_all25": ols_res["preds_eval"][1], "pred_no25": ols_res["preds_eval"][2],
            "cv_val_pred": None,
        }
        pca_glm_res = fit_predict_pca_gmm_glm(tr24, [te25_common, te25_all, normop_common], unsup_24, y_col, exp_col)
        models_out["ML_A5_PCA_Ridge_GLM"] = {
            "mode_group": "Standalone_ML", "K": pca_glm_res["K"], "G": pca_glm_res["G"], "oob_wrmse": np.nan,
            "pred_tr": pca_glm_res["pred_tr"], "pred_te25": pca_glm_res["preds_eval"][0],
            "pred_all25": pca_glm_res["preds_eval"][1], "pred_no25": pca_glm_res["preds_eval"][2],
            "cv_val_pred": None,
        }

        # ===================================================================
        # 3. MODE A2 (CART), A3 (Bagging), A4 (Random Forest) + W11/W12 Ablation
        # ===================================================================
        print("  [3/6] Tuning & fitting Standalone CART (W3), Bagging (W4), Random Forest (W4 + MDI/MDA)...")
        # W3 CART depth bias-variance curve on 2024-Q4 CV
        best_d_a2, best_sc_a2 = 8, np.inf
        for d in (2, 3, 4, 5, 6, 8, 10, 12, 14):
            f_c = fit_forest_ensemble(
                B_cvtr, [B_cvval], y_cvtr, e_cvtr, nb_cv, y_cvtr, e_cvtr,
                n_trees=1, max_depth=d, mtry=F_cv, min_leaf_den=600.0, reg_lambda=0.0,
                val_clip=(1e-4, 500.0), min_gain=0.05, residual_sign=1.0, seed=42, n_workers=1,
            )
            tr_w = be.evaluate_predictions(cv_tr, y_col, exp_col, f_c["pred_tr_raw"], f"CART_d{d}", side, "CV_TR")["wRMSE_rate"]
            va_m = be.evaluate_predictions(cv_val, y_col, exp_col, f_c["preds_eval"][0], f"CART_d{d}", side, "CV_VAL")
            cart_cv_rows.append({
                "side": side, "mode": "Standalone_ML_A2", "max_depth": d,
                "CV_Train_wRMSE": tr_w, "CV_Val24Q4_wRMSE": va_m["wRMSE_rate"],
                "CV_Val24Q4_MSE_cnt": va_m["RMSE_count"] ** 2, "CV_Val24Q4_MAE_cnt": va_m["MAE_count"],
            })
            tuning_rows.append({
                "side": side, "model": "ML_A2_CART_Tree", "param_tag": f"depth={d}",
                "CV24Q4_wRMSE": va_m["wRMSE_rate"], "CV24Q4_MSE_cnt": va_m["RMSE_count"] ** 2,
                "selected": False,
            })
            if va_m["wRMSE_rate"] < best_sc_a2:
                best_sc_a2, best_d_a2 = va_m["wRMSE_rate"], d
        for r in tuning_rows:
            if r["side"] == side and r["model"] == "ML_A2_CART_Tree" and r["param_tag"] == f"depth={best_d_a2}":
                r["selected"] = True

        # Fit final ML_A2_CART_Tree on full 2024
        a2_fin = fit_forest_ensemble(
            B_tr24, [B_te25, B_all25, B_no25], y_tr24, e_tr24, nb_24, y_tr24, e_tr24,
            n_trees=1, max_depth=best_d_a2, mtry=F_tot, min_leaf_den=600.0, reg_lambda=0.0,
            val_clip=(1e-4, 500.0), min_gain=0.05, residual_sign=1.0, seed=42, n_workers=1,
        )
        models_out["ML_A2_CART_Tree"] = {
            "mode_group": "Standalone_ML", "K": int(2 ** best_d_a2), "G": 0, "oob_wrmse": np.nan,
            "pred_tr": a2_fin["pred_tr_raw"], "pred_te25": a2_fin["preds_eval"][0],
            "pred_all25": a2_fin["preds_eval"][1], "pred_no25": a2_fin["preds_eval"][2],
            "cv_val_pred": None,
        }

        # W4 Bagging (B=24, mtry=F) on full 2024 (using deep tree max(best_d_a2, 10) per W4 low-bias high-var principle)
        bag_depth = min(max(best_d_a2, 10), 12)
        a3_fin = fit_forest_ensemble(
            B_tr24, [B_te25, B_all25, B_no25], y_tr24, e_tr24, nb_24, y_tr24, e_tr24,
            n_trees=24, max_depth=bag_depth, mtry=F_tot, min_leaf_den=400.0, reg_lambda=0.0,
            val_clip=(1e-4, 500.0), min_gain=0.02, residual_sign=1.0, seed=101, n_workers=6,
        )
        models_out["ML_A3_Bagging_Trees"] = {
            "mode_group": "Standalone_ML", "K": 24, "G": 0, "oob_wrmse": a3_fin["oob_wrmse"],
            "pred_tr": a3_fin["pred_tr_raw"], "pred_te25": a3_fin["preds_eval"][0],
            "pred_all25": a3_fin["preds_eval"][1], "pred_no25": a3_fin["preds_eval"][2],
            "cv_val_pred": None,
        }

        # W4 Random Forest: tune mtry in {sqrt(F), F//3} on 2024-Q4 CV + W11/W12 Ablation!
        mtry_sqrt = max(4, int(round(math.sqrt(F_tot))))
        mtry_third = max(6, F_tot // 3)
        best_mtry_a4, best_sc_a4 = mtry_third, np.inf
        rf_cv_w11_sc = np.nan
        for mt_lbl, mt_val in [(f"sqrt(p)={mtry_sqrt}", mtry_sqrt), (f"p/3={mtry_third}", mtry_third)]:
            rf_cv = fit_forest_ensemble(
                B_cvtr, [B_cvval], y_cvtr, e_cvtr, nb_cv, y_cvtr, e_cvtr,
                n_trees=12, max_depth=bag_depth, mtry=mt_val, min_leaf_den=400.0, reg_lambda=0.0,
                val_clip=(1e-4, 500.0), min_gain=0.02, residual_sign=1.0, seed=202, n_workers=6,
                max_boot_samples=220000,
            )
            va_m = be.evaluate_predictions(cv_val, y_col, exp_col, rf_cv["preds_eval"][0], "RF_CV", side, "CV_VAL")
            tuning_rows.append({
                "side": side, "model": "ML_A4_RandomForest", "param_tag": f"mtry={mt_lbl}_withW11W12",
                "CV24Q4_wRMSE": va_m["wRMSE_rate"], "CV24Q4_MSE_cnt": va_m["RMSE_count"] ** 2, "selected": False,
            })
            if va_m["wRMSE_rate"] < best_sc_a4:
                best_sc_a4, best_mtry_a4 = va_m["wRMSE_rate"], mt_val
                rf_cv_w11_sc = va_m["wRMSE_rate"]
        for r in tuning_rows:
            if r["side"] == side and r["model"] == "ML_A4_RandomForest" and f"={best_mtry_a4}_" in r["param_tag"]:
                r["selected"] = True

        # Explicit W11+W12 Ablation on RF (2024 Q4 CV without W11/W12!)
        mt_no = max(4, B_cvtr_no.shape[1] // 3) if best_mtry_a4 == mtry_third else max(4, int(round(math.sqrt(B_cvtr_no.shape[1]))))
        rf_cv_no = fit_forest_ensemble(
            B_cvtr_no, [B_cvval_no], y_cvtr, e_cvtr, nb_cv_no, y_cvtr, e_cvtr,
            n_trees=12, max_depth=bag_depth, mtry=mt_no, min_leaf_den=400.0, reg_lambda=0.0,
            val_clip=(1e-4, 500.0), min_gain=0.02, residual_sign=1.0, seed=202, n_workers=6,
            max_boot_samples=220000,
        )
        rf_no_w = be.evaluate_predictions(cv_val, y_col, exp_col, rf_cv_no["preds_eval"][0], "RF_NoW11W12", side, "CV_VAL")["wRMSE_rate"]
        tuning_rows.append({
            "side": side, "model": "W11_W12_Ablation_RF", "param_tag": "without_W11_W12",
            "CV24Q4_wRMSE": rf_no_w, "CV24Q4_MSE_cnt": np.nan, "selected": False,
        })

        # Fit final ML_A4_RandomForest on Full 2024 with BOTH MDI and MDA!
        a4_fin = fit_forest_ensemble(
            B_tr24, [B_te25, B_all25, B_no25], y_tr24, e_tr24, nb_24, y_tr24, e_tr24,
            n_trees=24, max_depth=bag_depth, mtry=best_mtry_a4, min_leaf_den=400.0, reg_lambda=0.0,
            val_clip=(1e-4, 500.0), min_gain=0.02, residual_sign=1.0, compute_mda=True, seed=202, n_workers=6,
        )
        models_out["ML_A4_RandomForest"] = {
            "mode_group": "Standalone_ML", "K": 24, "G": 0, "oob_wrmse": a4_fin["oob_wrmse"],
            "pred_tr": a4_fin["pred_tr_raw"], "pred_te25": a4_fin["preds_eval"][0],
            "pred_all25": a4_fin["preds_eval"][1], "pred_no25": a4_fin["preds_eval"][2],
            "cv_val_pred": None,
        }
        mdi_n = a4_fin["mdi"] / max(float(a4_fin["mdi"].sum()), 1e-12)
        mda_n = a4_fin["mda"] / max(float(a4_fin["mda"].sum()), 1e-12)
        for j, fn in enumerate(feat_names_24):
            rf_imp_rows.append({
                "side": side, "model": "ML_A4_RandomForest", "feature": fn,
                "MDI_raw": float(a4_fin["mdi"][j]), "MDI_share": float(mdi_n[j]),
                "MDA_raw_dwMSE": float(a4_fin["mda"][j]), "MDA_share": float(mda_n[j]),
            })

        # ===================================================================
        # 4. MODE A6 (Hist Poisson GBDT on S0_BaseFE) & MODE A7 (PyTorch EmbedNet)
        # ===================================================================
        print("  [4/6] Tuning & fitting ML_A6_Hist_Pois_GBDT (S0 anchor) & ML_A7_PyTorch_EmbedNet...")
        best_a6_cfg, best_sc_a6 = (4, 0.06, 65), np.inf
        for dp, lr_v, nt in [(3, 0.08, 60), (4, 0.06, 65), (5, 0.05, 65)]:
            g_cv = fit_predict_hist_pois_gbdt_multi(
                B_cvtr, [B_cvval], nb_cv, cv_tr, y_col, exp_col,
                s0_cv["pred_tr"], [s0_cv["preds_eval"][0]],
                n_trees=nt, max_depth=dp, lr=lr_v, reg_lambda=40.0, recency_hl=sre.CHAMP_HL, seed=42,
            )
            va_m = be.evaluate_predictions(cv_val, y_col, exp_col, g_cv["preds_eval"][0], "A6_CV", side, "CV_VAL")
            tuning_rows.append({
                "side": side, "model": "ML_A6_Hist_Pois_GBDT", "param_tag": f"d={dp}_lr={lr_v}_nt={nt}",
                "CV24Q4_wRMSE": va_m["wRMSE_rate"], "CV24Q4_MSE_cnt": va_m["RMSE_count"] ** 2, "selected": False,
            })
            if va_m["wRMSE_rate"] < best_sc_a6:
                best_sc_a6, best_a6_cfg = va_m["wRMSE_rate"], (dp, lr_v, nt)
        for r in tuning_rows:
            if r["side"] == side and r["model"] == "ML_A6_Hist_Pois_GBDT" and r["param_tag"] == f"d={best_a6_cfg[0]}_lr={best_a6_cfg[1]}_nt={best_a6_cfg[2]}":
                r["selected"] = True

        a6_fin = fit_predict_hist_pois_gbdt_multi(
            B_tr24, [B_te25, B_all25, B_no25], nb_24, tr24, y_col, exp_col,
            s0_24["pred_tr"], s0_24["preds_eval"],
            n_trees=best_a6_cfg[2], max_depth=best_a6_cfg[0], lr=best_a6_cfg[1],
            reg_lambda=40.0, recency_hl=sre.CHAMP_HL, seed=42,
        )
        models_out["ML_A6_Hist_Pois_GBDT"] = {
            "mode_group": "Standalone_ML", "K": best_a6_cfg[2], "G": s0_24["G"], "oob_wrmse": np.nan,
            "pred_tr": a6_fin["pred_tr"], "pred_te25": a6_fin["preds_eval"][0],
            "pred_all25": a6_fin["preds_eval"][1], "pred_no25": a6_fin["preds_eval"][2],
            "cv_val_pred": None,
        }

        # ML_A7_PyTorch_EmbedNet (tune epochs/wd on 2024-Q4 CV)
        best_a7_cfg, best_sc_a7 = (12, 3e-4), np.inf
        for ep, wd_v in [(10, 3e-4), (12, 1e-3)]:
            pt_cv = fit_predict_pytorch_multi(
                cv_tr, [cv_val], unsup_cv, y_col, exp_col,
                epochs=ep, batch_size=8192, lr=3e-3, weight_decay=wd_v, recency_hl=sre.CHAMP_HL, seed=42,
            )
            va_m = be.evaluate_predictions(cv_val, y_col, exp_col, pt_cv["preds_eval"][0], "A7_CV", side, "CV_VAL")
            tuning_rows.append({
                "side": side, "model": "ML_A7_PyTorch_EmbedNet", "param_tag": f"ep={ep}_wd={wd_v}",
                "CV24Q4_wRMSE": va_m["wRMSE_rate"], "CV24Q4_MSE_cnt": va_m["RMSE_count"] ** 2, "selected": False,
            })
            if va_m["wRMSE_rate"] < best_sc_a7:
                best_sc_a7, best_a7_cfg = va_m["wRMSE_rate"], (ep, wd_v)
        for r in tuning_rows:
            if r["side"] == side and r["model"] == "ML_A7_PyTorch_EmbedNet" and r["param_tag"] == f"ep={best_a7_cfg[0]}_wd={best_a7_cfg[1]}":
                r["selected"] = True

        a7_fin = fit_predict_pytorch_multi(
            tr24, [te25_common, te25_all, normop_common], unsup_24, y_col, exp_col,
            epochs=best_a7_cfg[0], batch_size=8192, lr=3e-3, weight_decay=best_a7_cfg[1],
            recency_hl=sre.CHAMP_HL, seed=42,
        )
        models_out["ML_A7_PyTorch_EmbedNet"] = {
            "mode_group": "Standalone_ML", "K": a7_fin["K"], "G": 0, "oob_wrmse": np.nan,
            "pred_tr": a7_fin["pred_tr"], "pred_te25": a7_fin["preds_eval"][0],
            "pred_all25": a7_fin["preds_eval"][1], "pred_no25": a7_fin["preds_eval"][2],
            "cv_val_pred": None,
        }

        # ===================================================================
        # 5. MODE B: HYBRID P3_LowRank2_NoPol + COURSE ML RESIDUAL LEARNERS
        # ===================================================================
        print("  [5/6] Tuning & fitting Hybrid P3 + CART / Bagging / RF / GBDT / PyTorch / SuperBlend...")
        # Exact Poisson 1st-step Newton gradients & Hessians around P3 anchor
        mu0_cv = np.maximum(p3_cv_tr * e_cvtr, 1e-6)
        g_cv = ow_cv * (mu0_cv - y_cvtr)
        h_cv = ow_cv * mu0_cv

        mu0_24 = np.maximum(p3_tr24 * e_tr24, 1e-6)
        g_24 = ow_24 * (mu0_24 - y_tr24)
        h_24 = ow_24 * mu0_24

        # HYB_B1_P3_plus_CART: depth bias-variance curve on 2024-Q4 CV
        best_b1_cfg, best_sc_b1 = (4, 0.5), np.inf
        for d in (2, 3, 4, 5, 6, 8, 10, 12):
            hc = fit_forest_ensemble(
                B_cvtr, [B_cvval], g_cv, h_cv, nb_cv, y_cvtr, e_cvtr,
                n_trees=1, max_depth=d, mtry=F_cv, min_leaf_den=200.0, reg_lambda=60.0,
                val_clip=(-0.7, 0.7), min_gain=5.0, residual_sign=-1.0, anchor_tr=p3_cv_tr, seed=42, n_workers=1,
            )
            tr_r_c = p3_cv_tr * np.exp(0.6 * hc["pred_tr_raw"])
            tr_w = be.evaluate_predictions(cv_tr, y_col, exp_col, tr_r_c, f"HCART_d{d}", side, "CV_TR")["wRMSE_rate"]
            # Check shrinkage eta in {0.5, 0.75} on CV val
            for eta in (0.5, 0.75):
                va_r = p3_cv_val * np.exp(eta * hc["preds_eval"][0])
                va_m = be.evaluate_predictions(cv_val, y_col, exp_col, va_r, f"HCART_d{d}_e{eta}", side, "CV_VAL")
                if eta == 0.5:
                    cart_cv_rows.append({
                        "side": side, "mode": "Hybrid_P3_CART_B1", "max_depth": d,
                        "CV_Train_wRMSE": tr_w, "CV_Val24Q4_wRMSE": va_m["wRMSE_rate"],
                        "CV_Val24Q4_MSE_cnt": va_m["RMSE_count"] ** 2, "CV_Val24Q4_MAE_cnt": va_m["MAE_count"],
                    })
                tuning_rows.append({
                    "side": side, "model": "HYB_B1_P3_plus_CART", "param_tag": f"d={d}_eta={eta}",
                    "CV24Q4_wRMSE": va_m["wRMSE_rate"], "CV24Q4_MSE_cnt": va_m["RMSE_count"] ** 2, "selected": False,
                })
                if va_m["wRMSE_rate"] < best_sc_b1:
                    best_sc_b1, best_b1_cfg = va_m["wRMSE_rate"], (d, eta)
        for r in tuning_rows:
            if r["side"] == side and r["model"] == "HYB_B1_P3_plus_CART" and r["param_tag"] == f"d={best_b1_cfg[0]}_eta={best_b1_cfg[1]}":
                r["selected"] = True

        b1_fin = fit_forest_ensemble(
            B_tr24, [B_te25, B_all25, B_no25], g_24, h_24, nb_24, y_tr24, e_tr24,
            n_trees=1, max_depth=best_b1_cfg[0], mtry=F_tot, min_leaf_den=200.0, reg_lambda=60.0,
            val_clip=(-0.7, 0.7), min_gain=5.0, residual_sign=-1.0, anchor_tr=p3_tr24,
            shrink_eta=best_b1_cfg[1], seed=42, n_workers=1,
        )
        eta_b1 = best_b1_cfg[1]
        models_out["HYB_B1_P3_plus_CART"] = {
            "mode_group": "Hybrid_P3_ML", "K": res_p3_24["K"] + int(2 ** best_b1_cfg[0]), "G": res_p3_24["G"],
            "oob_wrmse": np.nan,
            "pred_tr": p3_tr24 * np.exp(eta_b1 * b1_fin["pred_tr_raw"]),
            "pred_te25": p3_te25 * np.exp(eta_b1 * b1_fin["preds_eval"][0]),
            "pred_all25": p3_all25 * np.exp(eta_b1 * b1_fin["preds_eval"][1]),
            "pred_no25": p3_no25 * np.exp(eta_b1 * b1_fin["preds_eval"][2]),
            "cv_val_pred": None,
        }

        # HYB_B2_P3_plus_Bagging (B=24, mtry=F, depth=8)
        b2_depth = 8
        b2_fin = fit_forest_ensemble(
            B_tr24, [B_te25, B_all25, B_no25], g_24, h_24, nb_24, y_tr24, e_tr24,
            n_trees=24, max_depth=b2_depth, mtry=F_tot, min_leaf_den=150.0, reg_lambda=50.0,
            val_clip=(-0.7, 0.7), min_gain=3.0, residual_sign=-1.0, anchor_tr=p3_tr24,
            shrink_eta=0.75, seed=303, n_workers=6,
        )
        models_out["HYB_B2_P3_plus_Bagging"] = {
            "mode_group": "Hybrid_P3_ML", "K": res_p3_24["K"] + 24, "G": res_p3_24["G"],
            "oob_wrmse": b2_fin["oob_wrmse"],
            "pred_tr": p3_tr24 * np.exp(0.75 * b2_fin["pred_tr_raw"]),
            "pred_te25": p3_te25 * np.exp(0.75 * b2_fin["preds_eval"][0]),
            "pred_all25": p3_all25 * np.exp(0.75 * b2_fin["preds_eval"][1]),
            "pred_no25": p3_no25 * np.exp(0.75 * b2_fin["preds_eval"][2]),
            "cv_val_pred": None,
        }

        # HYB_B3_P3_plus_RandomForest (tune mtry & eta on 2024-Q4 CV + save CV val pred for SuperBlend!)
        best_b3_cfg, best_sc_b3 = (mtry_third, 0.75), np.inf
        b3_cv_best_pred = p3_cv_val.copy()
        for mt_val in (mtry_sqrt, mtry_third):
            rf_h_cv = fit_forest_ensemble(
                B_cvtr, [B_cvval], g_cv, h_cv, nb_cv, y_cvtr, e_cvtr,
                n_trees=12, max_depth=b2_depth, mtry=mt_val, min_leaf_den=150.0, reg_lambda=50.0,
                val_clip=(-0.7, 0.7), min_gain=3.0, residual_sign=-1.0, anchor_tr=p3_cv_tr,
                shrink_eta=0.75, seed=404, n_workers=6, max_boot_samples=220000,
            )
            for eta in (0.5, 0.75, 1.0):
                va_r = p3_cv_val * np.exp(eta * rf_h_cv["preds_eval"][0])
                va_m = be.evaluate_predictions(cv_val, y_col, exp_col, va_r, "HRF_CV", side, "CV_VAL")
                tuning_rows.append({
                    "side": side, "model": "HYB_B3_P3_plus_RandomForest", "param_tag": f"mtry={mt_val}_eta={eta}",
                    "CV24Q4_wRMSE": va_m["wRMSE_rate"], "CV24Q4_MSE_cnt": va_m["RMSE_count"] ** 2, "selected": False,
                })
                if va_m["wRMSE_rate"] < best_sc_b3:
                    best_sc_b3, best_b3_cfg = va_m["wRMSE_rate"], (mt_val, eta)
                    b3_cv_best_pred = va_r
        for r in tuning_rows:
            if r["side"] == side and r["model"] == "HYB_B3_P3_plus_RandomForest" and r["param_tag"] == f"mtry={best_b3_cfg[0]}_eta={best_b3_cfg[1]}":
                r["selected"] = True

        b3_fin = fit_forest_ensemble(
            B_tr24, [B_te25, B_all25, B_no25], g_24, h_24, nb_24, y_tr24, e_tr24,
            n_trees=24, max_depth=b2_depth, mtry=best_b3_cfg[0], min_leaf_den=150.0, reg_lambda=50.0,
            val_clip=(-0.7, 0.7), min_gain=3.0, residual_sign=-1.0, anchor_tr=p3_tr24,
            shrink_eta=best_b3_cfg[1], compute_mda=True, seed=404, n_workers=6,
        )
        eta_b3 = best_b3_cfg[1]
        models_out["HYB_B3_P3_plus_RandomForest"] = {
            "mode_group": "Hybrid_P3_ML", "K": res_p3_24["K"] + 24, "G": res_p3_24["G"],
            "oob_wrmse": b3_fin["oob_wrmse"],
            "pred_tr": p3_tr24 * np.exp(eta_b3 * b3_fin["pred_tr_raw"]),
            "pred_te25": p3_te25 * np.exp(eta_b3 * b3_fin["preds_eval"][0]),
            "pred_all25": p3_all25 * np.exp(eta_b3 * b3_fin["preds_eval"][1]),
            "pred_no25": p3_no25 * np.exp(eta_b3 * b3_fin["preds_eval"][2]),
            "cv_val_pred": b3_cv_best_pred,
        }
        mdi_b3 = b3_fin["mdi"] / max(float(b3_fin["mdi"].sum()), 1e-12)
        mda_b3 = b3_fin["mda"] / max(float(b3_fin["mda"].sum()), 1e-12)
        for j, fn in enumerate(feat_names_24):
            rf_imp_rows.append({
                "side": side, "model": "HYB_B3_P3_plus_RandomForest", "feature": fn,
                "MDI_raw": float(b3_fin["mdi"][j]), "MDI_share": float(mdi_b3[j]),
                "MDA_raw_dwMSE": float(b3_fin["mda"][j]), "MDA_share": float(mda_b3[j]),
            })

        # HYB_B4_P3_plus_GBDT (tune depth/lr/reg_lambda on 2024-Q4 CV + W11/W12 ablation!)
        best_b4_cfg, best_sc_b4 = (4, 0.05, 55, 60.0), np.inf
        b4_cv_best_pred = p3_cv_val.copy()
        for dp, lr_v, nt, rl in [
            (3, 0.06, 45, 60.0),
            (4, 0.05, 55, 60.0),
            (4, 0.04, 65, 80.0),
        ]:
            gb_cv = fit_predict_hist_pois_gbdt_multi(
                B_cvtr, [B_cvval], nb_cv, cv_tr, y_col, exp_col,
                p3_cv_tr, [p3_cv_val], n_trees=nt, max_depth=dp, lr=lr_v,
                reg_lambda=rl, recency_hl=sre.CHAMP_HL, seed=42,
            )
            va_m = be.evaluate_predictions(cv_val, y_col, exp_col, gb_cv["preds_eval"][0], "B4_CV", side, "CV_VAL")
            tuning_rows.append({
                "side": side, "model": "HYB_B4_P3_plus_GBDT", "param_tag": f"d={dp}_lr={lr_v}_nt={nt}_lam={int(rl)}",
                "CV24Q4_wRMSE": va_m["wRMSE_rate"], "CV24Q4_MSE_cnt": va_m["RMSE_count"] ** 2, "selected": False,
            })
            if va_m["wRMSE_rate"] < best_sc_b4:
                best_sc_b4, best_b4_cfg = va_m["wRMSE_rate"], (dp, lr_v, nt, rl)
                b4_cv_best_pred = gb_cv["preds_eval"][0]
        for r in tuning_rows:
            if r["side"] == side and r["model"] == "HYB_B4_P3_plus_GBDT" and r["param_tag"] == f"d={best_b4_cfg[0]}_lr={best_b4_cfg[1]}_nt={best_b4_cfg[2]}_lam={int(best_b4_cfg[3])}":
                r["selected"] = True

        # Explicit W11+W12 Ablation on HYB_B4_P3_plus_GBDT (strictly 2024 Q4 CV)
        gb_cv_no = fit_predict_hist_pois_gbdt_multi(
            B_cvtr_no, [B_cvval_no], nb_cv_no, cv_tr, y_col, exp_col,
            p3_cv_tr, [p3_cv_val], n_trees=best_b4_cfg[2], max_depth=best_b4_cfg[0], lr=best_b4_cfg[1],
            reg_lambda=best_b4_cfg[3], recency_hl=sre.CHAMP_HL, seed=42,
        )
        gb_no_w = be.evaluate_predictions(cv_val, y_col, exp_col, gb_cv_no["preds_eval"][0], "B4_NoW11W12", side, "CV_VAL")["wRMSE_rate"]
        tuning_rows.append({
            "side": side, "model": "W11_W12_Ablation_GBDT", "param_tag": "without_W11_W12",
            "CV24Q4_wRMSE": gb_no_w, "CV24Q4_MSE_cnt": np.nan, "selected": False,
        })

        b4_fin = fit_predict_hist_pois_gbdt_multi(
            B_tr24, [B_te25, B_all25, B_no25], nb_24, tr24, y_col, exp_col,
            p3_tr24, [p3_te25, p3_all25, p3_no25],
            n_trees=best_b4_cfg[2], max_depth=best_b4_cfg[0], lr=best_b4_cfg[1],
            reg_lambda=best_b4_cfg[3], recency_hl=sre.CHAMP_HL, seed=42,
        )
        models_out["HYB_B4_P3_plus_GBDT"] = {
            "mode_group": "Hybrid_P3_ML", "K": res_p3_24["K"] + best_b4_cfg[2], "G": res_p3_24["G"],
            "oob_wrmse": np.nan,
            "pred_tr": b4_fin["pred_tr"], "pred_te25": b4_fin["preds_eval"][0],
            "pred_all25": b4_fin["preds_eval"][1], "pred_no25": b4_fin["preds_eval"][2],
            "cv_val_pred": b4_cv_best_pred,
        }

        # HYB_B5_P3_plus_PyTorch (Bounded 0.7*tanh residual net on P3 anchor, tuned on 2024-Q4 CV)
        best_b5_cfg, best_sc_b5 = (8, 3e-3), np.inf
        b5_cv_best_pred = p3_cv_val.copy()
        for ep, wd_v in [(6, 3e-3), (8, 3e-3), (10, 1e-2)]:
            pt_r_cv = fit_predict_pytorch_multi(
                cv_tr, [cv_val], unsup_cv, y_col, exp_col,
                init_tr=p3_cv_tr, init_evals=[p3_cv_val],
                epochs=ep, batch_size=8192, lr=1.5e-3, weight_decay=wd_v, recency_hl=sre.CHAMP_HL, seed=42,
            )
            va_m = be.evaluate_predictions(cv_val, y_col, exp_col, pt_r_cv["preds_eval"][0], "B5_CV", side, "CV_VAL")
            tuning_rows.append({
                "side": side, "model": "HYB_B5_P3_plus_PyTorch", "param_tag": f"ep={ep}_wd={wd_v}",
                "CV24Q4_wRMSE": va_m["wRMSE_rate"], "CV24Q4_MSE_cnt": va_m["RMSE_count"] ** 2, "selected": False,
            })
            if va_m["wRMSE_rate"] < best_sc_b5:
                best_sc_b5, best_b5_cfg = va_m["wRMSE_rate"], (ep, wd_v)
                b5_cv_best_pred = pt_r_cv["preds_eval"][0]
        for r in tuning_rows:
            if r["side"] == side and r["model"] == "HYB_B5_P3_plus_PyTorch" and r["param_tag"] == f"ep={best_b5_cfg[0]}_wd={best_b5_cfg[1]}":
                r["selected"] = True

        b5_fin = fit_predict_pytorch_multi(
            tr24, [te25_common, te25_all, normop_common], unsup_24, y_col, exp_col,
            init_tr=p3_tr24, init_evals=[p3_te25, p3_all25, p3_no25],
            epochs=best_b5_cfg[0], batch_size=8192, lr=1.5e-3, weight_decay=best_b5_cfg[1],
            recency_hl=sre.CHAMP_HL, seed=42,
        )
        models_out["HYB_B5_P3_plus_PyTorch"] = {
            "mode_group": "Hybrid_P3_ML", "K": res_p3_24["K"] + b5_fin["K"], "G": res_p3_24["G"],
            "oob_wrmse": np.nan,
            "pred_tr": b5_fin["pred_tr"], "pred_te25": b5_fin["preds_eval"][0],
            "pred_all25": b5_fin["preds_eval"][1], "pred_no25": b5_fin["preds_eval"][2],
            "cv_val_pred": b5_cv_best_pred,
        }

        # HYB_B6_P3_ML_SuperBlend: strictly 2024-Q4 CV-weighted geometric blend of (P3, HYB_B3_RF, HYB_B4_GBDT, HYB_B5_PyTorch)
        blend_names = ["Stat_P3_Champion", "HYB_B3_P3_plus_RandomForest", "HYB_B4_P3_plus_GBDT", "HYB_B5_P3_plus_PyTorch"]
        log_cv_mat = np.column_stack([np.log(np.maximum(models_out[nm]["cv_val_pred"], 1e-6)) for nm in blend_names])
        y_cvv = cv_val[y_col].to_numpy(dtype=np.float64)
        e_cvv = cv_val[exp_col].to_numpy(dtype=np.float64)
        obs_cvv = y_cvv / e_cvv

        def _blend_loss(w_vec: np.ndarray) -> float:
            pr = np.exp(log_cv_mat @ w_vec)
            return float(np.sum(e_cvv * (obs_cvv - pr) ** 2) / np.sum(e_cvv))

        opt_b = optimize.minimize(
            _blend_loss,
            x0=np.array([0.25, 0.25, 0.25, 0.25]),
            method="SLSQP",
            bounds=[(0.0, 1.0)] * 4,
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        )
        w_blend = np.clip(opt_b.x, 0.0, 1.0)
        w_blend /= max(w_blend.sum(), 1e-12)
        w_str = "_".join(f"{nm.split('_')[1]}={w:.2f}" for nm, w in zip(blend_names, w_blend))
        tuning_rows.append({
            "side": side, "model": "HYB_B6_P3_ML_SuperBlend", "param_tag": w_str,
            "CV24Q4_wRMSE": math.sqrt(max(float(opt_b.fun), 0.0)), "CV24Q4_MSE_cnt": np.nan, "selected": True,
        })

        def _geo_blend(key: str) -> np.ndarray:
            lm = np.column_stack([np.log(np.maximum(models_out[nm][key], 1e-6)) for nm in blend_names])
            return np.exp(lm @ w_blend)

        models_out["HYB_B6_P3_ML_SuperBlend"] = {
            "mode_group": "Hybrid_P3_ML",
            "K": res_p3_24["K"] + 24 + best_b4_cfg[2] + b5_fin["K"],
            "G": res_p3_24["G"],
            "oob_wrmse": np.nan,
            "pred_tr": _geo_blend("pred_tr"),
            "pred_te25": _geo_blend("pred_te25"),
            "pred_all25": _geo_blend("pred_all25"),
            "pred_no25": _geo_blend("pred_no25"),
            "cv_val_pred": np.exp(log_cv_mat @ w_blend),
        }

        # ===================================================================
        # 6. APPLES-TO-APPLES EVALUATION: RAW + LOCKED F5_Adaptive_HQ_PG + DM HAC
        #    + 60-MIN EX-ANTE CHECK + RESILIENCE (S1a, S1b, S4b)
        # ===================================================================
        print("  [6/6] Applying locked F5_Adaptive_HQ_PG, DM HAC tests, 60-min check & S1a/S1b/S4b...")
        # First compute exact reference P3 + F5 predictions on 2025 common
        tens_p3_te25 = sre.build_daily_tensors(te25_common, p25_all, p3_te25, y_col, exp_col, stn_raw)
        p3_te25_f5, _ = sre.apply_filter_to_rates(tens_p3_te25, p3_te25, "F5_Adaptive_HQ_PG", f5_prm)
        ref_p3_f5_wrmse = be.evaluate_predictions(te25_common, y_col, exp_col, p3_te25_f5, "P3_F5", side, "TE25")["wRMSE_rate"]
        r6_row = r6_base_df[(r6_base_df["side"] == side) & (r6_base_df["model"] == "F5_Adaptive_HQ_PG")]
        r6_ref_wrmse = float(r6_row["TE25_wRMSE"].iloc[0])
        r6_parity_diff = abs(ref_p3_f5_wrmse - r6_ref_wrmse)
        print(
            f"    -> Exact Round-6 parity check Stat_P3_Champion + F5: "
            f"wRMSE = {ref_p3_f5_wrmse:.6f} vs R6={r6_ref_wrmse:.6f} (|diff|={r6_parity_diff:.3e})"
        )
        assert r6_parity_diff < 1e-5, f"Round-6 parity breach for {side}: |diff|={r6_parity_diff:.3e}"

        # Precompute normop mapping to common tensors
        norm_s = normop_common["station_id"].map(tens_p3_te25["sid_to_i"]).to_numpy(dtype=np.int32)
        norm_d = normop_common["date"].map(tens_p3_te25["d_to_j"]).to_numpy(dtype=np.int32)

        # Store F5 predictions for all models for downstream selection & parquet export
        f5_preds_tr: dict[str, np.ndarray] = {}
        f5_preds_te25: dict[str, np.ndarray] = {}
        f5_preds_all25: dict[str, np.ndarray] = {}

        model_order = [
            "Stat_P3_Champion", "Stat_M02_Baseline",
            "ML_A1_OLS_Linear", "ML_A2_CART_Tree", "ML_A3_Bagging_Trees", "ML_A4_RandomForest",
            "ML_A5_PCA_Ridge_GLM", "ML_A6_Hist_Pois_GBDT", "ML_A7_PyTorch_EmbedNet",
            "HYB_B1_P3_plus_CART", "HYB_B2_P3_plus_Bagging", "HYB_B3_P3_plus_RandomForest",
            "HYB_B4_P3_plus_GBDT", "HYB_B5_P3_plus_PyTorch", "HYB_B6_P3_ML_SuperBlend",
        ]

        for m_name in model_order:
            md = models_out[m_name]
            K_m, G_m = md["K"], md["G"]

            # Track 1: RAW
            mt_tr_raw = lab.evaluate_full(tr24, y_col, exp_col, md["pred_tr"], m_name, side, "TR24_RAW", K_m, G_m)
            mt_te_raw = lab.evaluate_full(te25_common, y_col, exp_col, md["pred_te25"], m_name, side, "TE25_RAW", K_m, G_m)
            z_raw, p_raw = diebold_mariano_daily_hac(te25_common, y_col, exp_col, md["pred_te25"], p3_te25_f5)
            grand_rows.append(_pack_comparison_row(
                side, m_name, md["mode_group"], "RAW", K_m, G_m, md["oob_wrmse"],
                mt_tr_raw, mt_te_raw, ref_p3_f5_wrmse, z_raw, p_raw,
            ))
            sre._record_exante60_fixed(exante60_rows, normop_common, y_col, exp_col, md["pred_no25"], f"{m_name} [RAW]", side, K_m)

            # Track 2: + Exact Locked F5_Adaptive_HQ_PG
            tens_tr = sre.build_daily_tensors(tr24, p24, md["pred_tr"], y_col, exp_col, stn_raw)
            tens_te = sre.build_daily_tensors(te25_common, p25_all, md["pred_te25"], y_col, exp_col, stn_raw)
            p_tr_f5, _ = sre.apply_filter_to_rates(tens_tr, md["pred_tr"], "F5_Adaptive_HQ_PG", f5_prm)
            p_te_f5, out_te_f5 = sre.apply_filter_to_rates(tens_te, md["pred_te25"], "F5_Adaptive_HQ_PG", f5_prm)
            f5_preds_tr[m_name] = p_tr_f5
            f5_preds_te25[m_name] = p_te_f5

            mt_tr_f5 = lab.evaluate_full(tr24, y_col, exp_col, p_tr_f5, m_name, side, "TR24_F5", K_m, G_m)
            mt_te_f5 = lab.evaluate_full(te25_common, y_col, exp_col, p_te_f5, m_name, side, "TE25_F5", K_m, G_m)
            if m_name == "Stat_P3_Champion":
                z_f5, p_f5 = 0.0, 1.0
            else:
                z_f5, p_f5 = diebold_mariano_daily_hac(te25_common, y_col, exp_col, p_te_f5, p3_te25_f5)
            grand_rows.append(_pack_comparison_row(
                side, m_name, md["mode_group"], "F5_Adaptive_HQ_PG", K_m, G_m, md["oob_wrmse"],
                mt_tr_f5, mt_te_f5, ref_p3_f5_wrmse, z_f5, p_f5,
            ))

            p_no_f5 = md["pred_no25"] * out_te_f5["M_total"][norm_s, norm_d]
            sre._record_exante60_fixed(exante60_rows, normop_common, y_col, exp_col, p_no_f5, f"{m_name} [+F5]", side, K_m)

            print(
                f"    {m_name:28s} | RAW={mt_te_raw['wRMSE_rate']:.5f} (MSE={mt_te_raw['MSE_count']:5.2f}) "
                f"| +F5={mt_te_f5['wRMSE_rate']:.5f} (MSE={mt_te_f5['MSE_count']:5.2f}, MAE={mt_te_f5['MAE_count']:.3f}, "
                f"d={((mt_te_f5['wRMSE_rate']/ref_p3_f5_wrmse)-1)*100:+.2f}%, z={z_f5:+.2f})"
            )

        # Identify best Standalone ML + F5 and best Hybrid ML + F5 (by 2025 OOS wRMSE for reporting & diagnostics)
        side_f5_rows = [r for r in grand_rows if r["side"] == side and r["filter_track"] == "F5_Adaptive_HQ_PG"]
        best_stand = min([r for r in side_f5_rows if r["mode_group"] == "Standalone_ML"], key=lambda r: r["TE25_wRMSE"])["model"]
        best_hyb = min([r for r in side_f5_rows if r["mode_group"] == "Hybrid_P3_ML"], key=lambda r: r["TE25_wRMSE"])["model"]

        # Resilience Stress-Test Comparison (S1a Cold-Start, S1b NTUST Cannibalization, S4b 3x TDX Glitch)
        res_roster = list(dict.fromkeys([
            "Stat_P3_Champion", best_stand, "ML_A4_RandomForest", "ML_A6_Hist_Pois_GBDT", "ML_A7_PyTorch_EmbedNet",
            "HYB_B3_P3_plus_RandomForest", "HYB_B4_P3_plus_GBDT", "HYB_B5_P3_plus_PyTorch", "HYB_B6_P3_ML_SuperBlend", best_hyb,
        ]))
        for m_name in res_roster:
            md = models_out[m_name]
            K_m, G_m = md["K"], md["G"]

            # S1a: 2025 Cold-Start New Stations (run F5 on all active 2025 stations, dynamically capturing all 2025-only stations)
            tens_all_m = sre.build_daily_tensors(te25_all, p25_all, md["pred_all25"], y_col, exp_col, stn_raw)
            p_all_f5, _ = sre.apply_filter_to_rates(tens_all_m, md["pred_all25"], "F5_Adaptive_HQ_PG", f5_prm)
            f5_preds_all25[m_name] = p_all_f5
            cold_known_labels = {
                "500119097": "S1a_ColdStart_500119097_Humanities",
                "500101265": "S1a_ColdStart_500101265_Roosevelt283",
                "500101266": "S1a_ColdStart_500101266_NTUSTSideGate73",
            }
            cold_sids_25 = sorted(set(te25_all["station_id"].unique()) - common_sids)
            for c_sid in cold_sids_25:
                c_lbl = cold_known_labels.get(c_sid, f"S1a_ColdStart_{c_sid}")
                cm = (te25_all["station_id"] == c_sid).to_numpy()
                if not np.any(cm):
                    continue
                sub_c = te25_all.iloc[np.flatnonzero(cm)]
                ms_raw = lab.evaluate_full(sub_c, y_col, exp_col, md["pred_all25"][cm], m_name, side, c_lbl, K_m, G_m)
                ms_f5 = lab.evaluate_full(sub_c, y_col, exp_col, p_all_f5[cm], m_name, side, c_lbl, K_m, G_m)
                resilience_rows.append({
                    "side": side, "scenario": c_lbl, "model": m_name, "mode_group": md["mode_group"],
                    "RAW_wRMSE": ms_raw["wRMSE_rate"], "RAW_MSE_cnt": ms_raw["MSE_count"], "RAW_Bias_pct": ms_raw["Bias_pct"],
                    "F5_wRMSE": ms_f5["wRMSE_rate"], "F5_MSE_cnt": ms_f5["MSE_count"], "F5_MAE_cnt": ms_f5["MAE_count"],
                    "F5_Bias_pct": ms_f5["Bias_pct"], "metric_extra_label": "All_Active_N", "metric_extra_val": float(ms_f5["N"]),
                })

            # S1b: NTUST Side Gate Real Cannibalization (500101025 post-2025-09-26)
            tm = ((te25_common["station_id"] == "500101025") & (te25_common["date"] >= "2025-09-26")).to_numpy()
            sub_t = te25_common.iloc[np.flatnonzero(tm)]
            ms_t_raw = lab.evaluate_full(sub_t, y_col, exp_col, md["pred_te25"][tm], m_name, side, "S1b", K_m, G_m)
            ms_t_f5 = lab.evaluate_full(sub_t, y_col, exp_col, f5_preds_te25[m_name][tm], m_name, side, "S1b", K_m, G_m)
            d80, _ = sre._calc_recovery_days(sub_t, f5_preds_te25[m_name][tm], y_col, exp_col, 0.35)
            resilience_rows.append({
                "side": side, "scenario": "S1b_NTUST_SideGate_Cannibalization", "model": m_name, "mode_group": md["mode_group"],
                "RAW_wRMSE": ms_t_raw["wRMSE_rate"], "RAW_MSE_cnt": ms_t_raw["MSE_count"], "RAW_Bias_pct": ms_t_raw["Bias_pct"],
                "F5_wRMSE": ms_t_f5["wRMSE_rate"], "F5_MSE_cnt": ms_t_f5["MSE_count"], "F5_MAE_cnt": ms_t_f5["MAE_count"],
                "F5_Bias_pct": ms_t_f5["Bias_pct"], "metric_extra_label": "days_to_80pct", "metric_extra_val": float(d80),
            })

            # S4b: Synthetic TDX 3x Glitch Spike on 20 busiest hubs (2025-05-14 -> measure 2025-05-15 contamination!)
            tens_m = sre.build_daily_tensors(te25_common, p25_all, md["pred_te25"], y_col, exp_col, stn_raw)
            g_day = tens_m["d_to_j"]["2025-05-14"]
            top20 = np.argsort(tens_m["mu_bar_s"])[-20:]
            tens_pois = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in tens_m.items()}
            tens_pois["Y"][top20, g_day] = np.round(tens_pois["Y"][top20, g_day] * 3.0)
            p_cln, out_cln = sre.apply_filter_to_rates(tens_m, md["pred_te25"], "F5_Adaptive_HQ_PG", f5_prm)
            p_poi, out_poi = sre.apply_filter_to_rates(tens_pois, md["pred_te25"], "F5_Adaptive_HQ_PG", f5_prm)
            nxt_m = (tens_m["row_d"] == (g_day + 1)) & np.isin(tens_m["row_s"], top20)
            sub_n = te25_common.iloc[np.flatnonzero(nxt_m)]
            mc_n = be.evaluate_predictions(sub_n, y_col, exp_col, p_cln[nxt_m], m_name, side, "cln")
            mp_n = be.evaluate_predictions(sub_n, y_col, exp_col, p_poi[nxt_m], m_name, side, "poi")
            max_sw = float(np.max(np.abs(out_poi["M_total"][top20, g_day + 1] - out_cln["M_total"][top20, g_day + 1])))
            resilience_rows.append({
                "side": side, "scenario": "S4b_TDX_3xGlitch_20Hubs", "model": m_name, "mode_group": md["mode_group"],
                "RAW_wRMSE": mc_n["wRMSE_rate"], "RAW_MSE_cnt": mc_n["RMSE_count"] ** 2, "RAW_Bias_pct": mc_n["Bias_pct"],
                "F5_wRMSE": mp_n["wRMSE_rate"], "F5_MSE_cnt": mp_n["RMSE_count"] ** 2, "F5_MAE_cnt": mp_n["MAE_count"],
                "F5_Bias_pct": mp_n["Bias_pct"] - mc_n["Bias_pct"], "metric_extra_label": "Max_Spurious_Swing", "metric_extra_val": max_sw,
            })

        # Export compact Train 2024 + Test 2025 predictions for notebook 3-panel diagnostics
        for split_lbl, df_s, p_p3, p_st, p_hy in [
            ("TRAIN_2024", tr24, f5_preds_tr["Stat_P3_Champion"], f5_preds_tr[best_stand], f5_preds_tr[best_hyb]),
            ("TEST_2025", te25_common, f5_preds_te25["Stat_P3_Champion"], f5_preds_te25[best_stand], f5_preds_te25[best_hyb]),
        ]:
            best_pred_frames.append(pd.DataFrame({
                "split": split_lbl,
                "side": side,
                "station_id": df_s["station_id"].to_numpy(),
                "date": df_s["date"].to_numpy(),
                "hour": df_s["hour"].to_numpy(dtype=np.int16),
                "y_obs": df_s[y_col].to_numpy(dtype=np.float32),
                "exp_eff": df_s[exp_col].to_numpy(dtype=np.float32),
                "pred_rate_P3_F5": p_p3.astype(np.float32),
                "pred_rate_best_standalone_F5": p_st.astype(np.float32),
                "pred_rate_best_hybrid_F5": p_hy.astype(np.float32),
                "best_standalone_name": best_stand,
                "best_hybrid_name": best_hyb,
            }))

        summary_meta["sides"][side] = {
            "n_stations_common_2024": int(len(common_sids)),
            "n_stations_all_2025": int(te25_all["station_id"].nunique()),
            "coldstart_sids_2025": sorted(set(te25_all["station_id"].unique()) - common_sids),
            "P3_F5_TE25_wRMSE": round(ref_p3_f5_wrmse, 6),
            "R6_parity_abs_diff": float(r6_parity_diff),
            "OLS_neg_pred_pct_2024": round(ols_res["neg_pred_pct_tr"], 3),
            "OLS_neg_pred_pct_2025": round(ols_res["neg_pred_pct_eval0"], 3),
            "W11_W12_ablation_RF_CV24Q4_with": round(rf_cv_w11_sc, 6),
            "W11_W12_ablation_RF_CV24Q4_without": round(rf_no_w, 6),
            "W11_W12_ablation_GBDT_CV24Q4_with": round(best_sc_b4, 6),
            "W11_W12_ablation_GBDT_CV24Q4_without": round(gb_no_w, 6),
            "tuned_A2_CART_depth": best_d_a2,
            "tuned_A4_RF_mtry": best_mtry_a4,
            "tuned_A6_GBDT": {"depth": best_a6_cfg[0], "lr": best_a6_cfg[1], "n_trees": best_a6_cfg[2]},
            "tuned_A7_PyTorch": {"epochs": best_a7_cfg[0], "weight_decay": best_a7_cfg[1]},
            "tuned_B1_CART": {"depth": best_b1_cfg[0], "eta": best_b1_cfg[1]},
            "tuned_B3_RF": {"mtry": best_b3_cfg[0], "eta": best_b3_cfg[1]},
            "tuned_B4_GBDT": {"depth": best_b4_cfg[0], "lr": best_b4_cfg[1], "n_trees": best_b4_cfg[2], "reg_lambda": best_b4_cfg[3]},
            "tuned_B5_PyTorch": {"epochs": best_b5_cfg[0], "weight_decay": best_b5_cfg[1]},
            "tuned_B6_SuperBlend_weights": {nm: round(float(w), 4) for nm, w in zip(blend_names, w_blend)},
            "best_standalone_F5": best_stand,
            "best_hybrid_F5": best_hyb,
            "side_elapsed_sec": round(time.perf_counter() - ts_side, 1),
        }

    # Save ALL 9 verified artifacts cleanly
    pd.DataFrame(tuning_rows).to_csv(ML_DIR / "ml_00_2024q4_tuning.csv", index=False)
    pd.DataFrame(cart_cv_rows).to_csv(ML_DIR / "ml_03_cart_depth_cv.csv", index=False)
    pd.DataFrame(rf_imp_rows).to_csv(ML_DIR / "ml_04_rf_importance_mdi_mda.csv", index=False)
    pd.DataFrame(grand_rows).to_csv(ML_DIR / "ml_05_grand_comparison_2025_oos.csv", index=False)
    pd.DataFrame(exante60_rows).to_csv(ML_DIR / "ml_06_exante_60min_check.csv", index=False)
    pd.DataFrame(resilience_rows).to_csv(ML_DIR / "ml_07_resilience_coldstart_shocks.csv", index=False)
    pd.concat(best_pred_frames, ignore_index=True).to_parquet(ML_DIR / "ml_08_train_test_predictions_best.parquet", index=False)

    summary_meta["total_elapsed_sec"] = round(time.perf_counter() - t0, 1)
    summary_meta["artifacts"] = sorted([p.name for p in ML_DIR.iterdir()])
    with open(ML_DIR / "ml_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_meta, f, indent=2, ensure_ascii=False)

    print(f"\nALL COURSE ML BENCHMARKS COMPLETE in {summary_meta['total_elapsed_sec']:.1f}s!")
    print(f"Saved {len(summary_meta['artifacts'])} artifacts to {ML_DIR}")


if __name__ == "__main__":
    main()

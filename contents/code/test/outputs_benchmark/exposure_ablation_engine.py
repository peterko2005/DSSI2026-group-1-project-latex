"""
All-Model Exposure Time vs. Constant-60 (exp ≡ 60) Ablation Audit Engine (Round 8).

Rigorously tests the core claim ("暴露時間一定要計算") across ALL existing model
families from Rounds 1-7 (23 distinct models + 5 Round-6 filter stages) under
THREE exposure regimes on the exact same 2024 Train -> 2025 Common-Station OOS split (120 common of 123 total):
  1. `EXP_TROUGH`     : Project trough/full exposure (`exp_rent_eff`, `exp_ret_eff`).
  2. `CONST_60`       : Naive constant 60-min exposure (`exp ≡ 60.0` on ALL normal-op hours,
                        directly predicting raw hourly counts Y without computing exposure).
  3. `EXP_EMPTY_ONLY` : Targeted censoring regime (`exp_rent_eff` ONLY when `trough_bikes == 0`,
                        `60.0` whenever `trough_bikes > 0`; Return identical to `exp_ret_eff`
                        since full-dock O == 0 is already exact).

Evaluated transparently across FOUR Complementary Arenas:
  - Arena A: Observed Transaction Count Y on ALL Common Normal-Op Hours
  - Arena B: GOLD STANDARD Clean Uncensored Ground Truth (Zero-Stockout / Zero-Full Hours,
             Q1 vs Q2-Q4 split, AND Top-15 Bottleneck Stations at Peak Hours)
  - Arena C: Latent Demand Rate Truth (both Trough_wRMSE & EmptyOnly_wRMSE + Daily DM HAC)
  - Arena D: Downstream Operational Queue Impact (Ch. 3 exact M_t/M_t/1/C_i Kolmogorov ODE
             via scipy.linalg.expm on Top-15 Bottleneck Stations during 08-10h & 17-19h)

Strict Boundaries:
  - READ-ONLY with respect to `econ-5166-student-kit/`, `benchmark_engine.py`,
    `swarm_component_lab.py`, `shock_resilience_engine.py`, `course_ml_engine.py`,
    and all prior notebooks/artifacts.
  - All outputs saved exclusively inside `outputs_benchmark/exposure_artifacts/`.
"""
from __future__ import annotations

import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.linalg import expm

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

TEST_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent
EXP_DIR = OUT_DIR / "exposure_artifacts"
EXP_DIR.mkdir(parents=True, exist_ok=True)
SHOCK_DIR = OUT_DIR / "shock_artifacts"
ML_DIR = OUT_DIR / "ml_artifacts"
KIT_TROUGH_2024 = TEST_DIR.parents[6] / "econ-5166-student-kit" / "data" / "processed" / "youbike_trough_hourly" / "youbike_trough_hourly_2024.parquet"

for p in (str(TEST_DIR), str(OUT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import benchmark_engine as be  # noqa: E402
import course_ml_engine as cml  # noqa: E402
import shock_resilience_engine as sre  # noqa: E402
import swarm_component_lab as lab  # noqa: E402


# Locked 2024-Q4 CV M17 blend weights from Round 2 (ZERO 2025 leakage!)
M17_CV_WEIGHTS = {
    "Rent Y+": (0.5, 0.2, 0.3),    # (w_M16, w_M15a_GBDT, w_M15b_PyTorch)
    "Return Y-": (0.4, 0.2, 0.4),
}

# Key champions evaluated across ALL 3 regimes (EXP_TROUGH, CONST_60, EXP_EMPTY_ONLY)
EMPTY_ONLY_MODELS = {
    "M02_Baseline_NB2_FE",
    "M16_CHAMPION_DualGraph_QMLE",
    "M15a_Champ_plus_GBDT",
    "M15b_Champ_plus_PyTorch",
    "M17_GeoBlend_Ensemble",
    "P3_LowRank2_NoPol",
    "HYB_B3_P3_plus_RandomForest",
}


# ---------------------------------------------------------------------------
# 1. Exact M_t/M_t/1/C_i Birth-Death Kolmogorov ODE Solver (Chapter 3 Eq.)
# ---------------------------------------------------------------------------

def solve_birth_death_udf_1h(
    lam_h: float,
    mu_h: float,
    C: int,
    n_steps: int = 20,
    w_R: float = 1.0,
    w_D: float = 1.0,
    alpha_sl: float = 0.05,
) -> dict[str, Any]:
    """
    Exact numerical solution of Chapter 3's finite-capacity M_t/M_t/1/C_i birth-death
    Kolmogorov forward ODE over H = 1 hour via matrix exponential (`scipy.linalg.expm`)
    and Simpson quadrature on `n_steps` (even) subintervals:
      F(x) = int_0^1 lam * p(x, 0, tau) dtau
      G(x) = int_0^1 mu  * p(x, C, tau) dtau
      U(x) = w_R * F(x) + w_D * G(x)
    Returns exact F(x), G(x), U(x) vectors for all x in 0..C, optimal l*, and safe [l_lo, l_hi].
    """
    C = max(int(C), 5)
    lam = max(float(lam_h), 1e-6)
    mu = max(float(mu_h), 1e-6)
    S = C + 1

    # Generator matrix Q: row x -> column y
    Q = np.zeros((S, S), dtype=np.float64)
    idx = np.arange(S)
    # Birth (+1, return rate mu) for states 0..C-1
    Q[idx[:-1], idx[1:]] = mu
    # Death (-1, rent rate lam) for states 1..C
    Q[idx[1:], idx[:-1]] = lam
    Q[idx, idx] = -Q.sum(axis=1)

    dt = 1.0 / n_steps
    P_step = expm(Q * dt)

    # Propagate boundary column vectors e_0 and e_C backwards via P_step @ v
    # Note: (P(k*dt))_{x, 0} = (P_step^k @ e_0)_x! That's O(n_steps * C^2) instead of matrix-matrix!
    v0 = np.zeros(S, dtype=np.float64)
    v0[0] = 1.0
    vC = np.zeros(S, dtype=np.float64)
    vC[C] = 1.0

    # Composite Simpson weights on 0..n_steps (n_steps must be even)
    sw = np.ones(n_steps + 1, dtype=np.float64)
    sw[1:-1:2] = 4.0
    sw[2:-2:2] = 2.0
    sw *= dt / 3.0

    int_p0 = sw[0] * v0
    int_pC = sw[0] * vC
    for k in range(1, n_steps + 1):
        v0 = P_step @ v0
        vC = P_step @ vC
        int_p0 = int_p0 + sw[k] * v0
        int_pC = int_pC + sw[k] * vC

    F_vec = lam * int_p0
    G_vec = mu * int_pC
    U_vec = w_R * F_vec + w_D * G_vec
    l_star = int(np.argmin(U_vec))

    # Safe inventory interval [l_lo, l_hi] for Type-2 service level 1 - alpha_sl
    ok_lo = np.flatnonzero(F_vec <= alpha_sl * lam)
    ok_hi = np.flatnonzero(G_vec <= alpha_sl * mu)
    l_lo = int(ok_lo[0]) if len(ok_lo) > 0 else C
    l_hi = int(ok_hi[-1]) if len(ok_hi) > 0 else 0

    return {
        "F": F_vec,
        "G": G_vec,
        "U": U_vec,
        "l_star": l_star,
        "l_lo": l_lo,
        "l_hi": l_hi,
        "is_infeasible_bottleneck": bool(l_lo > l_hi),
    }


# ---------------------------------------------------------------------------
# 2. Causal Online Filter Wrappers (C14 & F5 Broadcast to ALL Normal-Op Rows)
# ---------------------------------------------------------------------------

def apply_c14_to_normop(
    df_normop: pd.DataFrame,
    pred_normop_raw: np.ndarray,
    fit_mask: np.ndarray,
    y_col: str,
    exp_col_regime: str,
    window_days: int = 14,
    prior_days: float = 3.0,
) -> np.ndarray:
    """
    Compute strictly causal trailing 14-day global ratio multiplier on `fit_mask`
    (valid_trough for EXP_TROUGH, all normop for CONST_60, valid_empty for EXP_EMPTY_ONLY)
    using ONLY `exp_col_regime`, then broadcast by date onto ALL normal-op rows.
    Matches `be.apply_causal_trailing_level_calibration` bit-for-bit on valid rows!
    """
    sub = df_normop.iloc[np.flatnonzero(fit_mask)]
    pr_sub = pred_normop_raw[fit_mask]
    dates = sub["date"].to_numpy()
    uniq_dates = np.sort(df_normop["date"].unique())
    y = sub[y_col].to_numpy(dtype=np.float64)
    exp = sub[exp_col_regime].to_numpy(dtype=np.float64)
    pred_cnt = pr_sub * exp

    day_df = (
        pd.DataFrame({"date": dates, "y": y, "p": pred_cnt})
        .groupby("date", sort=True)
        .sum()
        .reindex(uniq_dates, fill_value=0.0)
    )
    y_d = day_df["y"].to_numpy()
    p_d = day_df["p"].to_numpy()

    mult_by_date: dict[str, float] = {}
    for idx, d_str in enumerate(uniq_dates):
        if idx == 0:
            mult_by_date[d_str] = 1.0
        else:
            s0 = max(0, idx - window_days)
            n_hist = idx - s0
            sy = float(np.sum(y_d[s0:idx]))
            sp = float(np.sum(p_d[s0:idx]))
            mean_sp = sp / max(n_hist, 1)
            prior_mass = prior_days * mean_sp
            mult_by_date[d_str] = float(np.clip((sy + prior_mass) / max(sp + prior_mass, 1e-6), 0.5, 2.5))

    g_mult = df_normop["date"].map(mult_by_date).fillna(1.0).to_numpy(dtype=np.float64)
    return pred_normop_raw * g_mult


def apply_sre_filter_to_normop(
    df_normop: pd.DataFrame,
    df_all_panel_yr: pd.DataFrame,
    pred_normop_raw: np.ndarray,
    fit_mask: np.ndarray,
    y_col: str,
    exp_col_regime: str,
    stn_raw: pd.DataFrame,
    mode: str,
    params: dict[str, Any],
) -> np.ndarray:
    """
    Run strictly causal `sre.run_online_filter` (F0/F1/F3/F4/F5) on `fit_mask`
    using `exp_col_regime`, then broadcast M_total[s, d] onto ALL normal-op rows.
    Matches Round 6 & Round 7 bit-for-bit on `EXP_TROUGH`!
    """
    if mode == "F0_Static_Raw":
        return pred_normop_raw.copy()
    sub = df_normop.iloc[np.flatnonzero(fit_mask)].reset_index(drop=True)
    pr_sub = pred_normop_raw[fit_mask]
    tens = sre.build_daily_tensors(sub, df_all_panel_yr, pr_sub, y_col, exp_col_regime, stn_raw)
    out = sre.run_online_filter(tens, mode, params)
    norm_s = df_normop["station_id"].map(tens["sid_to_i"]).to_numpy(dtype=np.int32)
    norm_d = df_normop["date"].map(tens["d_to_j"]).to_numpy(dtype=np.int32)
    return pred_normop_raw * out["M_total"][norm_s, norm_d]


# ---------------------------------------------------------------------------
# 3. Four-Arena Evaluation Helper (Unified Across ALL Regimes & Models)
# ---------------------------------------------------------------------------

def evaluate_4arenas(
    df_normop: pd.DataFrame,
    pred_rate: np.ndarray,
    y_col: str,
    exp_trough_col: str,
    exp_empty_col: str,
    side: str,
    masks: dict[str, np.ndarray],
) -> dict[str, Any]:
    """
    Evaluate a model's per-minute rate `pred_rate` (so 60-min forecast Y60 = 60 * pred_rate)
    on ALL common normal-op hours across Arenas A, B, and C simultaneously!
    """
    y = df_normop[y_col].to_numpy(dtype=np.float64)
    pr = np.clip(np.asarray(pred_rate, dtype=np.float64), 0.0, 500.0)
    y60 = pr * 60.0

    # --- Arena A: Raw Observed Count Y on ALL Normal-Op Hours ---
    err_all = y - y60
    all_mse = float(np.mean(err_all ** 2))
    all_mae = float(np.mean(np.abs(err_all)))
    all_r2 = 1.0 - float(np.sum(err_all ** 2)) / max(float(np.sum((y - y.mean()) ** 2)), 1e-12)
    all_bias = (float(np.sum(y60)) / max(float(np.sum(y)), 1e-12) - 1.0) * 100.0

    # --- Arena B: Clean Uncensored Ground Truth ---
    def _cnt_stats(m: np.ndarray) -> tuple[float, float, float]:
        if not np.any(m):
            return np.nan, np.nan, np.nan
        ym, pm = y[m], y60[m]
        return (
            float(np.mean((ym - pm) ** 2)),
            float(np.mean(np.abs(ym - pm))),
            (float(np.sum(pm)) / max(float(np.sum(ym)), 1e-12) - 1.0) * 100.0,
        )

    unc_mse, unc_mae, unc_bias = _cnt_stats(masks["uncens_primary"])
    unc10_mse, unc10_mae, unc10_bias = _cnt_stats(masks["uncens_strict10"])
    q1_mse, _, q1_bias = _cnt_stats(masks["uncens_q1"])
    q24_mse, _, q24_bias = _cnt_stats(masks["uncens_q2q4"])
    bn_mse, bn_mae, bn_bias = _cnt_stats(masks["bottleneck_uncens_peak"])

    # --- Arena C: Latent Demand Rate Truth (Both Trough & EmptyOnly) ---
    def _rate_stats(m: np.ndarray, exp_c: str) -> tuple[float, float, float, float, float]:
        em = df_normop[exp_c].to_numpy(dtype=np.float64)[m]
        ym = y[m]
        prm = pr[m]
        obs_r = ym / em
        w_sum = float(np.sum(em))
        wmse = float(np.sum(em * (obs_r - prm) ** 2) / w_sum)
        wrmse = math.sqrt(wmse)
        ybar = float(np.sum(em * obs_r) / w_sum)
        wvar = float(np.sum(em * (obs_r - ybar) ** 2) / w_sum)
        wr2 = 1.0 - wmse / max(wvar, 1e-12)
        pred_c = prm * em
        mse_c = float(np.mean((ym - pred_c) ** 2))
        mae_c = float(np.mean(np.abs(ym - pred_c)))
        bias_c = (float(np.sum(pred_c)) / max(float(np.sum(ym)), 1e-12) - 1.0) * 100.0
        return wrmse, wr2, mse_c, mae_c, bias_c

    tr_wrmse, tr_wr2, tr_mse_c, tr_mae_c, tr_bias = _rate_stats(masks["valid_trough"], exp_trough_col)
    em_wrmse, em_wr2, em_mse_c, em_mae_c, em_bias = _rate_stats(masks["valid_empty"], exp_empty_col)

    return {
        "AllOp_MSE_Y": all_mse,
        "AllOp_MAE_Y": all_mae,
        "AllOp_R2_Y": all_r2,
        "AllOp_Bias_Y_pct": all_bias,
        "Uncens_MSE_Y": unc_mse,
        "Uncens_MAE_Y": unc_mae,
        "Uncens_Bias_pct": unc_bias,
        "Uncens_T10_MSE_Y": unc10_mse,
        "Uncens_T10_MAE_Y": unc10_mae,
        "Uncens_T10_Bias_pct": unc10_bias,
        "Uncens_Q1_MSE_Y": q1_mse,
        "Uncens_Q1_Bias_pct": q1_bias,
        "Uncens_Q2Q4_MSE_Y": q24_mse,
        "Uncens_Q2Q4_Bias_pct": q24_bias,
        "Bottleneck_Peak_Uncens_MSE_Y": bn_mse,
        "Bottleneck_Peak_Uncens_MAE_Y": bn_mae,
        "Bottleneck_Peak_Uncens_Bias_pct": bn_bias,
        "Trough_wRMSE": tr_wrmse,
        "Trough_wR2": tr_wr2,
        "Trough_MSE_cnt": tr_mse_c,
        "Trough_MAE_cnt": tr_mae_c,
        "Trough_Bias_pct": tr_bias,
        "EmptyOnly_wRMSE": em_wrmse,
        "EmptyOnly_wR2": em_wr2,
        "EmptyOnly_MSE_cnt": em_mse_c,
        "EmptyOnly_MAE_cnt": em_mae_c,
        "EmptyOnly_Bias_pct": em_bias,
    }


def dm_daily_count_mse(
    dates: np.ndarray, y: np.ndarray, y60_cand: np.ndarray, y60_ref: np.ndarray, mask: np.ndarray, max_lag: int = 7
) -> tuple[float, float]:
    """Daily paired Diebold-Mariano HAC test on count MSE over `mask`. Neg z => cand better."""
    from scipy import stats
    d_m = dates[mask]
    ec = (y[mask] - y60_cand[mask]) ** 2
    er = (y[mask] - y60_ref[mask]) ** 2
    df_d = pd.DataFrame({"date": d_m, "ec": ec, "er": er}).groupby("date", sort=True).mean()
    diff = (df_d["ec"] - df_d["er"]).to_numpy(dtype=np.float64)
    T = len(diff)
    if T < 10:
        return 0.0, 1.0
    d_bar = float(np.mean(diff))
    dc = diff - d_bar
    hac = float(np.dot(dc, dc) / T)
    for lag in range(1, min(max_lag, T - 1) + 1):
        w_b = 1.0 - lag / (max_lag + 1.0)
        hac += 2.0 * w_b * float(np.dot(dc[lag:], dc[:-lag]) / T)
    se = math.sqrt(max(hac / T, 1e-24))
    if se <= 1e-15 or abs(d_bar) <= 1e-15:
        return 0.0, 1.0
    z = d_bar / se
    p = float(2.0 * (1.0 - stats.norm.cdf(abs(z))))
    return float(z), p


# ---------------------------------------------------------------------------
# 4. Regime Model Trainer (Runs ALL 23 Models Cleanly Under Any Exposure Column)
# ---------------------------------------------------------------------------

def run_regime_models_for_side(
    regime: str,
    side: str,
    tr_df: pd.DataFrame,
    normop_tr24: pd.DataFrame,
    normop_te25: pd.DataFrame,
    y_col: str,
    exp_col: str,
    stn_raw: pd.DataFrame,
    stn_24_base: pd.DataFrame,
    unsup_24: dict[str, Any],
    ml_tuned_side: dict[str, Any],
    only_models: set[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """
    Train all requested models strictly on `tr_df` (2024 only!) using `exp_col`,
    returning raw per-minute rate predictions on BOTH `normop_tr24` and `normop_te25`!
    """
    out: dict[str, dict[str, Any]] = {}

    def _want(nm: str) -> bool:
        return (only_models is None) or (nm in only_models)

    # --- Round 1 Baselines ---
    same_tr = (len(tr_df) == len(normop_tr24))
    if _want("M01_HistGroupMean"):
        r = be.fit_predict_hist_baseline(tr_df, normop_te25, y_col, exp_col, side)
        r_tr = be.fit_predict_hist_baseline(tr_df, normop_tr24, y_col, exp_col, side)
        out["M01_HistGroupMean"] = {"round": "R1_Baseline", "K": 0, "G": r["G"], "pred_tr": r_tr["pred_test_raw"], "pred_te": r["pred_test_raw"]}

    if _want("M02_Baseline_NB2_FE"):
        r = be.fit_and_predict_glm_spec(
            tr_df, normop_te25, stn_raw, y_col, exp_col, spec="M02_Baseline_NB2_FE",
            model_name="M02_Baseline_NB2_FE", side=side, family="nb2", return_train_preds=same_tr,
        )
        p_tr_m = r["pred_train"] if same_tr else be.fit_and_predict_glm_spec(
            tr_df, normop_tr24, stn_raw, y_col, exp_col, spec="M02_Baseline_NB2_FE",
            model_name="M02_Baseline_NB2_FE", side=side, family="nb2", fixed_alpha=r["alpha"],
        )["pred_test_raw"]
        out["M02_Baseline_NB2_FE"] = {"round": "R1_Baseline", "K": r["K"], "G": r["G"], "pred_tr": p_tr_m, "pred_te": r["pred_test_raw"]}

    if _want("M03_Baseline_Poisson_FE"):
        r = be.fit_and_predict_glm_spec(
            tr_df, normop_te25, stn_raw, y_col, exp_col, spec="M03_Baseline_Poisson_FE",
            model_name="M03_Baseline_Poisson_FE", side=side, family="poisson", return_train_preds=same_tr,
        )
        p_tr_m = r["pred_train"] if same_tr else be.fit_and_predict_glm_spec(
            tr_df, normop_tr24, stn_raw, y_col, exp_col, spec="M03_Baseline_Poisson_FE",
            model_name="M03_Baseline_Poisson_FE", side=side, family="poisson",
        )["pred_test_raw"]
        out["M03_Baseline_Poisson_FE"] = {"round": "R1_Baseline", "K": r["K"], "G": r["G"], "pred_tr": p_tr_m, "pred_te": r["pred_test_raw"]}

    # --- Round 2-3 Rich Statistical & Dual-Graph ---
    if _want("M05_RichRegimePolicy"):
        r = be.fit_and_predict_glm_spec(
            tr_df, normop_te25, stn_raw, y_col, exp_col, spec="M05_RichRegimePolicy",
            model_name="M05_RichRegimePolicy", side=side, family="nb2", return_train_preds=same_tr,
        )
        p_tr_m = r["pred_train"] if same_tr else be.fit_and_predict_glm_spec(
            tr_df, normop_tr24, stn_raw, y_col, exp_col, spec="M05_RichRegimePolicy",
            model_name="M05_RichRegimePolicy", side=side, family="nb2", fixed_alpha=r["alpha"],
        )["pred_test_raw"]
        out["M05_RichRegimePolicy"] = {"round": "R2_Stat", "K": r["K"], "G": r["G"], "pred_tr": p_tr_m, "pred_te": r["pred_test_raw"]}

    if _want("M07_Poisson_RichRegime"):
        r = be.fit_and_predict_glm_spec(
            tr_df, normop_te25, stn_raw, y_col, exp_col, spec="M07_Poisson_RichRegime",
            model_name="M07_Poisson_RichRegime", side=side, family="poisson", return_train_preds=same_tr,
        )
        p_tr_m = r["pred_train"] if same_tr else be.fit_and_predict_glm_spec(
            tr_df, normop_tr24, stn_raw, y_col, exp_col, spec="M07_Poisson_RichRegime",
            model_name="M07_Poisson_RichRegime", side=side, family="poisson",
        )["pred_test_raw"]
        out["M07_Poisson_RichRegime"] = {"round": "R2_Stat", "K": r["K"], "G": r["G"], "pred_tr": p_tr_m, "pred_te": r["pred_test_raw"]}

    if _want("M10_Hierarchical_EB_Slopes"):
        r = be.fit_and_predict_glm_spec(
            tr_df, normop_te25, stn_raw, y_col, exp_col, spec="M10_Hierarchical_EB_Slopes",
            model_name="M10_Hierarchical_EB_Slopes", side=side, family="nb2",
            recency_halflife_days=120.0, lam_ridge=25.0, lam_lap=0.0, return_train_preds=same_tr,
        )
        p_tr_m = r["pred_train"] if same_tr else be.fit_and_predict_glm_spec(
            tr_df, normop_tr24, stn_raw, y_col, exp_col, spec="M10_Hierarchical_EB_Slopes",
            model_name="M10_Hierarchical_EB_Slopes", side=side, family="nb2",
            recency_halflife_days=120.0, lam_ridge=25.0, lam_lap=0.0, fixed_alpha=r["alpha"],
        )["pred_test_raw"]
        out["M10_Hierarchical_EB_Slopes"] = {"round": "R2_Stat", "K": r["K"], "G": r["G"], "pred_tr": p_tr_m, "pred_te": r["pred_test_raw"]}

    # M16_CHAMPION_DualGraph_QMLE (also serves as anchor for M15a, M15b, M17!)
    m16_tr_train_fit = None
    m16_no_tr = None
    m16_no_te = None
    m16_K, m16_G = 0, 0
    if any(_want(m) for m in ("M16_CHAMPION_DualGraph_QMLE", "M15a_Champ_plus_GBDT", "M15b_Champ_plus_PyTorch", "M17_GeoBlend_Ensemble")):
        r16 = be.fit_and_predict_glm_spec(
            tr_df, normop_te25, stn_raw, y_col, exp_col, spec="M16_CHAMPION_DualGraph_QMLE",
            model_name="M16_CHAMPION_DualGraph_QMLE", side=side, family="poisson",
            recency_halflife_days=120.0, lam_ridge=150.0, lam_lap=600.0, return_train_preds=True,
        )
        m16_tr_train_fit = r16["pred_train"]
        m16_no_tr = r16["pred_train"] if same_tr else be.fit_and_predict_glm_spec(
            tr_df, normop_tr24, stn_raw, y_col, exp_col, spec="M16_CHAMPION_DualGraph_QMLE",
            model_name="M16_CHAMPION_DualGraph_QMLE", side=side, family="poisson",
            recency_halflife_days=120.0, lam_ridge=150.0, lam_lap=600.0,
        )["pred_test_raw"]
        m16_no_te = r16["pred_test_raw"]
        m16_K, m16_G = int(r16["K"]), int(r16["G"])
        if _want("M16_CHAMPION_DualGraph_QMLE"):
            out["M16_CHAMPION_DualGraph_QMLE"] = {"round": "R3_DualGraph", "K": m16_K, "G": m16_G, "pred_tr": m16_no_tr, "pred_te": m16_no_te}

    # --- Round 2 ML/DL & Hybrid (M13, M14, M15a, M15b, M17) ---
    if _want("M13_Hist_Pois_GBDT"):
        s0_m13 = cml.fit_predict_s0_base_fe(tr_df, [normop_tr24, normop_te25], stn_raw, y_col, exp_col, recency_hl=120.0, zero_fe_floor=1e-4)
        X_tr_be = be._prepare_ml_matrix(tr_df, stn_raw)
        X_ntr_be = be._prepare_ml_matrix(normop_tr24, stn_raw)
        X_nte_be = be._prepare_ml_matrix(normop_te25, stn_raw)
        B_tr_be, [B_ntr_be, B_nte_be], ed_be = cml.quantize_features(X_tr_be, [X_ntr_be, X_nte_be], n_bins=32)
        nb_be = np.array([len(e) + 1 for e in ed_be], dtype=np.int32)
        r13 = cml.fit_predict_hist_pois_gbdt_multi(
            B_tr_be, [B_ntr_be, B_nte_be], nb_be, tr_df, y_col, exp_col,
            s0_m13["pred_tr"], s0_m13["preds_eval"],
            n_trees=60, max_depth=4, lr=0.06, reg_lambda=40.0, recency_hl=120.0, seed=42,
        )
        out["M13_Hist_Pois_GBDT"] = {"round": "R2_ML_DL", "K": 60, "G": s0_m13["G"], "pred_tr": r13["preds_eval"][0], "pred_te": r13["preds_eval"][1]}

    if _want("M14_PyTorch_Pois_EmbedNet"):
        r14 = be.fit_pytorch_nb2_net(
            tr_df, normop_te25, stn_raw, y_col, exp_col, model_name="M14_PyTorch_Pois_EmbedNet",
            side=side, loss_type="poisson", epochs=12, batch_size=8192, recency_halflife_days=120.0, seed=42,
        )
        # Predict normop_tr24 cleanly via same PyTorch architecture on tr_df -> normop_tr24 (only needed if exp0 rows exist)
        r14_tr = be.fit_pytorch_nb2_net(
            tr_df, normop_tr24, stn_raw, y_col, exp_col, model_name="M14_PyTorch_Pois_EmbedNet",
            side=side, loss_type="poisson", epochs=12, batch_size=8192, recency_halflife_days=120.0, seed=42,
        )
        out["M14_PyTorch_Pois_EmbedNet"] = {"round": "R2_ML_DL", "K": r14["K"], "G": 0, "pred_tr": r14_tr["pred_test_raw"], "pred_te": r14["pred_test_raw"]}

    m15a_tr, m15a_te = None, None
    if _want("M15a_Champ_plus_GBDT") or _want("M17_GeoBlend_Ensemble"):
        X_tr_be = be._prepare_ml_matrix(tr_df, stn_raw)
        X_ntr_be = be._prepare_ml_matrix(normop_tr24, stn_raw)
        X_nte_be = be._prepare_ml_matrix(normop_te25, stn_raw)
        B_tr_be, [B_ntr_be, B_nte_be], ed_be = cml.quantize_features(X_tr_be, [X_ntr_be, X_nte_be], n_bins=32)
        nb_be = np.array([len(e) + 1 for e in ed_be], dtype=np.int32)
        r15a = cml.fit_predict_hist_pois_gbdt_multi(
            B_tr_be, [B_ntr_be, B_nte_be], nb_be, tr_df, y_col, exp_col,
            m16_tr_train_fit, [m16_no_tr, m16_no_te],
            n_trees=60, max_depth=4, lr=0.06, reg_lambda=40.0, recency_hl=120.0, seed=42,
        )
        m15a_tr, m15a_te = r15a["preds_eval"][0], r15a["preds_eval"][1]
        if _want("M15a_Champ_plus_GBDT"):
            out["M15a_Champ_plus_GBDT"] = {"round": "R2_ML_DL", "K": m16_K + 60, "G": m16_G, "pred_tr": m15a_tr, "pred_te": m15a_te}

    m15b_tr, m15b_te, m15b_K = None, None, 0
    if _want("M15b_Champ_plus_PyTorch") or _want("M17_GeoBlend_Ensemble"):
        # Fit once and predict on BOTH normop_tr24 and normop_te25 using cml.fit_predict_pytorch_multi-style helper on be features
        r15b_both = _fit_pytorch_be_multi(
            tr_df, [normop_tr24, normop_te25], stn_raw, y_col, exp_col,
            init_tr=m16_tr_train_fit, init_evals=[m16_no_tr, m16_no_te],
            epochs=8, batch_size=8192, lr=1.5e-3, weight_decay=3e-3, recency_hl=120.0, seed=42,
        )
        m15b_tr, m15b_te = r15b_both["preds_eval"][0], r15b_both["preds_eval"][1]
        m15b_K = int(r15b_both["K"])
        if _want("M15b_Champ_plus_PyTorch"):
            out["M15b_Champ_plus_PyTorch"] = {"round": "R2_ML_DL", "K": m16_K + m15b_K, "G": m16_G, "pred_tr": m15b_tr, "pred_te": m15b_te}

    if _want("M17_GeoBlend_Ensemble"):
        w16, w15a, w15b = M17_CV_WEIGHTS[side]
        eps = 1e-8
        p17_tr = np.exp(w16 * np.log(np.maximum(m16_no_tr, eps)) + w15a * np.log(np.maximum(m15a_tr, eps)) + w15b * np.log(np.maximum(m15b_tr, eps)))
        p17_te = np.exp(w16 * np.log(np.maximum(m16_no_te, eps)) + w15a * np.log(np.maximum(m15a_te, eps)) + w15b * np.log(np.maximum(m15b_te, eps)))
        out["M17_GeoBlend_Ensemble"] = {"round": "R2_ML_DL", "K": m16_K + 60 + m15b_K, "G": m16_G, "pred_tr": p17_tr, "pred_te": p17_te}

    # --- Round 5 Parsimonious Family (P0, P2, P3, P5) ---
    p3_tr_fit, p3_no_tr, p3_no_te = None, None, None
    p_specs = [
        ("P0_UltraLean_OpenMap_NoPol", "B4c_OpenMap"),
        ("P2_LowRank1_NoPol", "B4b_LowRank_r1"),
        ("P3_LowRank2_NoPol", "B4b_LowRank_r2"),
        ("P5_LowRank4_NoPol", "B4b_LowRank_r4"),
    ]
    for p_nm, sp_code in p_specs:
        need_p3 = (p_nm == "P3_LowRank2_NoPol") and any(_want(m) for m in ("P3_LowRank2_NoPol", "HYB_B3_P3_plus_RandomForest", "HYB_B5_P3_plus_PyTorch"))
        if not (_want(p_nm) or need_p3):
            continue
        rp = lab.fit_custom_poisson_fe(
            tr_df, {}, stn_24_base, y_col, exp_col, p_nm, side,
            sre.CHAMP_RAIN, sre.CHAMP_TEMP, sre.CHAMP_RHYTHM, sre.CHAMP_EVENT,
            sp_code, sre.CHAMP_POLICY, recency_halflife_days=sre.CHAMP_HL,
            lam_ridge=120.0, zero_fe_floor=sre.CHAMP_ZERO_FE_FLOOR, return_preds=True,
        )
        p_ntr = lab.predict_from_state(
            rp["predict_fn_state"], normop_tr24, stn_24_base,
            sre.CHAMP_RAIN, sre.CHAMP_TEMP, sre.CHAMP_RHYTHM, sre.CHAMP_EVENT,
            sre.CHAMP_POLICY, lam_ridge=120.0, zero_fe_floor=sre.CHAMP_ZERO_FE_FLOOR,
        )
        p_nte = lab.predict_from_state(
            rp["predict_fn_state"], normop_te25, stn_24_base,
            sre.CHAMP_RAIN, sre.CHAMP_TEMP, sre.CHAMP_RHYTHM, sre.CHAMP_EVENT,
            sre.CHAMP_POLICY, lam_ridge=120.0, zero_fe_floor=sre.CHAMP_ZERO_FE_FLOOR,
        )
        if p_nm == "P3_LowRank2_NoPol":
            p3_tr_fit = rp["preds"]["TRAIN"]
            p3_no_tr = p_ntr
            p3_no_te = p_nte
            p3_K, p3_G = rp["K"], rp["G"]
        if _want(p_nm):
            out[p_nm] = {"round": "R5_Parsimonious", "K": rp["K"], "G": rp["G"], "pred_tr": p_ntr, "pred_te": p_nte}

    # --- Round 7 Course ML (Standalone & Hybrid) ---
    need_trees = any(_want(m) for m in ("ML_A2_CART_Tree", "ML_A3_Bagging_Trees", "ML_A4_RandomForest", "HYB_B3_P3_plus_RandomForest"))
    if need_trees:
        X_tr_ml, _ = cml.build_ml_feature_matrix(tr_df, unsup_24, include_w11_w12=True, n_pca_for_trees=8)
        X_ntr_ml, _ = cml.build_ml_feature_matrix(normop_tr24, unsup_24, include_w11_w12=True, n_pca_for_trees=8)
        X_nte_ml, _ = cml.build_ml_feature_matrix(normop_te25, unsup_24, include_w11_w12=True, n_pca_for_trees=8)
        B_tr_ml, [B_ntr_ml, B_nte_ml], ed_ml = cml.quantize_features(X_tr_ml, [X_ntr_ml, X_nte_ml], n_bins=32)
        nb_ml = np.array([len(e) + 1 for e in ed_ml], dtype=np.int32)
        F_ml = B_tr_ml.shape[1]
        y_tr_v = tr_df[y_col].to_numpy(dtype=np.float64)
        e_tr_v = tr_df[exp_col].to_numpy(dtype=np.float64)

    if _want("ML_A1_OLS_Linear"):
        r_ols = cml.fit_predict_ols_fe_ridge(tr_df, [normop_tr24, normop_te25], unsup_24, y_col, exp_col, ridge_lam=50.0)
        out["ML_A1_OLS_Linear"] = {"round": "R7_CourseML", "K": r_ols["K"], "G": r_ols["G"], "pred_tr": r_ols["preds_eval"][0], "pred_te": r_ols["preds_eval"][1]}

    if _want("ML_A2_CART_Tree"):
        d_a2 = int(ml_tuned_side["tuned_A2_CART_depth"])
        r_a2 = cml.fit_forest_ensemble(
            B_tr_ml, [B_ntr_ml, B_nte_ml], y_tr_v, e_tr_v, nb_ml, y_tr_v, e_tr_v,
            n_trees=1, max_depth=d_a2, mtry=F_ml, min_leaf_den=600.0, reg_lambda=0.0,
            val_clip=(1e-4, 500.0), min_gain=0.05, residual_sign=1.0, seed=42, n_workers=1,
        )
        out["ML_A2_CART_Tree"] = {"round": "R7_CourseML", "K": int(2 ** d_a2), "G": 0, "pred_tr": r_a2["preds_eval"][0], "pred_te": r_a2["preds_eval"][1]}

    if _want("ML_A3_Bagging_Trees"):
        bag_d = min(max(int(ml_tuned_side["tuned_A2_CART_depth"]), 10), 12)
        r_a3 = cml.fit_forest_ensemble(
            B_tr_ml, [B_ntr_ml, B_nte_ml], y_tr_v, e_tr_v, nb_ml, y_tr_v, e_tr_v,
            n_trees=24, max_depth=bag_d, mtry=F_ml, min_leaf_den=400.0, reg_lambda=0.0,
            val_clip=(1e-4, 500.0), min_gain=0.02, residual_sign=1.0, seed=101, n_workers=6,
        )
        out["ML_A3_Bagging_Trees"] = {"round": "R7_CourseML", "K": 24, "G": 0, "pred_tr": r_a3["preds_eval"][0], "pred_te": r_a3["preds_eval"][1]}

    if _want("ML_A4_RandomForest"):
        bag_d = min(max(int(ml_tuned_side["tuned_A2_CART_depth"]), 10), 12)
        mt_a4 = int(ml_tuned_side["tuned_A4_RF_mtry"])
        r_a4 = cml.fit_forest_ensemble(
            B_tr_ml, [B_ntr_ml, B_nte_ml], y_tr_v, e_tr_v, nb_ml, y_tr_v, e_tr_v,
            n_trees=24, max_depth=bag_d, mtry=mt_a4, min_leaf_den=400.0, reg_lambda=0.0,
            val_clip=(1e-4, 500.0), min_gain=0.02, residual_sign=1.0, seed=202, n_workers=6,
        )
        out["ML_A4_RandomForest"] = {"round": "R7_CourseML", "K": 24, "G": 0, "pred_tr": r_a4["preds_eval"][0], "pred_te": r_a4["preds_eval"][1]}

    if _want("ML_A5_PCA_Ridge_GLM"):
        r_a5 = cml.fit_predict_pca_gmm_glm(tr_df, [normop_tr24, normop_te25], unsup_24, y_col, exp_col)
        out["ML_A5_PCA_Ridge_GLM"] = {"round": "R7_CourseML", "K": r_a5["K"], "G": r_a5["G"], "pred_tr": r_a5["preds_eval"][0], "pred_te": r_a5["preds_eval"][1]}

    if _want("HYB_B3_P3_plus_RandomForest"):
        dmax = float(tr_df["days_from_2024_01_01"].max())
        ow = np.exp(-np.log(2.0) * (dmax - tr_df["days_from_2024_01_01"].to_numpy(dtype=np.float64)) / sre.CHAMP_HL)
        ow *= len(ow) / ow.sum()
        mu0 = np.maximum(p3_tr_fit * e_tr_v, 1e-6)
        g_v = ow * (mu0 - y_tr_v)
        h_v = ow * mu0
        mt_b3 = int(ml_tuned_side["tuned_B3_RF"]["mtry"])
        eta_b3 = float(ml_tuned_side["tuned_B3_RF"]["eta"])
        r_b3 = cml.fit_forest_ensemble(
            B_tr_ml, [B_ntr_ml, B_nte_ml], g_v, h_v, nb_ml, y_tr_v, e_tr_v,
            n_trees=24, max_depth=8, mtry=mt_b3, min_leaf_den=150.0, reg_lambda=50.0,
            val_clip=(-0.7, 0.7), min_gain=3.0, residual_sign=-1.0, anchor_tr=p3_tr_fit,
            shrink_eta=eta_b3, seed=404, n_workers=6,
        )
        out["HYB_B3_P3_plus_RandomForest"] = {
            "round": "R7_HybridML", "K": p3_K + 24, "G": p3_G,
            "pred_tr": p3_no_tr * np.exp(eta_b3 * r_b3["preds_eval"][0]),
            "pred_te": p3_no_te * np.exp(eta_b3 * r_b3["preds_eval"][1]),
        }

    if _want("HYB_B5_P3_plus_PyTorch"):
        ep_b5 = int(ml_tuned_side["tuned_B5_PyTorch"]["epochs"])
        wd_b5 = float(ml_tuned_side["tuned_B5_PyTorch"]["weight_decay"])
        r_b5 = cml.fit_predict_pytorch_multi(
            tr_df, [normop_tr24, normop_te25], unsup_24, y_col, exp_col,
            init_tr=p3_tr_fit, init_evals=[p3_no_tr, p3_no_te],
            epochs=ep_b5, batch_size=8192, lr=1.5e-3, weight_decay=wd_b5,
            recency_hl=sre.CHAMP_HL, seed=42,
        )
        out["HYB_B5_P3_plus_PyTorch"] = {
            "round": "R7_HybridML", "K": p3_K + r_b5["K"], "G": p3_G,
            "pred_tr": r_b5["preds_eval"][0], "pred_te": r_b5["preds_eval"][1],
        }

    return out


def _fit_pytorch_be_multi(
    tr_df: pd.DataFrame,
    eval_dfs: list[pd.DataFrame],
    stn_raw: pd.DataFrame,
    y_col: str,
    exp_col: str,
    init_tr: np.ndarray,
    init_evals: list[np.ndarray],
    epochs: int = 8,
    batch_size: int = 8192,
    lr: float = 1.5e-3,
    weight_decay: float = 3e-3,
    recency_hl: float = 120.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Exact Round-2 `M15b_Champ_plus_PyTorch` residual net that predicts on multiple eval_dfs in 1 fit."""
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(4)

    station_order = sorted(tr_df["station_id"].unique().tolist())
    sid_to_i = {s: i for i, s in enumerate(station_order)}
    n_st = len(station_order)

    X_tr_raw = be._prepare_ml_matrix(tr_df, stn_raw)
    X_ev_raws = [be._prepare_ml_matrix(de, stn_raw) for de in eval_dfs]
    mu_x = X_tr_raw.mean(axis=0, keepdims=True)
    sd_x = np.maximum(X_tr_raw.std(axis=0, keepdims=True), 1e-6)
    X_tr = np.ascontiguousarray(((X_tr_raw - mu_x) / sd_x).astype(np.float32))
    X_evs = [np.ascontiguousarray(((Xe - mu_x) / sd_x).astype(np.float32)) for Xe in X_ev_raws]

    st_tr = tr_df["station_id"].map(sid_to_i).to_numpy(dtype=np.int64, copy=True)
    hr_tr = tr_df["hour"].to_numpy(dtype=np.int64, copy=True)
    dw_tr = (tr_df["day_of_week"].to_numpy(dtype=np.int64, copy=True) - 1)
    y_tr = tr_df[y_col].to_numpy(dtype=np.float32, copy=True)
    off_tr = np.log(tr_df[exp_col].to_numpy(dtype=np.float32, copy=True))
    base_tr = np.log(np.maximum(init_tr, 1e-6)).astype(np.float32)

    d_max = float(tr_df["days_from_2024_01_01"].max())
    age = d_max - tr_df["days_from_2024_01_01"].to_numpy(dtype=np.float32, copy=True)
    w_tr = np.exp(-math.log(2.0) * age / recency_hl).astype(np.float32)
    w_tr = w_tr * (len(w_tr) / float(w_tr.sum()))

    class ResNet(nn.Module):
        def __init__(self, n_s: int, n_c: int):
            super().__init__()
            self.emb_st = nn.Embedding(n_s, 16)
            self.emb_hr = nn.Embedding(24, 10)
            self.emb_dw = nn.Embedding(7, 4)
            in_d = 16 + 10 + 4 + n_c
            self.net = nn.Sequential(
                nn.Linear(in_d, 64), nn.LayerNorm(64), nn.SiLU(), nn.Dropout(0.18),
                nn.Linear(64, 64), nn.LayerNorm(64), nn.SiLU(), nn.Dropout(0.18),
                nn.Linear(64, 1),
            )
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

        def forward(self, st, hr, dw, x):
            h = torch.cat([self.emb_st(st), self.emb_hr(hr), self.emb_dw(dw), x], dim=-1)
            return 0.7 * torch.tanh(self.net(h).squeeze(-1))

    model = ResNet(n_st, X_tr.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    act = init_tr > 0.0
    ix = np.flatnonzero(act)
    t_st = torch.from_numpy(st_tr[ix])
    t_hr = torch.from_numpy(hr_tr[ix])
    t_dw = torch.from_numpy(dw_tr[ix])
    t_x = torch.from_numpy(X_tr[ix])
    t_y = torch.from_numpy(y_tr[ix])
    t_off = torch.from_numpy(off_tr[ix] + base_tr[ix])
    t_w = torch.from_numpy(w_tr[ix])
    N = len(ix)

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(N)
        for s0 in range(0, N, batch_size):
            b = perm[s0 : s0 + batch_size]
            opt.zero_grad(set_to_none=True)
            eta = torch.clamp(t_off[b] + model(t_st[b], t_hr[b], t_dw[b], t_x[b]), -18.0, 12.0)
            loss = (t_w[b] * (torch.exp(eta) - t_y[b] * eta)).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()

    model.eval()
    preds = []
    for k, de in enumerate(eval_dfs):
        st_a = de["station_id"].map(sid_to_i).to_numpy(dtype=np.int64, copy=True)
        hr_a = de["hour"].to_numpy(dtype=np.int64, copy=True)
        dw_a = (de["day_of_week"].to_numpy(dtype=np.int64, copy=True) - 1)
        b_a = np.log(np.maximum(init_evals[k], 1e-6)).astype(np.float32)
        act_e = init_evals[k] > 0.0
        out_p = np.zeros(len(de), dtype=np.float64)
        with torch.no_grad():
            for s0 in range(0, len(de), 32768):
                s1 = min(s0 + 32768, len(de))
                er = model(
                    torch.from_numpy(st_a[s0:s1]),
                    torch.from_numpy(hr_a[s0:s1]),
                    torch.from_numpy(dw_a[s0:s1]),
                    torch.from_numpy(X_evs[k][s0:s1]),
                ).numpy()
                out_p[s0:s1] = np.exp(np.clip(b_a[s0:s1] + er, -15.0, 6.0))
        out_p[~act_e] = 0.0
        preds.append(out_p)
    return {"K": int(sum(p.numel() for p in model.parameters())), "preds_eval": preds}


# ---------------------------------------------------------------------------
# 5. Master Pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    t0 = time.perf_counter()
    print("=== All-Model Exposure Time vs. Constant-60 (exp ≡ 60) Ablation Audit (Round 8) ===")

    # Load locked 2024-Q4 params from Rounds 6 & 7 (ZERO 2025 leakage!)
    with open(SHOCK_DIR / "shock_summary.json", "r", encoding="utf-8") as f:
        r6_sum = json.load(f)
    r6_base_df = pd.read_csv(SHOCK_DIR / "shock_01_baseline_2025_oos.csv")
    with open(ML_DIR / "ml_summary.json", "r", encoding="utf-8") as f:
        r7_sum = json.load(f)

    print("Loading derived datasets, augmenting causal weather, & reading 2024 official BikesCapacity...")
    panel = pd.read_parquet(TEST_DIR / "derived_data" / "panel_minute_floored_2024_2025.parquet")
    panel = lab.augment_causal_weather(panel)
    panel = cml._add_diurnal_harmonics(panel)
    stn_raw = pd.read_csv(TEST_DIR / "derived_data" / "station_continuous_features.csv", dtype={"station_id": str})

    # Construct CONST_60 & EXP_EMPTY_ONLY exposure columns cleanly
    panel["const60"] = 60.0
    panel["exp_empty_only_rent"] = np.where(panel["trough_bikes"].to_numpy() == 0.0, panel["exp_rent_eff"].to_numpy(), 60.0)
    panel["exp_empty_only_ret"] = panel["exp_ret_eff"].to_numpy()  # O == 0 already exact!
    normop_flag = panel["is_full_normal_op"] & (~panel["is_tdx_blackout"]) & panel["has_complete_weather"]
    panel["valid_op"] = normop_flag
    panel["valid_empty_rent"] = normop_flag & (panel["exp_empty_only_rent"] >= 1.0)
    panel["valid_empty_ret"] = panel["valid_ret"]

    # Read official 2024 median BikesCapacity C_i strictly from read-only 2024 trough file (zero 2025 leakage!)
    trough24_cap = pd.read_parquet(KIT_TROUGH_2024, columns=["station_id", "BikesCapacity"])
    trough24_cap["station_id"] = trough24_cap["station_id"].astype(str)
    cap_map = trough24_cap.groupby("station_id")["BikesCapacity"].median().dropna().round().astype(int).to_dict()
    name_map = stn_raw.set_index("station_id")["station_name_short"].to_dict()

    p24_all = panel[panel["year"] == 2024]
    p25_all = panel[panel["year"] == 2025]
    stn_24_base = lab.build_train_only_station_svd(p24_all, stn_raw, semester_only=False)
    unsup_24 = cml.fit_unsupervised_course_features(p24_all, stn_24_base, save_tables=False)

    # Master collectors
    arena_rows: list[dict[str, Any]] = []
    bottleneck_rows: list[dict[str, Any]] = []
    exante60_rows: list[dict[str, Any]] = []
    sparsity_rows: list[dict[str, Any]] = []
    parquet_frames: list[pd.DataFrame] = []
    summary_meta: dict[str, Any] = {
        "n_stations_total": int(panel["station_id"].nunique()),
        "n_stations_stn_features": int(stn_raw["station_id"].nunique()),
        "sides": {},
        "regime_sample_sizes": {},
    }

    # Store P3+F5 predictions on normop_te25 for BOTH Rent & Return across all 3 regimes for Arena D Queue ODE!
    queue_preds_te25: dict[tuple[str, str], np.ndarray] = {}
    normop_te25_by_side: dict[str, pd.DataFrame] = {}
    top15_bottleneck_sids: dict[str, list[str]] = {}

    for side in ("Rent Y+", "Return Y-"):
        ts = time.perf_counter()
        print(f"\n==================== {side} ====================")
        y_col = "y_rent" if side == "Rent Y+" else "y_ret"
        exp_tr_col = "exp_rent_eff" if side == "Rent Y+" else "exp_ret_eff"
        exp_em_col = "exp_empty_only_rent" if side == "Rent Y+" else "exp_empty_only_ret"
        v_tr_col = "valid_rent" if side == "Rent Y+" else "valid_ret"
        v_em_col = "valid_empty_rent" if side == "Rent Y+" else "valid_empty_ret"
        f_params = r6_sum["tuned_params"][side]
        ml_tuned = r7_sum["sides"][side]

        # Common 2024-active stations (identical across all rounds!)
        tr24_trough = p24_all[p24_all[v_tr_col]].reset_index(drop=True)
        common_sids = set(tr24_trough["station_id"].unique())
        normop_tr24 = p24_all[p24_all["valid_op"] & p24_all["station_id"].isin(common_sids)].reset_index(drop=True)
        normop_te25 = p25_all[p25_all["valid_op"] & p25_all["station_id"].isin(common_sids)].reset_index(drop=True)
        tr24_const60 = normop_tr24  # ALL normal-op hours in 2024 (incl. exp=0!)
        tr24_empty = p24_all[p24_all[v_em_col] & p24_all["station_id"].isin(common_sids)].reset_index(drop=True)
        normop_te25_by_side[side] = normop_te25

        summary_meta["regime_sample_sizes"][side] = {
            "TR24_EXP_TROUGH_N": int(len(tr24_trough)),
            "TR24_CONST_60_N": int(len(tr24_const60)),
            "TR24_EXP_EMPTY_ONLY_N": int(len(tr24_empty)),
            "TE25_ALL_NORMALOP_N": int(len(normop_te25)),
            "TE25_EXP_TROUGH_VALID_N": int(normop_te25[v_tr_col].sum()),
            "TE25_EXP_EMPTY_VALID_N": int(normop_te25[v_em_col].sum()),
        }
        print(
            f"  Train N: EXP_TROUGH={len(tr24_trough):,} | CONST_60={len(tr24_const60):,} | "
            f"EXP_EMPTY_ONLY={len(tr24_empty):,} || Test All Normal-Op N={len(normop_te25):,}"
        )

        # Select Top-15 Highest-Stockout (Rent) / Highest-Full-Risk (Return) stations STRICTLY on 2024 weekday peaks (08-10h, 17-19h)!
        pk24 = normop_tr24[(normop_tr24["weekday"] == 1) & normop_tr24["hour"].isin([8, 9, 10, 17, 18, 19])]
        if side == "Rent Y+":
            censor_rate_24 = pk24.groupby("station_id").apply(lambda g: float((g["trough_bikes"] == 0).mean()), include_groups=False)
        else:
            censor_rate_24 = pk24.groupby("station_id").apply(lambda g: float((g["exp_ret_eff"] < 60.0).mean()), include_groups=False)
        top15_sids = censor_rate_24.sort_values(ascending=False).head(15).index.tolist()
        top15_bottleneck_sids[side] = top15_sids
        print(f"  Top-15 2024 Peak Bottleneck Stations ({side}): {[name_map.get(s, s) for s in top15_sids[:6]]} ...")

        # Build exact evaluation masks on normop_tr24 & normop_te25
        def _build_masks(df_no: pd.DataFrame) -> dict[str, np.ndarray]:
            vt = df_no[v_tr_col].to_numpy(dtype=bool)
            ve = df_no[v_em_col].to_numpy(dtype=bool)
            vo = np.ones(len(df_no), dtype=bool)
            pk = (df_no["weekday"].to_numpy() == 1) & df_no["hour"].isin([8, 9, 10, 17, 18, 19]).to_numpy()
            bn = df_no["station_id"].isin(top15_sids).to_numpy()
            q1 = df_no["month"].to_numpy() <= 3
            q24 = df_no["month"].to_numpy() >= 4
            if side == "Rent Y+":
                unc_p = df_no["trough_bikes"].to_numpy() >= 5.0
                unc_10 = df_no["trough_bikes"].to_numpy() >= 10.0
            else:
                unc_p = df_no["exp_ret_eff"].to_numpy() == 60.0
                unc_10 = unc_p.copy()
            return {
                "valid_trough": vt,
                "valid_empty": ve,
                "valid_op": vo,
                "uncens_primary": unc_p,
                "uncens_strict10": unc_10,
                "uncens_q1": unc_p & q1,
                "uncens_q2q4": unc_p & q24,
                "bottleneck_uncens_peak": bn & pk & unc_p,
            }

        masks_tr = _build_masks(normop_tr24)
        masks_te = _build_masks(normop_te25)

        # ---- Train ALL Models under EXP_TROUGH, CONST_60, and (for key champions) EXP_EMPTY_ONLY ----
        print(f"  [Regime 1/3] Training ALL 23 models under EXP_TROUGH ({exp_tr_col})...")
        mods_trough = run_regime_models_for_side(
            "EXP_TROUGH", side, tr24_trough, normop_tr24, normop_te25,
            y_col, exp_tr_col, stn_raw, stn_24_base, unsup_24, ml_tuned, only_models=None,
        )

        print("  [Regime 2/3] Training ALL 23 models under CONST_60 (exp ≡ 60.0)...")
        mods_const60 = run_regime_models_for_side(
            "CONST_60", side, tr24_const60, normop_tr24, normop_te25,
            y_col, "const60", stn_raw, stn_24_base, unsup_24, ml_tuned, only_models=None,
        )

        if side == "Rent Y+":
            print(f"  [Regime 3/3] Training 7 key champions under EXP_EMPTY_ONLY ({exp_em_col})...")
            mods_empty = run_regime_models_for_side(
                "EXP_EMPTY_ONLY", side, tr24_empty, normop_tr24, normop_te25,
                y_col, exp_em_col, stn_raw, stn_24_base, unsup_24, ml_tuned, only_models=EMPTY_ONLY_MODELS,
            )
        else:
            print("  [Regime 3/3] Return Y- EXP_EMPTY_ONLY is exact identity to EXP_TROUGH (O==0 full-dock censoring)...")
            mods_empty = {k: mods_trough[k] for k in EMPTY_ONLY_MODELS if k in mods_trough}

        regime_bundles = [
            ("EXP_TROUGH", mods_trough, exp_tr_col, "valid_trough"),
            ("CONST_60", mods_const60, "const60", "valid_op"),
            ("EXP_EMPTY_ONLY", mods_empty, exp_em_col, "valid_empty"),
        ]

        # Store evaluated 2025 online predictions for paired DM HAC & bottleneck breakdown & parquet export
        eval_preds_te: dict[tuple[str, str, str], np.ndarray] = {}  # (model, regime, track) -> pred_rate on normop_te25
        eval_preds_tr: dict[tuple[str, str, str], np.ndarray] = {}  # (model, regime, track) -> pred_rate on normop_tr24

        # Pre-evaluate every (regime, model, track)
        for reg_name, mods_dict, reg_exp_col, fit_mask_key in regime_bundles:
            fm_tr = masks_tr[fit_mask_key]
            fm_te = masks_te[fit_mask_key]

            for m_name, md in mods_dict.items():
                p_tr_raw = md["pred_tr"]
                p_te_raw = md["pred_te"]
                round_grp = md["round"]
                K_m, G_m = md["K"], md["G"]

                # Determine tracks for this model
                tracks: list[tuple[str, np.ndarray, np.ndarray]] = [("RAW", p_tr_raw, p_te_raw)]

                if round_grp in ("R1_Baseline", "R2_Stat", "R3_DualGraph", "R2_ML_DL"):
                    p_tr_c14 = apply_c14_to_normop(normop_tr24, p_tr_raw, fm_tr, y_col, reg_exp_col)
                    p_te_c14 = apply_c14_to_normop(normop_te25, p_te_raw, fm_te, y_col, reg_exp_col)
                    tracks.append(("Online_C14", p_tr_c14, p_te_c14))
                    if m_name in ("M16_CHAMPION_DualGraph_QMLE", "M17_GeoBlend_Ensemble"):
                        p_tr_f5 = apply_sre_filter_to_normop(normop_tr24, p24_all, p_tr_raw, fm_tr, y_col, reg_exp_col, stn_raw, "F5_Adaptive_HQ_PG", f_params["F5_Adaptive_HQ_PG"])
                        p_te_f5 = apply_sre_filter_to_normop(normop_te25, p25_all, p_te_raw, fm_te, y_col, reg_exp_col, stn_raw, "F5_Adaptive_HQ_PG", f_params["F5_Adaptive_HQ_PG"])
                        tracks.append(("Online_F5", p_tr_f5, p_te_f5))
                elif m_name == "P3_LowRank2_NoPol":
                    # Full Round-6 filter progression (F1, F3, F4, F5; F0 is RAW!)
                    for f_mode, t_lbl in [
                        ("F1_Global_PG", "Online_F1_GlobalPG"),
                        ("F3_Hier_PG", "Online_F3_HierPG"),
                        ("F4_HQ_PG", "Online_F4_HQPG"),
                        ("F5_Adaptive_HQ_PG", "Online_F5"),
                    ]:
                        p_tr_fm = apply_sre_filter_to_normop(normop_tr24, p24_all, p_tr_raw, fm_tr, y_col, reg_exp_col, stn_raw, f_mode, f_params[f_mode])
                        p_te_fm = apply_sre_filter_to_normop(normop_te25, p25_all, p_te_raw, fm_te, y_col, reg_exp_col, stn_raw, f_mode, f_params[f_mode])
                        tracks.append((t_lbl, p_tr_fm, p_te_fm))
                else:
                    p_tr_f5 = apply_sre_filter_to_normop(normop_tr24, p24_all, p_tr_raw, fm_tr, y_col, reg_exp_col, stn_raw, "F5_Adaptive_HQ_PG", f_params["F5_Adaptive_HQ_PG"])
                    p_te_f5 = apply_sre_filter_to_normop(normop_te25, p25_all, p_te_raw, fm_te, y_col, reg_exp_col, stn_raw, "F5_Adaptive_HQ_PG", f_params["F5_Adaptive_HQ_PG"])
                    tracks.append(("Online_F5", p_tr_f5, p_te_f5))

                for t_lbl, p_tr_t, p_te_t in tracks:
                    eval_preds_tr[(m_name, reg_name, t_lbl)] = p_tr_t
                    eval_preds_te[(m_name, reg_name, t_lbl)] = p_te_t
                    if m_name == "P3_LowRank2_NoPol" and t_lbl == "Online_F5":
                        queue_preds_te25[(side, reg_name)] = p_te_t

                    mt_tr = evaluate_4arenas(normop_tr24, p_tr_t, y_col, exp_tr_col, exp_em_col, side, masks_tr)
                    mt_te = evaluate_4arenas(normop_te25, p_te_t, y_col, exp_tr_col, exp_em_col, side, masks_te)

                    arena_rows.append({
                        "side": side,
                        "round_group": round_grp,
                        "model": m_name,
                        "exposure_regime": reg_name,
                        "track": t_lbl,
                        "K": int(K_m),
                        "G": int(G_m),
                        "TR24_AllOp_MSE_Y": mt_tr["AllOp_MSE_Y"],
                        "TR24_AllOp_MAE_Y": mt_tr["AllOp_MAE_Y"],
                        "TR24_Uncens_MSE_Y": mt_tr["Uncens_MSE_Y"],
                        "TR24_Uncens_Bias_pct": mt_tr["Uncens_Bias_pct"],
                        "TR24_Trough_wRMSE": mt_tr["Trough_wRMSE"],
                        "TR24_EmptyOnly_wRMSE": mt_tr["EmptyOnly_wRMSE"],
                        **{f"TE25_{k}": v for k, v in mt_te.items()},
                        "DM_z_AllOp_vs_Trough": np.nan,
                        "DM_p_AllOp_vs_Trough": np.nan,
                        "DM_z_Uncens_vs_Trough": np.nan,
                        "DM_p_Uncens_vs_Trough": np.nan,
                        "DM_z_EmptyRate_vs_Trough": np.nan,
                        "DM_p_EmptyRate_vs_Trough": np.nan,
                    })

                    # Record 60-min ex-ante non-underestimation check for key & all online models
                    if t_lbl in ("RAW", "Online_C14", "Online_F5"):
                        sre._record_exante60_fixed(
                            exante60_rows, normop_te25, y_col, exp_tr_col, p_te_t,
                            f"{m_name} [{reg_name} | {t_lbl}]", side, K_m,
                        )

        # ---- Compute Paired Daily Diebold-Mariano HAC vs EXP_TROUGH Counterpart ----
        dates_te = normop_te25["date"].to_numpy()
        y_te_arr = normop_te25[y_col].to_numpy(dtype=np.float64)
        te_empty_sub = normop_te25.iloc[np.flatnonzero(masks_te["valid_empty"])]

        for row in arena_rows:
            if row["side"] != side:
                continue
            m_n, r_n, t_n = row["model"], row["exposure_regime"], row["track"]
            if r_n == "EXP_TROUGH":
                row["DM_z_AllOp_vs_Trough"] = 0.0
                row["DM_p_AllOp_vs_Trough"] = 1.0
                row["DM_z_Uncens_vs_Trough"] = 0.0
                row["DM_p_Uncens_vs_Trough"] = 1.0
                row["DM_z_EmptyRate_vs_Trough"] = 0.0
                row["DM_p_EmptyRate_vs_Trough"] = 1.0
                continue
            ref_key = (m_n, "EXP_TROUGH", t_n)
            if ref_key not in eval_preds_te:
                continue
            p_cand = eval_preds_te[(m_n, r_n, t_n)]
            p_ref = eval_preds_te[ref_key]
            z_a, p_a = dm_daily_count_mse(dates_te, y_te_arr, p_cand * 60.0, p_ref * 60.0, masks_te["valid_op"])
            z_u, p_u = dm_daily_count_mse(dates_te, y_te_arr, p_cand * 60.0, p_ref * 60.0, masks_te["uncens_primary"])
            z_e, p_e = cml.diebold_mariano_daily_hac(
                te_empty_sub, y_col, exp_em_col,
                p_cand[masks_te["valid_empty"]], p_ref[masks_te["valid_empty"]],
            )
            row["DM_z_AllOp_vs_Trough"] = z_a
            row["DM_p_AllOp_vs_Trough"] = p_a
            row["DM_z_Uncens_vs_Trough"] = z_u
            row["DM_p_Uncens_vs_Trough"] = p_u
            row["DM_z_EmptyRate_vs_Trough"] = z_e
            row["DM_p_EmptyRate_vs_Trough"] = p_e

        # ---- Parity check print & dynamic Round-6 assertion ----
        p3_tr_f5_row = [r for r in arena_rows if r["side"] == side and r["model"] == "P3_LowRank2_NoPol" and r["exposure_regime"] == "EXP_TROUGH" and r["track"] == "Online_F5"][0]
        p3_c60_f5_row = [r for r in arena_rows if r["side"] == side and r["model"] == "P3_LowRank2_NoPol" and r["exposure_regime"] == "CONST_60" and r["track"] == "Online_F5"][0]
        p3_em_f5_row = [r for r in arena_rows if r["side"] == side and r["model"] == "P3_LowRank2_NoPol" and r["exposure_regime"] == "EXP_EMPTY_ONLY" and r["track"] == "Online_F5"][0]
        r6_row = r6_base_df[(r6_base_df["side"] == side) & (r6_base_df["model"] == "F5_Adaptive_HQ_PG")]
        r6_ref_wrmse = float(r6_row["TE25_wRMSE"].iloc[0])
        r6_parity_diff = abs(float(p3_tr_f5_row["TE25_Trough_wRMSE"]) - r6_ref_wrmse)
        print(f"  [PARITY CHECK {side}] P3+F5 [EXP_TROUGH]: Trough_wRMSE={p3_tr_f5_row['TE25_Trough_wRMSE']:.6f} vs R6={r6_ref_wrmse:.6f} (|diff|={r6_parity_diff:.3e}), AllOp_MSE={p3_tr_f5_row['TE25_AllOp_MSE_Y']:.2f}, Uncens_Bias={p3_tr_f5_row['TE25_Uncens_Bias_pct']:+.2f}%, Bottleneck_Bias={p3_tr_f5_row['TE25_Bottleneck_Peak_Uncens_Bias_pct']:+.2f}%")
        assert r6_parity_diff < 1e-5, f"Round-6 parity breach for {side}: |diff|={r6_parity_diff:.3e}"
        print(f"  [COMPARISON  {side}] P3+F5 [CONST_60]  : Trough_wRMSE={p3_c60_f5_row['TE25_Trough_wRMSE']:.5f}, AllOp_MSE={p3_c60_f5_row['TE25_AllOp_MSE_Y']:.2f}, Uncens_Bias={p3_c60_f5_row['TE25_Uncens_Bias_pct']:+.2f}%, Bottleneck_Bias={p3_c60_f5_row['TE25_Bottleneck_Peak_Uncens_Bias_pct']:+.2f}%")
        print(f"  [COMPARISON  {side}] P3+F5 [EMPTY_ONLY]: Trough_wRMSE={p3_em_f5_row['TE25_Trough_wRMSE']:.5f}, AllOp_MSE={p3_em_f5_row['TE25_AllOp_MSE_Y']:.2f}, Uncens_Bias={p3_em_f5_row['TE25_Uncens_Bias_pct']:+.2f}%, Bottleneck_Bias={p3_em_f5_row['TE25_Bottleneck_Peak_Uncens_Bias_pct']:+.2f}%")

        # ---- Table exp_02: Per-Station Top-15 Bottleneck Uncensored Peak Proof ----
        pk_te = (normop_te25["weekday"].to_numpy() == 1) & normop_te25["hour"].isin([8, 9, 10, 17, 18, 19]).to_numpy()
        for rank_i, sid in enumerate(top15_sids, start=1):
            st_m = (normop_te25["station_id"].to_numpy() == sid)
            st_pk_all = st_m & pk_te
            st_pk_unc = st_m & pk_te & masks_te["uncens_primary"]
            if not np.any(st_pk_unc):
                continue
            y_unc = y_te_arr[st_pk_unc]
            obs_mean_unc = float(np.mean(y_unc))
            obs_mean_all = float(np.mean(y_te_arr[st_pk_all]))
            censor_25 = float(1.0 - np.sum(st_pk_unc) / max(np.sum(st_pk_all), 1))
            rec_bn: dict[str, Any] = {
                "side": side,
                "rank_2024_censor": rank_i,
                "station_id": sid,
                "station_name": name_map.get(sid, sid),
                "BikesCapacity_2024": int(cap_map.get(sid, 30)),
                "Censor_Rate_2024_Peak_pct": float(censor_rate_24.loc[sid] * 100.0),
                "Censor_Rate_2025_Peak_pct": censor_25 * 100.0,
                "N_2025_Peak_Uncens": int(np.sum(st_pk_unc)),
                "Obs_Mean_Y_AllPeak": obs_mean_all,
                "Obs_Mean_Y_UncensPeak": obs_mean_unc,
            }
            for reg_n in ("CONST_60", "EXP_TROUGH", "EXP_EMPTY_ONLY"):
                p60 = eval_preds_te[("P3_LowRank2_NoPol", reg_n, "Online_F5")][st_pk_unc] * 60.0
                sum_y_unc = float(np.sum(y_unc))
                rec_bn[f"P3F5_{reg_n}_Pred60_Mean"] = float(np.mean(p60))
                rec_bn[f"P3F5_{reg_n}_Bias_pct"] = ((float(np.sum(p60)) / sum_y_unc - 1.0) * 100.0) if sum_y_unc > 0.0 else np.nan
                rec_bn[f"P3F5_{reg_n}_MSE_Y"] = float(np.mean((y_unc - p60) ** 2))
                rec_bn[f"P3F5_{reg_n}_MAE_Y"] = float(np.mean(np.abs(y_unc - p60)))
            bottleneck_rows.append(rec_bn)

        # ---- Table exp_04: TDX Sparsity Q1 vs Q2-Q4 Forensics ----
        for period_lbl, df_p, p_tr_dict in [
            ("2024_All", normop_tr24, eval_preds_tr),
            ("2024_Q1", normop_tr24[normop_tr24["month"] <= 3], None),
            ("2024_Q2_Q4", normop_tr24[normop_tr24["month"] >= 4], None),
            ("2025_Q1_HighFreq", normop_te25, eval_preds_te),
            ("2025_Q2_Q4_Sparse", normop_te25, eval_preds_te),
        ]:
            if period_lbl == "2025_Q1_HighFreq":
                pm = normop_te25["month"].to_numpy() <= 3
                sub_p = normop_te25.iloc[np.flatnonzero(pm)]
            elif period_lbl == "2025_Q2_Q4_Sparse":
                pm = normop_te25["month"].to_numpy() >= 4
                sub_p = normop_te25.iloc[np.flatnonzero(pm)]
            elif period_lbl == "2024_All":
                pm = np.ones(len(normop_tr24), dtype=bool)
                sub_p = normop_tr24
            else:
                pm = None
                sub_p = df_p

            ne10 = sub_p["trough_bikes"].to_numpy() >= 10.0 if side == "Rent Y+" else (sub_p["exp_ret_eff"].to_numpy() == 60.0)
            em0 = sub_p["trough_bikes"].to_numpy() == 0.0 if side == "Rent Y+" else (sub_p["exp_ret_eff"].to_numpy() < 60.0)
            rec_sp: dict[str, Any] = {
                "side": side,
                "period": period_lbl,
                "N_normalop": int(len(sub_p)),
                "n_updates_mean": float(sub_p["n_updates"].mean()),
                "n_updates_median": float(sub_p["n_updates"].median()),
                "exp_trough_mean_all": float(sub_p[exp_tr_col].mean()),
                "exp_trough_mean_uncens": float(sub_p.loc[ne10, exp_tr_col].mean()) if np.any(ne10) else np.nan,
                "exp_empty_mean_all": float(sub_p[exp_em_col].mean()),
                "exp_empty_mean_uncens": float(sub_p.loc[ne10, exp_em_col].mean()) if np.any(ne10) else np.nan,
                "censored_hour_frac_pct": float(np.mean(em0) * 100.0),
            }
            if p_tr_dict is not None and pm is not None:
                df_full = normop_tr24 if period_lbl == "2024_All" else normop_te25
                y_full = df_full[y_col].to_numpy(dtype=np.float64)
                sub_m = pm & (
                    (df_full["trough_bikes"].to_numpy() >= 10.0) if side == "Rent Y+" else (df_full["exp_ret_eff"].to_numpy() == 60.0)
                )
                for reg_n in ("EXP_TROUGH", "CONST_60", "EXP_EMPTY_ONLY"):
                    p60 = p_tr_dict[("P3_LowRank2_NoPol", reg_n, "Online_F5")][sub_m] * 60.0
                    ym = y_full[sub_m]
                    rec_sp[f"P3F5_{reg_n}_Uncens_Bias_pct"] = (float(np.sum(p60)) / max(float(np.sum(ym)), 1e-12) - 1.0) * 100.0
                    rec_sp[f"P3F5_{reg_n}_Uncens_MSE_Y"] = float(np.mean((ym - p60) ** 2))
            sparsity_rows.append(rec_sp)

        # ---- Export Compact Key Predictions Parquet (2024 & 2025) ----
        for sp_lbl, df_s, pred_dict in [
            ("TRAIN_2024", normop_tr24, eval_preds_tr),
            ("TEST_2025", normop_te25, eval_preds_te),
        ]:
            parquet_frames.append(pd.DataFrame({
                "split": sp_lbl,
                "side": side,
                "station_id": df_s["station_id"].to_numpy(),
                "date": df_s["date"].to_numpy(),
                "month": df_s["month"].to_numpy(dtype=np.int8),
                "hour": df_s["hour"].to_numpy(dtype=np.int8),
                "weekday": df_s["weekday"].to_numpy(dtype=np.int8),
                "y_obs": df_s[y_col].to_numpy(dtype=np.float32),
                "trough_bikes": df_s["trough_bikes"].to_numpy(dtype=np.float32),
                "exp_trough": df_s[exp_tr_col].to_numpy(dtype=np.float32),
                "exp_empty_only": df_s[exp_em_col].to_numpy(dtype=np.float32),
                "n_updates": df_s["n_updates"].to_numpy(dtype=np.int16),
                "pred60_P3F5_TROUGH": (pred_dict[("P3_LowRank2_NoPol", "EXP_TROUGH", "Online_F5")] * 60.0).astype(np.float32),
                "pred60_P3F5_CONST60": (pred_dict[("P3_LowRank2_NoPol", "CONST_60", "Online_F5")] * 60.0).astype(np.float32),
                "pred60_P3F5_EMPTY": (pred_dict[("P3_LowRank2_NoPol", "EXP_EMPTY_ONLY", "Online_F5")] * 60.0).astype(np.float32),
                "pred60_M16C14_TROUGH": (pred_dict[("M16_CHAMPION_DualGraph_QMLE", "EXP_TROUGH", "Online_C14")] * 60.0).astype(np.float32),
                "pred60_M16C14_CONST60": (pred_dict[("M16_CHAMPION_DualGraph_QMLE", "CONST_60", "Online_C14")] * 60.0).astype(np.float32),
                "pred60_M17C14_TROUGH": (pred_dict[("M17_GeoBlend_Ensemble", "EXP_TROUGH", "Online_C14")] * 60.0).astype(np.float32),
                "pred60_M17C14_CONST60": (pred_dict[("M17_GeoBlend_Ensemble", "CONST_60", "Online_C14")] * 60.0).astype(np.float32),
                "pred60_HYBB3F5_TROUGH": (pred_dict[("HYB_B3_P3_plus_RandomForest", "EXP_TROUGH", "Online_F5")] * 60.0).astype(np.float32),
                "pred60_HYBB3F5_CONST60": (pred_dict[("HYB_B3_P3_plus_RandomForest", "CONST_60", "Online_F5")] * 60.0).astype(np.float32),
                "pred60_HYBB3F5_EMPTY": (pred_dict[("HYB_B3_P3_plus_RandomForest", "EXP_EMPTY_ONLY", "Online_F5")] * 60.0).astype(np.float32),
            }))

        summary_meta["sides"][side] = {
            "n_stations_common_2024": int(len(common_sids)),
            "R6_parity_abs_diff": float(r6_parity_diff),
            "top15_bottleneck_sids": top15_sids,
            "top15_bottleneck_names": [name_map.get(s, s) for s in top15_sids],
            "P3F5_EXP_TROUGH_Trough_wRMSE": round(float(p3_tr_f5_row["TE25_Trough_wRMSE"]), 6),
            "P3F5_CONST_60_AllOp_MSE_Y": round(float(p3_c60_f5_row["TE25_AllOp_MSE_Y"]), 4),
            "P3F5_EXP_TROUGH_AllOp_MSE_Y": round(float(p3_tr_f5_row["TE25_AllOp_MSE_Y"]), 4),
            "P3F5_EXP_EMPTY_ONLY_AllOp_MSE_Y": round(float(p3_em_f5_row["TE25_AllOp_MSE_Y"]), 4),
            "P3F5_CONST_60_Bottleneck_Uncens_Bias_pct": round(float(p3_c60_f5_row["TE25_Bottleneck_Peak_Uncens_Bias_pct"]), 3),
            "P3F5_EXP_TROUGH_Bottleneck_Uncens_Bias_pct": round(float(p3_tr_f5_row["TE25_Bottleneck_Peak_Uncens_Bias_pct"]), 3),
            "P3F5_EXP_EMPTY_ONLY_Bottleneck_Uncens_Bias_pct": round(float(p3_em_f5_row["TE25_Bottleneck_Peak_Uncens_Bias_pct"]), 3),
            "elapsed_sec": round(time.perf_counter() - ts, 1),
        }

    # =========================================================================
    # ARENA D: Downstream Operational Queue Impact (Ch. 3 M_t/M_t/1/C_i ODE!)
    # =========================================================================
    print("\n=== Running Arena D: Ch. 3 M_t/M_t/1/C_i Birth-Death Kolmogorov ODE Impact ===")
    # Evaluate union of Top-15 Rent bottleneck stations (primary dispatch headache) during weekday peaks 08-10h & 17-19h
    df_no_25 = normop_te25_by_side["Rent Y+"]
    pk_mask = (df_no_25["weekday"].to_numpy() == 1) & df_no_25["hour"].isin([8, 9, 10, 17, 18, 19]).to_numpy()
    queue_rows: list[dict[str, Any]] = []

    # Take Top-15 Rent bottleneck stations + Top-5 Return full-risk stations (deduplicated)
    bn_queue_sids = list(dict.fromkeys(top15_bottleneck_sids["Rent Y+"] + top15_bottleneck_sids["Return Y-"][:5]))
    for sid in bn_queue_sids:
        C_i = int(cap_map.get(sid, 30))
        st_name = name_map.get(sid, sid)
        st_role = (
            "Both_Rent_&_Return_Bottleneck"
            if (sid in top15_bottleneck_sids["Rent Y+"] and sid in top15_bottleneck_sids["Return Y-"])
            else ("Rent_Stockout_Bottleneck" if sid in top15_bottleneck_sids["Rent Y+"] else "Return_Full_Bottleneck")
        )
        for win_lbl, hrs in [("AM_Peak_08_10", [8, 9, 10]), ("PM_Peak_17_19", [17, 18, 19])]:
            base_m = (df_no_25["station_id"].to_numpy() == sid) & (df_no_25["weekday"].to_numpy() == 1) & df_no_25["hour"].isin(hrs).to_numpy()
            unc_r_m = base_m & (df_no_25["trough_bikes"].to_numpy() >= 5.0)
            unc_f_m = base_m & (df_no_25["exp_ret_eff"].to_numpy() == 60.0)
            if np.sum(unc_r_m) < 10 or np.sum(unc_f_m) < 10:
                continue

            # Ground-truth uncensored hourly rates directly observed on clean 2025 non-empty / non-full hours!
            lam_true = float(df_no_25.loc[unc_r_m, "y_rent"].mean())
            mu_true = float(df_no_25.loc[unc_f_m, "y_ret"].mean())
            true_q = solve_birth_death_udf_1h(lam_true, mu_true, C_i)
            l_oracle = true_q["l_star"]
            u_oracle = float(true_q["U"][l_oracle])

            for reg_n in ("Oracle_True_Uncensored", "CONST_60", "EXP_TROUGH", "EXP_EMPTY_ONLY"):
                if reg_n == "Oracle_True_Uncensored":
                    lam_plan, mu_plan = lam_true, mu_true
                else:
                    lam_plan = float(np.mean(queue_preds_te25[("Rent Y+", reg_n)][base_m] * 60.0))
                    mu_plan = float(np.mean(queue_preds_te25[("Return Y-", reg_n)][base_m] * 60.0))

                plan_q = solve_birth_death_udf_1h(lam_plan, mu_plan, C_i)
                l_plan = plan_q["l_star"]

                # Evaluate operator's planned stock l_plan under TRUE uncensored queue!
                f_real = float(true_q["F"][l_plan])
                g_real = float(true_q["G"][l_plan])
                u_real = float(true_q["U"][l_plan])
                regret = u_real - u_oracle
                sl_real = 1.0 - u_real / max(lam_true + mu_true, 1e-6)

                queue_rows.append({
                    "station_id": sid,
                    "station_name": st_name,
                    "bottleneck_role": st_role,
                    "BikesCapacity_C": C_i,
                    "peak_window": win_lbl,
                    "regime": reg_n,
                    "true_lam_rent_h": lam_true,
                    "true_mu_ret_h": mu_true,
                    "plan_lam_rent_h": lam_plan,
                    "plan_mu_ret_h": mu_plan,
                    "plan_l_star": l_plan,
                    "oracle_l_star": l_oracle,
                    "stock_error_bikes": l_plan - l_oracle,
                    "plan_safe_lo": plan_q["l_lo"],
                    "plan_safe_hi": plan_q["l_hi"],
                    "plan_infeasible_bottleneck": plan_q["is_infeasible_bottleneck"],
                    "realized_unmet_rent_h": f_real,
                    "realized_unmet_ret_h": g_real,
                    "realized_total_unmet_h": u_real,
                    "regret_vs_oracle_h": regret,
                    "realized_type2_SL_pct": sl_real * 100.0,
                })

    df_q = pd.DataFrame(queue_rows)
    for reg_n in ("Oracle_True_Uncensored", "CONST_60", "EXP_TROUGH", "EXP_EMPTY_ONLY"):
        sub_q = df_q[df_q["regime"] == reg_n]
        print(
            f"  Arena D Queue [{reg_n:22s}]: mean |l*-l_oracle|={sub_q['stock_error_bikes'].abs().mean():.2f} bikes, "
            f"mean Unmet={sub_q['realized_total_unmet_h'].mean():.3f}/h, "
            f"mean Regret={sub_q['regret_vs_oracle_h'].mean():.3f}/h, "
            f"mean Type2 SL={sub_q['realized_type2_SL_pct'].mean():.2f}%"
        )

    # Save ALL artifacts cleanly
    pd.DataFrame(arena_rows).to_csv(EXP_DIR / "exp_01_all_models_4arenas_2025_oos.csv", index=False)
    pd.DataFrame(bottleneck_rows).to_csv(EXP_DIR / "exp_02_bottleneck_uncensored_proof.csv", index=False)
    df_q.to_csv(EXP_DIR / "exp_03_queue_waterlevel_impact.csv", index=False)
    pd.DataFrame(sparsity_rows).to_csv(EXP_DIR / "exp_04_tdx_sparsity_q1_vs_q2q4_forensics.csv", index=False)
    pd.DataFrame(exante60_rows).to_csv(EXP_DIR / "exp_05_60min_exante_audit.csv", index=False)
    pd.concat(parquet_frames, ignore_index=True).to_parquet(EXP_DIR / "exp_06_train_test_predictions_key.parquet", index=False)

    summary_meta["arena_d_summary"] = {
        reg_n: {
            "mean_abs_stock_error_bikes": round(float(df_q[df_q["regime"] == reg_n]["stock_error_bikes"].abs().mean()), 3),
            "mean_signed_stock_error_bikes": round(float(df_q[df_q["regime"] == reg_n]["stock_error_bikes"].mean()), 3),
            "mean_realized_unmet_h": round(float(df_q[df_q["regime"] == reg_n]["realized_total_unmet_h"].mean()), 4),
            "mean_regret_vs_oracle_h": round(float(df_q[df_q["regime"] == reg_n]["regret_vs_oracle_h"].mean()), 4),
            "mean_type2_SL_pct": round(float(df_q[df_q["regime"] == reg_n]["realized_type2_SL_pct"].mean()), 3),
        }
        for reg_n in ("Oracle_True_Uncensored", "CONST_60", "EXP_TROUGH", "EXP_EMPTY_ONLY")
    }
    summary_meta["total_elapsed_sec"] = round(time.perf_counter() - t0, 1)
    summary_meta["artifacts"] = sorted([p.name for p in EXP_DIR.iterdir()])
    with open(EXP_DIR / "exp_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_meta, f, indent=2, ensure_ascii=False)

    print(f"\nALL EXPOSURE vs CONSTANT-60 ABLATION AUDITS COMPLETE in {summary_meta['total_elapsed_sec']:.1f}s!")
    print(f"Saved {len(summary_meta['artifacts'])} artifacts to {EXP_DIR}")


if __name__ == "__main__":
    main()

"""
External Shock & TDX Resilience Lab Engine for NTU YouBike 2.0 Demand Modeling.

Built strictly on top of our parsimonious behavioral champion `P3_LowRank2_NoPol` (K=288)
from Round 5, with `M16_CHAMPION_DualGraph_QMLE` (K=1,635) as reference benchmark.

Strictly READ-ONLY with respect to `benchmark_engine.py`, `swarm_component_lab.py`,
and `/Users/kdd/NTU/econ-5166-student-kit/`.
All outputs are saved exclusively inside `outputs_benchmark/shock_artifacts/`.

Zero-Leakage Guarantee:
  - ALL online filter hyperparameters (rho_net, rho_s, c0, TDX quality gate thresholds,
    Huber clip M_clip, Page-CUSUM threshold h_cusum, rho_fast, spillover trigger) are
    tuned STRICTLY on 2024-only temporal CV (Train <= 2024-09-30 -> Val 2024 Q4, which
    contains 10 real blackout/no-data days, Krathon typhoon, and 2 station openings)
    plus synthetic 2024 Q4 glitches. ZERO 2025 data is ever used for tuning!
  - ALL online updates on day `d` use ONLY strictly past observations `d' < d`.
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
from scipy import sparse

warnings.filterwarnings("ignore", category=DeprecationWarning)

TEST_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent
SHOCK_DIR = OUT_DIR / "shock_artifacts"
SHOCK_DIR.mkdir(parents=True, exist_ok=True)

for p in (str(TEST_DIR), str(OUT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import benchmark_engine as be  # noqa: E402
import swarm_component_lab as lab  # noqa: E402


# Champion P3_LowRank2_NoPol locked specification (from Round 5 strict 2024 CV)
CHAMP_RAIN = "R_B1F3_MornLockin"
CHAMP_TEMP = "T_B2b_Hinge_Muggy_K3"
CHAMP_RHYTHM = "B3a_Fourier_H2_6reg"
CHAMP_EVENT = "B6a_NoEvents"
CHAMP_SPATIAL = "B4b_LowRank_r2"
CHAMP_POLICY = "none"
CHAMP_HL = 60.0
CHAMP_ZERO_FE_FLOOR = 1e-4

# 13 External Border Hubs for Shock S3 (External Node Reclassification S -> 0)
S3_EXTERNAL_HUBS = [
    "500101024",  # 臺灣科技大學正門
    "500101025",  # 臺灣科技大學側門
    "500101027",  # 臺灣科技大學後門
    "500101104",  # 捷運臺電大樓站(2號出口)
    "500101207",  # 捷運臺電大樓站(2號出口)_1
    "500106007",  # 捷運臺電大樓站(1號出口)
    "500106011",  # 捷運臺電大樓站(5號出口)
    "500101001",  # 捷運科技大樓站
    "500101166",  # 捷運科技大樓站(台北教育大學)
    "500101191",  # 大安運動中心
    "500101015",  # 大安運動中心停車場
    "500106001",  # 臺北自來水事業處
    "500106090",  # 自來水園區
]


# ---------------------------------------------------------------------------
# 1. Daily Panel & Telemetry Tensor Builder (Strictly Observable End-of-Day)
# ---------------------------------------------------------------------------

def build_daily_tensors(
    df_valid: pd.DataFrame,
    df_all_panel: pd.DataFrame,
    pred_rate_raw: np.ndarray,
    y_col: str,
    exp_col: str,
    stn_df: pd.DataFrame,
) -> dict[str, Any]:
    """
    Build aligned (S, D) daily matrices for ultra-fast, strictly causal online filtering.
    Telemetry health (`n_upd_mean`, `n_blackout`, `n_stopped`, `n_normop`) is aggregated
    from `df_all_panel` (ALL 24 hours per station-day, strictly observable at end of day d).
    """
    stations = sorted(df_valid["station_id"].unique().tolist())
    dates = sorted(df_all_panel["date"].unique().tolist())
    sid_to_i = {s: i for i, s in enumerate(stations)}
    d_to_j = {d: j for j, d in enumerate(dates)}
    S, D = len(stations), len(dates)

    # Valid observation aggregates
    tmp = pd.DataFrame({
        "s_idx": df_valid["station_id"].map(sid_to_i).to_numpy(dtype=np.int32),
        "d_idx": df_valid["date"].map(d_to_j).to_numpy(dtype=np.int32),
        "y": df_valid[y_col].to_numpy(dtype=np.float64),
        "mu": pred_rate_raw * df_valid[exp_col].to_numpy(dtype=np.float64),
        "exp": df_valid[exp_col].to_numpy(dtype=np.float64),
        "one": np.ones(len(df_valid), dtype=np.float64),
    })
    Y = np.zeros((S, D), dtype=np.float64)
    Mu = np.zeros((S, D), dtype=np.float64)
    Exp = np.zeros((S, D), dtype=np.float64)
    N_val = np.zeros((S, D), dtype=np.float64)
    np.add.at(Y, (tmp["s_idx"].to_numpy(), tmp["d_idx"].to_numpy()), tmp["y"].to_numpy())
    np.add.at(Mu, (tmp["s_idx"].to_numpy(), tmp["d_idx"].to_numpy()), tmp["mu"].to_numpy())
    np.add.at(Exp, (tmp["s_idx"].to_numpy(), tmp["d_idx"].to_numpy()), tmp["exp"].to_numpy())
    np.add.at(N_val, (tmp["s_idx"].to_numpy(), tmp["d_idx"].to_numpy()), tmp["one"].to_numpy())

    # Full-day telemetry health aggregates (all 24h)
    sub_all = df_all_panel[df_all_panel["station_id"].isin(sid_to_i)].copy()
    s_a = sub_all["station_id"].map(sid_to_i).to_numpy(dtype=np.int32)
    d_a = sub_all["date"].map(d_to_j).to_numpy(dtype=np.int32)
    N_tot = np.zeros((S, D), dtype=np.float64)
    Upd_sum = np.zeros((S, D), dtype=np.float64)
    Blk_sum = np.zeros((S, D), dtype=np.float64)
    Stop_hrs = np.zeros((S, D), dtype=np.float64)
    Normop_hrs = np.zeros((S, D), dtype=np.float64)

    np.add.at(N_tot, (s_a, d_a), 1.0)
    np.add.at(Upd_sum, (s_a, d_a), sub_all["n_updates"].fillna(0.0).to_numpy(dtype=np.float64))
    np.add.at(Blk_sum, (s_a, d_a), sub_all["is_tdx_blackout"].to_numpy(dtype=np.float64))
    np.add.at(Stop_hrs, (s_a, d_a), (sub_all["minutes_stopped"].fillna(0.0).to_numpy() > 0).astype(np.float64))
    np.add.at(Normop_hrs, (s_a, d_a), sub_all["is_full_normal_op"].to_numpy(dtype=np.float64))

    Upd_mean = Upd_sum / np.maximum(N_tot, 1.0)

    # Observable local station offline indicator (station down while network is NOT in global blackout!)
    net_normop_frac = Normop_hrs.mean(axis=0) / 24.0  # (D,)
    is_offline = ((Stop_hrs >= 6.0) | ((Normop_hrs <= 4.0) & (net_normop_frac[None, :] >= 0.70))).astype(np.float64)

    # Station distance matrix (S x S) for neighbor closure spillover trigger (<300m)
    st_sub = stn_df.set_index("station_id").loc[stations]
    lat = st_sub["PositionLat"].to_numpy(dtype=np.float64)
    lon = st_sub["PositionLon"].to_numpy(dtype=np.float64)
    dist_mat = be.haversine_m(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
    adj_300 = ((dist_mat > 0.0) & (dist_mat <= 300.0)).astype(np.float64)
    # Inverse-distance normalized weights within 300m
    w_inv = np.where(adj_300 > 0, 1.0 / np.maximum(dist_mat, 30.0), 0.0)

    # Pre-map row indices of df_valid -> (s_idx, d_idx) for instant multiplier broadcast
    row_s = tmp["s_idx"].to_numpy()
    row_d = tmp["d_idx"].to_numpy()

    # Station baseline daily predicted scale (strictly ex-ante from raw model predictions, zero Y leakage!)
    mu_pos = np.where(N_val >= 8.0, Mu, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mu_bar_s = np.nanmedian(mu_pos, axis=1)
    mu_bar_s = np.where(np.isfinite(mu_bar_s) & (mu_bar_s > 1.0), mu_bar_s, np.maximum(np.nanmedian(mu_bar_s), 5.0))

    return {
        "stations": stations,
        "dates": dates,
        "sid_to_i": sid_to_i,
        "d_to_j": d_to_j,
        "Y": Y,
        "Mu": Mu,
        "Exp": Exp,
        "N_val": N_val,
        "Upd_mean": Upd_mean,
        "Blk_sum": Blk_sum,
        "Stop_hrs": Stop_hrs,
        "Normop_hrs": Normop_hrs,
        "is_offline": is_offline,
        "dist_mat": dist_mat,
        "adj_300": adj_300,
        "w_inv": w_inv,
        "mu_bar_s": mu_bar_s,
        "row_s": row_s,
        "row_d": row_d,
    }


# ---------------------------------------------------------------------------
# 2. Strictly Causal Online Shock-Absorption Filters (F0 through F5b + Graveyard)
# ---------------------------------------------------------------------------

def run_online_filter(
    tensors: dict[str, Any],
    mode: str,
    params: dict[str, Any] | None = None,
) -> dict[str, np.ndarray]:
    """
    Run strictly causal (d' < d) online level/shock adaptation on daily tensors.
    Returns dict with:
      - M_total: (S, D) total multiplier applied on day d (computed strictly from < d)
      - m_net:   (D,)   network layer multiplier on day d
      - m_stn:   (S, D) station layer multiplier on day d
      - q_gate:  (S, D) observed telemetry reliability gate on day d
      - cusum_triggered: (S, D) binary indicator of adaptive forgetting activation
    """
    p = params or {}
    Y = tensors["Y"]
    Mu = tensors["Mu"]
    N_val = tensors["N_val"]
    Upd = tensors["Upd_mean"]
    Blk = tensors["Blk_sum"]
    Stop = tensors["Stop_hrs"]
    is_offline = tensors["is_offline"]
    adj_300 = tensors["adj_300"]
    mu_bar_s = tensors["mu_bar_s"]
    S, D = Y.shape

    M_total = np.ones((S, D), dtype=np.float64)
    m_net_arr = np.ones(D, dtype=np.float64)
    m_stn_arr = np.ones((S, D), dtype=np.float64)
    q_arr = np.ones((S, D), dtype=np.float64)
    trig_arr = np.zeros((S, D), dtype=np.float64)

    if mode == "F0_Static_Raw":
        return {"M_total": M_total, "m_net": m_net_arr, "m_stn": m_stn_arr, "q_gate": q_arr, "cusum_triggered": trig_arr}

    # --- F1: Global Discounted Poisson-Gamma (Round 5 Baseline) ---
    if mode == "F1_Global_PG":
        rho_net = float(p.get("rho_net", 0.85))
        prior_days = float(p.get("prior_days", 3.0))
        y_net = Y.sum(axis=0)
        mu_net = Mu.sum(axis=0)
        p0 = max(float(mu_net[mu_net > 0][0]) if np.any(mu_net > 0) else 1000.0, 1.0)
        a_n = prior_days * p0
        b_n = prior_days * p0
        for d in range(D):
            m_n = float(np.clip(a_n / max(b_n, 1e-6), 0.30, 3.0)) if d > 0 else 1.0
            m_net_arr[d] = m_n
            M_total[:, d] = m_n
            if mu_net[d] > 0:
                a_n = rho_net * a_n + y_net[d]
                b_n = rho_net * b_n + mu_net[d]
        return {"M_total": M_total, "m_net": m_net_arr, "m_stn": m_stn_arr, "q_gate": q_arr, "cusum_triggered": trig_arr}

    # --- F2: Naive Per-Station Trailing 14d Ratio (Unprotected!) ---
    if mode == "F2_Naive_Station_C14":
        win = int(p.get("window_days", 14))
        prior_d = float(p.get("prior_days", 3.0))
        for d in range(D):
            if d == 0:
                M_total[:, d] = 1.0
            else:
                s0 = max(0, d - win)
                sy = Y[:, s0:d].sum(axis=1)
                sm = Mu[:, s0:d].sum(axis=1)
                pm = prior_d * mu_bar_s
                m_s = np.clip((sy + pm) / np.maximum(sm + pm, 1e-6), 0.25, 3.5)
                m_stn_arr[:, d] = m_s
                M_total[:, d] = m_s
        return {"M_total": M_total, "m_net": m_net_arr, "m_stn": m_stn_arr, "q_gate": q_arr, "cusum_triggered": trig_arr}

    # --- F3 / F4 / F5 / F5b / Graveyard Variants: Exact Empirical-Bayes Dual-Layer PG ---
    # Exact Conjugate Gamma(tau0, tau0) prior (in expected bike counts, NOT days!):
    #   Var(A/B) ~ 1/B, so constant pseudocount tau0 automatically shrinks low-volume
    #   stations heavily while letting high-volume hubs converge cleanly with ZERO permanent bias!
    rho_net = float(p.get("rho_net", 0.85))
    rho_s = float(p.get("rho_s", 0.88))
    c0_net = float(p.get("c0_net", 2.0))
    tau0_s = float(p.get("tau0_s", 80.0))  # Gamma(tau0_s, tau0_s) pseudocount in bikes!
    use_gate = mode in {"F4_HQ_PG", "F5_Adaptive_HQ_PG", "F5b_Adaptive_HQ_PG_Spillover", "G4_Unbounded_CUSUM", "G5_Hardcoded_SpillBoost"}
    use_huber = mode in {"F4_HQ_PG", "F5_Adaptive_HQ_PG", "F5b_Adaptive_HQ_PG_Spillover", "G4_Unbounded_CUSUM", "G5_Hardcoded_SpillBoost"}
    use_cusum = mode in {"F5_Adaptive_HQ_PG", "F5b_Adaptive_HQ_PG_Spillover", "G4_Unbounded_CUSUM", "G5_Hardcoded_SpillBoost"}
    cap_single_day_cusum = mode != "G4_Unbounded_CUSUM"
    use_spillover = mode in {"F5b_Adaptive_HQ_PG_Spillover", "G5_Hardcoded_SpillBoost"}

    u_hard = float(p.get("u_hard", 0.4))
    u_full = float(p.get("u_full", 2.0))
    h_min = float(p.get("h_min", 6.0))
    h_full = float(p.get("h_full", 16.0))
    M_clip = float(p.get("M_clip", 0.35))
    M_clip_net = float(p.get("M_clip_net", 0.30))
    h_cusum_net = float(p.get("h_cusum_net", 2.2))
    h_cusum_s = float(p.get("h_cusum_s", 2.6))
    k_slack = float(p.get("k_slack", 0.35))
    rho_fast_net = float(p.get("rho_fast_net", 0.50))
    rho_fast_s = float(p.get("rho_fast_s", 0.50))
    sigma_net = float(p.get("sigma_net", 0.12))
    sigma_s = float(p.get("sigma_s", 0.18))
    w_spill_boost = float(p.get("w_spill_boost", 0.0))  # 0.0 = pure adaptive forgetting trigger; >0 adds boost

    # Initialize Layer 1 (Network) with finite Day-0 prior only (ZERO daily prior drag!)
    mu_net_med = max(float(np.median(Mu.sum(axis=0)[Mu.sum(axis=0) > 0])) if np.any(Mu.sum(axis=0) > 0) else 1000.0, 10.0)
    a_net = c0_net * mu_net_med
    b_net = c0_net * mu_net_med

    # Initialize Layer 2 (Station) pure discounted data sufficient statistics (A_s, B_s) = (0, 0);
    # Empirical-Bayes Gamma(tau0_s, tau0_s) shrinkage is applied cleanly at readout!
    A_s = np.zeros(S, dtype=np.float64)
    B_s = np.zeros(S, dtype=np.float64)

    # CUSUM states (2-sided for network & each station)
    c_pos_net = 0.0
    c_neg_net = 0.0
    c_pos_s = np.zeros(S, dtype=np.float64)
    c_neg_s = np.zeros(S, dtype=np.float64)
    eps = 2.0

    for d in range(D):
        # 1. STRICTLY CAUSAL PREDICTION FOR DAY d (using ONLY state from < d)
        m_net_d = float(np.clip(a_net / max(b_net, 1e-6), 0.30, 3.0)) if d > 0 else 1.0
        m_stn_d = np.clip((A_s + tau0_s) / np.maximum(B_s + tau0_s, 1e-6), 0.25, 3.5) if d > 0 else np.ones(S, dtype=np.float64)
        m_net_arr[d] = m_net_d
        m_stn_arr[:, d] = m_stn_d
        M_total[:, d] = m_net_d * m_stn_d

        # 2. END-OF-DAY OBSERVATION & TELEMETRY RELIABILITY GATE q_{s,d}
        y_d = Y[:, d]
        mu_d = Mu[:, d]
        nval_d = N_val[:, d]

        if use_gate:
            # Observable TDX telemetry integrity checks
            bad_mask = (
                (Blk[:, d] > 0.0)
                | (Stop[:, d] >= 4.0)
                | (nval_d < h_min)
                | (Upd[:, d] < u_hard)
                | (mu_d <= 0.5)
                | ((y_d == 0.0) & (mu_d >= 12.0))  # Silent 0-count dropout detector!
            )
            q_s = np.minimum(1.0, Upd[:, d] / max(u_full, 1e-6)) * np.minimum(1.0, nval_d / max(h_full, 1e-6))
            q_s = np.where(bad_mask, 0.0, np.clip(q_s, 0.0, 1.0))
        else:
            q_s = np.where((mu_d > 0.0) & (nval_d > 0.0), 1.0, 0.0)
        q_arr[:, d] = q_s

        # 3. LAYER 1 (NETWORK) UPDATE (State-freezing, ZERO daily pull toward 1.0!)
        clean_net = q_s >= 0.5 if use_gate else (mu_d > 0.0)
        n_clean = int(np.sum(clean_net))
        if n_clean >= max(5, int(0.25 * S)):
            if use_huber:
                pred_s_cur = np.maximum(M_total[clean_net, d] * mu_d[clean_net], 1e-6)
                lr_s = np.log((y_d[clean_net] + eps) / (pred_s_cur + eps))
                y_clean_rob = pred_s_cur * np.exp(np.clip(lr_s, -M_clip * 1.5, M_clip * 1.5))
                w_q = q_s[clean_net]
                y_net_obs = float(np.sum(w_q * y_clean_rob))
                mu_net_obs = float(np.sum(w_q * mu_d[clean_net]))
            else:
                y_net_obs = float(np.sum(y_d[clean_net]))
                mu_net_obs = float(np.sum(mu_d[clean_net]))

            q_net = min(1.0, float(np.mean(q_s[clean_net])) * (n_clean / max(0.60 * S, 1.0))) if use_gate else 1.0
            pred_net_cur = max(m_net_d * mu_net_obs, 1.0)
            r_net = math.log((y_net_obs + 10.0) / (pred_net_cur + 10.0))

            rho_n_eff = rho_net
            clip_n_eff = M_clip_net
            if use_cusum and q_net >= 0.5:
                z_n = r_net / max(sigma_net, 1e-4)
                inc_pos = z_n - k_slack
                inc_neg = -z_n - k_slack
                if cap_single_day_cusum:
                    cap_v = 0.60 * h_cusum_net
                    inc_pos = min(inc_pos, cap_v)
                    inc_neg = min(inc_neg, cap_v)
                c_pos_net = max(0.0, c_pos_net + inc_pos)
                c_neg_net = max(0.0, c_neg_net + inc_neg)
                if max(c_pos_net, c_neg_net) > h_cusum_net:
                    rho_n_eff = rho_fast_net
                    clip_n_eff = M_clip_net * 2.5
                    trig_arr[:, d] = 1.0
                    c_pos_net *= 0.60
                    c_neg_net *= 0.60

            if use_huber:
                y_net_eff = pred_net_cur * math.exp(float(np.clip(r_net, -clip_n_eff, clip_n_eff)))
            else:
                y_net_eff = y_net_obs

            # Pure state-freezing West-Harrison discounted update (zero pull toward 1.0!)
            a_net = (1.0 - q_net * (1.0 - rho_n_eff)) * a_net + q_net * y_net_eff
            b_net = (1.0 - q_net * (1.0 - rho_n_eff)) * b_net + q_net * mu_net_obs

        # 4. LAYER 2 (STATION RESIDUAL vs NETWORK-ADJUSTED MU) UPDATE
        mu_tilde_s = m_net_d * mu_d
        pred_full_s = np.maximum(m_stn_d * mu_tilde_s, 1e-6)
        r_s = np.log((y_d + eps) / (pred_full_s + eps))

        rho_s_eff = np.full(S, rho_s, dtype=np.float64)
        clip_s_eff = np.full(S, M_clip, dtype=np.float64)

        if use_cusum:
            clean_s = q_s >= 0.5
            z_s = r_s / max(sigma_s, 1e-4)
            inc_p = z_s - k_slack
            inc_n = -z_s - k_slack
            if cap_single_day_cusum:
                cap_sv = 0.60 * h_cusum_s
                inc_p = np.minimum(inc_p, cap_sv)
                inc_n = np.minimum(inc_n, cap_sv)
            c_pos_s = np.where(clean_s, np.maximum(0.0, c_pos_s + inc_p), c_pos_s)
            c_neg_s = np.where(clean_s, np.maximum(0.0, c_neg_s + inc_n), c_neg_s)
            trig_s = clean_s & (np.maximum(c_pos_s, c_neg_s) > h_cusum_s)
            rho_s_eff = np.where(trig_s, rho_fast_s, rho_s_eff)
            clip_s_eff = np.where(trig_s, M_clip * 2.5, clip_s_eff)
            trig_arr[:, d] = np.maximum(trig_arr[:, d], trig_s.astype(np.float64))
            c_pos_s = np.where(trig_s, c_pos_s * 0.60, c_pos_s)
            c_neg_s = np.where(trig_s, c_neg_s * 0.60, c_neg_s)

        if use_spillover:
            # Observable local neighbor-offline trigger (<300m)
            nb_down = (adj_300 @ is_offline[:, d]) > 0.5
            active_now = (is_offline[:, d] < 0.5) & (q_s >= 0.5)
            spill_mask = nb_down & active_now
            rho_s_eff = np.where(spill_mask, np.minimum(rho_s_eff, rho_fast_s), rho_s_eff)
            clip_s_eff = np.where(spill_mask, np.maximum(clip_s_eff, M_clip * 2.5), clip_s_eff)
            if w_spill_boost > 0.0 and d > 0:
                newly_down = (is_offline[:, d] > 0.5) & (is_offline[:, d - 1] < 0.5)
                if np.any(newly_down):
                    lost_mu = np.where(newly_down, mu_bar_s, 0.0)
                    w_m = tensors["w_inv"].copy()
                    active_col = (is_offline[:, d] < 0.5).astype(np.float64)
                    w_active = w_m * active_col[:, None]
                    col_sum = np.maximum(w_active.sum(axis=0, keepdims=True), 1e-12)
                    share = w_active / col_sum
                    inflow = share @ lost_mu
                    boost_mult = np.clip(1.0 + w_spill_boost * (inflow / np.maximum(mu_bar_s, 1.0)), 1.0, 1.8)
                    A_s = np.where(active_col > 0.5, A_s * boost_mult, A_s)

        if use_huber:
            y_s_eff = pred_full_s * np.exp(np.clip(r_s, -clip_s_eff, clip_s_eff))
        else:
            y_s_eff = y_d

        # Pure state-freezing station data sufficient statistics update
        A_s = (1.0 - q_s * (1.0 - rho_s_eff)) * A_s + q_s * y_s_eff
        B_s = (1.0 - q_s * (1.0 - rho_s_eff)) * B_s + q_s * mu_tilde_s

    return {
        "M_total": M_total,
        "m_net": m_net_arr,
        "m_stn": m_stn_arr,
        "q_gate": q_arr,
        "cusum_triggered": trig_arr,
    }


def apply_filter_to_rates(
    tensors: dict[str, Any], pred_rate_raw: np.ndarray, mode: str, params: dict[str, Any] | None = None
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    out = run_online_filter(tensors, mode, params)
    mult = out["M_total"][tensors["row_s"], tensors["row_d"]]
    return pred_rate_raw * mult, out


# ---------------------------------------------------------------------------
# 3. Strict 2024-Only Hyperparameter Tuning (2024 Q4 Real + Synthetic Glitches)
# ---------------------------------------------------------------------------

def tune_filters_strict_2024q4(
    cv_val_df: pd.DataFrame,
    panel_24q4: pd.DataFrame,
    pred_cv_raw: np.ndarray,
    y_col: str,
    exp_col: str,
    stn_cv: pd.DataFrame,
    side: str,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """
    Tune ALL F1..F5 parameters strictly on 2024 Q4 (real 10 blackout days + typhoon + 2 openings)
    AND synthetic 2024 Q4 TDX poisoning (zero 2025 peeking!).
    """
    tens = build_daily_tensors(cv_val_df, panel_24q4, pred_cv_raw, y_col, exp_col, stn_cv)

    # Create a 2024-Q4 synthetic poisoned copy (inject 3 glitches on clean Oct 2024 days:
    # 0-count dropout, 50% under-report, 3x spike across 15 busy stations!)
    tens_pois = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in tens.items()}
    top15 = np.argsort(tens["mu_bar_s"])[-15:]
    d_map = tens["d_to_j"]
    # Pick 3 strictly 2024 Q4 clean October dates
    glitch_dates = [d for d in ("2024-10-14", "2024-10-18", "2024-10-24") if d in d_map]
    eval_next_days: list[int] = []
    if len(glitch_dates) == 3:
        g0, g1, g2 = [d_map[d] for d in glitch_dates]
        tens_pois["Y"][top15, g0] = 0.0
        tens_pois["Y"][top15, g1] = np.round(tens_pois["Y"][top15, g1] * 0.5)
        tens_pois["Y"][top15, g2] = np.round(tens_pois["Y"][top15, g2] * 3.0)
        eval_next_days = [g0 + 1, g1 + 1, g2 + 1]

    rows = []

    def _score(mode: str, prm: dict[str, Any], tag: str) -> tuple[float, float, float]:
        p_clean, _ = apply_filter_to_rates(tens, pred_cv_raw, mode, prm)
        w_clean = be.evaluate_predictions(cv_val_df, y_col, exp_col, p_clean, tag, side, "CV24Q4")["wRMSE_rate"]
        # Contamination penalty on next-day clean rows after synthetic 2024 Q4 poisoning
        p_pois, _ = apply_filter_to_rates(tens_pois, pred_cv_raw, mode, prm)
        if eval_next_days:
            nxt_m = np.isin(tens["row_d"], eval_next_days) & np.isin(tens["row_s"], top15)
            contam = float(np.sqrt(np.mean((p_pois[nxt_m] - p_clean[nxt_m]) ** 2)))
        else:
            contam = 0.0
        # Composite 2024-Q4 objective: clean CV wRMSE + 0.25 * glitch contamination
        obj = w_clean + 0.25 * contam
        rows.append({
            "side": side, "mode": mode, "tag": tag,
            "CV24Q4_wRMSE": w_clean, "CV24Q4_GlitchContam": contam, "CV24Q4_Objective": obj,
            "params_json": json.dumps(prm),
        })
        return obj, w_clean, contam

    # 1. Tune F1 (rho_net)
    best_f1 = min(
        [(_score("F1_Global_PG", {"rho_net": r}, f"F1_r{int(r*100)}")[0], {"rho_net": r}) for r in (0.75, 0.85, 0.92)],
        key=lambda x: x[0],
    )[1]

    # 2. Tune F3 (rho_s, tau0_s — Gamma(tau0_s, tau0_s) pseudocount in bikes!)
    best_f3 = None
    for rs in (0.85, 0.90, 0.94):
        for t0 in (60.0, 120.0, 250.0):
            prm = {"rho_net": best_f1["rho_net"], "rho_s": rs, "tau0_s": t0, "c0_net": 2.0}
            sc, _, _ = _score("F3_Hier_PG", prm, f"F3_rs{int(rs*100)}_t{int(t0)}")
            if best_f3 is None or sc < best_f3[0]:
                best_f3 = (sc, prm)
    best_f3_prm = best_f3[1]

    # 3. Tune F4 (HQ-PG: M_clip, u_full, h_min)
    best_f4 = None
    for mc in (0.25, 0.35, 0.45):
        for uf in (1.5, 2.5):
            for hm in (6.0, 10.0):
                prm = {
                    **best_f3_prm,
                    "M_clip": mc, "M_clip_net": min(mc, 0.30),
                    "u_hard": 0.4, "u_full": uf, "h_min": hm, "h_full": 16.0,
                }
                sc, _, _ = _score("F4_HQ_PG", prm, f"F4_mc{int(mc*100)}_uf{uf}_hm{int(hm)}")
                if best_f4 is None or sc < best_f4[0]:
                    best_f4 = (sc, prm)
    best_f4_prm = best_f4[1]

    # 4. Tune F5 (Adaptive-HQ-PG: h_cusum_s, rho_fast)
    # Estimate clean daily log-residual std strictly on 2024 Q4!
    _, out_f4 = apply_filter_to_rates(tens, pred_cv_raw, "F4_HQ_PG", best_f4_prm)
    q4 = out_f4["q_gate"]
    clean_m = q4 >= 0.5
    pred_s4 = np.maximum(out_f4["M_total"] * tens["Mu"], 1.0)
    lr_q4 = np.log((tens["Y"] + 2.0) / (pred_s4 + 2.0))
    sig_s_24 = float(np.clip(np.median(np.abs(lr_q4[clean_m] - np.median(lr_q4[clean_m]))) * 1.4826, 0.10, 0.35))
    y_n = tens["Y"].sum(axis=0)
    p_n = (out_f4["M_total"] * tens["Mu"]).sum(axis=0)
    ok_d = (q4.mean(axis=0) >= 0.5) & (p_n > 100)
    lr_n = np.log((y_n[ok_d] + 10.0) / (p_n[ok_d] + 10.0))
    sig_n_24 = float(np.clip(np.median(np.abs(lr_n - np.median(lr_n))) * 1.4826, 0.08, 0.25))

    best_f5 = None
    for hc in (1.8, 2.4, 3.0):
        for rf in (0.45, 0.60):
            prm = {
                **best_f4_prm,
                "sigma_net": round(sig_n_24, 4),
                "sigma_s": round(sig_s_24, 4),
                "h_cusum_net": hc,
                "h_cusum_s": hc + 0.4,
                "k_slack": 0.35,
                "rho_fast_net": rf,
                "rho_fast_s": rf,
            }
            sc, _, _ = _score("F5_Adaptive_HQ_PG", prm, f"F5_hc{hc}_rf{int(rf*100)}")
            if best_f5 is None or sc < best_f5[0]:
                best_f5 = (sc, prm)
    best_f5_prm = best_f5[1]

    # F5b (Adaptive-HQ-PG + Local Closure-Spillover Trigger, w_spill_boost=0.0 pure adaptive trigger)
    best_f5b_prm = {**best_f5_prm, "w_spill_boost": 0.0}
    _score("F5b_Adaptive_HQ_PG_Spillover", best_f5b_prm, "F5b_PureTrigger")

    tuned = {
        "F1_Global_PG": best_f1,
        "F2_Naive_Station_C14": {"window_days": 14, "prior_days": 3.0},
        "F3_Hier_PG": best_f3_prm,
        "F4_HQ_PG": best_f4_prm,
        "F5_Adaptive_HQ_PG": best_f5_prm,
        "F5b_Adaptive_HQ_PG_Spillover": best_f5b_prm,
        # Graveyard reference configs
        "G3_FastPG_NoGate": {"rho_net": 0.55, "rho_s": 0.55, "c0_net": 2.0, "tau0_s": 20.0},
        "G4_Unbounded_CUSUM": {**best_f5_prm},
        "G5_Hardcoded_SpillBoost": {**best_f5_prm, "w_spill_boost": 0.60},
    }
    return tuned, pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 4. Upgrade #3 (F6) Honest Audit: ActiveNeighborCount <= 250m & Collinearity
# ---------------------------------------------------------------------------

def run_f6_neighbor_competition_audit(
    panel: pd.DataFrame,
    stn_raw: pd.DataFrame,
    stn_24: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Strictly ex-ante ActiveNeighborCount (number of OTHER active stations within 250m
    observed operating on day d, i.e., had normal-op hours on day d-1 or first_seen <= d).
    Honest econometric audit: reports exact theta_comp, sign check, within-station correlation
    with semester/time trend, and 2025 OOS + NTUST cannibalization + Heping closure impact!
    """
    print("\n=== Running F6 (Upgrade #3: ActiveNeighborCount <= 250m) Honest Audit ===")
    stations = sorted(stn_raw["station_id"].unique().tolist())
    sid_to_i = {s: i for i, s in enumerate(stations)}
    st_sub = stn_raw.set_index("station_id").loc[stations]
    lat = st_sub["PositionLat"].to_numpy(dtype=np.float64)
    lon = st_sub["PositionLon"].to_numpy(dtype=np.float64)
    D_mat = be.haversine_m(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
    adj_250 = ((D_mat > 0.0) & (D_mat <= 250.0)).astype(np.float64)

    # Strictly causal ex-ante station active status on day d (station was active on d-1 or first_seen < d and not stopped)
    dates = sorted(panel["date"].unique().tolist())
    d_to_j = {d: j for j, d in enumerate(dates)}
    S, Dn = len(stations), len(dates)
    s_all = panel["station_id"].map(sid_to_i).to_numpy(dtype=np.int32)
    d_all = panel["date"].map(d_to_j).to_numpy(dtype=np.int32)
    norm_cnt = np.zeros((S, Dn), dtype=np.float64)
    np.add.at(norm_cnt, (s_all, d_all), panel["is_full_normal_op"].to_numpy(dtype=np.float64))
    # Station active on day d if norm_cnt >= 6 (use d-1 lag for strict causality on day d!)
    active_raw = (norm_cnt >= 6.0).astype(np.float64)
    active_lag1 = np.hstack([active_raw[:, :1], active_raw[:, :-1]])
    # Handle network-wide no-data days by forward-filling last normal day
    net_act = active_lag1.mean(axis=0)
    for j in range(1, Dn):
        if net_act[j] < 0.50:
            active_lag1[:, j] = active_lag1[:, j - 1]
    nb_active = adj_250 @ active_lag1  # (S, Dn) strictly causal active neighbor count within 250m!
    log1p_nb = np.log1p(nb_active)

    # Attach to panel copy for F6 fit
    p_f6 = panel.copy()
    p_f6["active_nb_250m"] = nb_active[s_all, d_all]
    p_f6["log1p_active_nb_250m"] = log1p_nb[s_all, d_all]

    # Within-station collinearity check on 2024 train
    p24 = p_f6[p_f6["year"] == 2024].copy()
    p24_daily = p24.groupby(["station_id", "date"], as_index=False).agg(
        nb=("log1p_active_nb_250m", "first"),
        sem=("semester_raw", "first"),
        day_num=("days_from_2024_01_01", "first"),
    )
    p24_daily["nb_dm"] = p24_daily["nb"] - p24_daily.groupby("station_id")["nb"].transform("mean")
    p24_daily["sem_dm"] = p24_daily["sem"] - p24_daily.groupby("station_id")["sem"].transform("mean")
    p24_daily["day_dm"] = p24_daily["day_num"] - p24_daily.groupby("station_id")["day_num"].transform("mean")
    corr_sem = float(np.corrcoef(p24_daily["nb_dm"], p24_daily["sem_dm"])[0, 1])
    corr_day = float(np.corrcoef(p24_daily["nb_dm"], p24_daily["day_dm"])[0, 1])
    sd_within = float(p24_daily["nb_dm"].std())

    audit_rows = []
    f6_preds = {}
    for side in ("Rent Y+", "Return Y-"):
        y_col = "y_rent" if side == "Rent Y+" else "y_ret"
        exp_col = "exp_rent_eff" if side == "Rent Y+" else "exp_ret_eff"
        v_col = "valid_rent" if side == "Rent Y+" else "valid_ret"

        tr24 = p_f6[(p_f6["year"] == 2024) & p_f6[v_col]].reset_index(drop=True)
        common_sids = set(tr24["station_id"].unique())
        te25 = p_f6[(p_f6["year"] == 2025) & p_f6[v_col] & p_f6["station_id"].isin(common_sids)].reset_index(drop=True)

        # Fit P3 baseline first to extract V_learned & baseline metrics
        res_p3 = lab.fit_custom_poisson_fe(
            tr24, {"TE25": te25}, stn_24, y_col, exp_col, "P3_Base", side,
            CHAMP_RAIN, CHAMP_TEMP, CHAMP_RHYTHM, CHAMP_EVENT, CHAMP_SPATIAL, CHAMP_POLICY,
            recency_halflife_days=CHAMP_HL, lam_ridge=120.0, zero_fe_floor=CHAMP_ZERO_FE_FLOOR,
            return_preds=True,
        )
        V_fix = res_p3["V_learned"]
        station_order = res_p3["predict_fn_state"]["station_order"]

        # Fit F6 = P3 + log1p(ActiveNeighborCount_250m)
        tr_est = tr24.copy()
        tr_est["fe_key"] = be._make_fe_key(tr_est, "station_hour_wd")
        fe_sum_y = tr_est.groupby("fe_key")[y_col].transform("sum")
        zero_fe = set(tr_est.loc[fe_sum_y == 0, "fe_key"].unique())
        est = tr_est[fe_sum_y > 0].reset_index(drop=True)
        fe_cats, g_idx = np.unique(est["fe_key"].to_numpy(), return_inverse=True)
        G = len(fe_cats)
        N = len(est)
        Z = sparse.csc_matrix((np.ones(N), (np.arange(N), g_idx)), shape=(N, G))
        y = est[y_col].to_numpy(dtype=np.float64)
        offset = np.log(est[exp_col].to_numpy(dtype=np.float64))

        d_max = float(est["days_from_2024_01_01"].max())
        age = d_max - est["days_from_2024_01_01"].to_numpy(dtype=np.float64)
        obs_w = np.exp(-np.log(2.0) * age / CHAMP_HL)
        obs_w = obs_w * (len(obs_w) / np.sum(obs_w))

        X_base, fnames, P_base = lab._assemble_custom_design(
            est, stn_24, station_order, CHAMP_RAIN, CHAMP_TEMP, CHAMP_RHYTHM, CHAMP_EVENT,
            "B4b_Vfixed", CHAMP_POLICY, lam_ridge=120.0, V_fixed=V_fix,
        )
        nb_tr = est["log1p_active_nb_250m"].to_numpy(dtype=np.float64)[:, None]
        X_f6 = sparse.hstack([X_base, sparse.csc_matrix(nb_tr)], format="csc")
        P_f6 = sparse.block_diag([P_base, np.array([[0.1]])], format="csc").toarray()

        th_f6, psi_f6, _, _, _ = be.fit_penalized_glm_fe_core(
            y, X_f6, offset, g_idx, G, 0.0, Z=Z, P_theta=P_f6, obs_w=obs_w, max_iter=35, tol=1e-7
        )
        theta_comp = float(th_f6[-1])

        # Predict on 2025
        psi_map = dict(zip(fe_cats, psi_f6))
        X_te_base, _, _ = lab._assemble_custom_design(
            te25, stn_24, station_order, CHAMP_RAIN, CHAMP_TEMP, CHAMP_RHYTHM, CHAMP_EVENT,
            "B4b_Vfixed", CHAMP_POLICY, lam_ridge=120.0, V_fixed=V_fix,
        )
        X_te_f6 = sparse.hstack([X_te_base, sparse.csc_matrix(te25["log1p_active_nb_250m"].to_numpy()[:, None])], format="csc")
        lin_te = np.asarray(X_te_f6 @ th_f6, dtype=np.float64).ravel()
        fks_te = be._make_fe_key(te25, "station_hour_wd")
        is_z = fks_te.isin(zero_fe).to_numpy()
        psi_v = fks_te.map(psi_map).fillna(math.log(CHAMP_ZERO_FE_FLOOR)).to_numpy(dtype=np.float64)
        pred_f6_raw = np.where(is_z, CHAMP_ZERO_FE_FLOOR, np.exp(np.clip(psi_v + lin_te, -20.0, 8.0)))

        m_p3 = res_p3["metrics"]["TE25_RAW"]
        m_f6 = lab.evaluate_full(te25, y_col, exp_col, pred_f6_raw, "F6_ActiveNb250m", side, "TE25_RAW", res_p3["K"] + 1, G)

        # Also check on real closure neighbor 500101003 during 2025-07-02..08-27 (Heping E Rd closure)
        heping_m = (te25["station_id"] == "500101003") & (te25["date"] >= "2025-07-02") & (te25["date"] <= "2025-08-27")
        m_hep_p3 = be.evaluate_predictions(te25[heping_m], y_col, exp_col, res_p3["preds"]["TE25_RAW"][heping_m.to_numpy()], "P3", side, "S2a")
        m_hep_f6 = be.evaluate_predictions(te25[heping_m], y_col, exp_col, pred_f6_raw[heping_m.to_numpy()], "F6", side, "S2a")

        # Check on NTUST Side Gate 500101025 post-2025-09-26 (external border opening — blind to in-field ActiveNb!)
        ntust_m = (te25["station_id"] == "500101025") & (te25["date"] >= "2025-09-26")
        nb_ntust_var = float(te25.loc[ntust_m, "active_nb_250m"].std())

        sign_correct = theta_comp < 0.0
        audit_rows.append({
            "side": side,
            "theta_comp": theta_comp,
            "expected_sign": "negative (substitution)",
            "sign_correct": sign_correct,
            "within2024_sd_log1p_nb": sd_within,
            "within2024_corr_with_semester": corr_sem,
            "within2024_corr_with_date": corr_day,
            "P3_TE25_RAW_wRMSE": m_p3["wRMSE_rate"],
            "F6_TE25_RAW_wRMSE": m_f6["wRMSE_rate"],
            "delta_wRMSE": m_f6["wRMSE_rate"] - m_p3["wRMSE_rate"],
            "P3_TE25_MSE_cnt": m_p3["MSE_count"],
            "F6_TE25_MSE_cnt": m_f6["MSE_count"],
            "S2a_HepingNb_P3_wRMSE": m_hep_p3["wRMSE_rate"],
            "S2a_HepingNb_F6_wRMSE": m_hep_f6["wRMSE_rate"],
            "S2a_HepingNb_P3_Bias": m_hep_p3["Bias_pct"],
            "S2a_HepingNb_F6_Bias": m_hep_f6["Bias_pct"],
            "S1b_NTUST_InFieldNb_SD": nb_ntust_var,
            "verdict": "PASS" if (sign_correct and m_f6["wRMSE_rate"] < m_p3["wRMSE_rate"] - 1e-4) else "ELIMINATED (Graveyard)",
        })
        f6_preds[side] = pred_f6_raw
        print(f"  {side}: theta_comp={theta_comp:+.4f} (sign_ok={sign_correct}), corr_day={corr_day:+.3f}, d_wRMSE={m_f6['wRMSE_rate']-m_p3['wRMSE_rate']:+.6f}")

    df_f6 = pd.DataFrame(audit_rows)
    df_f6.to_csv(SHOCK_DIR / "shock_F6_neighbor_competition_audit.csv", index=False)
    return df_f6, f6_preds


# ---------------------------------------------------------------------------
# 5. Master 5-Shock Resilience Benchmark Suite (S1 through S5)
# ---------------------------------------------------------------------------

def _calc_recovery_days(
    df_post: pd.DataFrame,
    pred_rate: np.ndarray,
    y_col: str,
    exp_col: str,
    init_gap: float,
) -> tuple[int, int]:
    """Days until 3-day rolling median |daily_pred/daily_y - 1| drops below 20% (80% rec) and 10% (90% rec) of init_gap."""
    day_df = pd.DataFrame({
        "date": df_post["date"].to_numpy(),
        "y": df_post[y_col].to_numpy(dtype=np.float64),
        "p": pred_rate * df_post[exp_col].to_numpy(dtype=np.float64),
    }).groupby("date", sort=True).sum()
    day_df = day_df[day_df["y"] > 0]
    if len(day_df) == 0:
        return 999, 999
    daily_err = np.abs(day_df["p"].to_numpy() / day_df["y"].to_numpy() - 1.0)
    roll = pd.Series(daily_err).rolling(3, min_periods=1).median().to_numpy()
    gap = max(abs(init_gap), 0.08)
    d80 = np.flatnonzero(roll <= 0.20 * gap)
    d90 = np.flatnonzero(roll <= 0.10 * gap)
    return (int(d80[0] + 1) if len(d80) > 0 else 999), (int(d90[0] + 1) if len(d90) > 0 else 999)


def _record_exante60_fixed(
    rows: list[dict[str, Any]],
    df_all: pd.DataFrame,
    y_col: str,
    exp_col: str,
    pred_rate: np.ndarray,
    model_name: str,
    side: str,
    K: int,
) -> None:
    """Exact 60-min ex-ante non-underestimation check on ALL normal-op hours incl. exp=0 (NaN when N_full60=0!)."""
    y = df_all[y_col].to_numpy(dtype=np.float64)
    exp = df_all[exp_col].to_numpy(dtype=np.float64)
    pred_60 = np.clip(pred_rate, 0.0, 500.0) * 60.0

    m_full = exp == 60.0
    m_cens = (exp >= 1.0) & (exp < 60.0)
    m_zero = exp == 0.0

    obs_tot = float(np.sum(y))
    pred60_tot = float(np.sum(pred_60))
    uncensored_lift_pct = (pred60_tot / max(obs_tot, 1.0) - 1.0) * 100.0

    if np.any(m_full):
        y_f, p_f = y[m_full], pred_60[m_full]
        rmse_f60 = math.sqrt(float(np.mean((y_f - p_f) ** 2)))
        mae_f60 = float(np.mean(np.abs(y_f - p_f)))
        bias_f60 = (float(np.sum(p_f)) / max(float(np.sum(y_f)), 1.0) - 1.0) * 100.0
    else:
        rmse_f60, mae_f60, bias_f60 = np.nan, np.nan, np.nan

    obs_cens_mean = float(np.mean(y[m_cens])) if np.any(m_cens) else np.nan
    pred60_cens_mean = float(np.mean(pred_60[m_cens])) if np.any(m_cens) else np.nan
    obs_z_mean = float(np.mean(y[m_zero])) if np.any(m_zero) else np.nan
    pred60_z_mean = float(np.mean(pred_60[m_zero])) if np.any(m_zero) else np.nan

    rows.append({
        "side": side, "model": model_name, "K": K,
        "N_all_normalop": int(len(y)),
        "N_full60": int(np.sum(m_full)),
        "N_cens_1_59": int(np.sum(m_cens)),
        "N_exp0": int(np.sum(m_zero)),
        "All_Obs_Total": obs_tot,
        "All_Pred60_Total": pred60_tot,
        "All_Uncensored_Recovery_pct": uncensored_lift_pct,
        "Full60_RMSE": rmse_f60, "Full60_MAE": mae_f60, "Full60_Bias_pct": bias_f60,
        "Cens1_59_Obs_Mean": obs_cens_mean, "Cens1_59_Pred60_Mean": pred60_cens_mean,
        "Exp0_Obs_Mean": obs_z_mean, "Exp0_Pred60_Mean": pred60_z_mean,
        "NonUnderestimation_Pass": bool((pred60_tot >= obs_tot) and (pred60_cens_mean > obs_cens_mean) and (pred60_z_mean > obs_z_mean)),
    })


def main() -> None:
    t0 = time.perf_counter()
    print("Loading derived datasets & augmenting strictly causal weather...")
    panel = pd.read_parquet(TEST_DIR / "derived_data" / "panel_minute_floored_2024_2025.parquet")
    panel = lab.augment_causal_weather(panel)
    stn_raw = pd.read_csv(TEST_DIR / "derived_data" / "station_continuous_features.csv", dtype={"station_id": str})

    p24 = panel[panel["year"] == 2024]
    p24_cvtr = panel[panel["date"] <= "2024-09-30"]
    p24_q4 = panel[(panel["date"] >= "2024-10-01") & (panel["date"] <= "2024-12-31")]
    p25_all = panel[panel["year"] == 2025]
    normop_25 = p25_all[p25_all["is_full_normal_op"] & (~p25_all["is_tdx_blackout"]) & p25_all["has_complete_weather"]].reset_index(drop=True)

    stn_24 = lab.build_train_only_station_svd(p24, stn_raw, semester_only=False)
    stn_cv = lab.build_train_only_station_svd(p24_cvtr, stn_raw, semester_only=False)

    # ---- Step 1: F6 Neighbor Competition Audit ----
    df_f6, _ = run_f6_neighbor_competition_audit(panel, stn_raw, stn_24)

    # Collectors across both sides
    tuning_dfs = []
    tuned_params_all: dict[str, Any] = {}
    base_2025_rows = []
    exante60_rows = []
    s1a_cold_rows = []
    s1b_cannib_rows = []
    s1b_traj_rows = []
    s2a_real_closure_rows = []
    s2b_synth_closure_rows = []
    s3_pruning_rows = []
    s4a_real_tdx_rows = []
    s4b_synth_poison_rows = []
    s5_shocks_rows = []

    filter_roster = [
        "F0_Static_Raw",
        "F1_Global_PG",
        "F2_Naive_Station_C14",
        "F3_Hier_PG",
        "F4_HQ_PG",
        "F5_Adaptive_HQ_PG",
        "F5b_Adaptive_HQ_PG_Spillover",
        # Graveyard ablation comparators
        "G3_FastPG_NoGate",
        "G4_Unbounded_CUSUM",
        "G5_Hardcoded_SpillBoost",
    ]
    main_filters = [
        "F0_Static_Raw",
        "F1_Global_PG",
        "F2_Naive_Station_C14",
        "F3_Hier_PG",
        "F4_HQ_PG",
        "F5_Adaptive_HQ_PG",
        "F5b_Adaptive_HQ_PG_Spillover",
    ]

    for side in ("Rent Y+", "Return Y-"):
        print(f"\n================ {side} ================")
        y_col = "y_rent" if side == "Rent Y+" else "y_ret"
        exp_col = "exp_rent_eff" if side == "Rent Y+" else "exp_ret_eff"
        v_col = "valid_rent" if side == "Rent Y+" else "valid_ret"

        # 2024 CV split (<=Sep 30 -> Q4)
        cv_tr = p24_cvtr[p24_cvtr[v_col]].reset_index(drop=True)
        cv_sids = set(cv_tr["station_id"].unique())
        cv_val = p24_q4[p24_q4[v_col] & p24_q4["station_id"].isin(cv_sids)].reset_index(drop=True)

        # Full 2024 -> 2025 splits
        tr24 = p24[p24[v_col]].reset_index(drop=True)
        common_sids = set(tr24["station_id"].unique())
        te25_common = p25_all[p25_all[v_col] & p25_all["station_id"].isin(common_sids)].reset_index(drop=True)
        te25_cold = p25_all[p25_all[v_col] & (~p25_all["station_id"].isin(common_sids))].reset_index(drop=True)
        te25_all_valid = p25_all[p25_all[v_col]].reset_index(drop=True)
        normop_common = normop_25[normop_25["station_id"].isin(common_sids)].reset_index(drop=True)

        # ---- Fit Champion P3_LowRank2_NoPol strictly on CV_TR (for 2024 Q4 tuning) ----
        res_cv = lab.fit_custom_poisson_fe(
            cv_tr, {"CV24Q4": cv_val}, stn_cv, y_col, exp_col, "P3_CV", side,
            CHAMP_RAIN, CHAMP_TEMP, CHAMP_RHYTHM, CHAMP_EVENT, CHAMP_SPATIAL, CHAMP_POLICY,
            recency_halflife_days=CHAMP_HL, lam_ridge=120.0, zero_fe_floor=CHAMP_ZERO_FE_FLOOR,
            return_preds=True,
        )
        tuned_prm, df_tune = tune_filters_strict_2024q4(
            cv_val, p24_q4, res_cv["preds"]["CV24Q4_RAW"], y_col, exp_col, stn_cv, side
        )
        tuning_dfs.append(df_tune)
        tuned_params_all[side] = tuned_prm
        print(f"  2024-Q4 Tuned F4: {tuned_prm['F4_HQ_PG']}")
        print(f"  2024-Q4 Tuned F5: {tuned_prm['F5_Adaptive_HQ_PG']}")

        # ---- Fit Champion P3_LowRank2_NoPol on Full 2024 ----
        res_24 = lab.fit_custom_poisson_fe(
            tr24, {"COMMON": te25_common, "COLD": te25_cold, "ALL": te25_all_valid},
            stn_24, y_col, exp_col, "P3_LowRank2_NoPol", side,
            CHAMP_RAIN, CHAMP_TEMP, CHAMP_RHYTHM, CHAMP_EVENT, CHAMP_SPATIAL, CHAMP_POLICY,
            recency_halflife_days=CHAMP_HL, lam_ridge=120.0, zero_fe_floor=CHAMP_ZERO_FE_FLOOR,
            return_preds=True,
        )
        K_p3, G_p3 = res_24["K"], res_24["G"]
        pred_tr_raw = res_24["preds"]["TRAIN"]
        pred_25_common_raw = res_24["preds"]["COMMON_RAW"]
        pred_25_all_raw = res_24["preds"]["ALL_RAW"]
        pred_normop_raw = lab.predict_from_state(
            res_24["predict_fn_state"], normop_common, stn_24,
            CHAMP_RAIN, CHAMP_TEMP, CHAMP_RHYTHM, CHAMP_EVENT, CHAMP_POLICY,
            lam_ridge=120.0, zero_fe_floor=CHAMP_ZERO_FE_FLOOR,
        )

        # ---- Fit M16 Reference on Full 2024 ----
        res_m16 = be.fit_and_predict_glm_spec(
            tr24, te25_common, stn_raw, y_col, exp_col,
            spec="M16_CHAMPION_DualGraph_QMLE", model_name="M16_DualGraph", side=side,
            family="poisson", recency_halflife_days=120.0, lam_ridge=150.0, lam_lap=600.0,
            return_train_preds=True,
        )
        res_m16_normop = be.fit_and_predict_glm_spec(
            tr24, normop_common, stn_raw, y_col, exp_col,
            spec="M16_CHAMPION_DualGraph_QMLE", model_name="M16_DualGraph", side=side,
            family="poisson", recency_halflife_days=120.0, lam_ridge=150.0, lam_lap=600.0,
        )
        # Extract M16 naive policy_ramp_60d slope for S5c repeal toggle comparison
        b_m16_ramp60 = float(res_m16["theta_hat"][res_m16["feat_names"].index("policy_ramp_60d")])

        # Build 2025 daily tensors (Common 118 stations & All 120 stations incl. Cold-Start)
        tens_common = build_daily_tensors(te25_common, p25_all, pred_25_common_raw, y_col, exp_col, stn_raw)
        tens_all = build_daily_tensors(te25_all_valid, p25_all, pred_25_all_raw, y_col, exp_col, stn_raw)
        tens_tr24 = build_daily_tensors(tr24, p24, pred_tr_raw, y_col, exp_col, stn_raw)

        # Map normop_common rows to tens_common (s, d) for exact 60-min ex-ante evaluation of F0..F5b!
        norm_s = normop_common["station_id"].map(tens_common["sid_to_i"]).to_numpy(dtype=np.int32)
        norm_d = normop_common["date"].map(tens_common["d_to_j"]).to_numpy(dtype=np.int32)

        # ---- 1. BASELINE FULL 2025 OOS & 60-MIN EX-ANTE VERIFICATION ----
        # Record M16 RAW & M16 C14 reference
        for m_lbl, m_pred_tr, m_pred_te, m_pred_no in [
            ("M16_DualGraph_RAW", res_m16["pred_train"], res_m16["pred_test_raw"], res_m16_normop["pred_test_raw"]),
            ("M16_DualGraph_C14", res_m16["pred_train"], res_m16["pred_test_causal"],
             res_m16_normop["pred_test_raw"] * (
                 pd.Series(normop_common["date"].to_numpy()).map(
                     pd.DataFrame({"date": te25_common["date"].to_numpy(),
                                   "mult": res_m16["pred_test_causal"] / np.maximum(res_m16["pred_test_raw"], 1e-12)})
                     .groupby("date")["mult"].mean()
                 ).fillna(1.0).to_numpy()
             )),
        ]:
            mt_tr = lab.evaluate_full(tr24, y_col, exp_col, m_pred_tr, m_lbl, side, "TRAIN_2024", res_m16["K"], res_m16["G"])
            mt_te = lab.evaluate_full(te25_common, y_col, exp_col, m_pred_te, m_lbl, side, "TEST_2025", res_m16["K"], res_m16["G"])
            base_2025_rows.append(_pack_base_row(side, m_lbl, res_m16["K"], res_m16["G"], mt_tr, mt_te))
            _record_exante60_fixed(exante60_rows, normop_common, y_col, exp_col, m_pred_no, m_lbl, side, res_m16["K"])

        # Evaluate ALL F0..F5b + Graveyard variants on Full 2025 (Common 118) & Full Train 2024
        preds_25_by_mode: dict[str, np.ndarray] = {}
        outs_25_by_mode: dict[str, dict[str, np.ndarray]] = {}
        for mode in filter_roster:
            prm = tuned_prm.get(mode, {})
            p_tr_m, _ = apply_filter_to_rates(tens_tr24, pred_tr_raw, mode, prm)
            p_te_m, out_te = apply_filter_to_rates(tens_common, pred_25_common_raw, mode, prm)
            preds_25_by_mode[mode] = p_te_m
            outs_25_by_mode[mode] = out_te

            mt_tr = lab.evaluate_full(tr24, y_col, exp_col, p_tr_m, mode, side, "TRAIN_2024", K_p3, G_p3)
            mt_te = lab.evaluate_full(te25_common, y_col, exp_col, p_te_m, mode, side, "TEST_2025", K_p3, G_p3)
            base_2025_rows.append(_pack_base_row(side, mode, K_p3, G_p3, mt_tr, mt_te))

            if mode in main_filters:
                p_no_m = pred_normop_raw * out_te["M_total"][norm_s, norm_d]
                _record_exante60_fixed(exante60_rows, normop_common, y_col, exp_col, p_no_m, mode, side, K_p3)

        print("  2025 Common OOS wRMSE summary:")
        for mode in main_filters:
            r_last = [r for r in base_2025_rows if r["side"] == side and r["model"] == mode][0]
            print(f"    {mode:30s} wRMSE={r_last['TE25_wRMSE']:.5f} MSE={r_last['TE25_MSE_cnt']:.2f} MAE={r_last['TE25_MAE_cnt']:.3f} Bias={r_last['TE25_Bias_pct']:+.2f}%")

        # ---- 2. SHOCK S1: STATION ADDITION (S1a Cold-Start + S1b NTUST Cannibalization) ----
        # S1a: Run filters on tens_all (123 stations) so all 3 cold-start stations get online Day 2+ learning!
        for mode in main_filters:
            prm = tuned_prm.get(mode, {})
            p_all_m, out_all = apply_filter_to_rates(tens_all, pred_25_all_raw, mode, prm)
            for c_sid, c_name, open_dt in [
                ("500119097", "臺大人文館", "2025-02-04"),
                ("500101266", "臺科大側門(基隆路四段73巷)", "2025-09-26"),
                ("500101265", "羅斯福路三段283巷", "2025-10-10"),
            ]:
                cm = (te25_all_valid["station_id"] == c_sid).to_numpy()
                sub_c = te25_all_valid.iloc[np.flatnonzero(cm)].copy()
                p_c = p_all_m[cm]
                uniq_d = np.sort(sub_c["date"].unique())
                day_rank = sub_c["date"].map({d: i + 1 for i, d in enumerate(uniq_d)}).to_numpy()
                for ph_name, ph_mask in [
                    ("Day1_ColdStart", day_rank == 1),
                    ("Days2_7", (day_rank >= 2) & (day_rank <= 7)),
                    ("Days8_14", (day_rank >= 8) & (day_rank <= 14)),
                    ("Day15_Plus_Steady", day_rank >= 15),
                    ("All_Active_Days", np.ones(len(sub_c), dtype=bool)),
                ]:
                    if not np.any(ph_mask):
                        continue
                    ms = lab.evaluate_full(sub_c.iloc[np.flatnonzero(ph_mask)], y_col, exp_col, p_c[ph_mask], mode, side, ph_name, K_p3, G_p3)
                    s1a_cold_rows.append({
                        "side": side, "station_id": c_sid, "station_name": c_name, "phase": ph_name, "model": mode,
                        "N": ms["N"], "wRMSE": ms["wRMSE_rate"], "MSE_cnt": ms["MSE_count"],
                        "MAE_cnt": ms["MAE_count"], "wR2": ms["wR2_rate"], "Bias_pct": ms["Bias_pct"],
                    })

        # S1b: Real Neighbor Cannibalization (500101025 臺灣科技大學側門 post-2025-09-26 & 500101027 後門 H2)
        for t_sid, t_name, start_dt, init_drop in [
            ("500101025", "臺灣科技大學側門", "2025-09-26", 0.35),
            ("500101027", "臺灣科技大學後門", "2025-07-01", 0.22),
        ]:
            tm = ((te25_common["station_id"] == t_sid) & (te25_common["date"] >= start_dt)).to_numpy()
            sub_t = te25_common.iloc[np.flatnonzero(tm)]
            for mode in main_filters:
                p_t = preds_25_by_mode[mode][tm]
                ms = lab.evaluate_full(sub_t, y_col, exp_col, p_t, mode, side, "S1b_Post", K_p3, G_p3)
                d80, d90 = _calc_recovery_days(sub_t, p_t, y_col, exp_col, init_drop)
                s1b_cannib_rows.append({
                    "side": side, "station_id": t_sid, "station_name": t_name, "post_start": start_dt,
                    "model": mode, "N": ms["N"], "post_wRMSE": ms["wRMSE_rate"],
                    "post_MSE_cnt": ms["MSE_count"], "post_MAE_cnt": ms["MAE_count"],
                    "post_Bias_pct": ms["Bias_pct"], "days_to_80pct": d80, "days_to_90pct": d90,
                })
            # Save daily recovery trajectory for 500101025 around 2025-09-10..2025-11-15 for notebook plotting!
            if t_sid == "500101025":
                wm = ((te25_common["station_id"] == t_sid) & (te25_common["date"] >= "2025-09-10") & (te25_common["date"] <= "2025-11-15")).to_numpy()
                sub_w = te25_common.iloc[np.flatnonzero(wm)]
                for mode in ("F0_Static_Raw", "F1_Global_PG", "F3_Hier_PG", "F4_HQ_PG", "F5_Adaptive_HQ_PG"):
                    pw = preds_25_by_mode[mode][wm]
                    ddf = pd.DataFrame({
                        "date": sub_w["date"].to_numpy(),
                        "y": sub_w[y_col].to_numpy(),
                        "p": pw * sub_w[exp_col].to_numpy(),
                    }).groupby("date", as_index=False).sum()
                    ddf["side"] = side
                    ddf["model"] = mode
                    ddf["ratio_p_over_y"] = ddf["p"] / np.maximum(ddf["y"], 1.0)
                    s1b_traj_rows.append(ddf)

        # ---- 3. SHOCK S2: STATION CLOSURE & NEIGHBOR SPILLOVER (S2a Real + S2b Synthetic) ----
        # S2a Real closures:
        #   (i) 500101234 和平東路二段90巷 (2025-07-02..08-27) -> neighbor 500101003 國北教大實小東側門 (166m, +55.8%!)
        #   (ii) 500119089 臺大獸醫館南側 (2025-11-14..12-02) -> neighbors <=200m (500119085, 500119084, 500119076, 500119064, 500119051)
        for case_nm, nb_list, d0, d1, init_g in [
            ("S2a_Heping90_to_NTUE_166m", ["500101003"], "2025-07-02", "2025-08-27", 0.45),
            ("S2a_VetBldg_to_5Neighbors", ["500119085", "500119084", "500119076", "500119064", "500119051"], "2025-11-14", "2025-12-02", 0.20),
        ]:
            sm = (te25_common["station_id"].isin(nb_list) & (te25_common["date"] >= d0) & (te25_common["date"] <= d1)).to_numpy()
            sub_s = te25_common.iloc[np.flatnonzero(sm)]
            for mode in main_filters + ["G5_Hardcoded_SpillBoost"]:
                ps = preds_25_by_mode[mode][sm]
                ms = lab.evaluate_full(sub_s, y_col, exp_col, ps, mode, side, case_nm, K_p3, G_p3)
                d80, d90 = _calc_recovery_days(sub_s, ps, y_col, exp_col, init_g)
                s2a_real_closure_rows.append({
                    "side": side, "case": case_nm, "model": mode, "N": ms["N"],
                    "wRMSE": ms["wRMSE_rate"], "MSE_cnt": ms["MSE_count"], "MAE_cnt": ms["MAE_count"],
                    "Bias_pct": ms["Bias_pct"], "days_to_80pct": d80, "days_to_90pct": d90,
                })

        # S2b Synthetic 21-day Major-Hub Closure (2025-09-15..10-05) routing 70% integer counts to <=300m neighbors!
        rng_s2 = np.random.default_rng(20250915)
        for hub_sid, hub_name in [("500101022", "捷運公館站(2號出口)"), ("500119059", "臺大共同教室北側")]:
            h_i = tens_common["sid_to_i"][hub_sid]
            nb_idx = np.flatnonzero(tens_common["adj_300"][h_i] > 0)
            # Take top 5 closest active neighbors <=300m
            nb_idx = nb_idx[np.argsort(tens_common["dist_mat"][h_i, nb_idx])[:5]]
            nb_sids = [tens_common["stations"][j] for j in nb_idx]
            w_nb = 1.0 / np.maximum(tens_common["dist_mat"][h_i, nb_idx], 30.0)
            w_nb = w_nb / w_nb.sum()

            te_sim = te25_common.copy()
            d_win = (te_sim["date"] >= "2025-09-15") & (te_sim["date"] <= "2025-10-05")
            # Compute hourly integer spillovers from closed hub
            hub_hr = te_sim[d_win & (te_sim["station_id"] == hub_sid)][["datetime", y_col]].set_index("datetime")[y_col].to_dict()
            # Route 70% of hub counts via exact multinomial thinning across the 5 neighbors
            add_map: dict[tuple[str, str], float] = {}
            for dt_k, y_val in hub_hr.items():
                n_routed = int(rng_s2.binomial(int(round(y_val)), 0.70))
                if n_routed > 0:
                    alloc = rng_s2.multinomial(n_routed, w_nb)
                    for sid_n, c_n in zip(nb_sids, alloc):
                        if c_n > 0:
                            add_map[(sid_n, dt_k)] = float(c_n)

            # Build simulated tensors & df
            y_sim = te_sim[y_col].to_numpy(dtype=np.float64).copy()
            nb_mask_sim = (d_win & te_sim["station_id"].isin(nb_sids)).to_numpy()
            for r_i in np.flatnonzero(nb_mask_sim):
                key = (te_sim["station_id"].iat[r_i], te_sim["datetime"].iat[r_i])
                if key in add_map:
                    y_sim[r_i] += add_map[key]
            # Mark closed hub as offline (zero valid counts & is_offline=1)
            hub_mask_sim = (d_win & (te_sim["station_id"] == hub_sid)).to_numpy()
            y_sim[hub_mask_sim] = 0.0
            te_sim[y_col] = y_sim

            tens_s2 = build_daily_tensors(te_sim, p25_all, pred_25_common_raw, y_col, exp_col, stn_raw)
            win_d_idx = [tens_s2["d_to_j"][d] for d in tens_s2["dates"] if "2025-09-15" <= d <= "2025-10-05"]
            tens_s2["is_offline"][h_i, win_d_idx] = 1.0
            tens_s2["Stop_hrs"][h_i, win_d_idx] = 24.0
            tens_s2["N_val"][h_i, win_d_idx] = 0.0

            sub_nb = te_sim.iloc[np.flatnonzero(nb_mask_sim)]
            for mode in main_filters + ["G5_Hardcoded_SpillBoost"]:
                prm = tuned_prm.get(mode, {})
                p_s2, _ = apply_filter_to_rates(tens_s2, pred_25_common_raw, mode, prm)
                p_nb = p_s2[nb_mask_sim]
                ms = lab.evaluate_full(sub_nb, y_col, exp_col, p_nb, mode, side, f"S2b_{hub_sid}", K_p3, G_p3)
                d80, d90 = _calc_recovery_days(sub_nb, p_nb, y_col, exp_col, 0.30)
                s2b_synth_closure_rows.append({
                    "side": side, "closed_hub": f"{hub_sid} {hub_name}", "model": mode,
                    "N_neighbor_rows": ms["N"], "wRMSE": ms["wRMSE_rate"],
                    "MSE_cnt": ms["MSE_count"], "MAE_cnt": ms["MAE_count"],
                    "Bias_pct": ms["Bias_pct"], "days_to_80pct": d80, "days_to_90pct": d90,
                })

        # ---- 4. SHOCK S3: EXTERNAL NODE RECLASSIFICATION (S -> 0, ZERO-RETRAIN INVARIANCE!) ----
        core_mask = (~te25_common["station_id"].isin(S3_EXTERNAL_HUBS)).to_numpy()
        te25_core = te25_common.iloc[np.flatnonzero(core_mask)].reset_index(drop=True)
        # Re-predict ONLY on te25_core using ALREADY-FITTED P3 state (ZERO retraining!)
        pred_core_direct = lab.predict_from_state(
            res_24["predict_fn_state"], te25_core, stn_24,
            CHAMP_RAIN, CHAMP_TEMP, CHAMP_RHYTHM, CHAMP_EVENT, CHAMP_POLICY,
            lam_ridge=120.0, zero_fe_floor=CHAMP_ZERO_FE_FLOOR,
        )
        max_abs_diff_f0 = float(np.max(np.abs(pred_core_direct - pred_25_common_raw[core_mask])))

        # Build pruned core tensors (external hubs completely removed from online telemetry feed!)
        p25_core_panel = p25_all[~p25_all["station_id"].isin(S3_EXTERNAL_HUBS)]
        tens_core = build_daily_tensors(te25_core, p25_core_panel, pred_core_direct, y_col, exp_col, stn_raw)

        for mode in main_filters:
            prm = tuned_prm.get(mode, {})
            p_full_on_core = preds_25_by_mode[mode][core_mask]
            p_pruned_core, _ = apply_filter_to_rates(tens_core, pred_core_direct, mode, prm)
            m_before = lab.evaluate_full(te25_core, y_col, exp_col, p_full_on_core, mode, side, "BeforePrune", K_p3, G_p3)
            m_after = lab.evaluate_full(te25_core, y_col, exp_col, p_pruned_core, mode, side, "AfterPrune", K_p3, G_p3)
            s3_pruning_rows.append({
                "side": side, "model": mode, "n_pruned_hubs": len(S3_EXTERNAL_HUBS),
                "n_core_stations": int(te25_core["station_id"].nunique()),
                "max_abs_rate_diff": float(np.max(np.abs(p_pruned_core - p_full_on_core))),
                "mean_abs_rate_diff": float(np.mean(np.abs(p_pruned_core - p_full_on_core))),
                "Core_Before_wRMSE": m_before["wRMSE_rate"], "Core_After_wRMSE": m_after["wRMSE_rate"],
                "Delta_wRMSE": m_after["wRMSE_rate"] - m_before["wRMSE_rate"],
                "Core_Before_Bias": m_before["Bias_pct"], "Core_After_Bias": m_after["Bias_pct"],
                "Delta_Bias_pct": m_after["Bias_pct"] - m_before["Bias_pct"],
            })
        print(f"  S3 Zero-Retrain F0 bit-for-bit invariance max|d_lambda| = {max_abs_diff_f0:.2e}")

        # ---- 5. SHOCK S4: REAL TDX SPARSE/BLACKOUT & SYNTHETIC TELEMETRY POISONING ----
        # S4a: Real TDX stress slices
        post_blk_dates = {"2025-02-13", "2025-02-18", "2025-02-28", "2025-04-21", "2025-05-11", "2025-08-13", "2025-11-03"}
        for sl_nm, sl_mask in [
            ("2025-04_SparseCliff", (te25_common["month"] == 4).to_numpy()),
            ("2025-12_SevereSparse", (te25_common["month"] == 12).to_numpy()),
            ("PostBlackout_NextDays", te25_common["date"].isin(post_blk_dates).to_numpy()),
        ]:
            sub_sl = te25_common.iloc[np.flatnonzero(sl_mask)]
            for mode in main_filters + ["G3_FastPG_NoGate"]:
                ps = preds_25_by_mode[mode][sl_mask]
                ms = lab.evaluate_full(sub_sl, y_col, exp_col, ps, mode, side, sl_nm, K_p3, G_p3)
                s4a_real_tdx_rows.append({
                    "side": side, "slice": sl_nm, "model": mode, "N": ms["N"],
                    "wRMSE": ms["wRMSE_rate"], "MSE_cnt": ms["MSE_count"],
                    "MAE_cnt": ms["MAE_count"], "Bias_pct": ms["Bias_pct"],
                })

        # S4b: Synthetic Telemetry Poisoning on clean March 2025 days (pre-sparse cliff!)
        # Test BOTH single busy hub (500101022) AND 20 busiest hubs simultaneously!
        # Glitch types: (i) 0-count dropout, (ii) 50% under-report, (iii) 3x glitch spike
        top20_idx = np.argsort(tens_common["mu_bar_s"])[-20:]
        hub1_idx = np.array([tens_common["sid_to_i"]["500101022"]])
        g_date = "2025-03-17"  # Clean Monday during semester!
        g_j = tens_common["d_to_j"][g_date]
        next1_j = [g_j + 1]
        next7_j = list(range(g_j + 1, g_j + 8))

        for scope_nm, tgt_idx in [("SingleHub", hub1_idx), ("20Hubs_Simultaneous", top20_idx)]:
            for glitch_nm, mult_g in [("ZeroCount_0x", 0.0), ("UnderReport_0.5x", 0.5), ("GlitchSpike_3.0x", 3.0)]:
                t_pois = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in tens_common.items()}
                t_pois["Y"][tgt_idx, g_j] = np.round(t_pois["Y"][tgt_idx, g_j] * mult_g)

                m_n1 = np.isin(tens_common["row_d"], next1_j) & np.isin(tens_common["row_s"], tgt_idx)
                m_n7 = np.isin(tens_common["row_d"], next7_j) & np.isin(tens_common["row_s"], tgt_idx)
                sub_n1 = te25_common.iloc[np.flatnonzero(m_n1)]
                sub_n7 = te25_common.iloc[np.flatnonzero(m_n7)]

                for mode in filter_roster:
                    if mode in {"F0_Static_Raw", "G5_Hardcoded_SpillBoost"}:
                        continue
                    prm = tuned_prm.get(mode, {})
                    p_clean = preds_25_by_mode[mode]
                    out_clean = outs_25_by_mode[mode]
                    p_pois, out_pois = apply_filter_to_rates(t_pois, pred_25_common_raw, mode, prm)

                    # Measure exact next-day (d+1) & 7-day (d+1..d+7) contamination!
                    m1_c = be.evaluate_predictions(sub_n1, y_col, exp_col, p_clean[m_n1], mode, side, "C")
                    m1_p = be.evaluate_predictions(sub_n1, y_col, exp_col, p_pois[m_n1], mode, side, "P")
                    m7_c = be.evaluate_predictions(sub_n7, y_col, exp_col, p_clean[m_n7], mode, side, "C7")
                    m7_p = be.evaluate_predictions(sub_n7, y_col, exp_col, p_pois[m_n7], mode, side, "P7")
                    max_swing = float(np.max(np.abs(out_pois["M_total"][tgt_idx, g_j + 1] - out_clean["M_total"][tgt_idx, g_j + 1])))

                    s4b_synth_poison_rows.append({
                        "side": side, "scope": scope_nm, "glitch": glitch_nm, "model": mode,
                        "NextDay_Delta_wRMSE": m1_p["wRMSE_rate"] - m1_c["wRMSE_rate"],
                        "NextDay_Delta_Bias_pct": m1_p["Bias_pct"] - m1_c["Bias_pct"],
                        "Next7d_Delta_wRMSE": m7_p["wRMSE_rate"] - m7_c["wRMSE_rate"],
                        "Next7d_Delta_Bias_pct": m7_p["Bias_pct"] - m7_c["Bias_pct"],
                        "Max_Spurious_Mult_Swing": max_swing,
                    })

        # ---- 6. SHOCK S5: ACUTE (5d) vs PERSISTENT (30d) vs PERMANENT POLICY REPEAL ----
        rng_s5 = np.random.default_rng(20250505)
        top5_idx = np.argsort(tens_common["mu_bar_s"])[-5:]
        top5_sids = [tens_common["stations"][j] for j in top5_idx]

        # S5a: 5-day localized acute shock (+60% spike & -50% drop on 5 hubs: 2025-05-12..05-16; hangover 2025-05-17..05-23)
        for acute_nm, acute_mult in [("S5a_Acute5d_Drop50", 0.50), ("S5a_Acute5d_Spike160", 1.60)]:
            te_s5 = te25_common.copy()
            sh_m = (te_s5["station_id"].isin(top5_sids) & (te_s5["date"] >= "2025-05-12") & (te_s5["date"] <= "2025-05-16")).to_numpy()
            ho_m = (te_s5["station_id"].isin(top5_sids) & (te_s5["date"] >= "2025-05-17") & (te_s5["date"] <= "2025-05-23")).to_numpy()
            y_s5 = te_s5[y_col].to_numpy(dtype=np.float64).copy()
            if acute_mult < 1.0:
                y_s5[sh_m] = rng_s5.binomial(y_s5[sh_m].astype(np.int64), acute_mult)
            else:
                y_s5[sh_m] = np.round(y_s5[sh_m] * acute_mult)
            te_s5[y_col] = y_s5
            tens_s5 = build_daily_tensors(te_s5, p25_all, pred_25_common_raw, y_col, exp_col, stn_raw)
            for mode in main_filters:
                p_s5, _ = apply_filter_to_rates(tens_s5, pred_25_common_raw, mode, tuned_prm.get(mode, {}))
                m_dur = lab.evaluate_full(te_s5.iloc[np.flatnonzero(sh_m)], y_col, exp_col, p_s5[sh_m], mode, side, "During", K_p3, G_p3)
                m_ho = lab.evaluate_full(te_s5.iloc[np.flatnonzero(ho_m)], y_col, exp_col, p_s5[ho_m], mode, side, "Hangover", K_p3, G_p3)
                s5_shocks_rows.append({
                    "side": side, "shock": acute_nm, "model": mode,
                    "During_wRMSE": m_dur["wRMSE_rate"], "During_Bias_pct": m_dur["Bias_pct"],
                    "Post_or_Hangover_wRMSE": m_ho["wRMSE_rate"], "Post_or_Hangover_Bias_pct": m_ho["Bias_pct"],
                    "days_to_80pct": np.nan, "days_to_90pct": np.nan,
                })

        # S5b: 30-day persistent local shock (-35% on 5 hubs: 2025-10-01..10-30)
        te_s5b = te25_common.copy()
        sh_b = (te_s5b["station_id"].isin(top5_sids) & (te_s5b["date"] >= "2025-10-01") & (te_s5b["date"] <= "2025-10-30")).to_numpy()
        y_s5b = te_s5b[y_col].to_numpy(dtype=np.float64).copy()
        y_s5b[sh_b] = rng_s5.binomial(y_s5b[sh_b].astype(np.int64), 0.65)
        te_s5b[y_col] = y_s5b
        tens_s5b = build_daily_tensors(te_s5b, p25_all, pred_25_common_raw, y_col, exp_col, stn_raw)
        sub_b = te_s5b.iloc[np.flatnonzero(sh_b)]
        for mode in main_filters:
            p_b, _ = apply_filter_to_rates(tens_s5b, pred_25_common_raw, mode, tuned_prm.get(mode, {}))
            m_b = lab.evaluate_full(sub_b, y_col, exp_col, p_b[sh_b], mode, side, "S5b", K_p3, G_p3)
            d80, d90 = _calc_recovery_days(sub_b, p_b[sh_b], y_col, exp_col, 0.35)
            s5_shocks_rows.append({
                "side": side, "shock": "S5b_Persistent30d_LocalDrop35", "model": mode,
                "During_wRMSE": m_b["wRMSE_rate"], "During_Bias_pct": m_b["Bias_pct"],
                "Post_or_Hangover_wRMSE": np.nan, "Post_or_Hangover_Bias_pct": np.nan,
                "days_to_80pct": d80, "days_to_90pct": d90,
            })

        # S5c: Permanent Policy Repeal (-30.0% Rent / -41.9% Return starting 2025-07-01 & 2025-09-15)
        repeal_mult = (1.0 - 0.2995) if side == "Rent Y+" else (1.0 - 0.4185)
        init_gap = 1.0 / repeal_mult - 1.0
        for r_date in ("2025-07-01", "2025-09-15"):
            te_rep = te25_common.copy()
            post_m = (te_rep["date"] >= r_date).to_numpy()
            y_rep = te_rep[y_col].to_numpy(dtype=np.float64).copy()
            y_rep[post_m] = rng_s5.binomial(y_rep[post_m].astype(np.int64), repeal_mult)
            te_rep[y_col] = y_rep
            tens_rep = build_daily_tensors(te_rep, p25_all, pred_25_common_raw, y_col, exp_col, stn_raw)
            sub_rep = te_rep.iloc[np.flatnonzero(post_m)]

            # Include M16 toggle comparator!
            p_m16_tog = np.where(post_m, res_m16["pred_test_raw"] * math.exp(-b_m16_ramp60), res_m16["pred_test_raw"])
            m_tog = lab.evaluate_full(sub_rep, y_col, exp_col, p_m16_tog[post_m], "M16_ToggleRamp60_to_0", side, r_date, res_m16["K"], res_m16["G"])
            d80_t, d90_t = _calc_recovery_days(sub_rep, p_m16_tog[post_m], y_col, exp_col, init_gap)
            s5_shocks_rows.append({
                "side": side, "shock": f"S5c_PolicyRepeal_{r_date}", "model": "M16_ToggleRamp60_to_0",
                "During_wRMSE": m_tog["wRMSE_rate"], "During_Bias_pct": m_tog["Bias_pct"],
                "Post_or_Hangover_wRMSE": m_tog["MSE_count"], "Post_or_Hangover_Bias_pct": m_tog["MAE_count"],
                "days_to_80pct": d80_t, "days_to_90pct": d90_t,
            })

            for mode in main_filters:
                p_r, _ = apply_filter_to_rates(tens_rep, pred_25_common_raw, mode, tuned_prm.get(mode, {}))
                m_r = lab.evaluate_full(sub_rep, y_col, exp_col, p_r[post_m], mode, side, r_date, K_p3, G_p3)
                d80, d90 = _calc_recovery_days(sub_rep, p_r[post_m], y_col, exp_col, init_gap)
                s5_shocks_rows.append({
                    "side": side, "shock": f"S5c_PolicyRepeal_{r_date}", "model": mode,
                    "During_wRMSE": m_r["wRMSE_rate"], "During_Bias_pct": m_r["Bias_pct"],
                    "Post_or_Hangover_wRMSE": m_r["MSE_count"], "Post_or_Hangover_Bias_pct": m_r["MAE_count"],
                    "days_to_80pct": d80, "days_to_90pct": d90,
                })

    # ---- Save ALL Verified Artifacts ----
    df_tune_all = pd.concat(tuning_dfs, ignore_index=True)
    df_base = pd.DataFrame(base_2025_rows)
    df_ex60 = pd.DataFrame(exante60_rows)
    df_s1a = pd.DataFrame(s1a_cold_rows)
    df_s1b = pd.DataFrame(s1b_cannib_rows)
    df_s1b_traj = pd.concat(s1b_traj_rows, ignore_index=True)
    df_s2a = pd.DataFrame(s2a_real_closure_rows)
    df_s2b = pd.DataFrame(s2b_synth_closure_rows)
    df_s3 = pd.DataFrame(s3_pruning_rows)
    df_s4a = pd.DataFrame(s4a_real_tdx_rows)
    df_s4b = pd.DataFrame(s4b_synth_poison_rows)
    df_s5 = pd.DataFrame(s5_shocks_rows)

    df_tune_all.to_csv(SHOCK_DIR / "shock_00_2024q4_tuning.csv", index=False)
    df_base.to_csv(SHOCK_DIR / "shock_01_baseline_2025_oos.csv", index=False)
    df_ex60.to_csv(SHOCK_DIR / "shock_02_exante_60min_all_normalop.csv", index=False)
    df_s1a.to_csv(SHOCK_DIR / "shock_S1a_coldstart_trajectory.csv", index=False)
    df_s1b.to_csv(SHOCK_DIR / "shock_S1b_real_cannibalization.csv", index=False)
    df_s1b_traj.to_csv(SHOCK_DIR / "shock_S1b_ntust_daily_trajectory.csv", index=False)
    df_s2a.to_csv(SHOCK_DIR / "shock_S2a_real_closure_spillover.csv", index=False)
    df_s2b.to_csv(SHOCK_DIR / "shock_S2b_synth_closure_spillover.csv", index=False)
    df_s3.to_csv(SHOCK_DIR / "shock_S3_external_node_pruning.csv", index=False)
    df_s4a.to_csv(SHOCK_DIR / "shock_S4a_real_tdx_sparse_blackout.csv", index=False)
    df_s4b.to_csv(SHOCK_DIR / "shock_S4b_synth_telemetry_poisoning.csv", index=False)
    df_s5.to_csv(SHOCK_DIR / "shock_S5_acute_persistent_repeal.csv", index=False)

    # Build Graveyard of Eliminated Shock-Adaptation Ideas directly from verified CSVs
    graveyard_rows = _build_shock_graveyard(df_base, df_f6, df_s2a, df_s4b, df_s5)
    pd.DataFrame(graveyard_rows).to_csv(SHOCK_DIR / "shock_graveyard_eliminated.csv", index=False)

    summary = {
        "base_backbone": f"P3_LowRank2_NoPol (K={K_p3}, hl=60d, zero_fe_floor=1e-4)",
        "tuning_split": "Strict 2024-only CV (Train <= 2024-09-30 -> Val 2024 Q4 real blackouts + synthetic Q4 glitches; ZERO 2025 leakage)",
        "tuned_params": tuned_params_all,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "artifacts": sorted([p.name for p in SHOCK_DIR.iterdir() if p.is_file()]),
    }
    (SHOCK_DIR / "shock_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nALL 5-SHOCK BENCHMARKS COMPLETE in {summary['elapsed_sec']}s! Saved {len(summary['artifacts'])} artifacts to {SHOCK_DIR}.")


def _pack_base_row(side: str, model: str, K: int, G: int, m_tr: dict, m_te: dict) -> dict[str, Any]:
    return {
        "side": side, "model": model, "K": K, "G": G,
        "TR24_wRMSE": m_tr["wRMSE_rate"], "TR24_MSE_cnt": m_tr["MSE_count"], "TR24_MAE_cnt": m_tr["MAE_count"],
        "TR24_wR2": m_tr["wR2_rate"], "TR24_PoisDev": m_tr["Pois_Dev"],
        "TE25_wRMSE": m_te["wRMSE_rate"], "TE25_wMAE": m_te["wMAE_rate"], "TE25_wR2": m_te["wR2_rate"],
        "TE25_MSE_cnt": m_te["MSE_count"], "TE25_MAE_cnt": m_te["MAE_count"],
        "TE25_PoisDev": m_te["Pois_Dev"], "TE25_Bias_pct": m_te["Bias_pct"],
        "TE25_Peak_wRMSE": m_te["Peak_wRMSE"], "TE25_Rain_wRMSE": m_te["Rain_wRMSE"],
    }


def _build_shock_graveyard(
    df_base: pd.DataFrame,
    df_f6: pd.DataFrame,
    df_s2a: pd.DataFrame,
    df_s4b: pd.DataFrame,
    df_s5: pd.DataFrame,
) -> list[dict[str, Any]]:
    def _b(m: str, s: str, col: str) -> float:
        sub = df_base[(df_base["model"] == m) & (df_base["side"] == s)]
        return float(sub[col].iloc[0]) if len(sub) else float("nan")

    def _p(m: str, s: str, glitch: str = "GlitchSpike_3.0x", scope: str = "20Hubs_Simultaneous") -> float:
        sub = df_s4b[(df_s4b["model"] == m) & (df_s4b["side"] == s) & (df_s4b["glitch"] == glitch) & (df_s4b["scope"] == scope)]
        return float(sub["Max_Spurious_Mult_Swing"].iloc[0]) if len(sub) else float("nan")

    f6_r = df_f6[df_f6["side"] == "Rent Y+"].iloc[0]
    f6_f = df_f6[df_f6["side"] == "Return Y-"].iloc[0]

    return [
        {
            "idea": "F2_Naive_Station_C14 (Unprotected 14d Station Ratio)",
            "Rent_2025_wRMSE": _b("F2_Naive_Station_C14", "Rent Y+", "TE25_wRMSE"),
            "Return_2025_wRMSE": _b("F2_Naive_Station_C14", "Return Y-", "TE25_wRMSE"),
            "Glitch_3x_MaxSwing_Rent": _p("F2_Naive_Station_C14", "Rent Y+"),
            "Glitch_3x_MaxSwing_Ret": _p("F2_Naive_Station_C14", "Return Y-"),
            "why_eliminated": "Unprotected against TDX glitches & blackouts; suffers severe next-day contamination and low-volume station variance without hierarchical Empirical-Bayes shrinkage.",
        },
        {
            "idea": "G3_FastPG_NoGate (Aggressive rho=0.55 without TDX Gate or Huber Clip)",
            "Rent_2025_wRMSE": _b("G3_FastPG_NoGate", "Rent Y+", "TE25_wRMSE"),
            "Return_2025_wRMSE": _b("G3_FastPG_NoGate", "Return Y-", "TE25_wRMSE"),
            "Glitch_3x_MaxSwing_Rent": _p("G3_FastPG_NoGate", "Rent Y+"),
            "Glitch_3x_MaxSwing_Ret": _p("G3_FastPG_NoGate", "Return Y-"),
            "why_eliminated": "Classic bias-variance blow-up: overreacts to daily noise and amplifies a single 3x TDX glitch into massive next-day forecast swings.",
        },
        {
            "idea": "G4_Unbounded_CUSUM (CUSUM without Single-Day Increment Cap)",
            "Rent_2025_wRMSE": _b("G4_Unbounded_CUSUM", "Rent Y+", "TE25_wRMSE"),
            "Return_2025_wRMSE": _b("G4_Unbounded_CUSUM", "Return Y-", "TE25_wRMSE"),
            "Glitch_3x_MaxSwing_Rent": _p("G4_Unbounded_CUSUM", "Rent Y+"),
            "Glitch_3x_MaxSwing_Ret": _p("G4_Unbounded_CUSUM", "Return Y-"),
            "why_eliminated": "Without capping single-day CUSUM increments at 0.65*h, a single 3x glitch triggers false-alarm fast forgetting immediately instead of waiting for 2+ clean days.",
        },
        {
            "idea": "F6_ActiveNeighborCount_250m (Static Physical Supply Competition Term)",
            "Rent_2025_wRMSE": float(f6_r["F6_TE25_RAW_wRMSE"]),
            "Return_2025_wRMSE": float(f6_f["F6_TE25_RAW_wRMSE"]),
            "Glitch_3x_MaxSwing_Rent": float("nan"),
            "Glitch_3x_MaxSwing_Ret": float("nan"),
            "why_eliminated": (
                f"Collinear with late-2024 opening wave (corr_date={f6_r['within2024_corr_with_date']:+.3f}); "
                f"estimated theta_comp={f6_r['theta_comp']:+.4f} (Rent) / {f6_f['theta_comp']:+.4f} (Return), "
                f"delta_wRMSE={f6_r['delta_wRMSE']:+.5f}/{f6_f['delta_wRMSE']:+.5f}, and structurally blind to external-border openings (NTUST SD=0)."
            ),
        },
        {
            "idea": "G5_Hardcoded_SpillBoost (Fixed 50% Inverse-Distance Closure Boost)",
            "Rent_2025_wRMSE": _b("G5_Hardcoded_SpillBoost", "Rent Y+", "TE25_wRMSE"),
            "Return_2025_wRMSE": _b("G5_Hardcoded_SpillBoost", "Return Y-", "TE25_wRMSE"),
            "Glitch_3x_MaxSwing_Rent": float("nan"),
            "Glitch_3x_MaxSwing_Ret": float("nan"),
            "why_eliminated": "Hardcoding an arbitrary Day-1 spillover % risks overshooting low-spillover closures (e.g., Vet Bldg); pure data-driven adaptive forgetting (F5b) lets actual observed neighbor flow determine exact magnitude.",
        },
        {
            "idea": "M16_ToggleRamp60_to_0 (Manual Explicit Policy Toggle on Repeal)",
            "Rent_2025_wRMSE": float(df_s5[(df_s5["model"] == "M16_ToggleRamp60_to_0") & (df_s5["side"] == "Rent Y+") & (df_s5["shock"] == "S5c_PolicyRepeal_2025-07-01")]["During_wRMSE"].iloc[0]),
            "Return_2025_wRMSE": float(df_s5[(df_s5["model"] == "M16_ToggleRamp60_to_0") & (df_s5["side"] == "Return Y-") & (df_s5["shock"] == "S5c_PolicyRepeal_2025-07-01")]["During_wRMSE"].iloc[0]),
            "Glitch_3x_MaxSwing_Rent": float("nan"),
            "Glitch_3x_MaxSwing_Ret": float("nan"),
            "why_eliminated": "Confounded +140% naive policy_ramp_60d slope causes catastrophic over-correction on repeal (-43% to -55% bias, never recovers), completely dominated by policy-blind Adaptive-HQ-PG (F5).",
        },
    ]


if __name__ == "__main__":
    main()

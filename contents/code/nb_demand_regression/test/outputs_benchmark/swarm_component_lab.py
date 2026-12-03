"""
Adversarial Component Battle Lab for NTU YouBike 2.0 Demand Modeling.

Strictly read-only with respect to `benchmark_engine.py` and `econ-5166-student-kit/`.
All artifacts are saved exclusively inside `outputs_benchmark/swarm_artifacts/`.

Zero-Leakage Guarantee:
  - ALL hyperparameter / formula selection is performed strictly on 2024-only temporal CV
    (Train <= 2024-09-30 -> Val 2024-10-01..2024-12-31).
  - 2025 held-out test data is NEVER used for tuning, feature selection, or early stopping.
  - The Post-hoc Seasonally-Matched YoY DiD in Battle D Part D2 is explicitly isolated
    as an economic identification diagnostic ONLY (never fed into predictive models).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

TEST_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = OUT_DIR / "swarm_artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

if str(TEST_DIR) not in sys.path:
    sys.path.insert(0, str(TEST_DIR))

import benchmark_engine as be  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Causal Weather Feature Augmentation & Train-Only Station SVD
# ---------------------------------------------------------------------------

def augment_causal_weather(panel: pd.DataFrame) -> pd.DataFrame:
    """
    Compute strictly causal hourly weather memory & biometeorological features
    on the complete sorted hourly weather timeline, then merge onto panel.
    """
    wx = (
        panel[["datetime", "date", "hour", "Temp", "HUMD", "rain_1h_mm", "D24R"]]
        .drop_duplicates("datetime")
        .sort_values("datetime")
        .reset_index(drop=True)
    )
    wx["dt"] = pd.to_datetime(wx["datetime"])
    full_dt = pd.date_range(wx["dt"].min(), wx["dt"].max(), freq="h")
    wx = wx.set_index("dt").reindex(full_dt).reset_index().rename(columns={"index": "dt"})
    wx["datetime"] = wx["dt"].dt.strftime("%Y-%m-%d %H:%M:%S")
    wx["date_s"] = wx["dt"].dt.strftime("%Y-%m-%d")
    wx["hour_s"] = wx["dt"].dt.hour

    r = wx["rain_1h_mm"].fillna(0.0).to_numpy(dtype=np.float64)
    T = wx["Temp"].to_numpy(dtype=np.float64)
    H = wx["HUMD"].to_numpy(dtype=np.float64)  # already in [0, 1]

    # Recursive exponential wet-surface memory M_t(tau) = sum_{j=1}^{24} exp(-j/tau) R_{t-j}
    for tau in (2, 4, 8):
        decay = np.exp(-np.arange(1, 25, dtype=np.float64) / float(tau))
        mem = np.zeros_like(r)
        for j, wj in enumerate(decay, start=1):
            mem[j:] += wj * r[:-j]
        wx[f"rain_mem_tau{tau}"] = mem

    # B1-F3: Morning-commute lock-in (causal: only active for hour >= 9)
    morn_max = (
        wx[wx["hour_s"].isin([6, 7, 8, 9])]
        .groupby("date_s")["rain_1h_mm"]
        .max()
        .fillna(0.0)
        .rename("morn_rain_max")
    )
    wx = wx.merge(morn_max, on="date_s", how="left")
    wx["morn_lockin_1mm"] = ((wx["hour_s"] >= 9) & (wx["morn_rain_max"] > 1.0)).astype(np.float64)

    # B2-a: Thom Discomfort Index (pure biometeorology; H in [0, 1])
    wx["thom_di"] = T - 0.55 * (1.0 - H) * (T - 14.5)

    # B2-b: Muggy humidity hinge (H > 0.70)
    wx["humd_muggy_70"] = np.maximum(0.0, H - 0.70)

    # B2-c: Symmetric bounded Super-Gaussian around T*=24, sigma=12, q=4
    wx["temp_sym_bsg"] = 1.0 - np.exp(-((np.abs(np.nan_to_num(T, nan=24.0) - 24.0) / 12.0) ** 4))

    # B2-F1: Symmetric quadratic (T - 24)^2 / 100
    wx["temp_sym_quad"] = ((T - 24.0) / 10.0) ** 2

    # B2-F2: Midday solar heat interaction 1[h in 10..16] * (T - 28)+
    wx["midday_solar_heat"] = (
        wx["hour_s"].isin([10, 11, 12, 13, 14, 15, 16]).astype(np.float64)
        * np.maximum(0.0, T - 28.0)
    )

    # B2-F3: 24h Cold-Front Shock max(0, T_{t-24} - T_t)
    t_lag24 = np.roll(T, 24)
    t_lag24[:24] = T[:24]
    wx["cold_front_24h"] = np.maximum(0.0, np.nan_to_num(t_lag24 - T, nan=0.0))

    new_cols = [
        "datetime",
        "rain_mem_tau2", "rain_mem_tau4", "rain_mem_tau8",
        "morn_lockin_1mm",
        "thom_di", "humd_muggy_70", "temp_sym_bsg",
        "temp_sym_quad", "midday_solar_heat", "cold_front_24h",
    ]
    return panel.merge(wx[new_cols], on="datetime", how="left", validate="many_to_one")


def build_train_only_station_svd(
    train_panel: pd.DataFrame,
    stn_df: pd.DataFrame,
    semester_only: bool = False,
) -> pd.DataFrame:
    """
    Strictly train-only unsupervised SVD of station diurnal profiles (weekday + weekend 24h
    Rent & Return normalized profiles + log weekday/weekend ratio).
    Zero leakage from validation/test periods; cold-start stations get Gaussian geo-interpolation.
    """
    st = stn_df[["station_id", "PositionLat", "PositionLon", "dist_sports_center_m",
                 "dist_campus_core_m", "dist_nearest_mrt_m", "dist_dorms_east_m",
                 "kern_venue_300", "kern_venue_600", "kern_campus_450",
                 "kern_mrt_350", "kern_dorm_400"]].copy()

    sub = train_panel[train_panel["semester_raw"] == 1] if semester_only else train_panel
    tr_r = sub[sub["valid_rent"]]
    tr_f = sub[sub["valid_ret"]]
    active_sids = sorted(set(tr_r["station_id"].unique()) | set(tr_f["station_id"].unique()))
    active_mask = st["station_id"].isin(active_sids).to_numpy()

    def _piv(df_s: pd.DataFrame, y_c: str, e_c: str, wd_val: int) -> np.ndarray:
        g = df_s[df_s["weekday"] == wd_val].groupby(["station_id", "hour"])[[y_c, e_c]].sum()
        rate = (g[y_c] / np.maximum(g[e_c], 1.0)).unstack(fill_value=0.0)
        return rate.reindex(index=active_sids, columns=range(24), fill_value=0.0).to_numpy(dtype=np.float64)

    pr_wd = _piv(tr_r, "y_rent", "exp_rent_eff", 1)
    pf_wd = _piv(tr_f, "y_ret", "exp_ret_eff", 1)
    pr_we = _piv(tr_r, "y_rent", "exp_rent_eff", 0)
    pf_we = _piv(tr_f, "y_ret", "exp_ret_eff", 0)

    # Normalize total profile per station so SVD captures SHAPE & polarity (volume is in FE)
    mat_raw = np.hstack([pr_wd, pf_wd, pr_we, pf_we])
    row_sums = np.maximum(mat_raw.sum(axis=1, keepdims=True), 1e-6)
    mat_norm = mat_raw / row_sums
    mat_centered = mat_norm - mat_norm.mean(axis=0, keepdims=True)
    U, S, _ = np.linalg.svd(mat_centered, full_matrices=False)

    act_df = pd.DataFrame({"station_id": active_sids})
    for k in range(4):
        v = U[:, k] * S[k]
        v = (v - v.mean()) / max(v.std(), 1e-8)
        act_df[f"u_svd_{k+1}"] = v

    # Pure weekday/weekend log ratio (using all train_panel or semester_only)
    wd_r = tr_r.groupby(["station_id", "weekday"])[["y_rent", "exp_rent_eff"]].sum()
    wd_rate = (wd_r["y_rent"] / np.maximum(wd_r["exp_rent_eff"], 1.0)).unstack(fill_value=1e-4).reindex(active_sids, fill_value=1e-4)
    lwr = np.log(np.maximum(wd_rate[1].to_numpy(), 1e-4) / np.maximum(wd_rate[0].to_numpy(), 1e-4))
    act_df["u_wd_we"] = (lwr - lwr.mean()) / max(lwr.std(), 1e-8)

    # Tidal index
    net = pr_wd - pf_wd
    am_net = net[:, [7, 8, 9]].mean(axis=1)
    pm_net = net[:, [17, 18, 19]].mean(axis=1)
    tot_scale = np.maximum((pr_wd + pf_wd).mean(axis=1), 1e-4)
    tidal = (am_net - pm_net) / tot_scale
    act_df["u_tidal"] = (tidal - tidal.mean()) / max(tidal.std(), 1e-8)

    # Log volume (for B4-F2 dock/volume scaling test)
    vol = tr_r.groupby("station_id")["y_rent"].sum().reindex(active_sids, fill_value=0.0).to_numpy(dtype=np.float64)
    lv = np.log1p(vol)
    act_df["u_log_vol"] = (lv - lv.mean()) / max(lv.std(), 1e-8)

    # Pure open-map single-scale kernels (ell=400m — NO 5-scale hacking)
    st["om_campus"] = np.exp(-st["dist_campus_core_m"] / 400.0)
    st["om_mrt"] = np.exp(-st["dist_nearest_mrt_m"] / 400.0)
    st["om_venue"] = np.exp(-st["dist_sports_center_m"] / 400.0)
    st["om_dorm"] = np.exp(-st["dist_dorms_east_m"] / 400.0)

    st = st.merge(act_df, on="station_id", how="left")
    interp_cols = ["u_svd_1", "u_svd_2", "u_svd_3", "u_svd_4", "u_wd_we", "u_tidal", "u_log_vol"]
    if not np.all(active_mask):
        W_c = be._cold_start_geo_weights(
            st, st.loc[~active_mask, "station_id"].tolist(), active_sids, length_scale_m=320.0
        )
        act_vals = st.set_index("station_id").loc[active_sids, interp_cols].to_numpy(dtype=np.float64)
        interp_vals = W_c @ act_vals
        cold_idx = np.flatnonzero(~active_mask)
        for j, col_nm in enumerate(interp_cols):
            st.iloc[cold_idx, st.columns.get_loc(col_nm)] = interp_vals[:, j]
    return st


# ---------------------------------------------------------------------------
# 2. Extended Evaluation Metrics (Course Mandatory MSE & MAE + All Benchmarks)
# ---------------------------------------------------------------------------

def evaluate_full(
    df: pd.DataFrame,
    y_col: str,
    exp_col: str,
    pred_rate: np.ndarray,
    model_name: str,
    side: str,
    split: str,
    K: int,
    G: int,
    alpha_ref: float = 0.20,
) -> dict[str, Any]:
    m = be.evaluate_predictions(df, y_col, exp_col, pred_rate, model_name, side, split, alpha_ref=alpha_ref)
    m["wMSE_rate"] = m["wRMSE_rate"] ** 2
    m["MSE_count"] = m["RMSE_count"] ** 2
    m["K"] = int(K)
    m["G"] = int(G)
    m["Total_Params"] = int(K + G)
    return m


# ---------------------------------------------------------------------------
# 3. Causal Online Filters (Strict d' < d — Zero Future Leakage)
# ---------------------------------------------------------------------------

def apply_causal_poisson_gamma_filter(
    df_test: pd.DataFrame,
    pred_rate_raw: np.ndarray,
    y_col: str,
    exp_col: str,
    rho: float = 0.85,
    prior_days: float = 3.0,
) -> np.ndarray:
    """
    Exact 1-parameter Conjugate Discounted Poisson-Gamma Filter (West & Harrison):
      alpha_d = rho * alpha_{d-1} + Y_{d-1}
      beta_d  = rho * beta_{d-1}  + mu_hat_{d-1}
      m_hat_d = alpha_d / beta_d   (uses ONLY strictly past days d' < d!)
    """
    dates = df_test["date"].to_numpy()
    uniq_dates = np.sort(np.unique(dates))
    y = df_test[y_col].to_numpy(dtype=np.float64)
    exp = df_test[exp_col].to_numpy(dtype=np.float64)
    pred_cnt = pred_rate_raw * exp

    day_df = pd.DataFrame({"date": dates, "y": y, "p": pred_cnt}).groupby("date", sort=True).sum()
    y_d = day_df["y"].to_numpy()
    p_d = day_df["p"].to_numpy()

    # Initialize neutral prior from Day-1 ex-ante predicted scale (zero y peeking)
    p0 = max(float(p_d[0]), 1.0)
    alpha_s = prior_days * p0
    beta_s = prior_days * p0

    mult_by_date: dict[str, float] = {}
    for idx, d_str in enumerate(uniq_dates):
        if idx == 0:
            mult_by_date[d_str] = 1.0
        else:
            alpha_s = rho * alpha_s + y_d[idx - 1]
            beta_s = rho * beta_s + p_d[idx - 1]
            mult_by_date[d_str] = float(np.clip(alpha_s / max(beta_s, 1e-6), 0.35, 3.0))

    g_mult = pd.Series(dates).map(mult_by_date).to_numpy(dtype=np.float64)
    return pred_rate_raw * g_mult


def apply_causal_ewma_log_filter(
    df_test: pd.DataFrame,
    pred_rate_raw: np.ndarray,
    y_col: str,
    exp_col: str,
    gamma: float = 0.15,
) -> np.ndarray:
    """Strictly causal log-ratio EWMA filter using only d' < d."""
    dates = df_test["date"].to_numpy()
    uniq_dates = np.sort(np.unique(dates))
    y = df_test[y_col].to_numpy(dtype=np.float64)
    exp = df_test[exp_col].to_numpy(dtype=np.float64)
    pred_cnt = pred_rate_raw * exp

    day_df = pd.DataFrame({"date": dates, "y": y, "p": pred_cnt}).groupby("date", sort=True).sum()
    y_d = day_df["y"].to_numpy()
    p_d = day_df["p"].to_numpy()

    log_m = 0.0
    mult_by_date: dict[str, float] = {}
    for idx, d_str in enumerate(uniq_dates):
        if idx == 0:
            mult_by_date[d_str] = 1.0
        else:
            obs_lr = math.log(max(y_d[idx - 1], 1.0) / max(p_d[idx - 1], 1.0))
            obs_lr = float(np.clip(obs_lr, -1.2, 1.2))
            log_m = (1.0 - gamma) * log_m + gamma * obs_lr
            mult_by_date[d_str] = float(np.clip(math.exp(log_m), 0.35, 3.0))

    g_mult = pd.Series(dates).map(mult_by_date).to_numpy(dtype=np.float64)
    return pred_rate_raw * g_mult


# ---------------------------------------------------------------------------
# 4. Modular Component Feature Builders
# ---------------------------------------------------------------------------

def _fourier_basis(hr: np.ndarray, H: int) -> np.ndarray:
    cols = [np.ones(len(hr), dtype=np.float64)]
    ang = 2.0 * np.pi * hr.astype(np.float64) / 24.0
    for k in range(1, H + 1):
        cols.append(np.cos(k * ang))
        cols.append(np.sin(k * ang))
    return np.column_stack(cols)


def _daypart4_basis(hr: np.ndarray) -> np.ndarray:
    return np.column_stack([
        ((hr >= 0) & (hr <= 6)).astype(np.float64),
        ((hr >= 7) & (hr <= 11)).astype(np.float64),
        ((hr >= 12) & (hr <= 16)).astype(np.float64),
        (hr >= 17).astype(np.float64),
    ])


def build_weather_block(df: pd.DataFrame, rain_spec: str, temp_spec: str) -> tuple[list[tuple[str, np.ndarray]], float]:
    cols: list[tuple[str, np.ndarray]] = []
    # --- Rain ---
    if rain_spec == "R_M16_7term":
        cols += [
            ("log1p_Precip", df["log1p_Precip"].to_numpy()),
            ("is_rain", df["is_rain"].to_numpy()),
            ("is_trace_rain", df["is_trace_rain"].to_numpy()),
            ("log1p_rain_lag1", df["log1p_rain_lag1"].to_numpy()),
            ("log1p_rain_lag2", df["log1p_rain_lag2"].to_numpy()),
            ("log1p_D24R", df["log1p_D24R"].to_numpy()),
            ("morning_rain_causal", df["morning_rain_causal"].to_numpy()),
        ]
    elif rain_spec.startswith("R_B1a_"):
        # Format: R_B1a_tau{2,4,8}_k{05,10}_K{2,3}
        parts = rain_spec.split("_")
        tau = int(parts[2].replace("tau", ""))
        kappa = 0.5 if parts[3] == "k05" else 1.0
        k_mode = parts[4]
        r = df["rain_1h_mm"].to_numpy(dtype=np.float64)
        m = df[f"rain_mem_tau{tau}"].to_numpy(dtype=np.float64)
        cols += [
            (f"log1p_R_k{kappa}", np.log1p(np.maximum(r, 0.0) / kappa)),
            (f"log1p_M_tau{tau}_k{kappa}", np.log1p(np.maximum(m, 0.0) / kappa)),
        ]
        if k_mode == "K3":
            cols.append(("is_rain", df["is_rain"].to_numpy()))
    elif rain_spec.startswith("R_B1b_"):
        # Format: R_B1b_tau{2,4,8}_k{1,2}
        parts = rain_spec.split("_")
        tau = int(parts[2].replace("tau", ""))
        kappa = float(parts[3].replace("k", ""))
        r = df["rain_1h_mm"].to_numpy(dtype=np.float64)
        m = df[f"rain_mem_tau{tau}"].to_numpy(dtype=np.float64)
        cols += [
            (f"sat_R_k{kappa}", 1.0 - np.exp(-np.maximum(r, 0.0) / kappa)),
            (f"sat_M_tau{tau}", 1.0 - np.exp(-np.maximum(m, 0.0) / (2.0 * kappa))),
        ]
    elif rain_spec == "R_B1c_RawMin_K3":
        cols += [
            ("is_rain", df["is_rain"].to_numpy()),
            ("log1p_Precip", df["log1p_Precip"].to_numpy()),
            ("log1p_D24R", df["log1p_D24R"].to_numpy()),
        ]
    elif rain_spec == "R_B1F1_Linear_K1":
        cols += [("rain_1h_mm", df["rain_1h_mm"].to_numpy(dtype=np.float64))]
    elif rain_spec == "R_B1F2_Binary_K1":
        cols += [("is_rain", df["is_rain"].to_numpy())]
    elif rain_spec == "R_B1F3_MornLockin":
        r = df["rain_1h_mm"].to_numpy(dtype=np.float64)
        m = df["rain_mem_tau4"].to_numpy(dtype=np.float64)
        cols += [
            ("log1p_R_k1.0", np.log1p(np.maximum(r, 0.0))),
            ("log1p_M_tau4_k1.0", np.log1p(np.maximum(m, 0.0))),
            ("is_rain", df["is_rain"].to_numpy()),
            ("morn_lockin_1mm", df["morn_lockin_1mm"].to_numpy()),
        ]
    else:
        raise ValueError(f"Unknown rain_spec: {rain_spec}")

    # --- Thermal & Atmospheric Discomfort ---
    T = df["Temp"].to_numpy(dtype=np.float64)
    H = df["HUMD"].to_numpy(dtype=np.float64)
    DI = df["thom_di"].to_numpy(dtype=np.float64)

    if temp_spec == "T_M16_BSG_Humd_K4":
        cols += [
            ("temp_bsg_cold", df["temp_bsg_cold"].to_numpy()),
            ("temp_bsg_hot", df["temp_bsg_hot"].to_numpy()),
            ("HUMD", H),
            ("temp_x_humd", df["temp_x_humd"].to_numpy()),
        ]
    elif temp_spec == "T_BSG_Humd_K3":
        cols += [
            ("temp_bsg_cold", df["temp_bsg_cold"].to_numpy()),
            ("temp_bsg_hot", df["temp_bsg_hot"].to_numpy()),
            ("HUMD", H),
        ]
    elif temp_spec == "T_M02_Linear_K2":
        cols += [("Temp", T), ("HUMD", H)]
    elif temp_spec.startswith("T_B2a_DI"):
        # T_B2a_DI{21,22,23,24}_p{1,2}[_H]
        parts = temp_spec.split("_")
        di0 = float(parts[2].replace("DI", ""))
        pw = int(parts[3].replace("p", ""))
        scale = 10.0 if pw == 2 else 1.0
        cols += [
            (f"di_cold_{int(di0)}_p{pw}", (np.maximum(0.0, di0 - DI) / scale) ** pw),
            (f"di_hot_{int(di0)}_p{pw}", (np.maximum(0.0, DI - di0) / scale) ** pw),
        ]
        if len(parts) > 4 and parts[4] == "H":
            cols.append(("HUMD", H))
    elif temp_spec == "T_B2b_Hinge_Muggy_K3":
        cols += [
            ("temp_cold_hinge", df["temp_cold_hinge"].to_numpy()),
            ("temp_hot_hinge", df["temp_hot_hinge"].to_numpy()),
            ("humd_muggy_70", df["humd_muggy_70"].to_numpy()),
        ]
    elif temp_spec == "T_B2b_Hinge_Humd_K3":
        cols += [
            ("temp_cold_hinge", df["temp_cold_hinge"].to_numpy()),
            ("temp_hot_hinge", df["temp_hot_hinge"].to_numpy()),
            ("HUMD", H),
        ]
    elif temp_spec == "T_B2c_SymBSG_Humd_K2":
        cols += [("temp_sym_bsg", df["temp_sym_bsg"].to_numpy()), ("HUMD", H)]
    elif temp_spec == "T_B2F1_SymQuad_K1":
        cols += [("temp_sym_quad", df["temp_sym_quad"].to_numpy())]
    elif temp_spec == "T_B2F2_MiddaySun":
        cols += [
            ("temp_cold_hinge", df["temp_cold_hinge"].to_numpy()),
            ("temp_hot_hinge", df["temp_hot_hinge"].to_numpy()),
            ("HUMD", H),
            ("midday_solar_heat", df["midday_solar_heat"].to_numpy()),
        ]
    elif temp_spec == "T_B2F3_ColdFront24h":
        cols += [
            ("temp_cold_hinge", df["temp_cold_hinge"].to_numpy()),
            ("temp_hot_hinge", df["temp_hot_hinge"].to_numpy()),
            ("HUMD", H),
            ("cold_front_24h", df["cold_front_24h"].to_numpy()),
        ]
    else:
        raise ValueError(f"Unknown temp_spec: {temp_spec}")

    return cols, 0.1


def build_rhythm_event_block(
    df: pd.DataFrame,
    stn_df: pd.DataFrame,
    rhythm_spec: str,
    event_spec: str = "B6b_Localized2",
) -> tuple[list[sparse.csc_matrix], list[str], list[np.ndarray]]:
    N = len(df)
    hr = df["hour"].to_numpy(dtype=np.int32)
    wd = df["weekday"].to_numpy(dtype=np.float64)
    dow = df["day_of_week"].to_numpy(dtype=np.int32)
    sem = df["semester_raw"].to_numpy(dtype=np.float64)
    sem_wd = ((df["semester_raw"].to_numpy() == 1) & (df["weekday"].to_numpy() == 1)).astype(np.float64)
    sem_we = ((df["semester_raw"].to_numpy() == 1) & (df["weekday"].to_numpy() == 0)).astype(np.float64)
    op = df["opening"].to_numpy(dtype=np.float64)
    mid = df["midterm"].to_numpy(dtype=np.float64)
    fin = df["final_exam"].to_numpy(dtype=np.float64)
    ex = df["exam"].to_numpy(dtype=np.float64)
    fri = df["is_friday_work"].to_numpy(dtype=np.float64)
    sun = df["is_sunday_off"].to_numpy(dtype=np.float64)

    blocks: list[sparse.csc_matrix] = []
    names: list[str] = []
    pens: list[np.ndarray] = []

    def _add_dense(cols: list[tuple[str, np.ndarray]], ridge: float = 0.1) -> None:
        if not cols:
            return
        blocks.append(sparse.csc_matrix(np.column_stack([c[1].astype(np.float64) for c in cols])))
        names.extend([c[0] for c in cols])
        pens.append(np.eye(len(cols)) * ridge)

    def _add_hr_dummies(prefix: str, mask: np.ndarray, ridge: float = 1.0) -> None:
        blocks.append(be._hour_dummies(hr, mask))
        names.extend([f"{prefix}_h{h:02d}" for h in range(24)])
        pens.append(np.eye(24) * ridge)

    def _add_basis_interact(prefix: str, mask: np.ndarray, B: np.ndarray, ridge: float = 0.2) -> None:
        mat = B * mask[:, None]
        blocks.append(sparse.csc_matrix(mat))
        names.extend([f"{prefix}_b{j}" for j in range(B.shape[1])])
        pens.append(np.eye(B.shape[1]) * ridge)

    clean_cal_scalars = [
        ("is_summer_break", df["is_summer_break"].to_numpy(dtype=np.float64)),
        ("is_national_holiday", df["is_national_holiday"].to_numpy(dtype=np.float64)),
        ("is_cny", df["is_cny"].to_numpy(dtype=np.float64)),
    ]
    suspect_cal_scalars = [
        ("sem_buffer_pre", df["sem_buffer_pre"].to_numpy(dtype=np.float64)),
        ("sem_buffer_post", df["sem_buffer_post"].to_numpy(dtype=np.float64)),
        ("sem_progress", df["sem_progress"].to_numpy(dtype=np.float64)),
        ("dow_tue", ((dow == 2) & (wd == 1)).astype(np.float64)),
        ("dow_wed", ((dow == 3) & (wd == 1)).astype(np.float64)),
        ("dow_thu", ((dow == 4) & (wd == 1)).astype(np.float64)),
        ("is_typhoon", df["is_typhoon"].to_numpy(dtype=np.float64)),
        ("is_makeup_workday", df["is_makeup_workday"].to_numpy(dtype=np.float64)),
        ("is_labor_day", df["is_labor_day"].to_numpy(dtype=np.float64)),
        ("is_long_weekend", df["is_long_weekend"].to_numpy(dtype=np.float64)),
    ]

    if rhythm_spec == "B_M16_185":
        _add_hr_dummies("SemWD", sem_wd, ridge=0.5)
        _add_hr_dummies("SemWE", sem_we, ridge=0.5)
        _add_hr_dummies("Open", op, ridge=1.0)
        _add_hr_dummies("Midterm", mid, ridge=1.0)
        _add_hr_dummies("Final", fin, ridge=1.0)
        _add_hr_dummies("FriWork", fri, ridge=1.0)
        _add_hr_dummies("SunOff", sun, ridge=1.0)
        _add_dense(clean_cal_scalars + suspect_cal_scalars, ridge=0.1)
    elif rhythm_spec == "B_CleanCal_Hour168":
        _add_hr_dummies("SemWD", sem_wd, ridge=0.5)
        _add_hr_dummies("SemWE", sem_we, ridge=0.5)
        _add_hr_dummies("Open", op, ridge=1.0)
        _add_hr_dummies("Midterm", mid, ridge=1.0)
        _add_hr_dummies("Final", fin, ridge=1.0)
        _add_hr_dummies("FriWork", fri, ridge=1.0)
        _add_hr_dummies("SunOff", sun, ridge=1.0)
        _add_dense(clean_cal_scalars, ridge=0.1)
    elif rhythm_spec == "B3a_Fourier_H2_4reg":
        B = _fourier_basis(hr, 2)
        _add_basis_interact("SemWD_F2", sem_wd, B)
        _add_basis_interact("SemWE_F2", sem_we, B)
        _add_basis_interact("Exam_F2", ex, B)
        _add_basis_interact("Fri_F2", fri, B)
        _add_dense(clean_cal_scalars + [("opening", op), ("is_sunday_off", sun)], ridge=0.1)
    elif rhythm_spec == "B3a_Fourier_H2_6reg":
        B = _fourier_basis(hr, 2)
        _add_basis_interact("SemWD_F2", sem_wd, B)
        _add_basis_interact("SemWE_F2", sem_we, B)
        _add_basis_interact("Open_F2", op, B)
        _add_basis_interact("Exam_F2", ex, B)
        _add_basis_interact("Fri_F2", fri, B)
        _add_basis_interact("Sun_F2", sun, B)
        _add_dense(clean_cal_scalars, ridge=0.1)
    elif rhythm_spec == "B3a_Fourier_H3_6reg":
        B = _fourier_basis(hr, 3)
        _add_basis_interact("SemWD_F3", sem_wd, B)
        _add_basis_interact("SemWE_F3", sem_we, B)
        _add_basis_interact("Open_F3", op, B)
        _add_basis_interact("Exam_F3", ex, B)
        _add_basis_interact("Fri_F3", fri, B)
        _add_basis_interact("Sun_F3", sun, B)
        _add_dense(clean_cal_scalars, ridge=0.1)
    elif rhythm_spec == "B3b_DayParts4_6reg":
        B = _daypart4_basis(hr)
        _add_basis_interact("SemWD_DP4", sem_wd, B)
        _add_basis_interact("SemWE_DP4", sem_we, B)
        _add_basis_interact("Open_DP4", op, B)
        _add_basis_interact("Exam_DP4", ex, B)
        _add_basis_interact("Fri_DP4", fri, B)
        _add_basis_interact("Sun_DP4", sun, B)
        _add_dense(clean_cal_scalars, ridge=0.1)
    elif rhythm_spec == "B3c_PureExAnteScalar":
        fri_pm = ((dow == 5) & (wd == 1) & (hr >= 15)).astype(np.float64)
        _add_dense(clean_cal_scalars + [
            ("sem_wd", sem_wd), ("sem_we", sem_we),
            ("opening", op), ("exam", ex),
            ("fri_pm", fri_pm), ("is_sunday_off", sun),
        ], ridge=0.1)
    elif rhythm_spec == "B3F1_SkippingCurve":
        B = _fourier_basis(hr, 2)
        _add_basis_interact("SemWD_F2", sem_wd, B)
        _add_basis_interact("SemWE_F2", sem_we, B)
        _add_basis_interact("Open_F2", op, B)
        _add_basis_interact("Exam_F2", ex, B)
        _add_basis_interact("Fri_F2", fri, B)
        _add_basis_interact("Sun_F2", sun, B)
        sp = df["sem_progress"].to_numpy(dtype=np.float64)
        _add_dense(clean_cal_scalars + [("sem_progress", sp), ("sem_progress_sq", sp ** 2)], ridge=0.1)
    elif rhythm_spec == "B3F2_Fourier_H1":
        B = _fourier_basis(hr, 1)
        _add_basis_interact("SemWD_F1", sem_wd, B)
        _add_basis_interact("SemWE_F1", sem_we, B)
        _add_basis_interact("Open_F1", op, B)
        _add_basis_interact("Exam_F1", ex, B)
        _add_basis_interact("Fri_F1", fri, B)
        _add_basis_interact("Sun_F1", sun, B)
        _add_dense(clean_cal_scalars, ridge=0.1)
    elif rhythm_spec == "B3F3_WithDowTueWedThu":
        B = _fourier_basis(hr, 2)
        _add_basis_interact("SemWD_F2", sem_wd, B)
        _add_basis_interact("SemWE_F2", sem_we, B)
        _add_basis_interact("Open_F2", op, B)
        _add_basis_interact("Exam_F2", ex, B)
        _add_basis_interact("Fri_F2", fri, B)
        _add_basis_interact("Sun_F2", sun, B)
        _add_dense(clean_cal_scalars + [
            ("dow_tue", ((dow == 2) & (wd == 1)).astype(np.float64)),
            ("dow_wed", ((dow == 3) & (wd == 1)).astype(np.float64)),
            ("dow_thu", ((dow == 4) & (wd == 1)).astype(np.float64)),
        ], ridge=0.1)
    else:
        raise ValueError(f"Unknown rhythm_spec: {rhythm_spec}")

    # --- Event Block (Block 6) ---
    st_map = stn_df.set_index("station_id")
    if event_spec == "B6a_NoEvents":
        pass
    elif event_spec == "B6F1_GlobalEvent":
        _add_dense([("event", df["event"].to_numpy(dtype=np.float64))], ridge=0.1)
    elif event_spec == "B6b_Localized2":
        om_v = df["station_id"].map(st_map["om_venue"]).to_numpy(dtype=np.float64)
        om_c = df["station_id"].map(st_map["om_campus"]).to_numpy(dtype=np.float64)
        _add_dense([
            ("ev_venue_x_om400", df["event_any_venue"].to_numpy(dtype=np.float64) * om_v),
            ("ev_campus_x_om400", df["event_any_campus"].to_numpy(dtype=np.float64) * om_c),
        ], ridge=0.5)
    elif event_spec == "B6_M16_Event8":
        kv300 = df["station_id"].map(st_map["kern_venue_300"]).to_numpy(dtype=np.float64)
        kv600 = df["station_id"].map(st_map["kern_venue_600"]).to_numpy(dtype=np.float64)
        kcamp = df["station_id"].map(st_map["kern_campus_450"]).to_numpy(dtype=np.float64)
        kmrt = df["station_id"].map(st_map["kern_mrt_350"]).to_numpy(dtype=np.float64)
        ev_v = df["event_any_venue"].to_numpy(dtype=np.float64)
        ev_c = df["event_any_campus"].to_numpy(dtype=np.float64)
        _add_dense([
            ("event_tier1", df["event_tier1"].to_numpy(dtype=np.float64)),
            ("event_campus", df["event_campus"].to_numpy(dtype=np.float64)),
            ("event_venue", df["event_venue"].to_numpy(dtype=np.float64)),
            ("event_both", df["event_both"].to_numpy(dtype=np.float64)),
            ("ev_venue_x_k300", ev_v * kv300),
            ("ev_venue_x_k600", ev_v * kv600),
            ("ev_campus_x_kcamp", ev_c * kcamp),
            ("ev_campus_x_kmrt", ev_c * kmrt),
        ], ridge=0.5)
    else:
        raise ValueError(f"Unknown event_spec: {event_spec}")

    return blocks, names, pens


def build_macro_shock_matrix(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """
    Core M=8 interpretable macro behavioral shocks for Low-Rank spatial factorization:
      1. SemWD Morning (07-11)
      2. SemWD Midday (12-16)
      3. SemWD Evening (17-23)
      4. SemWD Night (00-06)
      5. SemWE (Semester Weekend)
      6. Friday Workday
      7. Summer Break
      8. Rain intensity log1p(Precip)
    (Zero policy shock in station-level interactions to avoid 58-day winter confounding!)
    """
    hr = df["hour"].to_numpy(dtype=np.int32)
    wd = df["weekday"].to_numpy()
    sem_wd = ((df["semester_raw"].to_numpy() == 1) & (wd == 1)).astype(np.float64)
    sem_we = ((df["semester_raw"].to_numpy() == 1) & (wd == 0)).astype(np.float64)
    blk = be._diurnal_block(hr)

    cols = [
        ("m_sem_wd_am", sem_wd * (blk == 1)),
        ("m_sem_wd_mid", sem_wd * (blk == 2)),
        ("m_sem_wd_pm", sem_wd * (blk == 3)),
        ("m_sem_wd_nt", sem_wd * (blk == 0)),
        ("m_sem_we", sem_we),
        ("m_fri_work", df["is_friday_work"].to_numpy(dtype=np.float64)),
        ("m_summer", df["is_summer_break"].to_numpy(dtype=np.float64)),
        ("m_rain", df["log1p_Precip"].to_numpy(dtype=np.float64)),
    ]
    M_mat = np.column_stack([c[1] for c in cols])
    return M_mat, [c[0] for c in cols]


def build_policy_block(df: pd.DataFrame, stn_df: pd.DataFrame, policy_spec: str) -> list[tuple[str, np.ndarray]]:
    if policy_spec == "none":
        return []
    if policy_spec == "step":
        return [("is_free30_policy", df["is_free30_policy"].to_numpy(dtype=np.float64))]
    if policy_spec == "hetero_step":
        st_map = stn_df.set_index("station_id")
        u1 = df["station_id"].map(st_map["u_svd_1"]).to_numpy(dtype=np.float64)
        p = df["is_free30_policy"].to_numpy(dtype=np.float64)
        return [("is_free30_policy", p), ("is_free30_x_u1", p * u1)]
    if policy_spec.startswith("ramp_"):
        tau = float(policy_spec.replace("ramp_", ""))
        d_since = np.maximum(df["days_from_2024_01_01"].to_numpy(dtype=np.float64) - 58.0, 0.0)
        active = df["is_free30_policy"].to_numpy(dtype=np.float64)
        ramp = np.where(active > 0, 1.0 - np.exp(-d_since / tau), 0.0)
        return [(f"policy_ramp_{int(tau)}d", ramp)]
    if policy_spec == "linear_trend":
        t_yr = df["days_from_2024_01_01"].to_numpy(dtype=np.float64) / 365.0
        return [("linear_time_trend", t_yr)]
    raise ValueError(f"Unknown policy_spec: {policy_spec}")


# ---------------------------------------------------------------------------
# 5. Unified Custom Poisson-FE Fit & Predict Engine (Supports Low-Rank Bilinear!)
# ---------------------------------------------------------------------------

def _make_station_sparse_block(
    df: pd.DataFrame,
    stn_df: pd.DataFrame,
    station_order: list[str],
    vec: np.ndarray,
    cold_geo_W: dict[str, np.ndarray],
) -> sparse.csc_matrix:
    N = len(df)
    S_n = len(station_order)
    sid_to_i = {s: i for i, s in enumerate(station_order)}
    s_idx = df["station_id"].map(sid_to_i).fillna(-1).to_numpy(dtype=np.int32)
    rows_all = np.arange(N, dtype=np.int32)
    nz_known = (vec != 0.0) & (s_idx >= 0)
    if not cold_geo_W:
        return sparse.csc_matrix(
            (vec[nz_known], (rows_all[nz_known], s_idx[nz_known])), shape=(N, S_n), dtype=np.float64
        )
    r_parts = [rows_all[nz_known]]
    c_parts = [s_idx[nz_known]]
    v_parts = [vec[nz_known]]
    cold_mask = s_idx < 0
    nz_cold = np.flatnonzero((vec != 0.0) & cold_mask)
    sid_vals = df["station_id"].to_numpy()
    for ri in nz_cold:
        w_row = cold_geo_W[sid_vals[ri]]
        keep = w_row > 1e-4
        cols_k = np.flatnonzero(keep).astype(np.int32)
        r_parts.append(np.full(len(cols_k), ri, dtype=np.int32))
        c_parts.append(cols_k)
        v_parts.append(vec[ri] * (w_row[keep] / w_row[keep].sum()))
    return sparse.csc_matrix(
        (np.concatenate(v_parts), (np.concatenate(r_parts), np.concatenate(c_parts))),
        shape=(N, S_n),
        dtype=np.float64,
    )


def _assemble_custom_design(
    df: pd.DataFrame,
    stn_df: pd.DataFrame,
    station_order: list[str],
    rain_spec: str,
    temp_spec: str,
    rhythm_spec: str,
    event_spec: str,
    spatial_spec: str,
    policy_spec: str,
    lam_ridge: float = 120.0,
    V_fixed: np.ndarray | None = None,
    L_geo: np.ndarray | None = None,
    L_func: np.ndarray | None = None,
    lam_lap: float = 0.0,
) -> tuple[sparse.csc_matrix, list[str], np.ndarray | None]:
    blocks, names, pens = build_rhythm_event_block(df, stn_df, rhythm_spec, event_spec)

    wx_cols, wx_ridge = build_weather_block(df, rain_spec, temp_spec)
    pol_cols = build_policy_block(df, stn_df, policy_spec)
    dense_all = wx_cols + pol_cols
    if dense_all:
        blocks.append(sparse.csc_matrix(np.column_stack([c[1].astype(np.float64) for c in dense_all])))
        names.extend([c[0] for c in dense_all])
        pens.append(np.eye(len(dense_all)) * wx_ridge)

    # Spatial heterogeneity block
    st_map = stn_df.set_index("station_id")
    S_n = len(station_order)
    sid_to_i = {s: i for i, s in enumerate(station_order)}
    s_idx = df["station_id"].map(sid_to_i).fillna(-1).to_numpy(dtype=np.int32)
    cold_geo_W: dict[str, np.ndarray] = {}
    if np.any(s_idx < 0):
        cold_sids = sorted(df.loc[s_idx < 0, "station_id"].unique().tolist())
        W_c = be._cold_start_geo_weights(stn_df, cold_sids, station_order, length_scale_m=320.0)
        cold_geo_W = {cs: W_c[i] for i, cs in enumerate(cold_sids)}

    M_mat, M_names = build_macro_shock_matrix(df)

    if spatial_spec == "none":
        pass
    elif spatial_spec == "B4F2_Vol":
        u = df["station_id"].map(st_map["u_log_vol"]).to_numpy(dtype=np.float64)
        mat = M_mat * u[:, None]
        blocks.append(sparse.csc_matrix(mat))
        names.extend([f"vol_x_{mn}" for mn in M_names])
        pens.append(np.eye(M_mat.shape[1]) * 1.0)
    elif spatial_spec == "B4c_OpenMap":
        om_cols = ["om_campus", "om_mrt", "om_dorm"]
        mat_list, n_list = [], []
        for oc in om_cols:
            u = df["station_id"].map(st_map[oc]).to_numpy(dtype=np.float64)
            mat_list.append(M_mat * u[:, None])
            n_list.extend([f"{oc}_x_{mn}" for mn in M_names])
        mat = np.hstack(mat_list)
        blocks.append(sparse.csc_matrix(mat))
        names.extend(n_list)
        pens.append(np.eye(mat.shape[1]) * 1.0)
    elif spatial_spec.startswith("B4a_UnsupSVD_r"):
        r = int(spatial_spec.split("_r")[1].split("_")[0])
        u_cols = [f"u_svd_{k}" for k in range(1, r + 1)]
        if spatial_spec.endswith("_plus"):
            u_cols += ["u_wd_we", "u_tidal"]
        mat_list, n_list = [], []
        for uc in u_cols:
            u = df["station_id"].map(st_map[uc]).to_numpy(dtype=np.float64)
            mat_list.append(M_mat * u[:, None])
            n_list.extend([f"{uc}_x_{mn}" for mn in M_names])
        mat = np.hstack(mat_list)
        blocks.append(sparse.csc_matrix(mat))
        names.extend(n_list)
        pens.append(np.eye(mat.shape[1]) * 1.0)
    elif spatial_spec == "B4b_Vfixed":
        # Low-rank factorized station loadings U given fixed shock loadings V (M x r)
        assert V_fixed is not None
        r = V_fixed.shape[1]
        comp_shocks = M_mat @ V_fixed  # (N, r)
        for k in range(r):
            sp_blk = _make_station_sparse_block(df, stn_df, station_order, comp_shocks[:, k], cold_geo_W)
            blocks.append(sp_blk)
            names.extend([f"lr_u{k+1}_{sid}" for sid in station_order])
            pens.append(np.eye(S_n) * lam_ridge)
    elif spatial_spec in {"B4d_Sparse2Blk", "B4d_Sparse3Blk", "B4d_Sparse4Blk", "B4_Full8Blk_Ridge", "B4_Full8Blk_DualGraph"}:
        hr = df["hour"].to_numpy(dtype=np.int32)
        wd = df["weekday"].to_numpy()
        sem_wd = ((df["semester_raw"].to_numpy() == 1) & (wd == 1)).astype(np.float64)
        sem_we = ((df["semester_raw"].to_numpy() == 1) & (wd == 0)).astype(np.float64)
        blk = be._diurnal_block(hr)
        if spatial_spec == "B4d_Sparse2Blk":
            specs = [
                ("st_sem_wd", sem_wd, 1.0, "func"),
                ("st_rain", df["log1p_Precip"].to_numpy(dtype=np.float64), 1.5, "geo"),
            ]
        elif spatial_spec == "B4d_Sparse3Blk":
            specs = [
                ("st_sem_wd_am", sem_wd * (blk == 1), 1.0, "func"),
                ("st_sem_wd_pm", sem_wd * (blk == 3), 1.0, "func"),
                ("st_sem_other", sem_wd * ((blk == 2) | (blk == 0)) + sem_we, 1.0, "func"),
            ]
        elif spatial_spec == "B4d_Sparse4Blk":
            specs = [
                ("st_sem_wd_am", sem_wd * (blk == 1), 1.0, "func"),
                ("st_sem_wd_mid", sem_wd * (blk == 2), 1.0, "func"),
                ("st_sem_wd_pm", sem_wd * (blk == 3), 1.0, "func"),
                ("st_rain", df["log1p_Precip"].to_numpy(dtype=np.float64), 1.5, "geo"),
            ]
        else:
            specs = [
                ("st_sem_wd_am", sem_wd * (blk == 1), 1.0, "func"),
                ("st_sem_wd_mid", sem_wd * (blk == 2), 1.0, "func"),
                ("st_sem_wd_pm", sem_wd * (blk == 3), 1.0, "func"),
                ("st_sem_wd_nt", sem_wd * (blk == 0), 1.5, "func"),
                ("st_sem_we", sem_we, 1.2, "func"),
                ("st_fri_work", df["is_friday_work"].to_numpy(dtype=np.float64), 1.5, "func"),
                ("st_summer", df["is_summer_break"].to_numpy(dtype=np.float64), 1.5, "func"),
                ("st_rain", df["log1p_Precip"].to_numpy(dtype=np.float64), 1.5, "geo"),
            ]
        for sname, vec, mult, gtype in specs:
            sp_blk = _make_station_sparse_block(df, stn_df, station_order, vec, cold_geo_W)
            blocks.append(sp_blk)
            names.extend([f"{sname}_{sid}" for sid in station_order])
            P_blk = (lam_ridge * mult) * np.eye(S_n)
            if spatial_spec == "B4_Full8Blk_DualGraph" and lam_lap > 0.0:
                if gtype == "geo" and L_geo is not None:
                    P_blk = P_blk + (lam_lap * mult) * L_geo
                elif gtype == "func" and L_func is not None:
                    P_blk = P_blk + (lam_lap * mult) * L_func
            pens.append(P_blk)
    else:
        raise ValueError(f"Unknown spatial_spec: {spatial_spec}")

    X_sp = sparse.hstack(blocks, format="csc")
    P_full = sparse.block_diag(pens, format="csc").toarray() if pens else None
    return X_sp, names, P_full


def fit_custom_poisson_fe(
    train_df: pd.DataFrame,
    eval_dfs: dict[str, pd.DataFrame],
    stn_df: pd.DataFrame,
    y_col: str,
    exp_col: str,
    model_name: str,
    side: str,
    rain_spec: str,
    temp_spec: str,
    rhythm_spec: str,
    event_spec: str,
    spatial_spec: str,
    policy_spec: str,
    recency_halflife_days: float | None = None,
    lam_ridge: float = 120.0,
    lam_lap: float = 0.0,
    zero_fe_floor: float = 0.0,
    return_preds: bool = False,
    V_fixed_override: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Fit custom modular Poisson-FE QMLE (with optional Low-Rank Bilinear UV^T solver).
    Supports evaluating on multiple held-out DataFrames in one pass without refitting.
    """
    t0 = time.perf_counter()
    tr = train_df.copy()
    station_order = sorted(tr["station_id"].unique().tolist())
    S_n = len(station_order)

    _, L_geo = be.build_spatial_laplacian(stn_df, station_order, length_scale_m=320.0)
    L_func = None
    if spatial_spec == "B4_Full8Blk_DualGraph":
        # Build train-only functional laplacian from u_svd_1..3, u_tidal, u_wd_we
        fcols = ["u_svd_1", "u_svd_2", "u_svd_3", "u_tidal", "u_wd_we"]
        sub = stn_df.set_index("station_id").loc[station_order, fcols].to_numpy(dtype=np.float64)
        sq_d = np.sum((sub[:, None, :] - sub[None, :, :]) ** 2, axis=-1)
        W_f = np.exp(-0.5 * sq_d / (1.5 ** 2))
        np.fill_diagonal(W_f, 0.0)
        W_f = W_f / max(float(W_f.sum(axis=1).mean()), 1e-6)
        L_func = np.diag(W_f.sum(axis=1)) - W_f

    tr["fe_key"] = be._make_fe_key(tr, "station_hour_wd")
    fe_sum_y = tr.groupby("fe_key")[y_col].transform("sum")
    zero_mask = fe_sum_y == 0
    zero_fe_keys = set(tr.loc[zero_mask, "fe_key"].unique())

    est = tr[~zero_mask].reset_index(drop=True)
    fe_cats, g_idx = np.unique(est["fe_key"].to_numpy(), return_inverse=True)
    G = len(fe_cats)
    N = len(est)
    y = est[y_col].to_numpy(dtype=np.float64)
    exp_min = est[exp_col].to_numpy(dtype=np.float64)
    offset = np.log(exp_min)
    Z = sparse.csc_matrix((np.ones(N, dtype=np.float64), (np.arange(N), g_idx)), shape=(N, G))

    if recency_halflife_days is not None and recency_halflife_days > 0:
        d_max = float(est["days_from_2024_01_01"].max())
        age = d_max - est["days_from_2024_01_01"].to_numpy(dtype=np.float64)
        obs_w = np.exp(-np.log(2.0) * age / recency_halflife_days)
        obs_w = obs_w * (len(obs_w) / np.sum(obs_w))
    else:
        obs_w = None

    # Special case: Supervised Low-Rank Bilinear Factorization (B4b_LowRank_r{1,2,3,4})
    V_learned: np.ndarray | None = None
    extra_K = 0
    effective_spatial_spec = spatial_spec
    if spatial_spec.startswith("B4b_LowRank_r") and V_fixed_override is not None:
        rank = V_fixed_override.shape[1]
        V_learned = V_fixed_override
        effective_spatial_spec = "B4b_Vfixed"
        extra_K = rank * (8 - rank)
    elif spatial_spec.startswith("B4b_LowRank_r"):
        rank = int(spatial_spec.replace("B4b_LowRank_r", ""))
        # Step 1: Fit 8-block Ridge on TRAIN ONLY to initialize exact SVD of station-response matrix B (S x M)
        X_init, names_init, P_init = _assemble_custom_design(
            est, stn_df, station_order, rain_spec, temp_spec, rhythm_spec, event_spec,
            "B4_Full8Blk_Ridge", policy_spec, lam_ridge=lam_ridge,
        )
        th_init, psi_init, _, _, _ = be.fit_penalized_glm_fe_core(
            y, X_init, offset, g_idx, G, 0.0, Z=Z, P_theta=P_init, obs_w=obs_w, max_iter=20, tol=1e-5
        )
        M_dim = 8
        B_mat = th_init[-M_dim * S_n:].reshape(M_dim, S_n).T  # (S_n, M_dim)
        U_svd, S_svd, Vt_svd = np.linalg.svd(B_mat, full_matrices=False)
        V_cur = Vt_svd[:rank, :].T  # (M_dim, rank), orthonormal columns

        # Step 2: 2 Alternating Exact Poisson-FE Refinements (U given V -> V given U -> final U given V)
        M_est, _ = build_macro_shock_matrix(est)
        sid_to_i = {s: i for i, s in enumerate(station_order)}
        s_idx_est = est["station_id"].map(sid_to_i).to_numpy(dtype=np.int32)

        for alt_it in range(1):
            # 2a. Update U given V_cur
            X_u, names_u, P_u = _assemble_custom_design(
                est, stn_df, station_order, rain_spec, temp_spec, rhythm_spec, event_spec,
                "B4b_Vfixed", policy_spec, lam_ridge=lam_ridge, V_fixed=V_cur,
            )
            th_u, psi_u, _, _, _ = be.fit_penalized_glm_fe_core(
                y, X_u, offset, g_idx, G, 0.0, Z=Z, P_theta=P_u, obs_w=obs_w,
                psi_init=psi_init, max_iter=16, tol=1e-5,
            )
            U_cur = th_u[-rank * S_n:].reshape(rank, S_n).T  # (S_n, rank)
            # Orthonormalize U_cur via QR for numerical conditioning
            Q_u, _ = np.linalg.qr(U_cur)
            # 2b. Update V given Q_u
            X_base, names_base, P_base = _assemble_custom_design(
                est, stn_df, station_order, rain_spec, temp_spec, rhythm_spec, event_spec,
                "none", policy_spec, lam_ridge=lam_ridge,
            )
            u_obs = Q_u[s_idx_est, :]  # (N, rank)
            uv_cols = np.hstack([M_est * u_obs[:, k:k+1] for k in range(rank)])  # (N, rank*M)
            X_v = sparse.hstack([X_base, sparse.csc_matrix(uv_cols)], format="csc")
            P_v = sparse.block_diag([P_base, np.eye(rank * M_dim) * 1.0], format="csc").toarray()
            th_v, psi_init, _, _, _ = be.fit_penalized_glm_fe_core(
                y, X_v, offset, g_idx, G, 0.0, Z=Z, P_theta=P_v, obs_w=obs_w,
                psi_init=psi_u, max_iter=16, tol=1e-5,
            )
            V_raw = th_v[-rank * M_dim:].reshape(rank, M_dim).T  # (M_dim, rank)
            V_cur, _ = np.linalg.qr(V_raw)

        V_learned = V_cur
        effective_spatial_spec = "B4b_Vfixed"
        # True free degrees of freedom of rank-r S x M matrix is r*(S + M - r);
        # X_u already counts r*S, so add r*(M - r) free parameters of V!
        extra_K = rank * (M_dim - rank)

    X_sp, feat_names, P_theta = _assemble_custom_design(
        est, stn_df, station_order, rain_spec, temp_spec, rhythm_spec, event_spec,
        effective_spatial_spec, policy_spec, lam_ridge=lam_ridge, V_fixed=V_learned,
        L_geo=L_geo, L_func=L_func, lam_lap=lam_lap,
    )
    K_design = X_sp.shape[1]
    K_total = K_design + extra_K
    theta_hat, psi_hat, _, ll_train, n_iter = be.fit_penalized_glm_fe_core(
        y, X_sp, offset, g_idx, G, 0.0, Z=Z, P_theta=P_theta, obs_w=obs_w, max_iter=35, tol=1e-7
    )

    psi_map = dict(zip(fe_cats, psi_hat))
    global_fallback = math.log(max(tr[y_col].sum(), 1e-6) / max(tr[exp_col].sum(), 1e-6))

    hw_mat = np.full((S_n, 48), global_fallback, dtype=np.float64)
    for si, sid in enumerate(station_order):
        for h in range(24):
            hs = f"{h:02d}"
            for wv in (0, 1):
                pk = f"{sid}_{hs}_{wv}"
                if pk in psi_map:
                    hw_mat[si, h + 24 * wv] = psi_map[pk]
                elif pk in zero_fe_keys:
                    hw_mat[si, h + 24 * wv] = math.log(max(zero_fe_floor, 1e-6)) if zero_fe_floor > 0 else -12.0

    train_sid_set = set(station_order)

    def predict_df(d_in: pd.DataFrame) -> np.ndarray:
        fks = be._make_fe_key(d_in, "station_hour_wd")
        X_te, _, _ = _assemble_custom_design(
            d_in, stn_df, station_order, rain_spec, temp_spec, rhythm_spec, event_spec,
            effective_spatial_spec, policy_spec, lam_ridge=lam_ridge, V_fixed=V_learned,
            L_geo=L_geo, L_func=L_func, lam_lap=lam_lap,
        )
        lin = np.asarray(X_te @ theta_hat, dtype=np.float64).ravel() if K_design > 0 else np.zeros(len(d_in))
        is_zero = fks.isin(zero_fe_keys).to_numpy()
        psi_v = fks.map(psi_map).to_numpy(dtype=np.float64, copy=True)
        miss = np.isnan(psi_v) & (~is_zero)
        if np.any(miss):
            miss_idx = np.flatnonzero(miss)
            miss_sids = d_in["station_id"].iloc[miss_idx]
            cold_sids = sorted([s for s in miss_sids.unique().tolist() if s not in train_sid_set])
            if cold_sids:
                W_c = be._cold_start_geo_weights(stn_df, cold_sids, station_order, length_scale_m=320.0)
                cold_hw = W_c @ hw_mat
                c_map = {cs: cold_hw[i] for i, cs in enumerate(cold_sids)}
                hrs_m = d_in["hour"].iloc[miss_idx].to_numpy(dtype=np.int32)
                wds_m = d_in["weekday"].iloc[miss_idx].to_numpy(dtype=np.int32)
                for k_pos, ri in enumerate(miss_idx):
                    sid_r = d_in["station_id"].iat[ri]
                    psi_v[ri] = c_map[sid_r][hrs_m[k_pos] + 24 * wds_m[k_pos]] if sid_r in c_map else global_fallback
            else:
                psi_v[miss] = global_fallback

        if zero_fe_floor > 0.0:
            out = np.where(is_zero, zero_fe_floor, np.exp(np.clip(psi_v + lin, -20.0, 8.0)))
        else:
            out = np.where(is_zero, 0.0, np.exp(np.clip(psi_v + lin, -20.0, 8.0)))
        return out

    pred_tr = predict_df(train_df)
    metrics = {"TRAIN": evaluate_full(train_df, y_col, exp_col, pred_tr, model_name, side, "TRAIN", K_total, G)}
    preds_out: dict[str, np.ndarray] = {}
    if return_preds:
        preds_out["TRAIN"] = pred_tr

    for split_key, d_ev in eval_dfs.items():
        p_raw = predict_df(d_ev)
        metrics[f"{split_key}_RAW"] = evaluate_full(d_ev, y_col, exp_col, p_raw, model_name, side, f"{split_key}_RAW", K_total, G)
        p_c14 = be.apply_causal_trailing_level_calibration(d_ev, p_raw, y_col, exp_col, window_days=14, prior_days=3.0)
        metrics[f"{split_key}_C14"] = evaluate_full(d_ev, y_col, exp_col, p_c14, model_name, side, f"{split_key}_C14", K_total, G)
        p_pg85 = apply_causal_poisson_gamma_filter(d_ev, p_raw, y_col, exp_col, rho=0.85, prior_days=3.0)
        metrics[f"{split_key}_PG85"] = evaluate_full(d_ev, y_col, exp_col, p_pg85, model_name, side, f"{split_key}_PG85", K_total, G)
        if return_preds:
            preds_out[f"{split_key}_RAW"] = p_raw
            preds_out[f"{split_key}_C14"] = p_c14
            preds_out[f"{split_key}_PG85"] = p_pg85

    return {
        "model_name": model_name,
        "side": side,
        "K": K_total,
        "G": G,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "metrics": metrics,
        "feat_names": feat_names,
        "theta_hat": theta_hat,
        "V_learned": V_learned,
        "preds": preds_out,
        "predict_fn_state": {
            "station_order": station_order,
            "psi_map": psi_map,
            "zero_fe_keys": zero_fe_keys,
            "hw_mat": hw_mat,
            "global_fallback": global_fallback,
            "theta_hat": theta_hat,
            "V_learned": V_learned,
            "effective_spatial_spec": effective_spatial_spec,
        } if return_preds else None,
    }


def predict_from_state(
    state: dict[str, Any],
    d_in: pd.DataFrame,
    stn_df: pd.DataFrame,
    rain_spec: str,
    temp_spec: str,
    rhythm_spec: str,
    event_spec: str,
    policy_spec: str,
    lam_ridge: float = 120.0,
    zero_fe_floor: float = 0.0,
) -> np.ndarray:
    station_order = state["station_order"]
    psi_map = state["psi_map"]
    zero_fe_keys = state["zero_fe_keys"]
    hw_mat = state["hw_mat"]
    global_fallback = state["global_fallback"]
    theta_hat = state["theta_hat"]
    V_learned = state["V_learned"]
    eff_sp = state["effective_spatial_spec"]
    train_sid_set = set(station_order)

    fks = be._make_fe_key(d_in, "station_hour_wd")
    X_te, _, _ = _assemble_custom_design(
        d_in, stn_df, station_order, rain_spec, temp_spec, rhythm_spec, event_spec,
        eff_sp, policy_spec, lam_ridge=lam_ridge, V_fixed=V_learned,
    )
    lin = np.asarray(X_te @ theta_hat, dtype=np.float64).ravel() if len(theta_hat) > 0 else np.zeros(len(d_in))
    is_zero = fks.isin(zero_fe_keys).to_numpy()
    psi_v = fks.map(psi_map).to_numpy(dtype=np.float64, copy=True)
    miss = np.isnan(psi_v) & (~is_zero)
    if np.any(miss):
        miss_idx = np.flatnonzero(miss)
        miss_sids = d_in["station_id"].iloc[miss_idx]
        cold_sids = sorted([s for s in miss_sids.unique().tolist() if s not in train_sid_set])
        if cold_sids:
            W_c = be._cold_start_geo_weights(stn_df, cold_sids, station_order, length_scale_m=320.0)
            cold_hw = W_c @ hw_mat
            c_map = {cs: cold_hw[i] for i, cs in enumerate(cold_sids)}
            hrs_m = d_in["hour"].iloc[miss_idx].to_numpy(dtype=np.int32)
            wds_m = d_in["weekday"].iloc[miss_idx].to_numpy(dtype=np.int32)
            for k_pos, ri in enumerate(miss_idx):
                sid_r = d_in["station_id"].iat[ri]
                psi_v[ri] = c_map[sid_r][hrs_m[k_pos] + 24 * wds_m[k_pos]] if sid_r in c_map else global_fallback
        else:
            psi_v[miss] = global_fallback
    if zero_fe_floor > 0.0:
        return np.where(is_zero, zero_fe_floor, np.exp(np.clip(psi_v + lin, -20.0, 8.0)))
    return np.where(is_zero, 0.0, np.exp(np.clip(psi_v + lin, -20.0, 8.0)))


# ---------------------------------------------------------------------------
# 6. Parallel Worker Wrapper for Battles A, B, C
# ---------------------------------------------------------------------------

_GLOBAL_DATA: dict[str, Any] = {}


def _init_worker(panel_path_str: str, stn_path_str: str) -> None:
    panel = pd.read_parquet(panel_path_str)
    panel = augment_causal_weather(panel)
    stn_raw = pd.read_csv(stn_path_str, dtype={"station_id": str})
    p24 = panel[panel["year"] == 2024]
    p24_cvtr = panel[panel["date"] <= "2024-09-30"]
    _GLOBAL_DATA["panel"] = panel
    _GLOBAL_DATA["stn_2024"] = build_train_only_station_svd(p24, stn_raw, semester_only=False)
    _GLOBAL_DATA["stn_2024_sem"] = build_train_only_station_svd(p24, stn_raw, semester_only=True)
    _GLOBAL_DATA["stn_cvtr"] = build_train_only_station_svd(p24_cvtr, stn_raw, semester_only=False)
    _GLOBAL_DATA["stn_cvtr_sem"] = build_train_only_station_svd(p24_cvtr, stn_raw, semester_only=True)


def _run_spec_job(job: dict[str, Any]) -> dict[str, Any]:
    panel = _GLOBAL_DATA["panel"]
    side = job["side"]
    y_col = "y_rent" if side == "Rent Y+" else "y_ret"
    exp_col = "exp_rent_eff" if side == "Rent Y+" else "exp_ret_eff"
    v_col = "valid_rent" if side == "Rent Y+" else "valid_ret"
    sem_svd = job.get("semester_only_svd", False)

    # 1. Strict 2024-only Temporal CV (<= 2024-09-30 -> Q4 2024)
    cv_tr = panel[(panel["date"] <= "2024-09-30") & panel[v_col]].reset_index(drop=True)
    cv_sids = set(cv_tr["station_id"].unique())
    cv_val = panel[
        (panel["date"] >= "2024-10-01") & (panel["date"] <= "2024-12-31")
        & panel[v_col] & panel["station_id"].isin(cv_sids)
    ].reset_index(drop=True)

    stn_cv = _GLOBAL_DATA["stn_cvtr_sem" if sem_svd else "stn_cvtr"]
    res_cv = fit_custom_poisson_fe(
        cv_tr, {"CV24Q4": cv_val}, stn_cv, y_col, exp_col,
        model_name=job["name"], side=side,
        rain_spec=job["rain"], temp_spec=job["temp"],
        rhythm_spec=job["rhythm"], event_spec=job["event"],
        spatial_spec=job["spatial"], policy_spec=job["policy"],
        recency_halflife_days=job.get("recency_hl", None),
        lam_ridge=job.get("lam_ridge", 120.0),
        lam_lap=job.get("lam_lap", 0.0),
        zero_fe_floor=job.get("zero_fe_floor", 0.0),
    )

    # 2. Full 2024 Train -> 2025 Held-Out OOS (Common 118 + Cold-Start 2)
    tr24 = panel[(panel["year"] == 2024) & panel[v_col]].reset_index(drop=True)
    if job.get("train_start_date"):
        tr24 = tr24[tr24["date"] >= job["train_start_date"]].reset_index(drop=True)
    common_sids = set(tr24["station_id"].unique())
    te25_common = panel[(panel["year"] == 2025) & panel[v_col] & panel["station_id"].isin(common_sids)].reset_index(drop=True)
    te25_cold = panel[(panel["year"] == 2025) & panel[v_col] & (~panel["station_id"].isin(common_sids))].reset_index(drop=True)

    stn_24 = _GLOBAL_DATA["stn_2024_sem" if sem_svd else "stn_2024"]
    res_25 = fit_custom_poisson_fe(
        tr24, {"TEST25_COMMON": te25_common, "TEST25_COLD": te25_cold}, stn_24, y_col, exp_col,
        model_name=job["name"], side=side,
        rain_spec=job["rain"], temp_spec=job["temp"],
        rhythm_spec=job["rhythm"], event_spec=job["event"],
        spatial_spec=job["spatial"], policy_spec=job["policy"],
        recency_halflife_days=job.get("recency_hl", None),
        lam_ridge=job.get("lam_ridge", 120.0),
        lam_lap=job.get("lam_lap", 0.0),
        zero_fe_floor=job.get("zero_fe_floor", 0.0),
    )

    m_cv = res_cv["metrics"]["CV24Q4_RAW"]
    m_cv_c14 = res_cv["metrics"]["CV24Q4_C14"]
    m_tr = res_25["metrics"]["TRAIN"]
    m_raw = res_25["metrics"]["TEST25_COMMON_RAW"]
    m_c14 = res_25["metrics"]["TEST25_COMMON_C14"]
    m_pg = res_25["metrics"]["TEST25_COMMON_PG85"]
    m_cold = res_25["metrics"]["TEST25_COLD_RAW"]

    return {
        "battle": job["battle"],
        "sub_battle": job["sub_battle"],
        "side": side,
        "model": job["name"],
        "K": res_25["K"],
        "G": res_25["G"],
        "CV24Q4_C14_wRMSE": m_cv_c14["wRMSE_rate"],
        "CV24Q4_ShapeAligned_wRMSE": m_cv["wRMSE_shape_aligned"],
        "CV24Q4_wRMSE": m_cv["wRMSE_rate"],
        "CV24Q4_PoisDev": m_cv["Pois_Dev"],
        "CV24Q4_Bias": m_cv["Bias_pct"],
        "TR24_wRMSE": m_tr["wRMSE_rate"],
        "TR24_MSE_cnt": m_tr["MSE_count"],
        "TR24_MAE_cnt": m_tr["MAE_count"],
        "TE25_RAW_wRMSE": m_raw["wRMSE_rate"],
        "TE25_RAW_wMAE": m_raw["wMAE_rate"],
        "TE25_RAW_wR2": m_raw["wR2_rate"],
        "TE25_RAW_MSE_cnt": m_raw["MSE_count"],
        "TE25_RAW_MAE_cnt": m_raw["MAE_count"],
        "TE25_RAW_PoisDev": m_raw["Pois_Dev"],
        "TE25_RAW_Bias": m_raw["Bias_pct"],
        "TE25_RAW_Peak_wRMSE": m_raw["Peak_wRMSE"],
        "TE25_RAW_Rain_wRMSE": m_raw["Rain_wRMSE"],
        "TE25_RAW_Event_wRMSE": m_raw["Event_wRMSE"],
        "TE25_RAW_Exam_wRMSE": m_raw["Exam_wRMSE"],
        "TE25_C14_wRMSE": m_c14["wRMSE_rate"],
        "TE25_C14_MSE_cnt": m_c14["MSE_count"],
        "TE25_C14_MAE_cnt": m_c14["MAE_count"],
        "TE25_PG85_wRMSE": m_pg["wRMSE_rate"],
        "TE25_COLD_RAW_wRMSE": m_cold["wRMSE_rate"],
        "elapsed_sec": res_25["elapsed_sec"],
        "notes": job.get("notes", ""),
    }


def _execute_jobs_parallel(jobs: list[dict[str, Any]], max_workers: int = 6) -> pd.DataFrame:
    panel_p = str(TEST_DIR / "derived_data" / "panel_minute_floored_2024_2025.parquet")
    stn_p = str(TEST_DIR / "derived_data" / "station_continuous_features.csv")
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=max_workers, initializer=_init_worker, initargs=(panel_p, stn_p)) as ex:
        futs = [ex.submit(_run_spec_job, j) for j in jobs]
        for fut in as_completed(futs):
            rows.append(fut.result())
    df = pd.DataFrame(rows)
    return df.sort_values(["battle", "sub_battle", "side", "CV24Q4_C14_wRMSE"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 7. Battle Runners (A, B, C, D, E)
# ---------------------------------------------------------------------------

def run_battle_A(max_workers: int = 6) -> tuple[pd.DataFrame, dict[str, str]]:
    print("\n=== BATTLE A: Weather Discomfort & Rain Hysteresis Unification ===")
    # Neutral clean backbone for Weather battle
    base_rhythm = "B3a_Fourier_H2_6reg"
    base_event = "B6b_Localized2"
    base_spatial = "none"
    base_policy = "step"

    rain_specs = [
        ("R_M16_7term", "M16 7-term rain stack (incl. wrong-sign morning_rain_causal)"),
        ("R_B1a_tau2_k05_K2", "Exp decay tau=2h, k=0.5, K=2"),
        ("R_B1a_tau4_k05_K2", "Exp decay tau=4h, k=0.5, K=2"),
        ("R_B1a_tau8_k05_K2", "Exp decay tau=8h, k=0.5, K=2"),
        ("R_B1a_tau4_k10_K2", "Exp decay tau=4h, k=1.0, K=2"),
        ("R_B1a_tau2_k10_K3", "Exp decay tau=2h, k=1.0 + is_rain, K=3"),
        ("R_B1a_tau4_k10_K3", "Exp decay tau=4h, k=1.0 + is_rain, K=3"),
        ("R_B1a_tau8_k10_K3", "Exp decay tau=8h, k=1.0 + is_rain, K=3"),
        ("R_B1b_tau4_k2", "Saturating Michaelis/Exp penalty tau=4h, k=2, K=2"),
        ("R_B1c_RawMin_K3", "Raw data minimalist: is_rain + log1p(R) + log1p(D24R), K=3"),
        ("R_B1F1_Linear_K1", "[Fail-Hyp] Pure linear rain R_t, K=1"),
        ("R_B1F2_Binary_K1", "[Fail-Hyp] Pure wet/dry binary 1(R>0), K=1"),
        ("R_B1F3_MornLockin", "[Fail-Hyp] Exp decay K=3 + Morning-commute lock-in, K=4"),
    ]
    temp_specs = [
        ("T_M16_BSG_Humd_K4", "M16 BSG cold/hot + HUMD + Temp*HUMD, K=4"),
        ("T_BSG_Humd_K3", "BSG cold/hot + HUMD (no interaction), K=3"),
        ("T_M02_Linear_K2", "Linear Temp + HUMD, K=2"),
        ("T_B2a_DI22_p1", "Thom DI asymmetric linear bowl DI*=22, K=2"),
        ("T_B2a_DI23_p1", "Thom DI asymmetric linear bowl DI*=23, K=2"),
        ("T_B2a_DI22_p2", "Thom DI asymmetric quadratic bowl DI*=22, K=2"),
        ("T_B2a_DI22_p1_H", "Thom DI asymmetric linear DI*=22 + HUMD, K=3"),
        ("T_B2b_Hinge_Muggy_K3", "Temp hinge 18/28 + Muggy (H-0.70)+, K=3"),
        ("T_B2b_Hinge_Humd_K3", "Temp hinge 18/28 + linear HUMD, K=3"),
        ("T_B2c_SymBSG_Humd_K2", "Symmetric Super-Gaussian + HUMD, K=2"),
        ("T_B2F1_SymQuad_K1", "[Fail-Hyp] Symmetric quadratic (T-24)^2, K=1"),
        ("T_B2F2_MiddaySun", "[Fail-Hyp] Hinge+HUMD + Midday solar heat 10-16h, K=4"),
        ("T_B2F3_ColdFront24h", "[Fail-Hyp] Hinge+HUMD + 24h cold-front drop, K=4"),
    ]

    jobs = []
    for side in ("Rent Y+", "Return Y-"):
        for r_sp, note in rain_specs:
            jobs.append({
                "battle": "Battle_A", "sub_battle": "A1_Rain", "side": side, "name": r_sp,
                "rain": r_sp, "temp": "T_BSG_Humd_K3", "rhythm": base_rhythm,
                "event": base_event, "spatial": base_spatial, "policy": base_policy, "notes": note,
            })
        for t_sp, note in temp_specs:
            jobs.append({
                "battle": "Battle_A", "sub_battle": "A2_TempDiscomfort", "side": side, "name": t_sp,
                "rain": "R_B1a_tau4_k10_K3", "temp": t_sp, "rhythm": base_rhythm,
                "event": base_event, "spatial": base_spatial, "policy": base_policy, "notes": note,
            })

    df_a = _execute_jobs_parallel(jobs, max_workers=max_workers)
    df_a.to_csv(ARTIFACTS_DIR / "battle_A_weather.csv", index=False)

    # Select parsimonious winners strictly by causal level-aligned 2024 Q4 CV (immune to Q4 macro drift!)
    def _pick_cv_winner(sub_df: pd.DataFrame, exclude_prefix: str = "R_M16") -> str:
        piv = sub_df.pivot(index="model", columns="side", values="CV24Q4_C14_wRMSE")
        norm = piv / piv.min(axis=0)
        score = norm.mean(axis=1)
        cand = [m for m in score.index if not m.startswith(exclude_prefix)]
        return str(score.loc[cand].idxmin())

    win_rain = _pick_cv_winner(df_a[df_a["sub_battle"] == "A1_Rain"], exclude_prefix="R_M16")
    win_temp = _pick_cv_winner(df_a[df_a["sub_battle"] == "A2_TempDiscomfort"], exclude_prefix="T_M16")
    print(f"Battle A 2024-CV Parsimonious Winners -> Rain: {win_rain} | Temp: {win_temp}")
    return df_a, {"rain": win_rain, "temp": win_temp}


def run_battle_B(win_weather: dict[str, str], max_workers: int = 6) -> tuple[pd.DataFrame, dict[str, str]]:
    print("\n=== BATTLE B: Academic Rhythm, Diurnal Parsimony & Calendar God's-Eye Ablation ===")
    rhythm_specs = [
        ("B_M16_185", "M16 full 7x24=168 hour blocks + 13 calendar scalars (incl. suspect terms)"),
        ("B_CleanCal_Hour168", "168 hour blocks, ALL suspect God's-eye calendar clutter removed"),
        ("B3a_Fourier_H2_4reg", "Fourier H=2 (5 terms) x 4 regimes + clean calendar (~85% cut)"),
        ("B3a_Fourier_H2_6reg", "Fourier H=2 (5 terms) x 6 regimes + clean calendar (~81% cut)"),
        ("B3a_Fourier_H3_6reg", "Fourier H=3 (7 terms) x 6 regimes + clean calendar (~75% cut)"),
        ("B3b_DayParts4_6reg", "4 Behavioral Day-Parts x 6 regimes + clean calendar (~85% cut)"),
        ("B3c_PureExAnteScalar", "Pure ex-ante scalar calendar core ONLY (zero hour interactions)"),
        ("B3F1_SkippingCurve", "[Fail-Hyp] Fourier H=2 + sem_progress quadratic skipping curve"),
        ("B3F2_Fourier_H1", "[Fail-Hyp] Single 24h harmonic H=1 (fails bimodal peak)"),
        ("B3F3_WithDowTueWedThu", "[Ablation] Fourier H=2 + separate Tue/Wed/Thu weekday dummies"),
    ]
    event_specs = [
        ("B6a_NoEvents", "Zero events null (K=0)"),
        ("B6F1_GlobalEvent", "[Fail-Hyp] Global undifferentiated event dummy (K=1)"),
        ("B6b_Localized2", "Localized 2-param Venue + Campus open-map kernel (ell=400m, K=2)"),
        ("B6_M16_Event8", "M16 8-param event tier/scope + 4-scale spatial kernel (K=8)"),
    ]

    jobs = []
    for side in ("Rent Y+", "Return Y-"):
        for rh_sp, note in rhythm_specs:
            jobs.append({
                "battle": "Battle_B", "sub_battle": "B1_RhythmCalendar", "side": side, "name": rh_sp,
                "rain": win_weather["rain"], "temp": win_weather["temp"],
                "rhythm": rh_sp, "event": "B6b_Localized2", "spatial": "none", "policy": "step", "notes": note,
            })
        for ev_sp, note in event_specs:
            jobs.append({
                "battle": "Battle_B", "sub_battle": "B2_Events", "side": side, "name": ev_sp,
                "rain": win_weather["rain"], "temp": win_weather["temp"],
                "rhythm": "B3a_Fourier_H2_6reg", "event": ev_sp, "spatial": "none", "policy": "step", "notes": note,
            })

    df_b = _execute_jobs_parallel(jobs, max_workers=max_workers)
    df_b.to_csv(ARTIFACTS_DIR / "battle_B_rhythm_events.csv", index=False)

    # Pick parsimonious winners strictly on causal level-aligned 2024 Q4 CV (excluding 168-hour bloated specs)
    sub_rh = df_b[(df_b["sub_battle"] == "B1_RhythmCalendar") & (~df_b["model"].isin(["B_M16_185", "B_CleanCal_Hour168"]))]
    piv_rh = sub_rh.pivot(index="model", columns="side", values="CV24Q4_C14_wRMSE")
    win_rhythm = str((piv_rh / piv_rh.min(axis=0)).mean(axis=1).idxmin())

    sub_ev = df_b[(df_b["sub_battle"] == "B2_Events") & (df_b["model"] != "B6_M16_Event8")]
    piv_ev = sub_ev.pivot(index="model", columns="side", values="CV24Q4_C14_wRMSE")
    win_event = str((piv_ev / piv_ev.min(axis=0)).mean(axis=1).idxmin())

    print(f"Battle B 2024-CV Parsimonious Winners -> Rhythm: {win_rhythm} | Event: {win_event}")
    return df_b, {"rhythm": win_rhythm, "event": win_event}


def run_battle_C(win_weather: dict[str, str], win_b: dict[str, str], max_workers: int = 6) -> tuple[pd.DataFrame, str]:
    print("\n=== BATTLE C: Spatial Heterogeneity Parsimony (Replacing 1,416 Station Slopes) ===")
    spatial_specs = [
        ("C_B4F1_ZeroSpatial", "none", False, 120.0, 0.0, "[Fail-Hyp] Zero station heterogeneity (K_sp=0)"),
        ("C_B4F2_DockVolScale", "B4F2_Vol", False, 120.0, 0.0, "[Fail-Hyp] Volume proxy x 8 macro shocks (K_sp=8)"),
        ("C_B4c_OpenMap_K24", "B4c_OpenMap", False, 120.0, 0.0, "Pure open-map 400m kernels (campus/MRT/dorm) x 8 shocks (K_sp=24)"),
        ("C_B4a_UnsupSVD_r1", "B4a_UnsupSVD_r1", False, 120.0, 0.0, "Unsupervised 2024 Diurnal SVD r=1 x 8 shocks (K_sp=8, 99.4% cut)"),
        ("C_B4a_UnsupSVD_r2", "B4a_UnsupSVD_r2", False, 120.0, 0.0, "Unsupervised 2024 Diurnal SVD r=2 x 8 shocks (K_sp=16, 98.9% cut)"),
        ("C_B4a_UnsupSVD_r3", "B4a_UnsupSVD_r3", False, 120.0, 0.0, "Unsupervised 2024 Diurnal SVD r=3 x 8 shocks (K_sp=24, 98.3% cut)"),
        ("C_B4a_UnsupSVD_r3_SemOnly", "B4a_UnsupSVD_r3", True, 120.0, 0.0, "Audit check: Semester-only 2024 SVD r=3 (zero break signal in U)"),
        ("C_B4a_UnsupSVD_r3_plus", "B4a_UnsupSVD_r3_plus", False, 120.0, 0.0, "Unsupervised SVD r=3 + wd/we + tidal x 8 shocks (K_sp=40, 97.2% cut)"),
        ("C_B4b_LowRank_r1", "B4b_LowRank_r1", False, 120.0, 0.0, "Supervised Bilinear UV^T rank=1 (K_sp=125, 91.2% cut vs 1416)"),
        ("C_B4b_LowRank_r2", "B4b_LowRank_r2", False, 120.0, 0.0, "Supervised Bilinear UV^T rank=2 (K_sp=248, 82.5% cut vs 1416)"),
        ("C_B4b_LowRank_r3", "B4b_LowRank_r3", False, 120.0, 0.0, "Supervised Bilinear UV^T rank=3 (K_sp=369, 73.9% cut vs 1416)"),
        ("C_B4b_LowRank_r4", "B4b_LowRank_r4", False, 120.0, 0.0, "Supervised Bilinear UV^T rank=4 (K_sp=488, 65.5% cut vs 1416)"),
        ("C_B4d_Sparse2Blk", "B4d_Sparse2Blk", False, 120.0, 0.0, "Sparse 2 essential station blocks (SemWD + Rain, K_sp=236, 83.3% cut)"),
        ("C_B4d_Sparse3Blk", "B4d_Sparse3Blk", False, 120.0, 0.0, "Sparse 3 essential station blocks (Sem AM/PM/Other, K_sp=354, 75.0% cut)"),
        ("C_B4d_Sparse4Blk", "B4d_Sparse4Blk", False, 120.0, 0.0, "Sparse 4 essential station blocks (Sem AM/Mid/PM + Rain, K_sp=472, 66.7% cut)"),
        ("C_Full8Blk_RidgeOnly", "B4_Full8Blk_Ridge", False, 120.0, 0.0, "Full 8 station blocks Ridge only (ll=0, K_sp=944)"),
        ("C_Full8Blk_DualGraph", "B4_Full8Blk_DualGraph", False, 120.0, 600.0, "Full 8 station blocks DualGraph (L_geo+L_func ll=600, K_sp=944)"),
    ]

    jobs = []
    for side in ("Rent Y+", "Return Y-"):
        for nm, sp_code, sem_svd, lr, ll, note in spatial_specs:
            jobs.append({
                "battle": "Battle_C", "sub_battle": "C_Spatial", "side": side, "name": nm,
                "rain": win_weather["rain"], "temp": win_weather["temp"],
                "rhythm": win_b["rhythm"], "event": win_b["event"],
                "spatial": sp_code, "policy": "step",
                "semester_only_svd": sem_svd, "lam_ridge": lr, "lam_lap": ll, "notes": note,
            })

    df_c = _execute_jobs_parallel(jobs, max_workers=max_workers)
    df_c.to_csv(ARTIFACTS_DIR / "battle_C_spatial.csv", index=False)

    # Pick parsimonious spatial winner (<500 spatial params) strictly on causal level-aligned 2024 Q4 CV
    sub_c = df_c[~df_c["model"].isin(["C_Full8Blk_RidgeOnly", "C_Full8Blk_DualGraph"])]
    piv_c = sub_c.pivot(index="model", columns="side", values="CV24Q4_C14_wRMSE")
    win_spatial_nm = str((piv_c / piv_c.min(axis=0)).mean(axis=1).idxmin())
    name_to_code = {nm: code for nm, code, *_ in spatial_specs}
    win_spatial = name_to_code[win_spatial_nm]
    print(f"Battle C 2024-CV Parsimonious Spatial Winner -> {win_spatial_nm} ({win_spatial})")
    return df_c, win_spatial


def run_battle_D(
    panel: pd.DataFrame,
    stn_raw: pd.DataFrame,
    win_weather: dict[str, str],
    win_b: dict[str, str],
    win_spatial: str,
) -> dict[str, Any]:
    print("\n=== BATTLE D: Policy Shock Without Policy Function & Repeal Quantification (User Q6) ===")
    p24 = panel[panel["year"] == 2024]
    p24_cvtr = panel[panel["date"] <= "2024-09-30"]
    stn_24 = build_train_only_station_svd(p24, stn_raw, semester_only=False)
    stn_cv = build_train_only_station_svd(p24_cvtr, stn_raw, semester_only=False)

    # ---- PART D1: 6-Way Policy-Agnostic vs Policy-Explicit Tournament ----
    d1_rows = []
    d1_models_for_repeal: dict[str, dict[str, Any]] = {}

    for side in ("Rent Y+", "Return Y-"):
        y_col = "y_rent" if side == "Rent Y+" else "y_ret"
        exp_col = "exp_rent_eff" if side == "Rent Y+" else "exp_ret_eff"
        v_col = "valid_rent" if side == "Rent Y+" else "valid_ret"

        cv_tr = panel[(panel["date"] <= "2024-09-30") & panel[v_col]].reset_index(drop=True)
        cv_sids = set(cv_tr["station_id"].unique())
        cv_val = panel[
            (panel["date"] >= "2024-10-01") & (panel["date"] <= "2024-12-31")
            & panel[v_col] & panel["station_id"].isin(cv_sids)
        ].reset_index(drop=True)

        tr24 = panel[(panel["year"] == 2024) & panel[v_col]].reset_index(drop=True)
        common_sids = set(tr24["station_id"].unique())
        te25 = panel[(panel["year"] == 2025) & panel[v_col] & panel["station_id"].isin(common_sids)].reset_index(drop=True)
        q1_mask = te25["month"].isin([1, 2, 3]).to_numpy()
        q24_mask = ~q1_mask

        def _record_d1(label: str, cat: str, K_val: int, G_val: int, cv_wrmse: float, pred_25: np.ndarray, note: str) -> None:
            m_all = evaluate_full(te25, y_col, exp_col, pred_25, label, side, "TEST25_COMMON", K_val, G_val)
            m_q1 = evaluate_full(te25.iloc[np.flatnonzero(q1_mask)], y_col, exp_col, pred_25[q1_mask], label, side, "Q1", K_val, G_val)
            m_q24 = evaluate_full(te25.iloc[np.flatnonzero(q24_mask)], y_col, exp_col, pred_25[q24_mask], label, side, "Q24", K_val, G_val)
            d1_rows.append({
                "side": side, "category": cat, "model": label, "K": K_val, "G": G_val,
                "CV24Q4_wRMSE": cv_wrmse,
                "TE25_wRMSE": m_all["wRMSE_rate"], "TE25_wMAE": m_all["wMAE_rate"], "TE25_wR2": m_all["wR2_rate"],
                "TE25_MSE_cnt": m_all["MSE_count"], "TE25_MAE_cnt": m_all["MAE_count"],
                "TE25_PoisDev": m_all["Pois_Dev"], "TE25_Bias_pct": m_all["Bias_pct"],
                "TE25_Q1_Bias_pct": m_q1["Bias_pct"], "TE25_Q24_Bias_pct": m_q24["Bias_pct"],
                "notes": note,
            })

        # P0: Static, No Policy, No Recency (also extracts fixed Low-Rank shock basis V for apples-to-apples D1!)
        r_p0_cv = fit_custom_poisson_fe(
            cv_tr, {"CV": cv_val}, stn_cv, y_col, exp_col, "P0", side,
            win_weather["rain"], win_weather["temp"], win_b["rhythm"], win_b["event"], win_spatial, "none",
            recency_halflife_days=None, return_preds=True,
        )
        r_p0 = fit_custom_poisson_fe(
            tr24, {"TE25": te25}, stn_24, y_col, exp_col, "P0", side,
            win_weather["rain"], win_weather["temp"], win_b["rhythm"], win_b["event"], win_spatial, "none",
            recency_halflife_days=None, return_preds=True,
        )
        V_cv_fix = r_p0_cv["V_learned"]
        V_24_fix = r_p0["V_learned"]
        p0_raw = r_p0["preds"]["TE25_RAW"]
        _record_d1("P0_Static_NoPolicy", "Policy-Free Static", r_p0["K"], r_p0["G"],
                   r_p0_cv["metrics"]["CV_RAW"]["wRMSE_rate"], p0_raw, "Equal weights all 2024, zero policy terms")

        # P3: Static P0 + Purely Causal Online Filters (No Policy!)
        p3a = be.apply_causal_trailing_level_calibration(te25, p0_raw, y_col, exp_col, window_days=14, prior_days=3.0)
        p3a_cv = be.evaluate_predictions(cv_val, y_col, exp_col,
            be.apply_causal_trailing_level_calibration(cv_val, r_p0_cv["preds"]["CV_RAW"], y_col, exp_col, window_days=14, prior_days=3.0),
            "P3a", side, "CV")["wRMSE_rate"]
        _record_d1("P3a_Static_Causal14d", "Policy-Free Online", r_p0["K"], r_p0["G"], p3a_cv, p3a, "P0 + 14d causal trailing ratio")

        for rho in (0.85, 0.92):
            p3b = apply_causal_poisson_gamma_filter(te25, p0_raw, y_col, exp_col, rho=rho, prior_days=3.0)
            p3b_cv = be.evaluate_predictions(cv_val, y_col, exp_col,
                apply_causal_poisson_gamma_filter(cv_val, r_p0_cv["preds"]["CV_RAW"], y_col, exp_col, rho=rho, prior_days=3.0),
                f"P3b_{rho}", side, "CV")["wRMSE_rate"]
            _record_d1(f"P3b_Static_PG_rho{int(rho*100)}", "Policy-Free Online", r_p0["K"], r_p0["G"],
                       p3b_cv, p3b, f"P0 + Conjugate Discounted Poisson-Gamma rho={rho}")

        for gam in (0.10, 0.20):
            p3c = apply_causal_ewma_log_filter(te25, p0_raw, y_col, exp_col, gamma=gam)
            p3c_cv = be.evaluate_predictions(cv_val, y_col, exp_col,
                apply_causal_ewma_log_filter(cv_val, r_p0_cv["preds"]["CV_RAW"], y_col, exp_col, gamma=gam),
                f"P3c_{gam}", side, "CV")["wRMSE_rate"]
            _record_d1(f"P3c_Static_EWMA_g{int(gam*100)}", "Policy-Free Online", r_p0["K"], r_p0["G"],
                       p3c_cv, p3c, f"P0 + Causal log-EWMA gamma={gam}")

        # P1: Recency-Only (No Policy) across hl in {60, 90, 120}
        best_p1 = None
        for hl in (60.0, 90.0, 120.0):
            r_cv = fit_custom_poisson_fe(
                cv_tr, {"CV": cv_val}, stn_cv, y_col, exp_col, f"P1_hl{int(hl)}", side,
                win_weather["rain"], win_weather["temp"], win_b["rhythm"], win_b["event"], win_spatial, "none",
                recency_halflife_days=hl, return_preds=True, V_fixed_override=V_cv_fix,
            )
            r_25 = fit_custom_poisson_fe(
                tr24, {"TE25": te25}, stn_24, y_col, exp_col, f"P1_hl{int(hl)}", side,
                win_weather["rain"], win_weather["temp"], win_b["rhythm"], win_b["event"], win_spatial, "none",
                recency_halflife_days=hl, return_preds=True, V_fixed_override=V_24_fix,
            )
            cv_w = r_cv["metrics"]["CV_RAW"]["wRMSE_rate"]
            _record_d1(f"P1_Recency_hl{int(hl)}", "Policy-Free Recency", r_25["K"], r_25["G"],
                       cv_w, r_25["preds"]["TE25_RAW"], f"Zero policy terms, recency halflife={int(hl)}d")
            if best_p1 is None or cv_w < best_p1[0]:
                best_p1 = (cv_w, hl, r_cv, r_25)

        # P4: Recency-Only (CV-selected hl) + Causal Poisson-Gamma Filter (rho=0.85 & 0.92) + C14
        _, best_hl, r_p1_cv, r_p1_25 = best_p1
        p1_raw = r_p1_25["preds"]["TE25_RAW"]
        for rho in (0.85, 0.92):
            p4_pred = apply_causal_poisson_gamma_filter(te25, p1_raw, y_col, exp_col, rho=rho, prior_days=3.0)
            p4_cv = be.evaluate_predictions(cv_val, y_col, exp_col,
                apply_causal_poisson_gamma_filter(cv_val, r_p1_cv["preds"]["CV_RAW"], y_col, exp_col, rho=rho, prior_days=3.0),
                f"P4_{rho}", side, "CV")["wRMSE_rate"]
            _record_d1(f"P4_Recency{int(best_hl)}_PG{int(rho*100)}", "Policy-Free Production", r_p1_25["K"], r_p1_25["G"],
                       p4_cv, p4_pred, f"100% policy-blind: Recency hl={int(best_hl)}d + PG Filter rho={rho}")
        p4_c14 = be.apply_causal_trailing_level_calibration(te25, p1_raw, y_col, exp_col, window_days=14, prior_days=3.0)
        p4_c14_cv = r_p1_cv["metrics"]["CV_C14"]["wRMSE_rate"]
        _record_d1(f"P4_Recency{int(best_hl)}_C14", "Policy-Free Production", r_p1_25["K"], r_p1_25["G"],
                   p4_c14_cv, p4_c14, f"100% policy-blind: Recency hl={int(best_hl)}d + 14d tracker")

        # P2: Post-Policy Sample Truncation (No Policy, No Recency)
        for tag, s_date in [("P2a_Trunc_Mar1", "2024-03-01"), ("P2b_Trunc_Apr1", "2024-04-01")]:
            tr_sub_cv = cv_tr[cv_tr["date"] >= s_date].reset_index(drop=True)
            tr_sub_24 = tr24[tr24["date"] >= s_date].reset_index(drop=True)
            r_cv = fit_custom_poisson_fe(
                tr_sub_cv, {"CV": cv_val}, stn_cv, y_col, exp_col, tag, side,
                win_weather["rain"], win_weather["temp"], win_b["rhythm"], win_b["event"], win_spatial, "none",
                recency_halflife_days=None, V_fixed_override=V_cv_fix,
            )
            r_25 = fit_custom_poisson_fe(
                tr_sub_24, {"TE25": te25}, stn_24, y_col, exp_col, tag, side,
                win_weather["rain"], win_weather["temp"], win_b["rhythm"], win_b["event"], win_spatial, "none",
                recency_halflife_days=None, return_preds=True, V_fixed_override=V_24_fix,
            )
            _record_d1(tag, "Policy-Free Truncation", r_25["K"], r_25["G"],
                       r_cv["metrics"]["CV_RAW"]["wRMSE_rate"], r_25["preds"]["TE25_RAW"],
                       f"Train >= {s_date} only (zero policy terms, zero recency)")

        # P5: Explicit Policy Baselines + Linear Trend Fail-Hyp
        p5_specs = [
            ("P5a_Explicit_Step", "step", None, "Pure ex-ante 1[date>=2024-02-28], K_pol=1"),
            ("P5e_Hetero_Step", "hetero_step", None, "Step + Step*u_svd_1 (campus vs fringe policy lift), K_pol=2"),
            ("P5b_Ramp_30d", "ramp_30", None, "Explicit policy_ramp tau=30d"),
            ("P5b_Ramp_60d", "ramp_60", None, "Explicit policy_ramp tau=60d (M16 choice)"),
            ("P5b_Ramp_90d", "ramp_90", None, "Explicit policy_ramp tau=90d"),
            ("P5b_Ramp_120d", "ramp_120", None, "Explicit policy_ramp tau=120d (M05-M12 choice)"),
            ("P5b_Ramp_60d_Rec120", "ramp_60", 120.0, "M16-style double-stacked ramp_60d + recency 120d"),
            ("P5F1_LinearTrend", "linear_trend", None, "[Fail-Hyp] Permanent linear time trend (2025 overshoot trap)"),
        ]
        step_res = None
        ramp60_res = None
        for tag, pol_sp, hl, note in p5_specs:
            r_cv = fit_custom_poisson_fe(
                cv_tr, {"CV": cv_val}, stn_cv, y_col, exp_col, tag, side,
                win_weather["rain"], win_weather["temp"], win_b["rhythm"], win_b["event"], win_spatial, pol_sp,
                recency_halflife_days=hl, V_fixed_override=V_cv_fix,
            )
            r_25 = fit_custom_poisson_fe(
                tr24, {"TE25": te25}, stn_24, y_col, exp_col, tag, side,
                win_weather["rain"], win_weather["temp"], win_b["rhythm"], win_b["event"], win_spatial, pol_sp,
                recency_halflife_days=hl, return_preds=True, V_fixed_override=V_24_fix,
            )
            _record_d1(tag, "Explicit Policy" if "Fail" not in note else "Fail-Hyp Trend",
                       r_25["K"], r_25["G"], r_cv["metrics"]["CV_RAW"]["wRMSE_rate"],
                       r_25["preds"]["TE25_RAW"], note)
            if tag == "P5a_Explicit_Step":
                step_res = r_25
            elif tag == "P5b_Ramp_60d":
                ramp60_res = r_25

        d1_models_for_repeal[side] = {
            "te25": te25,
            "p0_raw": p0_raw,
            "p1_raw": p1_raw,
            "best_hl": best_hl,
            "step_res": step_res,
            "ramp60_res": ramp60_res,
        }

    df_d1 = pd.DataFrame(d1_rows)
    df_d1.to_csv(ARTIFACTS_DIR / "battle_D1_policy_tournament.csv", index=False)

    # ---- PART D2: 3 Nested Bounds for Policy Effect & Repeal Counterfactual ----
    bounds_rows = []
    event_study_rows = []
    repeal_sim_rows = []

    for side in ("Rent Y+", "Return Y-"):
        y_col = "y_rent" if side == "Rent Y+" else "y_ret"
        exp_col = "exp_rent_eff" if side == "Rent Y+" else "exp_ret_eff"
        v_col = "valid_rent" if side == "Rent Y+" else "valid_ret"

        # 1) Bound 1: Confounded Full-2024 Naive (Step & Ramp60)
        st_r = d1_models_for_repeal[side]["step_res"]
        r60_r = d1_models_for_repeal[side]["ramp60_res"]
        b_step_naive = float(st_r["theta_hat"][st_r["feat_names"].index("is_free30_policy")])
        b_r60_naive = float(r60_r["theta_hat"][r60_r["feat_names"].index("policy_ramp_60d")])
        bounds_rows.append({
            "side": side, "method": "1a_Confounded_Full2024_Ramp60",
            "delta_log": b_r60_naive, "lift_pct": (math.exp(b_r60_naive) - 1.0) * 100.0,
            "repeal_drop_pct": (1.0 - math.exp(-b_r60_naive)) * 100.0,
            "diagnosis": "Severely confounded: 49/58 pre-policy days are Winter Break/CNY + organic growth",
        })
        bounds_rows.append({
            "side": side, "method": "1b_Confounded_Full2024_Step",
            "delta_log": b_step_naive, "lift_pct": (math.exp(b_step_naive) - 1.0) * 100.0,
            "repeal_drop_pct": (1.0 - math.exp(-b_step_naive)) * 100.0,
            "diagnosis": "Partially confounded by Winter Break -> Semester transition in Jan-Feb 2024",
        })

        # 2) Bound 2: 2024-Only Local RDD-in-Time (2024-02-19..2024-03-31) + Weekly Event Study w in [-4, +12]
        loc = panel[(panel["date"] >= "2024-02-19") & (panel["date"] <= "2024-03-31") & panel[v_col]].copy().reset_index(drop=True)
        loc["fe_key"] = be._make_fe_key(loc, "station_hour_wd")
        ok_fe = loc.groupby("fe_key")[y_col].transform("sum") > 0
        loc = loc[ok_fe].reset_index(drop=True)
        _, g_i = np.unique(loc["fe_key"].to_numpy(), return_inverse=True)
        G_l = int(g_i.max()) + 1
        Z_l = sparse.csc_matrix((np.ones(len(loc)), (np.arange(len(loc)), g_i)), shape=(len(loc), G_l))
        wx_l, _ = build_weather_block(loc, win_weather["rain"], win_weather["temp"])
        X_loc = sparse.csc_matrix(np.column_stack(
            [c[1] for c in wx_l] + [
                loc["opening"].to_numpy(dtype=np.float64),
                loc["is_national_holiday"].to_numpy(dtype=np.float64),
                loc["is_free30_policy"].to_numpy(dtype=np.float64),
            ]
        ))
        th_loc, _, _, _, _ = be.fit_penalized_glm_fe_core(
            loc[y_col].to_numpy(dtype=np.float64), X_loc, np.log(loc[exp_col].to_numpy(dtype=np.float64)),
            g_i, G_l, 0.0, Z=Z_l, P_theta=np.eye(X_loc.shape[1]) * 0.01, max_iter=30, tol=1e-7
        )
        b_rdd = float(th_loc[-1])
        bounds_rows.append({
            "side": side, "method": "2_Local_RDD_in_Time_Feb19_Mar31",
            "delta_log": b_rdd, "lift_pct": (math.exp(b_rdd) - 1.0) * 100.0,
            "repeal_drop_pct": (1.0 - math.exp(-b_rdd)) * 100.0,
            "diagnosis": "2024-only semester-window RDD controlling for opening week (Feb 19-23), Feb 28 holiday, weather & FE",
        })

        # Weekly Event Study around 2024-02-28 (w in [-4, +12], reference w = -1: Feb 21-27)
        es = panel[(panel["date"] >= "2024-01-31") & (panel["date"] <= "2024-05-28") & panel[v_col]].copy().reset_index(drop=True)
        es["fe_key"] = be._make_fe_key(es, "station_hour_wd")
        es = es[es.groupby("fe_key")[y_col].transform("sum") > 0].reset_index(drop=True)
        _, g_es = np.unique(es["fe_key"].to_numpy(), return_inverse=True)
        G_es = int(g_es.max()) + 1
        Z_es = sparse.csc_matrix((np.ones(len(es)), (np.arange(len(es)), g_es)), shape=(len(es), G_es))
        d_rel = es["days_from_2024_01_01"].to_numpy(dtype=np.int32) - 58  # 0 on 2024-02-28
        wk_rel = np.floor(d_rel / 7.0).astype(np.int32)
        wks = [w for w in range(-4, 13) if w != -1]
        wx_es, _ = build_weather_block(es, win_weather["rain"], win_weather["temp"])
        X_es_cols = [c[1] for c in wx_es] + [
            es["semester_raw"].to_numpy(dtype=np.float64),
            es["opening"].to_numpy(dtype=np.float64),
            es["exam"].to_numpy(dtype=np.float64),
            es["is_cny"].to_numpy(dtype=np.float64),
            es["is_national_holiday"].to_numpy(dtype=np.float64),
        ] + [(wk_rel == w).astype(np.float64) for w in wks]
        X_es = sparse.csc_matrix(np.column_stack(X_es_cols))
        th_es, _, _, _, _ = be.fit_penalized_glm_fe_core(
            es[y_col].to_numpy(dtype=np.float64), X_es, np.log(es[exp_col].to_numpy(dtype=np.float64)),
            g_es, G_es, 0.0, Z=Z_es, P_theta=np.eye(X_es.shape[1]) * 0.05, max_iter=30, tol=1e-7
        )
        wk_coefs = th_es[-len(wks):]
        event_study_rows.append({"side": side, "rel_week": -1, "beta_log": 0.0, "pct_vs_w_minus1": 0.0})
        for w_val, b_val in zip(wks, wk_coefs):
            event_study_rows.append({
                "side": side, "rel_week": int(w_val), "beta_log": float(b_val),
                "pct_vs_w_minus1": (math.exp(float(b_val)) - 1.0) * 100.0,
            })

        # 3) Bound 3: Post-hoc Seasonally-Matched YoY DiD (Economic Quantification ONLY!)
        # Compare Jan 1 - Feb 27 (2025 vs 2024: Policy + YoY growth) minus Mar 1 - Dec 31 (2025 vs 2024: Pure YoY growth)
        # Drop Feb 28 & Feb 29 (leap day) for exact calendar alignment!
        did = panel[panel[v_col] & (~panel["date"].str.endswith("-02-28")) & (~panel["date"].str.endswith("-02-29"))].copy().reset_index(drop=True)
        did["fe_key"] = be._make_fe_key(did, "station_hour_wd")
        did = did[did.groupby("fe_key")[y_col].transform("sum") > 0].reset_index(drop=True)
        _, g_d = np.unique(did["fe_key"].to_numpy(), return_inverse=True)
        G_d = int(g_d.max()) + 1
        Z_d = sparse.csc_matrix((np.ones(len(did)), (np.arange(len(did)), g_d)), shape=(len(did), G_d))
        is_25 = (did["year"].to_numpy() == 2025).astype(np.float64)
        is_janfeb = ((did["month"].to_numpy() == 1) | ((did["month"].to_numpy() == 2) & (did["date"].str[8:10].astype(int) <= 27))).astype(np.float64)
        did_treat = is_25 * is_janfeb  # 1 in 2025 Jan-Feb (post-policy), 0 in 2024 Jan-Feb (pre-policy); both 2024 & 2025 Mar-Dec are post-policy!

        wx_d, _ = build_weather_block(did, win_weather["rain"], win_weather["temp"])
        X_did = sparse.csc_matrix(np.column_stack(
            [c[1] for c in wx_d] + [
                did["semester_raw"].to_numpy(dtype=np.float64),
                did["opening"].to_numpy(dtype=np.float64),
                did["exam"].to_numpy(dtype=np.float64),
                did["is_cny"].to_numpy(dtype=np.float64),
                did["is_national_holiday"].to_numpy(dtype=np.float64),
                did["is_summer_break"].to_numpy(dtype=np.float64),
                is_25,       # Pure secular YoY growth (Mar-Dec 2025 vs Mar-Dec 2024)
                is_janfeb,   # Jan-Feb seasonal baseline
                did_treat,   # EXACT Seasonally-Matched YoY DiD = Free-30-Min Policy Lift!
            ]
        ))
        th_did, _, _, _, _ = be.fit_penalized_glm_fe_core(
            did[y_col].to_numpy(dtype=np.float64), X_did, np.log(did[exp_col].to_numpy(dtype=np.float64)),
            g_d, G_d, 0.0, Z=Z_d, P_theta=np.eye(X_did.shape[1]) * 0.01, max_iter=30, tol=1e-7
        )
        b_yoy_growth = float(th_did[-3])
        b_did = float(th_did[-1])
        bounds_rows.append({
            "side": side, "method": "3a_SeasonallyMatched_YoY_DiD",
            "delta_log": b_did, "lift_pct": (math.exp(b_did) - 1.0) * 100.0,
            "repeal_drop_pct": (1.0 - math.exp(-b_did)) * 100.0,
            "diagnosis": f"Cancels winter seasonality & YoY secular growth ({(math.exp(b_yoy_growth)-1)*100:+.1f}% Mar-Dec YoY)",
        })

        # Heterogeneous YoY DiD: Campus Core (<450m from campus core) vs Gongguan Urban Fringe (>=450m)
        st_dist = stn_raw.set_index("station_id")["dist_campus_core_m"]
        is_core = (did["station_id"].map(st_dist).to_numpy() < 450.0).astype(np.float64)
        X_did_het = sparse.csc_matrix(np.column_stack(
            [c[1] for c in wx_d] + [
                did["semester_raw"].to_numpy(dtype=np.float64),
                did["opening"].to_numpy(dtype=np.float64),
                did["exam"].to_numpy(dtype=np.float64),
                did["is_cny"].to_numpy(dtype=np.float64),
                did["is_national_holiday"].to_numpy(dtype=np.float64),
                did["is_summer_break"].to_numpy(dtype=np.float64),
                is_25, is_25 * is_core,
                is_janfeb, is_janfeb * is_core,
                did_treat * (1.0 - is_core),  # Fringe DiD
                did_treat * is_core,          # Campus Core DiD
            ]
        ))
        th_het, _, _, _, _ = be.fit_penalized_glm_fe_core(
            did[y_col].to_numpy(dtype=np.float64), X_did_het, np.log(did[exp_col].to_numpy(dtype=np.float64)),
            g_d, G_d, 0.0, Z=Z_d, P_theta=np.eye(X_did_het.shape[1]) * 0.01, max_iter=30, tol=1e-7
        )
        b_did_fringe, b_did_core = float(th_het[-2]), float(th_het[-1])
        bounds_rows.append({
            "side": side, "method": "3b_YoY_DiD_CampusCore_lt450m",
            "delta_log": b_did_core, "lift_pct": (math.exp(b_did_core) - 1.0) * 100.0,
            "repeal_drop_pct": (1.0 - math.exp(-b_did_core)) * 100.0,
            "diagnosis": "Short-hop Campus Core (<450m from Boya/Royal Palm)",
        })
        bounds_rows.append({
            "side": side, "method": "3c_YoY_DiD_UrbanFringe_ge450m",
            "delta_log": b_did_fringe, "lift_pct": (math.exp(b_did_fringe) - 1.0) * 100.0,
            "repeal_drop_pct": (1.0 - math.exp(-b_did_fringe)) * 100.0,
            "diagnosis": "Gongguan / Peripheral Urban Fringe (>=450m)",
        })

        # 4) Synthetic Policy-Repeal Operational Resilience Stress Test (abrupt drop e^{-b_did} on 2025-07-01 and 2025-09-15)
        te25 = d1_models_for_repeal[side]["te25"].copy()
        p1_raw = d1_models_for_repeal[side]["p1_raw"]
        r60_pred = d1_models_for_repeal[side]["ramp60_res"]["preds"]["TE25_RAW"]
        step_pred = d1_models_for_repeal[side]["step_res"]["preds"]["TE25_RAW"]
        shock_mult = math.exp(-max(b_did, 0.05))  # true repeal multiplier

        for shock_date in ("2025-07-01", "2025-09-15"):
            te_sim = te25.copy()
            post_m = (te_sim["date"] >= shock_date).to_numpy()
            rng = np.random.default_rng(2025)
            # Thin observed counts binomially with exact survival probability shock_mult (preserves exact integer counts!)
            y_orig = te_sim[y_col].to_numpy(dtype=np.int64)
            y_sim = y_orig.copy()
            y_sim[post_m] = rng.binomial(y_orig[post_m], min(shock_mult, 1.0))
            te_sim[y_col] = y_sim.astype(np.float64)

            strategies = {
                "S1_Static_LeftAtPolicy1": step_pred,
                "S2_M16_ToggleRamp60_to_0": np.where(post_m, r60_pred * math.exp(-b_r60_naive), r60_pred),
                "S3_NaiveStep_Toggle_to_0": np.where(post_m, step_pred * math.exp(-b_step_naive), step_pred),
                "S4_DiD_Oracle_Toggle": np.where(post_m, p1_raw * shock_mult, p1_raw),
                "S5_PolicyBlind_PG_rho85": apply_causal_poisson_gamma_filter(te_sim, p1_raw, y_col, exp_col, rho=0.85, prior_days=3.0),
                "S6_PolicyBlind_PG_rho92": apply_causal_poisson_gamma_filter(te_sim, p1_raw, y_col, exp_col, rho=0.92, prior_days=3.0),
                "S7_PolicyBlind_Causal14d": be.apply_causal_trailing_level_calibration(te_sim, p1_raw, y_col, exp_col, window_days=14, prior_days=3.0),
            }
            for sname, s_pred in strategies.items():
                post_df = te_sim.iloc[np.flatnonzero(post_m)]
                post_p = s_pred[post_m]
                m_post = evaluate_full(post_df, y_col, exp_col, post_p, sname, side, f"POST_{shock_date}", 0, 0)

                # Compute days to 80% / 90% bias recovery (daily total |pred - y| / y <= 0.20*drop_pct or 0.10*drop_pct)
                day_df = pd.DataFrame({
                    "date": post_df["date"].to_numpy(),
                    "y": post_df[y_col].to_numpy(),
                    "p": post_p * post_df[exp_col].to_numpy(),
                }).groupby("date", sort=True).sum()
                daily_bias = np.abs(day_df["p"].to_numpy() / np.maximum(day_df["y"].to_numpy(), 1.0) - 1.0)
                init_gap = max(1.0 / shock_mult - 1.0, 0.05)  # e.g., +30% excess before adapting
                # Rolling 3-day median bias for stability
                roll_b = pd.Series(daily_bias).rolling(3, min_periods=1).median().to_numpy()
                d80_idx = np.flatnonzero(roll_b <= 0.20 * init_gap)
                d90_idx = np.flatnonzero(roll_b <= 0.10 * init_gap)
                repeal_sim_rows.append({
                    "side": side, "shock_date": shock_date, "true_repeal_drop_pct": (1.0 - shock_mult) * 100.0,
                    "strategy": sname,
                    "post_wRMSE": m_post["wRMSE_rate"], "post_MSE_cnt": m_post["MSE_count"],
                    "post_MAE_cnt": m_post["MAE_count"], "post_Bias_pct": m_post["Bias_pct"],
                    "days_to_80pct_recovery": int(d80_idx[0] + 1) if len(d80_idx) > 0 else 999,
                    "days_to_90pct_recovery": int(d90_idx[0] + 1) if len(d90_idx) > 0 else 999,
                })

    df_bounds = pd.DataFrame(bounds_rows)
    df_es = pd.DataFrame(event_study_rows)
    df_repeal = pd.DataFrame(repeal_sim_rows)
    df_bounds.to_csv(ARTIFACTS_DIR / "battle_D2_policy_bounds.csv", index=False)
    df_es.to_csv(ARTIFACTS_DIR / "battle_D2_weekly_event_study.csv", index=False)
    df_repeal.to_csv(ARTIFACTS_DIR / "battle_D2_repeal_resilience.csv", index=False)

    print("Battle D Complete! Key DiD bounds:")
    print(df_bounds[df_bounds["method"].str.startswith("3a")][["side", "delta_log", "lift_pct", "repeal_drop_pct"]].to_string(index=False))
    return {"d1": df_d1, "bounds": df_bounds, "es": df_es, "repeal": df_repeal}


def run_battle_E(
    panel: pd.DataFrame,
    stn_raw: pd.DataFrame,
    win_weather: dict[str, str],
    win_b: dict[str, str],
    best_recency_hl: float = 90.0,
) -> dict[str, Any]:
    print("\n=== BATTLE E: Grand Assembly, Pareto Frontier, Cold-Start & 60-Min Ex-Ante Verification ===")
    p24 = panel[panel["year"] == 2024]
    stn_24 = build_train_only_station_svd(p24, stn_raw, semester_only=False)

    # Full normal-op 2025 dataframe INCLUDING exp=0 stockout/full-dock hours!
    normop_25 = panel[
        (panel["year"] == 2025) & panel["is_full_normal_op"]
        & (~panel["is_tdx_blackout"]) & panel["has_complete_weather"]
    ].reset_index(drop=True)

    pareto_rows = []
    cold_rows = []
    exante60_rows = []
    zero_fe_audit_rows = []

    # Define Pareto Frontier Assembly Ladder (from ultra-lean K~64 to M16 K=1,635)
    custom_ladder = [
        ("P0_UltraLean_OpenMap_NoPol", "B4c_OpenMap", "none", best_recency_hl, 0.0,
         "Ultra-lean zero-ID open-map (400m kernels) + WinWeather + WinRhythm + Recency"),
        ("P1_UltraLean_UnsupSVD3_NoPol", "B4a_UnsupSVD_r3", "none", best_recency_hl, 0.0,
         "Ultra-lean policy-blind: WinWeather + WinRhythm + UnsupSVD(r=3) + Recency"),
        ("P2_LowRank1_NoPol", "B4b_LowRank_r1", "none", best_recency_hl, 0.0,
         "Policy-blind Low-Rank Bilinear UV^T (r=1, ~90% fewer params than M16) + Recency"),
        ("P3_LowRank2_NoPol", "B4b_LowRank_r2", "none", best_recency_hl, 0.0,
         "Policy-blind Low-Rank Bilinear UV^T (r=2, ~82% fewer params than M16) + Recency"),
        ("P3b_LowRank2_Step", "B4b_LowRank_r2", "step", None, 0.0,
         "Ex-ante 1-param Step + Low-Rank Bilinear UV^T (r=2, zero recency/tau tuning)"),
        ("P3c_LowRank2_Step_Rec", "B4b_LowRank_r2", "step", best_recency_hl, 0.0,
         "Low-Rank Bilinear UV^T (r=2) + 1-param Ex-Ante Step + Recency"),
        ("P4_LowRank3_NoPol", "B4b_LowRank_r3", "none", best_recency_hl, 0.0,
         "Policy-blind Low-Rank Bilinear UV^T (r=3, ~75% fewer params than M16) + Recency"),
        ("P4b_LowRank3_Step_Rec", "B4b_LowRank_r3", "step", best_recency_hl, 0.0,
         "Low-Rank Bilinear UV^T (r=3) + 1-param Ex-Ante Step + Recency"),
        ("P5_LowRank4_NoPol", "B4b_LowRank_r4", "none", best_recency_hl, 0.0,
         "Policy-blind Low-Rank Bilinear UV^T (r=4, ~68% fewer params than M16) + Recency"),
        ("P6_Sparse4Blk_Ridge_NoPol", "B4d_Sparse4Blk", "none", best_recency_hl, 0.0,
         "Policy-blind 4 Essential Station Blocks (Ridge only, zero DualGraph)"),
    ]

    champ_coef_rows = []
    champ_V_rows = []
    champ_U_rows = []

    for side in ("Rent Y+", "Return Y-"):
        y_col = "y_rent" if side == "Rent Y+" else "y_ret"
        exp_col = "exp_rent_eff" if side == "Rent Y+" else "exp_ret_eff"
        v_col = "valid_rent" if side == "Rent Y+" else "valid_ret"

        tr24 = panel[(panel["year"] == 2024) & panel[v_col]].reset_index(drop=True)
        common_sids = set(tr24["station_id"].unique())
        te25_common = panel[(panel["year"] == 2025) & panel[v_col] & panel["station_id"].isin(common_sids)].reset_index(drop=True)
        te25_cold = panel[(panel["year"] == 2025) & panel[v_col] & (~panel["station_id"].isin(common_sids))].reset_index(drop=True)
        normop_common = normop_25[normop_25["station_id"].isin(common_sids)].reset_index(drop=True)

        # ---- Benchmarks from benchmark_engine.py (M02 and M16) ----
        for b_name, b_spec, b_fam, b_hl, b_lr, b_ll in [
            ("M02_Baseline_NB2_FE", "M02_Baseline_NB2_FE", "nb2", None, 25.0, 0.0),
            ("M16_CHAMPION_DualGraph_QMLE", "M16_CHAMPION_DualGraph_QMLE", "poisson", 120.0, 150.0, 600.0),
        ]:
            # Fit on 2024 and predict on common + cold + all normal-op
            res_b = be.fit_and_predict_glm_spec(
                tr24, te25_common, stn_raw, y_col, exp_col, spec=b_spec, model_name=b_name, side=side,
                family=b_fam, recency_halflife_days=b_hl, lam_ridge=b_lr, lam_lap=b_ll, return_train_preds=True,
            )
            p_raw = res_b["pred_test_raw"]
            p_c14 = res_b["pred_test_causal"]
            p_pg = apply_causal_poisson_gamma_filter(te25_common, p_raw, y_col, exp_col, rho=0.85, prior_days=3.0)
            m_tr = evaluate_full(tr24, y_col, exp_col, res_b["pred_train"], b_name, side, "TRAIN_2024", res_b["K"], res_b["G"])
            m_raw = evaluate_full(te25_common, y_col, exp_col, p_raw, b_name, side, "TEST_2025_RAW", res_b["K"], res_b["G"])
            m_c14 = evaluate_full(te25_common, y_col, exp_col, p_c14, b_name, side, "TEST_2025_C14", res_b["K"], res_b["G"])
            m_pg = evaluate_full(te25_common, y_col, exp_col, p_pg, b_name, side, "TEST_2025_PG85", res_b["K"], res_b["G"])

            # Cold-start evaluation via fit_and_predict_glm_spec on te25_cold
            res_cold = be.fit_and_predict_glm_spec(
                tr24, te25_cold, stn_raw, y_col, exp_col, spec=b_spec, model_name=b_name, side=side,
                family=b_fam, recency_halflife_days=b_hl, lam_ridge=b_lr, lam_lap=b_ll,
            )
            m_cold_raw = evaluate_full(te25_cold, y_col, exp_col, res_cold["pred_test_raw"], b_name, side, "COLD_RAW", res_b["K"], res_b["G"])
            m_cold_c14 = evaluate_full(te25_cold, y_col, exp_col, res_cold["pred_test_causal"], b_name, side, "COLD_C14", res_b["K"], res_b["G"])

            # 60-min ex-ante verification on ALL normal-op hours (incl exp=0!)
            res_all = be.fit_and_predict_glm_spec(
                tr24, normop_common, stn_raw, y_col, exp_col, spec=b_spec, model_name=b_name, side=side,
                family=b_fam, recency_halflife_days=b_hl, lam_ridge=b_lr, lam_lap=b_ll,
            )
            _record_exante60(exante60_rows, normop_common, y_col, exp_col, res_all["pred_test_raw"], b_name, side, res_b["K"])

            pareto_rows.append(_pack_pareto_row(b_name, side, res_b["K"], res_b["G"], m_tr, m_raw, m_c14, m_pg, m_cold_raw, "Reference benchmark"))
            cold_rows.append(_pack_cold_row(b_name, side, res_b["K"], m_cold_raw, m_cold_c14))

        # ---- Custom Parsimonious Pareto Ladder ----
        for nm, sp_code, pol_sp, hl, z_floor, desc in custom_ladder:
            res = fit_custom_poisson_fe(
                tr24, {"COMMON": te25_common, "COLD": te25_cold}, stn_24, y_col, exp_col,
                model_name=nm, side=side,
                rain_spec=win_weather["rain"], temp_spec=win_weather["temp"],
                rhythm_spec=win_b["rhythm"], event_spec=win_b["event"],
                spatial_spec=sp_code, policy_spec=pol_sp,
                recency_halflife_days=hl, lam_ridge=120.0, zero_fe_floor=z_floor,
                return_preds=True,
            )
            m_tr = res["metrics"]["TRAIN"]
            m_raw = res["metrics"]["COMMON_RAW"]
            m_c14 = res["metrics"]["COMMON_C14"]
            m_pg = res["metrics"]["COMMON_PG85"]
            m_cold_raw = res["metrics"]["COLD_RAW"]
            m_cold_c14 = res["metrics"]["COLD_C14"]

            pareto_rows.append(_pack_pareto_row(nm, side, res["K"], res["G"], m_tr, m_raw, m_c14, m_pg, m_cold_raw, desc))
            cold_rows.append(_pack_cold_row(nm, side, res["K"], m_cold_raw, m_cold_c14))

            # 60-min ex-ante verification on ALL normal-op hours (incl exp=0!)
            p_normop = predict_from_state(
                res["predict_fn_state"], normop_common, stn_24,
                win_weather["rain"], win_weather["temp"], win_b["rhythm"], win_b["event"], pol_sp,
                lam_ridge=120.0, zero_fe_floor=z_floor,
            )
            _record_exante60(exante60_rows, normop_common, y_col, exp_col, p_normop, nm, side, res["K"])

            # Save interpretable global coefs & Low-Rank UV factors + audit quirk #7 on P3_LowRank2_NoPol
            if nm == "P3_LowRank2_NoPol":
                for fn, fv in zip(res["feat_names"], res["theta_hat"]):
                    if not fn.startswith("lr_u"):
                        champ_coef_rows.append({"side": side, "model": nm, "feature": fn, "beta": float(fv), "mult_exp_beta": float(math.exp(fv))})
                V_mat = res["V_learned"]
                _, M_names = build_macro_shock_matrix(tr24.iloc[:5])
                if V_mat is not None:
                    for mi, mnm in enumerate(M_names):
                        champ_V_rows.append({"side": side, "shock": mnm, "V_factor1": float(V_mat[mi, 0]), "V_factor2": float(V_mat[mi, 1])})
                    st_ord = res["predict_fn_state"]["station_order"]
                    S_n_c = len(st_ord)
                    U_mat = res["theta_hat"][-2 * S_n_c:].reshape(2, S_n_c).T
                    st_names_map = stn_raw.set_index("station_id")["station_name_short"].to_dict()
                    for si, sid in enumerate(st_ord):
                        champ_U_rows.append({
                            "side": side, "station_id": sid, "station_name": st_names_map.get(sid, ""),
                            "U_factor1": float(U_mat[si, 0]), "U_factor2": float(U_mat[si, 1]),
                        })
                for fl in (0.0, 1e-4, 5e-4):
                    r_zf = fit_custom_poisson_fe(
                        tr24, {"COMMON": te25_common}, stn_24, y_col, exp_col, f"{nm}_zf{fl}", side,
                        win_weather["rain"], win_weather["temp"], win_b["rhythm"], win_b["event"],
                        sp_code, pol_sp, recency_halflife_days=hl, lam_ridge=120.0, zero_fe_floor=fl,
                        return_preds=True,
                    )
                    pr = r_zf["preds"]["COMMON_RAW"]
                    y_arr = te25_common[y_col].to_numpy(dtype=np.float64)
                    n_zero_blowup = int(np.sum((pr == 0.0) & (y_arr > 0)))
                    zero_fe_audit_rows.append({
                        "side": side, "zero_fe_floor": fl,
                        "n_zero_pred_with_pos_y": n_zero_blowup,
                        "TE25_RAW_wRMSE": r_zf["metrics"]["COMMON_RAW"]["wRMSE_rate"],
                        "TE25_RAW_PoisDev": r_zf["metrics"]["COMMON_RAW"]["Pois_Dev"],
                    })

    df_pareto = pd.DataFrame(pareto_rows)
    df_cold = pd.DataFrame(cold_rows)
    df_ex60 = pd.DataFrame(exante60_rows)
    df_zf = pd.DataFrame(zero_fe_audit_rows)

    df_pareto.to_csv(ARTIFACTS_DIR / "battle_E_pareto_frontier.csv", index=False)
    df_cold.to_csv(ARTIFACTS_DIR / "battle_E_cold_start_2025.csv", index=False)
    df_ex60.to_csv(ARTIFACTS_DIR / "battle_E_exante_60min_all_normalop.csv", index=False)
    df_zf.to_csv(ARTIFACTS_DIR / "battle_E_zero_fe_audit.csv", index=False)
    if champ_coef_rows:
        pd.DataFrame(champ_coef_rows).to_csv(ARTIFACTS_DIR / "champion_parsimonious_coefs.csv", index=False)
    if champ_V_rows:
        pd.DataFrame(champ_V_rows).to_csv(ARTIFACTS_DIR / "champion_lowrank_V_shocks.csv", index=False)
    if champ_U_rows:
        pd.DataFrame(champ_U_rows).to_csv(ARTIFACTS_DIR / "champion_lowrank_U_stations.csv", index=False)

    return {"pareto": df_pareto, "cold": df_cold, "ex60": df_ex60, "zero_fe": df_zf}


def _pack_pareto_row(
    nm: str, side: str, K: int, G: int,
    m_tr: dict, m_raw: dict, m_c14: dict, m_pg: dict, m_cold: dict, desc: str,
    m16_k_ref: int = 1659,
) -> dict[str, Any]:
    return {
        "side": side, "model": nm, "K": K, "G": G,
        "K_reduction_vs_M16_pct": (1.0 - K / float(m16_k_ref)) * 100.0,
        "TR24_wRMSE": m_tr["wRMSE_rate"], "TR24_MSE_cnt": m_tr["MSE_count"], "TR24_MAE_cnt": m_tr["MAE_count"],
        "TR24_wR2": m_tr["wR2_rate"], "TR24_PoisDev": m_tr["Pois_Dev"],
        "TE25_RAW_wRMSE": m_raw["wRMSE_rate"], "TE25_RAW_wMAE": m_raw["wMAE_rate"],
        "TE25_RAW_wR2": m_raw["wR2_rate"], "TE25_RAW_MSE_cnt": m_raw["MSE_count"],
        "TE25_RAW_MAE_cnt": m_raw["MAE_count"], "TE25_RAW_PoisDev": m_raw["Pois_Dev"],
        "TE25_RAW_Bias_pct": m_raw["Bias_pct"],
        "TE25_RAW_Peak_wRMSE": m_raw["Peak_wRMSE"], "TE25_RAW_Rain_wRMSE": m_raw["Rain_wRMSE"],
        "TE25_C14_wRMSE": m_c14["wRMSE_rate"], "TE25_C14_MSE_cnt": m_c14["MSE_count"], "TE25_C14_MAE_cnt": m_c14["MAE_count"],
        "TE25_PG85_wRMSE": m_pg["wRMSE_rate"], "TE25_PG85_MSE_cnt": m_pg["MSE_count"], "TE25_PG85_MAE_cnt": m_pg["MAE_count"],
        "TE25_PG85_Bias_pct": m_pg["Bias_pct"],
        "TE25_COLD_RAW_wRMSE": m_cold["wRMSE_rate"],
        "description": desc,
    }


def _pack_cold_row(nm: str, side: str, K: int, m_raw: dict, m_c14: dict) -> dict[str, Any]:
    return {
        "side": side, "model": nm, "K": K, "N_cold": m_raw["N"],
        "COLD_RAW_wRMSE": m_raw["wRMSE_rate"], "COLD_RAW_wR2": m_raw["wR2_rate"],
        "COLD_RAW_MSE_cnt": m_raw["MSE_count"], "COLD_RAW_MAE_cnt": m_raw["MAE_count"],
        "COLD_C14_wRMSE": m_c14["wRMSE_rate"], "COLD_C14_wR2": m_c14["wR2_rate"],
    }


def _record_exante60(
    rows: list[dict[str, Any]],
    df_all: pd.DataFrame,
    y_col: str,
    exp_col: str,
    pred_rate: np.ndarray,
    model_name: str,
    side: str,
    K: int,
) -> None:
    y = df_all[y_col].to_numpy(dtype=np.float64)
    exp = df_all[exp_col].to_numpy(dtype=np.float64)
    pred_60 = np.clip(pred_rate, 0.0, 500.0) * 60.0  # Uncensored 60-min ex-ante latent demand

    m_full = exp == 60.0
    m_cens = (exp >= 1.0) & (exp < 60.0)
    m_zero = exp == 0.0

    obs_tot = float(np.sum(y))
    pred60_tot = float(np.sum(pred_60))
    uncensored_lift_pct = (pred60_tot / max(obs_tot, 1.0) - 1.0) * 100.0

    # Full-60 accuracy (unbiased check)
    y_f, p_f = y[m_full], pred_60[m_full]
    rmse_f60 = math.sqrt(float(np.mean((y_f - p_f) ** 2)))
    mae_f60 = float(np.mean(np.abs(y_f - p_f)))
    bias_f60 = (float(np.sum(p_f)) / max(float(np.sum(y_f)), 1.0) - 1.0) * 100.0

    # Censored (1..59 min) recovery check: predicted 60-min latent >= observed censored count
    obs_cens_mean = float(np.mean(y[m_cens])) if np.any(m_cens) else 0.0
    pred60_cens_mean = float(np.mean(pred_60[m_cens])) if np.any(m_cens) else 0.0

    # Complete-stockout / full-dock (exp == 0) non-underestimation check!
    obs_z_mean = float(np.mean(y[m_zero])) if np.any(m_zero) else 0.0
    pred60_z_mean = float(np.mean(pred_60[m_zero])) if np.any(m_zero) else 0.0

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


# ---------------------------------------------------------------------------
# 8. Main Orchestrator
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Swarm Adversarial Component Battle Lab")
    parser.add_argument("--battle", default="ALL", choices=["A", "B", "C", "D", "E", "ALL"])
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    t_start = time.perf_counter()
    panel = pd.read_parquet(TEST_DIR / "derived_data" / "panel_minute_floored_2024_2025.parquet")
    panel = augment_causal_weather(panel)
    stn_raw = pd.read_csv(TEST_DIR / "derived_data" / "station_continuous_features.csv", dtype={"station_id": str})

    winners_path = ARTIFACTS_DIR / "cv_winners.json"
    winners: dict[str, Any] = json.loads(winners_path.read_text()) if winners_path.is_file() else {}

    if args.battle in ("A", "ALL"):
        _, win_w = run_battle_A(max_workers=args.workers)
        winners["weather"] = win_w
        winners_path.write_text(json.dumps(winners, indent=2))

    if args.battle in ("B", "ALL"):
        win_w = winners.get("weather", {"rain": "R_B1a_tau4_k10_K3", "temp": "T_BSG_Humd_K3"})
        _, win_b = run_battle_B(win_w, max_workers=args.workers)
        winners["rhythm_event"] = win_b
        winners_path.write_text(json.dumps(winners, indent=2))

    if args.battle in ("C", "ALL"):
        win_w = winners.get("weather", {"rain": "R_B1a_tau4_k10_K3", "temp": "T_BSG_Humd_K3"})
        win_b = winners.get("rhythm_event", {"rhythm": "B3a_Fourier_H3_6reg", "event": "B6b_Localized2"})
        _, win_sp = run_battle_C(win_w, win_b, max_workers=args.workers)
        winners["spatial"] = win_sp
        winners_path.write_text(json.dumps(winners, indent=2))

    if args.battle in ("D", "ALL"):
        win_w = winners.get("weather", {"rain": "R_B1a_tau4_k10_K3", "temp": "T_BSG_Humd_K3"})
        win_b = winners.get("rhythm_event", {"rhythm": "B3a_Fourier_H3_6reg", "event": "B6b_Localized2"})
        win_sp = winners.get("spatial", "B4b_LowRank_r2")
        res_d = run_battle_D(panel, stn_raw, win_w, win_b, win_sp)
        # Extract CV-best recency halflife for Battle E
        d1 = res_d["d1"]
        p1_df = d1[d1["category"] == "Policy-Free Recency"]
        piv_p1 = p1_df.pivot(index="model", columns="side", values="CV24Q4_wRMSE")
        best_p1_nm = str((piv_p1 / piv_p1.min(axis=0)).mean(axis=1).idxmin())
        winners["best_recency_hl"] = float(best_p1_nm.replace("P1_Recency_hl", ""))
        winners_path.write_text(json.dumps(winners, indent=2))

    if args.battle in ("E", "ALL"):
        win_w = winners.get("weather", {"rain": "R_B1a_tau4_k10_K3", "temp": "T_BSG_Humd_K3"})
        win_b = winners.get("rhythm_event", {"rhythm": "B3a_Fourier_H3_6reg", "event": "B6b_Localized2"})
        best_hl = float(winners.get("best_recency_hl", 90.0))
        run_battle_E(panel, stn_raw, win_w, win_b, best_recency_hl=best_hl)

    print(f"\nAll requested battles ({args.battle}) finished in {time.perf_counter() - t_start:.1f}s.")
    print(f"Winners snapshot: {json.dumps(winners, indent=2)}")


if __name__ == "__main__":
    main()

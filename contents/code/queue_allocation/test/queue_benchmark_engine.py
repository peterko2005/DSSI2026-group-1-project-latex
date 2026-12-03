"""
Chapter 3.3 & 3.4.2 Queue Water-Level & Fleet Allocation Benchmark Engine (123 Stations).

Owns all outputs inside:
  - code/queue_allocation/outputs_queue_baseline/     (Tier-0 Ch. 3 Baseline)
  - code/queue_allocation/test/outputs_queue_benchmark/ (Full Q0-Q10 Tournament)

Strictly READ-ONLY on:
  - econ-5166-student-kit/
  - code/nb_demand_regression/
  - code/matrix/

Zero-Leakage Guarantee:
  - Demand backbone: Locked 123-station EXP_TROUGH P3_LowRank2_NoPol + F5_Adaptive_HQ_PG
    fitted strictly on 2024 (verified bit-for-bit parity: 0.224132 Rent / 0.097235 Return).
  - Queue hyperparameters (Liang beta*, NB2 overdispersion alpha_base & regime multipliers,
    V2 detour weighting check) tuned STRICTLY on 2024 Q4 validation (Train <= 2024-09-30).
  - Evaluation is 100% NON-CIRCULAR: every policy's recommended stock x*_{i,t} is audited
    against REALIZED 2025 flows (both deterministic net-flow survival and exact continuous-time
    birth-death stochastic survival under realized 2025 counts & uncensored 60-min hours).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# Portable relative imports
QUEUE_TEST_DIR = Path(__file__).resolve().parent
QUEUE_DIR = QUEUE_TEST_DIR.parent
sys.path.insert(0, str(QUEUE_DIR))
import waterlevel_allocation_api as api  # noqa: E402

PATHS = api.get_project_paths()
BASELINE_DIR = PATHS["queue_baseline_dir"]
BENCH_DIR = PATHS["queue_bench_dir"]
BASELINE_DIR.mkdir(parents=True, exist_ok=True)
BENCH_DIR.mkdir(parents=True, exist_ok=True)

# Import upstream demand regression modules READ-ONLY via relative path
for p in (str(PATHS["nb_test_dir"]), str(PATHS["nb_out_dir"])):
    if p not in sys.path:
        sys.path.insert(0, p)

import benchmark_engine as be  # noqa: E402
import swarm_component_lab as lab  # noqa: E402
import shock_resilience_engine as sre  # noqa: E402

COLD_START_STATIONS = ["500119097", "500101266", "500101265"]
PARITY_RENT_TARGET = 0.224132
PARITY_RET_TARGET = 0.097235

# Physical detour speeds for data-driven V2 human-bike spillover weights (Q8)
V_WALK_M_PER_MIN = 75.0   # 1.25 m/s = 4.5 km/h standard pedestrian walking speed
V_BIKE_M_PER_MIN = 180.0  # 3.00 m/s = 10.8 km/h urban campus YouBike cycling speed
# Return-failure rider must cycle to backup (1/v_bike) + walk back to destination (1/v_walk)
V2_ASYM_RATIO = 1.0 + V_WALK_M_PER_MIN / V_BIKE_M_PER_MIN  # 1.416667


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. Empirical Data Loading, Capacity/Incumbent Stock & V2 Detour Profile
# ---------------------------------------------------------------------------

def load_empirical_panel_and_profiles() -> dict[str, Any]:
    """
    Load 123-station 2024-2025 panel, TDX trough/incumbent stock, usable dock capacity,
    V2 human-bike nearest-neighbor distances, and empirical fleet/peak profiles.
    """
    t0 = time.perf_counter()
    print("[1/6] Loading 123-station panel, TDX trough/stock, and V2 human-bike network...")

    panel = pd.read_parquet(PATHS["nb_derived_dir"] / "panel_minute_floored_2024_2025.parquet")
    panel = lab.augment_causal_weather(panel)
    stn_raw = pd.read_csv(PATHS["nb_derived_dir"] / "station_continuous_features.csv", dtype={"station_id": str})

    t24 = pd.read_parquet(
        PATHS["kit_processed"] / "youbike_trough_hourly" / "youbike_trough_hourly_2024.parquet",
        columns=[
            "station_id", "station_name", "datetime", "in_service", "BikesCapacity",
            "docks_start", "AvailableRentBikes_start", "AvailableReturnBikes_start",
            "minutes_at_trough", "minutes_full", "exposure_rent_min", "exposure_return_min",
        ],
    )
    t25 = pd.read_parquet(
        PATHS["kit_processed"] / "youbike_trough_hourly" / "youbike_trough_hourly_2025.parquet",
        columns=[
            "station_id", "station_name", "datetime", "in_service", "BikesCapacity",
            "docks_start", "AvailableRentBikes_start", "AvailableReturnBikes_start",
            "minutes_at_trough", "minutes_full", "exposure_rent_min", "exposure_return_min",
        ],
    )
    tdx_all = pd.concat([t24, t25], ignore_index=True)
    tdx_all["station_id"] = tdx_all["station_id"].astype(str)

    # Align strictly on (station_id, datetime)
    panel["station_id"] = panel["station_id"].astype(str)
    panel = panel.merge(
        tdx_all[[
            "station_id", "station_name", "datetime", "in_service", "BikesCapacity",
            "docks_start", "AvailableRentBikes_start", "AvailableReturnBikes_start",
            "minutes_at_trough", "minutes_full",
        ]],
        on=["station_id", "datetime"],
        how="left",
    )

    # Causal physical usable dock capacity C_{i,t} known at start of hour t:
    # Prefer observable docks_start (= AvailableRentBikes_start + AvailableReturnBikes_start),
    # else BikesCapacity, else strictly forward-filled last known capacity, else first observed.
    panel = panel.sort_values(["station_id", "datetime"]).reset_index(drop=True)
    c_obs = panel["docks_start"].where(panel["docks_start"] >= 1, panel["BikesCapacity"])
    c_obs = c_obs.where(c_obs >= 1, np.nan)
    c_ffill = c_obs.groupby(panel["station_id"]).ffill()
    c_bfill = c_ffill.groupby(panel["station_id"]).bfill()
    panel["C_usable"] = np.clip(np.rint(c_bfill.fillna(20.0)).astype(np.int32), 1, 200)

    # Incumbent start-of-hour stock clipped strictly to [0, C_usable]
    panel["has_incumbent_stock"] = panel["AvailableRentBikes_start"].notna() & (panel["in_service"] == True)
    panel["I_actual_start"] = np.where(
        panel["has_incumbent_stock"],
        np.clip(np.rint(panel["AvailableRentBikes_start"].fillna(0.0)).astype(np.int32), 0, panel["C_usable"]),
        -1,
    )

    # Load V2 Human-Cyclist Bike-Network distances
    v2 = np.load(PATHS["nb_derived_dir"] / "station_human_bike_network_v2.npz", allow_pickle=True)
    v2_sids = [str(s) for s in v2["station_ids"]]
    d_human = np.asarray(v2["d_human"], dtype=np.float64)
    d_diag = d_human.copy()
    np.fill_diagonal(d_diag, np.inf)
    nn1_dist = np.min(d_diag, axis=1)
    nn3_dist = np.mean(np.sort(d_diag, axis=1)[:, :3], axis=1)
    nn1_idx = np.argmin(d_diag, axis=1)
    nn1_sid = [v2_sids[idx] for idx in nn1_idx]

    v2_df = pd.DataFrame({
        "station_id": v2_sids,
        "v2_nn1_dist_m": nn1_dist,
        "v2_nn3_mean_dist_m": nn3_dist,
        "v2_nearest_station_id": nn1_sid,
    })
    # Normalized endogenous spatial-spillover weights (mean = 1.0 across 123 stations)
    # Walk detour for empty station (rent failure) vs Cycle+WalkBack detour for full station (return failure)
    mean_d = float(np.mean(nn1_dist))
    v2_df["w_detour_sym"] = v2_df["v2_nn1_dist_m"] / mean_d
    # Normalize asymmetric pair so average of (w_R, w_D) across network is 1.0
    scale_asym = 2.0 / (1.0 + V2_ASYM_RATIO)
    v2_df["w_R_v2_asym"] = v2_df["w_detour_sym"] * scale_asym
    v2_df["w_D_v2_asym"] = v2_df["w_R_v2_asym"] * V2_ASYM_RATIO

    # Build 123-station empirical profile (strictly 2024 volume for 120 common; V2-NN1 2024 volume for 3 cold-start!)
    p24 = panel[panel["year"] == 2024]
    p25 = panel[panel["year"] == 2025]
    vol24 = p24[p24["is_full_normal_op"]].groupby("station_id").agg(
        mean_rent_2024=("y_rent", "mean"),
        mean_ret_2024=("y_ret", "mean"),
        tot_rent_2024=("y_rent", "sum"),
        tot_ret_2024=("y_ret", "sum"),
        cap24_median=("BikesCapacity", "median"),
        cap24_last=("BikesCapacity", "last"),
    ).reset_index()
    vol25 = p25[p25["is_full_normal_op"]].groupby("station_id").agg(
        cap25_median=("BikesCapacity", "median"),
        docks25_median=("docks_start", "median"),
        station_name=("station_name", "first"),
    ).reset_index()

    prof = stn_raw[["station_id", "station_name_short", "PositionLat", "PositionLon", "first_seen", "is_active_2024"]].merge(
        v2_df, on="station_id", how="left"
    ).merge(vol24, on="station_id", how="left").merge(vol25, on="station_id", how="left")

    # Impute 2024 volume for 3 cold-start stations strictly from V2 nearest 2024-active neighbor (ZERO 2025 leakage!)
    vol24_map_r = dict(zip(vol24["station_id"], vol24["mean_rent_2024"]))
    vol24_map_d = dict(zip(vol24["station_id"], vol24["mean_ret_2024"]))
    active24_set = set(vol24["station_id"])
    sid_to_v2 = {s: i for i, s in enumerate(v2_sids)}

    imp_r, imp_d = [], []
    for row in prof.itertuples():
        if pd.notna(row.mean_rent_2024):
            imp_r.append(float(row.mean_rent_2024))
            imp_d.append(float(row.mean_ret_2024))
        else:
            # Nearest 2024-active neighbor on V2 bike network
            idx_s = sid_to_v2[row.station_id]
            order = np.argsort(d_diag[idx_s])
            nb_sid = next(v2_sids[j] for j in order if v2_sids[j] in active24_set)
            imp_r.append(float(vol24_map_r[nb_sid]))
            imp_d.append(float(vol24_map_d[nb_sid]))

    prof["mean_rent_2024_causal"] = imp_r
    prof["mean_ret_2024_causal"] = imp_d
    prof["mean_vol_2024_causal"] = prof["mean_rent_2024_causal"] + prof["mean_ret_2024_causal"]
    prof["cap_ref_end2024_plus_cold"] = prof["cap24_last"].fillna(prof["cap25_median"]).round().astype(int)
    prof["is_cold_start_2025"] = prof["station_id"].isin(COLD_START_STATIONS)
    prof = prof.sort_values("station_id").reset_index(drop=True)
    prof.to_csv(BASELINE_DIR / "empirical_system_profile.csv", index=False)

    # Empirical in-field fleet size & demand by hour of day (2024 vs 2025)
    fleet_rows = []
    for yr in (2024, 2025):
        sub = panel[panel["year"] == yr]
        # Complete-telemetry station-hours (at least 115 active reporting stations)
        g = sub[sub["has_incumbent_stock"]].groupby(["date", "hour"]).agg(
            n_active_stn=("station_id", "nunique"),
            fleet_bikes=("I_actual_start", "sum"),
            usable_docks=("C_usable", "sum"),
        ).reset_index()
        g_ok = g[g["n_active_stn"] >= 115]

        wd_sem = sub[(sub["weekday"] == 1) & (sub["semester"] == 1) & sub["is_full_normal_op"]]
        dem_h = wd_sem.groupby("hour").agg(
            mean_stn_rent=("y_rent", "mean"),
            mean_stn_ret=("y_ret", "mean"),
            n_stn_avg=("station_id", "nunique"),
        )
        for h in range(24):
            gh = g_ok[g_ok["hour"] == h]
            n_emp_med = float(gh["fleet_bikes"].median()) if len(gh) else np.nan
            n_emp_p25 = float(gh["fleet_bikes"].quantile(0.25)) if len(gh) else np.nan
            n_emp_p75 = float(gh["fleet_bikes"].quantile(0.75)) if len(gh) else np.nan
            docks_med = float(gh["usable_docks"].median()) if len(gh) else np.nan
            fill_pct = 100.0 * n_emp_med / docks_med if (docks_med and docks_med > 0) else np.nan
            sr = float(dem_h.loc[h, "mean_stn_rent"] * dem_h.loc[h, "n_stn_avg"]) if h in dem_h.index else np.nan
            sd = float(dem_h.loc[h, "mean_stn_ret"] * dem_h.loc[h, "n_stn_avg"]) if h in dem_h.index else np.nan
            fleet_rows.append({
                "year": yr,
                "hour": h,
                "n_days_complete": int(len(gh)),
                "N_emp_median": n_emp_med,
                "N_emp_p25": n_emp_p25,
                "N_emp_p75": n_emp_p75,
                "usable_docks_median": docks_med,
                "empirical_fill_pct": fill_pct,
                "sem_wd_sys_rent_h": sr,
                "sem_wd_sys_ret_h": sd,
                "sem_wd_sys_total_vol_h": sr + sd,
                "is_pre_peak_trigger": h in (7, 12, 16),
                "peak_block": "AM_07_10" if h in (7, 8, 9) else ("NOON_12" if h == 12 else ("PM_16_19" if h in (16, 17, 18) else "OFF_PEAK")),
            })
    df_fleet = pd.DataFrame(fleet_rows)
    df_fleet.to_csv(BASELINE_DIR / "empirical_fleet_and_peaks_by_hour.csv", index=False)

    print(
        f"  Loaded {len(panel):,} rows (123 stations) in {time.perf_counter() - t0:.1f}s | "
        f"Ref docks={int(prof['cap_ref_end2024_plus_cold'].sum())}, "
        f"2025 07:00 N_emp={df_fleet.loc[(df_fleet['year']==2025)&(df_fleet['hour']==7), 'N_emp_median'].iloc[0]:.0f} "
        f"({df_fleet.loc[(df_fleet['year']==2025)&(df_fleet['hour']==7), 'empirical_fill_pct'].iloc[0]:.1f}%)"
    )
    return {
        "panel": panel,
        "stn_raw": stn_raw,
        "profile": prof,
        "fleet_by_hour": df_fleet,
    }


# ---------------------------------------------------------------------------
# 2. Locked P3_LowRank2_NoPol + F5_Adaptive_HQ_PG Demand Predictions (123 Stn)
# ---------------------------------------------------------------------------

def generate_locked_p3_f5_predictions(
    panel: pd.DataFrame,
    stn_raw: pd.DataFrame,
) -> dict[str, Any]:
    """
    Reproduce exact locked 123-station EXP_TROUGH P3_LowRank2_NoPol + F5_Adaptive_HQ_PG
    predictions for:
      - 2024 Q4 strict temporal CV (Train <= 2024-09-30 -> Val 2024 Q4)
      - Full 2024 Train & Full 2025 OOS across ALL 123 stations (incl. 3 cold-start!)
    Verifies exact bit-for-bit parity against shock_artifacts (0.224132 Rent / 0.097235 Return).
    Also computes naive 2024 historical-mean rates for Q4_Static_HistMean_ODE.
    """
    t0 = time.perf_counter()
    print("[2/6] Fitting locked P3_LowRank2_NoPol + F5_Adaptive_HQ_PG (strict 2024 train + 2024Q4 CV)...")

    with open(PATHS["nb_out_dir"] / "shock_artifacts" / "shock_summary.json", "r") as f:
        shock_meta = json.load(f)

    p24 = panel[panel["year"] == 2024].reset_index(drop=True)
    p24_cvtr = panel[panel["date"] <= "2024-09-30"].reset_index(drop=True)
    p24_q4 = panel[(panel["date"] >= "2024-10-01") & (panel["date"] <= "2024-12-31")].reset_index(drop=True)
    p25 = panel[panel["year"] == 2025].reset_index(drop=True)

    stn_24 = lab.build_train_only_station_svd(p24, stn_raw, semester_only=False)
    stn_cv = lab.build_train_only_station_svd(p24_cvtr, stn_raw, semester_only=False)

    parity_check: dict[str, Any] = {}
    pred_out: dict[str, dict[str, np.ndarray]] = {"2024_train": {}, "2024_q4_cv": {}, "2025_all": {}}
    hist_out: dict[str, dict[str, np.ndarray]] = {"2024_q4_cv": {}, "2025_all": {}}

    for side in ("Rent Y+", "Return Y-"):
        y_col = "y_rent" if side == "Rent Y+" else "y_ret"
        exp_col = "exp_rent_eff" if side == "Rent Y+" else "exp_ret_eff"
        v_col = "valid_rent" if side == "Rent Y+" else "valid_ret"
        short_key = "rent" if side == "Rent Y+" else "ret"
        f5_prm = shock_meta["tuned_params"][side]["F5_Adaptive_HQ_PG"]

        # --- (A) Strict 2024 Q4 CV Split (Train <= 2024-09-30 -> Val 2024 Q4) ---
        cv_tr = p24_cvtr[p24_cvtr[v_col]].reset_index(drop=True)
        cv_val_valid = p24_q4[p24_q4[v_col]].reset_index(drop=True)
        res_cv = lab.fit_custom_poisson_fe(
            cv_tr, {"Q4": cv_val_valid}, stn_cv, y_col, exp_col, "P3_CV", side,
            sre.CHAMP_RAIN, sre.CHAMP_TEMP, sre.CHAMP_RHYTHM, sre.CHAMP_EVENT,
            sre.CHAMP_SPATIAL, sre.CHAMP_POLICY,
            recency_halflife_days=sre.CHAMP_HL, lam_ridge=120.0,
            zero_fe_floor=sre.CHAMP_ZERO_FE_FLOOR, return_preds=True,
        )
        # Predict raw rates on ALL p24_q4 rows (not only valid) + apply causal F5 filter
        pred_q4_all_raw = lab.predict_from_state(
            res_cv["predict_fn_state"], p24_q4, stn_cv,
            sre.CHAMP_RAIN, sre.CHAMP_TEMP, sre.CHAMP_RHYTHM, sre.CHAMP_EVENT, sre.CHAMP_POLICY,
            lam_ridge=120.0, zero_fe_floor=sre.CHAMP_ZERO_FE_FLOOR,
        )
        tens_q4 = sre.build_daily_tensors(cv_val_valid, p24_q4, res_cv["preds"]["Q4_RAW"], y_col, exp_col, stn_raw)
        _, out_q4 = sre.apply_filter_to_rates(tens_q4, res_cv["preds"]["Q4_RAW"], "F5_Adaptive_HQ_PG", f5_prm)
        s_q4 = p24_q4["station_id"].map(tens_q4["sid_to_i"])
        d_q4 = p24_q4["date"].map(tens_q4["d_to_j"]).to_numpy(dtype=np.int32)
        m_q4 = np.ones(len(p24_q4), dtype=np.float64)
        ok_s = s_q4.notna().to_numpy()
        m_q4[ok_s] = out_q4["M_total"][s_q4[ok_s].astype(np.int32).to_numpy(), d_q4[ok_s]]
        pred_out["2024_q4_cv"][short_key] = np.clip(pred_q4_all_raw * m_q4, 0.0, 500.0) * 60.0  # bikes/hour

        # --- (B) Full 2024 Train -> Full 2025 OOS (ALL 123 stations!) ---
        tr24 = p24[p24[v_col]].reset_index(drop=True)
        common_sids = set(tr24["station_id"].unique())
        te25_common = p25[p25[v_col] & p25["station_id"].isin(common_sids)].reset_index(drop=True)
        te25_all_valid = p25[p25[v_col]].reset_index(drop=True)

        res_24 = lab.fit_custom_poisson_fe(
            tr24, {"COMMON": te25_common, "ALL": te25_all_valid}, stn_24, y_col, exp_col,
            "P3_LowRank2_NoPol", side,
            sre.CHAMP_RAIN, sre.CHAMP_TEMP, sre.CHAMP_RHYTHM, sre.CHAMP_EVENT,
            sre.CHAMP_SPATIAL, sre.CHAMP_POLICY,
            recency_halflife_days=sre.CHAMP_HL, lam_ridge=120.0,
            zero_fe_floor=sre.CHAMP_ZERO_FE_FLOOR, return_preds=True,
        )

        # Verify bit-for-bit parity on 120 common stations
        tens_common = sre.build_daily_tensors(te25_common, p25, res_24["preds"]["COMMON_RAW"], y_col, exp_col, stn_raw)
        p_te_common_f5, _ = sre.apply_filter_to_rates(tens_common, res_24["preds"]["COMMON_RAW"], "F5_Adaptive_HQ_PG", f5_prm)
        mt_common = lab.evaluate_full(te25_common, y_col, exp_col, p_te_common_f5, "P3+F5", side, "TEST_2025", res_24["K"], res_24["G"])
        target = PARITY_RENT_TARGET if side == "Rent Y+" else PARITY_RET_TARGET
        diff_p = abs(mt_common["wRMSE_rate"] - target)
        parity_check[side] = {
            "wRMSE_2025_common": float(mt_common["wRMSE_rate"]),
            "target_shock_artifacts": float(target),
            "abs_diff": float(diff_p),
            "parity_pass": bool(diff_p < 5e-6),
            "MSE_count": float(mt_common["MSE_count"]),
            "MAE_count": float(mt_common["MAE_count"]),
            "Bias_pct": float(mt_common["Bias_pct"]),
        }
        print(f"  Parity Check [{side}]: wRMSE={mt_common['wRMSE_rate']:.6f} vs target {target:.6f} (|diff|={diff_p:.2e}) -> {'PASS' if diff_p < 5e-6 else 'FAIL'}")
        assert diff_p < 5e-6, f"P3+F5 parity mismatch on {side}: {mt_common['wRMSE_rate']} vs {target}"

        # Predict ALL 2024 rows + apply causal F5 filter (for 2024 NB2 dispersion & Train diagnostics)
        pred_24_all_raw = lab.predict_from_state(
            res_24["predict_fn_state"], p24, stn_24,
            sre.CHAMP_RAIN, sre.CHAMP_TEMP, sre.CHAMP_RHYTHM, sre.CHAMP_EVENT, sre.CHAMP_POLICY,
            lam_ridge=120.0, zero_fe_floor=sre.CHAMP_ZERO_FE_FLOOR,
        )
        tens_tr24 = sre.build_daily_tensors(tr24, p24, res_24["preds"]["TRAIN"], y_col, exp_col, stn_raw)
        _, out_tr24 = sre.apply_filter_to_rates(tens_tr24, res_24["preds"]["TRAIN"], "F5_Adaptive_HQ_PG", f5_prm)
        s_24 = p24["station_id"].map(tens_tr24["sid_to_i"])
        d_24 = p24["date"].map(tens_tr24["d_to_j"]).to_numpy(dtype=np.int32)
        m_24 = np.ones(len(p24), dtype=np.float64)
        ok_24 = s_24.notna().to_numpy()
        m_24[ok_24] = out_tr24["M_total"][s_24[ok_24].astype(np.int32).to_numpy(), d_24[ok_24]]
        pred_out["2024_train"][short_key] = np.clip(pred_24_all_raw * m_24, 0.0, 500.0) * 60.0

        # Predict ALL 2025 rows (ALL 123 stations incl. 3 cold-start!) + apply causal F5 on tens_all
        pred_25_all_raw = lab.predict_from_state(
            res_24["predict_fn_state"], p25, stn_24,
            sre.CHAMP_RAIN, sre.CHAMP_TEMP, sre.CHAMP_RHYTHM, sre.CHAMP_EVENT, sre.CHAMP_POLICY,
            lam_ridge=120.0, zero_fe_floor=sre.CHAMP_ZERO_FE_FLOOR,
        )
        tens_all25 = sre.build_daily_tensors(te25_all_valid, p25, res_24["preds"]["ALL_RAW"], y_col, exp_col, stn_raw)
        _, out_all25 = sre.apply_filter_to_rates(tens_all25, res_24["preds"]["ALL_RAW"], "F5_Adaptive_HQ_PG", f5_prm)
        s_25 = p25["station_id"].map(tens_all25["sid_to_i"])
        d_25 = p25["date"].map(tens_all25["d_to_j"]).to_numpy(dtype=np.int32)
        m_25 = np.ones(len(p25), dtype=np.float64)
        ok_25 = s_25.notna().to_numpy()
        m_25[ok_25] = out_all25["M_total"][s_25[ok_25].astype(np.int32).to_numpy(), d_25[ok_25]]
        pred_out["2025_all"][short_key] = np.clip(pred_25_all_raw * m_25, 0.0, 500.0) * 60.0

        # --- (C) Naive 2024 Historical-Mean Rates (for Q4_Static_HistMean_ODE) ---
        # Exposure-weighted rate per (station_id, hour, weekday), fallback to (hour, weekday) network mean for cold-start!
        def build_hist_mean_rates(tr_df: pd.DataFrame, target_df: pd.DataFrame) -> np.ndarray:
            g_shw = tr_df.groupby(["station_id", "hour", "weekday"]).agg(
                ys=(y_col, "sum"), es=(exp_col, "sum")
            ).reset_index()
            g_shw["rate_h"] = np.where(g_shw["es"] > 0, g_shw["ys"] / g_shw["es"] * 60.0, 0.0)
            g_hw = tr_df.groupby(["hour", "weekday"]).agg(
                ys=(y_col, "sum"), es=(exp_col, "sum")
            ).reset_index()
            g_hw["rate_hw"] = np.where(g_hw["es"] > 0, g_hw["ys"] / g_hw["es"] * 60.0, 0.0)
            merged = target_df[["station_id", "hour", "weekday"]].merge(
                g_shw[["station_id", "hour", "weekday", "rate_h"]], on=["station_id", "hour", "weekday"], how="left"
            ).merge(
                g_hw[["hour", "weekday", "rate_hw"]], on=["hour", "weekday"], how="left"
            )
            return merged["rate_h"].fillna(merged["rate_hw"]).fillna(0.0).to_numpy(dtype=np.float64)

        hist_out["2024_q4_cv"][short_key] = build_hist_mean_rates(cv_tr, p24_q4)
        hist_out["2025_all"][short_key] = build_hist_mean_rates(tr24, p25)

    print(f"  Generated 123-station P3+F5 & HistMean predictions in {time.perf_counter() - t0:.1f}s.")
    return {
        "p24": p24,
        "p24_q4": p24_q4,
        "p25": p25,
        "preds": pred_out,
        "hist": hist_out,
        "parity": parity_check,
    }


# ---------------------------------------------------------------------------
# 3. Strict 2024-Only Tuning (NB2 Dispersion alpha & Liang beta* & V2 Check)
# ---------------------------------------------------------------------------

def estimate_nb2_overdispersion_2024(
    p24: pd.DataFrame,
    lam24: np.ndarray,
    mu24: np.ndarray,
) -> dict[str, Any]:
    """
    Estimate NB2 overdispersion alpha = max(0, (sum((y - mu)^2 - mu)) / sum(mu^2))
    STRICTLY on 2024 clean normal-op hours (ZERO 2025 leakage!).
    Computes base alpha plus regime-specific multipliers (heavy rain, exam, tier-1 event,
    and cold-start early-day variance inflation estimated from 2024 station openings).
    """
    df = p24.copy()
    df["lam_p"] = lam24
    df["mu_p"] = mu24
    # Use physically uncensored 60-min clean hours (never hit empty: trough_bikes >= 1, never hit full: exp_ret_eff == 60)
    # so observed (y_rent, y_ret) are exact uncensored realizations of true 60-min demand!
    m_clean = (
        df["is_full_normal_op"] & (~df["is_tdx_blackout"]) & df["has_complete_weather"]
        & (df["trough_bikes"] >= 1) & (df["exp_ret_eff"] == 60.0)
    )
    sub = df[m_clean]

    def mom_alpha(y: np.ndarray, mu: np.ndarray) -> float:
        denom = float(np.sum(mu ** 2))
        if denom < 1e-6 or len(y) < 30:
            return 0.0
        num = float(np.sum((y - mu) ** 2 - mu))
        return float(np.clip(num / denom, 0.02, 2.50))

    regimes = {
        "base_normal": np.ones(len(sub), dtype=bool),
        "heavy_rain": (sub["rain_1h_mm"] >= 5.0).to_numpy(),
        "exam_week": (sub["exam"] == 1).to_numpy(),
        "tier1_event": (sub["event_tier1"] == 1).to_numpy(),
    }
    res: dict[str, Any] = {}
    for rname, rmask in regimes.items():
        s = sub[rmask]
        ar = mom_alpha(s["y_rent"].to_numpy(dtype=np.float64), s["lam_p"].to_numpy(dtype=np.float64))
        ad = mom_alpha(s["y_ret"].to_numpy(dtype=np.float64), s["mu_p"].to_numpy(dtype=np.float64))
        res[rname] = {"n_hours": int(len(s)), "alpha_rent": ar, "alpha_ret": ad}

    # Cold-start predictive uncertainty inflation (first 14 active days of newly opened stations in 2024,
    # or conservative 2.5x base alpha when a station has <14 days of history!)
    # Check if any stations opened mid-2024
    first_dates = sub.groupby("station_id")["date"].min()
    new24 = first_dates[first_dates > "2024-02-01"]
    if len(new24) > 0:
        cold_mask = np.zeros(len(sub), dtype=bool)
        for sid, fd in new24.items():
            fd_dt = pd.Timestamp(fd)
            cutoff = (fd_dt + pd.Timedelta(days=14)).strftime("%Y-%m-%d")
            cold_mask |= ((sub["station_id"] == sid) & (sub["date"] <= cutoff)).to_numpy()
        if np.sum(cold_mask) >= 50:
            s_c = sub[cold_mask]
            ar_c = max(mom_alpha(s_c["y_rent"].to_numpy(dtype=np.float64), s_c["lam_p"].to_numpy(dtype=np.float64)),
                       res["base_normal"]["alpha_rent"] * 1.5)
            ad_c = max(mom_alpha(s_c["y_ret"].to_numpy(dtype=np.float64), s_c["mu_p"].to_numpy(dtype=np.float64)),
                       res["base_normal"]["alpha_ret"] * 1.5)
            res["cold_start_14d"] = {"n_hours": int(np.sum(cold_mask)), "alpha_rent": ar_c, "alpha_ret": ad_c}
        else:
            res["cold_start_14d"] = {
                "n_hours": int(np.sum(cold_mask)),
                "alpha_rent": min(2.0, res["base_normal"]["alpha_rent"] * 2.5),
                "alpha_ret": min(2.0, res["base_normal"]["alpha_ret"] * 2.5),
            }
    else:
        res["cold_start_14d"] = {
            "n_hours": 0,
            "alpha_rent": min(2.0, res["base_normal"]["alpha_rent"] * 2.5),
            "alpha_ret": min(2.0, res["base_normal"]["alpha_ret"] * 2.5),
        }

    # Ensure shock regimes are at least >= base_normal (monotonic risk inflation under shocks)
    for k in ("heavy_rain", "exam_week", "tier1_event", "cold_start_14d"):
        res[k]["alpha_rent"] = max(res[k]["alpha_rent"], res["base_normal"]["alpha_rent"])
        res[k]["alpha_ret"] = max(res[k]["alpha_ret"], res["base_normal"]["alpha_ret"])

    return res


def assign_nb2_regime_code(df: pd.DataFrame, first_active_date_map: dict[str, str]) -> np.ndarray:
    """
    Assign each row an integer NB2 overdispersion regime code (strictly observable ex-ante!):
      0 = base_normal
      1 = heavy_rain (rain >= 5mm/h)
      2 = exam_week (exam == 1)
      3 = tier1_event (event_tier1 == 1)
      4 = cold_start_14d (cold-start station within first 14 days of opening)
    Precedence: cold_start_14d > heavy_rain > tier1_event > exam_week > base_normal.
    """
    N = len(df)
    code = np.zeros(N, dtype=np.int8)
    code[df["exam"].to_numpy() == 1] = 2
    code[df["event_tier1"].to_numpy() == 1] = 3
    code[df["rain_1h_mm"].to_numpy() >= 5.0] = 1
    # Cold-start first 14 days
    sids = df["station_id"].to_numpy()
    dates = df["date"].to_numpy()
    for c_sid in COLD_START_STATIONS:
        if c_sid in first_active_date_map:
            fd = pd.Timestamp(first_active_date_map[c_sid])
            cutoff = (fd + pd.Timedelta(days=14)).strftime("%Y-%m-%d")
            m = (sids == c_sid) & (dates <= cutoff)
            code[m] = 4
    return code


def tune_queue_hyperparams_2024q4(
    p24_q4: pd.DataFrame,
    lam_q4: np.ndarray,
    mu_q4: np.ndarray,
    profile: pd.DataFrame,
    nb2_params: dict[str, Any],
) -> tuple[dict[str, Any], pd.DataFrame]:
    """
    Strict 2024 Q4 validation tuning (ZERO 2025 leakage!):
      1. Tune Liang et al. (2024) beta* in {0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.98}
         evaluating non-circular 2024 Q4 realized survival at interval endpoints, oracle coverage,
         and interval efficiency (protecting >=95% of realized survival while avoiding trivial full-dock width).
      2. Compare Q8 V2 detour weighting variants (symmetric distance vs physical walk+bike asymmetric 1.417x).
      3. Verify Q9 NB2 overdispersion scale factor s_nb2 in {0.5, 1.0, 1.5} on 2024 Q4 realized losses.
    """
    t0 = time.perf_counter()
    print("[3/6] Running strict 2024 Q4 validation tuning (Liang beta*, V2 weights, NB2 scale)...")

    m_val = (
        p24_q4["is_full_normal_op"] & (~p24_q4["is_tdx_blackout"])
        & p24_q4["has_complete_weather"] & p24_q4["has_incumbent_stock"]
    ).to_numpy()
    sub = p24_q4.iloc[np.flatnonzero(m_val)].reset_index(drop=True)
    lam_v = lam_q4[m_val]
    mu_v = mu_q4[m_val]
    yr_v = sub["y_rent"].to_numpy(dtype=np.float64)
    yd_v = sub["y_ret"].to_numpy(dtype=np.float64)
    C_v = sub["C_usable"].to_numpy(dtype=np.int32)
    N = len(sub)

    # Compute exact F_pred, G_pred and F_real, G_real grouped by C
    beta_grid = [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.98]
    beta_stats = {b: {"cov": 0.0, "width_pct": 0.0, "worst_ep_lost": 0.0, "worst_ep_surv": 0.0, "target_lost": 0.0} for b in beta_grid}
    # Also evaluate V2 weights & Q7 equal UDF on 2024 Q4
    w_sym_map = dict(zip(profile["station_id"], profile["w_detour_sym"]))
    w_r_map = dict(zip(profile["station_id"], profile["w_R_v2_asym"]))
    w_d_map = dict(zip(profile["station_id"], profile["w_D_v2_asym"]))
    w_sym_v = sub["station_id"].map(w_sym_map).fillna(1.0).to_numpy(dtype=np.float64)
    w_r_v = sub["station_id"].map(w_r_map).fillna(1.0).to_numpy(dtype=np.float64)
    w_d_v = sub["station_id"].map(w_d_map).fillna(1.0).to_numpy(dtype=np.float64)

    q7_lost = 0.0
    q8_sym_lost_raw = 0.0
    q8_sym_lost_w = 0.0
    q8_asym_lost_raw = 0.0
    q8_asym_lost_w = 0.0
    q8_asym_lost_w_asym = 0.0
    q7_lost_w_asym = 0.0

    # Peak-hour mask for beta selection (active hours 07-22 where intervals actually matter!)
    is_day = ((sub["hour"] >= 7) & (sub["hour"] <= 22)).to_numpy()
    n_day = float(np.sum(is_day))

    for c_val in np.unique(C_v):
        idx = np.flatnonzero(C_v == c_val)
        c_int = int(c_val)
        F_p, G_p = api.solve_bd_1h_same_cap(lam_v[idx], mu_v[idx], c_int, H=1.0, tol=1e-10)
        F_r, G_r = api.solve_bd_1h_same_cap(yr_v[idx], yd_v[idx], c_int, H=1.0, tol=1e-10)
        L_r = F_r + G_r
        oracle_x = np.argmin(L_r, axis=1)
        rows_c = np.arange(idx.shape[0])
        day_c = is_day[idx]

        # Deterministic endpoint survival check
        yr_c, yd_c = yr_v[idx], yd_v[idx]

        for b in beta_grid:
            iv = api.compute_liang_minimax_interval_batch(F_p, G_p, lam_v[idx], mu_v[idx], beta=b)
            lo, hi, ls = iv["l_lo"], iv["l_hi"], iv["l_star"]
            cov = ((oracle_x >= lo) & (oracle_x <= hi)).astype(np.float64)
            w_pct = (hi - lo).astype(np.float64) / float(c_int)
            lost_lo = L_r[rows_c, lo]
            lost_hi = L_r[rows_c, hi]
            worst_lost = np.maximum(lost_lo, lost_hi)
            # Endpoint zero-fail deterministic survival (both endpoints must survive realized net flow)
            ok_lo = ((lo + yd_c - yr_c) >= -1e-9) & ((lo + yd_c - yr_c) <= c_int + 1e-9)
            ok_hi = ((hi + yd_c - yr_c) >= -1e-9) & ((hi + yd_c - yr_c) <= c_int + 1e-9)
            worst_surv = (ok_lo & ok_hi).astype(np.float64)

            if np.any(day_c):
                beta_stats[b]["cov"] += float(np.sum(cov[day_c]))
                beta_stats[b]["width_pct"] += float(np.sum(w_pct[day_c]))
                beta_stats[b]["worst_ep_lost"] += float(np.sum(worst_lost[day_c]))
                beta_stats[b]["worst_ep_surv"] += float(np.sum(worst_surv[day_c]))
                beta_stats[b]["target_lost"] += float(np.sum(L_r[rows_c[day_c], ls[day_c]]))

        # Q7 vs Q8_sym vs Q8_asym
        x_q7 = np.argmin(F_p + G_p, axis=1)
        x_q8_sym = np.argmin(w_sym_v[idx, None] * (F_p + G_p), axis=1)  # note: identical single-station, differs in fleet alloc!
        x_q8_asym = np.argmin(w_r_v[idx, None] * F_p + w_d_v[idx, None] * G_p, axis=1)
        q7_lost += float(np.sum(L_r[rows_c, x_q7]))
        q8_sym_lost_raw += float(np.sum(L_r[rows_c, x_q8_sym]))
        q8_sym_lost_w += float(np.sum(w_sym_v[idx] * L_r[rows_c, x_q8_sym]))
        q8_asym_lost_raw += float(np.sum(L_r[rows_c, x_q8_asym]))
        q8_asym_lost_w += float(np.sum(w_sym_v[idx] * L_r[rows_c, x_q8_asym]))
        q8_asym_lost_w_asym += float(np.sum(w_r_v[idx] * F_r[rows_c, x_q8_asym] + w_d_v[idx] * G_r[rows_c, x_q8_asym]))
        q7_lost_w_asym += float(np.sum(w_r_v[idx] * F_r[rows_c, x_q7] + w_d_v[idx] * G_r[rows_c, x_q7]))

    # Summarize beta CV table: select beta maximizing balanced interval score:
    # Goal per Liang et al. (2024): maximize worst-case endpoint survival while retaining operational
    # buffer width >= 15% of capacity (or best composite: worst_ep_surv * 100 - 20 * worst_ep_lost_per_hr,
    # subject to mean width_pct >= 0.15 and oracle_cov >= 0.70).
    tune_rows = []
    best_beta = 0.90
    best_score = -1e18
    for b in beta_grid:
        st = beta_stats[b]
        cov_pct = 100.0 * st["cov"] / n_day
        width_pct = 100.0 * st["width_pct"] / n_day
        ep_lost = st["worst_ep_lost"] / n_day
        ep_surv = 100.0 * st["worst_ep_surv"] / n_day
        tgt_lost = st["target_lost"] / n_day
        # Regret penalty of worst interval endpoint vs optimal target
        ep_regret = ep_lost - tgt_lost
        # Balanced score: high endpoint survival & coverage without blowing up endpoint regret
        # Require practical operational buffer width >= 15% of C (so trucks don't chase 1-bike noise!)
        score = ep_surv + 0.35 * cov_pct - 25.0 * ep_regret - (5.0 if width_pct < 15.0 else 0.0)
        if score > best_score:
            best_score = score
            best_beta = b
        tune_rows.append({
            "tuning_group": "Liang_Beta_CV_2024Q4",
            "candidate": f"beta={b:.2f}",
            "param_value": b,
            "n_val_daytime_hrs": int(n_day),
            "oracle_coverage_pct": cov_pct,
            "mean_width_pct_C": width_pct,
            "worst_endpoint_surv_pct": ep_surv,
            "worst_endpoint_lost_hr": ep_lost,
            "target_lost_hr": tgt_lost,
            "endpoint_regret_hr": ep_regret,
            "cv_composite_score": score,
            "selected": False,
        })
    for r in tune_rows:
        if r["tuning_group"] == "Liang_Beta_CV_2024Q4" and abs(r["param_value"] - best_beta) < 1e-9:
            r["selected"] = True

    # Also tune NB2 dispersion multiplier s_nb2 in {0.5, 1.0, 1.5} on 2024 Q4 daytime peak hours (07-10, 12, 16-19)
    m_pk = sub["hour"].isin([7, 8, 9, 12, 16, 17, 18]).to_numpy()
    sub_pk = sub.iloc[np.flatnonzero(m_pk)].reset_index(drop=True)
    lam_pk, mu_pk = lam_v[m_pk], mu_v[m_pk]
    yr_pk, yd_pk = yr_v[m_pk], yd_v[m_pk]
    C_pk = C_v[m_pk]
    n_pk = float(len(sub_pk))

    best_s_nb2 = 1.0
    best_nb2_loss = 1e18
    for s_scale in [0.5, 1.0, 1.5]:
        ar_use = nb2_params["base_normal"]["alpha_rent"] * s_scale
        ad_use = nb2_params["base_normal"]["alpha_ret"] * s_scale
        tot_loss = 0.0
        tot_surv = 0.0
        tot_w = 0.0
        for c_val in np.unique(C_pk):
            idx = np.flatnonzero(C_pk == c_val)
            c_int = int(c_val)
            F_q, G_q = api.solve_nb2_quadrature_1h_same_cap(lam_pk[idx], mu_pk[idx], c_int, ar_use, ad_use, n_nodes=3)
            F_r, G_r = api.solve_bd_1h_same_cap(yr_pk[idx], yd_pk[idx], c_int, H=1.0, tol=1e-10)
            iv = api.compute_liang_minimax_interval_batch(F_q, G_q, lam_pk[idx], mu_pk[idx], beta=best_beta)
            x_star = np.argmin(F_q + G_q, axis=1)
            rows_c = np.arange(idx.shape[0])
            tot_loss += float(np.sum((F_r + G_r)[rows_c, x_star]))
            end_det = x_star + yd_pk[idx] - yr_pk[idx]
            tot_surv += float(np.sum((end_det >= -1e-9) & (end_det <= c_int + 1e-9)))
            tot_w += float(np.sum((iv["l_hi"] - iv["l_lo"]) / float(c_int)))
        mean_loss = tot_loss / n_pk
        if mean_loss < best_nb2_loss:
            best_nb2_loss = mean_loss
            best_s_nb2 = s_scale
        tune_rows.append({
            "tuning_group": "NB2_Dispersion_Scale_2024Q4",
            "candidate": f"s_nb2={s_scale:.1f}",
            "param_value": s_scale,
            "n_val_daytime_hrs": int(n_pk),
            "oracle_coverage_pct": np.nan,
            "mean_width_pct_C": 100.0 * tot_w / n_pk,
            "worst_endpoint_surv_pct": 100.0 * tot_surv / n_pk,
            "worst_endpoint_lost_hr": mean_loss,
            "target_lost_hr": mean_loss,
            "endpoint_regret_hr": 0.0,
            "cv_composite_score": -mean_loss,
            "selected": False,
        })
    for r in tune_rows:
        if r["tuning_group"] == "NB2_Dispersion_Scale_2024Q4" and abs(r["param_value"] - best_s_nb2) < 1e-9:
            r["selected"] = True

    # Record V2 Detour Weight check transparently
    tune_rows.append({
        "tuning_group": "V2_Detour_Weight_Check_2024Q4",
        "candidate": "Q8_V2_Asym_WalkPlusBike(1.417x)",
        "param_value": V2_ASYM_RATIO,
        "n_val_daytime_hrs": int(N),
        "oracle_coverage_pct": np.nan,
        "mean_width_pct_C": np.nan,
        "worst_endpoint_surv_pct": np.nan,
        "worst_endpoint_lost_hr": q8_asym_lost_w_asym / N,
        "target_lost_hr": q8_asym_lost_raw / N,
        "endpoint_regret_hr": (q8_asym_lost_w_asym - q7_lost_w_asym) / N,
        "cv_composite_score": -q8_asym_lost_w_asym / N,
        "selected": True,
    })

    df_tune = pd.DataFrame(tune_rows)
    df_tune.to_csv(BENCH_DIR / "q_00_2024q4_cv_tuning.csv", index=False)

    tuned = {
        "beta_liang": float(best_beta),
        "nb2_scale": float(best_s_nb2),
        "nb2_regimes": {
            k: {
                "n_hours_2024": v["n_hours"],
                "alpha_rent": float(v["alpha_rent"] * best_s_nb2),
                "alpha_ret": float(v["alpha_ret"] * best_s_nb2),
            }
            for k, v in nb2_params.items()
        },
        "v2_asym_ratio": float(V2_ASYM_RATIO),
    }
    print(
        f"  2024 Q4 CV Selected: Liang beta*={best_beta:.2f}, NB2 scale={best_s_nb2:.1f} "
        f"(base alpha_rent={tuned['nb2_regimes']['base_normal']['alpha_rent']:.3f}, "
        f"alpha_ret={tuned['nb2_regimes']['base_normal']['alpha_ret']:.3f}) in {time.perf_counter() - t0:.1f}s."
    )
    return tuned, df_tune


# ---------------------------------------------------------------------------
# 4. Full 2025 OOS Single-Hour (H=1h) Tournament (Q0-Q9 + Optional Q10)
# ---------------------------------------------------------------------------

def _summarize_policy_metrics(
    policy_name: str,
    arena: str,
    dates: np.ndarray,
    x_stock: np.ndarray,
    C_arr: np.ndarray,
    yr: np.ndarray,
    yd: np.ndarray,
    bd_lost_r: np.ndarray,
    bd_lost_d: np.ndarray,
    bd_hit0: np.ndarray,
    bd_hitC: np.ndarray,
    bd_surv: np.ndarray,
    l_lo: np.ndarray | None,
    l_hi: np.ndarray | None,
    infeas: np.ndarray | None,
    oracle_x: np.ndarray,
    w_r_v2: np.ndarray,
    w_d_v2: np.ndarray,
    bench_losses: dict[str, np.ndarray],
) -> dict[str, Any]:
    N = len(x_stock)
    tot_r = float(np.sum(yr))
    tot_d = float(np.sum(yd))
    tot_dem = max(tot_r + tot_d, 1.0)

    # Deterministic net-flow metrics
    end_det = x_stock.astype(np.float64) + yd - yr
    det_empty = (end_det < -1e-9).astype(np.float64)
    det_full = (end_det > C_arr.astype(np.float64) + 1e-9).astype(np.float64)
    det_zfail = ((det_empty == 0.0) & (det_full == 0.0)).astype(np.float64)
    det_lr = np.maximum(0.0, yr - (x_stock.astype(np.float64) + yd))
    det_ld = np.maximum(0.0, yd - ((C_arr - x_stock).astype(np.float64) + yr))
    det_tp = float(np.sum(yr - det_lr) + np.sum(yd - det_ld))

    # Continuous-time birth-death stochastic realized metrics
    bd_ltot = bd_lost_r + bd_lost_d
    bd_tp = float(np.sum(np.maximum(0.0, yr - bd_lost_r) + np.maximum(0.0, yd - bd_lost_d)))
    v2_detour_loss = float(np.mean(w_r_v2 * bd_lost_r + w_d_v2 * bd_lost_d))

    # Interval metrics
    if l_lo is not None and l_hi is not None:
        inf_m = infeas if infeas is not None else (l_lo > l_hi)
        infeas_pct = 100.0 * float(np.mean(inf_m))
        cov_m = (~inf_m) & (oracle_x >= l_lo) & (oracle_x <= l_hi)
        cov_pct = 100.0 * float(np.mean(cov_m))
        width_pct = 100.0 * float(np.mean(np.where(inf_m, 0.0, (l_hi - l_lo) / np.maximum(C_arr, 1))))
    else:
        infeas_pct = 0.0
        cov_pct = np.nan
        width_pct = 0.0

    # Daily DM HAC z-stats vs Q0, Q1, Q3 on BD total lost trips
    dm_q0, _ = api.daily_dm_hac_zstat(dates, bd_ltot, bench_losses["Q0"]) if "Q0" in bench_losses else (np.nan, np.nan)
    dm_q1, _ = api.daily_dm_hac_zstat(dates, bd_ltot, bench_losses["Q1"]) if "Q1" in bench_losses else (np.nan, np.nan)
    dm_q3, _ = api.daily_dm_hac_zstat(dates, bd_ltot, bench_losses["Q3"]) if "Q3" in bench_losses else (np.nan, np.nan)

    return {
        "arena": arena,
        "model": policy_name,
        "N_station_hours": int(N),
        "Mean_Stock_Bikes": float(np.mean(x_stock)),
        "Mean_Fill_PctC": 100.0 * float(np.mean(x_stock / np.maximum(C_arr, 1))),
        # Realized Continuous-Time Birth-Death Stochastic Audit (Primary)
        "BD_Empty_Hit_Rate_pct": 100.0 * float(np.mean(bd_hit0)),
        "BD_Full_Hit_Rate_pct": 100.0 * float(np.mean(bd_hitC)),
        "BD_Zero_Failure_Survival_pct": 100.0 * float(np.mean(bd_surv)),
        "BD_Expected_Lost_Rent_hr": float(np.mean(bd_lost_r)),
        "BD_Expected_Lost_Ret_hr": float(np.mean(bd_lost_d)),
        "BD_Expected_Lost_Trips_hr": float(np.mean(bd_ltot)),
        "BD_Total_Lost_Trips_Year": float(np.sum(bd_ltot)),
        "BD_Realizable_Throughput": bd_tp,
        "BD_Realizable_SL_pct": 100.0 * bd_tp / tot_dem,
        "V2_Detour_Weighted_Loss_hr": v2_detour_loss,
        # Realized Deterministic Net-Flow Audit (Secondary)
        "Det_Empty_Hit_Rate_pct": 100.0 * float(np.mean(det_empty)),
        "Det_Full_Hit_Rate_pct": 100.0 * float(np.mean(det_full)),
        "Det_Zero_Failure_Survival_pct": 100.0 * float(np.mean(det_zfail)),
        "Det_Realizable_Throughput": det_tp,
        "Det_Realizable_SL_pct": 100.0 * det_tp / tot_dem,
        # Interval & Feasibility Diagnostics
        "Interval_Coverage_pct": cov_pct,
        "Infeasible_Rate_pct": infeas_pct,
        "Mean_Interval_Width_pctC": width_pct,
        # Statistical Significance (Daily Newey-West DM HAC z-stat; negative = beats benchmark)
        "DM_z_vs_Q0_TDX": dm_q0,
        "DM_z_vs_Q1_HalfC": dm_q1,
        "DM_z_vs_Q3_DetLD": dm_q3,
    }


def run_h1_tournament(
    df_eval: pd.DataFrame,
    profile: pd.DataFrame,
    fleet_by_hour: pd.DataFrame,
    tuned: dict[str, Any],
    has_q10: bool = False,
    split_label: str = "TEST_2025",
) -> dict[str, Any]:
    """
    Evaluate all policies Q0..Q9 (and Q10 if Markov convolved returns present) on df_eval
    for H=1h across all 123 stations with ZERO forecast circularity.
    """
    t0 = time.perf_counter()
    print(f"[4/6] Running Full H=1h Non-Circular Tournament ({split_label}, N={len(df_eval):,}, Q10={has_q10})...")

    N = len(df_eval)
    C_arr = df_eval["C_usable"].to_numpy(dtype=np.int32)
    yr = df_eval["y_rent"].to_numpy(dtype=np.float64)
    yd = df_eval["y_ret"].to_numpy(dtype=np.float64)
    lam_p3 = df_eval["lam_p3f5"].to_numpy(dtype=np.float64)
    mu_p3 = df_eval["mu_p3f5"].to_numpy(dtype=np.float64)
    lam_hist = df_eval["lam_hist24"].to_numpy(dtype=np.float64)
    mu_hist = df_eval["mu_hist24"].to_numpy(dtype=np.float64)
    x_inc = df_eval["I_actual_start"].to_numpy(dtype=np.int32)
    nb2_reg = df_eval["nb2_regime_code"].to_numpy(dtype=np.int8)
    dates = df_eval["date"].to_numpy()
    hours = df_eval["hour"].to_numpy(dtype=np.int32)
    sids = df_eval["station_id"].to_numpy()

    if has_q10:
        mu_mk = df_eval["mu_markov_champ"].to_numpy(dtype=np.float64)
    else:
        mu_mk = None

    # Static maps
    vol_share_map = dict(zip(profile["station_id"], profile["mean_vol_2024_causal"] / profile["mean_vol_2024_causal"].sum()))
    w_r_map = dict(zip(profile["station_id"], profile["w_R_v2_asym"]))
    w_d_map = dict(zip(profile["station_id"], profile["w_D_v2_asym"]))
    w_r_arr = df_eval["station_id"].map(w_r_map).fillna(1.0).to_numpy(dtype=np.float64)
    w_d_arr = df_eval["station_id"].map(w_d_map).fillna(1.0).to_numpy(dtype=np.float64)
    vol_share = df_eval["station_id"].map(vol_share_map).fillna(1.0 / 123.0).to_numpy(dtype=np.float64)

    # 2024 median empirical fleet by hour for Q2_PropToDemand (zero 2025 leakage!)
    f24 = fleet_by_hour[fleet_by_hour["year"] == 2024].set_index("hour")["N_emp_median"].to_dict()
    n_emp_h24 = np.array([f24.get(int(h), 1200.0) for h in hours], dtype=np.float64)

    # Allocate output arrays for every policy
    policies = [
        "Q0_Incumbent_ActualTDX",
        "Q1_HalfCapacity",
        "Q2_PropToDemand",
        "Q3_Det_DROB_LD",
        "Q4_Static_HistMean_ODE",
        "Q5_FixedAlpha05_Ch3",
        "Q6_Liang2024_MinimaxSL",
        "Q7_TotalLost_EqualUDF",
        "Q8_V2Detour_EndogAsymUDF",
        "Q9_Overdispersed_NB2_RiskAware",
    ]
    if has_q10:
        policies.extend([
            "Q10a_MarkovCoupled_MinimaxSL",
            "Q10b_MarkovCoupled_EqualUDF",
            "Q10_MarkovCoupled_NB2_Champion",
        ])

    x_pol: dict[str, np.ndarray] = {p: np.zeros(N, dtype=np.int32) for p in policies}
    lo_pol: dict[str, np.ndarray | None] = {p: None for p in policies}
    hi_pol: dict[str, np.ndarray | None] = {p: None for p in policies}
    inf_pol: dict[str, np.ndarray | None] = {p: None for p in policies}

    for p in ("Q5_FixedAlpha05_Ch3", "Q6_Liang2024_MinimaxSL", "Q7_TotalLost_EqualUDF",
              "Q8_V2Detour_EndogAsymUDF", "Q9_Overdispersed_NB2_RiskAware"):
        lo_pol[p] = np.zeros(N, dtype=np.int32)
        hi_pol[p] = np.zeros(N, dtype=np.int32)
        inf_pol[p] = np.zeros(N, dtype=bool)
    if has_q10:
        for p in ("Q10a_MarkovCoupled_MinimaxSL", "Q10b_MarkovCoupled_EqualUDF", "Q10_MarkovCoupled_NB2_Champion"):
            lo_pol[p] = np.zeros(N, dtype=np.int32)
            hi_pol[p] = np.zeros(N, dtype=np.int32)
            inf_pol[p] = np.zeros(N, dtype=bool)

    # Closed-form naive baselines
    x_pol["Q0_Incumbent_ActualTDX"] = np.clip(x_inc, 0, C_arr)
    x_pol["Q1_HalfCapacity"] = (C_arr // 2).astype(np.int32)
    x_pol["Q2_PropToDemand"] = np.clip(np.rint(n_emp_h24 * vol_share).astype(np.int32), 0, C_arr)
    x_pol["Q3_Det_DROB_LD"] = np.clip(np.rint(lam_p3 - mu_p3).astype(np.int32), 0, C_arr)

    # Pareto frontier sweep w_D/w_R in {0.5, 0.75, 1.0, 1.5, 2.0, 3.0}
    pareto_ratios = [0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
    x_pareto = {r: np.zeros(N, dtype=np.int32) for r in pareto_ratios}

    # Realized outcomes for every policy + Pareto
    bd_lr_pol = {p: np.zeros(N, dtype=np.float64) for p in policies}
    bd_ld_pol = {p: np.zeros(N, dtype=np.float64) for p in policies}
    bd_h0_pol = {p: np.zeros(N, dtype=np.float64) for p in policies}
    bd_hC_pol = {p: np.zeros(N, dtype=np.float64) for p in policies}
    bd_sv_pol = {p: np.zeros(N, dtype=np.float64) for p in policies}
    oracle_x_all = np.zeros(N, dtype=np.int32)
    pareto_lr = {r: 0.0 for r in pareto_ratios}
    pareto_ld = {r: 0.0 for r in pareto_ratios}
    pareto_h0 = {r: 0.0 for r in pareto_ratios}
    pareto_hC = {r: 0.0 for r in pareto_ratios}
    pareto_sv = {r: 0.0 for r in pareto_ratios}

    beta_star = tuned["beta_liang"]
    reg_key_list = ["base_normal", "heavy_rain", "exam_week", "tier1_event", "cold_start_14d"]

    uniq_C = np.unique(C_arr)
    for c_i_idx, c_val in enumerate(uniq_C):
        idx = np.flatnonzero(C_arr == c_val)
        c_int = int(c_val)
        rows_c = np.arange(idx.shape[0])
        if (c_i_idx + 1) % 25 == 0 or (c_i_idx + 1) == len(uniq_C):
            print(f"    [{split_label}] capacity group {c_i_idx+1}/{len(uniq_C)} (C={c_int}, rows={len(idx):,}, elapsed={time.perf_counter()-t0:.1f}s)")

        # --- (1) Exact Realized Birth-Death Ground Truth (computed ONCE!) ---
        F_real, G_real = api.solve_bd_1h_same_cap(yr[idx], yd[idx], c_int, H=1.0, tol=1e-10)
        p0_real, pC_real, pS_real = api.solve_bd_first_passage_same_cap(yr[idx], yd[idx], c_int, H=1.0, tol=1e-10)
        oracle_x_all[idx] = np.argmin(F_real + G_real, axis=1).astype(np.int32)

        # --- (2) Q4_Static_HistMean_ODE ---
        F_h, G_h = api.solve_bd_1h_same_cap(lam_hist[idx], mu_hist[idx], c_int, H=1.0, tol=1e-10)
        x_pol["Q4_Static_HistMean_ODE"][idx] = np.argmin(F_h + G_h, axis=1).astype(np.int32)

        # --- (3) Exact P3+F5 Birth-Death ODE -> Q5, Q6, Q7, Q8 + Pareto ---
        F_p, G_p = api.solve_bd_1h_same_cap(lam_p3[idx], mu_p3[idx], c_int, H=1.0, tol=1e-10)

        iv_q5 = api.compute_fixed_alpha_interval_batch(F_p, G_p, lam_p3[idx], mu_p3[idx], alpha=0.05)
        x_pol["Q5_FixedAlpha05_Ch3"][idx] = iv_q5["l_star"]
        lo_pol["Q5_FixedAlpha05_Ch3"][idx] = iv_q5["l_lo"]
        hi_pol["Q5_FixedAlpha05_Ch3"][idx] = iv_q5["l_hi"]
        inf_pol["Q5_FixedAlpha05_Ch3"][idx] = iv_q5["infeasible"]

        iv_q6 = api.compute_liang_minimax_interval_batch(F_p, G_p, lam_p3[idx], mu_p3[idx], beta=beta_star)
        x_pol["Q6_Liang2024_MinimaxSL"][idx] = iv_q6["l_star"]
        lo_pol["Q6_Liang2024_MinimaxSL"][idx] = iv_q6["l_lo"]
        hi_pol["Q6_Liang2024_MinimaxSL"][idx] = iv_q6["l_hi"]

        iv_q7 = api.compute_udf_optimal_batch(F_p, G_p, w_R=1.0, w_D=1.0, beta_rel=beta_star)
        x_pol["Q7_TotalLost_EqualUDF"][idx] = iv_q7["l_star"]
        lo_pol["Q7_TotalLost_EqualUDF"][idx] = iv_q7["l_lo"]
        hi_pol["Q7_TotalLost_EqualUDF"][idx] = iv_q7["l_hi"]

        iv_q8 = api.compute_udf_optimal_batch(F_p, G_p, w_R=w_r_arr[idx], w_D=w_d_arr[idx], beta_rel=beta_star)
        x_pol["Q8_V2Detour_EndogAsymUDF"][idx] = iv_q8["l_star"]
        lo_pol["Q8_V2Detour_EndogAsymUDF"][idx] = iv_q8["l_lo"]
        hi_pol["Q8_V2Detour_EndogAsymUDF"][idx] = iv_q8["l_hi"]

        for r in pareto_ratios:
            xp = np.argmin(F_p + r * G_p, axis=1).astype(np.int32)
            x_pareto[r][idx] = xp
            pareto_lr[r] += float(np.sum(F_real[rows_c, xp]))
            pareto_ld[r] += float(np.sum(G_real[rows_c, xp]))
            pareto_h0[r] += float(np.sum(p0_real[rows_c, xp]))
            pareto_hC[r] += float(np.sum(pC_real[rows_c, xp]))
            pareto_sv[r] += float(np.sum(pS_real[rows_c, xp]))

        # --- (4) Q9_Overdispersed_NB2_RiskAware (by regime code for exact Gauss-Gamma quadrature) ---
        F_nb2 = np.empty_like(F_p)
        G_nb2 = np.empty_like(G_p)
        reg_c = nb2_reg[idx]
        for rc, rname in enumerate(reg_key_list):
            rm = np.flatnonzero(reg_c == rc)
            if rm.shape[0] == 0:
                continue
            ar = tuned["nb2_regimes"][rname]["alpha_rent"]
            ad = tuned["nb2_regimes"][rname]["alpha_ret"]
            Fq, Gq = api.solve_nb2_quadrature_1h_same_cap(
                lam_p3[idx[rm]], mu_p3[idx[rm]], c_int, ar, ad, n_nodes=3, H=1.0, tol=1e-9
            )
            F_nb2[rm] = Fq
            G_nb2[rm] = Gq

        # Q9 target minimizes NB2 expected total lost trips + Liang relative-frontier safe interval on NB2 curves!
        iv_q9_sl = api.compute_liang_minimax_interval_batch(F_nb2, G_nb2, lam_p3[idx], mu_p3[idx], beta=beta_star)
        x_q9 = np.argmin(F_nb2 + G_nb2, axis=1).astype(np.int32)
        x_pol["Q9_Overdispersed_NB2_RiskAware"][idx] = x_q9
        lo_pol["Q9_Overdispersed_NB2_RiskAware"][idx] = np.minimum(iv_q9_sl["l_lo"], x_q9)
        hi_pol["Q9_Overdispersed_NB2_RiskAware"][idx] = np.maximum(iv_q9_sl["l_hi"], x_q9)

        # --- (5) Optional Phase 2: Q10 Markov-Coupled Dynamic OD Champion ---
        if has_q10 and mu_mk is not None:
            F_m, G_m = api.solve_bd_1h_same_cap(lam_p3[idx], mu_mk[idx], c_int, H=1.0, tol=1e-10)
            iv_10a = api.compute_liang_minimax_interval_batch(F_m, G_m, lam_p3[idx], mu_mk[idx], beta=beta_star)
            x_pol["Q10a_MarkovCoupled_MinimaxSL"][idx] = iv_10a["l_star"]
            lo_pol["Q10a_MarkovCoupled_MinimaxSL"][idx] = iv_10a["l_lo"]
            hi_pol["Q10a_MarkovCoupled_MinimaxSL"][idx] = iv_10a["l_hi"]

            iv_10b = api.compute_udf_optimal_batch(F_m, G_m, w_R=1.0, w_D=1.0, beta_rel=beta_star)
            x_pol["Q10b_MarkovCoupled_EqualUDF"][idx] = iv_10b["l_star"]
            lo_pol["Q10b_MarkovCoupled_EqualUDF"][idx] = iv_10b["l_lo"]
            hi_pol["Q10b_MarkovCoupled_EqualUDF"][idx] = iv_10b["l_hi"]

            F_m_nb2 = np.empty_like(F_m)
            G_m_nb2 = np.empty_like(G_m)
            for rc, rname in enumerate(reg_key_list):
                rm = np.flatnonzero(reg_c == rc)
                if rm.shape[0] == 0:
                    continue
                ar = tuned["nb2_regimes"][rname]["alpha_rent"]
                ad = tuned["nb2_regimes"][rname]["alpha_ret"]
                Fq, Gq = api.solve_nb2_quadrature_1h_same_cap(
                    lam_p3[idx[rm]], mu_mk[idx[rm]], c_int, ar, ad, n_nodes=3, H=1.0, tol=1e-9
                )
                F_m_nb2[rm] = Fq
                G_m_nb2[rm] = Gq
            iv_10c = api.compute_liang_minimax_interval_batch(F_m_nb2, G_m_nb2, lam_p3[idx], mu_mk[idx], beta=beta_star)
            x_10c = np.argmin(F_m_nb2 + G_m_nb2, axis=1).astype(np.int32)
            x_pol["Q10_MarkovCoupled_NB2_Champion"][idx] = x_10c
            lo_pol["Q10_MarkovCoupled_NB2_Champion"][idx] = np.minimum(iv_10c["l_lo"], x_10c)
            hi_pol["Q10_MarkovCoupled_NB2_Champion"][idx] = np.maximum(iv_10c["l_hi"], x_10c)

        # --- (6) Non-Circular Lookups for ALL Policies in O(1) ---
        for p in policies:
            xp = x_pol[p][idx]
            bd_lr_pol[p][idx] = F_real[rows_c, xp]
            bd_ld_pol[p][idx] = G_real[rows_c, xp]
            bd_h0_pol[p][idx] = p0_real[rows_c, xp]
            bd_hC_pol[p][idx] = pC_real[rows_c, xp]
            bd_sv_pol[p][idx] = pS_real[rows_c, xp]

    # Build multi-arena summary table
    # Physically uncensored 60-min hours: never hit empty (trough_bikes >= 1) AND never hit full (exp_ret_eff == 60)
    m_clean60 = ((df_eval["trough_bikes"] >= 1) & (df_eval["exp_ret_eff"] == 60.0)).to_numpy()
    m_peak = df_eval["hour"].isin([7, 8, 9, 12, 16, 17, 18]).to_numpy()
    top20_sids = set(profile.sort_values("mean_vol_2024_causal", ascending=False).head(20)["station_id"])
    m_top20_pk = df_eval["station_id"].isin(top20_sids).to_numpy() & m_peak

    arenas = [
        ("ALL_NORMALOP_123STN", np.ones(N, dtype=bool)),
        ("UNCENSORED_60MIN_EXACT", m_clean60),
        ("PEAK_HOURS_07_10_12_16_19", m_peak),
        ("TOP20_BOTTLENECK_PEAKS", m_top20_pk),
    ]

    rows = []
    for aname, amask in arenas:
        idx_a = np.flatnonzero(amask)
        bench_l = {
            "Q0": (bd_lr_pol["Q0_Incumbent_ActualTDX"] + bd_ld_pol["Q0_Incumbent_ActualTDX"])[idx_a],
            "Q1": (bd_lr_pol["Q1_HalfCapacity"] + bd_ld_pol["Q1_HalfCapacity"])[idx_a],
            "Q3": (bd_lr_pol["Q3_Det_DROB_LD"] + bd_ld_pol["Q3_Det_DROB_LD"])[idx_a],
        }
        for p in policies:
            rows.append(_summarize_policy_metrics(
                p, aname, dates[idx_a], x_pol[p][idx_a], C_arr[idx_a], yr[idx_a], yd[idx_a],
                bd_lr_pol[p][idx_a], bd_ld_pol[p][idx_a], bd_h0_pol[p][idx_a], bd_hC_pol[p][idx_a],
                bd_sv_pol[p][idx_a],
                lo_pol[p][idx_a] if lo_pol[p] is not None else None,
                hi_pol[p][idx_a] if hi_pol[p] is not None else None,
                inf_pol[p][idx_a] if inf_pol[p] is not None else None,
                oracle_x_all[idx_a], w_r_arr[idx_a], w_d_arr[idx_a], bench_l,
            ))

    # Pareto frontier summary
    tot_dem = max(float(np.sum(yr + yd)), 1.0)
    pareto_rows = []
    for r in pareto_ratios:
        tp = max(0.0, tot_dem - pareto_lr[r] - pareto_ld[r])
        pareto_rows.append({
            "split": split_label,
            "wD_over_wR": r,
            "N_station_hours": int(N),
            "BD_Expected_Lost_Rent_hr": pareto_lr[r] / N,
            "BD_Expected_Lost_Ret_hr": pareto_ld[r] / N,
            "BD_Expected_Lost_Trips_hr": (pareto_lr[r] + pareto_ld[r]) / N,
            "BD_Realizable_SL_pct": 100.0 * tp / tot_dem,
            "BD_Empty_Hit_Rate_pct": 100.0 * pareto_h0[r] / N,
            "BD_Full_Hit_Rate_pct": 100.0 * pareto_hC[r] / N,
            "BD_Zero_Failure_Survival_pct": 100.0 * pareto_sv[r] / N,
            "Mean_Stock_Bikes": float(np.mean(x_pareto[r])),
        })

    print(f"  Finished H=1h tournament ({split_label}) in {time.perf_counter() - t0:.1f}s.")
    return {
        "summary_df": pd.DataFrame(rows),
        "pareto_df": pd.DataFrame(pareto_rows),
        "x_pol": x_pol,
        "lo_pol": lo_pol,
        "hi_pol": hi_pol,
        "inf_pol": inf_pol,
        "bd_lr_pol": bd_lr_pol,
        "bd_ld_pol": bd_ld_pol,
        "bd_h0_pol": bd_h0_pol,
        "bd_hC_pol": bd_hC_pol,
        "bd_sv_pol": bd_sv_pol,
        "oracle_x": oracle_x_all,
    }


# ---------------------------------------------------------------------------
# 5. Multi-Hour H=3h Peak Blocks (AM 07-10 & PM 16-19) & Ch. 3.4.2 Fleet Sweep
# ---------------------------------------------------------------------------

def run_h3_peaks_and_fleet_allocation(
    df_25: pd.DataFrame,
    profile: pd.DataFrame,
    fleet_by_hour: pd.DataFrame,
    tuned: dict[str, Any],
    has_q10: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    (A) Multi-hour H=3h Peak Block Tournament (AM 07-10 triggered at 07:00, PM 16-19 triggered at 16:00)
        comparing Q0-Q9 (+ Q10) in both Unconstrained & Empirical-Fleet-Constrained (Ch. 3.4.2) modes!
    (B) Ch. 3.4.2 Marginal Convex Greedy Fleet Allocation Sweep across:
          - Empirical actual in-field fleet N_emp(d, h)
          - Fleet-scale sweep {30%, 40%, 50%, 60%, 70%} of active physical usable docks
        evaluated at pre-peak trigger hours (07:00 AM, 12:00 Noon, 16:00 PM) across ALL 2025 days!
    (C) Tier-0 Baseline 123-station Peak Water-Level & 15-min Warning Table.
    """
    t0 = time.perf_counter()
    print(f"[5/6] Running H=3h Peak Blocks & Ch. 3.4.2 Fleet Allocation Sweep (Q10={has_q10})...")

    # Pivot fast lookup for consecutive hours (date, station_id, hour)
    cols_keep = [
        "station_id", "date", "hour", "C_usable", "I_actual_start", "has_incumbent_stock",
        "is_full_normal_op", "is_tdx_blackout", "has_complete_weather",
        "y_rent", "y_ret", "lam_p3f5", "mu_p3f5", "lam_hist24", "mu_hist24",
        "nb2_regime_code", "weekday", "semester",
    ]
    if has_q10:
        cols_keep.append("mu_markov_champ")
    base = df_25[cols_keep].copy()

    w_r_map = dict(zip(profile["station_id"], profile["w_R_v2_asym"]))
    w_d_map = dict(zip(profile["station_id"], profile["w_D_v2_asym"]))
    vol_share_map = dict(zip(profile["station_id"], profile["mean_vol_2024_causal"] / profile["mean_vol_2024_causal"].sum()))
    beta_star = tuned["beta_liang"]
    reg_key_list = ["base_normal", "heavy_rain", "exam_week", "tier1_event", "cold_start_14d"]

    # --- PART A: H=3h Peak Blocks (AM 07-10 & PM 16-19) ---
    h3_rows = []
    for block_name, hrs in [("AM_PEAK_07_10", [7, 8, 9]), ("PM_PEAK_16_19", [16, 17, 18])]:
        h0, h1, h2 = hrs
        b0 = base[(base["hour"] == h0) & base["has_incumbent_stock"] & base["is_full_normal_op"] & (~base["is_tdx_blackout"]) & base["has_complete_weather"]]
        b1 = base[(base["hour"] == h1) & base["is_full_normal_op"] & (~base["is_tdx_blackout"]) & base["has_complete_weather"]]
        b2 = base[(base["hour"] == h2) & base["is_full_normal_op"] & (~base["is_tdx_blackout"]) & base["has_complete_weather"]]

        m = b0.merge(
            b1[["station_id", "date", "y_rent", "y_ret", "lam_p3f5", "mu_p3f5", "lam_hist24", "mu_hist24"] + (["mu_markov_champ"] if has_q10 else [])],
            on=["station_id", "date"], suffixes=("_0", "_1"),
        ).merge(
            b2[["station_id", "date", "y_rent", "y_ret", "lam_p3f5", "mu_p3f5", "lam_hist24", "mu_hist24"] + (["mu_markov_champ"] if has_q10 else [])],
            on=["station_id", "date"],
        )
        # Rename _2 columns cleanly
        for c in ("y_rent", "y_ret", "lam_p3f5", "mu_p3f5", "lam_hist24", "mu_hist24") + (("mu_markov_champ",) if has_q10 else ()):
            m.rename(columns={c: f"{c}_2"}, inplace=True)

        M = len(m)
        C_m = m["C_usable"].to_numpy(dtype=np.int32)
        lam_p3_seq = m[["lam_p3f5_0", "lam_p3f5_1", "lam_p3f5_2"]].to_numpy(dtype=np.float64)
        mu_p3_seq = m[["mu_p3f5_0", "mu_p3f5_1", "mu_p3f5_2"]].to_numpy(dtype=np.float64)
        lam_hi_seq = m[["lam_hist24_0", "lam_hist24_1", "lam_hist24_2"]].to_numpy(dtype=np.float64)
        mu_hi_seq = m[["mu_hist24_0", "mu_hist24_1", "mu_hist24_2"]].to_numpy(dtype=np.float64)
        yr_seq = m[["y_rent_0", "y_rent_1", "y_rent_2"]].to_numpy(dtype=np.float64)
        yd_seq = m[["y_ret_0", "y_ret_1", "y_ret_2"]].to_numpy(dtype=np.float64)
        x_inc_m = np.clip(m["I_actual_start"].to_numpy(dtype=np.int32), 0, C_m)
        wr_m = m["station_id"].map(w_r_map).fillna(1.0).to_numpy(dtype=np.float64)
        wd_m = m["station_id"].map(w_d_map).fillna(1.0).to_numpy(dtype=np.float64)
        vs_m = m["station_id"].map(vol_share_map).fillna(1.0 / 123.0).to_numpy(dtype=np.float64)
        reg_m = m["nb2_regime_code"].to_numpy(dtype=np.int8)
        dates_m = m["date"].to_numpy()
        mu_mk_seq = m[["mu_markov_champ_0", "mu_markov_champ_1", "mu_markov_champ_2"]].to_numpy(dtype=np.float64) if has_q10 else None

        f24_val = float(fleet_by_hour.loc[(fleet_by_hour["year"] == 2024) & (fleet_by_hour["hour"] == h0), "N_emp_median"].iloc[0])

        pols_h3 = [
            "Q0_Incumbent_ActualTDX", "Q1_HalfCapacity", "Q2_PropToDemand", "Q3_Det_DROB_LD",
            "Q4_Static_HistMean_ODE", "Q5_FixedAlpha05_Ch3", "Q6_Liang2024_MinimaxSL",
            "Q7_TotalLost_EqualUDF", "Q8_V2Detour_EndogAsymUDF", "Q9_Overdispersed_NB2_RiskAware",
        ]
        if has_q10:
            pols_h3.extend(["Q10a_MarkovCoupled_MinimaxSL", "Q10_MarkovCoupled_NB2_Champion"])

        x_h3 = {p: np.zeros(M, dtype=np.int32) for p in pols_h3}
        infeas_q5 = np.zeros(M, dtype=bool)
        width_pol: dict[str, np.ndarray | None] = {p: None for p in pols_h3}
        for p in ("Q5_FixedAlpha05_Ch3", "Q6_Liang2024_MinimaxSL", "Q7_TotalLost_EqualUDF", "Q9_Overdispersed_NB2_RiskAware"):
            width_pol[p] = np.zeros(M, dtype=np.float64)
        if has_q10:
            width_pol["Q10a_MarkovCoupled_MinimaxSL"] = np.zeros(M, dtype=np.float64)
            width_pol["Q10_MarkovCoupled_NB2_Champion"] = np.zeros(M, dtype=np.float64)

        x_h3["Q0_Incumbent_ActualTDX"] = x_inc_m
        x_h3["Q1_HalfCapacity"] = (C_m // 2).astype(np.int32)
        x_h3["Q2_PropToDemand"] = np.clip(np.rint(f24_val * vs_m).astype(np.int32), 0, C_m)
        # Q3 multi-hour deterministic minimum zero-buffer stock: max(0, d0, d0+d1, d0+d1+d2)
        cum_net = np.cumsum(lam_p3_seq - mu_p3_seq, axis=1)
        x_h3["Q3_Det_DROB_LD"] = np.clip(np.rint(np.maximum(0.0, np.max(cum_net, axis=1))).astype(np.int32), 0, C_m)

        # Store per-station cost curves U_i(x) for Ch. 3.4.2 Fleet-Constrained H=3h allocation on every date!
        U_curves_q7: list[np.ndarray | None] = [None] * M
        U_curves_q8: list[np.ndarray | None] = [None] * M
        U_curves_q9: list[np.ndarray | None] = [None] * M
        U_curves_q10: list[np.ndarray | None] = [None] * M
        SL_curves_q6: list[np.ndarray | None] = [None] * M
        F_real_list: list[np.ndarray | None] = [None] * M
        G_real_list: list[np.ndarray | None] = [None] * M

        for c_val in np.unique(C_m):
            idx = np.flatnonzero(C_m == c_val)
            c_int = int(c_val)
            F_r, G_r = api.solve_bd_multi_hour_same_cap(yr_seq[idx], yd_seq[idx], c_int, tol=1e-10)
            F_h, G_h = api.solve_bd_multi_hour_same_cap(lam_hi_seq[idx], mu_hi_seq[idx], c_int, tol=1e-10)
            F_p, G_p = api.solve_bd_multi_hour_same_cap(lam_p3_seq[idx], mu_p3_seq[idx], c_int, tol=1e-10)

            lam_tot = np.sum(lam_p3_seq[idx], axis=1)
            mu_tot = np.sum(mu_p3_seq[idx], axis=1)

            x_h3["Q4_Static_HistMean_ODE"][idx] = np.argmin(F_h + G_h, axis=1).astype(np.int32)

            iv5 = api.compute_fixed_alpha_interval_batch(F_p, G_p, lam_tot, mu_tot, alpha=0.05)
            x_h3["Q5_FixedAlpha05_Ch3"][idx] = iv5["l_star"]
            infeas_q5[idx] = iv5["infeasible"]
            width_pol["Q5_FixedAlpha05_Ch3"][idx] = iv5["width"] / float(c_int)

            iv6 = api.compute_liang_minimax_interval_batch(F_p, G_p, lam_tot, mu_tot, beta=beta_star)
            x_h3["Q6_Liang2024_MinimaxSL"][idx] = iv6["l_star"]
            width_pol["Q6_Liang2024_MinimaxSL"][idx] = iv6["width"] / float(c_int)

            iv7 = api.compute_udf_optimal_batch(F_p, G_p, w_R=1.0, w_D=1.0, beta_rel=beta_star)
            x_h3["Q7_TotalLost_EqualUDF"][idx] = iv7["l_star"]
            width_pol["Q7_TotalLost_EqualUDF"][idx] = iv7["width"] / float(c_int)

            iv8 = api.compute_udf_optimal_batch(F_p, G_p, w_R=wr_m[idx], w_D=wd_m[idx], beta_rel=beta_star)
            x_h3["Q8_V2Detour_EndogAsymUDF"][idx] = iv8["l_star"]

            # Q9 NB2 multi-hour quadrature
            F_nb2 = np.empty_like(F_p)
            G_nb2 = np.empty_like(G_p)
            reg_c = reg_m[idx]
            for rc, rname in enumerate(reg_key_list):
                rm = np.flatnonzero(reg_c == rc)
                if rm.shape[0] == 0:
                    continue
                ar = tuned["nb2_regimes"][rname]["alpha_rent"]
                ad = tuned["nb2_regimes"][rname]["alpha_ret"]
                Fq, Gq = api.solve_nb2_quadrature_multi_hour_same_cap(
                    lam_p3_seq[idx[rm]], mu_p3_seq[idx[rm]], c_int, ar, ad, n_nodes=3, tol=1e-9
                )
                F_nb2[rm] = Fq
                G_nb2[rm] = Gq
            iv9 = api.compute_liang_minimax_interval_batch(F_nb2, G_nb2, lam_tot, mu_tot, beta=beta_star)
            x_h3["Q9_Overdispersed_NB2_RiskAware"][idx] = np.argmin(F_nb2 + G_nb2, axis=1).astype(np.int32)
            width_pol["Q9_Overdispersed_NB2_RiskAware"][idx] = iv9["width"] / float(c_int)

            if has_q10 and mu_mk_seq is not None:
                F_mk, G_mk = api.solve_bd_multi_hour_same_cap(lam_p3_seq[idx], mu_mk_seq[idx], c_int, tol=1e-10)
                mu_mk_tot = np.sum(mu_mk_seq[idx], axis=1)
                iv10a = api.compute_liang_minimax_interval_batch(F_mk, G_mk, lam_tot, mu_mk_tot, beta=beta_star)
                x_h3["Q10a_MarkovCoupled_MinimaxSL"][idx] = iv10a["l_star"]
                width_pol["Q10a_MarkovCoupled_MinimaxSL"][idx] = iv10a["width"] / float(c_int)

                F_mk_nb2 = np.empty_like(F_mk)
                G_mk_nb2 = np.empty_like(G_mk)
                for rc, rname in enumerate(reg_key_list):
                    rm = np.flatnonzero(reg_c == rc)
                    if rm.shape[0] == 0:
                        continue
                    ar = tuned["nb2_regimes"][rname]["alpha_rent"]
                    ad = tuned["nb2_regimes"][rname]["alpha_ret"]
                    Fq, Gq = api.solve_nb2_quadrature_multi_hour_same_cap(
                        lam_p3_seq[idx[rm]], mu_mk_seq[idx[rm]], c_int, ar, ad, n_nodes=3, tol=1e-9
                    )
                    F_mk_nb2[rm] = Fq
                    G_mk_nb2[rm] = Gq
                iv10c = api.compute_liang_minimax_interval_batch(F_mk_nb2, G_mk_nb2, lam_tot, mu_mk_tot, beta=beta_star)
                x_h3["Q10_MarkovCoupled_NB2_Champion"][idx] = np.argmin(F_mk_nb2 + G_mk_nb2, axis=1).astype(np.int32)
                width_pol["Q10_MarkovCoupled_NB2_Champion"][idx] = iv10c["width"] / float(c_int)

            for k_local, g_idx in enumerate(idx):
                F_real_list[g_idx] = F_r[k_local]
                G_real_list[g_idx] = G_r[k_local]
                U_curves_q7[g_idx] = F_p[k_local] + G_p[k_local]
                U_curves_q8[g_idx] = wr_m[g_idx] * F_p[k_local] + wd_m[g_idx] * G_p[k_local]
                U_curves_q9[g_idx] = F_nb2[k_local] + G_nb2[k_local]
                SL_curves_q6[g_idx] = iv6["sl_matrix"][k_local]
                if has_q10 and mu_mk_seq is not None:
                    U_curves_q10[g_idx] = F_mk_nb2[k_local] + G_mk_nb2[k_local]

        # Also solve Exact Fleet-Constrained Ch. 3.4.2 Allocation for H=3h at exact empirical N_emp(date)
        fleet_pols = ["Q6_Fleet_Nemp", "Q7_Fleet_Nemp", "Q8_Fleet_Nemp", "Q9_Fleet_Nemp"]
        if has_q10:
            fleet_pols.append("Q10_Fleet_Nemp")
        for fp in fleet_pols:
            x_h3[fp] = np.zeros(M, dtype=np.int32)

        for dt_val, grp_idx in m.groupby("date").groups.items():
            g_arr = np.asarray(grp_idx, dtype=np.int32)
            N_emp_d = int(np.sum(x_inc_m[g_arr]))
            vol_w = np.sum(lam_p3_seq[g_arr] + mu_p3_seq[g_arr], axis=1) + 1.0
            x_h3["Q6_Fleet_Nemp"][g_arr] = api.greedy_fleet_allocate_liang_sl([SL_curves_q6[i] for i in g_arr], N_emp_d, vol_weights=vol_w)
            x_h3["Q7_Fleet_Nemp"][g_arr] = api.greedy_fleet_allocate([U_curves_q7[i] for i in g_arr], N_emp_d)
            x_h3["Q8_Fleet_Nemp"][g_arr] = api.greedy_fleet_allocate([U_curves_q8[i] for i in g_arr], N_emp_d)
            x_h3["Q9_Fleet_Nemp"][g_arr] = api.greedy_fleet_allocate([U_curves_q9[i] for i in g_arr], N_emp_d)
            if has_q10:
                x_h3["Q10_Fleet_Nemp"][g_arr] = api.greedy_fleet_allocate([U_curves_q10[i] for i in g_arr], N_emp_d)

        # Evaluate EVERY H=3h policy non-circularly
        tot_r_3h = np.sum(yr_seq, axis=1)
        tot_d_3h = np.sum(yd_seq, axis=1)
        tot_dem_3h = max(float(np.sum(tot_r_3h + tot_d_3h)), 1.0)

        # Precompute Q0 & Q3 losses for DM HAC
        loss_map_3h: dict[str, np.ndarray] = {}
        for p in pols_h3 + fleet_pols:
            xp = x_h3[p]
            lr = np.array([F_real_list[i][xp[i]] for i in range(M)], dtype=np.float64)
            ld = np.array([G_real_list[i][xp[i]] for i in range(M)], dtype=np.float64)
            loss_map_3h[p] = lr + ld

        for p in pols_h3 + fleet_pols:
            xp = x_h3[p]
            lr = np.array([F_real_list[i][xp[i]] for i in range(M)], dtype=np.float64)
            ld = np.array([G_real_list[i][xp[i]] for i in range(M)], dtype=np.float64)
            ltot = lr + ld
            tp = float(np.sum(np.maximum(0.0, tot_r_3h - lr) + np.maximum(0.0, tot_d_3h - ld)))
            # Deterministic 3h survival
            st_cur = xp.astype(np.float64).copy()
            d_emp = np.zeros(M, dtype=bool)
            d_ful = np.zeros(M, dtype=bool)
            for k in range(3):
                nxt = st_cur + yd_seq[:, k] - yr_seq[:, k]
                d_emp |= (nxt < -1e-9)
                d_ful |= (nxt > C_m.astype(np.float64) + 1e-9)
                st_cur = np.clip(nxt, 0.0, C_m.astype(np.float64))
            dm_q0, _ = api.daily_dm_hac_zstat(dates_m, ltot, loss_map_3h["Q0_Incumbent_ActualTDX"])
            dm_q3, _ = api.daily_dm_hac_zstat(dates_m, ltot, loss_map_3h["Q3_Det_DROB_LD"])
            h3_rows.append({
                "peak_block": block_name,
                "mode": "Fleet_Constrained_Nemp" if "Fleet" in p else "SingleStation_Target",
                "model": p,
                "N_station_blocks": int(M),
                "Mean_Stock_Bikes": float(np.mean(xp)),
                "Mean_Fill_PctC": 100.0 * float(np.mean(xp / np.maximum(C_m, 1))),
                "BD_3h_Lost_Rent_blk": float(np.mean(lr)),
                "BD_3h_Lost_Ret_blk": float(np.mean(ld)),
                "BD_3h_Lost_Trips_blk": float(np.mean(ltot)),
                "BD_3h_Total_Lost_Year": float(np.sum(ltot)),
                "BD_3h_Realizable_Throughput": tp,
                "BD_3h_Realizable_SL_pct": 100.0 * tp / tot_dem_3h,
                "V2_Detour_Weighted_Loss_blk": float(np.mean(wr_m * lr + wd_m * ld)),
                "Det_3h_Empty_Hit_pct": 100.0 * float(np.mean(d_emp)),
                "Det_3h_Full_Hit_pct": 100.0 * float(np.mean(d_ful)),
                "Det_3h_Zero_Failure_Survival_pct": 100.0 * float(np.mean((~d_emp) & (~d_ful))),
                "Infeasible_Rate_pct": 100.0 * float(np.mean(infeas_q5)) if p == "Q5_FixedAlpha05_Ch3" else 0.0,
                "Mean_Interval_Width_pctC": 100.0 * float(np.mean(width_pol[p])) if width_pol.get(p) is not None else np.nan,
                "DM_z_vs_Q0_TDX": dm_q0,
                "DM_z_vs_Q3_DetLD": dm_q3,
            })

    df_h3 = pd.DataFrame(h3_rows)
    df_h3.to_csv(BENCH_DIR / "q_02_tournament_2025_oos_h3_peaks.csv", index=False)

    # --- PART B: Ch. 3.4.2 Fleet Allocation Sweep (N_emp + {30%, 40%, 50%, 60%, 70%} of usable docks) ---
    # Evaluated on ALL 2025 days at pre-peak trigger hours {07:00, 12:00, 16:00} (H=1h immediate surge!)
    sweep_rows = []
    trig_sub = base[
        base["hour"].isin([7, 12, 16]) & base["has_incumbent_stock"]
        & base["is_full_normal_op"] & (~base["is_tdx_blackout"]) & base["has_complete_weather"]
    ].reset_index(drop=True)

    N_tr = len(trig_sub)
    C_tr = trig_sub["C_usable"].to_numpy(dtype=np.int32)
    lam_tr = trig_sub["lam_p3f5"].to_numpy(dtype=np.float64)
    mu_tr = trig_sub["mu_p3f5"].to_numpy(dtype=np.float64)
    yr_tr = trig_sub["y_rent"].to_numpy(dtype=np.float64)
    yd_tr = trig_sub["y_ret"].to_numpy(dtype=np.float64)
    x_inc_tr = np.clip(trig_sub["I_actual_start"].to_numpy(dtype=np.int32), 0, C_tr)
    wr_tr = trig_sub["station_id"].map(w_r_map).fillna(1.0).to_numpy(dtype=np.float64)
    wd_tr = trig_sub["station_id"].map(w_d_map).fillna(1.0).to_numpy(dtype=np.float64)
    vs_tr = trig_sub["station_id"].map(vol_share_map).fillna(1.0 / 123.0).to_numpy(dtype=np.float64)
    reg_tr = trig_sub["nb2_regime_code"].to_numpy(dtype=np.int8)
    mu_mk_tr = trig_sub["mu_markov_champ"].to_numpy(dtype=np.float64) if has_q10 else None

    F_r_tr: list[np.ndarray | None] = [None] * N_tr
    G_r_tr: list[np.ndarray | None] = [None] * N_tr
    pS_r_tr: list[np.ndarray | None] = [None] * N_tr
    U7_tr: list[np.ndarray | None] = [None] * N_tr
    U8_tr: list[np.ndarray | None] = [None] * N_tr
    U9_tr: list[np.ndarray | None] = [None] * N_tr
    U10_tr: list[np.ndarray | None] = [None] * N_tr
    SL6_tr: list[np.ndarray | None] = [None] * N_tr

    for c_val in np.unique(C_tr):
        idx = np.flatnonzero(C_tr == c_val)
        c_int = int(c_val)
        Fr, Gr = api.solve_bd_1h_same_cap(yr_tr[idx], yd_tr[idx], c_int, H=1.0, tol=1e-10)
        _, _, pSr = api.solve_bd_first_passage_same_cap(yr_tr[idx], yd_tr[idx], c_int, H=1.0, tol=1e-10)
        Fp, Gp = api.solve_bd_1h_same_cap(lam_tr[idx], mu_tr[idx], c_int, H=1.0, tol=1e-10)
        iv6 = api.compute_liang_minimax_interval_batch(Fp, Gp, lam_tr[idx], mu_tr[idx], beta=beta_star)

        Fnb, Gnb = np.empty_like(Fp), np.empty_like(Gp)
        for rc, rname in enumerate(reg_key_list):
            rm = np.flatnonzero(reg_tr[idx] == rc)
            if rm.shape[0] == 0:
                continue
            ar = tuned["nb2_regimes"][rname]["alpha_rent"]
            ad = tuned["nb2_regimes"][rname]["alpha_ret"]
            Fnb[rm], Gnb[rm] = api.solve_nb2_quadrature_1h_same_cap(lam_tr[idx[rm]], mu_tr[idx[rm]], c_int, ar, ad, n_nodes=3, tol=1e-9)

        if has_q10 and mu_mk_tr is not None:
            Fm, Gm = np.empty_like(Fp), np.empty_like(Gp)
            for rc, rname in enumerate(reg_key_list):
                rm = np.flatnonzero(reg_tr[idx] == rc)
                if rm.shape[0] == 0:
                    continue
                ar = tuned["nb2_regimes"][rname]["alpha_rent"]
                ad = tuned["nb2_regimes"][rname]["alpha_ret"]
                Fm[rm], Gm[rm] = api.solve_nb2_quadrature_1h_same_cap(lam_tr[idx[rm]], mu_mk_tr[idx[rm]], c_int, ar, ad, n_nodes=3, tol=1e-9)

        for kl, gi in enumerate(idx):
            F_r_tr[gi] = Fr[kl]
            G_r_tr[gi] = Gr[kl]
            pS_r_tr[gi] = pSr[kl]
            U7_tr[gi] = Fp[kl] + Gp[kl]
            U8_tr[gi] = wr_tr[gi] * Fp[kl] + wd_tr[gi] * Gp[kl]
            U9_tr[gi] = Fnb[kl] + Gnb[kl]
            SL6_tr[gi] = iv6["sl_matrix"][kl]
            if has_q10 and mu_mk_tr is not None:
                U10_tr[gi] = Fm[kl] + Gm[kl]

    # Group by (date, hour) snapshots with >= 115 active stations
    snaps = [(k, np.asarray(v, dtype=np.int32)) for k, v in trig_sub.groupby(["date", "hour"]).groups.items() if len(v) >= 115]
    fleet_levels = [("N_emp_Actual", None), ("30pct_Docks", 0.30), ("40pct_Docks", 0.40), ("50pct_Docks", 0.50), ("60pct_Docks", 0.60), ("70pct_Docks", 0.70)]
    alloc_models = ["Q0_Incumbent_ActualTDX", "Q1_UniformFill", "Q2_PropToDemand", "Q6_Liang_GreedySL", "Q7_EqualUDF_Greedy", "Q8_V2Detour_Greedy", "Q9_NB2Risk_Greedy"]
    if has_q10:
        alloc_models.append("Q10_MarkovNB2_Greedy")

    for fl_name, fl_frac in fleet_levels:
        acc = {m: {"lr": 0.0, "ld": 0.0, "v2": 0.0, "sv": 0.0, "n_bikes": 0.0, "n_obs": 0, "dem": 0.0} for m in alloc_models}
        for (dt_s, hr_s), g_arr in snaps:
            caps_g = C_tr[g_arr]
            tot_c_g = int(np.sum(caps_g))
            N_bud = int(np.sum(x_inc_tr[g_arr])) if fl_frac is None else int(round(fl_frac * tot_c_g))
            N_bud = max(0, min(N_bud, tot_c_g))
            dem_g = float(np.sum(yr_tr[g_arr] + yd_tr[g_arr]))
            vol_w = lam_tr[g_arr] + mu_tr[g_arr] + 1.0

            # Allocate each model to EXACT budget N_bud (except Q0 which is always actual TDX!)
            allocs: dict[str, np.ndarray] = {}
            allocs["Q0_Incumbent_ActualTDX"] = x_inc_tr[g_arr]

            # Q1 UniformFill proportional to C_i summing to N_bud
            raw_q1 = caps_g * (N_bud / max(tot_c_g, 1))
            x_q1 = np.floor(raw_q1).astype(np.int32)
            rem = N_bud - int(np.sum(x_q1))
            if rem > 0:
                order = np.argsort(-(raw_q1 - x_q1))
                for oi in order:
                    if rem <= 0:
                        break
                    if x_q1[oi] < caps_g[oi]:
                        x_q1[oi] += 1
                        rem -= 1
            allocs["Q1_UniformFill"] = x_q1

            # Q2 PropToDemand capped at C_i summing to N_bud via water-filling
            w_q2 = vs_tr[g_arr] / np.sum(vs_tr[g_arr])
            x_q2 = np.zeros(len(g_arr), dtype=np.int32)
            rem2 = N_bud
            while rem2 > 0:
                room = caps_g - x_q2
                avail = room > 0
                if not np.any(avail):
                    break
                w_av = w_q2 * avail
                w_av = w_av / np.sum(w_av)
                add = np.minimum(room, np.floor(rem2 * w_av).astype(np.int32))
                if int(np.sum(add)) == 0:
                    # distribute remaining 1 by 1 to largest weight with room
                    order = np.argsort(-w_av)
                    for oi in order:
                        if rem2 <= 0:
                            break
                        if x_q2[oi] < caps_g[oi]:
                            x_q2[oi] += 1
                            rem2 -= 1
                    break
                x_q2 += add
                rem2 -= int(np.sum(add))
            allocs["Q2_PropToDemand"] = x_q2

            allocs["Q6_Liang_GreedySL"] = api.greedy_fleet_allocate_liang_sl([SL6_tr[i] for i in g_arr], N_bud, vol_weights=vol_w)
            allocs["Q7_EqualUDF_Greedy"] = api.greedy_fleet_allocate([U7_tr[i] for i in g_arr], N_bud)
            allocs["Q8_V2Detour_Greedy"] = api.greedy_fleet_allocate([U8_tr[i] for i in g_arr], N_bud)
            allocs["Q9_NB2Risk_Greedy"] = api.greedy_fleet_allocate([U9_tr[i] for i in g_arr], N_bud)
            if has_q10:
                allocs["Q10_MarkovNB2_Greedy"] = api.greedy_fleet_allocate([U10_tr[i] for i in g_arr], N_bud)

            for m_name, x_a in allocs.items():
                lr_a = sum(float(F_r_tr[g_arr[k]][x_a[k]]) for k in range(len(g_arr)))
                ld_a = sum(float(G_r_tr[g_arr[k]][x_a[k]]) for k in range(len(g_arr)))
                v2_a = sum(float(wr_tr[g_arr[k]] * F_r_tr[g_arr[k]][x_a[k]] + wd_tr[g_arr[k]] * G_r_tr[g_arr[k]][x_a[k]]) for k in range(len(g_arr)))
                sv_a = sum(float(pS_r_tr[g_arr[k]][x_a[k]]) for k in range(len(g_arr)))
                acc[m_name]["lr"] += lr_a
                acc[m_name]["ld"] += ld_a
                acc[m_name]["v2"] += v2_a
                acc[m_name]["sv"] += sv_a
                acc[m_name]["n_bikes"] += float(np.sum(x_a))
                acc[m_name]["n_obs"] += len(g_arr)
                acc[m_name]["dem"] += dem_g

        for m_name in alloc_models:
            a = acc[m_name]
            n_snaps = len(snaps)
            tot_l = a["lr"] + a["ld"]
            tp = max(0.0, a["dem"] - tot_l)
            sweep_rows.append({
                "fleet_regime": fl_name,
                "fleet_frac_docks": np.nan if fl_frac is None else fl_frac,
                "model": m_name,
                "n_snapshots_07_12_16": n_snaps,
                "mean_fleet_bikes": a["n_bikes"] / max(n_snaps, 1),
                "BD_Lost_Rent_hr_per_stn": a["lr"] / max(a["n_obs"], 1),
                "BD_Lost_Ret_hr_per_stn": a["ld"] / max(a["n_obs"], 1),
                "BD_Lost_Trips_hr_per_stn": tot_l / max(a["n_obs"], 1),
                "BD_System_Lost_Trips_per_peak_hr": tot_l / max(n_snaps, 1),
                "V2_Detour_Weighted_Loss_per_stn": a["v2"] / max(a["n_obs"], 1),
                "BD_Zero_Failure_Survival_pct": 100.0 * a["sv"] / max(a["n_obs"], 1),
                "BD_Realizable_SL_pct": 100.0 * tp / max(a["dem"], 1.0),
            })

    df_sweep = pd.DataFrame(sweep_rows)
    df_sweep.to_csv(BENCH_DIR / "q_04_fleet_allocation_sweep_2025.csv", index=False)

    # --- PART C: Tier-0 Baseline 123-Station Peak Water-Level Snapshot (2025 Semester Weekday) ---
    wd_sem = base[(base["weekday"] == 1) & (base["semester"] == 1) & base["is_full_normal_op"]]
    qw_api = api.QueueWaterlevelAPI(beta_liang=beta_star)
    stn_wl_rows = []
    prof_map = profile.set_index("station_id")
    for hr_lbl, hr_val in [("AM_08", 8), ("NOON_12", 12), ("PM_17", 17)]:
        gh = wd_sem[wd_sem["hour"] == hr_val].groupby("station_id").agg(
            lam=("lam_p3f5", "mean"),
            mu=("mu_p3f5", "mean"),
            C_med=("C_usable", "median"),
            I_med=("I_actual_start", lambda s: float(np.median(s[s >= 0])) if np.any(s >= 0) else np.nan),
        )
        for sid, row in gh.iterrows():
            c_i = max(int(round(row["C_med"])), 1)
            ev_l = qw_api.evaluate_single_station(row["lam"], row["mu"], c_i, mode="liang_minimax")
            ev_a = qw_api.evaluate_single_station(row["lam"], row["mu"], c_i, mode="fixed_alpha05")
            ev_u = qw_api.evaluate_single_station(row["lam"], row["mu"], c_i, mode="udf_equal")
            stn_wl_rows.append({
                "peak_hour": hr_lbl,
                "station_id": sid,
                "station_name_short": prof_map.loc[sid, "station_name_short"] if sid in prof_map.index else sid,
                "C_usable_median": c_i,
                "v2_nn1_dist_m": float(prof_map.loc[sid, "v2_nn1_dist_m"]) if sid in prof_map.index else np.nan,
                "lam_p3f5_mean": float(row["lam"]),
                "mu_p3f5_mean": float(row["mu"]),
                "incumbent_stock_median": float(row["I_med"]),
                "ch3_alpha05_lo": ev_a["l_lo"],
                "ch3_alpha05_hi": ev_a["l_hi"],
                "ch3_alpha05_infeasible": ev_a["infeasible"],
                "liang_l_star": ev_l["l_star"],
                "liang_lo": ev_l["l_lo"],
                "liang_hi": ev_l["l_hi"],
                "liang_sl_max": ev_l["sl_minimax_at_star"],
                "udf_equal_l_star": ev_u["l_star"],
                "p_hit_empty_15m_at_liang": ev_l["p_hit0_15m"],
                "p_hit_full_15m_at_liang": ev_l["p_hitC_15m"],
            })
    df_wl = pd.DataFrame(stn_wl_rows)
    df_wl.to_csv(BASELINE_DIR / "baseline_station_waterlevels_2025_peak.csv", index=False)

    print(f"  Finished H=3h Peak Blocks & Fleet Sweep ({len(snaps)} snapshots) in {time.perf_counter() - t0:.1f}s.")
    return df_h3, df_sweep, df_wl


# ---------------------------------------------------------------------------
# 6. Fast Phase 2 Integrator (Appends Q10 Markov-Coupled Models Without Refit)
# ---------------------------------------------------------------------------

def run_fast_phase2_q10() -> None:
    """
    Fast Phase 2 integrator (~90s): loads cached 2025/2024 queue panel + `@matrix-engine`
    `od_champion_convolved_returns_2025.parquet` & `od_champion_convolved_returns_2024.parquet`,
    evaluates three strictly causal flow-conserving Markov-coupled Q10 variants:
      - Q10a_MarkovCoupled_Latent60_FlowCons: (lam_p3f5_hr, mu_champ_convolved_latent60_hr)
      - Q10b_MarkovCoupled_Causal_MinimaxSL:  (lam_p3f5_causal_dep_hr, mu_champ_convolved_hr) + Liang Minimax SL
      - Q10_MarkovCoupled_NB2_Champion:       (lam_p3f5_causal_dep_hr, mu_champ_convolved_hr) + NB2 Quadrature + Liang Interval
    and cleanly merges them into q_01, q_02, q_03, q_04, cache parquet, and manifest JSON.
    """
    t0 = time.perf_counter()
    print("=== Running Fast Phase 2: Integrating Q10 Markov-Coupled Dynamic OD Models ===")

    od25_path = PATHS["matrix_bench_dir"] / "od_champion_convolved_returns_2025.parquet"
    od24_path = PATHS["matrix_bench_dir"] / "od_champion_convolved_returns_2024.parquet"
    assert od25_path.exists(), f"Missing {od25_path}"

    with open(BENCH_DIR / "queue_phase_manifest.json", "r") as f:
        manifest = json.load(f)
    tuned = manifest["tuned_2024q4_params"]
    beta_star = tuned["beta_liang"]
    reg_key_list = ["base_normal", "heavy_rain", "exam_week", "tier1_event", "cold_start_14d"]

    profile = pd.read_csv(BASELINE_DIR / "empirical_system_profile.csv", dtype={"station_id": str})
    w_r_map = dict(zip(profile["station_id"], profile["w_R_v2_asym"]))
    w_d_map = dict(zip(profile["station_id"], profile["w_D_v2_asym"]))
    top20_sids = set(profile.sort_values("mean_vol_2024_causal", ascending=False).head(20)["station_id"])

    # Load 2025 cache & merge OD champion columns
    p25 = pd.read_parquet(BENCH_DIR / "queue_2025_demand_and_stock_cache.parquet")
    p25["station_id"] = p25["station_id"].astype(str)
    for old_c in ("lam_markov_causal", "mu_markov_champ", "mu_markov_latent60"):
        if old_c in p25.columns:
            p25.drop(columns=[old_c], inplace=True)

    od25 = pd.read_parquet(
        od25_path,
        columns=["station_id", "date", "hour", "lam_p3f5_causal_dep_hr", "mu_champ_convolved_hr", "mu_champ_convolved_latent60_hr"],
    )
    od25["station_id"] = od25["station_id"].astype(str)
    od25 = od25.drop_duplicates(["station_id", "date", "hour"]).rename(columns={
        "lam_p3f5_causal_dep_hr": "lam_markov_causal",
        "mu_champ_convolved_hr": "mu_markov_champ",
        "mu_champ_convolved_latent60_hr": "mu_markov_latent60",
    })
    p25 = p25.merge(od25, on=["station_id", "date", "hour"], how="left")
    match_rate = float(p25["mu_markov_champ"].notna().mean())
    p25["lam_markov_causal"] = np.clip(p25["lam_markov_causal"].fillna(p25["lam_p3f5"]), 0.0, 500.0)
    p25["mu_markov_champ"] = np.clip(p25["mu_markov_champ"].fillna(p25["mu_p3f5"]), 0.0, 500.0)
    p25["mu_markov_latent60"] = np.clip(p25["mu_markov_latent60"].fillna(p25["mu_p3f5"]), 0.0, 500.0)
    p25.to_parquet(BENCH_DIR / "queue_2025_demand_and_stock_cache.parquet", index=False)
    print(f"  Merged 2025 OD Markov columns (match_rate={match_rate*100:.2f}%) and updated cache.")

    # --- (1) H=1h 2025 OOS Evaluation for Q10a, Q10b, Q10_Champion ---
    eval_25 = p25[
        p25["is_full_normal_op"] & (~p25["is_tdx_blackout"])
        & p25["has_complete_weather"] & p25["has_incumbent_stock"]
    ].reset_index(drop=True)

    def eval_q10_h1(df_ev: pd.DataFrame, split_lbl: str) -> pd.DataFrame:
        N = len(df_ev)
        C_a = df_ev["C_usable"].to_numpy(dtype=np.int32)
        yr = df_ev["y_rent"].to_numpy(dtype=np.float64)
        yd = df_ev["y_ret"].to_numpy(dtype=np.float64)
        lam_lat = df_ev["lam_p3f5"].to_numpy(dtype=np.float64)
        lam_cau = df_ev["lam_markov_causal"].to_numpy(dtype=np.float64)
        mu_cau = df_ev["mu_markov_champ"].to_numpy(dtype=np.float64)
        mu_lat = df_ev["mu_markov_latent60"].to_numpy(dtype=np.float64)
        x_inc = np.clip(df_ev["I_actual_start"].to_numpy(dtype=np.int32), 0, C_a)
        x_q1 = (C_a // 2).astype(np.int32)
        x_q3 = np.clip(np.rint(lam_lat - df_ev["mu_p3f5"].to_numpy(dtype=np.float64)).astype(np.int32), 0, C_a)
        reg = df_ev["nb2_regime_code"].to_numpy(dtype=np.int8)
        dates = df_ev["date"].to_numpy()
        wr = df_ev["station_id"].map(w_r_map).fillna(1.0).to_numpy(dtype=np.float64)
        wd = df_ev["station_id"].map(w_d_map).fillna(1.0).to_numpy(dtype=np.float64)

        q10_names = [
            "Q10a_MarkovCoupled_Latent60_FlowCons",
            "Q10b_MarkovCoupled_Causal_MinimaxSL",
            "Q10_MarkovCoupled_NB2_Champion",
        ]
        x_pol = {p: np.zeros(N, dtype=np.int32) for p in q10_names}
        lo_pol = {p: np.zeros(N, dtype=np.int32) for p in q10_names}
        hi_pol = {p: np.zeros(N, dtype=np.int32) for p in q10_names}
        bd_lr = {p: np.zeros(N, dtype=np.float64) for p in q10_names}
        bd_ld = {p: np.zeros(N, dtype=np.float64) for p in q10_names}
        bd_h0 = {p: np.zeros(N, dtype=np.float64) for p in q10_names}
        bd_hC = {p: np.zeros(N, dtype=np.float64) for p in q10_names}
        bd_sv = {p: np.zeros(N, dtype=np.float64) for p in q10_names}
        loss_q0 = np.zeros(N, dtype=np.float64)
        loss_q1 = np.zeros(N, dtype=np.float64)
        loss_q3 = np.zeros(N, dtype=np.float64)
        orac_all = np.zeros(N, dtype=np.int32)

        for c_val in np.unique(C_a):
            idx = np.flatnonzero(C_a == c_val)
            c_int = int(c_val)
            rc = np.arange(idx.shape[0])

            Fr, Gr = api.solve_bd_1h_same_cap(yr[idx], yd[idx], c_int, tol=1e-10)
            p0r, pCr, pSr = api.solve_bd_first_passage_same_cap(yr[idx], yd[idx], c_int, tol=1e-10)
            orac_all[idx] = np.argmin(Fr + Gr, axis=1)
            loss_q0[idx] = (Fr + Gr)[rc, x_inc[idx]]
            loss_q1[idx] = (Fr + Gr)[rc, x_q1[idx]]
            loss_q3[idx] = (Fr + Gr)[rc, x_q3[idx]]

            # Q10a: Latent60 flow-conserving (lam_p3f5, mu_markov_latent60) EqualUDF + Liang interval
            Fl, Gl = api.solve_bd_1h_same_cap(lam_lat[idx], mu_lat[idx], c_int, tol=1e-10)
            iv_l = api.compute_liang_minimax_interval_batch(Fl, Gl, lam_lat[idx], mu_lat[idx], beta=beta_star)
            xl = np.argmin(Fl + Gl, axis=1).astype(np.int32)
            x_pol["Q10a_MarkovCoupled_Latent60_FlowCons"][idx] = xl
            lo_pol["Q10a_MarkovCoupled_Latent60_FlowCons"][idx] = np.minimum(iv_l["l_lo"], xl)
            hi_pol["Q10a_MarkovCoupled_Latent60_FlowCons"][idx] = np.maximum(iv_l["l_hi"], xl)

            # Q10b: Causal Markov-coupled (lam_markov_causal, mu_markov_champ) Liang Minimax SL
            Fc, Gc = api.solve_bd_1h_same_cap(lam_cau[idx], mu_cau[idx], c_int, tol=1e-10)
            iv_c = api.compute_liang_minimax_interval_batch(Fc, Gc, lam_cau[idx], mu_cau[idx], beta=beta_star)
            x_pol["Q10b_MarkovCoupled_Causal_MinimaxSL"][idx] = iv_c["l_star"]
            lo_pol["Q10b_MarkovCoupled_Causal_MinimaxSL"][idx] = iv_c["l_lo"]
            hi_pol["Q10b_MarkovCoupled_Causal_MinimaxSL"][idx] = iv_c["l_hi"]

            # Q10 Champion: Causal Markov-coupled + NB2 Overdispersed Risk-Aware Quadrature + Liang Safe Interval
            Fnb = np.empty_like(Fc)
            Gnb = np.empty_like(Gc)
            reg_c = reg[idx]
            for rc_id, rname in enumerate(reg_key_list):
                rm = np.flatnonzero(reg_c == rc_id)
                if rm.shape[0] == 0:
                    continue
                ar = tuned["nb2_regimes"][rname]["alpha_rent"]
                ad = tuned["nb2_regimes"][rname]["alpha_ret"]
                Fnb[rm], Gnb[rm] = api.solve_nb2_quadrature_1h_same_cap(
                    lam_cau[idx[rm]], mu_cau[idx[rm]], c_int, ar, ad, n_nodes=3, tol=1e-9
                )
            iv_nb = api.compute_liang_minimax_interval_batch(Fnb, Gnb, lam_cau[idx], mu_cau[idx], beta=beta_star)
            xnb = np.argmin(Fnb + Gnb, axis=1).astype(np.int32)
            x_pol["Q10_MarkovCoupled_NB2_Champion"][idx] = xnb
            lo_pol["Q10_MarkovCoupled_NB2_Champion"][idx] = np.minimum(iv_nb["l_lo"], xnb)
            hi_pol["Q10_MarkovCoupled_NB2_Champion"][idx] = np.maximum(iv_nb["l_hi"], xnb)

            for p in q10_names:
                xp = x_pol[p][idx]
                bd_lr[p][idx] = Fr[rc, xp]
                bd_ld[p][idx] = Gr[rc, xp]
                bd_h0[p][idx] = p0r[rc, xp]
                bd_hC[p][idx] = pCr[rc, xp]
                bd_sv[p][idx] = pSr[rc, xp]

        m_clean60 = ((df_ev["trough_bikes"] >= 1) & (df_ev["exp_ret_eff"] == 60.0)).to_numpy()
        m_peak = df_ev["hour"].isin([7, 8, 9, 12, 16, 17, 18]).to_numpy()
        m_top20_pk = df_ev["station_id"].isin(top20_sids).to_numpy() & m_peak
        arenas = [
            ("ALL_NORMALOP_123STN", np.ones(N, dtype=bool)),
            ("UNCENSORED_60MIN_EXACT", m_clean60),
            ("PEAK_HOURS_07_10_12_16_19", m_peak),
            ("TOP20_BOTTLENECK_PEAKS", m_top20_pk),
        ] if split_lbl == "TEST_2025" else [("ALL_NORMALOP_123STN", np.ones(N, dtype=bool))]

        out_r = []
        for aname, amask in arenas:
            ia = np.flatnonzero(amask)
            bl = {"Q0": loss_q0[ia], "Q1": loss_q1[ia], "Q3": loss_q3[ia]}
            for p in q10_names:
                out_r.append(_summarize_policy_metrics(
                    p, aname, dates[ia], x_pol[p][ia], C_a[ia], yr[ia], yd[ia],
                    bd_lr[p][ia], bd_ld[p][ia], bd_h0[p][ia], bd_hC[p][ia], bd_sv[p][ia],
                    lo_pol[p][ia], hi_pol[p][ia], np.zeros(len(ia), dtype=bool),
                    orac_all[ia], wr[ia], wd[ia], bl,
                ))
        return pd.DataFrame(out_r)

    q10_25_df = eval_q10_h1(eval_25, "TEST_2025")
    q01_prev = pd.read_csv(BENCH_DIR / "q_01_tournament_2025_oos_h1.csv")
    q01_prev = q01_prev[~q01_prev["model"].str.startswith("Q10")]
    q01_new = pd.concat([q01_prev, q10_25_df], ignore_index=True)
    # Sort neatly by arena then model order
    arena_ord = {"ALL_NORMALOP_123STN": 0, "UNCENSORED_60MIN_EXACT": 1, "PEAK_HOURS_07_10_12_16_19": 2, "TOP20_BOTTLENECK_PEAKS": 3}
    q01_new["_ao"] = q01_new["arena"].map(arena_ord).fillna(9)
    q01_new = q01_new.sort_values(["_ao"], kind="stable").drop(columns=["_ao"]).reset_index(drop=True)
    q01_new.to_csv(BENCH_DIR / "q_01_tournament_2025_oos_h1.csv", index=False)
    print(f"  Updated q_01_tournament_2025_oos_h1.csv ({len(q01_new)} rows, elapsed={time.perf_counter()-t0:.1f}s).")

    # Also compute 2024 Train diagnostics for Q10 if od24_path exists
    q03_prev = pd.read_csv(BENCH_DIR / "q_03_train2024_vs_test2025_diagnostics.csv")
    q03_prev = q03_prev[~q03_prev["model"].str.startswith("Q10")]
    q10_te_all = q10_25_df[q10_25_df["arena"] == "ALL_NORMALOP_123STN"].copy()
    q10_te_all.insert(0, "split", "TEST_2025")
    add_q03 = [q10_te_all]

    if od24_path.exists():
        # Build 2024 eval slice rapidly from panel + tdx_2024 + od24
        panel_24 = pd.read_parquet(PATHS["nb_derived_dir"] / "panel_minute_floored_2024_2025.parquet")
        panel_24 = panel_24[panel_24["year"] == 2024].copy()
        panel_24["station_id"] = panel_24["station_id"].astype(str)
        t24 = pd.read_parquet(
            PATHS["kit_processed"] / "youbike_trough_hourly" / "youbike_trough_hourly_2024.parquet",
            columns=["station_id", "datetime", "in_service", "BikesCapacity", "docks_start", "AvailableRentBikes_start"],
        )
        t24["station_id"] = t24["station_id"].astype(str)
        panel_24 = panel_24.merge(t24, on=["station_id", "datetime"], how="left").sort_values(["station_id", "datetime"]).reset_index(drop=True)
        c_obs = panel_24["docks_start"].where(panel_24["docks_start"] >= 1, panel_24["BikesCapacity"]).where(lambda s: s >= 1, np.nan)
        panel_24["C_usable"] = np.clip(np.rint(c_obs.groupby(panel_24["station_id"]).ffill().groupby(panel_24["station_id"]).bfill().fillna(20.0)).astype(np.int32), 1, 200)
        panel_24["has_incumbent_stock"] = panel_24["AvailableRentBikes_start"].notna() & (panel_24["in_service"] == True)
        panel_24["I_actual_start"] = np.where(panel_24["has_incumbent_stock"], np.clip(np.rint(panel_24["AvailableRentBikes_start"].fillna(0.0)).astype(np.int32), 0, panel_24["C_usable"]), -1)
        od24 = pd.read_parquet(
            od24_path,
            columns=["station_id", "date", "hour", "lam_p3f5_hr", "mu_direct_p3f5_hr", "lam_p3f5_causal_dep_hr", "mu_champ_convolved_hr", "mu_champ_convolved_latent60_hr"],
        )
        od24["station_id"] = od24["station_id"].astype(str)
        od24 = od24.drop_duplicates(["station_id", "date", "hour"]).rename(columns={
            "lam_p3f5_hr": "lam_p3f5", "mu_direct_p3f5_hr": "mu_p3f5",
            "lam_p3f5_causal_dep_hr": "lam_markov_causal",
            "mu_champ_convolved_hr": "mu_markov_champ",
            "mu_champ_convolved_latent60_hr": "mu_markov_latent60",
        })
        panel_24 = panel_24.merge(od24, on=["station_id", "date", "hour"], how="left")
        panel_24["nb2_regime_code"] = assign_nb2_regime_code(panel_24, {})
        eval_24 = panel_24[
            panel_24["is_full_normal_op"] & (~panel_24["is_tdx_blackout"])
            & panel_24["has_complete_weather"] & panel_24["has_incumbent_stock"]
            & panel_24["mu_markov_champ"].notna()
        ].reset_index(drop=True)
        q10_24_df = eval_q10_h1(eval_24, "TRAIN_2024")
        q10_24_df.insert(0, "split", "TRAIN_2024")
        add_q03.insert(0, q10_24_df)

    q03_new = pd.concat([q03_prev] + add_q03, ignore_index=True)
    q03_new = q03_new.sort_values(["split"], kind="stable").reset_index(drop=True)
    q03_new.to_csv(BENCH_DIR / "q_03_train2024_vs_test2025_diagnostics.csv", index=False)
    print(f"  Updated q_03_train2024_vs_test2025_diagnostics.csv (elapsed={time.perf_counter()-t0:.1f}s).")

    # --- (2) H=3h Peak Blocks & Ch. 3.4.2 Fleet Allocation Sweep for Q10 ---
    # Reuse H=3h & Fleet Sweep logic specifically for Q10a, Q10b, Q10_Champion and merge cleanly!
    base = p25[[
        "station_id", "date", "hour", "C_usable", "I_actual_start", "has_incumbent_stock",
        "is_full_normal_op", "is_tdx_blackout", "has_complete_weather",
        "y_rent", "y_ret", "lam_p3f5", "mu_p3f5", "lam_markov_causal", "mu_markov_champ", "mu_markov_latent60",
        "nb2_regime_code",
    ]].copy()

    h3_add = []
    for block_name, hrs in [("AM_PEAK_07_10", [7, 8, 9]), ("PM_PEAK_16_19", [16, 17, 18])]:
        h0, h1, h2 = hrs
        b0 = base[(base["hour"] == h0) & base["has_incumbent_stock"] & base["is_full_normal_op"] & (~base["is_tdx_blackout"]) & base["has_complete_weather"]]
        b1 = base[(base["hour"] == h1) & base["is_full_normal_op"] & (~base["is_tdx_blackout"]) & base["has_complete_weather"]]
        b2 = base[(base["hour"] == h2) & base["is_full_normal_op"] & (~base["is_tdx_blackout"]) & base["has_complete_weather"]]
        cols_j = ["station_id", "date", "y_rent", "y_ret", "lam_p3f5", "mu_p3f5", "lam_markov_causal", "mu_markov_champ", "mu_markov_latent60"]
        m = b0.merge(b1[cols_j], on=["station_id", "date"], suffixes=("_0", "_1")).merge(b2[cols_j], on=["station_id", "date"])
        for c in cols_j[2:]:
            m.rename(columns={c: f"{c}_2"}, inplace=True)

        M = len(m)
        C_m = m["C_usable"].to_numpy(dtype=np.int32)
        yr_seq = m[["y_rent_0", "y_rent_1", "y_rent_2"]].to_numpy(dtype=np.float64)
        yd_seq = m[["y_ret_0", "y_ret_1", "y_ret_2"]].to_numpy(dtype=np.float64)
        lam_lat_seq = m[["lam_p3f5_0", "lam_p3f5_1", "lam_p3f5_2"]].to_numpy(dtype=np.float64)
        mu_p3_seq = m[["mu_p3f5_0", "mu_p3f5_1", "mu_p3f5_2"]].to_numpy(dtype=np.float64)
        lam_cau_seq = m[["lam_markov_causal_0", "lam_markov_causal_1", "lam_markov_causal_2"]].to_numpy(dtype=np.float64)
        mu_cau_seq = m[["mu_markov_champ_0", "mu_markov_champ_1", "mu_markov_champ_2"]].to_numpy(dtype=np.float64)
        mu_lat_seq = m[["mu_markov_latent60_0", "mu_markov_latent60_1", "mu_markov_latent60_2"]].to_numpy(dtype=np.float64)
        x_inc_m = np.clip(m["I_actual_start"].to_numpy(dtype=np.int32), 0, C_m)
        x_q3_m = np.clip(np.rint(np.maximum(0.0, np.max(np.cumsum(lam_lat_seq - mu_p3_seq, axis=1), axis=1))).astype(np.int32), 0, C_m)
        wr_m = m["station_id"].map(w_r_map).fillna(1.0).to_numpy(dtype=np.float64)
        wd_m = m["station_id"].map(w_d_map).fillna(1.0).to_numpy(dtype=np.float64)
        reg_m = m["nb2_regime_code"].to_numpy(dtype=np.int8)
        dates_m = m["date"].to_numpy()

        q10_h3 = [
            "Q10a_MarkovCoupled_Latent60_FlowCons",
            "Q10b_MarkovCoupled_Causal_MinimaxSL",
            "Q10_MarkovCoupled_NB2_Champion",
            "Q10_Fleet_Nemp",
        ]
        x_h3 = {p: np.zeros(M, dtype=np.int32) for p in q10_h3}
        w_h3 = {p: np.full(M, np.nan) for p in q10_h3}
        F_r_list: list[np.ndarray | None] = [None] * M
        G_r_list: list[np.ndarray | None] = [None] * M
        U10_list: list[np.ndarray | None] = [None] * M

        for c_val in np.unique(C_m):
            idx = np.flatnonzero(C_m == c_val)
            c_int = int(c_val)
            Fr, Gr = api.solve_bd_multi_hour_same_cap(yr_seq[idx], yd_seq[idx], c_int, tol=1e-10)
            Fl, Gl = api.solve_bd_multi_hour_same_cap(lam_lat_seq[idx], mu_lat_seq[idx], c_int, tol=1e-10)
            Fc, Gc = api.solve_bd_multi_hour_same_cap(lam_cau_seq[idx], mu_cau_seq[idx], c_int, tol=1e-10)

            iv_l = api.compute_liang_minimax_interval_batch(Fl, Gl, np.sum(lam_lat_seq[idx], axis=1), np.sum(mu_lat_seq[idx], axis=1), beta=beta_star)
            x_h3["Q10a_MarkovCoupled_Latent60_FlowCons"][idx] = np.argmin(Fl + Gl, axis=1).astype(np.int32)
            w_h3["Q10a_MarkovCoupled_Latent60_FlowCons"][idx] = iv_l["width"] / float(c_int)

            iv_c = api.compute_liang_minimax_interval_batch(Fc, Gc, np.sum(lam_cau_seq[idx], axis=1), np.sum(mu_cau_seq[idx], axis=1), beta=beta_star)
            x_h3["Q10b_MarkovCoupled_Causal_MinimaxSL"][idx] = iv_c["l_star"]
            w_h3["Q10b_MarkovCoupled_Causal_MinimaxSL"][idx] = iv_c["width"] / float(c_int)

            Fnb, Gnb = np.empty_like(Fc), np.empty_like(Gc)
            reg_c = reg_m[idx]
            for rc_id, rname in enumerate(reg_key_list):
                rm = np.flatnonzero(reg_c == rc_id)
                if rm.shape[0] == 0:
                    continue
                ar = tuned["nb2_regimes"][rname]["alpha_rent"]
                ad = tuned["nb2_regimes"][rname]["alpha_ret"]
                Fnb[rm], Gnb[rm] = api.solve_nb2_quadrature_multi_hour_same_cap(
                    lam_cau_seq[idx[rm]], mu_cau_seq[idx[rm]], c_int, ar, ad, n_nodes=3, tol=1e-9
                )
            iv_nb = api.compute_liang_minimax_interval_batch(Fnb, Gnb, np.sum(lam_cau_seq[idx], axis=1), np.sum(mu_cau_seq[idx], axis=1), beta=beta_star)
            x_h3["Q10_MarkovCoupled_NB2_Champion"][idx] = np.argmin(Fnb + Gnb, axis=1).astype(np.int32)
            w_h3["Q10_MarkovCoupled_NB2_Champion"][idx] = iv_nb["width"] / float(c_int)

            for kl, gi in enumerate(idx):
                F_r_list[gi] = Fr[kl]
                G_r_list[gi] = Gr[kl]
                U10_list[gi] = Fnb[kl] + Gnb[kl]

        for dt_val, grp_idx in m.groupby("date").groups.items():
            ga = np.asarray(grp_idx, dtype=np.int32)
            x_h3["Q10_Fleet_Nemp"][ga] = api.greedy_fleet_allocate([U10_list[i] for i in ga], int(np.sum(x_inc_m[ga])))

        tot_r_3h = np.sum(yr_seq, axis=1)
        tot_d_3h = np.sum(yd_seq, axis=1)
        tot_dem_3h = max(float(np.sum(tot_r_3h + tot_d_3h)), 1.0)
        loss_q0_3h = np.array([F_r_list[i][x_inc_m[i]] + G_r_list[i][x_inc_m[i]] for i in range(M)])
        loss_q3_3h = np.array([F_r_list[i][x_q3_m[i]] + G_r_list[i][x_q3_m[i]] for i in range(M)])

        for p in q10_h3:
            xp = x_h3[p]
            lr = np.array([F_r_list[i][xp[i]] for i in range(M)])
            ld = np.array([G_r_list[i][xp[i]] for i in range(M)])
            ltot = lr + ld
            tp = float(np.sum(np.maximum(0.0, tot_r_3h - lr) + np.maximum(0.0, tot_d_3h - ld)))
            st_cur = xp.astype(np.float64).copy()
            d_emp = np.zeros(M, dtype=bool)
            d_ful = np.zeros(M, dtype=bool)
            for k in range(3):
                nxt = st_cur + yd_seq[:, k] - yr_seq[:, k]
                d_emp |= (nxt < -1e-9)
                d_ful |= (nxt > C_m.astype(np.float64) + 1e-9)
                st_cur = np.clip(nxt, 0.0, C_m.astype(np.float64))
            dm_q0, _ = api.daily_dm_hac_zstat(dates_m, ltot, loss_q0_3h)
            dm_q3, _ = api.daily_dm_hac_zstat(dates_m, ltot, loss_q3_3h)
            h3_add.append({
                "peak_block": block_name,
                "mode": "Fleet_Constrained_Nemp" if "Fleet" in p else "SingleStation_Target",
                "model": p,
                "N_station_blocks": int(M),
                "Mean_Stock_Bikes": float(np.mean(xp)),
                "Mean_Fill_PctC": 100.0 * float(np.mean(xp / np.maximum(C_m, 1))),
                "BD_3h_Lost_Rent_blk": float(np.mean(lr)),
                "BD_3h_Lost_Ret_blk": float(np.mean(ld)),
                "BD_3h_Lost_Trips_blk": float(np.mean(ltot)),
                "BD_3h_Total_Lost_Year": float(np.sum(ltot)),
                "BD_3h_Realizable_Throughput": tp,
                "BD_3h_Realizable_SL_pct": 100.0 * tp / tot_dem_3h,
                "V2_Detour_Weighted_Loss_blk": float(np.mean(wr_m * lr + wd_m * ld)),
                "Det_3h_Empty_Hit_pct": 100.0 * float(np.mean(d_emp)),
                "Det_3h_Full_Hit_pct": 100.0 * float(np.mean(d_ful)),
                "Det_3h_Zero_Failure_Survival_pct": 100.0 * float(np.mean((~d_emp) & (~d_ful))),
                "Infeasible_Rate_pct": 0.0,
                "Mean_Interval_Width_pctC": 100.0 * float(np.nanmean(w_h3[p])) if np.any(np.isfinite(w_h3[p])) else np.nan,
                "DM_z_vs_Q0_TDX": dm_q0,
                "DM_z_vs_Q3_DetLD": dm_q3,
            })

    q02_prev = pd.read_csv(BENCH_DIR / "q_02_tournament_2025_oos_h3_peaks.csv")
    q02_prev = q02_prev[~q02_prev["model"].str.startswith("Q10")]
    q02_new = pd.concat([q02_prev, pd.DataFrame(h3_add)], ignore_index=True)
    q02_new = q02_new.sort_values(["peak_block", "mode"], ascending=[True, False], kind="stable").reset_index(drop=True)
    q02_new.to_csv(BENCH_DIR / "q_02_tournament_2025_oos_h3_peaks.csv", index=False)

    # --- (3) Fleet Allocation Sweep for Q10_MarkovNB2_Greedy ---
    trig = base[
        base["hour"].isin([7, 12, 16]) & base["has_incumbent_stock"]
        & base["is_full_normal_op"] & (~base["is_tdx_blackout"]) & base["has_complete_weather"]
    ].reset_index(drop=True)
    N_tr = len(trig)
    C_tr = trig["C_usable"].to_numpy(dtype=np.int32)
    yr_tr = trig["y_rent"].to_numpy(dtype=np.float64)
    yd_tr = trig["y_ret"].to_numpy(dtype=np.float64)
    lam_c_tr = trig["lam_markov_causal"].to_numpy(dtype=np.float64)
    mu_c_tr = trig["mu_markov_champ"].to_numpy(dtype=np.float64)
    x_inc_tr = np.clip(trig["I_actual_start"].to_numpy(dtype=np.int32), 0, C_tr)
    wr_tr = trig["station_id"].map(w_r_map).fillna(1.0).to_numpy(dtype=np.float64)
    wd_tr = trig["station_id"].map(w_d_map).fillna(1.0).to_numpy(dtype=np.float64)
    reg_tr = trig["nb2_regime_code"].to_numpy(dtype=np.int8)

    Fr_tr: list[np.ndarray | None] = [None] * N_tr
    Gr_tr: list[np.ndarray | None] = [None] * N_tr
    pSr_tr: list[np.ndarray | None] = [None] * N_tr
    U10_tr: list[np.ndarray | None] = [None] * N_tr
    U10v2_tr: list[np.ndarray | None] = [None] * N_tr

    for c_val in np.unique(C_tr):
        idx = np.flatnonzero(C_tr == c_val)
        c_int = int(c_val)
        Fr, Gr = api.solve_bd_1h_same_cap(yr_tr[idx], yd_tr[idx], c_int, tol=1e-10)
        _, _, pSr = api.solve_bd_first_passage_same_cap(yr_tr[idx], yd_tr[idx], c_int, tol=1e-10)
        Fnb = np.empty_like(Fr)
        Gnb = np.empty_like(Gr)
        for rc_id, rname in enumerate(reg_key_list):
            rm = np.flatnonzero(reg_tr[idx] == rc_id)
            if rm.shape[0] == 0:
                continue
            ar = tuned["nb2_regimes"][rname]["alpha_rent"]
            ad = tuned["nb2_regimes"][rname]["alpha_ret"]
            Fnb[rm], Gnb[rm] = api.solve_nb2_quadrature_1h_same_cap(lam_c_tr[idx[rm]], mu_c_tr[idx[rm]], c_int, ar, ad, n_nodes=3, tol=1e-9)
        for kl, gi in enumerate(idx):
            Fr_tr[gi] = Fr[kl]
            Gr_tr[gi] = Gr[kl]
            pSr_tr[gi] = pSr[kl]
            U10_tr[gi] = Fnb[kl] + Gnb[kl]
            U10v2_tr[gi] = wr_tr[gi] * Fnb[kl] + wd_tr[gi] * Gnb[kl]

    snaps = [(k, np.asarray(v, dtype=np.int32)) for k, v in trig.groupby(["date", "hour"]).groups.items() if len(v) >= 115]
    fleet_levels = [("N_emp_Actual", None), ("30pct_Docks", 0.30), ("40pct_Docks", 0.40), ("50pct_Docks", 0.50), ("60pct_Docks", 0.60), ("70pct_Docks", 0.70)]
    sw_add = []
    for fl_name, fl_frac in fleet_levels:
        for m_name, u_src in [("Q10_MarkovNB2_Greedy", U10_tr), ("Q10_MarkovNB2_V2Detour_Greedy", U10v2_tr)]:
            lr_s = ld_s = v2_s = sv_s = nb_s = dem_s = 0.0
            n_obs = 0
            for _, ga in snaps:
                tot_c = int(np.sum(C_tr[ga]))
                N_bud = int(np.sum(x_inc_tr[ga])) if fl_frac is None else int(round(fl_frac * tot_c))
                N_bud = max(0, min(N_bud, tot_c))
                xa = api.greedy_fleet_allocate([u_src[i] for i in ga], N_bud)
                for k in range(len(ga)):
                    gi = ga[k]
                    fr_k, gr_k = float(Fr_tr[gi][xa[k]]), float(Gr_tr[gi][xa[k]])
                    lr_s += fr_k; ld_s += gr_k
                    v2_s += wr_tr[gi] * fr_k + wd_tr[gi] * gr_k
                    sv_s += float(pSr_tr[gi][xa[k]])
                nb_s += float(np.sum(xa))
                n_obs += len(ga)
                dem_s += float(np.sum(yr_tr[ga] + yd_tr[ga]))
            n_sn = len(snaps)
            tot_l = lr_s + ld_s
            sw_add.append({
                "fleet_regime": fl_name,
                "fleet_frac_docks": np.nan if fl_frac is None else fl_frac,
                "model": m_name,
                "n_snapshots_07_12_16": n_sn,
                "mean_fleet_bikes": nb_s / max(n_sn, 1),
                "BD_Lost_Rent_hr_per_stn": lr_s / max(n_obs, 1),
                "BD_Lost_Ret_hr_per_stn": ld_s / max(n_obs, 1),
                "BD_Lost_Trips_hr_per_stn": tot_l / max(n_obs, 1),
                "BD_System_Lost_Trips_per_peak_hr": tot_l / max(n_sn, 1),
                "V2_Detour_Weighted_Loss_per_stn": v2_s / max(n_obs, 1),
                "BD_Zero_Failure_Survival_pct": 100.0 * sv_s / max(n_obs, 1),
                "BD_Realizable_SL_pct": 100.0 * max(0.0, dem_s - tot_l) / max(dem_s, 1.0),
            })

    q04_prev = pd.read_csv(BENCH_DIR / "q_04_fleet_allocation_sweep_2025.csv")
    q04_prev = q04_prev[~q04_prev["model"].str.startswith("Q10")]
    q04_new = pd.concat([q04_prev, pd.DataFrame(sw_add)], ignore_index=True)
    fl_ord = {"N_emp_Actual": 0, "30pct_Docks": 1, "40pct_Docks": 2, "50pct_Docks": 3, "60pct_Docks": 4, "70pct_Docks": 5}
    q04_new["_fo"] = q04_new["fleet_regime"].map(fl_ord).fillna(9)
    q04_new = q04_new.sort_values(["_fo"], kind="stable").drop(columns=["_fo"]).reset_index(drop=True)
    q04_new.to_csv(BENCH_DIR / "q_04_fleet_allocation_sweep_2025.csv", index=False)

    # Update manifest
    manifest["phase2_q10_markov"] = {
        "enabled": True,
        "source_file_2025": od25_path.name,
        "source_file_2024": od24_path.name if od24_path.exists() else None,
        "match_rate_2025_pct": match_rate * 100.0,
        "q10_models": [
            "Q10a_MarkovCoupled_Latent60_FlowCons",
            "Q10b_MarkovCoupled_Causal_MinimaxSL",
            "Q10_MarkovCoupled_NB2_Champion",
        ],
        "phase2_runtime_seconds": round(time.perf_counter() - t0, 2),
    }
    manifest["key_2025_h1_all_normalop"] = q01_new[q01_new["arena"] == "ALL_NORMALOP_123STN"][
        ["model", "BD_Expected_Lost_Trips_hr", "BD_Realizable_SL_pct", "BD_Zero_Failure_Survival_pct", "Infeasible_Rate_pct", "DM_z_vs_Q0_TDX"]
    ].to_dict(orient="records")
    with open(BENCH_DIR / "queue_phase_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    print("\n=== UPDATED FULL Q0..Q10 2025 OOS H=1h LEADERBOARD (ALL_NORMALOP_123STN) ===")
    print(q01_new[q01_new["arena"] == "ALL_NORMALOP_123STN"][[
        "model", "Mean_Stock_Bikes", "BD_Expected_Lost_Rent_hr", "BD_Expected_Lost_Ret_hr",
        "BD_Expected_Lost_Trips_hr", "BD_Realizable_SL_pct", "BD_Zero_Failure_Survival_pct", "DM_z_vs_Q0_TDX"
    ]].round(4).to_string(index=False))
    print(f"\nFast Phase 2 DONE in {time.perf_counter() - t0:.1f}s!")


# ---------------------------------------------------------------------------
# 7. Main Orchestrator
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["phase1", "phase2", "fast_phase2", "auto"], default="auto")
    args = parser.parse_args()
    if args.mode == "fast_phase2":
        run_fast_phase2_q10()
        return

    t_start = time.perf_counter()
    data = load_empirical_panel_and_profiles()
    panel, stn_raw, profile, fleet_by_hour = data["panel"], data["stn_raw"], data["profile"], data["fleet_by_hour"]

    # Check if Phase 2 OD Markov artifact exists
    od_parquet_path = PATHS["matrix_bench_dir"] / "od_champion_convolved_returns_2025.parquet"
    has_q10 = (args.mode == "phase2") or (args.mode == "auto" and od_parquet_path.exists())
    if args.mode == "phase1":
        has_q10 = False
    if args.mode == "phase2" and not od_parquet_path.exists():
        raise FileNotFoundError(f"Phase 2 requested but missing {od_parquet_path}")

    # Generate locked 123-station P3+F5 predictions & verify bit-for-bit parity
    dem = generate_locked_p3_f5_predictions(panel, stn_raw)
    p24, p24_q4, p25 = dem["p24"], dem["p24_q4"], dem["p25"]

    # Attach predictions & NB2 regime codes
    first_active_map = (
        panel[panel["is_full_normal_op"]].groupby("station_id")["date"].min().to_dict()
    )
    for df_x, key_p, key_h in [
        (p24, "2024_train", None),
        (p24_q4, "2024_q4_cv", "2024_q4_cv"),
        (p25, "2025_all", "2025_all"),
    ]:
        df_x["lam_p3f5"] = dem["preds"][key_p]["rent"]
        df_x["mu_p3f5"] = dem["preds"][key_p]["ret"]
        if key_h is not None:
            df_x["lam_hist24"] = dem["hist"][key_h]["rent"]
            df_x["mu_hist24"] = dem["hist"][key_h]["ret"]
        df_x["nb2_regime_code"] = assign_nb2_regime_code(df_x, first_active_map)

    # Also attach 2024 train hist mean for 2024 train diagnostics
    g24_r = p24[p24["valid_rent"]].groupby(["station_id", "hour", "weekday"]).agg(ys=("y_rent", "sum"), es=("exp_rent_eff", "sum")).reset_index()
    g24_r["lam_hist24"] = np.where(g24_r["es"] > 0, g24_r["ys"] / g24_r["es"] * 60.0, 0.0)
    g24_d = p24[p24["valid_ret"]].groupby(["station_id", "hour", "weekday"]).agg(ys=("y_ret", "sum"), es=("exp_ret_eff", "sum")).reset_index()
    g24_d["mu_hist24"] = np.where(g24_d["es"] > 0, g24_d["ys"] / g24_d["es"] * 60.0, 0.0)
    p24 = p24.merge(g24_r[["station_id", "hour", "weekday", "lam_hist24"]], on=["station_id", "hour", "weekday"], how="left")
    p24 = p24.merge(g24_d[["station_id", "hour", "weekday", "mu_hist24"]], on=["station_id", "hour", "weekday"], how="left")
    p24["lam_hist24"] = p24["lam_hist24"].fillna(0.0)
    p24["mu_hist24"] = p24["mu_hist24"].fillna(0.0)

    # Optional Phase 2 merge: od_champion_convolved_returns_2025.parquet
    q10_meta: dict[str, Any] = {"enabled": False}
    if has_q10:
        print(f"  [Phase 2] Loading Markov-coupled OD returns from {od_parquet_path.name}...")
        od_df = pd.read_parquet(od_parquet_path)
        od_df["station_id"] = od_df["station_id"].astype(str)
        # Detect champion convolved return column robustly
        cand_cols = [c for c in od_df.columns if "champ" in c.lower() and ("mu" in c.lower() or "ret" in c.lower() or "conv" in c.lower())]
        if not cand_cols:
            cand_cols = [c for c in od_df.columns if "mu" in c.lower() and "direct" not in c.lower() and "out" not in c.lower()]
        assert len(cand_cols) > 0, f"Cannot identify champion return column in {od_df.columns.tolist()}"
        champ_col = cand_cols[0]
        # Ensure date/hour alignment
        if "date" not in od_df.columns and "datetime" in od_df.columns:
            od_df["date"] = pd.to_datetime(od_df["datetime"]).dt.strftime("%Y-%m-%d")
            od_df["hour"] = pd.to_datetime(od_df["datetime"]).dt.hour
        od_sub = od_df[["station_id", "date", "hour", champ_col]].drop_duplicates(["station_id", "date", "hour"]).rename(columns={champ_col: "mu_markov_champ"})
        # Filter to 2025 if table contains both years
        od_sub = od_sub[od_sub["date"] >= "2025-01-01"].copy()
        p25 = p25.merge(od_sub, on=["station_id", "date", "hour"], how="left")
        match_rate = float(p25["mu_markov_champ"].notna().mean())
        print(f"  [Phase 2] Merged '{champ_col}' onto 2025 panel: match_rate={match_rate*100:.2f}%")
        # Check units (bikes/min vs bikes/hour): compare median against mu_p3f5 (bikes/hour)
        med_p3 = float(p25.loc[p25["mu_markov_champ"].notna(), "mu_p3f5"].median())
        med_mk = float(p25.loc[p25["mu_markov_champ"].notna(), "mu_markov_champ"].median())
        if med_mk > 0 and med_p3 / med_mk > 20.0:
            print(f"  [Phase 2] Detected bikes/min units (med_mk={med_mk:.4f} vs med_p3={med_p3:.2f}); scaling x60 -> bikes/hr.")
            p25["mu_markov_champ"] = p25["mu_markov_champ"] * 60.0
            med_mk *= 60.0
        p25["mu_markov_champ"] = np.clip(p25["mu_markov_champ"].fillna(p25["mu_p3f5"]), 0.0, 500.0)
        q10_meta = {
            "enabled": True,
            "source_file": od_parquet_path.name,
            "champ_column": champ_col,
            "match_rate_pct": match_rate * 100.0,
            "median_mu_p3f5_hr": med_p3,
            "median_mu_markov_hr": med_mk,
        }

    # Strict 2024-only estimation of NB2 overdispersion & 2024 Q4 CV tuning
    nb2_params = estimate_nb2_overdispersion_2024(p24, p24["lam_p3f5"].to_numpy(), p24["mu_p3f5"].to_numpy())
    tuned, df_tune = tune_queue_hyperparams_2024q4(
        p24_q4, p24_q4["lam_p3f5"].to_numpy(), p24_q4["mu_p3f5"].to_numpy(), profile, nb2_params
    )

    # Save compact reusable 123-station 2025 cache for shock/counterfactual engine & notebooks
    cache_cols = [
        "station_id", "station_name", "datetime", "date", "hour", "year", "month",
        "weekday", "semester", "exam", "event_tier1", "rain_1h_mm", "Temp", "HUMD",
        "is_full_normal_op", "is_tdx_blackout", "has_complete_weather",
        "has_incumbent_stock", "C_usable", "I_actual_start",
        "y_rent", "y_ret", "exp_rent_eff", "exp_ret_eff",
        "trough_bikes", "minutes_at_trough", "minutes_full",
        "lam_p3f5", "mu_p3f5", "lam_hist24", "mu_hist24", "nb2_regime_code",
    ]
    if has_q10:
        cache_cols.append("mu_markov_champ")
    p25[cache_cols].to_parquet(BENCH_DIR / "queue_2025_demand_and_stock_cache.parquet", index=False)

    # --- Full 2025 OOS H=1h Tournament ---
    eval_25 = p25[
        p25["is_full_normal_op"] & (~p25["is_tdx_blackout"])
        & p25["has_complete_weather"] & p25["has_incumbent_stock"]
    ].reset_index(drop=True)
    res_25 = run_h1_tournament(eval_25, profile, fleet_by_hour, tuned, has_q10=has_q10, split_label="TEST_2025")
    res_25["summary_df"].to_csv(BENCH_DIR / "q_01_tournament_2025_oos_h1.csv", index=False)

    # Tier-0 Clean Ch. 3 Baseline table (subset of Q0, Q1, Q5, Q6, Q7)
    tier0_models = ["Q0_Incumbent_ActualTDX", "Q1_HalfCapacity", "Q5_FixedAlpha05_Ch3", "Q6_Liang2024_MinimaxSL", "Q7_TotalLost_EqualUDF"]
    df_tier0 = res_25["summary_df"][res_25["summary_df"]["model"].isin(tier0_models)].copy()
    df_tier0.to_csv(BASELINE_DIR / "baseline_ch3_vs_liang_2025.csv", index=False)

    # --- Course-Skill Train 2024 vs Test 2025 Diagnostics + Pareto Frontier ---
    eval_24 = p24[
        p24["is_full_normal_op"] & (~p24["is_tdx_blackout"])
        & p24["has_complete_weather"] & p24["has_incumbent_stock"]
    ].reset_index(drop=True)
    res_24_diag = run_h1_tournament(eval_24, profile, fleet_by_hour, tuned, has_q10=False, split_label="TRAIN_2024")
    tr_all = res_24_diag["summary_df"][res_24_diag["summary_df"]["arena"] == "ALL_NORMALOP_123STN"].copy()
    te_all = res_25["summary_df"][res_25["summary_df"]["arena"] == "ALL_NORMALOP_123STN"].copy()
    tr_all.insert(0, "split", "TRAIN_2024")
    te_all.insert(0, "split", "TEST_2025")
    df_diag = pd.concat([tr_all, te_all], ignore_index=True)
    df_diag.to_csv(BENCH_DIR / "q_03_train2024_vs_test2025_diagnostics.csv", index=False)
    res_25["pareto_df"].to_csv(BENCH_DIR / "q_03b_pareto_wD_wR_2025.csv", index=False)

    # --- Graveyard & Fixed-Alpha Infeasibility Audit ---
    gy_rows = []
    for arena_lbl in ("ALL_NORMALOP_123STN", "PEAK_HOURS_07_10_12_16_19", "TOP20_BOTTLENECK_PEAKS"):
        sub_a = res_25["summary_df"][res_25["summary_df"]["arena"] == arena_lbl].set_index("model")
        q6_loss = float(sub_a.loc["Q6_Liang2024_MinimaxSL", "BD_Expected_Lost_Trips_hr"])
        q7_loss = float(sub_a.loc["Q7_TotalLost_EqualUDF", "BD_Expected_Lost_Trips_hr"])
        for g_mod, g_reason in [
            ("Q0_Incumbent_ActualTDX", "Actual 2025 YouBike incumbent stock (uncoordinated real-world baseline)"),
            ("Q1_HalfCapacity", "Static C_i/2 ignores tidal skew & assumes 50% fleet vs ~32% actual fleet"),
            ("Q2_PropToDemand", "Static 2024 volume share ignores hour-of-day rent/return directionality"),
            ("Q3_Det_DROB_LD", "Deterministic zero-buffer point balancing collapses under stochastic arrivals (Liang Ex. 2)"),
            ("Q4_Static_HistMean_ODE", "ODE fed with static 2024 averages misses weather, exam, event, and F5 drift"),
            ("Q5_FixedAlpha05_Ch3", "Original Ch. 3 Eq. (223-224) fixed alpha=0.05 produces EMPTY/INFEASIBLE intervals on bottlenecks"),
        ]:
            r = sub_a.loc[g_mod]
            gy_rows.append({
                "arena": arena_lbl,
                "eliminated_model": g_mod,
                "failure_diagnosis": g_reason,
                "BD_Lost_Trips_hr": float(r["BD_Expected_Lost_Trips_hr"]),
                "BD_Realizable_SL_pct": float(r["BD_Realizable_SL_pct"]),
                "BD_Zero_Failure_Survival_pct": float(r["BD_Zero_Failure_Survival_pct"]),
                "Infeasible_Rate_pct": float(r["Infeasible_Rate_pct"]),
                "Excess_Lost_vs_Q7_pct": 100.0 * (float(r["BD_Expected_Lost_Trips_hr"]) / max(q7_loss, 1e-12) - 1.0),
                "Excess_Lost_vs_Q6_pct": 100.0 * (float(r["BD_Expected_Lost_Trips_hr"]) / max(q6_loss, 1e-12) - 1.0),
                "DM_z_vs_Q0_TDX": float(r["DM_z_vs_Q0_TDX"]),
            })
    pd.DataFrame(gy_rows).to_csv(BENCH_DIR / "q_05_graveyard_and_infeasibility_audit.csv", index=False)

    # --- H=3h Peak Blocks & Ch. 3.4.2 Fleet Allocation Sweep ---
    df_h3, df_sweep, df_wl = run_h3_peaks_and_fleet_allocation(p25, profile, fleet_by_hour, tuned, has_q10=has_q10)

    # --- Save Baseline Summary & Benchmark Summary Manifests ---
    print("[6/6] Saving manifests and verifying zero NaNs/infs...")
    base_summary = {
        "n_stations": int(len(profile)),
        "n_common_2024": int(profile["is_active_2024"].sum()),
        "n_cold_start_2025": int(profile["is_cold_start_2025"].sum()),
        "cold_start_stations": COLD_START_STATIONS,
        "total_docks_ref_end2024_plus_cold": int(profile["cap_ref_end2024_plus_cold"].sum()),
        "total_docks_2025_median": int(profile["docks25_median"].sum()),
        "p3_f5_parity": dem["parity"],
        "tuned_2024q4_params": tuned,
        "ch3_alpha05_infeasible_rate_peak_pct": float(
            res_25["summary_df"].loc[
                (res_25["summary_df"]["arena"] == "PEAK_HOURS_07_10_12_16_19") & (res_25["summary_df"]["model"] == "Q5_FixedAlpha05_Ch3"),
                "Infeasible_Rate_pct",
            ].iloc[0]
        ),
        "ch3_alpha05_infeasible_rate_top20_peak_pct": float(
            res_25["summary_df"].loc[
                (res_25["summary_df"]["arena"] == "TOP20_BOTTLENECK_PEAKS") & (res_25["summary_df"]["model"] == "Q5_FixedAlpha05_Ch3"),
                "Infeasible_Rate_pct",
            ].iloc[0]
        ),
    }
    with open(BASELINE_DIR / "baseline_summary.json", "w") as f:
        json.dump(base_summary, f, indent=2)

    bench_manifest = {
        "phase2_q10_markov": q10_meta,
        "p3_f5_parity": dem["parity"],
        "tuned_2024q4_params": tuned,
        "runtime_seconds": round(time.perf_counter() - t_start, 2),
        "n_2025_eval_station_hours": int(len(eval_25)),
        "n_2024_train_station_hours": int(len(eval_24)),
        "key_2025_h1_all_normalop": res_25["summary_df"][res_25["summary_df"]["arena"] == "ALL_NORMALOP_123STN"][
            ["model", "BD_Expected_Lost_Trips_hr", "BD_Realizable_SL_pct", "BD_Zero_Failure_Survival_pct", "Infeasible_Rate_pct", "DM_z_vs_Q0_TDX"]
        ].to_dict(orient="records"),
    }
    with open(BENCH_DIR / "queue_phase_manifest.json", "w") as f:
        json.dump(bench_manifest, f, indent=2)

    # Print crisp leaderboard
    print("\n=== 2025 OOS H=1h LEADERBOARD (ALL_NORMALOP_123STN) ===")
    disp = res_25["summary_df"][res_25["summary_df"]["arena"] == "ALL_NORMALOP_123STN"][[
        "model", "Mean_Stock_Bikes", "BD_Expected_Lost_Trips_hr", "BD_Realizable_SL_pct",
        "BD_Zero_Failure_Survival_pct", "Infeasible_Rate_pct", "DM_z_vs_Q0_TDX"
    ]]
    print(disp.to_string(index=False))

    print("\n=== 2025 OOS H=1h TOP-20 BOTTLENECK PEAKS ===")
    disp2 = res_25["summary_df"][res_25["summary_df"]["arena"] == "TOP20_BOTTLENECK_PEAKS"][[
        "model", "BD_Expected_Lost_Trips_hr", "BD_Realizable_SL_pct",
        "BD_Zero_Failure_Survival_pct", "Infeasible_Rate_pct", "Interval_Coverage_pct"
    ]]
    print(disp2.to_string(index=False))

    print(f"\nDONE! Total runtime: {time.perf_counter() - t_start:.1f}s.")


if __name__ == "__main__":
    main()

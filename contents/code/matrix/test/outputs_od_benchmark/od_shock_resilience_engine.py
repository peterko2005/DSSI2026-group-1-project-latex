"""
Chapter 3.4.1 Red-Team Shock Stress Test & 3-Station Cold-Start Audit Engine.

Strictly READ-ONLY on `econ-5166-student-kit/` and `code/nb_demand_regression/`.
All paths are strictly portable relative paths (zero hardcoded host paths).

Consumes `od_champion_model_bundle.npz` + `od_champion_convolved_returns_2025.parquet`
and produces:
  - `od_04_shock_stress_tests.csv` (S1 Heavy Rain, S2 Exam Weeks, S3 Tier-1 Mega-Events,
    S4 All 3 Cold-Start Stations, S5 2025 Q1->Q4 Growth/Sparsity Shift)
  - `od_05_coldstart_3stations_audit.csv` (All 3 Cold-Start New Stations: Outbound OD +
    Inbound Attraction + Neighbor Cannibalization across Day1 / Days2-7 / Days8-14 / Day15+)
  - Updates `od_champion_metadata.json` SHA-256 artifact registry cleanly.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

OUT_DIR = Path(__file__).resolve().parent
TEST_DIR = OUT_DIR.parent
MATRIX_DIR = TEST_DIR.parent
CODE_DIR = MATRIX_DIR.parent
NB_DERIVED_DIR = CODE_DIR / "nb_demand_regression" / "test" / "derived_data"

if str(MATRIX_DIR) not in sys.path:
    sys.path.insert(0, str(MATRIX_DIR))
if str(TEST_DIR) not in sys.path:
    sys.path.insert(0, str(TEST_DIR))

from time_varying_od_api import TimeVaryingODModel  # noqa: E402


def _find_student_kit_root(start: Path) -> Path:
    for parent in (start.resolve(), *start.resolve().parents):
        cand = parent / "econ-5166-student-kit"
        if (cand / "AGENTS.md").is_file() and (cand / "data" / "processed").is_dir():
            return cand
    raise FileNotFoundError("Could not locate `econ-5166-student-kit/` relative to workspace.")


KIT_ROOT = _find_student_kit_root(OUT_DIR)
TRAFFIC_DIR = KIT_ROOT / "data" / "processed" / "youbike_traffic"

EPS_NLL = 1e-6

COLD_START_STATIONS = [
    ("500119097", "臺大人文館", "2025-02-04"),
    ("500101266", "臺科大側門(基隆路四段73巷)", "2025-09-26"),
    ("500101265", "羅斯福路三段283巷", "2025-10-10"),
]

MODELS_STRESS = [
    ("OD4_Friend_Static_192Regime", "OD4"),
    ("OD5_V2BikeNet_ColdStart", "OD5"),
    ("OD6_WeatherRain_ElasticTilt", "OD6"),
    ("OD7_P3F5_OutsideInflow", "OD7"),
    ("OD8_P3F5_DynamicIPF", "OD8"),
    ("OD9_Causal_F5_OD_Tracker", "OD9"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_compact_trips_2025(stations: list[str], dt_to_tidx: dict[str, int]) -> dict[str, np.ndarray]:
    """Load and aggregate 2025 valid outbound trips (matching od_benchmark_engine exactly)."""
    S = len(stations)
    sid_to_i = {s: i for i, s in enumerate(stations)}
    df = pd.read_parquet(
        TRAFFIC_DIR / "YouBike_traffic_2025_v7.parquet",
        columns=["rent_time", "rent_station_id", "return_station_id", "rent"],
        engine="pyarrow",
    )
    o_s = df["rent_station_id"].astype(str)
    d_s = df["return_station_id"].astype(str)
    dur_str = df["rent"].astype(str)
    short_60 = (dur_str.str.len() == 8) & (dur_str <= "00:01:00")
    failed = (o_s == d_s) & short_60
    keep = o_s.isin(sid_to_i) & (~failed)

    o_idx = o_s[keep].map(sid_to_i).to_numpy(dtype=np.int32)
    d_idx = d_s[keep].map(sid_to_i).fillna(S).to_numpy(dtype=np.int32)
    t_idx = df.loc[keep, "rent_time"].astype(str).map(dt_to_tidx).to_numpy(dtype=np.int32)
    del df, o_s, d_s, dur_str

    key = (t_idx.astype(np.int64) * (S * (S + 1))) + (o_idx.astype(np.int64) * (S + 1)) + d_idx.astype(np.int64)
    uniq_k, counts = np.unique(key, return_counts=True)
    rem = uniq_k % (S * (S + 1))
    return {
        "t_idx": (uniq_k // (S * (S + 1))).astype(np.int32),
        "o_idx": (rem // (S + 1)).astype(np.int32),
        "d_idx": (rem % (S + 1)).astype(np.int32),
        "count": counts.astype(np.float64),
    }


def eval_return_slice(
    y_ret: np.ndarray,
    exp_ret: np.ndarray,
    pred_rate: np.ndarray,
    y_out: np.ndarray,
    pred_out_rate: np.ndarray,
    mask: np.ndarray,
) -> dict[str, float]:
    if not np.any(mask):
        return {
            "N_ret": 0, "Ret_wRMSE": float("nan"), "Ret_MSE": float("nan"),
            "Ret_MAE": float("nan"), "Ret_Bias_pct": float("nan"),
            "Out_wRMSE": float("nan"), "Out_Bias_pct": float("nan"),
        }
    ym = y_ret[mask]
    em = exp_ret[mask]
    pr = pred_rate[mask]
    obs_r = ym / em
    w_sum = float(np.sum(em))
    wrmse = math.sqrt(float(np.sum(em * (obs_r - pr) ** 2)) / max(w_sum, 1.0))
    pc = pr * em
    mse = float(np.mean((ym - pc) ** 2))
    mae = float(np.mean(np.abs(ym - pc)))
    bias = (float(np.sum(pc)) / max(float(np.sum(ym)), 1.0) - 1.0) * 100.0

    yo = y_out[mask]
    po = pred_out_rate[mask]
    o_wrmse = math.sqrt(float(np.sum(em * (yo / em - po) ** 2)) / max(w_sum, 1.0))
    o_bias = (float(np.sum(po * em)) / max(float(np.sum(yo)), 1.0) - 1.0) * 100.0
    return {
        "N_ret": int(mask.sum()), "Ret_wRMSE": wrmse, "Ret_MSE": mse,
        "Ret_MAE": mae, "Ret_Bias_pct": bias,
        "Out_wRMSE": o_wrmse, "Out_Bias_pct": o_bias,
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== Chapter 3.4.1 Red-Team Shock Stress Test & 3-Station Cold-Start Audit ===")

    od = TimeVaryingODModel()
    stations = od.stations
    S = od.n_stations
    sid_to_i = od.sid_to_i

    # Load 2025 handoff parquet + 2025 weather/event flags from derived panel
    h25 = pd.read_parquet(OUT_DIR / "od_champion_convolved_returns_2025.parquet", engine="pyarrow")
    panel = pd.read_parquet(
        NB_DERIVED_DIR / "panel_minute_floored_2024_2025.parquet",
        columns=["station_id", "datetime", "rain_1h_mm", "is_rain", "is_heavy_rain", "exam", "event_tier1", "month"],
        engine="pyarrow",
    )
    p25_flags = panel[panel["datetime"].str.startswith("2025")].sort_values(["datetime", "station_id"]).reset_index(drop=True)
    h25 = h25.sort_values(["datetime", "station_id"]).reset_index(drop=True)
    assert len(h25) == len(p25_flags)
    assert (h25["datetime"].to_numpy() == p25_flags["datetime"].to_numpy()).all()
    assert (h25["station_id"].to_numpy() == p25_flags["station_id"].to_numpy()).all()

    dts_25 = h25["datetime"].iloc[::S].tolist()
    T25 = len(dts_25)
    dt_to_tidx = {dt: i for i, dt in enumerate(dts_25)}
    dates_hr_25 = [dt[:10] for dt in dts_25]
    hours_hr_25 = [int(dt[11:13]) for dt in dts_25]

    # Hourly shock flags (length T25)
    hr_df = p25_flags.iloc[::S].reset_index(drop=True)
    rain_hr = hr_df["rain_1h_mm"].fillna(0.0).to_numpy(dtype=np.float64)
    exam_hr = hr_df["exam"].fillna(0).to_numpy(dtype=np.int32)
    ev1_hr = hr_df["event_tier1"].fillna(0).to_numpy(dtype=np.int32)
    mon_hr = hr_df["month"].to_numpy(dtype=np.int32)

    # Load 2025 actual OD trips
    trips_25 = load_compact_trips_2025(stations, dt_to_tidx)
    t_arr = trips_25["t_idx"]
    o_arr = trips_25["o_idx"]
    d_arr = trips_25["d_idx"]
    c_arr = trips_25["count"]
    t_starts = np.searchsorted(t_arr, np.arange(T25), side="left")
    t_ends = np.searchsorted(t_arr, np.arange(T25), side="right")

    # Reshaped 2025 arrays for fast return convolution per model
    lam_dep_25 = h25["lam_p3f5_causal_dep_hr"].to_numpy(dtype=np.float64).reshape(T25, S)
    E_ret_c_25 = h25["exp_ret_causal_min"].to_numpy(dtype=np.float64).reshape(T25, S)
    mu_out_od4_rate = (h25["mu_out_od4_static_hr"].to_numpy(dtype=np.float64) / 60.0).reshape(T25, S)
    mu_out_od7_rate = h25["mu_out_od7_rate"].to_numpy(dtype=np.float64).reshape(T25, S)

    v_ret_flat = h25["valid_ret"].to_numpy(dtype=bool)
    y_ret_flat = h25["y_ret"].to_numpy(dtype=np.float64)
    exp_ret_flat = h25["exp_ret_eff"].to_numpy(dtype=np.float64)
    y_out_flat = h25["return_from_outside"].to_numpy(dtype=np.float64)
    y_fld_flat = h25["return_from_field"].to_numpy(dtype=np.float64)
    sid_flat = h25["station_id"].to_numpy()
    date_flat = h25["date"].to_numpy()

    # Define Stress Slices (both hourly mask for trips and row mask for returns!)
    cold_sids = [c[0] for c in COLD_START_STATIONS]
    cold_idx_set = {sid_to_i[s] for s in cold_sids}
    cold_mask_s = np.array([i in cold_idx_set for i in range(S)], dtype=bool)

    shock_slices = [
        ("S0_Full_2025_OOS", np.ones(T25, dtype=bool), None),
        ("S1_Dry_Baseline (rain==0)", rain_hr == 0.0, None),
        ("S1_LightRain (0<rain<5mm)", (rain_hr > 0.0) & (rain_hr < 5.0), None),
        ("S1_HeavyRain (rain>=5mm/h)", rain_hr >= 5.0, None),
        ("S2_ExamWeeks (midterm+final)", exam_hr == 1, None),
        ("S3_Tier1_MegaEvents", ev1_hr == 1, None),
        ("S4_ColdStart_3Stations_Outbound", np.ones(T25, dtype=bool), "cold_out"),
        ("S4_ColdStart_3Stations_Inbound", np.ones(T25, dtype=bool), "cold_in"),
        ("S5_2025_Q1 (Jan-Mar)", (mon_hr >= 1) & (mon_hr <= 3), None),
        ("S5_2025_Q2 (Apr-Jun)", (mon_hr >= 4) & (mon_hr <= 6), None),
        ("S5_2025_Q3 (Jul-Sep)", (mon_hr >= 7) & (mon_hr <= 9), None),
        ("S5_2025_Q4 (Oct-Dec)", (mon_hr >= 10) & (mon_hr <= 12), None),
    ]

    # Identify Top-3 V2 Human-Bike Neighbors for each cold-start station (for Cannibalization Audit!)
    d_human_km = od._d_human_km
    cold_neighbors: dict[str, list[tuple[str, float]]] = {}
    for csid, _, _ in COLD_START_STATIONS:
        ci = sid_to_i[csid]
        cands = [k for k in range(S) if k not in cold_idx_set]
        cands = sorted(cands, key=lambda k: d_human_km[ci, k])[:3]
        cold_neighbors[csid] = [(stations[k], float(d_human_km[ci, k] * 1000.0)) for k in cands]

    # Load station names from station_continuous_features.csv
    stn_df = pd.read_csv(NB_DERIVED_DIR / "station_continuous_features.csv", dtype={"station_id": str})
    stn_name_map = dict(zip(stn_df["station_id"], stn_df["station_name_short"]))

    # Pre-map 2025 active day rank for each cold-start station (1 = launch day)
    cold_day_rank: dict[str, dict[str, int]] = {}
    for csid, _, launch_dt in COLD_START_STATIONS:
        act_dates = sorted({d for d in dates_hr_25 if d >= launch_dt})
        cold_day_rank[csid] = {d: idx + 1 for idx, d in enumerate(act_dates)}

    # Single-pass vectorized stress evaluation per model variant!
    stress_rows = []
    cold_audit_rows = []

    # Pre-extract K arrays for 2025 hours
    t_bundle_offset = od._dt_to_idx[dts_25[0]]
    reg_25 = od._reg_ids[t_bundle_offset:t_bundle_offset + T25]

    for m_label, m_var in MODELS_STRESS:
        print(f"  Running stress evaluation for {m_label} ...")
        mu_o_rate = mu_out_od4_rate if m_var in ("OD4", "OD5", "OD6") else mu_out_od7_rate

        # Accumulators per stress slice
        n_sl = len(shock_slices)
        sl_nll = np.zeros(n_sl)
        sl_cnt = np.zeros(n_sl)
        sl_zero = np.zeros(n_sl)
        sl_top5 = np.zeros(n_sl)
        sl_obs_out = np.zeros(n_sl)
        sl_pred_out = np.zeros(n_sl)

        # Accumulators for 3 cold-start stations (Outbound & Inbound by phase!)
        # phase_id: 0=Day1, 1=Days2_7, 2=Days8_14, 3=Day15+
        cs_out_nll = np.zeros((3, 4))
        cs_out_cnt = np.zeros((3, 4))
        cs_out_zero = np.zeros((3, 4))
        cs_out_top5 = np.zeros((3, 4))

        cs_in_nll = np.zeros((3, 4))
        cs_in_cnt = np.zeros((3, 4))
        cs_in_zero = np.zeros((3, 4))

        # Convolved in-field arrivals (T25, S)
        arr_infield = np.zeros((T25, S), dtype=np.float64)
        # Also track per-destination actual & predicted daily in-field arrivals for cannibalization audit
        obs_in_day = np.zeros((T25 // 24, S), dtype=np.float64)
        pred_in_day = np.zeros((T25 // 24, S), dtype=np.float64)

        P_p1 = K1_p1 = K2_p1 = lam_p1 = P_p2 = K2_p2 = lam_p2 = None

        for t in range(T25):
            d_str = dates_hr_25[t]
            h_int = hours_hr_25[t]
            r_id = int(reg_25[t])
            P_t = od.get_dynamic_matrix_array(d_str, h_int, variant=m_var)

            # 3-Tap convolution
            K0 = od._K_same[r_id, :, :S]
            K1 = od._K_next[r_id, :, :S]
            K2 = od._K_ge2[r_id, :, :S]
            lt = lam_dep_25[t]
            a_t = lt @ (P_t[:, :S] * K0)
            if P_p1 is not None:
                a_t = a_t + (lam_p1 @ (P_p1[:, :S] * K1_p1))
                if P_p2 is not None:
                    a_t = a_t + (lam_p2 @ (P_p2[:, :S] * K2_p2))
            arr_infield[t] = a_t
            P_p2, K2_p2, lam_p2 = P_p1, K2_p1, lam_p1
            P_p1, K1_p1, K2_p1, lam_p1 = P_t, K1, K2, lt

            i0, i1 = int(t_starts[t]), int(t_ends[t])
            if i1 <= i0:
                continue
            oo = o_arr[i0:i1]
            dd = d_arr[i0:i1]
            cc = c_arr[i0:i1]

            p_raw = P_t[oo, dd]
            bad = (~np.isfinite(p_raw)) | (p_raw <= 1e-12)
            p_safe = np.maximum(p_raw, EPS_NLL)
            nll_vec = -cc * np.log(p_safe)
            top5_idx = np.argpartition(P_t, -5, axis=1)[:, -5:]
            hit5_vec = np.any(top5_idx[oo] == dd[:, None], axis=1)

            n_o_t = np.bincount(oo, weights=cc, minlength=S)
            obs_out_t = float(cc[dd == S].sum())
            pred_out_t = float(np.dot(n_o_t, P_t[:, S]))
            c_tot_t = float(cc.sum())

            day_k = t // 24
            in_m = dd < S
            np.add.at(obs_in_day[day_k], dd[in_m], cc[in_m])
            pred_in_day[day_k] += n_o_t @ P_t[:, :S]

            # Update stress slices
            for si_idx, (_, hr_mask, mode_sp) in enumerate(shock_slices):
                if not hr_mask[t]:
                    continue
                if mode_sp is None:
                    sl_nll[si_idx] += float(nll_vec.sum())
                    sl_cnt[si_idx] += c_tot_t
                    sl_zero[si_idx] += float(cc[bad].sum())
                    sl_top5[si_idx] += float(cc[hit5_vec].sum())
                    sl_obs_out[si_idx] += obs_out_t
                    sl_pred_out[si_idx] += pred_out_t
                elif mode_sp == "cold_out":
                    m_co = cold_mask_s[oo]
                    if np.any(m_co):
                        sl_nll[si_idx] += float(nll_vec[m_co].sum())
                        sl_cnt[si_idx] += float(cc[m_co].sum())
                        sl_zero[si_idx] += float(cc[m_co & bad].sum())
                        sl_top5[si_idx] += float(cc[m_co & hit5_vec].sum())
                        sl_obs_out[si_idx] += float(cc[m_co & (dd == S)].sum())
                        sl_pred_out[si_idx] += float(np.dot(n_o_t[cold_mask_s], P_t[cold_mask_s, S]))
                elif mode_sp == "cold_in":
                    m_ci = (dd < S) & cold_mask_s[np.minimum(dd, S - 1)] & (oo != dd)
                    if np.any(m_ci):
                        sl_nll[si_idx] += float(nll_vec[m_ci].sum())
                        sl_cnt[si_idx] += float(cc[m_ci].sum())
                        sl_zero[si_idx] += float(cc[m_ci & bad].sum())
                        sl_top5[si_idx] += float(cc[m_ci & hit5_vec].sum())

            # Update 3 cold-start lifecycle phase accumulators
            for ci_pos, (csid, _, launch_dt) in enumerate(COLD_START_STATIONS):
                if d_str < launch_dt:
                    continue
                dr = cold_day_rank[csid].get(d_str, 999)
                ph = 0 if dr == 1 else (1 if dr <= 7 else (2 if dr <= 14 else 3))
                c_sid_i = sid_to_i[csid]

                m_co = (oo == c_sid_i)
                if np.any(m_co):
                    cs_out_nll[ci_pos, ph] += float(nll_vec[m_co].sum())
                    cs_out_cnt[ci_pos, ph] += float(cc[m_co].sum())
                    cs_out_zero[ci_pos, ph] += float(cc[m_co & bad].sum())
                    cs_out_top5[ci_pos, ph] += float(cc[m_co & hit5_vec].sum())

                # Inbound trips from OTHER stations i != c_sid_i
                m_ci = (dd == c_sid_i) & (oo != c_sid_i)
                if np.any(m_ci):
                    cs_in_nll[ci_pos, ph] += float(nll_vec[m_ci].sum())
                    cs_in_cnt[ci_pos, ph] += float(cc[m_ci].sum())
                    cs_in_zero[ci_pos, ph] += float(cc[m_ci & bad].sum())

        # Compute full 2025 convolved return rate for this model
        mu_net_rate_flat = ((arr_infield / np.maximum(E_ret_c_25, 1.0)) + mu_o_rate).ravel()
        mu_o_flat = mu_o_rate.ravel()

        # Pack od_04_shock_stress_tests.csv rows
        for si_idx, (sl_name, hr_mask, mode_sp) in enumerate(shock_slices):
            row_hr_mask = np.repeat(hr_mask, S)
            if mode_sp in ("cold_out", "cold_in"):
                ret_mask = v_ret_flat & row_hr_mask & np.isin(sid_flat, cold_sids)
            else:
                ret_mask = v_ret_flat & row_hr_mask
            rm = eval_return_slice(y_ret_flat, exp_ret_flat, mu_net_rate_flat, y_out_flat, mu_o_flat, ret_mask)

            cnt_t = max(sl_cnt[si_idx], 1.0)
            act_os = 100.0 * sl_obs_out[si_idx] / cnt_t if mode_sp != "cold_in" else float("nan")
            prd_os = 100.0 * sl_pred_out[si_idx] / cnt_t if mode_sp != "cold_in" else float("nan")
            stress_rows.append({
                "shock_slice": sl_name,
                "model": m_label,
                "N_trips": int(round(sl_cnt[si_idx])),
                "OOS_CrossEntropy_NLL": sl_nll[si_idx] / cnt_t,
                "ZeroProb_Trip_Share_pct": 100.0 * sl_zero[si_idx] / cnt_t,
                "Top5_HitRate_pct": 100.0 * sl_top5[si_idx] / cnt_t,
                "Actual_OutShare_pct": act_os,
                "Pred_OutShare_pct": prd_os,
                "OutShare_Err_pp": (prd_os - act_os) if np.isfinite(act_os) else float("nan"),
                "N_ret_valid": rm["N_ret"],
                "Ret_wRMSE_rate": rm["Ret_wRMSE"],
                "Ret_MSE_cnt": rm["Ret_MSE"],
                "Ret_MAE_cnt": rm["Ret_MAE"],
                "Ret_Bias_pct": rm["Ret_Bias_pct"],
                "OutInflow_wRMSE_rate": rm["Out_wRMSE"],
                "OutInflow_Bias_pct": rm["Out_Bias_pct"],
            })

        # Pack od_05_coldstart_3stations_audit.csv rows (Outbound, Inbound_Attraction, Neighbor_Cannibalization!)
        phase_defs = [
            ("Day1_ColdStart", [0]),
            ("Days2_7", [1]),
            ("Days8_14", [2]),
            ("Day15_Plus_Steady", [3]),
            ("All_Active_Days", [0, 1, 2, 3]),
        ]
        all_25_dates = sorted(set(dates_hr_25))
        date_to_dayk = {d: i for i, d in enumerate(all_25_dates)}

        for ci_pos, (csid, cname, launch_dt) in enumerate(COLD_START_STATIONS):
            c_sid_i = sid_to_i[csid]
            # 1) Outbound & Inbound_Attraction by phase
            for ph_name, ph_list in phase_defs:
                # Outbound
                c_o = float(cs_out_cnt[ci_pos, ph_list].sum())
                if c_o > 0:
                    cold_audit_rows.append({
                        "audit_direction": "Outbound_OD",
                        "station_id": csid,
                        "station_name": cname,
                        "launch_date": launch_dt,
                        "phase": ph_name,
                        "model": m_label,
                        "N_trips": int(round(c_o)),
                        "OOS_CrossEntropy_NLL": float(cs_out_nll[ci_pos, ph_list].sum()) / c_o,
                        "ZeroProb_Trip_Share_pct": 100.0 * float(cs_out_zero[ci_pos, ph_list].sum()) / c_o,
                        "Top5_HitRate_pct": 100.0 * float(cs_out_top5[ci_pos, ph_list].sum()) / c_o,
                        "Actual_InField_Returns": float("nan"),
                        "Pred_InField_Returns": float("nan"),
                        "InField_Return_Bias_pct": float("nan"),
                        "Total_Ret_wRMSE_rate": float("nan"),
                        "Total_Ret_Bias_pct": float("nan"),
                        "notes": "Cold-start outbound OD distribution",
                    })
                # Inbound Attraction
                c_i = float(cs_in_cnt[ci_pos, ph_list].sum())
                # Also match return rows for this station & phase
                ph_dates = {
                    d for d, dr in cold_day_rank[csid].items()
                    if (0 in ph_list and dr == 1)
                    or (1 in ph_list and 2 <= dr <= 7)
                    or (2 in ph_list and 8 <= dr <= 14)
                    or (3 in ph_list and dr >= 15)
                }
                rm_m = v_ret_flat & (sid_flat == csid) & np.isin(date_flat, list(ph_dates))
                rm_c = eval_return_slice(y_ret_flat, exp_ret_flat, mu_net_rate_flat, y_out_flat, mu_o_flat, rm_m)
                d_idxs = [date_to_dayk[d] for d in ph_dates if d in date_to_dayk]
                obs_in_tot = float(obs_in_day[d_idxs, c_sid_i].sum()) if d_idxs else 0.0
                prd_in_tot = float(pred_in_day[d_idxs, c_sid_i].sum()) if d_idxs else 0.0
                if c_i > 0:
                    cold_audit_rows.append({
                        "audit_direction": "Inbound_Attraction",
                        "station_id": csid,
                        "station_name": cname,
                        "launch_date": launch_dt,
                        "phase": ph_name,
                        "model": m_label,
                        "N_trips": int(round(c_i)),
                        "OOS_CrossEntropy_NLL": float(cs_in_nll[ci_pos, ph_list].sum()) / c_i,
                        "ZeroProb_Trip_Share_pct": 100.0 * float(cs_in_zero[ci_pos, ph_list].sum()) / c_i,
                        "Top5_HitRate_pct": float("nan"),
                        "Actual_InField_Returns": obs_in_tot,
                        "Pred_InField_Returns": prd_in_tot,
                        "InField_Return_Bias_pct": (prd_in_tot / max(obs_in_tot, 1.0) - 1.0) * 100.0,
                        "Total_Ret_wRMSE_rate": rm_c["Ret_wRMSE"],
                        "Total_Ret_Bias_pct": rm_c["Ret_Bias_pct"],
                        "notes": "Inbound trips from other 122 stations -> new station",
                    })

            # 2) Neighbor Cannibalization (Pre-30d vs Post-30d around launch_dt on top-3 V2 neighbors!)
            l_day = date_to_dayk[launch_dt]
            pre_days = list(range(max(0, l_day - 30), l_day))
            post_days = list(range(l_day, min(len(all_25_dates), l_day + 45)))
            for nb_sid, dist_m in cold_neighbors[csid]:
                nb_i = sid_to_i[nb_sid]
                nb_name = stn_name_map.get(nb_sid, nb_sid)
                post_dates_set = {all_25_dates[k] for k in post_days}
                rm_nb = v_ret_flat & (sid_flat == nb_sid) & np.isin(date_flat, list(post_dates_set))
                rm_nb_m = eval_return_slice(y_ret_flat, exp_ret_flat, mu_net_rate_flat, y_out_flat, mu_o_flat, rm_nb)

                obs_post = float(obs_in_day[post_days, nb_i].sum())
                prd_post = float(pred_in_day[post_days, nb_i].sum())
                # Compute actual & predicted inbound share (nb / total network) pre vs post!
                obs_pre_sh = float(obs_in_day[pre_days, nb_i].sum()) / max(float(obs_in_day[pre_days].sum()), 1.0) if pre_days else float("nan")
                obs_post_sh = obs_post / max(float(obs_in_day[post_days].sum()), 1.0)
                prd_pre_sh = float(pred_in_day[pre_days, nb_i].sum()) / max(float(pred_in_day[pre_days].sum()), 1.0) if pre_days else float("nan")
                prd_post_sh = prd_post / max(float(pred_in_day[post_days].sum()), 1.0)
                act_drop_pct = (obs_post_sh / max(obs_pre_sh, 1e-8) - 1.0) * 100.0 if np.isfinite(obs_pre_sh) else float("nan")
                prd_drop_pct = (prd_post_sh / max(prd_pre_sh, 1e-8) - 1.0) * 100.0 if np.isfinite(prd_pre_sh) else float("nan")

                cold_audit_rows.append({
                    "audit_direction": "Neighbor_Cannibalization",
                    "station_id": nb_sid,
                    "station_name": f"{nb_name} ({int(round(dist_m))}m from {cname})",
                    "launch_date": launch_dt,
                    "phase": "Post_45d_vs_Pre_30d",
                    "model": m_label,
                    "N_trips": int(round(obs_post)),
                    "OOS_CrossEntropy_NLL": float("nan"),
                    "ZeroProb_Trip_Share_pct": float("nan"),
                    "Top5_HitRate_pct": float("nan"),
                    "Actual_InField_Returns": obs_post,
                    "Pred_InField_Returns": prd_post,
                    "InField_Return_Bias_pct": (prd_post / max(obs_post, 1.0) - 1.0) * 100.0,
                    "Total_Ret_wRMSE_rate": rm_nb_m["Ret_wRMSE"],
                    "Total_Ret_Bias_pct": rm_nb_m["Ret_Bias_pct"],
                    "notes": f"InboundShareShift actual={act_drop_pct:+.1f}% vs pred={prd_drop_pct:+.1f}%",
                })

    df_od04 = pd.DataFrame(stress_rows)
    df_od05 = pd.DataFrame(cold_audit_rows)
    df_od04.to_csv(OUT_DIR / "od_04_shock_stress_tests.csv", index=False)
    df_od05.to_csv(OUT_DIR / "od_05_coldstart_3stations_audit.csv", index=False)

    # Update od_champion_metadata.json SHA-256 registry cleanly
    meta_path = OUT_DIR / "od_champion_metadata.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["shock_lab_elapsed_sec"] = round(time.perf_counter() - t0, 1)
        meta["artifacts_sha256"] = {
            p.name: sha256_file(p)
            for p in sorted(OUT_DIR.iterdir())
            if p.is_file() and p.name != "od_champion_metadata.json"
        }
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))

    # Print concise executive verification table
    print("\n=== S1 Heavy Rain & S4 Cold-Start Inbound Summary ===")
    for sl in ("S1_HeavyRain (rain>=5mm/h)", "S2_ExamWeeks (midterm+final)", "S4_ColdStart_3Stations_Inbound", "S5_2025_Q4 (Oct-Dec)"):
        sub = df_od04[df_od04["shock_slice"] == sl]
        print(f"  [{sl}]")
        for _, r in sub.iterrows():
            print(
                f"    {r['model']:30s} NLL={r['OOS_CrossEntropy_NLL']:.5f} Zero={r['ZeroProb_Trip_Share_pct']:5.2f}% "
                f"OutErr={r['OutShare_Err_pp']:+6.2f}pp | Ret_wRMSE={r['Ret_wRMSE_rate']:.5f} Bias={r['Ret_Bias_pct']:+6.2f}%"
            )
    print(f"\n=== SHOCK RESILIENCE LAB COMPLETE in {time.perf_counter()-t0:.1f}s! ===")


if __name__ == "__main__":
    main()

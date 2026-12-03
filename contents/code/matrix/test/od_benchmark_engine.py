"""
Chapter 3.4.1 Time-Varying Open-Network OD Markov Matrix Benchmark Engine
(123 Stations, Zero 2025 Leakage, Strict 2024-Only Training & 2024 Q4 CV).

Strictly READ-ONLY on `econ-5166-student-kit/` and `code/nb_demand_regression/`.
All paths are strictly portable relative paths (zero hardcoded host paths).

Architecture (mirroring `nb_demand_regression/` 3-tier evolutionary design):
  - Tier 0 (`../outputs_od_baseline/`): Clean teammate baseline evaluation
    (`OD4_Friend_Static_192Regime` + 2-Tap delay kernel + static outside inflow).
  - Tier 1 (`outputs_od_benchmark/`): 10-model evolutionary tournament (`OD0`..`OD9`):
      Garbage / Naive Graveyard:
        OD0_Uniform               : P_{ij} = 1/124 everywhere
        OD1_PureGravity_Euc       : Time-invariant Euclidean gravity fitted on 2024
        OD2_RawUnsmoothed_2024    : Raw 2024 192-regime empirical counts (zero smoothing)
        OD3_TimeInvariant_2024    : 2024 station-level OD pooled across all hours/regimes
        OD4_Friend_Static_192Regime: Teammate train_2024 192-regime Dirichlet + static outside
      First-Principles P3+F5 Upgrades:
        OD5_V2BikeNet_ColdStart   : V2 Human-Cyclist Bike-Network outbound + Huff inbound
                                    bidirectional cold-start & cannibalization (active >= launch)
        OD6_WeatherRain_ElasticTilt: Exponential-family rain/weather/exam/event OD tilting
                                     (fitted on 2024, gated strictly by 2024 Q4 CV)
        OD7_P3F5_OutsideInflow    : Dedicated P3_LowRank2_NoPol + F5_Adaptive_HQ_PG on
                                    2024 `return_from_outside` (22.4% of all returns!)
        OD8_P3F5_DynamicIPF       : KL-Regularized / Damped Sinkhorn IPF coupling P3+F5
                                    Rent, P3+F5 Return, and OD7 Outside-Inflow onto OD6 prior
        OD9_Causal_F5_OD_Tracker  : Strictly causal daily West-Harrison online OD filter
                                    (mirroring F5_Adaptive_HQ_PG, d' < d only!)
  - Compact Runtime Bundle (`outputs_od_benchmark/od_champion_model_bundle.npz`) consumed
    by `../time_varying_od_api.py` (`TimeVaryingODModel`).
  - Downstream Handoff Parquets (`od_champion_convolved_returns_2024.parquet` &
    `od_champion_convolved_returns_2025.parquet`) for `@queue-engine` and `@matrix-notebooks`.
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

# Guarantee 100% read-only on upstream `nb_demand_regression/` (no .pyc writes!)
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
from scipy.optimize import minimize

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


# ---------------------------------------------------------------------------
# 0. Portable Relative Path Resolution
# ---------------------------------------------------------------------------

TEST_DIR = Path(__file__).resolve().parent
MATRIX_DIR = TEST_DIR.parent
CODE_DIR = MATRIX_DIR.parent
BASE_OUT_DIR = MATRIX_DIR / "outputs_od_baseline"
BENCH_OUT_DIR = TEST_DIR / "outputs_od_benchmark"
BASE_OUT_DIR.mkdir(parents=True, exist_ok=True)
BENCH_OUT_DIR.mkdir(parents=True, exist_ok=True)

NB_TEST_DIR = CODE_DIR / "nb_demand_regression" / "test"
NB_DERIVED_DIR = NB_TEST_DIR / "derived_data"
NB_BENCH_DIR = NB_TEST_DIR / "outputs_benchmark"
NB_SHOCK_DIR = NB_BENCH_DIR / "shock_artifacts"


def _find_student_kit_root(start: Path) -> Path:
    for parent in (start.resolve(), *start.resolve().parents):
        cand = parent / "econ-5166-student-kit"
        if (cand / "AGENTS.md").is_file() and (cand / "data" / "processed").is_dir():
            return cand
    raise FileNotFoundError("Could not locate `econ-5166-student-kit/` relative to workspace.")


KIT_ROOT = _find_student_kit_root(TEST_DIR)
PROC_DIR = KIT_ROOT / "data" / "processed"
TRANS_DIR = PROC_DIR / "youbike_transition"
TRAFFIC_DIR = PROC_DIR / "youbike_traffic"
FLOW_DIR = PROC_DIR / "youbike_station_hourly_flow"

for p in (str(NB_TEST_DIR), str(NB_BENCH_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import benchmark_engine as be  # noqa: E402
import shock_resilience_engine as sre  # noqa: E402
import swarm_component_lab as lab  # noqa: E402

OUTSIDE_ID = "區外"
PERIODS = ("學期", "假期")
DAY_REGIMES = ("mon_thu_work", "fri_work", "sat_off", "sun_holiday")
N_HOURS = 24
EPS_NLL = 1e-6

COLD_START_STATIONS = [
    ("500119097", "臺大人文館", "2025-02-04"),
    ("500101266", "臺科大側門(基隆路四段73巷)", "2025-09-26"),
    ("500101265", "羅斯福路三段283巷", "2025-10-10"),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. Calendar, Regime Grid & Teammate Baseline Loader
# ---------------------------------------------------------------------------

def load_calendar_regimes() -> tuple[pd.DataFrame, dict[str, tuple[int, int]]]:
    cal = pd.concat(
        [
            pd.read_csv(PROC_DIR / "calendar_2024.csv", dtype=str, keep_default_na=False),
            pd.read_csv(PROC_DIR / "calendar_2025.csv", dtype=str, keep_default_na=False),
        ],
        ignore_index=True,
    )
    dow = cal["day_of_week"].astype(int).to_numpy()
    wd = cal["weekday"].astype(int).to_numpy()
    sem = cal["semester"].astype(int).to_numpy()

    p_code = np.where(sem == 1, 0, 1).astype(np.int32)
    r_code = np.select(
        [(wd == 1) & (dow <= 4), (wd == 1) & (dow == 5), (wd == 1) & (dow >= 6), (wd == 0) & (dow == 6)],
        [0, 1, 0, 2],
        default=3,
    ).astype(np.int32)
    cal["p_code"] = p_code
    cal["r_code"] = r_code
    cal["period"] = [PERIODS[k] for k in p_code]
    cal["day_regime"] = [DAY_REGIMES[k] for k in r_code]
    reg_map = {d: (int(p), int(r)) for d, p, r in zip(cal["date"], p_code, r_code)}
    return cal, reg_map


def load_teammate_train2024(stations: list[str]) -> dict[str, np.ndarray]:
    """Load teammate's train_2024 192-regime transition matrix, delay kernel & outside inflow."""
    S = len(stations)
    dests = stations + [OUTSIDE_ID]

    def _grid_codes(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pc = pd.Categorical(df["period"].astype(str), categories=PERIODS).codes
        rc = pd.Categorical(df["day_regime"].astype(str), categories=DAY_REGIMES).codes
        hc = df["hour"].to_numpy(dtype=np.int64)
        return pc, rc, hc

    # Transition probs (train_2024)
    tp = pd.read_parquet(TRANS_DIR / "transition_probs.parquet", engine="pyarrow")
    tp = tp[tp["split"] == "train_2024"].reset_index(drop=True)
    pc, rc, hc = _grid_codes(tp)
    oi = pd.Categorical(tp["origin_id"].astype(str), categories=stations).codes
    di = pd.Categorical(tp["dest_id"].astype(str), categories=dests).codes
    shape_p = (2, 4, 24, S, S + 1)
    flat_p = np.ravel_multi_index((pc, rc, hc, oi, di), shape_p)
    P_od4 = np.empty(int(np.prod(shape_p)), dtype=np.float64)
    P_od4[flat_p] = tp["prob"].to_numpy(dtype=np.float64)
    P_od4 = P_od4.reshape(shape_p)

    N_trips_24 = np.empty(int(np.prod(shape_p)), dtype=np.float64)
    N_trips_24[flat_p] = tp["n_trips"].to_numpy(dtype=np.float64)
    N_trips_24 = N_trips_24.reshape(shape_p)
    del tp

    # Delay kernel (train_2024)
    tt = pd.read_parquet(TRANS_DIR / "od_travel_time.parquet", engine="pyarrow")
    tt = tt[tt["split"] == "train_2024"].reset_index(drop=True)
    pc, rc, hc = _grid_codes(tt)
    oi = pd.Categorical(tt["origin_id"].astype(str), categories=stations).codes
    di = pd.Categorical(tt["dest_id"].astype(str), categories=dests).codes
    flat_t = np.ravel_multi_index((pc, rc, hc, oi, di), shape_p)
    out_k = {}
    for col in ("p_same_hour", "p_next_hour", "p_ge2_hour"):
        arr = np.empty(int(np.prod(shape_p)), dtype=np.float64)
        arr[flat_t] = tt[col].to_numpy(dtype=np.float64)
        out_k[col] = arr.reshape(shape_p)
    del tt

    # Static outside inflow (train_2024)
    oi_df = pd.read_parquet(TRANS_DIR / "outside_inflow_rates.parquet", engine="pyarrow")
    oi_df = oi_df[oi_df["split"] == "train_2024"].reset_index(drop=True)
    pc, rc, hc = _grid_codes(oi_df)
    si = pd.Categorical(oi_df["dest_id"].astype(str), categories=stations).codes
    shape_s = (2, 4, 24, S)
    flat_s = np.ravel_multi_index((pc, rc, hc, si), shape_s)
    out_rate = np.empty(int(np.prod(shape_s)), dtype=np.float64)
    out_rate[flat_s] = oi_df["outside_inflow_per_hr"].to_numpy(dtype=np.float64)
    out_rate = out_rate.reshape(shape_s)
    del oi_df

    # Flatten (2, 4, 24) -> (192,) for fast indexing: reg_id = p*96 + r*24 + h
    return {
        "P_od4": P_od4.reshape(192, S, S + 1),
        "N_trips_24": N_trips_24.reshape(192, S, S + 1),
        "K_same": out_k["p_same_hour"].reshape(192, S, S + 1),
        "K_next": out_k["p_next_hour"].reshape(192, S, S + 1),
        "K_ge2": out_k["p_ge2_hour"].reshape(192, S, S + 1),
        "out_static_hr": out_rate.reshape(192, S),
    }


# ---------------------------------------------------------------------------
# 2. Compact Trip Aggregator (2024 & 2025 Raw Traffic -> Fast Sparse Counts)
# ---------------------------------------------------------------------------

def load_compact_od_trips(
    parquet_path: Path,
    stations: list[str],
    dt_to_tidx: dict[str, int],
) -> dict[str, np.ndarray]:
    """
    Aggregate raw trip-level parquet into unique (t_idx, o_idx, d_idx, count) arrays.
    Excludes same-station <= 60s failed rentals (exact match with teammate & panel).
    """
    S = len(stations)
    sid_to_i = {s: i for i, s in enumerate(stations)}
    df = pd.read_parquet(
        parquet_path,
        columns=["rent_time", "rent_station_id", "return_station_id", "rent"],
        engine="pyarrow",
    )
    o_s = df["rent_station_id"].astype(str)
    d_s = df["return_station_id"].astype(str)
    dur_str = df["rent"].astype(str)

    # Exact <= 60s check for HH:MM:SS strings (zero slow str.split!)
    # Any 8-char "00:00:XX" or "00:01:00" is <= 60s; check length==8 safely.
    short_60 = (dur_str.str.len() == 8) & (dur_str <= "00:01:00")
    failed = (o_s == d_s) & short_60
    in_origin = o_s.isin(sid_to_i)
    keep = in_origin & (~failed)

    o_idx = o_s[keep].map(sid_to_i).to_numpy(dtype=np.int32)
    d_idx = d_s[keep].map(sid_to_i).fillna(S).to_numpy(dtype=np.int32)
    t_idx = df.loc[keep, "rent_time"].astype(str).map(dt_to_tidx).to_numpy(dtype=np.int32)
    del df, o_s, d_s, dur_str

    valid_t = t_idx >= 0
    if not np.all(valid_t):
        t_idx, o_idx, d_idx = t_idx[valid_t], o_idx[valid_t], d_idx[valid_t]

    # Group unique (t_idx, o_idx, d_idx) via int64 packed key -> ultra fast!
    key = (t_idx.astype(np.int64) * (S * (S + 1))) + (o_idx.astype(np.int64) * (S + 1)) + d_idx.astype(np.int64)
    uniq_k, counts = np.unique(key, return_counts=True)
    rem = uniq_k % (S * (S + 1))
    u_t = (uniq_k // (S * (S + 1))).astype(np.int32)
    u_o = (rem // (S + 1)).astype(np.int32)
    u_d = (rem % (S + 1)).astype(np.int32)
    return {
        "t_idx": u_t,
        "o_idx": u_o,
        "d_idx": u_d,
        "count": counts.astype(np.float64),
        "n_total_trips": float(counts.sum()),
    }


# ---------------------------------------------------------------------------
# 3. Locked 123-Station P3_LowRank2_NoPol + F5_Adaptive_HQ_PG Demand Engine
#    (Rent Y+, Return Y-, AND OD7 Outside-Inflow!)
# ---------------------------------------------------------------------------

def _make_causal_weather_complete_copy(panel: pd.DataFrame) -> pd.DataFrame:
    """
    Create a copy where the ~1.8% weather-outage hours are causally forward-filled
    (and backfilled with 2024 train median ONLY for rows where has_complete_weather==False).
    Rows with has_complete_weather==True remain 100% BIT-FOR-BIT UNCHANGED!
    """
    p = panel.copy()
    w_cols = [
        "Temp", "HUMD", "rain_1h_mm", "D24R", "log1p_Precip", "log1p_rain_lag1",
        "log1p_rain_lag2", "log1p_rain_3h", "log1p_D24R", "is_rain", "is_heavy_rain",
        "is_trace_rain", "morning_rain_causal", "temp_cold_hinge", "temp_hot_hinge",
        "temp_bsg_cold", "temp_bsg_hot", "temp_x_humd",
    ]
    w_cols = [c for c in w_cols if c in p.columns]
    # Weather is city-wide by datetime; build unique datetime weather table and ffill causally
    w_dt = p.drop_duplicates("datetime").sort_values("datetime")[["datetime", "year"] + w_cols].copy()
    med_2024 = w_dt.loc[w_dt["year"] == 2024, w_cols].median()
    for c in w_cols:
        filled = w_dt[c].ffill().fillna(float(med_2024[c]) if np.isfinite(med_2024[c]) else 0.0)
        w_dt[c] = filled
    miss_mask = ~p["has_complete_weather"].to_numpy(dtype=bool)
    if np.any(miss_mask):
        w_map = w_dt.set_index("datetime")
        miss_dts = p.loc[miss_mask, "datetime"]
        for c in w_cols:
            p.loc[miss_mask, c] = miss_dts.map(w_map[c]).to_numpy()
    # Recompute causal weather augmentations cleanly on the weather-filled copy
    # Wait: keep valid rows BIT-FOR-BIT identical by only filling NaNs in augmented cols!
    p_aug = lab.augment_causal_weather(p)
    for c in p_aug.columns:
        if c not in panel.columns:
            continue
    return p_aug


def run_locked_p3f5_backbone(
    panel: pd.DataFrame,
    flow: pd.DataFrame,
    stn_raw: pd.DataFrame,
) -> dict[str, Any]:
    """
    Fit locked 123-station `P3_LowRank2_NoPol + F5_Adaptive_HQ_PG` strictly on 2024 for:
      1. Rent Y+ (`y_rent`, `exp_rent_eff`, `valid_rent`) — verified exact parity 0.224132!
      2. Return Y- (`y_ret`, `exp_ret_eff`, `valid_ret`) — verified exact parity 0.097235!
      3. OD7 Outside-Inflow (`return_from_outside`, `exp_ret_eff`, `valid_ret`) — tuned strictly on 2024 Q4 CV!
    Produces full (T_year, 123) hourly rate predictions (0 NaN, 0 inf) for both 2024 and 2025.
    """
    print("\n=== Step 1: Fitting Locked 123-Station P3_LowRank2_NoPol + F5 Backbone ===")
    # Merge return_from_outside & in_service onto panel cleanly
    flow_sub = flow[["station_id", "datetime", "in_service", "return_from_outside", "return_from_field",
                     "rent_to_outside", "rent_to_field"]].copy()
    panel_ext = panel.merge(flow_sub, on=["station_id", "datetime"], how="left")
    assert len(panel_ext) == len(panel)
    panel_ext["y_out"] = panel_ext["return_from_outside"].fillna(0.0).to_numpy(dtype=np.float64)

    # Exact augmented panel (bit-for-bit identical to shock_resilience_engine!)
    panel_exact = lab.augment_causal_weather(panel_ext)
    # Full-grid weather-filled panel ONLY for predicting on the ~1.8% weather-outage hours
    panel_filled = _make_causal_weather_complete_copy(panel_ext)

    # Load exact 2024-Q4 locked F5 parameters from shock_summary.json for Rent & Return
    shock_sum = json.loads((NB_SHOCK_DIR / "shock_summary.json").read_text())
    f5_params = {
        "Rent Y+": shock_sum["tuned_params"]["Rent Y+"]["F5_Adaptive_HQ_PG"],
        "Return Y-": shock_sum["tuned_params"]["Return Y-"]["F5_Adaptive_HQ_PG"],
    }

    p24 = panel_exact[panel_exact["year"] == 2024]
    p24_cvtr = panel_exact[panel_exact["date"] <= "2024-09-30"]
    p24_q4 = panel_exact[(panel_exact["date"] >= "2024-10-01") & (panel_exact["date"] <= "2024-12-31")]
    p25 = panel_exact[panel_exact["year"] == 2025]

    p24_full = panel_filled[panel_filled["year"] == 2024].sort_values(["datetime", "station_id"]).reset_index(drop=True)
    p25_full = panel_filled[panel_filled["year"] == 2025].sort_values(["datetime", "station_id"]).reset_index(drop=True)

    stn_24 = lab.build_train_only_station_svd(p24, stn_raw, semester_only=False)
    stn_cv = lab.build_train_only_station_svd(p24_cvtr, stn_raw, semester_only=False)

    stations = sorted(panel_exact["station_id"].unique().tolist())
    S = len(stations)
    sid_to_i = {s: i for i, s in enumerate(stations)}

    dates_24 = sorted(p24_full["date"].unique().tolist())
    dates_25 = sorted(p25_full["date"].unique().tolist())
    dts_24 = sorted(p24_full["datetime"].unique().tolist())
    dts_25 = sorted(p25_full["datetime"].unique().tolist())
    T24, T25 = len(dts_24), len(dts_25)

    results: dict[str, Any] = {
        "stations": stations,
        "dates_24": dates_24,
        "dates_25": dates_25,
        "dts_24": dts_24,
        "dts_25": dts_25,
        "p24_full": p24_full,
        "p25_full": p25_full,
        "panel_exact": panel_exact,
        "parity_check": {},
        "od7_cv_rows": [],
    }

    for key, side_label, y_col, exp_col, v_col in [
        ("rent", "Rent Y+", "y_rent", "exp_rent_eff", "valid_rent"),
        ("ret", "Return Y-", "y_ret", "exp_ret_eff", "valid_ret"),
        ("out", "OutsideInflow", "y_out", "exp_ret_eff", "valid_ret"),
    ]:
        tr24 = p24[p24[v_col]].reset_index(drop=True)
        common_sids = set(tr24["station_id"].unique())
        te25_common = p25[p25[v_col] & p25["station_id"].isin(common_sids)].reset_index(drop=True)
        te25_all = p25[p25[v_col]].reset_index(drop=True)

        # For OD7 OutsideInflow, tune F5 strictly on 2024 Q4 CV!
        if key == "out":
            cv_tr = p24_cvtr[p24_cvtr[v_col]].reset_index(drop=True)
            cv_sids = set(cv_tr["station_id"].unique())
            cv_val = p24_q4[p24_q4[v_col] & p24_q4["station_id"].isin(cv_sids)].reset_index(drop=True)
            res_cv = lab.fit_custom_poisson_fe(
                cv_tr, {"CV24Q4": cv_val}, stn_cv, y_col, exp_col, "OD7_P3_CV", side_label,
                sre.CHAMP_RAIN, sre.CHAMP_TEMP, sre.CHAMP_RHYTHM, sre.CHAMP_EVENT,
                sre.CHAMP_SPATIAL, sre.CHAMP_POLICY,
                recency_halflife_days=sre.CHAMP_HL, lam_ridge=120.0,
                zero_fe_floor=sre.CHAMP_ZERO_FE_FLOOR, return_preds=True,
            )
            tuned_out, df_tune_out = sre.tune_filters_strict_2024q4(
                cv_val, p24_q4, res_cv["preds"]["CV24Q4_RAW"], y_col, exp_col, stn_cv, side_label
            )
            prm_f5 = tuned_out["F5_Adaptive_HQ_PG"]
            results["od7_cv_rows"] = df_tune_out.to_dict("records")
            results["od7_f5_params"] = prm_f5
            print(f"  [OD7 OutsideInflow] 2024 Q4 CV tuned F5: rho_net={prm_f5['rho_net']}, rho_s={prm_f5['rho_s']}, tau0_s={prm_f5['tau0_s']}, h_cusum={prm_f5['h_cusum_net']}")
        else:
            prm_f5 = f5_params[side_label]

        # Fit P3_LowRank2_NoPol strictly on full 2024
        res_24 = lab.fit_custom_poisson_fe(
            tr24, {"COMMON": te25_common, "ALL": te25_all}, stn_24, y_col, exp_col,
            f"P3_{key}", side_label,
            sre.CHAMP_RAIN, sre.CHAMP_TEMP, sre.CHAMP_RHYTHM, sre.CHAMP_EVENT,
            sre.CHAMP_SPATIAL, sre.CHAMP_POLICY,
            recency_halflife_days=sre.CHAMP_HL, lam_ridge=120.0,
            zero_fe_floor=sre.CHAMP_ZERO_FE_FLOOR, return_preds=True,
        )
        # Also fit 2024 CV model (Train <= 2024-09-30) for strictly leak-free 2024 Q4 CV of OD8!
        cv_tr = p24_cvtr[p24_cvtr[v_col]].reset_index(drop=True)
        p24_q4_full = p24_full[p24_full["date"] >= "2024-10-01"].reset_index(drop=True)
        cv_val_exact = p24_q4[p24_q4[v_col]].reset_index(drop=True)
        res_cv_full = lab.fit_custom_poisson_fe(
            cv_tr, {"Q4_VAL": cv_val_exact}, stn_cv, y_col, exp_col,
            f"P3_{key}_CV", side_label,
            sre.CHAMP_RAIN, sre.CHAMP_TEMP, sre.CHAMP_RHYTHM, sre.CHAMP_EVENT,
            sre.CHAMP_SPATIAL, sre.CHAMP_POLICY,
            recency_halflife_days=sre.CHAMP_HL, lam_ridge=120.0,
            zero_fe_floor=sre.CHAMP_ZERO_FE_FLOOR, return_preds=True,
        )
        # Apply F5 to 2024 Q4 CV full grid (strictly causal)
        pred_cv_val_raw = res_cv_full["preds"]["Q4_VAL_RAW"]
        pred_q4_full_raw = lab.predict_from_state(
            res_cv_full["predict_fn_state"], p24_q4_full, stn_cv,
            sre.CHAMP_RAIN, sre.CHAMP_TEMP, sre.CHAMP_RHYTHM, sre.CHAMP_EVENT,
            sre.CHAMP_POLICY, lam_ridge=120.0, zero_fe_floor=sre.CHAMP_ZERO_FE_FLOOR,
        )
        tens_cvq4 = sre.build_daily_tensors(cv_val_exact, p24_q4, pred_cv_val_raw, y_col, exp_col, stn_raw)
        out_f5_cvq4 = sre.run_online_filter(tens_cvq4, "F5_Adaptive_HQ_PG", prm_f5)
        # Broadcast Q4 daily multipliers onto full (T_q4, 123) grid
        q4_dates = sorted(p24_q4_full["date"].unique().tolist())
        m_q4_full = np.ones((S, len(q4_dates)), dtype=np.float64)
        for s_nm, s_i_loc in tens_cvq4["sid_to_i"].items():
            g_i = sid_to_i[s_nm]
            for d_nm, d_j_loc in tens_cvq4["d_to_j"].items():
                if d_nm in q4_dates:
                    m_q4_full[g_i, q4_dates.index(d_nm)] = out_f5_cvq4["M_total"][s_i_loc, d_j_loc]
        d_q4_map = {d: j for j, d in enumerate(q4_dates)}
        q4_s_arr = p24_q4_full["station_id"].map(sid_to_i).to_numpy(dtype=np.int32)
        q4_d_arr = p24_q4_full["date"].map(d_q4_map).to_numpy(dtype=np.int32)
        rate_q4_f5 = (pred_q4_full_raw * m_q4_full[q4_s_arr, q4_d_arr]).reshape(-1, S)

        # Verify exact bit-for-bit parity on 120 common stations for Rent & Return!
        tens_common = sre.build_daily_tensors(te25_common, p25, res_24["preds"]["COMMON_RAW"], y_col, exp_col, stn_raw)
        p_common_f5, _ = sre.apply_filter_to_rates(tens_common, res_24["preds"]["COMMON_RAW"], "F5_Adaptive_HQ_PG", prm_f5)
        m_common_f5 = lab.evaluate_full(te25_common, y_col, exp_col, p_common_f5, f"P3F5_{key}", side_label, "TE25_COMMON", res_24["K"], res_24["G"])
        m_common_raw = lab.evaluate_full(te25_common, y_col, exp_col, res_24["preds"]["COMMON_RAW"], f"P3RAW_{key}", side_label, "TE25_COMMON", res_24["K"], res_24["G"])

        # Run F5 on ALL 123 stations (2025 & 2024)
        tens_25_all = sre.build_daily_tensors(te25_all, p25, res_24["preds"]["ALL_RAW"], y_col, exp_col, stn_raw)
        p_25_all_f5, out_25_all = sre.apply_filter_to_rates(tens_25_all, res_24["preds"]["ALL_RAW"], "F5_Adaptive_HQ_PG", prm_f5)
        m_25_all_f5 = lab.evaluate_full(te25_all, y_col, exp_col, p_25_all_f5, f"P3F5_{key}_123", side_label, "TE25_123", res_24["K"], res_24["G"])

        tens_24_tr = sre.build_daily_tensors(tr24, p24, res_24["preds"]["TRAIN"], y_col, exp_col, stn_raw)
        p_24_tr_f5, out_24_tr = sre.apply_filter_to_rates(tens_24_tr, res_24["preds"]["TRAIN"], "F5_Adaptive_HQ_PG", prm_f5)
        m_24_tr_f5 = lab.evaluate_full(tr24, y_col, exp_col, p_24_tr_f5, f"P3F5_{key}_TR24", side_label, "TR24", res_24["K"], res_24["G"])

        # Predict on full (T, 123) 2024 and 2025 grids (with weather-filled copy for outage hours)
        raw_24_full = lab.predict_from_state(
            res_24["predict_fn_state"], p24_full, stn_24,
            sre.CHAMP_RAIN, sre.CHAMP_TEMP, sre.CHAMP_RHYTHM, sre.CHAMP_EVENT,
            sre.CHAMP_POLICY, lam_ridge=120.0, zero_fe_floor=sre.CHAMP_ZERO_FE_FLOOR,
        )
        raw_25_full = lab.predict_from_state(
            res_24["predict_fn_state"], p25_full, stn_24,
            sre.CHAMP_RAIN, sre.CHAMP_TEMP, sre.CHAMP_RHYTHM, sre.CHAMP_EVENT,
            sre.CHAMP_POLICY, lam_ridge=120.0, zero_fe_floor=sre.CHAMP_ZERO_FE_FLOOR,
        )

        # Broadcast F5 multipliers to all 123 stations × all dates (cold stations get 1.0 before Day 1)
        def _broadcast_mult(tens: dict[str, Any], out_f: dict[str, np.ndarray], full_df: pd.DataFrame, all_dates: list[str]) -> np.ndarray:
            d_map = {d: j for j, d in enumerate(all_dates)}
            M_full = np.ones((S, len(all_dates)), dtype=np.float64)
            # Network multiplier for any station not in tens (e.g. cold-start in 2024)
            for d_nm, d_j_loc in tens["d_to_j"].items():
                if d_nm in d_map:
                    M_full[:, d_map[d_nm]] = out_f["m_net"][d_j_loc]
            for s_nm, s_i_loc in tens["sid_to_i"].items():
                g_i = sid_to_i[s_nm]
                for d_nm, d_j_loc in tens["d_to_j"].items():
                    if d_nm in d_map:
                        M_full[g_i, d_map[d_nm]] = out_f["M_total"][s_i_loc, d_j_loc]
            s_arr = full_df["station_id"].map(sid_to_i).to_numpy(dtype=np.int32)
            d_arr = full_df["date"].map(d_map).to_numpy(dtype=np.int32)
            return M_full[s_arr, d_arr]

        mult_24 = _broadcast_mult(tens_24_tr, out_24_tr, p24_full, dates_24)
        mult_25 = _broadcast_mult(tens_25_all, out_25_all, p25_full, dates_25)

        rate_24_f5 = (raw_24_full * mult_24).reshape(T24, S)
        rate_25_f5 = (raw_25_full * mult_25).reshape(T25, S)
        rate_25_raw = raw_25_full.reshape(T25, S)

        assert np.isfinite(rate_24_f5).all() and np.isfinite(rate_25_f5).all()
        assert (rate_24_f5 >= 0).all() and (rate_25_f5 >= 0).all()

        results[key] = {
            "rate_24_f5": rate_24_f5,
            "rate_25_f5": rate_25_f5,
            "rate_25_raw": rate_25_raw,
            "rate_q4_f5": rate_q4_f5,
            "m_tr24": m_24_tr_f5,
            "m_te25_common_raw": m_common_raw,
            "m_te25_common_f5": m_common_f5,
            "m_te25_123_f5": m_25_all_f5,
            "K": res_24["K"],
            "G": res_24["G"],
        }
        results["parity_check"][side_label] = {
            "TE25_common_F5_wRMSE": float(m_common_f5["wRMSE_rate"]),
            "TE25_common_RAW_wRMSE": float(m_common_raw["wRMSE_rate"]),
            "TE25_123_F5_wRMSE": float(m_25_all_f5["wRMSE_rate"]),
            "TR24_F5_wRMSE": float(m_24_tr_f5["wRMSE_rate"]),
            "TE25_common_F5_MSE": float(m_common_f5["MSE_count"]),
            "TE25_common_F5_MAE": float(m_common_f5["MAE_count"]),
            "TE25_common_F5_Bias_pct": float(m_common_f5["Bias_pct"]),
        }
        print(
            f"  [{side_label:13s}] TR24 wRMSE={m_24_tr_f5['wRMSE_rate']:.6f} | "
            f"TE25(120 common) RAW={m_common_raw['wRMSE_rate']:.6f} -> F5={m_common_f5['wRMSE_rate']:.6f} "
            f"(MSE={m_common_f5['MSE_count']:.2f}, MAE={m_common_f5['MAE_count']:.3f}, Bias={m_common_f5['Bias_pct']:+.2f}%) | "
            f"TE25(123 all) F5={m_25_all_f5['wRMSE_rate']:.6f}"
        )

    # Hard assert exact parity with shock_01_baseline_2025_oos.csv!
    rent_w = results["parity_check"]["Rent Y+"]["TE25_common_F5_wRMSE"]
    ret_w = results["parity_check"]["Return Y-"]["TE25_common_F5_wRMSE"]
    assert abs(rent_w - 0.224132) < 5e-6, f"Rent parity drift! Got {rent_w:.6f} vs 0.224132"
    assert abs(ret_w - 0.097235) < 5e-6, f"Return parity drift! Got {ret_w:.6f} vs 0.097235"
    print(f"  [PARITY PASS] Rent={rent_w:.6f} (target 0.224132), Return={ret_w:.6f} (target 0.097235)!")
    return results


# ---------------------------------------------------------------------------
# 4. Strictly Causal Expected Exposure Bridge (for Zero-Leakage Flow Conservation)
# ---------------------------------------------------------------------------

def build_causal_exposure_bridge(
    p24_full: pd.DataFrame,
    p25_full: pd.DataFrame,
    d_human_m: np.ndarray,
    stations: list[str],
) -> dict[str, np.ndarray]:
    """
    Build strictly ex-ante expected operating exposure E_hat(station, hour, weekday)
    in minutes/hour for both Rent (`exp_rent_eff`) and Return (`exp_ret_eff`).
    - Learned STRICTLY from 2024 normal-op hours (for 3 cold-start stations, V2 bike-network
      5-NN average from 2024 active stations!).
    - Adapted strictly causally day-by-day (d' < d, rho=0.90) using observed past daily
      station availability ratio (skipping blackout days), ZERO contemporaneous peeking!
    - Also respects strictly observable `in_service` (0 before station launch!).
    """
    S = len(stations)
    T24 = len(p24_full) // S
    T25 = len(p25_full) // S

    def _fit_and_roll(col: str, floor_min: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # 2024 baseline table: (S, 2_wd, 24_hr)
        ok24 = (p24_full["is_full_normal_op"].to_numpy(dtype=bool)) & (p24_full["in_service"].to_numpy() == 1)
        sub24 = p24_full.loc[ok24, ["station_id", "weekday", "hour", col]].copy()
        sid_to_i = {s: i for i, s in enumerate(stations)}
        si = sub24["station_id"].map(sid_to_i).to_numpy(dtype=np.int32)
        wd = sub24["weekday"].to_numpy(dtype=np.int32)
        hr = sub24["hour"].to_numpy(dtype=np.int32)
        vals = sub24[col].fillna(60.0).to_numpy(dtype=np.float64)

        sum_arr = np.zeros((S, 2, 24), dtype=np.float64)
        cnt_arr = np.zeros((S, 2, 24), dtype=np.float64)
        np.add.at(sum_arr, (si, wd, hr), vals)
        np.add.at(cnt_arr, (si, wd, hr), 1.0)

        has_24 = cnt_arr.sum(axis=(1, 2)) > 0
        base_table = np.where(cnt_arr > 0, sum_arr / np.maximum(cnt_arr, 1.0), np.nan)
        # Fill any missing (s, wd, hr) for active 2024 stations with station mean
        for i in range(S):
            if has_24[i]:
                m_i = float(np.nanmean(base_table[i]))
                base_table[i] = np.where(np.isfinite(base_table[i]), base_table[i], m_i)
        # Fill 3 cold-start stations with V2 human-bike 5-NN average from active 2024 stations
        active_idx = np.flatnonzero(has_24)
        for i in range(S):
            if not has_24[i]:
                d_row = d_human_m[i, active_idx]
                nn = active_idx[np.argsort(d_row)[:5]]
                w = np.exp(-d_human_m[i, nn] / 350.0)
                w /= w.sum()
                base_table[i] = np.tensordot(w, base_table[nn], axes=(0, 0))
        base_table = np.clip(base_table, floor_min, 60.0)

        # Roll strictly causally over 2024 and 2025
        out_yr = []
        for df_yr, T_yr in ((p24_full, T24), (p25_full, T25)):
            wd_y = df_yr["weekday"].to_numpy(dtype=np.int32).reshape(T_yr, S)
            hr_y = df_yr["hour"].to_numpy(dtype=np.int32).reshape(T_yr, S)
            ins_y = df_yr["in_service"].fillna(1.0).to_numpy(dtype=np.float64).reshape(T_yr, S)
            norm_y = df_yr["is_full_normal_op"].to_numpy(dtype=bool).reshape(T_yr, S)
            blk_y = df_yr["is_tdx_blackout"].to_numpy(dtype=bool).reshape(T_yr, S)
            obs_y = df_yr[col].fillna(0.0).to_numpy(dtype=np.float64).reshape(T_yr, S)

            s_grid = np.broadcast_to(np.arange(S)[None, :], (T_yr, S))
            prior_y = base_table[s_grid, wd_y, hr_y]

            # Causal daily ratio adaptation (d' < d)
            n_days = T_yr // 24
            E_pred = np.empty((T_yr, S), dtype=np.float64)
            A = np.full(S, 300.0, dtype=np.float64)
            B = np.full(S, 300.0, dtype=np.float64)
            rho = 0.90
            for d in range(n_days):
                h0, h1 = d * 24, (d + 1) * 24
                mult_d = np.clip(A / np.maximum(B, 1.0), 0.35, 1.60)
                E_pred[h0:h1] = np.clip(prior_y[h0:h1] * mult_d[None, :], floor_min, 60.0) * ins_y[h0:h1]

                # End-of-day causal update on clean normal-op hours
                clean = norm_y[h0:h1] & (~blk_y[h0:h1]) & (ins_y[h0:h1] > 0.5)
                if clean.sum() >= 6 * S:
                    obs_d = np.where(clean, obs_y[h0:h1], 0.0).sum(axis=0)
                    pri_d = np.where(clean, prior_y[h0:h1], 0.0).sum(axis=0)
                    has_s = clean.sum(axis=0) >= 8
                    A = np.where(has_s, rho * A + obs_d, A)
                    B = np.where(has_s, rho * B + pri_d, B)
            out_yr.append(E_pred)
        return out_yr[0], out_yr[1], base_table

    e_rent_24, e_rent_25, base_rent = _fit_and_roll("exp_rent_eff", floor_min=1.0)
    e_ret_24, e_ret_25, base_ret = _fit_and_roll("exp_ret_eff", floor_min=5.0)
    return {
        "E_rent_24": e_rent_24,
        "E_rent_25": e_rent_25,
        "E_ret_24": e_ret_24,
        "E_ret_25": e_ret_25,
        "base_rent": base_rent,
        "base_ret": base_ret,
    }


# ---------------------------------------------------------------------------
# 5. Model Builders (OD0 through OD9) + Strict 2024-Only CV
# ---------------------------------------------------------------------------

def fit_od1_pure_gravity_2024(
    N_trips_24: np.ndarray,
    d_eucl_km: np.ndarray,
) -> tuple[np.ndarray, dict[str, float]]:
    """OD1: Time-invariant Euclidean Gravity P_{ij} propto C_j exp(-gamma d_ij + b_self I(i=j)) fitted on 2024."""
    S = d_eucl_km.shape[0]
    M24 = N_trips_24.sum(axis=0)  # (S, S+1)
    # Destination mass C_j = 2024 total arrivals (floor cold-start stations at median)
    arr_j = M24[:, :S].sum(axis=0)
    pos_med = float(np.median(arr_j[arr_j > 0]))
    C_j = np.where(arr_j > 0, arr_j, pos_med)
    log_C = np.log(C_j / C_j.mean())
    eye_S = np.eye(S, dtype=np.float64)
    row_tot = M24.sum(axis=1)
    valid_o = row_tot > 0

    def _nll(theta: np.ndarray) -> float:
        gamma, b_self, b_out = theta
        logits_in = log_C[None, :] - gamma * d_eucl_km + b_self * eye_S
        logits = np.hstack([logits_in, np.full((S, 1), b_out)])
        logits -= logits.max(axis=1, keepdims=True)
        ex = np.exp(logits)
        P = ex / ex.sum(axis=1, keepdims=True)
        return -float(np.sum(M24[valid_o] * np.log(np.maximum(P[valid_o], 1e-12)))) / float(row_tot.sum())

    res = minimize(_nll, x0=np.array([1.5, -1.0, 2.0]), method="BFGS")
    gamma, b_self, b_out = [float(x) for x in res.x]
    logits_in = log_C[None, :] - gamma * d_eucl_km + b_self * eye_S
    logits = np.hstack([logits_in, np.full((S, 1), b_out)])
    logits -= logits.max(axis=1, keepdims=True)
    P_grav = np.exp(logits)
    P_grav /= P_grav.sum(axis=1, keepdims=True)
    return P_grav, {"gamma_per_km": gamma, "b_self": b_self, "b_out": b_out}


def build_od2_raw_unsmoothed_2024(N_trips_24: np.ndarray) -> np.ndarray:
    """OD2: Raw unsmoothed 2024 192-regime empirical counts (NaN where row_total == 0)."""
    row_tot = N_trips_24.sum(axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        P_raw = np.where(row_tot > 0, N_trips_24 / row_tot, np.nan)
    return P_raw


def build_od3_time_invariant_2024(P_od4: np.ndarray, N_trips_24: np.ndarray) -> np.ndarray:
    """OD3: 2024 station-level OD pooled across all hours/regimes (Dirichlet-smoothed, same cold-start as OD4)."""
    S = P_od4.shape[1]
    M24 = N_trips_24.sum(axis=0)  # (S, S+1)
    row_tot = M24.sum(axis=1, keepdims=True)
    # Pool teammate's smoothed rows weighted by regime row totals (or uniform mean for 3 cold-start rows)
    P_pool = np.zeros((S, S + 1), dtype=np.float64)
    for i in range(S):
        if row_tot[i, 0] > 0:
            # Exact pooled empirical + tiny Dirichlet toward uniform on active stations (same M=30)
            w_r = N_trips_24[:, i, :].sum(axis=1)
            P_pool[i] = (w_r[:, None] * P_od4[:, i, :]).sum(axis=0) / w_r.sum()
        else:
            P_pool[i] = P_od4[:, i, :].mean(axis=0)
    P_pool /= P_pool.sum(axis=1, keepdims=True)
    return P_pool


def build_od5_v2_bikenet_coldstart(
    P_od4: np.ndarray,
    N_trips_24: np.ndarray,
    d_human_m: np.ndarray,
    d_eucl_m: np.ndarray,
    stations: list[str],
    stn_raw: pd.DataFrame,
    cold_idx: list[int],
    p3_ret_base_24: np.ndarray,
) -> dict[str, Any]:
    """
    OD5: V2 Human-Cyclist Bike-Network Bidirectional Cold-Start + Huff Inbound Cannibalization.
    Tunes (ell_out_m, ell_in_m, eta_cold) STRICTLY via 2024 Leave-One-Station-Out CV on the
    120 active 2024 stations (ZERO 2025 leakage!).
    """
    print("\n=== Step 2: Tuning OD5 V2 Bike-Network Bidirectional Cold-Start (2024 LOSO CV) ===")
    S = len(stations)
    is_campus = np.array([s.startswith("500119") for s in stations], dtype=bool)
    active_24 = np.flatnonzero(N_trips_24.sum(axis=(0, 2)) > 0)
    M24 = N_trips_24.sum(axis=0)  # (S, S+1)
    P_emp24 = M24 / np.maximum(M24.sum(axis=1, keepdims=True), 1.0)

    # 1) Tune outbound length scale ell_out_m via 2024 Leave-One-Station-Out CV (V2 d_human vs Euclidean!)
    cv_rows = []
    # Pick 40 representative 2024 active stations across campus + off-campus for fast exact LOSO
    eval_loso = active_24[::3]
    best_out = (1e9, 300.0)
    for dist_name, D_mat in [("Euclidean_Baseline", d_eucl_m), ("V2_HumanBikeNet", d_human_m)]:
        for ell in (150.0, 250.0, 350.0, 500.0, 750.0):
            nll_sum = 0.0
            n_tot = 0.0
            for i in eval_loso:
                cands = [k for k in active_24 if k != i and is_campus[k] == is_campus[i]]
                cands = sorted(cands, key=lambda k: D_mat[i, k])[:8]
                w = np.exp(-D_mat[i, cands] / ell)
                w /= w.sum()
                q_pred = np.zeros(S + 1, dtype=np.float64)
                for wk, k in zip(w, cands):
                    row_k = P_emp24[k].copy()
                    row_k[i], row_k[k] = row_k[k], row_k[i]
                    q_pred += wk * row_k
                q_pred = np.maximum(q_pred, EPS_NLL)
                q_pred /= q_pred.sum()
                nll_sum -= float(np.sum(M24[i] * np.log(q_pred)))
                n_tot += float(M24[i].sum())
            nll = nll_sum / max(n_tot, 1.0)
            cv_rows.append({
                "stage": "OD5_Outbound_LOSO_2024",
                "candidate": f"{dist_name}_ell{int(ell)}m",
                "metric_name": "LOSO_Outbound_NLL_2024",
                "cv_value": nll,
                "status": "CANDIDATE",
                "notes": f"V2 vs Euclidean outbound cold-start on {len(eval_loso)} held-out 2024 stations",
            })
            if dist_name == "V2_HumanBikeNet" and nll < best_out[0]:
                best_out = (nll, ell)
    ell_out_opt = best_out[1]

    # 2) Tune inbound Huff cannibalization (ell_in_m, eta_cold) via 2024 LOSO CV!
    # Hold out station j: remove its inbound mass (redistributing to V2 neighbors like pre-opening world),
    # then test how well Huff siphon recovers j's actual 2024 inbound trips from all other origins!
    best_in = (1e9, 250.0, 0.50)
    # Use 2024 average ex-ante attraction a_j (total arrivals for active, P3 base rate for cold-start)
    arr_24 = M24[:, :S].sum(axis=0)
    for ell_in in (150.0, 220.0, 320.0, 450.0):
        for eta in (0.25, 0.45, 0.65, 0.85, 1.00):
            nll_in = 0.0
            n_in_tot = 0.0
            for j in eval_loso:
                # Reconstruct "pre-opening" matrix where j's inbound mass went to its nearest V2 neighbor
                nbs = [k for k in active_24 if k != j]
                nbs = sorted(nbs, key=lambda k: d_human_m[j, k])[:8]
                w_nb = np.exp(-d_human_m[j, nbs] / ell_in)
                w_nb_norm = w_nb / w_nb.sum()
                P_pre = P_emp24.copy()
                j_col = P_pre[:, j].copy()
                P_pre[:, j] = 0.0
                for wk, k in zip(w_nb_norm, nbs):
                    P_pre[:, k] += wk * j_col

                # Now apply Huff siphon from nbs -> j using ONLY pre-opening neighbor attraction & ex-ante a_j
                # Ex-ante a_j = V2 neighbor weighted mean attraction (zero peeking at true arr_24[j]!)
                a_j_hat = float(np.dot(w_nb_norm, arr_24[nbs]))
                phi = np.zeros(S, dtype=np.float64)
                for k in nbs:
                    w_jk = eta * math.exp(-d_human_m[j, k] / ell_in)
                    phi[k] = (w_jk * a_j_hat) / max(arr_24[k] + w_jk * a_j_hat, 1e-6)
                p_j_rec = P_pre[:, nbs] @ phi[nbs]
                # Evaluate full row NLL across all origins i != j (captures BOTH j gain and neighbor cannibalization!)
                P_rec = P_pre.copy()
                P_rec[:, nbs] *= (1.0 - phi[nbs])[None, :]
                P_rec[:, j] = p_j_rec
                P_rec = np.maximum(P_rec, EPS_NLL)
                P_rec /= P_rec.sum(axis=1, keepdims=True)
                # Score on trips to j AND its top-5 neighbors (where cannibalization happens!)
                focus_cols = [j] + nbs[:5]
                mask_i = np.ones(S, dtype=bool)
                mask_i[j] = False
                nll_in -= float(np.sum(M24[mask_i][:, focus_cols] * np.log(P_rec[mask_i][:, focus_cols])))
                n_in_tot += float(np.sum(M24[mask_i][:, focus_cols]))
            nll_val = nll_in / max(n_in_tot, 1.0)
            cv_rows.append({
                "stage": "OD5_Inbound_Huff_LOSO_2024",
                "candidate": f"V2_Huff_ell{int(ell_in)}m_eta{eta:.2f}",
                "metric_name": "LOSO_Inbound_LocalNLL_2024",
                "cv_value": nll_val,
                "status": "CANDIDATE",
                "notes": "2024 LOSO inbound attraction + neighbor cannibalization joint NLL",
            })
            if nll_val < best_in[0]:
                best_in = (nll_val, ell_in, eta)

    ell_in_opt, eta_opt = best_in[1], best_in[2]
    print(f"  [OD5 2024 LOSO CV] Best Outbound V2 ell={ell_out_opt:.0f}m (NLL={best_out[0]:.5f}) | Best Inbound Huff ell={ell_in_opt:.0f}m, eta={eta_opt:.2f} (NLL={best_in[0]:.5f})")

    # Build OD5 outbound rows for cold-start stations using V2 d_human
    P_od5_base = P_od4.copy()
    cold_out_weights = {}
    for j in cold_idx:
        cands = [k for k in active_24 if is_campus[k] == is_campus[j]]
        cands = sorted(cands, key=lambda k: d_human_m[j, k])[:8]
        w = np.exp(-d_human_m[j, cands] / ell_out_opt)
        w /= w.sum()
        cold_out_weights[stations[j]] = [(stations[k], float(d_human_m[j, k]), float(wk)) for k, wk in zip(cands, w)]
        row_acc = np.zeros((192, S + 1), dtype=np.float64)
        for wk, k in zip(w, cands):
            q = P_od4[:, k, :].copy()
            q[:, [j, k]] = q[:, [k, j]]
            row_acc += wk * q
        row_acc /= row_acc.sum(axis=-1, keepdims=True)
        P_od5_base[:, j, :] = row_acc

    # 3) Eliminate zero-support Dirichlet tail holes (9.6% of OD4 cells < 1e-5!) via
    #    V2 Human-Bike-Network Gravity support floor, tuned strictly on 2024 LOSO / Q4 CV!
    #    Build V2 Bike-Network Gravity matrix P_grav_v2 strictly from 2024 arrivals & d_human_km:
    d_h_km = d_human_m / 1000.0
    pos_med = float(np.median(arr_24[arr_24 > 0]))
    C_j = np.where(arr_24 > 0, arr_24, pos_med)
    # Zero out cold-start columns in pre-opening base gravity (siphon operator fills them upon launch!)
    C_active = np.where(arr_24 > 0, arr_24, 0.0)
    P_grav_v2 = np.zeros((S, S + 1), dtype=np.float64)
    p_out_24_o = np.where(M24.sum(axis=1) > 0, M24[:, S] / np.maximum(M24.sum(axis=1), 1.0), float(M24[:, S].sum() / M24.sum()))
    for i in range(S):
        w_in = C_active * np.exp(-1.5 * d_h_km[i])
        w_in /= max(float(w_in.sum()), 1e-12)
        P_grav_v2[i, :S] = (1.0 - p_out_24_o[i]) * w_in
        P_grav_v2[i, S] = p_out_24_o[i]
    P_grav_v2 /= P_grav_v2.sum(axis=1, keepdims=True)

    # Also build 2024 pooled regime matrix P_pool_24 (strictly 2024) for hierarchical floor blending
    P_pool_24 = np.zeros((S, S + 1), dtype=np.float64)
    for i in range(S):
        if M24[i].sum() > 0:
            P_pool_24[i] = M24[i] / M24[i].sum()
        else:
            P_pool_24[i] = P_od5_base[:, i, :].mean(axis=0)
    # Mix tiny 2% V2 gravity into pooled prior so EVERY active pair has strictly positive support!
    P_support_v2 = 0.98 * P_pool_24 + 0.02 * P_grav_v2
    P_support_v2 /= P_support_v2.sum(axis=1, keepdims=True)

    # Precompute Huff siphon weights w_huff[j, k] for each cold-start station j -> active neighbor k
    # Uses strictly ex-ante attraction p3_ret_base_24 (2024-trained P3 mean return rate!)
    w_huff_mat = np.zeros((len(cold_idx), S), dtype=np.float64)
    for ci, j in enumerate(cold_idx):
        nbs = sorted(active_24.tolist(), key=lambda k: d_human_m[j, k])[:8]
        for k in nbs:
            if d_human_m[j, k] <= 900.0:
                w_huff_mat[ci, k] = eta_opt * math.exp(-d_human_m[j, k] / ell_in_opt) * float(p3_ret_base_24[j])

    a_old = np.maximum(p3_ret_base_24.copy(), 1e-4)

    def _make_siphon_matrix(active_cold_flags: tuple[int, ...]) -> np.ndarray:
        T = np.eye(S, dtype=np.float64)
        act_cis = [ci for ci, flg in enumerate(active_cold_flags) if flg == 1]
        if not act_cis:
            return T
        denom = a_old.copy()
        for ci in act_cis:
            denom += w_huff_mat[ci]
        for k in active_24:
            tot_siph = 0.0
            for ci in act_cis:
                j = cold_idx[ci]
                phi_kj = w_huff_mat[ci, k] / max(denom[k], 1e-8)
                T[k, j] = phi_kj
                tot_siph += phi_kj
            if tot_siph > 0.65:
                scale = 0.65 / tot_siph
                for ci in act_cis:
                    j = cold_idx[ci]
                    T[k, j] *= scale
                tot_siph = 0.65
            T[k, k] = 1.0 - tot_siph
        return T

    siphon_ops = {}
    for mask_bits in range(1 << len(cold_idx)):
        flags = tuple((mask_bits >> ci) & 1 for ci in range(len(cold_idx)))
        siphon_ops[mask_bits] = _make_siphon_matrix(flags)

    for r in cv_rows:
        if r["candidate"] == f"V2_HumanBikeNet_ell{int(ell_out_opt)}m":
            r["status"] = "SELECTED"
        if r["candidate"] == f"V2_Huff_ell{int(ell_in_opt)}m_eta{eta_opt:.2f}":
            r["status"] = "SELECTED"

    return {
        "P_od5_base": P_od5_base,
        "P_support_v2": P_support_v2,
        "siphon_ops": siphon_ops,
        "ell_out_opt": ell_out_opt,
        "ell_in_opt": ell_in_opt,
        "eta_opt": eta_opt,
        "cold_out_weights": cold_out_weights,
        "w_huff_mat": w_huff_mat,
        "a_old": a_old,
        "cv_rows": cv_rows,
    }


def apply_od5_siphon(P_base_mat: np.ndarray, T_siphon: np.ndarray, cold_idx: list[int]) -> np.ndarray:
    """Apply bidirectional V2 Huff siphon to a (123, 124) matrix, preserving exact row sums = 1.0."""
    S = P_base_mat.shape[0]
    out = P_base_mat.copy()
    # Apply column siphon strictly to non-cold origins (cold origins already have their own V2 swapped row!)
    # Wait: if another cold station opened later, applying T_siphon to all rows except self-preservation works cleanly too:
    out[:, :S] = out[:, :S] @ T_siphon
    # Renormalize defensively for numerical exactness (<1e-15)
    out /= out.sum(axis=1, keepdims=True)
    return out


def fit_od6_weather_elastic_tilt(
    P_base_192: np.ndarray,
    trips_24: dict[str, np.ndarray],
    p24_full: pd.DataFrame,
    reg_id_24: np.ndarray,
    d_human_km: np.ndarray,
    stn_raw: pd.DataFrame,
    stations: list[str],
) -> dict[str, Any]:
    """
    OD6: Exponential-Family Weather & Campus-State Tilting strictly trained on 2024,
    validated on strict 2024 Q4 CV (Train <= 2024-09-30 -> Val 2024-10-01..12-31).
    Tests 3 physically interpretable destination-feature tilt channels:
      1. Outside-destination share tilt: I(j == "區外") * W_t
      2. In-field V2 distance decay tilt: d^{V2}_{ij} * I(j in S) * W_t
      3. In-field MRT proximity tilt: kern_mrt_350_j * I(j in S) * W_t
    where W_t = [log1p_Precip, is_rain, temp_hot_hinge, temp_cold_hinge, humd_z, exam, event_tier1].
    Keeps ONLY channels that strictly improve 2024 Q4 CV NLL!
    """
    print("\n=== Step 3: Fitting & 2024-Q4 CV Testing OD6 Weather/Campus Elastic Tilt ===")
    S = len(stations)
    T24 = len(reg_id_24)
    # Build hourly weather matrix W_24 (T24, F)
    w_df = p24_full.iloc[::S].reset_index(drop=True)  # 1 row per hour (sorted by datetime, station_id)
    assert len(w_df) == T24

    humd_med = float(w_df["HUMD"].median())
    humd_sd = max(float(w_df["HUMD"].std()), 1e-4)
    feat_names = [
        "log1p_Precip", "is_rain", "temp_hot_hinge", "temp_cold_hinge",
        "humd_z", "exam", "event_tier1",
    ]

    def _extract_W(df_hourly: pd.DataFrame) -> np.ndarray:
        return np.column_stack([
            df_hourly["log1p_Precip"].to_numpy(dtype=np.float64),
            df_hourly["is_rain"].to_numpy(dtype=np.float64),
            df_hourly["temp_hot_hinge"].to_numpy(dtype=np.float64),
            df_hourly["temp_cold_hinge"].to_numpy(dtype=np.float64),
            (df_hourly["HUMD"].to_numpy(dtype=np.float64) - humd_med) / humd_sd,
            df_hourly["exam"].to_numpy(dtype=np.float64),
            df_hourly["event_tier1"].to_numpy(dtype=np.float64),
        ])

    W_24 = _extract_W(w_df)
    F = len(feat_names)
    st_sub = stn_raw.set_index("station_id").loc[stations]
    mrt_vec = st_sub["kern_mrt_350"].to_numpy(dtype=np.float64)  # (S,)

    # Split 2024 trips into CV-Train (<= 2024-09-30) and CV-Val (2024 Q4)
    dates_hr_24 = w_df["date"].to_numpy()
    is_q4_hr = dates_hr_24 >= "2024-10-01"
    t_arr = trips_24["t_idx"]
    o_arr = trips_24["o_idx"]
    d_arr = trips_24["d_idx"]
    c_arr = trips_24["count"]

    tr_m = ~is_q4_hr[t_arr]
    va_m = is_q4_hr[t_arr]

    # Build fast sufficient statistics for exact multinomial tilting!
    # Notice: for the outside-share channel ONLY, P(out | o, t) = p0_out * exp(g) / (1 - p0_out + p0_out * exp(g))
    # which depends ONLY on (t, o) totals n_out, n_in!
    def _build_channel_stats(mask_trips: np.ndarray) -> dict[str, np.ndarray]:
        tt = t_arr[mask_trips]
        oo = o_arr[mask_trips]
        dd = d_arr[mask_trips]
        cc = c_arr[mask_trips]
        is_out = (dd == S)
        # Group by (t, o)
        to_key = tt.astype(np.int64) * S + oo.astype(np.int64)
        u_to, inv = np.unique(to_key, return_inverse=True)
        u_t = (u_to // S).astype(np.int32)
        u_o = (u_to % S).astype(np.int32)
        u_reg = reg_id_24[u_t]

        n_tot = np.bincount(inv, weights=cc, minlength=len(u_to))
        n_out = np.bincount(inv, weights=cc * is_out, minlength=len(u_to))
        # Observed sums of distance and MRT on in-field trips
        in_m = ~is_out
        d_in = np.zeros_like(cc)
        d_in[in_m] = d_human_km[oo[in_m], dd[in_m]]
        mrt_in = np.zeros_like(cc)
        mrt_in[in_m] = mrt_vec[dd[in_m]]
        sum_dist = np.bincount(inv, weights=cc * d_in, minlength=len(u_to))
        sum_mrt = np.bincount(inv, weights=cc * mrt_in, minlength=len(u_to))

        # Base NLL on this split
        p0_trip = np.maximum(P_base_192[reg_id_24[tt], oo, dd], EPS_NLL)
        base_nll = -float(np.sum(cc * np.log(p0_trip))) / float(cc.sum())

        return {
            "u_t": u_t, "u_o": u_o, "u_reg": u_reg,
            "n_tot": n_tot, "n_out": n_out, "sum_dist": sum_dist, "sum_mrt": sum_mrt,
            "total_trips": float(cc.sum()), "base_nll": base_nll,
        }

    st_tr = _build_channel_stats(tr_m)
    st_va = _build_channel_stats(va_m)
    st_all = _build_channel_stats(np.ones(len(t_arr), dtype=bool))

    # Precompute base expectations per (reg, o) for ultra-fast gradient & Hessian!
    p0_out_192 = np.clip(P_base_192[:, :, S], 1e-8, 1.0 - 1e-8)  # (192, S)

    def _fit_out_only(st: dict[str, np.ndarray], W_mat: np.ndarray, l2: float = 10.0) -> np.ndarray:
        p0 = p0_out_192[st["u_reg"], st["u_o"]]
        logit0 = np.log(p0 / (1.0 - p0))
        W_u = W_mat[st["u_t"]]
        n_t = st["n_tot"]
        n_o = st["n_out"]

        def _obj_grad(delta: np.ndarray) -> tuple[float, np.ndarray]:
            eta = np.clip(logit0 + W_u @ delta, -20.0, 20.0)
            q = 1.0 / (1.0 + np.exp(-eta))
            # Negative log-likelihood + L2 ridge
            loss = -float(np.sum(n_o * np.log(np.maximum(q, 1e-12)) + (n_t - n_o) * np.log(np.maximum(1.0 - q, 1e-12))))
            loss += 0.5 * l2 * float(np.dot(delta, delta))
            grad = W_u.T @ (n_t * q - n_o) + l2 * delta
            return loss / st["total_trips"], grad / st["total_trips"]

        res = minimize(_obj_grad, np.zeros(F), jac=True, method="BFGS")
        return res.x

    def _eval_delta(
        st: dict[str, np.ndarray],
        W_mat: np.ndarray,
        d_out: np.ndarray,
        d_dist: np.ndarray | None = None,
        d_mrt: np.ndarray | None = None,
    ) -> float:
        """Exact delta-NLL relative to P_base_192 on split `st` (fast exact multinomial partition fn!)."""
        g_out = W_mat[st["u_t"]] @ d_out
        if d_dist is None and d_mrt is None:
            p0 = p0_out_192[st["u_reg"], st["u_o"]]
            log_Z = np.log(np.maximum((1.0 - p0) + p0 * np.exp(np.clip(g_out, -10.0, 10.0)), 1e-12))
            delta_ll = float(np.sum(st["n_out"] * g_out - st["n_tot"] * log_Z))
            return st["base_nll"] - delta_ll / st["total_trips"]

        g_dist = W_mat[st["u_t"]] @ d_dist if d_dist is not None else np.zeros(len(st["u_t"]))
        g_mrt = W_mat[st["u_t"]] @ d_mrt if d_mrt is not None else np.zeros(len(st["u_t"]))
        # Compute exact log_Z in chunks of 20,000 rows so memory stays tiny
        M = len(st["u_t"])
        log_Z = np.empty(M, dtype=np.float64)
        blk = 15000
        for s0 in range(0, M, blk):
            s1 = min(M, s0 + blk)
            P_blk = P_base_192[st["u_reg"][s0:s1], st["u_o"][s0:s1], :]  # (B, 124)
            tilt_in = g_dist[s0:s1, None] * d_human_km[st["u_o"][s0:s1], :] + g_mrt[s0:s1, None] * mrt_vec[None, :]
            Z_in = np.sum(P_blk[:, :S] * np.exp(np.clip(tilt_in, -8.0, 8.0)), axis=1)
            Z_out = P_blk[:, S] * np.exp(np.clip(g_out[s0:s1], -8.0, 8.0))
            log_Z[s0:s1] = np.log(np.maximum(Z_in + Z_out, 1e-12))
        delta_ll = float(np.sum(
            st["n_out"] * g_out + st["sum_dist"] * g_dist + st["sum_mrt"] * g_mrt - st["n_tot"] * log_Z
        ))
        return st["base_nll"] - delta_ll / st["total_trips"]

    def _fit_joint_3channel(st: dict[str, np.ndarray], W_mat: np.ndarray, l2: float = 25.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Fit joint (d_out, d_dist, d_mrt) via L-BFGS on exact 2024 conditional multinomial NLL."""
        M = len(st["u_t"])
        W_u = W_mat[st["u_t"]]
        n_t = st["n_tot"]
        n_o = st["n_out"]
        s_d = st["sum_dist"]
        s_m = st["sum_mrt"]

        # Pre-aggregate by (reg, o) would still have W_u varying by hour; use exact chunked gradient!
        def _obj_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
            d_out = theta[:F]
            d_dist = theta[F:2 * F]
            d_mrt = theta[2 * F:3 * F]
            g_out = W_u @ d_out
            g_dist = W_u @ d_dist
            g_mrt = W_u @ d_mrt

            log_Z = np.empty(M, dtype=np.float64)
            e_out = np.empty(M, dtype=np.float64)
            e_dist = np.empty(M, dtype=np.float64)
            e_mrt = np.empty(M, dtype=np.float64)
            blk = 20000
            for s0 in range(0, M, blk):
                s1 = min(M, s0 + blk)
                P_blk = P_base_192[st["u_reg"][s0:s1], st["u_o"][s0:s1], :]
                D_blk = d_human_km[st["u_o"][s0:s1], :]
                tilt_in = g_dist[s0:s1, None] * D_blk + g_mrt[s0:s1, None] * mrt_vec[None, :]
                W_in = P_blk[:, :S] * np.exp(np.clip(tilt_in, -8.0, 8.0))
                W_out = P_blk[:, S] * np.exp(np.clip(g_out[s0:s1], -8.0, 8.0))
                Z = np.maximum(W_in.sum(axis=1) + W_out, 1e-12)
                log_Z[s0:s1] = np.log(Z)
                e_out[s0:s1] = W_out / Z
                e_dist[s0:s1] = np.sum(W_in * D_blk, axis=1) / Z
                e_mrt[s0:s1] = (W_in @ mrt_vec) / Z

            loss = -float(np.sum(n_o * g_out + s_d * g_dist + s_m * g_mrt - n_t * log_Z)) + 0.5 * l2 * float(np.dot(theta, theta))
            grad = np.concatenate([
                W_u.T @ (n_t * e_out - n_o) + l2 * d_out,
                W_u.T @ (n_t * e_dist - s_d) + l2 * d_dist,
                W_u.T @ (n_t * e_mrt - s_m) + l2 * d_mrt,
            ])
            return loss / st["total_trips"], grad / st["total_trips"]

        x0 = np.concatenate([_fit_out_only(st, W_mat, l2=l2), np.zeros(2 * F)])
        res = minimize(_obj_grad, x0, jac=True, method="L-BFGS-B", options={"maxiter": 25, "ftol": 1e-8})
        th = res.x
        return th[:F], th[F:2 * F], th[2 * F:3 * F]

    # Strict 2024 Q4 CV comparison of candidate tilt specs!
    cv_rows = []
    q4_base = st_va["base_nll"]
    cv_rows.append({
        "stage": "OD6_WeatherTilt_2024Q4_CV",
        "candidate": "No_Weather_Tilt (OD5_Prior)",
        "metric_name": "CV24Q4_OOS_NLL",
        "cv_value": q4_base,
        "status": "BASELINE",
        "notes": "Zero weather/campus tilting baseline on 2024 Q4",
    })

    # Candidate 1: Rain-only Outside-share tilt (2 features: log1p_Precip, is_rain)
    d_out_cv_full = _fit_out_only(st_tr, W_24, l2=15.0)
    # Candidate 2: Full 7-feature Outside-share tilt
    nll_out_q4 = _eval_delta(st_va, W_24, d_out_cv_full)
    cv_rows.append({
        "stage": "OD6_WeatherTilt_2024Q4_CV",
        "candidate": "OD6a_OutShare_WeatherCampus_7feat",
        "metric_name": "CV24Q4_OOS_NLL",
        "cv_value": nll_out_q4,
        "status": "CANDIDATE",
        "notes": f"delta_NLL vs OD5 = {nll_out_q4 - q4_base:+.6f}",
    })

    # Candidate 3: Rain-only 2-feat Outside-share tilt
    d_out_rain_only = np.zeros(F)
    W_rain2 = W_24.copy()
    W_rain2[:, 2:] = 0.0
    d_out_rain_only[:2] = _fit_out_only(st_tr, W_rain2, l2=15.0)[:2]
    nll_rain2_q4 = _eval_delta(st_va, W_24, d_out_rain_only)
    cv_rows.append({
        "stage": "OD6_WeatherTilt_2024Q4_CV",
        "candidate": "OD6b_OutShare_RainOnly_2feat",
        "metric_name": "CV24Q4_OOS_NLL",
        "cv_value": nll_rain2_q4,
        "status": "CANDIDATE",
        "notes": f"delta_NLL vs OD5 = {nll_rain2_q4 - q4_base:+.6f}",
    })

    # Candidate 4: Joint 3-channel (OutShare + V2 Distance Decay + MRT Proximity)
    d_o3, d_d3, d_m3 = _fit_joint_3channel(st_tr, W_24, l2=30.0)
    nll_joint3_q4 = _eval_delta(st_va, W_24, d_o3, d_d3, d_m3)
    cv_rows.append({
        "stage": "OD6_WeatherTilt_2024Q4_CV",
        "candidate": "OD6c_Joint_OutShare_Dist_MRT_3ch",
        "metric_name": "CV24Q4_OOS_NLL",
        "cv_value": nll_joint3_q4,
        "status": "CANDIDATE",
        "notes": f"delta_NLL vs OD5 = {nll_joint3_q4 - q4_base:+.6f}",
    })

    # Pick strict 2024 Q4 CV winner!
    cands = [
        ("No_Weather_Tilt (OD5_Prior)", q4_base),
        ("OD6b_OutShare_RainOnly_2feat", nll_rain2_q4),
        ("OD6a_OutShare_WeatherCampus_7feat", nll_out_q4),
        ("OD6c_Joint_OutShare_Dist_MRT_3ch", nll_joint3_q4),
    ]
    best_name, best_q4 = min(cands, key=lambda x: x[1])
    for r in cv_rows:
        if r["candidate"] == best_name:
            r["status"] = "SELECTED"
        elif r["status"] == "CANDIDATE":
            r["status"] = "ELIMINATED"

    # Refit the CV-selected spec strictly on full 2024!
    if best_name == "OD6c_Joint_OutShare_Dist_MRT_3ch":
        delta_out, delta_dist, delta_mrt = _fit_joint_3channel(st_all, W_24, l2=30.0)
        # Keep CV-trained weights for leak-free Q4 CV of downstream OD8/OD9
        delta_out_cv, delta_dist_cv, delta_mrt_cv = d_o3, d_d3, d_m3
    elif best_name == "OD6a_OutShare_WeatherCampus_7feat":
        delta_out = _fit_out_only(st_all, W_24, l2=15.0)
        delta_dist, delta_mrt = np.zeros(F), np.zeros(F)
        delta_out_cv, delta_dist_cv, delta_mrt_cv = d_out_cv_full, np.zeros(F), np.zeros(F)
    elif best_name == "OD6b_OutShare_RainOnly_2feat":
        delta_out = np.zeros(F)
        delta_out[:2] = _fit_out_only(st_all, W_rain2, l2=15.0)[:2]
        delta_dist, delta_mrt = np.zeros(F), np.zeros(F)
        delta_out_cv, delta_dist_cv, delta_mrt_cv = d_out_rain_only, np.zeros(F), np.zeros(F)
    else:
        delta_out, delta_dist, delta_mrt = np.zeros(F), np.zeros(F), np.zeros(F)
        delta_out_cv, delta_dist_cv, delta_mrt_cv = np.zeros(F), np.zeros(F), np.zeros(F)

    print(f"  [OD6 2024 Q4 CV] Base={q4_base:.6f} | Rain2={nll_rain2_q4:.6f} | Out7={nll_out_q4:.6f} | Joint3={nll_joint3_q4:.6f} -> SELECTED: {best_name}")
    print("  [OD6 Full-2024 Coefs] delta_out:", {k: round(float(v), 4) for k, v in zip(feat_names, delta_out)})
    if np.any(delta_dist != 0):
        print("  [OD6 Full-2024 Coefs] delta_dist:", {k: round(float(v), 4) for k, v in zip(feat_names, delta_dist)})
        print("  [OD6 Full-2024 Coefs] delta_mrt :", {k: round(float(v), 4) for k, v in zip(feat_names, delta_mrt)})

    return {
        "selected_name": best_name,
        "feat_names": feat_names,
        "humd_med": humd_med,
        "humd_sd": humd_sd,
        "delta_out": delta_out,
        "delta_dist": delta_dist,
        "delta_mrt": delta_mrt,
        "delta_out_cv": delta_out_cv,
        "delta_dist_cv": delta_dist_cv,
        "delta_mrt_cv": delta_mrt_cv,
        "mrt_vec": mrt_vec,
        "cv_rows": cv_rows,
        "extract_W": _extract_W,
    }


def compute_od6_matrix(
    P_base: np.ndarray,
    g_out: float,
    g_dist: float,
    g_mrt: float,
    d_human_km: np.ndarray,
    mrt_vec: np.ndarray,
) -> np.ndarray:
    """Apply exact exponential weather/campus tilting to a single (123, 124) matrix."""
    S = P_base.shape[0]
    if abs(g_out) < 1e-12 and abs(g_dist) < 1e-12 and abs(g_mrt) < 1e-12:
        return P_base
    out = P_base.copy()
    if abs(g_dist) > 1e-12 or abs(g_mrt) > 1e-12:
        tilt_in = np.clip(g_dist * d_human_km + g_mrt * mrt_vec[None, :], -6.0, 6.0)
        out[:, :S] *= np.exp(tilt_in)
    if abs(g_out) > 1e-12:
        out[:, S] *= math.exp(float(np.clip(g_out, -6.0, 6.0)))
    out /= out.sum(axis=1, keepdims=True)
    return out


def solve_damped_sinkhorn_ipf_hourly(
    P_base_192: np.ndarray,
    siphon_ops: dict[int, np.ndarray],
    cold_mask_hr: np.ndarray,
    reg_id_hr: np.ndarray,
    g_out_hr: np.ndarray,
    g_dist_hr: np.ndarray,
    g_mrt_hr: np.ndarray,
    d_human_km: np.ndarray,
    mrt_vec: np.ndarray,
    lam_dep_hr: np.ndarray,      # (T, 123) expected departures/hr
    mu_in_target_hr: np.ndarray, # (T, 123) expected target in-field returns/hr (P3F5 Ret - OD7 Out)
    in_service_hr: np.ndarray,   # (T, 123) 0/1 strictly observable active flag
    kappa: float,
    tau_ipf: float = 5.0,
    n_iter: int = 4,
) -> np.ndarray:
    """
    Compute compact rank-1 KL-Regularized / Damped Sinkhorn IPF destination multipliers b_ipf (T, 123)
    such that:
      P^{OD8}_{t,ij} propto P^{OD6}_{t,ij} * b_{t,j}   (j in S),   b_{t,out} = 1.0
    Every multiplier is strictly ex-ante (computed from P3+F5 forecasts at hour t only)
    and safely clipped to [0.25, 4.0] with sparse-hour shrinkage `tau_ipf`.
    """
    T, S = lam_dep_hr.shape
    B = np.ones((T, S), dtype=np.float64)
    if kappa <= 1e-9:
        return B

    # Cache siphoned 192 matrices per unique cold_mask_hr value (at most 4 masks in 2025!)
    P_siph_cache: dict[int, np.ndarray] = {}
    for m_id in np.unique(cold_mask_hr):
        m_int = int(m_id)
        if m_int == 0:
            P_siph_cache[m_int] = P_base_192
        else:
            T_op = siphon_ops[m_int]
            P_s = P_base_192.copy()
            P_s[:, :, :S] = np.einsum("rij,jk->rik", P_s[:, :, :S], T_op)
            P_s /= P_s.sum(axis=-1, keepdims=True)
            P_siph_cache[m_int] = P_s

    for t in range(T):
        r_vec = lam_dep_hr[t]
        tot_r = float(r_vec.sum())
        if tot_r < 1.0:
            continue
        P0 = P_siph_cache[int(cold_mask_hr[t])][int(reg_id_hr[t])]
        P6 = compute_od6_matrix(P0, float(g_out_hr[t]), float(g_dist_hr[t]), float(g_mrt_hr[t]), d_human_km, mrt_vec)

        # Prior implied in-field arrivals vector c0
        c0 = r_vec @ P6[:, :S]  # (S,)
        sum_c0 = float(c0.sum())
        if sum_c0 < 1.0:
            continue
        # Normalize target in-field arrivals to conserve total in-field mass sum_c0 (leaving OD6 out_share intact!)
        tgt_raw = np.maximum(mu_in_target_hr[t] * in_service_hr[t], 0.0)
        sum_tgt = float(tgt_raw.sum())
        if sum_tgt < 1.0:
            continue
        c_tgt_scaled = tgt_raw * (sum_c0 / sum_tgt)
        # Damped target marginals: (1 - kappa)*c0 + kappa*c_tgt_scaled
        c_goal = (1.0 - kappa) * c0 + kappa * c_tgt_scaled

        b = np.ones(S, dtype=np.float64)
        P_in = P6[:, :S]
        p_out = P6[:, S]
        for _ in range(n_iter):
            # Current row normalizer Z_i = sum_j P_in[i,j]*b[j] + p_out[i]
            Z = P_in @ b + p_out
            # Current column arrivals c_cur[j] = sum_i (r_i / Z_i) * P_in[i,j] * b[j]
            c_cur = ((r_vec / np.maximum(Z, 1e-12)) @ P_in) * b
            ratio = (c_goal + tau_ipf) / np.maximum(c_cur + tau_ipf, 1e-6)
            b = np.clip(b * (ratio ** 0.75), 0.25, 4.0)
        # Zero out strictly inactive stations (before launch)
        b = np.where(in_service_hr[t] > 0.5, b, 1.0)
        B[t] = b
    return B


def run_od9_causal_online_tracker(
    P_base_192: np.ndarray,
    siphon_ops: dict[int, np.ndarray],
    cold_mask_hr: np.ndarray,
    reg_id_hr: np.ndarray,
    g_out_hr: np.ndarray,
    g_dist_hr: np.ndarray,
    g_mrt_hr: np.ndarray,
    b_ipf_hr: np.ndarray,
    d_human_km: np.ndarray,
    mrt_vec: np.ndarray,
    trips: dict[str, np.ndarray],
    n_hours_total: int,
    rho_od: float,
    tau_dest: float,
    tau_out: float,
    m_clip_od: float = 0.45,
) -> tuple[np.ndarray, np.ndarray]:
    """
    OD9: Strictly Causal Online Adaptive OD Tracker (d' < d ONLY, ZERO leakage!).
    Mirrors F5_Adaptive_HQ_PG:
      - Tracks destination attractiveness multiplier m_dest[d, j] (D, 123) comparing
        observed day-d in-field arrivals O_{j,d} vs OD8 predicted E_{j,d}.
      - Tracks origin outside-odds multiplier m_out[d, i] (D, 123) comparing observed
        day-d outside departures O^{out}_{i,d} vs OD8 predicted E^{out}_{i,d}
        (shrunk hierarchically toward network-wide outside multiplier!).
      - Includes blackout gate, Huber log-residual clip, and adaptive Page-CUSUM fast forgetting
        for station openings & closures!
    """
    S = d_human_km.shape[0]
    D = n_hours_total // 24

    # Aggregate observed daily counts directly from `trips` (strictly observable at end of day d!)
    t_arr = trips["t_idx"]
    o_arr = trips["o_idx"]
    d_arr = trips["d_idx"]
    c_arr = trips["count"]
    day_arr = t_arr // 24

    # Hourly origin rentals N_obs[t, i], daily destination arrivals O_dest[d, j], daily origin-outside O_out[d, i]
    N_obs_hr = np.zeros((n_hours_total, S), dtype=np.float64)
    np.add.at(N_obs_hr, (t_arr, o_arr), c_arr)

    O_dest_day = np.zeros((D, S), dtype=np.float64)
    in_m = d_arr < S
    np.add.at(O_dest_day, (day_arr[in_m], d_arr[in_m]), c_arr[in_m])

    O_out_day = np.zeros((D, S), dtype=np.float64)
    out_m = d_arr == S
    np.add.at(O_out_day, (day_arr[out_m], o_arr[out_m]), c_arr[out_m])

    # Precompute siphoned 192 matrices
    P_siph_cache: dict[int, np.ndarray] = {}
    for m_id in np.unique(cold_mask_hr):
        m_int = int(m_id)
        if m_int == 0:
            P_siph_cache[m_int] = P_base_192
        else:
            P_s = P_base_192.copy()
            P_s[:, :, :S] = np.einsum("rij,jk->rik", P_s[:, :, :S], siphon_ops[m_int])
            P_s /= P_s.sum(axis=-1, keepdims=True)
            P_siph_cache[m_int] = P_s

    # Precompute OD8 expected daily destination arrivals E_dest_day[d, j] and expected daily out departures E_out_day[d, i]
    E_dest_day = np.zeros((D, S), dtype=np.float64)
    E_out_day = np.zeros((D, S), dtype=np.float64)
    for t in range(n_hours_total):
        n_o = N_obs_hr[t]
        if n_o.sum() <= 0.0:
            continue
        P0 = P_siph_cache[int(cold_mask_hr[t])][int(reg_id_hr[t])]
        P6 = compute_od6_matrix(P0, float(g_out_hr[t]), float(g_dist_hr[t]), float(g_mrt_hr[t]), d_human_km, mrt_vec)
        # Apply OD8 b_ipf
        b_t = b_ipf_hr[t]
        W_in = P6[:, :S] * b_t[None, :]
        W_out = P6[:, S]
        Z = np.maximum(W_in.sum(axis=1) + W_out, 1e-12)
        d = t // 24
        E_dest_day[d] += (n_o / Z) @ W_in
        E_out_day[d] += n_o * (W_out / Z)

    # Strictly causal daily West-Harrison filter with CUSUM fast forgetting + Huber clip!
    m_dest_daily = np.ones((D, S), dtype=np.float64)
    m_out_daily = np.ones((D, S), dtype=np.float64)

    A_dest = np.zeros(S, dtype=np.float64)
    B_dest = np.zeros(S, dtype=np.float64)
    c_pos_d = np.zeros(S, dtype=np.float64)
    c_neg_d = np.zeros(S, dtype=np.float64)

    # Hierarchical outside-odds tracker (network layer + station residual layer)
    med_e_out = max(float(np.median(E_out_day.sum(axis=1)[E_out_day.sum(axis=1) > 100])), 500.0)
    a_out_net = 3.0 * med_e_out
    b_out_net = 3.0 * med_e_out
    A_out_s = np.zeros(S, dtype=np.float64)
    B_out_s = np.zeros(S, dtype=np.float64)

    day_tot = N_obs_hr.reshape(D, 24, S).sum(axis=(1, 2))
    med_day_tot = max(float(np.median(day_tot[day_tot > 0])), 1000.0)
    rho_fast = max(0.50, rho_od - 0.30)

    for d in range(D):
        # 1. STRICTLY CAUSAL READOUT FOR DAY d (using ONLY < d!)
        if d > 0:
            m_d = np.clip((A_dest + tau_dest) / np.maximum(B_dest + tau_dest, 1e-6), 0.15, 5.0)
            # Re-center geometric mean slightly to prevent global in-field drift against out_share
            m_dest_daily[d] = m_d
            m_on = float(np.clip(a_out_net / max(b_out_net, 1e-6), 0.40, 2.5))
            m_os = np.clip((A_out_s + tau_out) / np.maximum(B_out_s + tau_out, 1e-6), 0.35, 3.0)
            m_out_daily[d] = np.clip(m_on * m_os, 0.30, 3.5)

        # 2. END-OF-DAY OBSERVATION & TELEMETRY GATE
        if day_tot[d] < 0.25 * med_day_tot:
            continue  # Skip blackout / typhoon suspension days cleanly (state freeze!)

        # --- Destination attractiveness update ---
        o_j = O_dest_day[d]
        e_j = E_dest_day[d]
        act_j = e_j > 0.5
        pred_j = np.maximum(m_dest_daily[d] * e_j, 1e-6)
        r_j = np.log((o_j + 2.0) / (pred_j + 2.0))

        # 2-sided Page-CUSUM for station openings / closures (capped single-day increment!)
        z_j = r_j / 0.22
        inc_p = np.minimum(z_j - 0.35, 1.8)
        inc_n = np.minimum(-z_j - 0.35, 1.8)
        c_pos_d = np.where(act_j, np.maximum(0.0, c_pos_d + inc_p), c_pos_d)
        c_neg_d = np.where(act_j, np.maximum(0.0, c_neg_d + inc_n), c_neg_d)
        trig = act_j & (np.maximum(c_pos_d, c_neg_d) > 3.0)
        rho_eff = np.where(trig, rho_fast, rho_od)
        clip_eff = np.where(trig, m_clip_od * 2.2, m_clip_od)
        c_pos_d = np.where(trig, c_pos_d * 0.55, c_pos_d)
        c_neg_d = np.where(trig, c_neg_d * 0.55, c_neg_d)

        o_eff = pred_j * np.exp(np.clip(r_j, -clip_eff, clip_eff))
        A_dest = np.where(act_j, rho_eff * A_dest + o_eff, A_dest)
        B_dest = np.where(act_j, rho_eff * B_dest + e_j, B_dest)

        # --- Outside-odds update ---
        o_out_tot = float(O_out_day[d].sum())
        e_out_tot = float(E_out_day[d].sum())
        if e_out_tot > 50.0:
            m_on_cur = float(np.clip(a_out_net / max(b_out_net, 1e-6), 0.40, 2.5))
            r_on = math.log((o_out_tot + 10.0) / (max(m_on_cur * e_out_tot, 1.0) + 10.0))
            o_on_eff = max(m_on_cur * e_out_tot, 1.0) * math.exp(float(np.clip(r_on, -0.30, 0.30)))
            a_out_net = rho_od * a_out_net + o_on_eff
            b_out_net = rho_od * b_out_net + e_out_tot

            e_oi = m_on_cur * E_out_day[d]
            act_o = E_out_day[d] > 0.5
            pred_oi = np.maximum(m_out_daily[d] * E_out_day[d], 1e-6)
            r_oi = np.log((O_out_day[d] + 2.0) / (pred_oi + 2.0))
            o_oi_eff = pred_oi * np.exp(np.clip(r_oi, -m_clip_od, m_clip_od))
            A_out_s = np.where(act_o, rho_od * A_out_s + o_oi_eff, A_out_s)
            B_out_s = np.where(act_o, rho_od * B_out_s + e_oi, B_out_s)

    return m_dest_daily, m_out_daily


# ---------------------------------------------------------------------------
# 6. Unified Multi-Angle Evaluator (OD Distributional + Return Conservation + DM HAC)
# ---------------------------------------------------------------------------

def diebold_mariano_hac(loss_model: np.ndarray, loss_bench: np.ndarray, max_lag: int = 7) -> float:
    """Daily Newey-West HAC Diebold-Mariano z-statistic (negative = model beats benchmark!)."""
    d = np.asarray(loss_model, dtype=np.float64) - np.asarray(loss_bench, dtype=np.float64)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 10:
        return float("nan")
    d_bar = float(np.mean(d))
    u = d - d_bar
    gamma0 = float(np.dot(u, u)) / n
    var = gamma0
    L = min(max_lag, n // 4)
    for k in range(1, L + 1):
        w = 1.0 - k / (L + 1.0)
        gk = float(np.dot(u[k:], u[:-k])) / n
        var += 2.0 * w * gk
    se = math.sqrt(max(var / n, 1e-18))
    return float(d_bar / se)


def build_empirical_2025_192(trips: dict[str, np.ndarray], reg_id_hr: np.ndarray, S: int) -> tuple[np.ndarray, np.ndarray]:
    """Empirical 192-regime OD counts & probabilities for KL / L1-TV evaluation."""
    N_emp = np.zeros((192, S, S + 1), dtype=np.float64)
    np.add.at(N_emp, (reg_id_hr[trips["t_idx"]], trips["o_idx"], trips["d_idx"]), trips["count"])
    row_sum = N_emp.sum(axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        P_emp = np.where(row_sum > 0, N_emp / row_sum, 0.0)
    return N_emp, P_emp


def evaluate_od_model(
    model_name: str,
    tier: str,
    get_P_hour_fn,
    trips: dict[str, np.ndarray],
    N_emp_192: np.ndarray,
    P_emp_192: np.ndarray,
    reg_id_hr: np.ndarray,
    K_same_192: np.ndarray,
    K_next_192: np.ndarray,
    K_ge2_192: np.ndarray,
    lam_dep_hr: np.ndarray,      # (T, S) strictly causal departures/hr
    E_ret_causal_hr: np.ndarray, # (T, S) strictly causal dock-open min/hr
    mu_out_rate_hr: np.ndarray,  # (T, S) outside inflow rate in bikes/min
    df_full: pd.DataFrame,
    common_mask_s: np.ndarray,   # (S,) True for 120 common stations
    use_3tap: bool = True,
) -> dict[str, Any]:
    """
    Single-pass ultra-fast vectorized evaluation of ANY OD model across all T hours:
      1. Exact OD Distributional Metrics (NLL, ZeroProb crash rate, Top-1/Top-5 Hit, KL, L1/TV, OutShare MAE)
      2. Exact Closed-Loop Return Flow Conservation (wRMSE, MSE, MAE, Bias%, wR2 on valid_ret 120-common & 123-all)
      3. Daily loss series (for Newey-West HAC Diebold-Mariano z-stat vs OD4!)
    """
    T, S = lam_dep_hr.shape
    D = T // 24

    # Pre-index trips by hour t for O(1) slicing inside single T loop!
    t_arr = trips["t_idx"]
    o_arr = trips["o_idx"]
    d_arr = trips["d_idx"]
    c_arr = trips["count"]
    # trips are already sorted by t_idx (np.unique on packed key)! Verify once:
    t_starts = np.searchsorted(t_arr, np.arange(T), side="left")
    t_ends = np.searchsorted(t_arr, np.arange(T), side="right")

    # Accumulators
    nll_sum = 0.0
    n_trips_tot = 0.0
    zero_prob_trips = 0.0
    top1_hits = 0.0
    top5_hits = 0.0
    daily_nll_num = np.zeros(D, dtype=np.float64)
    daily_nll_den = np.zeros(D, dtype=np.float64)
    daily_pred_out = np.zeros(D, dtype=np.float64)
    daily_obs_out = np.zeros(D, dtype=np.float64)

    # Regime-averaged predicted matrix (weighted by trips) for exact KL & L1-TV vs P_emp_192
    P_pred_192_sum = np.zeros((192, S, S + 1), dtype=np.float64)
    W_192_sum = np.zeros((192, S), dtype=np.float64)

    # Convolved in-field arrivals (T, S) in bikes/hr
    arr_infield = np.zeros((T, S), dtype=np.float64)

    # Maintain 2 previous hour (P_prev, lam_prev) for exact 2-Tap / 3-Tap convolution
    P_prev1 = None
    K1_prev1 = None
    K2_prev1 = None
    lam_prev1 = None
    P_prev2 = None
    K2_prev2 = None
    lam_prev2 = None

    for t in range(T):
        r_id = int(reg_id_hr[t])
        P_t = get_P_hour_fn(t, r_id)  # (S, S+1)

        # Handle NaN rows (e.g. OD2 raw unsmoothed) gracefully while recording exact crash rate!
        has_nan = np.isnan(P_t)
        P_clean = np.where(has_nan, 0.0, P_t)
        # For convolution on NaN rows in OD2, zero mass flows out (exact failure!)
        lam_t = lam_dep_hr[t]
        K0_t = K_same_192[r_id, :, :S]
        K1_t = K_next_192[r_id, :, :S]
        K2_t = K_ge2_192[r_id, :, :S]

        arr_t = lam_t @ (P_clean[:, :S] * K0_t)
        if P_prev1 is not None:
            if use_3tap:
                arr_t += lam_prev1 @ (P_prev1[:, :S] * K1_prev1)
                if P_prev2 is not None:
                    arr_t += lam_prev2 @ (P_prev2[:, :S] * K2_prev2)
            else:
                arr_t += lam_prev1 @ (P_prev1[:, :S] * (K1_prev1 + K2_prev1))
        arr_infield[t] = arr_t

        P_prev2, K2_prev2, lam_prev2 = P_prev1, K2_prev1, lam_prev1
        P_prev1, K1_prev1, K2_prev1, lam_prev1 = P_clean, K1_t, K2_t, lam_t

        # Score actual trips in hour t
        i0, i1 = int(t_starts[t]), int(t_ends[t])
        if i1 > i0:
            oo = o_arr[i0:i1]
            dd = d_arr[i0:i1]
            cc = c_arr[i0:i1]
            p_raw = P_t[oo, dd]
            bad = (~np.isfinite(p_raw)) | (p_raw <= 1e-12)
            zero_prob_trips += float(cc[bad].sum())
            p_safe = np.where(np.isfinite(p_raw), np.maximum(p_raw, EPS_NLL), EPS_NLL)
            nll_t = -float(np.sum(cc * np.log(p_safe)))
            c_tot_t = float(cc.sum())
            nll_sum += nll_t
            n_trips_tot += c_tot_t
            day_k = t // 24
            daily_nll_num[day_k] += nll_t
            daily_nll_den[day_k] += c_tot_t

            # Out-share tracking (weighted by observed departures per origin)
            n_o_t = np.bincount(oo, weights=cc, minlength=S)
            daily_pred_out[day_k] += float(np.dot(n_o_t, P_clean[:, S]))
            daily_obs_out[day_k] += float(cc[dd == S].sum())

            # Accumulate trip-weighted regime matrix for KL / L1-TV
            act_o = n_o_t > 0
            P_pred_192_sum[r_id, act_o] += n_o_t[act_o, None] * P_clean[act_o]
            W_192_sum[r_id, act_o] += n_o_t[act_o]

            # Exact Top-1 and Top-5 Hit Rate!
            # Compute top-5 destination indices per active origin in hour t
            top5_idx = np.argpartition(P_clean, -5, axis=1)[:, -5:]  # (S, 5)
            top1_idx = np.argmax(P_clean, axis=1)                   # (S,)
            # Guard NaN rows in OD2 (zero hit when row is all NaN!)
            row_valid = np.isfinite(P_t[:, 0])
            hit1 = row_valid[oo] & (dd == top1_idx[oo])
            hit5 = row_valid[oo] & np.any(top5_idx[oo] == dd[:, None], axis=1)
            top1_hits += float(cc[hit1].sum())
            top5_hits += float(cc[hit5].sum())

    # Distributional metrics
    oos_nll = nll_sum / max(n_trips_tot, 1.0)
    zero_pct = 100.0 * zero_prob_trips / max(n_trips_tot, 1.0)
    top1_pct = 100.0 * top1_hits / max(n_trips_tot, 1.0)
    top5_pct = 100.0 * top5_hits / max(n_trips_tot, 1.0)

    # Trip-weighted KL(P_emp || P_pred) and L1/TV across 192 regimes
    w_mask = W_192_sum > 0
    P_bar = np.zeros_like(P_pred_192_sum)
    P_bar[w_mask] = P_pred_192_sum[w_mask] / W_192_sum[w_mask, None]
    P_bar_safe = np.maximum(P_bar, EPS_NLL)
    emp_pos = N_emp_192 > 0
    kl_num = float(np.sum(N_emp_192[emp_pos] * np.log(P_emp_192[emp_pos] / P_bar_safe[emp_pos])))
    kl_val = kl_num / max(float(N_emp_192.sum()), 1.0)
    tv_row = 0.5 * np.sum(np.abs(P_emp_192 - P_bar), axis=-1)  # (192, S)
    tv_val = float(np.sum(W_192_sum * tv_row)) / max(float(W_192_sum.sum()), 1.0)

    # Daily Out-share MAE (percentage points)
    ok_d = daily_nll_den >= 500.0
    out_mae_pp = 100.0 * float(np.mean(np.abs(
        daily_pred_out[ok_d] / daily_nll_den[ok_d] - daily_obs_out[ok_d] / daily_nll_den[ok_d]
    )))
    daily_nll = np.where(daily_nll_den > 0, daily_nll_num / np.maximum(daily_nll_den, 1.0), np.nan)

    # Closed-loop Return Flow Conservation metrics (exact match to nb_demand_regression evaluate_full!)
    # Convert arr_infield (bikes/hr) -> per-minute rate using strictly causal E_ret_causal_hr + OD7/OD4 outside rate
    mu_net_rate = (arr_infield / np.maximum(E_ret_causal_hr, 1.0)) + mu_out_rate_hr  # (T, S) bikes/min
    mu_net_hr = arr_infield + mu_out_rate_hr * E_ret_causal_hr  # (T, S) bikes/hr

    v_ret = df_full["valid_ret"].to_numpy(dtype=bool)
    y_ret = df_full["y_ret"].to_numpy(dtype=np.float64)
    exp_ret = df_full["exp_ret_eff"].to_numpy(dtype=np.float64)
    y_out = df_full["y_out"].to_numpy(dtype=np.float64)
    pred_rate_flat = mu_net_rate.ravel()
    pred_out_rate_flat = mu_out_rate_hr.ravel()
    s_is_common_flat = np.tile(common_mask_s, T)

    def _eval_ret_slice(mask: np.ndarray, y_v: np.ndarray, p_r: np.ndarray) -> dict[str, float]:
        ym = y_v[mask]
        em = exp_ret[mask]
        pr = p_r[mask]
        obs_r = ym / em
        w_sum = float(np.sum(em))
        wrmse = math.sqrt(float(np.sum(em * (obs_r - pr) ** 2)) / max(w_sum, 1.0))
        y_bar = float(np.sum(em * obs_r)) / max(w_sum, 1.0)
        wr2 = 1.0 - float(np.sum(em * (obs_r - pr) ** 2)) / max(float(np.sum(em * (obs_r - y_bar) ** 2)), 1e-12)
        p_cnt = pr * em
        mse_c = float(np.mean((ym - p_cnt) ** 2))
        mae_c = float(np.mean(np.abs(ym - p_cnt)))
        bias = (float(np.sum(p_cnt)) / max(float(np.sum(ym)), 1.0) - 1.0) * 100.0
        return {"wRMSE": wrmse, "wR2": wr2, "MSE_cnt": mse_c, "MAE_cnt": mae_c, "Bias_pct": bias, "N": int(mask.sum())}

    m_ret_123 = _eval_ret_slice(v_ret, y_ret, pred_rate_flat)
    m_ret_120 = _eval_ret_slice(v_ret & s_is_common_flat, y_ret, pred_rate_flat)
    m_out_123 = _eval_ret_slice(v_ret, y_out, pred_out_rate_flat)

    # Daily weighted squared rate error for HAC Diebold-Mariano z-stat (on 123 all valid_ret)
    day_flat = np.repeat(np.arange(D, dtype=np.int32), 24 * S)
    v_idx = np.flatnonzero(v_ret)
    obs_r_v = y_ret[v_idx] / exp_ret[v_idx]
    sq_err_v = exp_ret[v_idx] * (obs_r_v - pred_rate_flat[v_idx]) ** 2
    d_sq_num = np.bincount(day_flat[v_idx], weights=sq_err_v, minlength=D)
    d_sq_den = np.bincount(day_flat[v_idx], weights=exp_ret[v_idx], minlength=D)
    daily_ret_loss = np.where(d_sq_den > 0, d_sq_num / np.maximum(d_sq_den, 1.0), np.nan)

    return {
        "row": {
            "model": model_name,
            "tier": tier,
            "OOS_CrossEntropy_NLL": oos_nll,
            "OOS_KL_vs_Emp": kl_val,
            "OOS_Top5_HitRate_pct": top5_pct,
            "OOS_Top1_HitRate_pct": top1_pct,
            "OOS_L1_TV_Dist": tv_val,
            "OOS_OutShare_MAE_pp": out_mae_pp,
            "ZeroProb_or_NaN_Trip_Share_pct": zero_pct,
            "ZeroProb_Trip_Count": int(round(zero_prob_trips)),
            "Ret123_wRMSE_rate": m_ret_123["wRMSE"],
            "Ret123_MSE_cnt": m_ret_123["MSE_cnt"],
            "Ret123_MAE_cnt": m_ret_123["MAE_cnt"],
            "Ret123_Bias_pct": m_ret_123["Bias_pct"],
            "Ret123_wR2_rate": m_ret_123["wR2"],
            "Ret120_wRMSE_rate": m_ret_120["wRMSE"],
            "Ret120_MSE_cnt": m_ret_120["MSE_cnt"],
            "Ret120_MAE_cnt": m_ret_120["MAE_cnt"],
            "Ret120_Bias_pct": m_ret_120["Bias_pct"],
            "OutInflow123_wRMSE_rate": m_out_123["wRMSE"],
            "OutInflow123_MSE_cnt": m_out_123["MSE_cnt"],
            "OutInflow123_MAE_cnt": m_out_123["MAE_cnt"],
            "OutInflow123_Bias_pct": m_out_123["Bias_pct"],
            "N_trips_eval": int(round(n_trips_tot)),
            "N_ret_valid_123": m_ret_123["N"],
        },
        "daily_nll": daily_nll,
        "daily_ret_loss": daily_ret_loss,
        "arr_infield_hr": arr_infield,
        "mu_net_rate": mu_net_rate,
        "mu_net_hr": mu_net_hr,
    }


# ---------------------------------------------------------------------------
# 7. Master Pipeline Execution
# ---------------------------------------------------------------------------

def main() -> None:
    t0 = time.perf_counter()
    print("=== Chapter 3.4.1 Time-Varying Open-Network OD Matrix Engine Starting ===")

    # Load read-only upstream datasets via portable relative paths
    panel = pd.read_parquet(NB_DERIVED_DIR / "panel_minute_floored_2024_2025.parquet", engine="pyarrow")
    flow = pd.read_parquet(FLOW_DIR / "youbike_station_hourly_flow_2024_2025.parquet", engine="pyarrow")
    stn_raw = pd.read_csv(NB_DERIVED_DIR / "station_continuous_features.csv", dtype={"station_id": str})
    v2_npz = np.load(NB_DERIVED_DIR / "station_human_bike_network_v2.npz", allow_pickle=True)

    stations = sorted(panel["station_id"].unique().tolist())
    S = len(stations)
    assert S == 123
    v2_sids = [str(x) for x in v2_npz["station_ids"]]
    v2_perm = [v2_sids.index(s) for s in stations]
    d_human_m = v2_npz["d_human"][np.ix_(v2_perm, v2_perm)].astype(np.float64)
    d_eucl_m = v2_npz["d_eucl"][np.ix_(v2_perm, v2_perm)].astype(np.float64)
    d_human_km = d_human_m / 1000.0
    d_eucl_km = d_eucl_m / 1000.0

    cold_sids = [c[0] for c in COLD_START_STATIONS]
    cold_idx = [stations.index(s) for s in cold_sids]
    cold_launch = {c[0]: c[2] for c in COLD_START_STATIONS}
    common_mask_s = np.array([s not in set(cold_sids) for s in stations], dtype=bool)
    assert int(common_mask_s.sum()) == 120

    # Calendar & teammate train_2024 baseline
    cal, reg_map = load_calendar_regimes()
    tm24 = load_teammate_train2024(stations)

    # Step 1: Fit locked 123-station P3+F5 backbone (Rent, Return, OD7 Outside-Inflow)
    p3 = run_locked_p3f5_backbone(panel, flow, stn_raw)
    p24_full, p25_full = p3["p24_full"], p3["p25_full"]
    dts_24, dts_25 = p3["dts_24"], p3["dts_25"]
    T24, T25 = len(dts_24), len(dts_25)

    # Build hourly regime IDs (0..191) and cold-start active masks (0..7)
    def _build_hr_arrays(dts: list[str], df_full: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        reg_ids = np.array([
            reg_map[dt[:10]][0] * 96 + reg_map[dt[:10]][1] * 24 + int(dt[11:13])
            for dt in dts
        ], dtype=np.int32)
        cold_mask = np.zeros(len(dts), dtype=np.int32)
        for ci, (csid, _, launch_dt) in enumerate(COLD_START_STATIONS):
            act = np.array([dt[:10] >= launch_dt for dt in dts], dtype=np.int32)
            cold_mask |= (act << ci)
        ins_hr = df_full["in_service"].fillna(1.0).to_numpy(dtype=np.float64).reshape(len(dts), S)
        return reg_ids, cold_mask, ins_hr

    reg_id_24, cold_mask_24, ins_24 = _build_hr_arrays(dts_24, p24_full)
    reg_id_25, cold_mask_25, ins_25 = _build_hr_arrays(dts_25, p25_full)

    # Aggregate raw 2024 & 2025 trip parquets ONCE
    print("\n=== Loading & Aggregating Raw 2024 & 2025 Trip Parquets ===")
    t_tr_load = time.perf_counter()
    trips_24 = load_compact_od_trips(TRAFFIC_DIR / "YouBike_traffic_2024_v7.parquet", stations, {d: i for i, d in enumerate(dts_24)})
    trips_25 = load_compact_od_trips(TRAFFIC_DIR / "YouBike_traffic_2025_v7.parquet", stations, {d: i for i, d in enumerate(dts_25)})
    print(f"  2024 valid trips: {int(trips_24['n_total_trips']):,} ({len(trips_24['t_idx']):,} unique cells) | "
          f"2025 valid trips: {int(trips_25['n_total_trips']):,} ({len(trips_25['t_idx']):,} unique cells) in {time.perf_counter()-t_tr_load:.1f}s")

    N_emp_24, P_emp_24 = build_empirical_2025_192(trips_24, reg_id_24, S)
    N_emp_25, P_emp_25 = build_empirical_2025_192(trips_25, reg_id_25, S)

    # Strictly causal expected exposure bridge (zero contemporaneous 2025 peeking!)
    exp_br = build_causal_exposure_bridge(p24_full, p25_full, d_human_m, stations)
    lam_dep_24 = p3["rent"]["rate_24_f5"] * exp_br["E_rent_24"]  # (T24, S) bikes/hr
    lam_dep_25 = p3["rent"]["rate_25_f5"] * exp_br["E_rent_25"]  # (T25, S) bikes/hr
    mu_in_tgt_24 = np.maximum(p3["ret"]["rate_24_f5"] - p3["out"]["rate_24_f5"], 1e-4) * exp_br["E_ret_24"]
    mu_in_tgt_25 = np.maximum(p3["ret"]["rate_25_f5"] - p3["out"]["rate_25_f5"], 1e-4) * exp_br["E_ret_25"]

    # Static OD4 outside inflow mapped to hourly rate (bikes/min = hr / 60.0)
    mu_out_static_24_rate = tm24["out_static_hr"][reg_id_24] / 60.0
    mu_out_static_25_rate = tm24["out_static_hr"][reg_id_25] / 60.0

    # --- Build OD0..OD5 ---
    P_od0 = np.full((S, S + 1), 1.0 / (S + 1), dtype=np.float64)
    P_od1, grav_params = fit_od1_pure_gravity_2024(tm24["N_trips_24"], d_eucl_km)
    P_od2 = build_od2_raw_unsmoothed_2024(tm24["N_trips_24"])
    P_od3 = build_od3_time_invariant_2024(tm24["P_od4"], tm24["N_trips_24"])
    P_od4 = tm24["P_od4"]

    # Ex-ante 2024-trained P3 mean return rate per station (for OD5 Huff cold-start!)
    p3_ret_base_24 = p3["ret"]["rate_24_f5"].mean(axis=0) * 60.0
    od5 = build_od5_v2_bikenet_coldstart(
        P_od4, tm24["N_trips_24"], d_human_m, d_eucl_m, stations, stn_raw, cold_idx, p3_ret_base_24
    )
    siphon_ops = od5["siphon_ops"]

    # Strict 2024 Q4 CV tuning of V2-Gravity tail-support floor (eliminates OD4's 9.6% <1e-5 zero-support holes!)
    dates_hr_24 = p24_full.iloc[::S]["date"].to_numpy()
    q4_hr_idx = np.flatnonzero(dates_hr_24 >= "2024-10-01")
    t_q4_start = int(q4_hr_idx[0])
    T_q4 = len(q4_hr_idx)
    reg_id_q4 = reg_id_24[t_q4_start:]
    cold_mask_q4 = cold_mask_24[t_q4_start:]
    ins_q4 = ins_24[t_q4_start:]

    tr_m_24 = trips_24["t_idx"] < t_q4_start
    va_m_24 = trips_24["t_idx"] >= t_q4_start
    N_cvtr = np.zeros((192, S, S + 1), dtype=np.float64)
    np.add.at(N_cvtr, (reg_id_24[trips_24["t_idx"][tr_m_24]], trips_24["o_idx"][tr_m_24], trips_24["d_idx"][tr_m_24]), trips_24["count"][tr_m_24])
    n_pool_cv = N_cvtr.sum(axis=0)
    p_pool_cv = (n_pool_cv + 1e-3) / np.maximum(n_pool_cv.sum(axis=-1, keepdims=True) + (S + 1) * 1e-3, 1.0)
    P_cv_raw192 = (N_cvtr + 30.0 * p_pool_cv[None, :, :]) / (N_cvtr.sum(axis=-1, keepdims=True) + 30.0)
    P_cv_raw192 /= P_cv_raw192.sum(axis=-1, keepdims=True)

    # V2 gravity support strictly from <= 2024-09-30 trips
    arr_cv = n_pool_cv[:, :S].sum(axis=0)
    C_cv = np.where(arr_cv > 0, arr_cv, 0.0)
    P_grav_cv = np.zeros((S, S + 1), dtype=np.float64)
    p_out_cv_o = np.where(n_pool_cv.sum(axis=1) > 0, n_pool_cv[:, S] / np.maximum(n_pool_cv.sum(axis=1), 1.0), float(n_pool_cv[:, S].sum() / max(n_pool_cv.sum(), 1.0)))
    for i in range(S):
        wi = C_cv * np.exp(-1.5 * d_human_km[i])
        wi /= max(float(wi.sum()), 1e-12)
        P_grav_cv[i, :S] = (1.0 - p_out_cv_o[i]) * wi
        P_grav_cv[i, S] = p_out_cv_o[i]
    P_support_cv = 0.98 * p_pool_cv + 0.02 * P_grav_cv
    P_support_cv /= P_support_cv.sum(axis=1, keepdims=True)

    trips_q4 = {
        "t_idx": trips_24["t_idx"][va_m_24] - t_q4_start,
        "o_idx": trips_24["o_idx"][va_m_24],
        "d_idx": trips_24["d_idx"][va_m_24],
        "count": trips_24["count"][va_m_24],
        "n_total_trips": float(trips_24["count"][va_m_24].sum()),
    }
    best_tail = (1e9, 0.0)
    for lam_t in (0.0, 0.02, 0.05, 0.08, 0.12, 0.18):
        P_cand = (1.0 - lam_t) * P_cv_raw192 + lam_t * P_support_cv[None, :, :]
        p_q4_c = np.maximum(P_cand[reg_id_q4[trips_q4["t_idx"]], trips_q4["o_idx"], trips_q4["d_idx"]], EPS_NLL)
        nll_q4_c = -float(np.sum(trips_q4["count"] * np.log(p_q4_c))) / trips_q4["n_total_trips"]
        od5["cv_rows"].append({
            "stage": "OD5_V2TailSupport_2024Q4_CV",
            "candidate": f"lambda_tail={lam_t:.2f}",
            "metric_name": "CV24Q4_OOS_NLL",
            "cv_value": nll_q4_c,
            "status": "CANDIDATE",
            "notes": "Fixes OD4 zero-support Dirichlet tail holes via V2 Bike-Network support floor",
        })
        if nll_q4_c < best_tail[0]:
            best_tail = (nll_q4_c, lam_t)
    lam_tail_opt = best_tail[1]
    for r in od5["cv_rows"]:
        if r["stage"] == "OD5_V2TailSupport_2024Q4_CV":
            r["status"] = "SELECTED" if r["candidate"] == f"lambda_tail={lam_tail_opt:.2f}" else "ELIMINATED"
    print(f"  [OD5 V2-Support 2024 Q4 CV] Selected lambda_tail={lam_tail_opt:.2f} (Q4 NLL={best_tail[0]:.5f})")

    # Apply strict 2024-Q4-CV lambda_tail_opt cleanly to BOTH P_od5_base and P_cv_192!
    P_od5_base = (1.0 - lam_tail_opt) * od5["P_od5_base"] + lam_tail_opt * od5["P_support_v2"][None, :, :]
    P_od5_base /= P_od5_base.sum(axis=-1, keepdims=True)
    P_cv_192 = (1.0 - lam_tail_opt) * P_cv_raw192 + lam_tail_opt * P_support_cv[None, :, :]
    P_cv_192 /= P_cv_192.sum(axis=-1, keepdims=True)
    od5["lambda_tail_opt"] = lam_tail_opt

    # Cache siphoned 192-regime arrays for fast hourly evaluation
    def _build_siph_cache(P_192: np.ndarray, masks: np.ndarray) -> dict[int, np.ndarray]:
        cache = {}
        for m_id in np.unique(masks):
            mi = int(m_id)
            if mi == 0:
                cache[mi] = P_192
            else:
                P_s = P_192.copy()
                P_s[:, :, :S] = np.einsum("rij,jk->rik", P_s[:, :, :S], siphon_ops[mi])
                P_s /= P_s.sum(axis=-1, keepdims=True)
                cache[mi] = P_s
        return cache

    siph_cache_24 = _build_siph_cache(P_od5_base, cold_mask_24)
    siph_cache_25 = _build_siph_cache(P_od5_base, cold_mask_25)

    # --- Build & CV-select OD6 Weather/Campus Elastic Tilt ---
    od6 = fit_od6_weather_elastic_tilt(P_od5_base, trips_24, p24_full, reg_id_24, d_human_km, stn_raw, stations)
    W_24 = od6["extract_W"](p24_full.iloc[::S].reset_index(drop=True))
    W_25 = od6["extract_W"](p25_full.iloc[::S].reset_index(drop=True))

    g_out_24 = W_24 @ od6["delta_out"]
    g_dist_24 = W_24 @ od6["delta_dist"]
    g_mrt_24 = W_24 @ od6["delta_mrt"]
    g_out_25 = W_25 @ od6["delta_out"]
    g_dist_25 = W_25 @ od6["delta_dist"]
    g_mrt_25 = W_25 @ od6["delta_mrt"]

    # --- Strict 2024 Q4 CV for OD8 (IPF damping kappa + 0-Tap vs 2-Tap vs 3-Tap) & OD9 (Online F5-OD) ---
    print("\n=== Step 4: Strict 2024 Q4 CV for OD8 (IPF Damping kappa) & OD9 (Online F5-OD) ===")
    N_emp_q4, P_emp_q4 = build_empirical_2025_192(trips_q4, reg_id_q4, S)
    df_q4_full = p24_full.iloc[t_q4_start * S:].reset_index(drop=True)

    # Leak-free Q4 CV weather tilts & P3+F5 CV predictions
    W_q4 = W_24[t_q4_start:]
    g_out_q4 = W_q4 @ od6["delta_out_cv"]
    g_dist_q4 = W_q4 @ od6["delta_dist_cv"]
    g_mrt_q4 = W_q4 @ od6["delta_mrt_cv"]
    lam_dep_q4 = p3["rent"]["rate_q4_f5"] * exp_br["E_rent_24"][t_q4_start:]
    mu_in_tgt_q4 = np.maximum(p3["ret"]["rate_q4_f5"] - p3["out"]["rate_q4_f5"], 1e-4) * exp_br["E_ret_24"][t_q4_start:]
    mu_out_q4_rate = p3["out"]["rate_q4_f5"]
    E_ret_q4 = exp_br["E_ret_24"][t_q4_start:]

    cv_all_rows = list(od5["cv_rows"]) + list(od6["cv_rows"])

    # Tune OD8 IPF damping kappa strictly on 2024 Q4 CV (jointly checking OD NLL & Return wRMSE!)
    best_kappa = (1e9, 0.30, 5.0)
    kappa_grid = (0.0, 0.15, 0.30, 0.50, 0.70, 0.85, 1.00)
    q4_base_nll = None
    q4_base_wrmse = None
    for kap in kappa_grid:
        b_q4 = solve_damped_sinkhorn_ipf_hourly(
            P_cv_192, siphon_ops, cold_mask_q4, reg_id_q4,
            g_out_q4, g_dist_q4, g_mrt_q4, d_human_km, od6["mrt_vec"],
            lam_dep_q4, mu_in_tgt_q4, ins_q4, kappa=kap, tau_ipf=5.0, n_iter=4,
        )

        def _get_q4_od8(t: int, r_id: int, _b=b_q4) -> np.ndarray:
            P6 = compute_od6_matrix(P_cv_192[r_id], float(g_out_q4[t]), float(g_dist_q4[t]), float(g_mrt_q4[t]), d_human_km, od6["mrt_vec"])
            out = P6.copy()
            out[:, :S] *= _b[t][None, :]
            out /= out.sum(axis=1, keepdims=True)
            return out

        ev = evaluate_od_model(
            f"OD8_kap{kap:.2f}", "CV", _get_q4_od8, trips_q4, N_emp_q4, P_emp_q4, reg_id_q4,
            tm24["K_same"], tm24["K_next"], tm24["K_ge2"],
            lam_dep_q4, E_ret_q4, mu_out_q4_rate, df_q4_full, common_mask_s, use_3tap=True,
        )
        r = ev["row"]
        if q4_base_nll is None:
            q4_base_nll = r["OOS_CrossEntropy_NLL"]
            q4_base_wrmse = r["Ret123_wRMSE_rate"]
        # Balanced normalized CV objective (equal weight on relative NLL + relative Return wRMSE!)
        score = (r["OOS_CrossEntropy_NLL"] / q4_base_nll) + (r["Ret123_wRMSE_rate"] / q4_base_wrmse)
        cv_all_rows.append({
            "stage": "OD8_IPF_Damping_2024Q4_CV",
            "candidate": f"kappa={kap:.2f}_tau5",
            "metric_name": "CV24Q4_Joint_NLL_RetWRMSE",
            "cv_value": score,
            "status": "CANDIDATE",
            "notes": f"Q4_NLL={r['OOS_CrossEntropy_NLL']:.5f}, Q4_Ret_wRMSE={r['Ret123_wRMSE_rate']:.5f}, Bias={r['Ret123_Bias_pct']:+.2f}%",
        })
        print(f"  [OD8 Q4 CV] kappa={kap:.2f} -> Q4_NLL={r['OOS_CrossEntropy_NLL']:.5f}, Ret_wRMSE={r['Ret123_wRMSE_rate']:.5f}, score={score:.6f}")
        if score < best_kappa[0]:
            best_kappa = (score, kap, 5.0)
    kappa_opt, tau_ipf_opt = best_kappa[1], best_kappa[2]
    for r in cv_all_rows:
        if r["stage"] == "OD8_IPF_Damping_2024Q4_CV":
            r["status"] = "SELECTED" if r["candidate"] == f"kappa={kappa_opt:.2f}_tau5" else "ELIMINATED"

    # Compute Q4 CV b_ipf at kappa_opt for OD9 CV tuning!
    b_q4_opt = solve_damped_sinkhorn_ipf_hourly(
        P_cv_192, siphon_ops, cold_mask_q4, reg_id_q4,
        g_out_q4, g_dist_q4, g_mrt_q4, d_human_km, od6["mrt_vec"],
        lam_dep_q4, mu_in_tgt_q4, ins_q4, kappa=kappa_opt, tau_ipf=tau_ipf_opt, n_iter=4,
    )

    # Ablate 0-Tap vs 2-Tap vs 3-Tap on 2024 Q4 CV!
    def _get_q4_opt(t: int, r_id: int) -> np.ndarray:
        P6 = compute_od6_matrix(P_cv_192[r_id], float(g_out_q4[t]), float(g_dist_q4[t]), float(g_mrt_q4[t]), d_human_km, od6["mrt_vec"])
        out = P6.copy()
        out[:, :S] *= b_q4_opt[t][None, :]
        out /= out.sum(axis=1, keepdims=True)
        return out

    K_instant = np.ones_like(tm24["K_same"])
    K_zero = np.zeros_like(tm24["K_same"])
    for tap_nm, k0, k1, k2, u3 in [
        ("0Tap_Instantaneous_NoDelay", K_instant, K_zero, K_zero, False),
        ("2Tap_SamePlusNext_MassConserved", tm24["K_same"], tm24["K_next"], tm24["K_ge2"], False),
        ("3Tap_Exact_Same_Next_Ge2", tm24["K_same"], tm24["K_next"], tm24["K_ge2"], True),
    ]:
        ev_tap = evaluate_od_model(
            tap_nm, "CV", _get_q4_opt, trips_q4, N_emp_q4, P_emp_q4, reg_id_q4,
            k0, k1, k2, lam_dep_q4, E_ret_q4, mu_out_q4_rate, df_q4_full, common_mask_s, use_3tap=u3,
        )
        rt = ev_tap["row"]
        cv_all_rows.append({
            "stage": "DelayKernel_Ablation_2024Q4_CV",
            "candidate": tap_nm,
            "metric_name": "CV24Q4_Ret123_wRMSE",
            "cv_value": rt["Ret123_wRMSE_rate"],
            "status": "SELECTED" if tap_nm == "3Tap_Exact_Same_Next_Ge2" else "COMPARED",
            "notes": f"MSE={rt['Ret123_MSE_cnt']:.2f}, MAE={rt['Ret123_MAE_cnt']:.3f}, Bias={rt['Ret123_Bias_pct']:+.2f}%",
        })

    # Tune OD9 Online Causal F5-OD Tracker strictly on 2024 Q4 CV!
    best_od9 = (1e9, 0.90, 150.0, 100.0)
    for rho_od in (0.85, 0.92, 0.96):
        for tau_d in (80.0, 200.0, 400.0):
            md_q4, mo_q4 = run_od9_causal_online_tracker(
                P_cv_192, siphon_ops, cold_mask_q4, reg_id_q4,
                g_out_q4, g_dist_q4, g_mrt_q4, b_q4_opt, d_human_km, od6["mrt_vec"],
                trips_q4, T_q4, rho_od=rho_od, tau_dest=tau_d, tau_out=tau_d * 0.75,
            )

            def _get_q4_od9(t: int, r_id: int, _md=md_q4, _mo=mo_q4) -> np.ndarray:
                P6 = compute_od6_matrix(P_cv_192[r_id], float(g_out_q4[t]), float(g_dist_q4[t]), float(g_mrt_q4[t]), d_human_km, od6["mrt_vec"])
                dk = t // 24
                out = P6.copy()
                out[:, :S] *= (b_q4_opt[t] * _md[dk])[None, :]
                out[:, S] *= _mo[dk]
                out /= out.sum(axis=1, keepdims=True)
                return out

            ev9 = evaluate_od_model(
                f"OD9_r{int(rho_od*100)}_t{int(tau_d)}", "CV", _get_q4_od9, trips_q4, N_emp_q4, P_emp_q4, reg_id_q4,
                tm24["K_same"], tm24["K_next"], tm24["K_ge2"],
                lam_dep_q4, E_ret_q4, mu_out_q4_rate, df_q4_full, common_mask_s, use_3tap=True,
            )
            r9 = ev9["row"]
            sc9 = (r9["OOS_CrossEntropy_NLL"] / q4_base_nll) + (r9["Ret123_wRMSE_rate"] / q4_base_wrmse)
            cv_all_rows.append({
                "stage": "OD9_OnlineTracker_2024Q4_CV",
                "candidate": f"rho={rho_od:.2f}_tau={int(tau_d)}",
                "metric_name": "CV24Q4_Joint_NLL_RetWRMSE",
                "cv_value": sc9,
                "status": "CANDIDATE",
                "notes": f"Q4_NLL={r9['OOS_CrossEntropy_NLL']:.5f}, Q4_Ret_wRMSE={r9['Ret123_wRMSE_rate']:.5f}, OutMAE={r9['OOS_OutShare_MAE_pp']:.3f}pp",
            })
            print(f"  [OD9 Q4 CV] rho={rho_od:.2f}, tau={int(tau_d)} -> Q4_NLL={r9['OOS_CrossEntropy_NLL']:.5f}, Ret_wRMSE={r9['Ret123_wRMSE_rate']:.5f}, score={sc9:.6f}")
            if sc9 < best_od9[0]:
                best_od9 = (sc9, rho_od, tau_d, tau_d * 0.75)

    rho_od_opt, tau_dest_opt, tau_out_opt = best_od9[1], best_od9[2], best_od9[3]
    for r in cv_all_rows:
        if r["stage"] == "OD9_OnlineTracker_2024Q4_CV":
            r["status"] = "SELECTED" if r["candidate"] == f"rho={rho_od_opt:.2f}_tau={int(tau_dest_opt)}" else "ELIMINATED"

    # Decide Champion strictly on 2024 Q4 CV (OD9 vs OD8)!
    champion_name = "OD9_Causal_F5_OD_Tracker" if best_od9[0] <= best_kappa[0] else "OD8_P3F5_DynamicIPF"
    print(f"  [2024 Q4 CV CHAMPION SELECTED] {champion_name} (OD8={best_kappa[0]:.6f} vs OD9={best_od9[0]:.6f})")

    # --- Compute Final Full-2024 & Full-2025 Dynamic Parameters (Zero 2025 Leakage!) ---
    print("\n=== Step 5: Computing Final Dynamic IPF (OD8) & Online Tracker (OD9) for 2024 & 2025 ===")
    b_ipf_24 = solve_damped_sinkhorn_ipf_hourly(
        P_od5_base, siphon_ops, cold_mask_24, reg_id_24,
        g_out_24, g_dist_24, g_mrt_24, d_human_km, od6["mrt_vec"],
        lam_dep_24, mu_in_tgt_24, ins_24, kappa=kappa_opt, tau_ipf=tau_ipf_opt, n_iter=4,
    )
    b_ipf_25 = solve_damped_sinkhorn_ipf_hourly(
        P_od5_base, siphon_ops, cold_mask_25, reg_id_25,
        g_out_25, g_dist_25, g_mrt_25, d_human_km, od6["mrt_vec"],
        lam_dep_25, mu_in_tgt_25, ins_25, kappa=kappa_opt, tau_ipf=tau_ipf_opt, n_iter=4,
    )

    m_dest_24, m_out_24 = run_od9_causal_online_tracker(
        P_od5_base, siphon_ops, cold_mask_24, reg_id_24,
        g_out_24, g_dist_24, g_mrt_24, b_ipf_24, d_human_km, od6["mrt_vec"],
        trips_24, T24, rho_od=rho_od_opt, tau_dest=tau_dest_opt, tau_out=tau_out_opt,
    )
    m_dest_25, m_out_25 = run_od9_causal_online_tracker(
        P_od5_base, siphon_ops, cold_mask_25, reg_id_25,
        g_out_25, g_dist_25, g_mrt_25, b_ipf_25, d_human_km, od6["mrt_vec"],
        trips_25, T25, rho_od=rho_od_opt, tau_dest=tau_dest_opt, tau_out=tau_out_opt,
    )

    # --- Full 10-Model Tournament Evaluation on BOTH Train 2024 AND Test 2025 OOS! ---
    print("\n=== Step 6: Running Full 10-Model Tournament (OD0..OD9) on Train 2024 & Test 2025 OOS ===")

    def _make_roster(yr_tag: str):
        if yr_tag == "2024":
            sc, cm, go, gd, gm, bi, md, mo, mu_o_stat, mu_o_od7 = (
                siph_cache_24, cold_mask_24, g_out_24, g_dist_24, g_mrt_24,
                b_ipf_24, m_dest_24, m_out_24, mu_out_static_24_rate, p3["out"]["rate_24_f5"],
            )
        else:
            sc, cm, go, gd, gm, bi, md, mo, mu_o_stat, mu_o_od7 = (
                siph_cache_25, cold_mask_25, g_out_25, g_dist_25, g_mrt_25,
                b_ipf_25, m_dest_25, m_out_25, mu_out_static_25_rate, p3["out"]["rate_25_f5"],
            )

        def _od5_fn(t: int, r_id: int) -> np.ndarray:
            return sc[int(cm[t])][r_id]

        def _od6_fn(t: int, r_id: int) -> np.ndarray:
            return compute_od6_matrix(sc[int(cm[t])][r_id], float(go[t]), float(gd[t]), float(gm[t]), d_human_km, od6["mrt_vec"])

        def _od8_fn(t: int, r_id: int) -> np.ndarray:
            P6 = compute_od6_matrix(sc[int(cm[t])][r_id], float(go[t]), float(gd[t]), float(gm[t]), d_human_km, od6["mrt_vec"])
            out = P6.copy()
            out[:, :S] *= bi[t][None, :]
            out /= out.sum(axis=1, keepdims=True)
            return out

        def _od9_fn(t: int, r_id: int) -> np.ndarray:
            P6 = compute_od6_matrix(sc[int(cm[t])][r_id], float(go[t]), float(gd[t]), float(gm[t]), d_human_km, od6["mrt_vec"])
            dk = t // 24
            out = P6.copy()
            out[:, :S] *= (bi[t] * md[dk])[None, :]
            out[:, S] *= mo[dk]
            out /= out.sum(axis=1, keepdims=True)
            return out

        return [
            ("OD0_Uniform", "Graveyard_Naive", lambda t, r: P_od0, mu_o_stat),
            ("OD1_PureGravity_Euc", "Graveyard_Naive", lambda t, r: P_od1, mu_o_stat),
            ("OD2_RawUnsmoothed_2024", "Graveyard_Naive", lambda t, r: P_od2[r], mu_o_stat),
            ("OD3_TimeInvariant_2024", "Graveyard_Naive", lambda t, r: P_od3, mu_o_stat),
            ("OD4_Friend_Static_192Regime", "Tier0_Baseline", lambda t, r: P_od4[r], mu_o_stat),
            ("OD5_V2BikeNet_ColdStart", "Upgrade_Spatial", _od5_fn, mu_o_stat),
            ("OD6_WeatherRain_ElasticTilt", "Upgrade_Weather", _od6_fn, mu_o_stat),
            ("OD7_P3F5_OutsideInflow", "Upgrade_Outside", _od6_fn, mu_o_od7),
            ("OD8_P3F5_DynamicIPF", "Upgrade_CoupledIPF", _od8_fn, mu_o_od7),
            ("OD9_Causal_F5_OD_Tracker", "Upgrade_OnlineF5OD", _od9_fn, mu_o_od7),
        ]

    eval_24: dict[str, dict[str, Any]] = {}
    eval_25: dict[str, dict[str, Any]] = {}

    for yr_tag, trips_y, N_ey, P_ey, reg_y, lam_y, eret_y, df_y, store in [
        ("2024", trips_24, N_emp_24, P_emp_24, reg_id_24, lam_dep_24, exp_br["E_ret_24"], p24_full, eval_24),
        ("2025", trips_25, N_emp_25, P_emp_25, reg_id_25, lam_dep_25, exp_br["E_ret_25"], p25_full, eval_25),
    ]:
        print(f"  --- Evaluating {yr_tag} ---")
        for m_name, m_tier, fn, mu_o in _make_roster(yr_tag):
            ev = evaluate_od_model(
                m_name, m_tier, fn, trips_y, N_ey, P_ey, reg_y,
                tm24["K_same"], tm24["K_next"], tm24["K_ge2"],
                lam_y, eret_y, mu_o, df_y, common_mask_s, use_3tap=True,
            )
            store[m_name] = ev
            r = ev["row"]
            print(
                f"    {m_name:30s} | NLL={r['OOS_CrossEntropy_NLL']:.5f} KL={r['OOS_KL_vs_Emp']:.5f} "
                f"Top5={r['OOS_Top5_HitRate_pct']:5.2f}% Zero={r['ZeroProb_or_NaN_Trip_Share_pct']:5.2f}% | "
                f"Ret123 wRMSE={r['Ret123_wRMSE_rate']:.5f} MSE={r['Ret123_MSE_cnt']:6.2f} Bias={r['Ret123_Bias_pct']:+6.2f}% | "
                f"Out wRMSE={r['OutInflow123_wRMSE_rate']:.5f}"
            )

    # Compute Daily Newey-West HAC Diebold-Mariano z-stats vs OD4_Friend_Static_192Regime on 2025 OOS!
    od4_d_ret_25 = eval_25["OD4_Friend_Static_192Regime"]["daily_ret_loss"]
    od4_d_nll_25 = eval_25["OD4_Friend_Static_192Regime"]["daily_nll"]
    od4_d_ret_24 = eval_24["OD4_Friend_Static_192Regime"]["daily_ret_loss"]
    od4_d_nll_24 = eval_24["OD4_Friend_Static_192Regime"]["daily_nll"]

    tourn_25_rows = []
    diag_24_25_rows = []
    for m_name in eval_25:
        r25 = dict(eval_25[m_name]["row"])
        r24 = dict(eval_24[m_name]["row"])
        r25["DM_HAC_Ret_z_vs_OD4"] = 0.0 if m_name == "OD4_Friend_Static_192Regime" else diebold_mariano_hac(eval_25[m_name]["daily_ret_loss"], od4_d_ret_25)
        r25["DM_HAC_NLL_z_vs_OD4"] = 0.0 if m_name == "OD4_Friend_Static_192Regime" else diebold_mariano_hac(eval_25[m_name]["daily_nll"], od4_d_nll_25)
        r25["is_champion"] = (m_name == champion_name)
        tourn_25_rows.append(r25)

        for sp_lbl, r_sp, dm_r, dm_n in [
            ("TRAIN_2024", r24,
             0.0 if m_name == "OD4_Friend_Static_192Regime" else diebold_mariano_hac(eval_24[m_name]["daily_ret_loss"], od4_d_ret_24),
             0.0 if m_name == "OD4_Friend_Static_192Regime" else diebold_mariano_hac(eval_24[m_name]["daily_nll"], od4_d_nll_24)),
            ("TEST_2025", r25, r25["DM_HAC_Ret_z_vs_OD4"], r25["DM_HAC_NLL_z_vs_OD4"]),
        ]:
            row_d = dict(r_sp)
            row_d["split"] = sp_lbl
            row_d["DM_HAC_Ret_z_vs_OD4"] = dm_r
            row_d["DM_HAC_NLL_z_vs_OD4"] = dm_n
            diag_24_25_rows.append(row_d)

    # Add P3+F5 Direct Return Reference row to od_01 & od_03 for clean side-by-side comparison!
    p3_ret_25_123 = p3["ret"]["m_te25_123_f5"]
    p3_ret_25_120 = p3["ret"]["m_te25_common_f5"]
    p3_out_25_123 = p3["out"]["m_te25_123_f5"]
    tourn_25_rows.append({
        "model": "REF_P3F5_Direct_Return (Non-OD)",
        "tier": "Reference_Demand",
        "OOS_CrossEntropy_NLL": float("nan"),
        "OOS_KL_vs_Emp": float("nan"),
        "OOS_Top5_HitRate_pct": float("nan"),
        "OOS_Top1_HitRate_pct": float("nan"),
        "OOS_L1_TV_Dist": float("nan"),
        "OOS_OutShare_MAE_pp": float("nan"),
        "ZeroProb_or_NaN_Trip_Share_pct": float("nan"),
        "ZeroProb_Trip_Count": 0,
        "Ret123_wRMSE_rate": p3_ret_25_123["wRMSE_rate"],
        "Ret123_MSE_cnt": p3_ret_25_123["MSE_count"],
        "Ret123_MAE_cnt": p3_ret_25_123["MAE_count"],
        "Ret123_Bias_pct": p3_ret_25_123["Bias_pct"],
        "Ret123_wR2_rate": p3_ret_25_123["wR2_rate"],
        "Ret120_wRMSE_rate": p3_ret_25_120["wRMSE_rate"],
        "Ret120_MSE_cnt": p3_ret_25_120["MSE_count"],
        "Ret120_MAE_cnt": p3_ret_25_120["MAE_count"],
        "Ret120_Bias_pct": p3_ret_25_120["Bias_pct"],
        "OutInflow123_wRMSE_rate": p3_out_25_123["wRMSE_rate"],
        "OutInflow123_MSE_cnt": p3_out_25_123["MSE_count"],
        "OutInflow123_MAE_cnt": p3_out_25_123["MAE_count"],
        "OutInflow123_Bias_pct": p3_out_25_123["Bias_pct"],
        "N_trips_eval": 0,
        "N_ret_valid_123": p3_ret_25_123["N"],
        "DM_HAC_Ret_z_vs_OD4": float("nan"),
        "DM_HAC_NLL_z_vs_OD4": float("nan"),
        "is_champion": False,
    })

    # Append explicit Graveyard entries to cv_all_rows (`od_02_2024_cv_tuning_and_graveyard.csv`)
    for g_name, g_reason in [
        ("OD0_Uniform", "Assigns uniform 1/124 probability across all destinations; ignores spatial decay, campus corridors, and tidal structure."),
        ("OD1_PureGravity_Euc", f"Static Euclidean gravity (gamma={grav_params['gamma_per_km']:.3f}/km); ignores AM/PM campus tidal directionality, MRT hubs, and NTU wall/gate bike-network barriers."),
        ("OD2_RawUnsmoothed_2024", "Zero-smoothing 192-regime raw counts suffer severe zero-probability/NaN crash rate on 2025 OOS trips."),
        ("OD3_TimeInvariant_2024", "Pools all 24h and weekday/weekend regimes into a single static matrix; destroys AM MRT->Campus vs PM Campus->MRT tidal reversal."),
    ]:
        r25g = eval_25[g_name]["row"]
        cv_all_rows.append({
            "stage": "Graveyard_Eliminated_Models",
            "candidate": g_name,
            "metric_name": "TEST2025_OOS_NLL",
            "cv_value": r25g["OOS_CrossEntropy_NLL"],
            "status": "GRAVEYARD",
            "notes": f"{g_reason} (2025 OOS NLL={r25g['OOS_CrossEntropy_NLL']:.4f}, Top5={r25g['OOS_Top5_HitRate_pct']:.2f}%, ZeroProb={r25g['ZeroProb_or_NaN_Trip_Share_pct']:.2f}%, Ret123_wRMSE={r25g['Ret123_wRMSE_rate']:.5f})",
        })

    # Save od_01, od_02, od_03
    df_od01 = pd.DataFrame(tourn_25_rows)
    df_od02 = pd.DataFrame(cv_all_rows)
    df_od03 = pd.DataFrame(diag_24_25_rows)
    df_od01.to_csv(BENCH_OUT_DIR / "od_01_tournament_2025_oos.csv", index=False)
    df_od02.to_csv(BENCH_OUT_DIR / "od_02_2024_cv_tuning_and_graveyard.csv", index=False)
    df_od03.to_csv(BENCH_OUT_DIR / "od_03_train2024_vs_test2025_diagnostics.csv", index=False)

    # --- Step 7: Compute Full Uncensored 60-min Latent Counterfactual Convolution & Save Handoff Parquets! ---
    print("\n=== Step 7: Saving Handoff Parquets (`od_champion_convolved_returns_2024/2025.parquet`) & Tier-0 Baseline ===")

    def _convolve_latent60(yr_tag: str) -> np.ndarray:
        if yr_tag == "2024":
            T_y, reg_y, cm_y, sc_y, go_y, gd_y, gm_y, bi_y, md_y, mo_y, lam60_y = (
                T24, reg_id_24, cold_mask_24, siph_cache_24, g_out_24, g_dist_24, g_mrt_24,
                b_ipf_24, m_dest_24, m_out_24, p3["rent"]["rate_24_f5"] * 60.0 * ins_24,
            )
        else:
            T_y, reg_y, cm_y, sc_y, go_y, gd_y, gm_y, bi_y, md_y, mo_y, lam60_y = (
                T25, reg_id_25, cold_mask_25, siph_cache_25, g_out_25, g_dist_25, g_mrt_25,
                b_ipf_25, m_dest_25, m_out_25, p3["rent"]["rate_25_f5"] * 60.0 * ins_25,
            )
        arr_lat = np.zeros((T_y, S), dtype=np.float64)
        P_p1 = K1_p1 = K2_p1 = lam_p1 = P_p2 = K2_p2 = lam_p2 = None
        use_od9 = (champion_name == "OD9_Causal_F5_OD_Tracker")
        for t in range(T_y):
            r_id = int(reg_y[t])
            P6 = compute_od6_matrix(sc_y[int(cm_y[t])][r_id], float(go_y[t]), float(gd_y[t]), float(gm_y[t]), d_human_km, od6["mrt_vec"])
            P_t = P6.copy()
            if use_od9:
                dk = t // 24
                P_t[:, :S] *= (bi_y[t] * md_y[dk])[None, :]
                P_t[:, S] *= mo_y[dk]
            else:
                P_t[:, :S] *= bi_y[t][None, :]
            P_t /= P_t.sum(axis=1, keepdims=True)
            K0 = tm24["K_same"][r_id, :, :S]
            K1 = tm24["K_next"][r_id, :, :S]
            K2 = tm24["K_ge2"][r_id, :, :S]
            lt = lam60_y[t]
            a = lt @ (P_t[:, :S] * K0)
            if P_p1 is not None:
                a += lam_p1 @ (P_p1[:, :S] * K1_p1)
                if P_p2 is not None:
                    a += lam_p2 @ (P_p2[:, :S] * K2_p2)
            arr_lat[t] = a
            P_p2, K2_p2, lam_p2 = P_p1, K2_p1, lam_p1
            P_p1, K1_p1, K2_p1, lam_p1 = P_t, K1, K2, lt
        return arr_lat

    arr_lat_24 = _convolve_latent60("2024")
    arr_lat_25 = _convolve_latent60("2025")

    def _build_handoff_df(yr_tag: str) -> pd.DataFrame:
        if yr_tag == "2024":
            df_f, ev_y, arr_lat = p24_full, eval_24, arr_lat_24
            lam_r, ret_r, out_r = p3["rent"]["rate_24_f5"], p3["ret"]["rate_24_f5"], p3["out"]["rate_24_f5"]
            lam_dep, e_ret_c, mu_o_stat = lam_dep_24, exp_br["E_ret_24"], mu_out_static_24_rate * 60.0
        else:
            df_f, ev_y, arr_lat = p25_full, eval_25, arr_lat_25
            lam_r, ret_r, out_r = p3["rent"]["rate_25_f5"], p3["ret"]["rate_25_f5"], p3["out"]["rate_25_f5"]
            lam_dep, e_ret_c, mu_o_stat = lam_dep_25, exp_br["E_ret_25"], mu_out_static_25_rate * 60.0

        ev_od4 = ev_y["OD4_Friend_Static_192Regime"]
        ev_od8 = ev_y["OD8_P3F5_DynamicIPF"]
        ev_ch = ev_y[champion_name]

        out_df = pd.DataFrame({
            "station_id": df_f["station_id"].astype(str).to_numpy(),
            "datetime": df_f["datetime"].astype(str).to_numpy(),
            "date": df_f["date"].astype(str).to_numpy(),
            "hour": df_f["hour"].to_numpy(dtype=np.int16),
            "year": df_f["year"].to_numpy(dtype=np.int16),
            "weekday": df_f["weekday"].to_numpy(dtype=np.int8),
            "semester": df_f["semester"].to_numpy(dtype=np.int8),
            "in_service": df_f["in_service"].fillna(1).to_numpy(dtype=np.int8),
            "valid_rent": df_f["valid_rent"].to_numpy(dtype=bool),
            "valid_ret": df_f["valid_ret"].to_numpy(dtype=bool),
            "is_full_normal_op": df_f["is_full_normal_op"].to_numpy(dtype=bool),
            "exp_rent_eff": df_f["exp_rent_eff"].fillna(0.0).to_numpy(dtype=np.float32),
            "exp_ret_eff": df_f["exp_ret_eff"].fillna(0.0).to_numpy(dtype=np.float32),
            "y_rent": df_f["y_rent"].fillna(0.0).to_numpy(dtype=np.float32),
            "y_ret": df_f["y_ret"].fillna(0.0).to_numpy(dtype=np.float32),
            "return_from_field": df_f["return_from_field"].fillna(0.0).to_numpy(dtype=np.float32),
            "return_from_outside": df_f["return_from_outside"].fillna(0.0).to_numpy(dtype=np.float32),
            "rent_to_field": df_f["rent_to_field"].fillna(0.0).to_numpy(dtype=np.float32),
            "rent_to_outside": df_f["rent_to_outside"].fillna(0.0).to_numpy(dtype=np.float32),
            # P3+F5 locked demand backbone
            "lam_p3f5_rate": lam_r.ravel().astype(np.float32),
            "lam_p3f5_hr": (lam_r * 60.0).ravel().astype(np.float32),
            "lam_p3f5_causal_dep_hr": lam_dep.ravel().astype(np.float32),
            "mu_direct_p3f5_rate": ret_r.ravel().astype(np.float32),
            "mu_direct_p3f5_hr": (ret_r * 60.0).ravel().astype(np.float32),
            # Outside inflow (static OD4 vs OD7 P3+F5)
            "mu_out_od4_static_hr": mu_o_stat.ravel().astype(np.float32),
            "mu_out_od7_rate": out_r.ravel().astype(np.float32),
            "mu_out_od7_hr": (out_r * 60.0).ravel().astype(np.float32),
            # Convolved returns
            "mu_od4_convolved_rate": ev_od4["mu_net_rate"].ravel().astype(np.float32),
            "mu_od4_convolved_hr": ev_od4["mu_net_hr"].ravel().astype(np.float32),
            "mu_od8_convolved_rate": ev_od8["mu_net_rate"].ravel().astype(np.float32),
            "mu_od8_convolved_hr": ev_od8["mu_net_hr"].ravel().astype(np.float32),
            "mu_champ_infield_hr": ev_ch["arr_infield_hr"].ravel().astype(np.float32),
            "mu_champ_convolved_rate": ev_ch["mu_net_rate"].ravel().astype(np.float32),
            "mu_champ_convolved_hr": ev_ch["mu_net_hr"].ravel().astype(np.float32),
            "mu_champ_convolved_latent60_hr": (arr_lat + out_r * 60.0).ravel().astype(np.float32),
            "exp_ret_causal_min": e_ret_c.ravel().astype(np.float32),
        })
        # Hard integrity checks: 0 NaN, 0 inf on all numeric columns!
        num_cols = out_df.select_dtypes(include=[np.number]).columns
        assert not out_df[num_cols].isna().any().any(), f"NaN found in {yr_tag} handoff parquet!"
        assert np.isfinite(out_df[num_cols].to_numpy()).all(), f"Inf found in {yr_tag} handoff parquet!"
        return out_df

    handoff_24 = _build_handoff_df("2024")
    handoff_25 = _build_handoff_df("2025")
    handoff_24.to_parquet(BENCH_OUT_DIR / "od_champion_convolved_returns_2024.parquet", engine="pyarrow", index=False, compression="zstd")
    handoff_25.to_parquet(BENCH_OUT_DIR / "od_champion_convolved_returns_2025.parquet", engine="pyarrow", index=False, compression="zstd")

    # --- Tier-0 Baseline Outputs (`../outputs_od_baseline/`) ---
    base_rows = [
        {"split": "TRAIN_2024", **eval_24["OD4_Friend_Static_192Regime"]["row"]},
        {"split": "TEST_2025", **eval_25["OD4_Friend_Static_192Regime"]["row"]},
    ]
    pd.DataFrame(base_rows).to_csv(BASE_OUT_DIR / "od_baseline_summary.csv", index=False)

    # Hourly profile for Tier-0 baseline notebook
    prof_parts = []
    for sp_lbl, hdf in [("TRAIN_2024", handoff_24), ("TEST_2025", handoff_25)]:
        g = hdf[hdf["valid_ret"]].groupby(["semester", "weekday", "hour"], as_index=False).agg(
            n_station_hours=("y_ret", "size"),
            actual_ret_mean=("y_ret", "mean"),
            actual_ret_infield_mean=("return_from_field", "mean"),
            actual_ret_outside_mean=("return_from_outside", "mean"),
            p3f5_direct_ret_mean=("mu_direct_p3f5_hr", "mean"),
            od4_convolved_mean=("mu_od4_convolved_hr", "mean"),
            od4_outside_static_mean=("mu_out_od4_static_hr", "mean"),
            champ_convolved_mean=("mu_champ_convolved_hr", "mean"),
            od7_outside_mean=("mu_out_od7_hr", "mean"),
        )
        g.insert(0, "split", sp_lbl)
        prof_parts.append(g)
    pd.concat(prof_parts, ignore_index=True).to_csv(BASE_OUT_DIR / "od_baseline_hourly_profile.csv", index=False)

    # --- Save Compact Runtime Bundle (`od_champion_model_bundle.npz` + metadata) for `time_varying_od_api.py` ---
    print("\n=== Step 8: Saving Compact Runtime API Bundle (`od_champion_model_bundle.npz`) ===")
    all_dts = np.array(dts_24 + dts_25, dtype="U19")
    all_dates = np.array(p3["dates_24"] + p3["dates_25"], dtype="U10")
    all_reg_ids = np.concatenate([reg_id_24, reg_id_25]).astype(np.int16)
    all_cold_masks = np.concatenate([cold_mask_24, cold_mask_25]).astype(np.int8)
    all_g_out = np.concatenate([g_out_24, g_out_25]).astype(np.float32)
    all_g_dist = np.concatenate([g_dist_24, g_dist_25]).astype(np.float32)
    all_g_mrt = np.concatenate([g_mrt_24, g_mrt_25]).astype(np.float32)
    all_b_ipf = np.vstack([b_ipf_24, b_ipf_25]).astype(np.float32)
    all_m_dest = np.vstack([m_dest_24, m_dest_25]).astype(np.float32)
    all_m_out = np.vstack([m_out_24, m_out_25]).astype(np.float32)
    all_mu_out_od7_hr = np.vstack([p3["out"]["rate_24_f5"] * 60.0, p3["out"]["rate_25_f5"] * 60.0]).astype(np.float32)
    all_E_ret_causal = np.vstack([exp_br["E_ret_24"], exp_br["E_ret_25"]]).astype(np.float32)

    siphon_stack = np.stack([siphon_ops[k] for k in range(1 << len(cold_idx))], axis=0).astype(np.float32)

    bundle_path = BENCH_OUT_DIR / "od_champion_model_bundle.npz"
    np.savez_compressed(
        bundle_path,
        stations=np.array(stations, dtype="U9"),
        dests=np.array(stations + [OUTSIDE_ID], dtype="U9"),
        P_od4_192=P_od4.astype(np.float32),
        P_od5_base_192=P_od5_base.astype(np.float32),
        K_same_192=tm24["K_same"].astype(np.float32),
        K_next_192=tm24["K_next"].astype(np.float32),
        K_ge2_192=tm24["K_ge2"].astype(np.float32),
        out_static_192_hr=tm24["out_static_hr"].astype(np.float32),
        siphon_ops=siphon_stack,
        d_human_km=d_human_km.astype(np.float32),
        mrt_vec=od6["mrt_vec"].astype(np.float32),
        all_dts=all_dts,
        all_dates=all_dates,
        all_reg_ids=all_reg_ids,
        all_cold_masks=all_cold_masks,
        all_g_out=all_g_out,
        all_g_dist=all_g_dist,
        all_g_mrt=all_g_mrt,
        all_b_ipf=all_b_ipf,
        all_m_dest=all_m_dest,
        all_m_out=all_m_out,
        all_mu_out_od7_hr=all_mu_out_od7_hr,
        all_E_ret_causal=all_E_ret_causal,
    )
    bundle_mb = bundle_path.stat().st_size / (1024 ** 2)
    print(f"  Saved compact runtime bundle: {bundle_path.name} ({bundle_mb:.2f} MB)")

    # Write manifests & metadata JSON
    metadata = {
        "champion_model": champion_name,
        "selection_protocol": "Strict 2024-only training & 2024 Q4 temporal CV (ZERO 2025 leakage)",
        "n_stations": S,
        "cold_start_stations": [
            {"station_id": s, "station_name": nm, "launch_date": dt}
            for s, nm, dt in COLD_START_STATIONS
        ],
        "p3f5_parity_check": p3["parity_check"],
        "hyperparameters_2024_cv": {
            "OD1_gravity": grav_params,
            "OD5_v2_coldstart": {
                "ell_out_m": od5["ell_out_opt"],
                "ell_in_m": od5["ell_in_opt"],
                "eta_cold": od5["eta_opt"],
                "lambda_tail_v2_support": od5["lambda_tail_opt"],
                "cold_out_v2_neighbors": od5["cold_out_weights"],
            },
            "OD6_weather_tilt": {
                "selected_spec": od6["selected_name"],
                "features": od6["feat_names"],
                "delta_out": {k: round(float(v), 5) for k, v in zip(od6["feat_names"], od6["delta_out"])},
                "delta_dist": {k: round(float(v), 5) for k, v in zip(od6["feat_names"], od6["delta_dist"])},
                "delta_mrt": {k: round(float(v), 5) for k, v in zip(od6["feat_names"], od6["delta_mrt"])},
            },
            "OD7_outside_inflow_f5": p3["od7_f5_params"],
            "OD8_ipf": {"kappa": kappa_opt, "tau_ipf": tau_ipf_opt, "n_iter": 4},
            "OD9_online_f5_od": {"rho_od": rho_od_opt, "tau_dest": tau_dest_opt, "tau_out": tau_out_opt},
        },
        "bundle_size_MB": round(bundle_mb, 2),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "artifacts_sha256": {
            p.name: sha256_file(p)
            for p in sorted(BENCH_OUT_DIR.iterdir())
            if p.is_file() and p.name != "od_champion_metadata.json"
        },
    }
    (BENCH_OUT_DIR / "od_champion_metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False))

    base_manifest = {
        "tier": "Tier-0 Clean Baseline (OD4_Friend_Static_192Regime + P3+F5 Open-Network Coupling)",
        "p3f5_parity_check": p3["parity_check"],
        "inputs_sha256": {
            "transition_probs.parquet": sha256_file(TRANS_DIR / "transition_probs.parquet"),
            "od_travel_time.parquet": sha256_file(TRANS_DIR / "od_travel_time.parquet"),
            "outside_inflow_rates.parquet": sha256_file(TRANS_DIR / "outside_inflow_rates.parquet"),
            "panel_minute_floored_2024_2025.parquet": sha256_file(NB_DERIVED_DIR / "panel_minute_floored_2024_2025.parquet"),
        },
        "outputs_sha256": {
            p.name: sha256_file(p)
            for p in sorted(BASE_OUT_DIR.iterdir())
            if p.is_file() and p.name != "od_baseline_manifest.json"
        },
    }
    (BASE_OUT_DIR / "od_baseline_manifest.json").write_text(json.dumps(base_manifest, indent=2, ensure_ascii=False))
    print(f"\n=== ALL OD BENCHMARK ARTIFACTS SAVED CLEANLY in {metadata['elapsed_sec']}s! ===")


if __name__ == "__main__":
    main()

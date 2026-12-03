"""
Deep-Dive Phantom-Empty Forensics, Doob-Meyer Look-Ahead Deletion Bias Proof,
& 6-Regime Rent Exposure Benchmark Add-On (Mission #60).

Self-contained, zero-leakage add-on script for `exposure_vs_constant60_ablation_audit.ipynb`.
Generates 5 new verified CSV artifacts inside `outputs_benchmark/exposure_artifacts/`:
  1. `exp_07_lookahead_bias_proof.csv`
  2. `exp_08_3cond_phantom_empty_cliff.csv`
  3. `exp_09_3cond_station_peak_recurrence.csv`
  4. `exp_10_6regime_comparison_2025_oos.csv`
  5. `exp_10b_6regime_bottleneck_and_ode.csv`

Strict Boundaries:
  - READ-ONLY with respect to `econ-5166-student-kit/`, `exposure_ablation_engine.py`,
    `exp_01`–`exp_06`, `exp_summary.json`, and all prior Round 1–8 files.
  - Zero 2025 leakage: all models trained strictly on 2024; `k_hat_72h` strictly
    F_{s-}-predictable via `shift(1).rolling(72, min_periods=1).min()`; locked 2024-Q4
    online filter (`F5_Adaptive_HQ_PG`) and RF hyperparameters reused verbatim.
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

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

TEST_DIR = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent
EXP_DIR = OUT_DIR / "exposure_artifacts"
EXP_DIR.mkdir(parents=True, exist_ok=True)
SHOCK_DIR = OUT_DIR / "shock_artifacts"
ML_DIR = OUT_DIR / "ml_artifacts"

for p in (str(TEST_DIR), str(OUT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import benchmark_engine as be  # noqa: E402
import course_ml_engine as cml  # noqa: E402
import exposure_ablation_engine as eae  # noqa: E402
import shock_resilience_engine as sre  # noqa: E402
import swarm_component_lab as lab  # noqa: E402

KIT_PROC = be.resolve_dssi_root(TEST_DIR) / "data" / "processed"
KIT_TROUGH_2024 = KIT_PROC / "youbike_trough_hourly" / "youbike_trough_hourly_2024.parquet"
KIT_STATIONS_CSV = KIT_PROC / "stations_in_field.csv"


# 4 Champion Architectures for the 6-Regime Rent Exposure Benchmark
# Note: `M15a` and `M15b` are included in `only_models` solely to build `M17_GeoBlend_Ensemble`.
CHAMPION_4_REPORT = [
    "P3_LowRank2_NoPol",
    "M16_CHAMPION_DualGraph_QMLE",
    "M17_GeoBlend_Ensemble",
    "HYB_B3_P3_plus_RandomForest",
]
CHAMPION_TRAIN_SET = {
    "P3_LowRank2_NoPol",
    "M16_CHAMPION_DualGraph_QMLE",
    "M15a_Champ_plus_GBDT",
    "M15b_Champ_plus_PyTorch",
    "M17_GeoBlend_Ensemble",
    "HYB_B3_P3_plus_RandomForest",
}

NAMED_HERO_SIDS = {
    "500101022",  # 捷運公館站(2號出口)
    "500101001",  # 捷運科技大樓站
    "500119066",  # 臺大凝態館南側
    "500119053",  # 臺大天文數學館南側
    "500101042",  # 基隆長興路口東側
    "500119050",  # 臺大小福樓東側
    "500119007",  # 臺大水源修齊會館
    "500119043",  # 臺大男八舍東側
}

HERO_HUB_WINDOWS = [
    ("500101022", "捷運公館站(2號出口)", "09:00", [9]),
    ("500101001", "捷運科技大樓站", "09:00", [9]),
    ("500119066", "臺大凝態館南側", "17:00", [17]),
    ("500119053", "臺大天文數學館南側", "17:00", [17]),
    ("500101042", "基隆長興路口東側", "12:00", [12]),
    ("500119007", "臺大水源修齊會館", "08-10", [8, 9, 10]),
    ("500119043", "臺大男八舍東側", "08-10", [8, 9, 10]),
]

REGIME_ORDER = [
    "CONST_60",
    "EXP_EMPTY_ONLY",
    "EXP_LOW_CAP1",
    "EXP_LOW_CAP2",
    "EXP_CAUSAL_PAST72H",
    "EXP_TROUGH",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def safe_bias_pct(pred_sum: float, obs_sum: float) -> float:
    return ((pred_sum / obs_sum) - 1.0) * 100.0 if obs_sum > 0.0 else np.nan


def compute_wrmse(df_no: pd.DataFrame, pred_rate: np.ndarray, y_col: str, exp_col: str, valid_mask: np.ndarray) -> float:
    if not np.any(valid_mask):
        return np.nan
    em = df_no[exp_col].to_numpy(dtype=np.float64)[valid_mask]
    ym = df_no[y_col].to_numpy(dtype=np.float64)[valid_mask]
    prm = np.clip(pred_rate[valid_mask], 0.0, 500.0)
    obs_r = ym / em
    w_sum = float(np.sum(em))
    if w_sum <= 0.0:
        return np.nan
    return math.sqrt(float(np.sum(em * (obs_r - prm) ** 2) / w_sum))


def load_station_names_and_capacity() -> tuple[dict[str, str], dict[str, str], dict[str, int]]:
    st_df = pd.read_csv(KIT_STATIONS_CSV, dtype={"StationID": str}).drop_duplicates("StationID")
    zh_map = st_df.set_index("StationID")["StationNameZh_tw"].astype(str).to_dict()
    short_map = {k: v.replace("YouBike2.0_", "") for k, v in zh_map.items()}

    trough24_cap = pd.read_parquet(KIT_TROUGH_2024, columns=["station_id", "BikesCapacity"])
    trough24_cap["station_id"] = trough24_cap["station_id"].astype(str)
    cap_map = (
        trough24_cap.groupby("station_id")["BikesCapacity"]
        .median()
        .dropna()
        .round()
        .astype(int)
        .to_dict()
    )
    return zh_map, short_map, cap_map


# ---------------------------------------------------------------------------
# PART 1: exp_07_lookahead_bias_proof.csv
# ---------------------------------------------------------------------------

def build_exp07_lookahead_bias_proof(
    panel_common: pd.DataFrame,
    n_sim: int = 100_000,
    i0_bikes: int = 25,
    seed: int = 202405,
) -> pd.DataFrame:
    """
    Part 1a: Exact continuous-time pure-Poisson Monte Carlo (D=0 broken bikes, I_0=25 healthy bikes,
             zero returns, 100k hours per lambda in {1, 2, 3, 5, 10, 15, 25} /h).
    Part 1b: Empirical 2024–2025 verification on completely non-empty hours (trough_bikes >= 10)
             stratified by y_rent bucket across 2024_HighFreq, 2025_Q1_HighFreq, 2025_Q2_Q4_Sparse.
    Part 1c: Constant-stock (exp_rent_eff == 0) breakdown by trough_bikes bin for 2024 vs 2025.
    """
    rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(seed)

    # --- 1a. Pure-Poisson Continuous-Time Monte Carlo Proof ---
    for lam in (1.0, 2.0, 3.0, 5.0, 10.0, 15.0, 25.0):
        # Simulate exact exponential inter-arrival times (in minutes) up to I_0 = 25 rentals.
        # Draw (n_sim, i0_bikes) exponential(scale = 60 / lam) and take cumsum.
        inter = rng.exponential(scale=60.0 / lam, size=(n_sim, i0_bikes))
        arr = np.cumsum(inter, axis=1)  # shape (n_sim, 25)
        within = arr < 60.0
        N = within.sum(axis=1)  # realized rentals in [0, 60], capped at 25

        # Final rental timestamp T_N (0.0 if N == 0)
        pos = N > 0
        T_last = np.zeros(n_sim, dtype=np.float64)
        T_last[pos] = arr[pos, N[pos] - 1]

        # Stockout indicator (N == 25 => station actually hit I = 0 at T_25 < 60)
        hit_zero = (N == i0_bikes)

        # Three exposure definitions:
        # 1) CONST_60: exp = 60 always
        exp_c60 = np.full(n_sim, 60.0, dtype=np.float64)
        # 2) CAUSAL_FIXED_FLOOR (I_{t^-} > 0, strictly F_{t^-}-predictable stopping time tau_0 = min(T_25, 60)):
        exp_causal = np.where(hit_zero, T_last, 60.0)
        # 3) IN_HOUR_TROUGH (I_{t^-} > b_{i,s} = min_{u in [0,60]} I_u = I_0 - N; zero returns => exp = T_N):
        exp_trough = T_last

        sum_N = float(N.sum())
        c60_rate = 60.0 * sum_N / float(exp_c60.sum())
        causal_rate = 60.0 * sum_N / float(exp_causal.sum())
        trough_qmle_rate = 60.0 * sum_N / float(exp_trough.sum())  # identical on pos & all since N=0 => exp=0!

        # Minute-floored (exp >= 1.0 min) QMLE to mirror panel_minute_floored exactly
        m_ge1 = exp_trough >= 1.0
        trough_ge1_rate = 60.0 * float(N[m_ge1].sum()) / float(exp_trough[m_ge1].sum())

        # Theoretical uncensored pure-Poisson QMLE rate: lam / (1 - (1 - exp(-lam))/lam)
        theo_exp_frac = 1.0 - (1.0 - math.exp(-lam)) / lam
        theo_qmle_rate = lam / theo_exp_frac
        theo_nplus1_over_n_pos = float(np.mean((N[pos] + 1.0) / N[pos]))

        # Unconditional vs Pos-only mean count (showing dropping N=0 alone inflates mean count)
        mean_y_all = float(np.mean(N))
        mean_y_pos = float(np.mean(N[pos]))

        rows.append({
            "section": "MC_PurePoisson",
            "period": f"Sim_D0_I{i0_bikes}_N{n_sim}",
            "stratum": f"lambda={int(lam)}",
            "true_lambda": lam,
            "N_hours": int(n_sim),
            "mean_y": mean_y_all,
            "mean_y_pos_exp": mean_y_pos,
            "pct_hit_zero_stock": float(np.mean(hit_zero) * 100.0),
            "pct_exp_zero": float(np.mean(~pos) * 100.0),
            "const60_qmle_rate_h": c60_rate,
            "const60_bias_pct": (c60_rate / lam - 1.0) * 100.0,
            "causal_floor_mean_exp_min": float(np.mean(exp_causal)),
            "causal_floor_qmle_rate_h": causal_rate,
            "causal_floor_bias_pct": (causal_rate / lam - 1.0) * 100.0,
            "mean_exp_trough_all": float(np.mean(exp_trough)),
            "mean_exp_trough_pos": float(np.mean(exp_trough[pos])),
            "trough_qmle_rate_h": trough_qmle_rate,
            "trough_qmle_bias_pct": (trough_qmle_rate / lam - 1.0) * 100.0,
            "trough_ge1_qmle_rate_h": trough_ge1_rate,
            "trough_ge1_qmle_bias_pct": (trough_ge1_rate / lam - 1.0) * 100.0,
            "theoretical_qmle_rate_h": theo_qmle_rate,
            "empirical_inflation_ratio": 60.0 / float(np.mean(exp_trough[pos])),
            "theoretical_Nplus1_over_N": theo_nplus1_over_n_pos,
            "mean_n_updates": np.nan,
            "share_of_all_exp_zero_pct": np.nan,
            "pct_y_zero_among_exp_zero": np.nan,
        })

    # --- 1b. Empirical 2024–2025 Verification on Completely Non-Empty Hours (trough_bikes >= 10) ---
    base_clean = (
        panel_common["valid_op"].to_numpy(dtype=bool)
        & panel_common["trough_bikes"].notna().to_numpy(dtype=bool)
        & (panel_common["minutes_stopped"].fillna(0.0).to_numpy(dtype=np.float64) == 0.0)
    )
    periods_emp = [
        ("2024_HighFreq", base_clean & (panel_common["year"].to_numpy() == 2024)),
        ("2025_Q1_HighFreq", base_clean & (panel_common["year"].to_numpy() == 2025) & (panel_common["month"].to_numpy() <= 3)),
        ("2025_Q2_Q4_Sparse", base_clean & (panel_common["year"].to_numpy() == 2025) & (panel_common["month"].to_numpy() >= 4)),
    ]
    y_buckets = [
        ("0", lambda y: y == 0),
        ("1", lambda y: y == 1),
        ("2", lambda y: y == 2),
        ("3", lambda y: y == 3),
        ("4", lambda y: y == 4),
        ("5", lambda y: y == 5),
        ("6-9", lambda y: (y >= 6) & (y <= 9)),
        ("10-14", lambda y: (y >= 10) & (y <= 14)),
        ("15-19", lambda y: (y >= 15) & (y <= 19)),
        ("20+", lambda y: y >= 20),
    ]

    for p_lbl, pm in periods_emp:
        sub_ge10 = panel_common.iloc[np.flatnonzero(pm & (panel_common["trough_bikes"].to_numpy(dtype=np.float64) >= 10.0))]
        y_arr = sub_ge10["y_rent"].to_numpy(dtype=np.float64)
        e_arr = sub_ge10["exp_rent_eff"].to_numpy(dtype=np.float64)
        u_arr = sub_ge10["n_updates"].to_numpy(dtype=np.float64)

        for b_lbl, b_fn in y_buckets:
            bm = b_fn(y_arr)
            n_b = int(np.sum(bm))
            if n_b == 0:
                continue
            yb = y_arr[bm]
            eb = e_arr[bm]
            ub = u_arr[bm]
            pos_e = eb >= 1.0
            mean_e_pos = float(np.mean(eb[pos_e])) if np.any(pos_e) else np.nan
            emp_infl = (60.0 / mean_e_pos) if (np.isfinite(mean_e_pos) and mean_e_pos > 0.0) else np.nan
            theo_ratio = float(np.mean((yb + 1.0) / yb)) if b_lbl != "0" else np.nan
            qmle_tr = (60.0 * float(np.sum(yb[pos_e])) / float(np.sum(eb[pos_e]))) if np.any(pos_e) else np.nan
            mean_y_b = float(np.mean(yb))

            rows.append({
                "section": "Empirical_NonEmpty_Ge10_ByY",
                "period": p_lbl,
                "stratum": f"y={b_lbl}",
                "true_lambda": np.nan,
                "N_hours": n_b,
                "mean_y": mean_y_b,
                "mean_y_pos_exp": float(np.mean(yb[pos_e])) if np.any(pos_e) else np.nan,
                "pct_hit_zero_stock": 0.0,
                "pct_exp_zero": float(np.mean(eb == 0.0) * 100.0),
                "const60_qmle_rate_h": mean_y_b,
                "const60_bias_pct": 0.0,
                "causal_floor_mean_exp_min": 60.0,
                "causal_floor_qmle_rate_h": mean_y_b,
                "causal_floor_bias_pct": 0.0,
                "mean_exp_trough_all": float(np.mean(eb)),
                "mean_exp_trough_pos": mean_e_pos,
                "trough_qmle_rate_h": qmle_tr,
                "trough_qmle_bias_pct": ((qmle_tr / mean_y_b - 1.0) * 100.0) if (mean_y_b > 0.0 and np.isfinite(qmle_tr)) else np.nan,
                "trough_ge1_qmle_rate_h": qmle_tr,
                "trough_ge1_qmle_bias_pct": ((qmle_tr / mean_y_b - 1.0) * 100.0) if (mean_y_b > 0.0 and np.isfinite(qmle_tr)) else np.nan,
                "theoretical_qmle_rate_h": (mean_y_b * theo_ratio) if np.isfinite(theo_ratio) else np.nan,
                "empirical_inflation_ratio": emp_infl,
                "theoretical_Nplus1_over_N": theo_ratio,
                "mean_n_updates": float(np.mean(ub)),
                "share_of_all_exp_zero_pct": np.nan,
                "pct_y_zero_among_exp_zero": np.nan,
            })

    # --- 1c. Constant-Stock (exp_rent_eff == 0) Breakdown by trough_bikes Bin ---
    periods_ez = [
        ("2024_All", base_clean & (panel_common["year"].to_numpy() == 2024)),
        ("2025_Q1_HighFreq", base_clean & (panel_common["year"].to_numpy() == 2025) & (panel_common["month"].to_numpy() <= 3)),
        ("2025_Q2_Q4_Sparse", base_clean & (panel_common["year"].to_numpy() == 2025) & (panel_common["month"].to_numpy() >= 4)),
        ("2025_All", base_clean & (panel_common["year"].to_numpy() == 2025)),
    ]
    tb_bins = [
        ("0", lambda t: t == 0),
        ("1-3", lambda t: (t >= 1) & (t <= 3)),
        ("4-9", lambda t: (t >= 4) & (t <= 9)),
        ("10+", lambda t: t >= 10),
    ]
    for p_lbl, pm in periods_ez:
        sub_p = panel_common.iloc[np.flatnonzero(pm)]
        tb = sub_p["trough_bikes"].to_numpy(dtype=np.float64)
        eb = sub_p["exp_rent_eff"].to_numpy(dtype=np.float64)
        yb = sub_p["y_rent"].to_numpy(dtype=np.float64)
        ub = sub_p["n_updates"].to_numpy(dtype=np.float64)
        tot_ez = max(int(np.sum(eb == 0.0)), 1)

        for b_lbl, b_fn in tb_bins:
            bm = b_fn(tb)
            ez = bm & (eb == 0.0)
            n_bin = int(np.sum(bm))
            n_ez = int(np.sum(ez))
            rows.append({
                "section": "Empirical_ExpZero_Breakdown",
                "period": p_lbl,
                "stratum": f"trough={b_lbl}",
                "true_lambda": np.nan,
                "N_hours": n_bin,
                "mean_y": float(np.mean(yb[bm])) if n_bin > 0 else np.nan,
                "mean_y_pos_exp": float(np.mean(yb[bm & (eb >= 1.0)])) if np.any(bm & (eb >= 1.0)) else np.nan,
                "pct_hit_zero_stock": 100.0 if b_lbl == "0" else 0.0,
                "pct_exp_zero": (n_ez / n_bin * 100.0) if n_bin > 0 else np.nan,
                "const60_qmle_rate_h": np.nan,
                "const60_bias_pct": np.nan,
                "causal_floor_mean_exp_min": np.nan,
                "causal_floor_qmle_rate_h": np.nan,
                "causal_floor_bias_pct": np.nan,
                "mean_exp_trough_all": float(np.mean(eb[bm])) if n_bin > 0 else np.nan,
                "mean_exp_trough_pos": float(np.mean(eb[bm & (eb >= 1.0)])) if np.any(bm & (eb >= 1.0)) else np.nan,
                "trough_qmle_rate_h": np.nan,
                "trough_qmle_bias_pct": np.nan,
                "trough_ge1_qmle_rate_h": np.nan,
                "trough_ge1_qmle_bias_pct": np.nan,
                "theoretical_qmle_rate_h": np.nan,
                "empirical_inflation_ratio": np.nan,
                "theoretical_Nplus1_over_N": np.nan,
                "mean_n_updates": float(np.mean(ub[ez])) if n_ez > 0 else np.nan,
                "share_of_all_exp_zero_pct": (n_ez / tot_ez) * 100.0,
                "pct_y_zero_among_exp_zero": float(np.mean(yb[ez] == 0.0) * 100.0) if n_ez > 0 else np.nan,
            })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# PART 2: exp_08_3cond_phantom_empty_cliff.csv
# ---------------------------------------------------------------------------

def build_exp08_phantom_empty_cliff(panel_common: pd.DataFrame) -> pd.DataFrame:
    """
    User's 3-Condition Protocol — Conditions 1 & 2 across 5 regimes:
      - `cond_low_denom`: Given trough_bikes < n for n in [3, 4, 5], distribution of 0, 1, 2, 1..2, 1..3.
      - `exact_trough_cliff`: For trough_bikes in ['0', '1', '2', '3', '4', '5', '6-9', '10+'],
        stall duration (60 - exp_rent_eff) vs implied Poisson interarrival (60 / mean_y_rent).
    """
    base_clean = (
        panel_common["valid_op"].to_numpy(dtype=bool)
        & panel_common["trough_bikes"].notna().to_numpy(dtype=bool)
        & (panel_common["minutes_stopped"].fillna(0.0).to_numpy(dtype=np.float64) == 0.0)
    )
    yr = panel_common["year"].to_numpy()
    mo = panel_common["month"].to_numpy()
    sem = panel_common["semester"].to_numpy() == 1
    wd = panel_common["weekday"].to_numpy() == 1
    hr = panel_common["hour"].to_numpy()
    pk_hr = np.isin(hr, [8, 9, 10, 17, 18, 19])
    nt_hr = np.isin(hr, [0, 1, 2, 3, 4, 5])

    regimes = [
        ("2024_SemWeekday_Peak", base_clean & (yr == 2024) & sem & wd & pk_hr),
        ("2024_Night_0_5", base_clean & (yr == 2024) & nt_hr),
        ("2024_All", base_clean & (yr == 2024)),
        ("2025_Q1_SemWeekday_Peak", base_clean & (yr == 2025) & (mo <= 3) & sem & wd & pk_hr),
        ("2025_Q2_Q4_SemWeekday_Peak", base_clean & (yr == 2025) & (mo >= 4) & sem & wd & pk_hr),
    ]

    tb_bins = [
        ("0", lambda t: t == 0),
        ("1", lambda t: t == 1),
        ("2", lambda t: t == 2),
        ("3", lambda t: t == 3),
        ("4", lambda t: t == 4),
        ("5", lambda t: t == 5),
        ("6-9", lambda t: (t >= 6) & (t <= 9)),
        ("10+", lambda t: t >= 10),
    ]

    rows: list[dict[str, Any]] = []
    for reg_lbl, rm in regimes:
        sub = panel_common.iloc[np.flatnonzero(rm)]
        N_reg = len(sub)
        tb = sub["trough_bikes"].to_numpy(dtype=np.float64)
        stuck = 60.0 - sub["exp_rent_eff"].to_numpy(dtype=np.float64)
        yv = sub["y_rent"].to_numpy(dtype=np.float64)

        # Block 1: cond_low_denom (n in [3, 4, 5])
        for n_thr in (3, 4, 5):
            low = tb < n_thr
            n_low = int(np.sum(low))
            tb_l = tb[low]
            rows.append({
                "regime": reg_lbl,
                "block_type": "cond_low_denom",
                "bin_label": f"trough<{n_thr}",
                "N_regime": N_reg,
                "N": n_low,
                "pct_of_regime": (n_low / N_reg * 100.0) if N_reg > 0 else np.nan,
                "P_zero_given_low": float(np.mean(tb_l == 0)) if n_low > 0 else np.nan,
                "P_1_given_low": float(np.mean(tb_l == 1)) if n_low > 0 else np.nan,
                "P_2_given_low": float(np.mean(tb_l == 2)) if n_low > 0 else np.nan,
                "P_1to2_given_low": float(np.mean((tb_l >= 1) & (tb_l <= 2))) if n_low > 0 else np.nan,
                "P_1to3_given_low": float(np.mean((tb_l >= 1) & (tb_l <= 3))) if n_low > 0 else np.nan,
                "mean_stuck_min": float(np.mean(stuck[low])) if n_low > 0 else np.nan,
                "med_stuck_min": float(np.median(stuck[low])) if n_low > 0 else np.nan,
                "pct_stuck_ge15m": float(np.mean(stuck[low] >= 15.0) * 100.0) if n_low > 0 else np.nan,
                "pct_stuck_ge30m": float(np.mean(stuck[low] >= 30.0) * 100.0) if n_low > 0 else np.nan,
                "mean_y_rent": float(np.mean(yv[low])) if n_low > 0 else np.nan,
                "implied_interarrival_min": (60.0 / max(float(np.mean(yv[low])), 1e-6)) if n_low > 0 else np.nan,
                "stall_to_interarrival_ratio": (
                    float(np.median(stuck[low])) / (60.0 / max(float(np.mean(yv[low])), 1e-6))
                ) if n_low > 0 else np.nan,
            })

        # Block 2: exact_trough_cliff
        for b_lbl, b_fn in tb_bins:
            bm = b_fn(tb)
            n_b = int(np.sum(bm))
            mean_y_b = float(np.mean(yv[bm])) if n_b > 0 else np.nan
            med_st = float(np.median(stuck[bm])) if n_b > 0 else np.nan
            imp_ia = (60.0 / max(mean_y_b, 1e-6)) if (n_b > 0 and np.isfinite(mean_y_b)) else np.nan
            rows.append({
                "regime": reg_lbl,
                "block_type": "exact_trough_cliff",
                "bin_label": b_lbl,
                "N_regime": N_reg,
                "N": n_b,
                "pct_of_regime": (n_b / N_reg * 100.0) if N_reg > 0 else np.nan,
                "P_zero_given_low": np.nan,
                "P_1_given_low": np.nan,
                "P_2_given_low": np.nan,
                "P_1to2_given_low": np.nan,
                "P_1to3_given_low": np.nan,
                "mean_stuck_min": float(np.mean(stuck[bm])) if n_b > 0 else np.nan,
                "med_stuck_min": med_st,
                "pct_stuck_ge15m": float(np.mean(stuck[bm] >= 15.0) * 100.0) if n_b > 0 else np.nan,
                "pct_stuck_ge30m": float(np.mean(stuck[bm] >= 30.0) * 100.0) if n_b > 0 else np.nan,
                "mean_y_rent": mean_y_b,
                "implied_interarrival_min": imp_ia,
                "stall_to_interarrival_ratio": (med_st / imp_ia) if (np.isfinite(med_st) and np.isfinite(imp_ia) and imp_ia > 0.0) else np.nan,
            })

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# PART 3: exp_09_3cond_station_peak_recurrence.csv
# ---------------------------------------------------------------------------

def build_exp09_station_peak_recurrence(
    panel_common: pd.DataFrame,
    zh_map: dict[str, str],
    short_map: dict[str, str],
    cap_map: dict[str, int],
) -> pd.DataFrame:
    """
    User's Condition 3: Same-Station x Same-Peak-Hour Recurrence across semester weekdays
    on peak hours [8, 9, 10, 12, 17, 18, 19] for 2024_SemWeekday_Peak AND 2025_Q1_SemWeekday_Peak.
    """
    base_clean = (
        panel_common["valid_op"].to_numpy(dtype=bool)
        & panel_common["trough_bikes"].notna().to_numpy(dtype=bool)
        & (panel_common["minutes_stopped"].fillna(0.0).to_numpy(dtype=np.float64) == 0.0)
        & (panel_common["semester"].to_numpy() == 1)
        & (panel_common["weekday"].to_numpy() == 1)
        & panel_common["hour"].isin([8, 9, 10, 12, 17, 18, 19]).to_numpy()
    )
    yr = panel_common["year"].to_numpy()
    mo = panel_common["month"].to_numpy()

    periods = [
        ("2024_SemWeekday_Peak", base_clean & (yr == 2024)),
        ("2025_Q1_SemWeekday_Peak", base_clean & (yr == 2025) & (mo <= 3)),
    ]

    rows: list[dict[str, Any]] = []
    for p_lbl, pm in periods:
        sub = panel_common.iloc[np.flatnonzero(pm)].copy()
        sub["stuck_min"] = 60.0 - sub["exp_rent_eff"].to_numpy(dtype=np.float64)
        for (sid, hr), g in sub.groupby(["station_id", "hour"], sort=True):
            n_days = int(len(g))
            tb = g["trough_bikes"].to_numpy(dtype=np.float64)
            st = g["stuck_min"].to_numpy(dtype=np.float64)
            yv = g["y_rent"].to_numpy(dtype=np.float64)

            mean_y = float(np.mean(yv))
            m_low5 = tb < 5.0
            m0 = tb == 0.0
            m1 = tb == 1.0
            m2 = tb == 2.0
            m12 = (tb >= 1.0) & (tb <= 2.0)
            m13 = (tb >= 1.0) & (tb <= 3.0)
            n_low5 = int(np.sum(m_low5))

            p_low5 = float(np.mean(m_low5))
            p_zero = float(np.mean(m0))
            p_1 = float(np.mean(m1))
            p_2 = float(np.mean(m2))
            p_1to2 = float(np.mean(m12))
            p_1to3 = float(np.mean(m13))

            p0_gl5 = float(np.sum(m0) / n_low5) if n_low5 > 0 else np.nan
            p12_gl5 = float(np.sum(m12) / n_low5) if n_low5 > 0 else np.nan
            p13_gl5 = float(np.sum(m13) / n_low5) if n_low5 > 0 else np.nan

            ms_0 = float(np.mean(st[m0])) if np.any(m0) else np.nan
            ms_1 = float(np.mean(st[m1])) if np.any(m1) else np.nan
            ms_2 = float(np.mean(st[m2])) if np.any(m2) else np.nan
            ms_13 = float(np.mean(st[m13])) if np.any(m13) else np.nan

            pct_days_13_ge15 = float(np.mean(m13 & (st >= 15.0)) * 100.0)
            pct_given_13_ge15 = float(np.mean(st[m13] >= 15.0) * 100.0) if np.any(m13) else np.nan

            is_hot = bool((mean_y >= 15.0) and (p_low5 >= 0.40))
            if is_hot:
                if (np.isfinite(ms_13) and ms_13 >= 15.0) and (pct_days_13_ge15 >= 5.0):
                    cls = "Phantom_Empty_Bottleneck"
                elif np.isfinite(p0_gl5) and p0_gl5 >= 0.50:
                    cls = "True_Zero_Empty_Bottleneck"
                else:
                    cls = "Balanced_LowStock_Bottleneck"
            elif mean_y >= 15.0:
                cls = "Balanced_HighTurnover"
            else:
                cls = "Moderate"

            rows.append({
                "period": p_lbl,
                "station_id": str(sid),
                "station_name_zh": zh_map.get(str(sid), str(sid)),
                "station_name_short": short_map.get(str(sid), str(sid)),
                "hour": int(hr),
                "BikesCapacity_2024": int(cap_map.get(str(sid), 30)),
                "n_days": n_days,
                "mean_y": mean_y,
                "p_low5": p_low5,
                "p_zero": p_zero,
                "p_1": p_1,
                "p_2": p_2,
                "p_1to2": p_1to2,
                "p_1to3": p_1to3,
                "p_zero_given_low5": p0_gl5,
                "p_1to2_given_low5": p12_gl5,
                "p_1to3_given_low5": p13_gl5,
                "mean_stuck_zero": ms_0,
                "mean_stuck_1": ms_1,
                "mean_stuck_2": ms_2,
                "mean_stuck_1to3": ms_13,
                "pct_days_1to3_stuck_ge15m": pct_days_13_ge15,
                "pct_given_1to3_stuck_ge15m": pct_given_13_ge15,
                "is_hot_bottleneck": is_hot,
                "is_named_hero_hub": str(sid) in NAMED_HERO_SIDS,
                "classification": cls,
            })

    df_out = pd.DataFrame(rows)
    return df_out.sort_values(
        ["period", "is_hot_bottleneck", "pct_days_1to3_stuck_ge15m", "mean_y"],
        ascending=[True, False, False, False],
    ).reset_index(drop=True)


# ---------------------------------------------------------------------------
# PART 4: exp_10_6regime_comparison_2025_oos.csv & exp_10b_6regime_bottleneck_and_ode.csv
# ---------------------------------------------------------------------------

def run_6regime_rent_benchmark(
    panel: pd.DataFrame,
    stn_raw: pd.DataFrame,
    zh_map: dict[str, str],
    short_map: dict[str, str],
    cap_map: dict[str, int],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """
    Head-to-head benchmark of ALL 6 Rent Y+ Exposure Regimes on the 4 Champion Architectures
    (P3_LowRank2_NoPol, M16_CHAMPION_DualGraph_QMLE, M17_GeoBlend_Ensemble, HYB_B3_P3_plus_RandomForest)
    under RAW + Online_F5 (locked 2024-Q4 params; zero 2025 leakage!).
    """
    side = "Rent Y+"
    y_col = "y_rent"

    with open(SHOCK_DIR / "shock_summary.json", "r", encoding="utf-8") as f:
        r6_sum = json.load(f)
    with open(ML_DIR / "ml_summary.json", "r", encoding="utf-8") as f:
        r7_sum = json.load(f)
    f5_params = r6_sum["tuned_params"][side]["F5_Adaptive_HQ_PG"]
    ml_tuned = r7_sum["sides"][side]

    # Compute strictly F_{s-}-predictable past-72h rolling floor per station WITHOUT altering panel row order!
    order_idx = panel.sort_values(["station_id", "datetime"]).index
    p_sorted = panel.loc[order_idx, ["station_id", "trough_bikes"]]
    k_hat_sorted = (
        p_sorted.groupby("station_id", sort=False)["trough_bikes"]
        .transform(lambda s: s.shift(1).rolling(72, min_periods=1).min())
        .clip(0.0, 3.0)
        .fillna(0.0)
    )
    panel["k_hat_72h"] = np.nan
    panel.loc[order_idx, "k_hat_72h"] = k_hat_sorted.to_numpy(dtype=np.float64)

    tb_all = panel["trough_bikes"].to_numpy(dtype=np.float64)
    er_all = panel["exp_rent_eff"].to_numpy(dtype=np.float64)
    kh_all = panel["k_hat_72h"].to_numpy(dtype=np.float64)
    normop_flag = panel["valid_op"].to_numpy(dtype=bool)

    # Define ALL 6 exposure columns cleanly
    panel["const60"] = 60.0
    panel["exp_empty_only_rent"] = np.where(tb_all == 0.0, er_all, 60.0)
    panel["exp_low_cap1_rent"] = np.where(tb_all <= 1.0, er_all, 60.0)
    panel["exp_low_cap2_rent"] = np.where(tb_all <= 2.0, er_all, 60.0)
    panel["exp_causal_past72h_rent"] = np.where(tb_all <= kh_all, er_all, 60.0)

    panel["valid_empty_rent"] = normop_flag & (panel["exp_empty_only_rent"].to_numpy() >= 1.0)
    panel["valid_low_cap1_rent"] = normop_flag & (panel["exp_low_cap1_rent"].to_numpy() >= 1.0)
    panel["valid_low_cap2_rent"] = normop_flag & (panel["exp_low_cap2_rent"].to_numpy() >= 1.0)
    panel["valid_causal_past72h_rent"] = normop_flag & (panel["exp_causal_past72h_rent"].to_numpy() >= 1.0)

    regime_specs = [
        ("CONST_60", "const60", "valid_op", "Constant 60-min exposure on all normal-op hours"),
        ("EXP_EMPTY_ONLY", "exp_empty_only_rent", "valid_empty_rent", "exp_rent_eff iff trough_bikes == 0 else 60"),
        ("EXP_LOW_CAP1", "exp_low_cap1_rent", "valid_low_cap1_rent", "exp_rent_eff iff trough_bikes <= 1 else 60 (captures 0 + trough=1 cliff)"),
        ("EXP_LOW_CAP2", "exp_low_cap2_rent", "valid_low_cap2_rent", "exp_rent_eff iff trough_bikes <= 2 else 60 (captures 0..2 phantom-empty band)"),
        ("EXP_CAUSAL_PAST72H", "exp_causal_past72h_rent", "valid_causal_past72h_rent", "Uses panel-level exp_rent_eff gated by strictly F_{s-}-predictable past-72h min(trough_bikes.shift(1)) clipped to [0,3]"),
        ("EXP_TROUGH", "exp_rent_eff", "valid_rent", "Full in-hour trough exposure exp_rent_eff regardless of trough_bikes"),
    ]

    p24_all = panel[panel["year"] == 2024]
    p25_all = panel[panel["year"] == 2025]
    stn_24_base = lab.build_train_only_station_svd(p24_all, stn_raw, semester_only=False)
    unsup_24 = cml.fit_unsupervised_course_features(p24_all, stn_24_base, save_tables=False)

    tr24_trough = p24_all[p24_all["valid_rent"]].reset_index(drop=True)
    common_sids = set(tr24_trough["station_id"].unique())
    normop_tr24 = p24_all[p24_all["valid_op"] & p24_all["station_id"].isin(common_sids)].reset_index(drop=True)
    normop_te25 = p25_all[p25_all["valid_op"] & p25_all["station_id"].isin(common_sids)].reset_index(drop=True)

    # Top-15 Rent bottleneck stations strictly selected on 2024 weekday peaks (identical to exp_02/exp_03!)
    pk24 = normop_tr24[(normop_tr24["weekday"] == 1) & normop_tr24["hour"].isin([8, 9, 10, 17, 18, 19])]
    censor_rate_24 = pk24.groupby("station_id").apply(lambda g: float((g["trough_bikes"] == 0).mean()), include_groups=False)
    top15_sids = censor_rate_24.sort_values(ascending=False).head(15).index.tolist()

    # Build evaluation masks on normop_tr24 & normop_te25
    def _masks_rent(df_no: pd.DataFrame) -> dict[str, np.ndarray]:
        tb = df_no["trough_bikes"].to_numpy(dtype=np.float64)
        mo = df_no["month"].to_numpy()
        pk = (df_no["weekday"].to_numpy() == 1) & df_no["hour"].isin([8, 9, 10, 17, 18, 19]).to_numpy()
        bn = df_no["station_id"].isin(top15_sids).to_numpy()
        ge5 = tb >= 5.0
        ge10 = tb >= 10.0
        return {
            "valid_op": np.ones(len(df_no), dtype=bool),
            "valid_empty_rent": df_no["valid_empty_rent"].to_numpy(dtype=bool),
            "valid_low_cap1_rent": df_no["valid_low_cap1_rent"].to_numpy(dtype=bool),
            "valid_low_cap2_rent": df_no["valid_low_cap2_rent"].to_numpy(dtype=bool),
            "valid_causal_past72h_rent": df_no["valid_causal_past72h_rent"].to_numpy(dtype=bool),
            "valid_rent": df_no["valid_rent"].to_numpy(dtype=bool),
            "ge5": ge5,
            "ge10": ge10,
            "q1_ge10": ge10 & (mo <= 3),
            "q2q4_ge10": ge10 & (mo >= 4),
            "bn_pk_ge5": bn & pk & ge5,
            "bn_pk_phantom12": bn & pk & ((tb >= 1.0) & (tb <= 2.0)),
            "bn_pk_empty0": bn & pk & (tb == 0.0),
        }

    m_tr = _masks_rent(normop_tr24)
    m_te = _masks_rent(normop_te25)

    y_tr = normop_tr24[y_col].to_numpy(dtype=np.float64)
    y_te = normop_te25[y_col].to_numpy(dtype=np.float64)
    dates_te = normop_te25["date"].to_numpy()

    eval_preds_te: dict[tuple[str, str, str], np.ndarray] = {}
    eval_preds_tr: dict[tuple[str, str, str], np.ndarray] = {}
    rows_exp10: list[dict[str, Any]] = []
    regime_counts: dict[str, dict[str, int]] = {}

    for idx_r, (reg_name, reg_exp_col, reg_vcol, reg_note) in enumerate(regime_specs, start=1):
        tr_r = time.perf_counter()
        if reg_name == "CONST_60":
            tr_df = normop_tr24
        elif reg_name == "EXP_TROUGH":
            tr_df = tr24_trough
        else:
            tr_df = p24_all[p24_all[reg_vcol] & p24_all["station_id"].isin(common_sids)].reset_index(drop=True)

        regime_counts[reg_name] = {
            "TR24_N": int(len(tr_df)),
            "TE25_N_valid": int(np.sum(m_te[reg_vcol])),
        }
        print(
            f"  [6-Regime {idx_r}/6] {reg_name:18s} | TR24_N={len(tr_df):,} | TE25_valid={regime_counts[reg_name]['TE25_N_valid']:,}",
            flush=True,
        )

        mods = eae.run_regime_models_for_side(
            reg_name, side, tr_df, normop_tr24, normop_te25,
            y_col, reg_exp_col, stn_raw, stn_24_base, unsup_24, ml_tuned,
            only_models=CHAMPION_TRAIN_SET,
        )
        fm_tr = m_tr[reg_vcol]
        fm_te = m_te[reg_vcol]

        for m_name in CHAMPION_4_REPORT:
            md = mods[m_name]
            p_tr_raw = md["pred_tr"]
            p_te_raw = md["pred_te"]
            p_tr_f5 = eae.apply_sre_filter_to_normop(
                normop_tr24, p24_all, p_tr_raw, fm_tr, y_col, reg_exp_col, stn_raw, "F5_Adaptive_HQ_PG", f5_params
            )
            p_te_f5 = eae.apply_sre_filter_to_normop(
                normop_te25, p25_all, p_te_raw, fm_te, y_col, reg_exp_col, stn_raw, "F5_Adaptive_HQ_PG", f5_params
            )

            for trk, p_tr_t, p_te_t in (("RAW", p_tr_raw, p_te_raw), ("Online_F5", p_tr_f5, p_te_f5)):
                eval_preds_tr[(m_name, reg_name, trk)] = p_tr_t
                eval_preds_te[(m_name, reg_name, trk)] = p_te_t

                y60_tr = np.clip(p_tr_t, 0.0, 500.0) * 60.0
                y60_te = np.clip(p_te_t, 0.0, 500.0) * 60.0

                def _cnt(yv: np.ndarray, pv: np.ndarray, mask: np.ndarray) -> tuple[float, float, float]:
                    ym, pm = yv[mask], pv[mask]
                    return (
                        float(np.mean((ym - pm) ** 2)),
                        float(np.mean(np.abs(ym - pm))),
                        safe_bias_pct(float(np.sum(pm)), float(np.sum(ym))),
                    )

                all_mse, all_mae, all_bias = _cnt(y_te, y60_te, m_te["valid_op"])
                all_r2 = 1.0 - float(np.sum((y_te - y60_te) ** 2)) / max(float(np.sum((y_te - y_te.mean()) ** 2)), 1e-12)
                tr_ge10_mse, _, tr_ge10_bias = _cnt(y_tr, y60_tr, m_tr["ge10"])
                te_ge10_mse, _, te_ge10_bias = _cnt(y_te, y60_te, m_te["ge10"])
                q1_ge10_mse, _, q1_ge10_bias = _cnt(y_te, y60_te, m_te["q1_ge10"])
                q24_ge10_mse, _, q24_ge10_bias = _cnt(y_te, y60_te, m_te["q2q4_ge10"])
                ge5_mse, _, ge5_bias = _cnt(y_te, y60_te, m_te["ge5"])
                bn_mse, _, bn_bias = _cnt(y_te, y60_te, m_te["bn_pk_ge5"])

                ratio_all = float(np.sum(y60_te)) / max(float(np.sum(y_te)), 1e-12)
                ratio_ge5 = float(np.sum(y60_te[m_te["ge5"]])) / max(float(np.sum(y_te[m_te["ge5"]])), 1e-12)

                rows_exp10.append({
                    "side": side,
                    "model": m_name,
                    "exposure_regime": reg_name,
                    "track": trk,
                    "K": int(md["K"]),
                    "G": int(md["G"]),
                    "TR24_N_train": int(len(tr_df)),
                    "TE25_N_valid_regime": int(np.sum(m_te[reg_vcol])),
                    "AllOp_MSE_Y": all_mse,
                    "AllOp_MAE_Y": all_mae,
                    "AllOp_R2_Y": all_r2,
                    "AllOp_Bias_Y_pct": all_bias,
                    "TR24_Ge10_Bias_pct": tr_ge10_bias,
                    "TR24_Ge10_MSE_Y": tr_ge10_mse,
                    "TE25_Ge10_Bias_pct": te_ge10_bias,
                    "TE25_Ge10_MSE_Y": te_ge10_mse,
                    "TE25_Q1_Ge10_Bias_pct": q1_ge10_bias,
                    "TE25_Q1_Ge10_MSE_Y": q1_ge10_mse,
                    "TE25_Q2Q4_Ge10_Bias_pct": q24_ge10_bias,
                    "TE25_Q2Q4_Ge10_MSE_Y": q24_ge10_mse,
                    "TE25_Ge5_Bias_pct": ge5_bias,
                    "TE25_Ge5_MSE_Y": ge5_mse,
                    "TE25_Bottleneck_Peak_Ge5_Bias_pct": bn_bias,
                    "TE25_Bottleneck_Peak_Ge5_MSE_Y": bn_mse,
                    "EmptyOnly_wRMSE": compute_wrmse(normop_te25, p_te_t, y_col, "exp_empty_only_rent", m_te["valid_empty_rent"]),
                    "LowCap1_wRMSE": compute_wrmse(normop_te25, p_te_t, y_col, "exp_low_cap1_rent", m_te["valid_low_cap1_rent"]),
                    "LowCap2_wRMSE": compute_wrmse(normop_te25, p_te_t, y_col, "exp_low_cap2_rent", m_te["valid_low_cap2_rent"]),
                    "Causal72h_wRMSE": compute_wrmse(normop_te25, p_te_t, y_col, "exp_causal_past72h_rent", m_te["valid_causal_past72h_rent"]),
                    "Trough_wRMSE": compute_wrmse(normop_te25, p_te_t, y_col, "exp_rent_eff", m_te["valid_rent"]),
                    "DM_z_AllOpMSE_vs_CONST60": np.nan,
                    "DM_p_AllOpMSE_vs_CONST60": np.nan,
                    "DM_z_Ge5MSE_vs_CONST60": np.nan,
                    "DM_p_Ge5MSE_vs_CONST60": np.nan,
                    "DM_z_EmptyRate_vs_CONST60": np.nan,
                    "DM_p_EmptyRate_vs_CONST60": np.nan,
                    "DM_z_AllOpMSE_vs_TROUGH": np.nan,
                    "DM_p_AllOpMSE_vs_TROUGH": np.nan,
                    "DM_z_Ge5MSE_vs_TROUGH": np.nan,
                    "DM_p_Ge5MSE_vs_TROUGH": np.nan,
                    "DM_z_EmptyRate_vs_TROUGH": np.nan,
                    "DM_p_EmptyRate_vs_TROUGH": np.nan,
                    "ExAnte_Ratio_AllOp": ratio_all,
                    "ExAnte_Ratio_Ge5": ratio_ge5,
                    "ExAnte_Pass_Bool": bool(ratio_all >= 1.0),
                    "regime_note": reg_note,
                })

        print(f"    completed {reg_name} in {time.perf_counter() - tr_r:.1f}s", flush=True)

    # Compute paired Daily DM HAC z-stats vs CONST_60 and vs EXP_TROUGH
    te_empty_sub = normop_te25.iloc[np.flatnonzero(m_te["valid_empty_rent"])]
    for row in rows_exp10:
        m_n, r_n, t_n = row["model"], row["exposure_regime"], row["track"]
        p_cand = eval_preds_te[(m_n, r_n, t_n)]

        for ref_reg, suf in (("CONST_60", "CONST60"), ("EXP_TROUGH", "TROUGH")):
            if r_n == ref_reg:
                row[f"DM_z_AllOpMSE_vs_{suf}"] = 0.0
                row[f"DM_p_AllOpMSE_vs_{suf}"] = 1.0
                row[f"DM_z_Ge5MSE_vs_{suf}"] = 0.0
                row[f"DM_p_Ge5MSE_vs_{suf}"] = 1.0
                row[f"DM_z_EmptyRate_vs_{suf}"] = 0.0
                row[f"DM_p_EmptyRate_vs_{suf}"] = 1.0
            else:
                p_ref = eval_preds_te[(m_n, ref_reg, t_n)]
                z_a, p_a = eae.dm_daily_count_mse(dates_te, y_te, p_cand * 60.0, p_ref * 60.0, m_te["valid_op"])
                z_g, p_g = eae.dm_daily_count_mse(dates_te, y_te, p_cand * 60.0, p_ref * 60.0, m_te["ge5"])
                z_e, p_e = cml.diebold_mariano_daily_hac(
                    te_empty_sub, y_col, "exp_empty_only_rent",
                    p_cand[m_te["valid_empty_rent"]], p_ref[m_te["valid_empty_rent"]],
                )
                row[f"DM_z_AllOpMSE_vs_{suf}"] = z_a
                row[f"DM_p_AllOpMSE_vs_{suf}"] = p_a
                row[f"DM_z_Ge5MSE_vs_{suf}"] = z_g
                row[f"DM_p_Ge5MSE_vs_{suf}"] = p_g
                row[f"DM_z_EmptyRate_vs_{suf}"] = z_e
                row[f"DM_p_EmptyRate_vs_{suf}"] = p_e

    df_exp10 = pd.DataFrame(rows_exp10)

    # -------------------------------------------------------------------------
    # Build exp_10b_6regime_bottleneck_and_ode.csv (P3+F5 & M17+F5 across 6 regimes)
    # -------------------------------------------------------------------------
    print("  Building exp_10b (Top-15 bottlenecks, 7 Hero Phantom Hubs, & Ch.3 Kolmogorov ODE)...", flush=True)
    # Load locked Return Y- 2025 predictions directly from exp_06_train_test_predictions_key.parquet (zero Return refitting!)
    e6_ret = pd.read_parquet(
        EXP_DIR / "exp_06_train_test_predictions_key.parquet",
        columns=[
            "split", "side", "station_id", "date", "hour",
            "pred60_P3F5_CONST60", "pred60_P3F5_EMPTY",
            "pred60_M17C14_CONST60", "pred60_M17C14_TROUGH",
        ],
    )
    e6_ret = e6_ret[(e6_ret["split"] == "TEST_2025") & (e6_ret["side"] == "Return Y-")].reset_index(drop=True)
    # Align strictly by (station_id, date, hour) onto normop_te25
    key_df = normop_te25[["station_id", "date", "hour"]].copy()
    ret_aligned = key_df.merge(
        e6_ret[["station_id", "date", "hour", "pred60_P3F5_CONST60", "pred60_P3F5_EMPTY", "pred60_M17C14_CONST60", "pred60_M17C14_TROUGH"]],
        on=["station_id", "date", "hour"],
        how="left",
        validate="one_to_one",
    )
    assert ret_aligned["pred60_P3F5_EMPTY"].notna().all(), "Alignment failure against exp_06 Return Y-!"

    ret_mu_map = {
        ("P3_LowRank2_NoPol", "CONST_60"): (ret_aligned["pred60_P3F5_CONST60"].to_numpy(dtype=np.float64), "exp_06_P3F5_Return_CONST60"),
        ("P3_LowRank2_NoPol", "EXP"): (ret_aligned["pred60_P3F5_EMPTY"].to_numpy(dtype=np.float64), "exp_06_P3F5_Return_TROUGH_eq_EMPTY"),
        ("M17_GeoBlend_Ensemble", "CONST_60"): (ret_aligned["pred60_M17C14_CONST60"].to_numpy(dtype=np.float64), "exp_06_M17C14_Return_CONST60"),
        ("M17_GeoBlend_Ensemble", "EXP"): (ret_aligned["pred60_M17C14_TROUGH"].to_numpy(dtype=np.float64), "exp_06_M17C14_Return_TROUGH"),
    }

    rows_10b: list[dict[str, Any]] = []
    tb_te = normop_te25["trough_bikes"].to_numpy(dtype=np.float64)
    er_ret_te = normop_te25["exp_ret_eff"].to_numpy(dtype=np.float64)
    y_ret_te = normop_te25["y_ret"].to_numpy(dtype=np.float64)
    wd_te = normop_te25["weekday"].to_numpy() == 1
    hr_te = normop_te25["hour"].to_numpy()
    sid_te = normop_te25["station_id"].to_numpy()

    ode_models = ["P3_LowRank2_NoPol", "M17_GeoBlend_Ensemble"]

    # Helper to solve 1 ODE station-window
    def _eval_ode_window(
        base_m: np.ndarray,
        C_i: int,
        m_name: str,
        reg_n: str,
    ) -> dict[str, Any]:
        unc_r_m = base_m & (tb_te >= 5.0)
        unc_f_m = base_m & (er_ret_te == 60.0)
        if int(np.sum(unc_r_m)) < 5 or int(np.sum(unc_f_m)) < 5:
            return {"valid": False}
        lam_true = float(np.mean(y_te[unc_r_m]))
        mu_true = float(np.mean(y_ret_te[unc_f_m]))
        true_q = eae.solve_birth_death_udf_1h(lam_true, mu_true, C_i)
        l_orc = true_q["l_star"]
        u_orc = float(true_q["U"][l_orc])

        if reg_n == "Oracle_True_Uncensored":
            lam_plan, mu_plan, ret_src = lam_true, mu_true, "Oracle_Uncensored"
        else:
            lam_plan = float(np.mean(eval_preds_te[(m_name, reg_n, "Online_F5")][base_m] * 60.0))
            ret_key = (m_name, "CONST_60" if reg_n == "CONST_60" else "EXP")
            mu_arr, ret_src = ret_mu_map[ret_key]
            mu_plan = float(np.mean(mu_arr[base_m]))

        plan_q = eae.solve_birth_death_udf_1h(lam_plan, mu_plan, C_i)
        l_plan = plan_q["l_star"]
        u_real = float(true_q["U"][l_plan])
        regret = u_real - u_orc
        sl_real = (1.0 - u_real / max(lam_true + mu_true, 1e-6)) * 100.0
        return {
            "valid": True,
            "return_rate_source": ret_src,
            "true_lam_rent_h": lam_true,
            "true_mu_ret_h": mu_true,
            "plan_lam_rent_h": lam_plan,
            "plan_mu_ret_h": mu_plan,
            "oracle_l_star": l_orc,
            "plan_l_star": l_plan,
            "stock_error_bikes": l_plan - l_orc,
            "abs_stock_error_bikes": abs(l_plan - l_orc),
            "realized_unmet_rent_h": float(true_q["F"][l_plan]),
            "realized_unmet_ret_h": float(true_q["G"][l_plan]),
            "realized_total_unmet_h": u_real,
            "regret_vs_oracle_h": regret,
            "realized_type2_SL_pct": sl_real,
        }

    # --- Scope 1 & 3: Top-15 Rent Bottlenecks Aggregate + Per-Station ODE ---
    for m_name in ode_models:
        for reg_n in ["Oracle_True_Uncensored"] + REGIME_ORDER:
            # Per-station ODE across Top-15 Rent Bottlenecks x (AM 08-10, PM 17-19)
            sw_records = []
            for sid in top15_sids:
                C_i = int(cap_map.get(sid, 30))
                for win_lbl, hrs in (("AM_Peak_08_10", [8, 9, 10]), ("PM_Peak_17_19", [17, 18, 19])):
                    bm = (sid_te == sid) & wd_te & np.isin(hr_te, hrs)
                    # Require >= 10 uncensored hours matching exp_03 exactly
                    if int(np.sum(bm & (tb_te >= 5.0))) < 10 or int(np.sum(bm & (er_ret_te == 60.0))) < 10:
                        continue
                    ode_res = _eval_ode_window(bm, C_i, m_name, reg_n)
                    if not ode_res["valid"]:
                        continue
                    sw_records.append(ode_res)
                    if m_name == "P3_LowRank2_NoPol":
                        # Save per-station ODE rows for P3+F5 for full transparency & distribution plots
                        u_m = bm & (tb_te >= 5.0)
                        ph_m = bm & (tb_te >= 1.0) & (tb_te <= 2.0)
                        e0_m = bm & (tb_te == 0.0)
                        p60 = (
                            np.full(len(normop_te25), ode_res["true_lam_rent_h"])
                            if reg_n == "Oracle_True_Uncensored"
                            else eval_preds_te[(m_name, reg_n, "Online_F5")] * 60.0
                        )
                        u_obs = float(np.mean(y_te[u_m]))
                        u_pred = float(np.mean(p60[u_m]))
                        ph_pred = float(np.mean(p60[ph_m])) if np.any(ph_m) else np.nan
                        rows_10b.append({
                            "eval_scope": "Top15_PerStation_ODE",
                            "model": m_name,
                            "track": "Online_F5" if reg_n != "Oracle_True_Uncensored" else "Oracle",
                            "exposure_regime": reg_n,
                            "station_id": sid,
                            "station_name_zh": zh_map.get(sid, sid),
                            "station_name_short": short_map.get(sid, sid),
                            "peak_window": win_lbl,
                            "BikesCapacity_C": C_i,
                            "Uncens_Ge5_N": int(np.sum(u_m)),
                            "Uncens_Ge5_Obs_Mean_Y": u_obs,
                            "Uncens_Ge5_Pred60_Mean": u_pred,
                            "Uncens_Ge5_Bias_pct": safe_bias_pct(float(np.sum(p60[u_m])), float(np.sum(y_te[u_m]))),
                            "Uncens_Ge5_MSE_Y": float(np.mean((y_te[u_m] - p60[u_m]) ** 2)),
                            "Phantom_1to2_N": int(np.sum(ph_m)),
                            "Phantom_1to2_Obs_Mean_Y": float(np.mean(y_te[ph_m])) if np.any(ph_m) else np.nan,
                            "Phantom_1to2_Pred60_Mean": ph_pred,
                            "Phantom_1to2_Pred_vs_Uncens_Ratio": (ph_pred / u_obs) if (np.isfinite(ph_pred) and u_obs > 0.0) else np.nan,
                            "Empty_0_N": int(np.sum(e0_m)),
                            "Empty_0_Obs_Mean_Y": float(np.mean(y_te[e0_m])) if np.any(e0_m) else np.nan,
                            "Empty_0_Pred60_Mean": float(np.mean(p60[e0_m])) if np.any(e0_m) else np.nan,
                            "ODE_N_StationWindows": 1,
                            "true_lam_rent_h": ode_res["true_lam_rent_h"],
                            "true_mu_ret_h": ode_res["true_mu_ret_h"],
                            "plan_lam_rent_h": ode_res["plan_lam_rent_h"],
                            "plan_mu_ret_h": ode_res["plan_mu_ret_h"],
                            "oracle_l_star": ode_res["oracle_l_star"],
                            "plan_l_star": ode_res["plan_l_star"],
                            "stock_error_bikes": ode_res["stock_error_bikes"],
                            "abs_stock_error_bikes": ode_res["abs_stock_error_bikes"],
                            "realized_total_unmet_h": ode_res["realized_total_unmet_h"],
                            "regret_vs_oracle_h": ode_res["regret_vs_oracle_h"],
                            "realized_type2_SL_pct": ode_res["realized_type2_SL_pct"],
                            "return_rate_source": ode_res["return_rate_source"],
                        })

            # Top-15 Aggregate row
            u_m = m_te["bn_pk_ge5"]
            ph_m = m_te["bn_pk_phantom12"]
            e0_m = m_te["bn_pk_empty0"]
            if reg_n == "Oracle_True_Uncensored":
                u_obs = float(np.mean(y_te[u_m]))
                u_pred, u_bias, u_mse = u_obs, 0.0, 0.0
                ph_pred, ph_ratio = np.nan, np.nan
                e0_pred = np.nan
            else:
                p60 = eval_preds_te[(m_name, reg_n, "Online_F5")] * 60.0
                u_obs = float(np.mean(y_te[u_m]))
                u_pred = float(np.mean(p60[u_m]))
                u_bias = safe_bias_pct(float(np.sum(p60[u_m])), float(np.sum(y_te[u_m])))
                u_mse = float(np.mean((y_te[u_m] - p60[u_m]) ** 2))
                ph_pred = float(np.mean(p60[ph_m])) if np.any(ph_m) else np.nan
                ph_ratio = (ph_pred / u_obs) if (np.isfinite(ph_pred) and u_obs > 0.0) else np.nan
                e0_pred = float(np.mean(p60[e0_m])) if np.any(e0_m) else np.nan

            rows_10b.append({
                "eval_scope": "Top15_Bottleneck_Aggregate",
                "model": m_name,
                "track": "Online_F5" if reg_n != "Oracle_True_Uncensored" else "Oracle",
                "exposure_regime": reg_n,
                "station_id": "TOP15_RENT_AGG",
                "station_name_zh": "Top-15 Rent Bottlenecks (2024 Peak Censoring)",
                "station_name_short": "Top-15 Rent Bottlenecks",
                "peak_window": "AM_08_10_&_PM_17_19",
                "BikesCapacity_C": int(round(np.mean([cap_map.get(s, 30) for s in top15_sids]))),
                "Uncens_Ge5_N": int(np.sum(u_m)),
                "Uncens_Ge5_Obs_Mean_Y": u_obs,
                "Uncens_Ge5_Pred60_Mean": u_pred,
                "Uncens_Ge5_Bias_pct": u_bias,
                "Uncens_Ge5_MSE_Y": u_mse,
                "Phantom_1to2_N": int(np.sum(ph_m)),
                "Phantom_1to2_Obs_Mean_Y": float(np.mean(y_te[ph_m])) if np.any(ph_m) else np.nan,
                "Phantom_1to2_Pred60_Mean": ph_pred,
                "Phantom_1to2_Pred_vs_Uncens_Ratio": ph_ratio,
                "Empty_0_N": int(np.sum(e0_m)),
                "Empty_0_Obs_Mean_Y": float(np.mean(y_te[e0_m])) if np.any(e0_m) else np.nan,
                "Empty_0_Pred60_Mean": e0_pred,
                "ODE_N_StationWindows": len(sw_records),
                "true_lam_rent_h": float(np.mean([r["true_lam_rent_h"] for r in sw_records])),
                "true_mu_ret_h": float(np.mean([r["true_mu_ret_h"] for r in sw_records])),
                "plan_lam_rent_h": float(np.mean([r["plan_lam_rent_h"] for r in sw_records])),
                "plan_mu_ret_h": float(np.mean([r["plan_mu_ret_h"] for r in sw_records])),
                "oracle_l_star": float(np.mean([r["oracle_l_star"] for r in sw_records])),
                "plan_l_star": float(np.mean([r["plan_l_star"] for r in sw_records])),
                "stock_error_bikes": float(np.mean([r["stock_error_bikes"] for r in sw_records])),
                "abs_stock_error_bikes": float(np.mean([r["abs_stock_error_bikes"] for r in sw_records])),
                "realized_total_unmet_h": float(np.mean([r["realized_total_unmet_h"] for r in sw_records])),
                "regret_vs_oracle_h": float(np.mean([r["regret_vs_oracle_h"] for r in sw_records])),
                "realized_type2_SL_pct": float(np.mean([r["realized_type2_SL_pct"] for r in sw_records])),
                "return_rate_source": sw_records[0]["return_rate_source"] if sw_records else "",
            })

    # --- Scope 2: 7 Named Phantom-Empty Hero Hubs ---
    for sid, short_lbl, win_lbl, hrs in HERO_HUB_WINDOWS:
        C_i = int(cap_map.get(sid, 30))
        bm = (sid_te == sid) & wd_te & np.isin(hr_te, hrs)
        u_m = bm & (tb_te >= 5.0)
        ph_m = bm & (tb_te >= 1.0) & (tb_te <= 2.0)
        e0_m = bm & (tb_te == 0.0)
        u_obs = float(np.mean(y_te[u_m])) if np.any(u_m) else np.nan

        for m_name in ode_models:
            for reg_n in ["Oracle_True_Uncensored"] + REGIME_ORDER:
                ode_res = _eval_ode_window(bm, C_i, m_name, reg_n)
                if reg_n == "Oracle_True_Uncensored":
                    u_pred, u_bias, u_mse = u_obs, 0.0, 0.0
                    ph_pred, ph_ratio, e0_pred = np.nan, np.nan, np.nan
                else:
                    p60 = eval_preds_te[(m_name, reg_n, "Online_F5")] * 60.0
                    u_pred = float(np.mean(p60[u_m])) if np.any(u_m) else np.nan
                    u_bias = safe_bias_pct(float(np.sum(p60[u_m])), float(np.sum(y_te[u_m]))) if np.any(u_m) else np.nan
                    u_mse = float(np.mean((y_te[u_m] - p60[u_m]) ** 2)) if np.any(u_m) else np.nan
                    ph_pred = float(np.mean(p60[ph_m])) if np.any(ph_m) else np.nan
                    ph_ratio = (ph_pred / u_obs) if (np.isfinite(ph_pred) and np.isfinite(u_obs) and u_obs > 0.0) else np.nan
                    e0_pred = float(np.mean(p60[e0_m])) if np.any(e0_m) else np.nan

                rows_10b.append({
                    "eval_scope": "Hero_Phantom_Hub_Peak",
                    "model": m_name,
                    "track": "Online_F5" if reg_n != "Oracle_True_Uncensored" else "Oracle",
                    "exposure_regime": reg_n,
                    "station_id": sid,
                    "station_name_zh": zh_map.get(sid, short_lbl),
                    "station_name_short": short_lbl,
                    "peak_window": win_lbl,
                    "BikesCapacity_C": C_i,
                    "Uncens_Ge5_N": int(np.sum(u_m)),
                    "Uncens_Ge5_Obs_Mean_Y": u_obs,
                    "Uncens_Ge5_Pred60_Mean": u_pred,
                    "Uncens_Ge5_Bias_pct": u_bias,
                    "Uncens_Ge5_MSE_Y": u_mse,
                    "Phantom_1to2_N": int(np.sum(ph_m)),
                    "Phantom_1to2_Obs_Mean_Y": float(np.mean(y_te[ph_m])) if np.any(ph_m) else np.nan,
                    "Phantom_1to2_Pred60_Mean": ph_pred,
                    "Phantom_1to2_Pred_vs_Uncens_Ratio": ph_ratio,
                    "Empty_0_N": int(np.sum(e0_m)),
                    "Empty_0_Obs_Mean_Y": float(np.mean(y_te[e0_m])) if np.any(e0_m) else np.nan,
                    "Empty_0_Pred60_Mean": e0_pred,
                    "ODE_N_StationWindows": 1 if ode_res["valid"] else 0,
                    "true_lam_rent_h": ode_res.get("true_lam_rent_h", np.nan),
                    "true_mu_ret_h": ode_res.get("true_mu_ret_h", np.nan),
                    "plan_lam_rent_h": ode_res.get("plan_lam_rent_h", np.nan),
                    "plan_mu_ret_h": ode_res.get("plan_mu_ret_h", np.nan),
                    "oracle_l_star": ode_res.get("oracle_l_star", np.nan),
                    "plan_l_star": ode_res.get("plan_l_star", np.nan),
                    "stock_error_bikes": ode_res.get("stock_error_bikes", np.nan),
                    "abs_stock_error_bikes": ode_res.get("abs_stock_error_bikes", np.nan),
                    "realized_total_unmet_h": ode_res.get("realized_total_unmet_h", np.nan),
                    "regret_vs_oracle_h": ode_res.get("regret_vs_oracle_h", np.nan),
                    "realized_type2_SL_pct": ode_res.get("realized_type2_SL_pct", np.nan),
                    "return_rate_source": ode_res.get("return_rate_source", ""),
                })

    df_exp10b = pd.DataFrame(rows_10b)
    return df_exp10, df_exp10b, {"regime_counts": regime_counts, "top15_sids": top15_sids}


# ---------------------------------------------------------------------------
# Parity & Sanity Verification Against Locked Round 8 exp_01
# ---------------------------------------------------------------------------

def verify_parity_with_exp01(df_exp10: pd.DataFrame) -> float:
    exp01 = pd.read_csv(EXP_DIR / "exp_01_all_models_4arenas_2025_oos.csv")
    e1 = exp01[
        (exp01["side"] == "Rent Y+")
        & exp01["model"].isin(CHAMPION_4_REPORT)
        & exp01["exposure_regime"].isin(["CONST_60", "EXP_EMPTY_ONLY", "EXP_TROUGH"])
        & exp01["track"].isin(["RAW", "Online_F5"])
    ].copy()
    m = df_exp10.merge(
        e1,
        on=["side", "model", "exposure_regime", "track"],
        how="inner",
        suffixes=("_new", "_e01"),
    )
    assert len(m) == 24, f"Expected 24 parity rows against exp_01, got {len(m)}!"
    check_pairs = [
        ("AllOp_MSE_Y", "TE25_AllOp_MSE_Y"),
        ("AllOp_Bias_Y_pct", "TE25_AllOp_Bias_Y_pct"),
        ("TE25_Ge5_MSE_Y", "TE25_Uncens_MSE_Y"),
        ("TE25_Ge5_Bias_pct", "TE25_Uncens_Bias_pct"),
        ("TE25_Ge10_MSE_Y", "TE25_Uncens_T10_MSE_Y"),
        ("TE25_Ge10_Bias_pct", "TE25_Uncens_T10_Bias_pct"),
        ("EmptyOnly_wRMSE", "TE25_EmptyOnly_wRMSE"),
        ("Trough_wRMSE", "TE25_Trough_wRMSE"),
    ]
    max_diff = 0.0
    for c_new, c_e01 in check_pairs:
        d = float(np.max(np.abs(m[c_new].to_numpy() - m[c_e01].to_numpy())))
        max_diff = max(max_diff, d)
        print(f"    [PARITY] {c_new:22s} vs {c_e01:26s}: max|diff| = {d:.3e}")
    assert max_diff < 1e-4, f"Parity breach against refreshed exp_01: max|diff| = {max_diff:.3e}"
    return max_diff


# ---------------------------------------------------------------------------
# Master Pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    t0 = time.perf_counter()
    print("=== Deep-Dive Phantom-Empty Forensics & 6-Regime Exposure Benchmark (Mission #60) ===", flush=True)

    zh_map, short_map, cap_map = load_station_names_and_capacity()
    print(f"Loaded {len(zh_map)} unique StationIDs from stations_in_field.csv & {len(cap_map)} 2024 capacities.", flush=True)

    panel = pd.read_parquet(TEST_DIR / "derived_data" / "panel_minute_floored_2024_2025.parquet")
    panel = lab.augment_causal_weather(panel)
    panel = cml._add_diurnal_harmonics(panel)
    stn_raw = pd.read_csv(TEST_DIR / "derived_data" / "station_continuous_features.csv", dtype={"station_id": str})

    normop_flag = panel["is_full_normal_op"] & (~panel["is_tdx_blackout"]) & panel["has_complete_weather"]
    panel["valid_op"] = normop_flag
    common_sids = set(panel[(panel["year"] == 2024) & panel["valid_rent"]]["station_id"].unique())
    panel_common = panel[panel["station_id"].isin(common_sids)].copy()
    print(
        f"Loaded panel: total unique stations={panel['station_id'].nunique()}, "
        f"common 2024-active stations={len(common_sids)}, panel rows={len(panel):,}.",
        flush=True,
    )

    # 1. exp_07: Doob-Meyer Look-Ahead Deletion Bias Proof
    t1 = time.perf_counter()
    print("\n[1/4] Computing exp_07_lookahead_bias_proof.csv (100k MC + Empirical Non-Empty Ge10 + ExpZero)...", flush=True)
    df_07 = build_exp07_lookahead_bias_proof(panel_common)
    df_07.to_csv(EXP_DIR / "exp_07_lookahead_bias_proof.csv", index=False)
    print(f"  Saved exp_07 ({len(df_07)} rows) in {time.perf_counter() - t1:.1f}s.", flush=True)

    # 2. exp_08: 3-Condition Protocol (Conditions 1 & 2)
    t2 = time.perf_counter()
    print("\n[2/4] Computing exp_08_3cond_phantom_empty_cliff.csv (5 regimes x Cond 1 & Cond 2)...", flush=True)
    df_08 = build_exp08_phantom_empty_cliff(panel_common)
    df_08.to_csv(EXP_DIR / "exp_08_3cond_phantom_empty_cliff.csv", index=False)
    print(f"  Saved exp_08 ({len(df_08)} rows) in {time.perf_counter() - t2:.1f}s.", flush=True)

    # 3. exp_09: 3-Condition Protocol (Condition 3 Recurrence)
    t3 = time.perf_counter()
    print("\n[3/4] Computing exp_09_3cond_station_peak_recurrence.csv (2024 & 2025 Q1 Sem-Weekday Peaks)...", flush=True)
    df_09 = build_exp09_station_peak_recurrence(panel_common, zh_map, short_map, cap_map)
    df_09.to_csv(EXP_DIR / "exp_09_3cond_station_peak_recurrence.csv", index=False)
    n_hot24 = int(df_09[(df_09["period"] == "2024_SemWeekday_Peak") & df_09["is_hot_bottleneck"]].shape[0])
    n_ph24 = int(df_09[(df_09["period"] == "2024_SemWeekday_Peak") & (df_09["classification"] == "Phantom_Empty_Bottleneck")].shape[0])
    print(f"  Saved exp_09 ({len(df_09)} rows; 2024 hot bottlenecks={n_hot24}, Phantom_Empty_Bottleneck={n_ph24}) in {time.perf_counter() - t3:.1f}s.", flush=True)

    # 4. exp_10 & exp_10b: 6-Regime Rent Exposure Benchmark + Bottleneck & Kolmogorov ODE
    t4 = time.perf_counter()
    print("\n[4/4] Running 6-Regime Rent Exposure Benchmark across 4 Champion Models (RAW + Online_F5)...", flush=True)
    df_10, df_10b, meta = run_6regime_rent_benchmark(panel, stn_raw, zh_map, short_map, cap_map)
    df_10.to_csv(EXP_DIR / "exp_10_6regime_comparison_2025_oos.csv", index=False)
    df_10b.to_csv(EXP_DIR / "exp_10b_6regime_bottleneck_and_ode.csv", index=False)
    print(f"  Saved exp_10 ({len(df_10)} rows) & exp_10b ({len(df_10b)} rows) in {time.perf_counter() - t4:.1f}s.", flush=True)

    # Strict Parity Audit against locked Round 8 exp_01
    print("\n[AUDIT] Verifying bit-for-bit parity on CONST_60 / EXP_EMPTY_ONLY / EXP_TROUGH vs exp_01...", flush=True)
    max_diff = verify_parity_with_exp01(df_10)
    print(f"  Overall max|diff| across 24 overlapping (model, regime, track) rows = {max_diff:.3e}", flush=True)

    # Quick headline printout for immediate inspection
    print("\n=== HEADLINE P3+F5 6-REGIME RENT Y+ TABLE (2025 OOS) ===", flush=True)
    p3 = df_10[(df_10["model"] == "P3_LowRank2_NoPol") & (df_10["track"] == "Online_F5")]
    cols_show = [
        "exposure_regime", "AllOp_MSE_Y", "AllOp_Bias_Y_pct",
        "TE25_Q1_Ge10_Bias_pct", "TE25_Q2Q4_Ge10_Bias_pct", "TE25_Ge5_Bias_pct",
        "TE25_Bottleneck_Peak_Ge5_Bias_pct", "EmptyOnly_wRMSE", "LowCap1_wRMSE", "LowCap2_wRMSE", "Trough_wRMSE",
    ]
    print(p3[cols_show].to_string(index=False), flush=True)

    print("\n=== HEADLINE TOP-15 BOTTLENECK + KOLMOGOROV ODE (P3+F5, 6 REGIMES) ===", flush=True)
    agg = df_10b[(df_10b["eval_scope"] == "Top15_Bottleneck_Aggregate") & (df_10b["model"] == "P3_LowRank2_NoPol")]
    print(agg[[
        "exposure_regime", "Uncens_Ge5_Bias_pct", "Uncens_Ge5_MSE_Y",
        "Phantom_1to2_Pred_vs_Uncens_Ratio", "abs_stock_error_bikes",
        "stock_error_bikes", "regret_vs_oracle_h", "realized_type2_SL_pct",
    ]].to_string(index=False), flush=True)

    print(f"\nALL MISSION #60 ADD-ON ARTIFACTS COMPLETE in {time.perf_counter() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()

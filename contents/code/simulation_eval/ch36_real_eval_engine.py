"""
Chapter 3.6 Real-Data Non-Circular Evaluation & Exposure-Time Arbiter (Stage 1).

Strictly 100% REAL 2024-2025 Data ONLY (zero synthetic simulation; Stage 2 adversarial
simulator is specified in CH36_STAGE2_SIMULATOR_BLUEPRINT.md).

Strict Boundaries:
  - READ-ONLY on econ-5166-student-kit/, nb_demand_regression/, matrix/, queue_allocation/.
  - ZERO hardcoded absolute home paths (all paths strictly portable relative to __file__).
  - ZERO 2025 leakage (bottleneck rankings, NB2 alphas, beta_liang, and EXP_CAUSAL_PAST72H
    models trained strictly on 2024; rolling past-72h floor strictly F_{s-}-predictable).
  - Pure User Regret objective (ZERO truck/vendor cost).

Outputs:
  outputs_eval_baseline/:
    - eval_baseline_policy_scoreboard.csv
    - eval_baseline_matched_supply_summary.csv
    - eval_baseline_summary.json
  test/outputs_eval_benchmark/:
    - eval_01_truck_surge_natural_exp.csv
    - eval_02_matched_peak_supply_audit.csv
    - eval_03_raw_tdx_prezero_trajectory.csv
    - eval_04_policy_scoreboard_2025_real.csv
    - eval_05_exposure_ablation_ch36_score.csv
    - eval_summary.json  (Master verified manifest + SHA-256 hashes)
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

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)


# ---------------------------------------------------------------------------
# Portable Relative Path Discovery (ZERO hardcoded home paths)
# ---------------------------------------------------------------------------

SIM_DIR = Path(__file__).resolve().parent
CODE_DIR = SIM_DIR.parent
CONTENTS_DIR = CODE_DIR.parent
PROPOSAL_DIR = CONTENTS_DIR.parent
PROJECT_DIR = PROPOSAL_DIR.parent
NTU_ROOT = PROJECT_DIR.parent.parent.parent

KIT_PROC = NTU_ROOT / "econ-5166-student-kit" / "data" / "processed"
NB_DIR = CODE_DIR / "nb_demand_regression"
NB_TEST_DIR = NB_DIR / "test"
NB_OUT_DIR = NB_TEST_DIR / "outputs_benchmark"
EXP_DIR = NB_OUT_DIR / "exposure_artifacts"
SHOCK_DIR = NB_OUT_DIR / "shock_artifacts"
ML_DIR = NB_OUT_DIR / "ml_artifacts"

QUEUE_DIR = CODE_DIR / "queue_allocation"
QUEUE_BASE_DIR = QUEUE_DIR / "outputs_queue_baseline"
QUEUE_BENCH_DIR = QUEUE_DIR / "test" / "outputs_queue_benchmark"

BASE_OUT = SIM_DIR / "outputs_eval_baseline"
BENCH_OUT = SIM_DIR / "test" / "outputs_eval_benchmark"
BASE_OUT.mkdir(parents=True, exist_ok=True)
BENCH_OUT.mkdir(parents=True, exist_ok=True)

for _p in (str(QUEUE_DIR), str(NB_TEST_DIR), str(NB_OUT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import waterlevel_allocation_api as api  # noqa: E402
import benchmark_engine as be  # noqa: E402
import course_ml_engine as cml  # noqa: E402
import exposure_ablation_engine as eae  # noqa: E402
import swarm_component_lab as lab  # noqa: E402


REG_KEY_LIST = ["base_normal", "heavy_rain", "exam_week", "tier1_event", "cold_start_14d"]
PEAK_HOURS_SURGE = [7, 8, 9, 10, 12, 16, 17, 18, 19, 20]
PEAK_HOURS_MATCH = [7, 8, 9, 10, 12, 16, 17, 18, 19]
PEAK_HOURS_TRIGGER = [7, 12, 16]


# ---------------------------------------------------------------------------
# Statistical & Integrity Helpers
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_bias_pct(pred_sum: float, obs_sum: float) -> float:
    return ((pred_sum / obs_sum) - 1.0) * 100.0 if obs_sum > 0.0 else np.nan


def paired_tests_vs_ref(loss_cand: np.ndarray, loss_ref: np.ndarray) -> tuple[float, float, float]:
    """Return (paired_t_stat, paired_t_p, wilcoxon_p) for d = loss_cand - loss_ref (neg => cand better)."""
    d = np.asarray(loss_cand, dtype=np.float64) - np.asarray(loss_ref, dtype=np.float64)
    d = d[np.isfinite(d)]
    n = d.shape[0]
    if n < 3:
        return np.nan, np.nan, np.nan
    sd = float(np.std(d, ddof=1))
    if sd <= 1e-15:
        return 0.0, 1.0, 1.0
    t_stat = float(np.mean(d) / (sd / math.sqrt(n)))
    p_t = float(2.0 * stats.t.sf(abs(t_stat), df=n - 1))
    nz = d[np.abs(d) > 1e-15]
    if nz.shape[0] < 3:
        p_w = 1.0
    else:
        try:
            _, p_w = stats.wilcoxon(nz, alternative="two-sided")
            p_w = float(p_w)
        except Exception:
            p_w = np.nan
    return t_stat, p_t, p_w


def dm_daily_hac(dates: np.ndarray, loss_cand: np.ndarray, loss_ref: np.ndarray, max_lag: int = 7) -> tuple[float, float]:
    """Daily paired Diebold-Mariano Newey-West HAC test on loss_cand - loss_ref (neg z => cand better)."""
    df_d = (
        pd.DataFrame({"date": dates, "d": np.asarray(loss_cand, dtype=np.float64) - np.asarray(loss_ref, dtype=np.float64)})
        .groupby("date", sort=True)["d"]
        .mean()
    )
    diff = df_d.to_numpy(dtype=np.float64)
    diff = diff[np.isfinite(diff)]
    T = diff.shape[0]
    if T < 5:
        return np.nan, np.nan
    dm_mean = float(np.mean(diff))
    dc = diff - dm_mean
    gamma0 = float(np.dot(dc, dc) / T)
    L = min(max_lag, max(1, int(round(T ** (1.0 / 3.0)))))
    lrv = gamma0
    for k in range(1, L + 1):
        w = 1.0 - k / (L + 1.0)
        gk = float(np.dot(dc[k:], dc[:-k]) / T)
        lrv += 2.0 * w * gk
    se = math.sqrt(max(lrv, 1e-18) / T)
    if se <= 1e-15:
        return 0.0, 1.0
    z = dm_mean / se
    p = float(2.0 * stats.norm.sf(abs(z)))
    return float(z), p


# ---------------------------------------------------------------------------
# Module 0: Load Locked 2025 Data & Exact 2024-Trained 4-Regime Predictions
# ---------------------------------------------------------------------------

def build_2024_bottlenecks_and_4regime_predictions() -> dict[str, Any]:
    """
    1. Load locked 2025 queue_2025_demand_and_stock_cache.parquet + station profile + tuned params.
    2. Identify Top-20 chronic empty Rent bottlenecks & Top-20 chronic full Return bottlenecks
       STRICTLY on 2024 training data (zero 2025 leakage!).
    3. Load CONST_60, EXP_EMPTY_ONLY, EXP_TROUGH 2025 OOS predictions from exp_06_train_test_predictions_key.parquet
       for P3+F5, HYB_B3+F5, and M17+C14 (both Rent Y+ and Return Y-).
    4. Train exact 2024-only EXP_CAUSAL_PAST72H (for P3+F5, HYB_B3+F5, M17+C14) AND
       EXP_EMPTY_ONLY (for M17+C14, since exp_06 stores M17C14 for CONST_60 & TROUGH only),
       so ALL 3 architectures have apples-to-apples 2025 OOS predictions across ALL 4 exposure regimes!
    """
    t0 = time.perf_counter()
    print("[Module 0] Loading 2025 cache, exp_06 predictions, & fitting 2024-only EXP_CAUSAL_PAST72H...", flush=True)

    with open(QUEUE_BENCH_DIR / "queue_phase_manifest.json", "r", encoding="utf-8") as f:
        phase_meta = json.load(f)
    tuned = phase_meta["tuned_2024q4_params"]
    has_q10 = bool(phase_meta["phase2_q10_markov"]["enabled"])

    profile = pd.read_csv(QUEUE_BASE_DIR / "empirical_system_profile.csv", dtype={"station_id": str})
    q25 = pd.read_parquet(QUEUE_BENCH_DIR / "queue_2025_demand_and_stock_cache.parquet")
    q25["station_id"] = q25["station_id"].astype(str)
    q25 = q25.sort_values(["station_id", "date", "hour"]).reset_index(drop=True)

    # Compute exact hourly net truck flow via bike conservation:
    # NetTruck_{i,h} = (I_{i,h+1}^{start} - I_{i,h}^{start}) - (y_ret_{i,h} - y_rent_{i,h})
    dt_ts = pd.to_datetime(q25["datetime"])
    next_dt_sec = (dt_ts.groupby(q25["station_id"]).shift(-1) - dt_ts).dt.total_seconds()
    next_I = q25.groupby("station_id")["I_actual_start"].shift(-1)
    next_has_stock = q25.groupby("station_id")["has_incumbent_stock"].shift(-1).fillna(False).astype(bool)
    valid_cons = (next_dt_sec == 3600.0) & q25["has_incumbent_stock"] & next_has_stock
    q25["net_truck_in"] = np.where(
        valid_cons,
        (next_I - q25["I_actual_start"]) - (q25["y_ret"] - q25["y_rent"]),
        np.nan,
    )
    prev_dt_sec = (dt_ts - dt_ts.groupby(q25["station_id"]).shift(1)).dt.total_seconds()
    q25["prev_net_truck_in"] = np.where(
        prev_dt_sec == 3600.0,
        q25.groupby("station_id")["net_truck_in"].shift(1),
        np.nan,
    )
    q25["prev_I_start"] = np.where(
        prev_dt_sec == 3600.0,
        q25.groupby("station_id")["I_actual_start"].shift(1),
        np.nan,
    )
    q25["prev_trough"] = np.where(
        prev_dt_sec == 3600.0,
        q25.groupby("station_id")["trough_bikes"].shift(1),
        np.nan,
    )

    # Load full 2024+2025 NB panel (read-only) for exact 2024 bottleneck identification & 2024-only EXP_CAUSAL_PAST72H fit
    panel_full = pd.read_parquet(NB_TEST_DIR / "derived_data" / "panel_minute_floored_2024_2025.parquet")
    panel_full = lab.augment_causal_weather(panel_full)
    panel_full = cml._add_diurnal_harmonics(panel_full)
    stn_raw = pd.read_csv(NB_TEST_DIR / "derived_data" / "station_continuous_features.csv", dtype={"station_id": str})
    panel_full["station_id"] = panel_full["station_id"].astype(str)
    panel_full["valid_op"] = (
        panel_full["is_full_normal_op"]
        & (~panel_full["is_tdx_blackout"])
        & panel_full["has_complete_weather"]
    )

    # Strictly causal past-72h rolling trough floor k_hat_72h (identical to exposure_phantom_forensics_addon.py!)
    order_idx = panel_full.sort_values(["station_id", "datetime"]).index
    p_sorted = panel_full.loc[order_idx, ["station_id", "trough_bikes"]]
    k_hat_sorted = (
        p_sorted.groupby("station_id", sort=False)["trough_bikes"]
        .transform(lambda s: s.shift(1).rolling(72, min_periods=1).min())
        .clip(0.0, 3.0)
        .fillna(0.0)
    )
    panel_full["k_hat_72h"] = np.nan
    panel_full.loc[order_idx, "k_hat_72h"] = k_hat_sorted.to_numpy(dtype=np.float64)

    tb_all = panel_full["trough_bikes"].to_numpy(dtype=np.float64)
    er_all = panel_full["exp_rent_eff"].to_numpy(dtype=np.float64)
    kh_all = panel_full["k_hat_72h"].to_numpy(dtype=np.float64)
    normop_flag = panel_full["valid_op"].to_numpy(dtype=bool)

    panel_full["exp_empty_only_rent"] = np.where(tb_all == 0.0, er_all, 60.0)
    panel_full["exp_causal_past72h_rent"] = np.where(tb_all <= kh_all, er_all, 60.0)
    panel_full["valid_empty_rent"] = normop_flag & (panel_full["exp_empty_only_rent"].to_numpy() >= 1.0)
    panel_full["valid_causal_past72h_rent"] = normop_flag & (panel_full["exp_causal_past72h_rent"].to_numpy() >= 1.0)

    p24 = panel_full[panel_full["year"] == 2024]
    p25 = panel_full[panel_full["year"] == 2025]
    tr24_trough = p24[p24["valid_rent"]].reset_index(drop=True)
    common_sids = set(tr24_trough["station_id"].unique())
    normop_tr24 = p24[p24["valid_op"] & p24["station_id"].isin(common_sids)].reset_index(drop=True)
    normop_te25 = p25[p25["valid_op"] & p25["station_id"].isin(common_sids)].reset_index(drop=True)

    # Strictly 2024-trained Top-20 Chronic Empty Rent Bottlenecks & Top-20 Chronic Full Return Bottlenecks
    pk24 = normop_tr24[(normop_tr24["weekday"] == 1) & normop_tr24["hour"].isin([8, 9, 10, 17, 18, 19])]
    empty_rate_24 = pk24.groupby("station_id")["trough_bikes"].apply(lambda s: float((s == 0).mean()))
    top20_rent_empty_24 = empty_rate_24.sort_values(ascending=False).head(20).index.tolist()
    full_rate_24 = pk24.groupby("station_id")["exp_ret_eff"].apply(lambda s: float((s < 60.0).mean()))
    top20_ret_full_24 = full_rate_24.sort_values(ascending=False).head(20).index.tolist()
    top20_vol_24 = (
        profile[~profile["is_cold_start_2025"]]
        .sort_values("mean_vol_2024_causal", ascending=False)["station_id"]
        .head(20)
        .tolist()
    )

    # Load exp_06 TEST_2025 predictions for Rent Y+ and Return Y-
    e06 = pd.read_parquet(EXP_DIR / "exp_06_train_test_predictions_key.parquet")
    e06 = e06[e06["split"] == "TEST_2025"].copy()
    e06["station_id"] = e06["station_id"].astype(str)
    e06_rent = e06[e06["side"] == "Rent Y+"].drop(columns=["split", "side"]).reset_index(drop=True)
    e06_ret = e06[e06["side"] == "Return Y-"].drop(columns=["split", "side"]).reset_index(drop=True)

    # Train or load cached exact 2024-only EXP_CAUSAL_PAST72H (P3+F5, HYB_B3+F5, M17+C14) + EXP_EMPTY_ONLY (M17+C14)
    c72_cache_path = BENCH_OUT / "_cache_2025_c72_4regime.parquet"
    e10 = pd.read_csv(EXP_DIR / "exp_10_6regime_comparison_2025_oos.csv")
    e10_row = e10[
        (e10["model"] == "P3_LowRank2_NoPol")
        & (e10["exposure_regime"] == "EXP_CAUSAL_PAST72H")
        & (e10["track"] == "Online_F5")
    ].iloc[0]

    if c72_cache_path.exists():
        print("  Loading cached 2024-only EXP_CAUSAL_PAST72H / EXP_EMPTY_ONLY 2025 OOS predictions...", flush=True)
        extra_c72 = pd.read_parquet(c72_cache_path)
        extra_c72["station_id"] = extra_c72["station_id"].astype(str)
        y_te_all = normop_te25["y_rent"].to_numpy(dtype=np.float64)
        p3_c72_mse = float(np.mean((y_te_all - np.clip(extra_c72["pred60_P3F5_CAUSAL72H"].to_numpy(dtype=np.float64), 0.0, 30000.0)) ** 2))
        parity_diff = abs(p3_c72_mse - float(e10_row["AllOp_MSE_Y"]))
        print(f"  EXP_CAUSAL_PAST72H P3+F5 parity check (cached): AllOp_MSE={p3_c72_mse:.6f} vs exp_10={float(e10_row['AllOp_MSE_Y']):.6f} (diff={parity_diff:.2e})", flush=True)
    else:
        with open(SHOCK_DIR / "shock_summary.json", "r", encoding="utf-8") as f:
            r6_sum = json.load(f)
        with open(ML_DIR / "ml_summary.json", "r", encoding="utf-8") as f:
            r7_sum = json.load(f)
        f5_params_rent = r6_sum["tuned_params"]["Rent Y+"]["F5_Adaptive_HQ_PG"]
        ml_tuned_rent = r7_sum["sides"]["Rent Y+"]

        stn_24_base = lab.build_train_only_station_svd(p24, stn_raw, semester_only=False)
        unsup_24 = cml.fit_unsupervised_course_features(p24, stn_24_base, save_tables=False)

        # (a) EXP_CAUSAL_PAST72H -> P3+F5, HYB_B3+F5, M17+C14
        print("  Fitting 2024-only EXP_CAUSAL_PAST72H (P3+F5, HYB_B3+F5, M17+C14)...", flush=True)
        tr24_c72 = p24[p24["valid_causal_past72h_rent"] & p24["station_id"].isin(common_sids)].reset_index(drop=True)
        mods_c72 = eae.run_regime_models_for_side(
            "EXP_CAUSAL_PAST72H", "Rent Y+", tr24_c72, normop_tr24, normop_te25,
            "y_rent", "exp_causal_past72h_rent", stn_raw, stn_24_base, unsup_24, ml_tuned_rent,
            only_models={
                "P3_LowRank2_NoPol",
                "HYB_B3_P3_plus_RandomForest",
                "M16_CHAMPION_DualGraph_QMLE",
                "M15a_Champ_plus_GBDT",
                "M15b_Champ_plus_PyTorch",
                "M17_GeoBlend_Ensemble",
            },
        )
        fm_te_c72 = normop_te25["valid_causal_past72h_rent"].to_numpy(dtype=bool)
        p3_c72_f5 = eae.apply_sre_filter_to_normop(
            normop_te25, p25, mods_c72["P3_LowRank2_NoPol"]["pred_te"], fm_te_c72,
            "y_rent", "exp_causal_past72h_rent", stn_raw, "F5_Adaptive_HQ_PG", f5_params_rent,
        ) * 60.0
        hyb_c72_f5 = eae.apply_sre_filter_to_normop(
            normop_te25, p25, mods_c72["HYB_B3_P3_plus_RandomForest"]["pred_te"], fm_te_c72,
            "y_rent", "exp_causal_past72h_rent", stn_raw, "F5_Adaptive_HQ_PG", f5_params_rent,
        ) * 60.0
        m17_c72_c14 = eae.apply_c14_to_normop(
            normop_te25, mods_c72["M17_GeoBlend_Ensemble"]["pred_te"], fm_te_c72,
            "y_rent", "exp_causal_past72h_rent", window_days=14, prior_days=3.0,
        ) * 60.0

        y_te_all = normop_te25["y_rent"].to_numpy(dtype=np.float64)
        p3_c72_mse = float(np.mean((y_te_all - np.clip(p3_c72_f5, 0.0, 30000.0)) ** 2))
        parity_diff = abs(p3_c72_mse - float(e10_row["AllOp_MSE_Y"]))
        print(f"  EXP_CAUSAL_PAST72H P3+F5 parity check: AllOp_MSE={p3_c72_mse:.6f} vs exp_10={float(e10_row['AllOp_MSE_Y']):.6f} (diff={parity_diff:.2e})", flush=True)

        # (b) EXP_EMPTY_ONLY -> M17+C14 (not stored in exp_06)
        print("  Fitting 2024-only EXP_EMPTY_ONLY (M17+C14 for complete 4-regime apples-to-apples matrix)...", flush=True)
        tr24_emp = p24[p24["valid_empty_rent"] & p24["station_id"].isin(common_sids)].reset_index(drop=True)
        mods_emp = eae.run_regime_models_for_side(
            "EXP_EMPTY_ONLY", "Rent Y+", tr24_emp, normop_tr24, normop_te25,
            "y_rent", "exp_empty_only_rent", stn_raw, stn_24_base, unsup_24, ml_tuned_rent,
            only_models={
                "M16_CHAMPION_DualGraph_QMLE",
                "M15a_Champ_plus_GBDT",
                "M15b_Champ_plus_PyTorch",
                "M17_GeoBlend_Ensemble",
            },
        )
        fm_te_emp = normop_te25["valid_empty_rent"].to_numpy(dtype=bool)
        m17_emp_c14 = eae.apply_c14_to_normop(
            normop_te25, mods_emp["M17_GeoBlend_Ensemble"]["pred_te"], fm_te_emp,
            "y_rent", "exp_empty_only_rent", window_days=14, prior_days=3.0,
        ) * 60.0

        # Assemble clean unified 4-regime prediction lookup aligned by (station_id, date, hour)
        extra_c72 = pd.DataFrame({
            "station_id": normop_te25["station_id"].to_numpy(),
            "date": normop_te25["date"].to_numpy(),
            "hour": normop_te25["hour"].to_numpy(dtype=np.int8),
            "k_hat_72h": normop_te25["k_hat_72h"].to_numpy(dtype=np.float64),
            "exp_empty_only_rent": normop_te25["exp_empty_only_rent"].to_numpy(dtype=np.float64),
            "exp_causal_past72h_rent": normop_te25["exp_causal_past72h_rent"].to_numpy(dtype=np.float64),
            "pred60_P3F5_CAUSAL72H": p3_c72_f5.astype(np.float64),
            "pred60_HYBB3F5_CAUSAL72H": hyb_c72_f5.astype(np.float64),
            "pred60_M17C14_CAUSAL72H": m17_c72_c14.astype(np.float64),
            "pred60_M17C14_EMPTY": m17_emp_c14.astype(np.float64),
        })
        extra_c72.to_parquet(c72_cache_path, index=False)

    rent_preds = e06_rent[[
        "station_id", "date", "hour",
        "pred60_P3F5_CONST60", "pred60_P3F5_EMPTY", "pred60_P3F5_TROUGH",
        "pred60_HYBB3F5_CONST60", "pred60_HYBB3F5_EMPTY", "pred60_HYBB3F5_TROUGH",
        "pred60_M17C14_CONST60", "pred60_M17C14_TROUGH",
    ]].merge(extra_c72, on=["station_id", "date", "hour"], how="inner", validate="one_to_one")

    # Rename Rent predictions cleanly with lam_ prefix
    rent_rename = {c: c.replace("pred60_", "lam_") for c in rent_preds.columns if c.startswith("pred60_")}
    rent_preds = rent_preds.rename(columns=rent_rename)

    # Return Y- predictions (note: for Return Y-, censoring is strictly minutes_full == 0 so EMPTY == CAUSAL72H == TROUGH)
    ret_preds = e06_ret[[
        "station_id", "date", "hour",
        "pred60_P3F5_CONST60", "pred60_P3F5_EMPTY", "pred60_P3F5_TROUGH",
        "pred60_HYBB3F5_CONST60", "pred60_HYBB3F5_EMPTY", "pred60_HYBB3F5_TROUGH",
        "pred60_M17C14_CONST60", "pred60_M17C14_TROUGH",
    ]].copy()
    ret_preds["pred60_P3F5_CAUSAL72H"] = ret_preds["pred60_P3F5_EMPTY"]
    ret_preds["pred60_HYBB3F5_CAUSAL72H"] = ret_preds["pred60_HYBB3F5_EMPTY"]
    ret_preds["pred60_M17C14_EMPTY"] = ret_preds["pred60_M17C14_TROUGH"]
    ret_preds["pred60_M17C14_CAUSAL72H"] = ret_preds["pred60_M17C14_TROUGH"]
    ret_rename = {c: c.replace("pred60_", "mu_") for c in ret_preds.columns if c.startswith("pred60_")}
    ret_preds = ret_preds.rename(columns=ret_rename)

    # Merge onto q25 (left join so all 123 stations remain intact for Policy 1-4 scoreboard; common 120 have full 4-regime preds)
    q25_m = q25.merge(rent_preds, on=["station_id", "date", "hour"], how="left")
    q25_m = q25_m.merge(ret_preds, on=["station_id", "date", "hour"], how="left")

    print(f"[Module 0] Complete in {time.perf_counter() - t0:.1f}s | common stations={len(common_sids)} | matched 4-regime rows={int(q25_m['lam_P3F5_CAUSAL72H'].notna().sum()):,}", flush=True)
    return {
        "q25": q25_m,
        "panel_full": panel_full,
        "profile": profile,
        "tuned": tuned,
        "has_q10": has_q10,
        "top20_rent_empty_24": top20_rent_empty_24,
        "top20_ret_full_24": top20_ret_full_24,
        "top20_vol_24": top20_vol_24,
        "p3_c72_parity_diff": parity_diff,
    }


# ---------------------------------------------------------------------------
# Module 1: Natural Experiment 1 — Exogenous Truck-Replenishment Supply Surge
# ---------------------------------------------------------------------------

def run_eval01_truck_surge_natural_exp(ctx: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Directly scan raw TDX 2025 snapshots (and 2024 summary stats) to detect:
      1. Exogenous truck replenishment events: intra-15m jump dRent >= +10 & dRet <= -8,
         cross-verified by bike conservation net_truck_in >= +10 (excluding student return waves!),
         on sunny (rain_1h_mm == 0) semester weekdays during peak hours (07-10, 12, 16-20).
      2. Mirror truck clear-out events: intra-15m jump dRent <= -10 & dRet >= +8,
         cross-verified by net_truck_in <= -10, for Return Y- evaluation.
    Returns (eval_01 DataFrame, enriched q25 with truck event flags for Modules 4-5).
    """
    t0 = time.perf_counter()
    print("[Module 1] Scanning raw TDX 2025 snapshots for exogenous truck surge & clear-out events...", flush=True)

    tdx25_path = KIT_PROC / "youbike_rental" / "youbike_rental_in_field_2025.parquet"
    tdx25 = pd.read_parquet(
        tdx25_path,
        columns=["StationID", "ServiceStatus", "AvailableRentBikes", "AvailableReturnBikes", "SrcUpdateTime"],
    )
    tdx25 = tdx25[tdx25["ServiceStatus"] == "正常營運"].sort_values(["StationID", "SrcUpdateTime"]).reset_index(drop=True)

    dt_sec = tdx25.groupby("StationID")["SrcUpdateTime"].diff().dt.total_seconds()
    d_rent = tdx25.groupby("StationID")["AvailableRentBikes"].diff()
    d_ret = tdx25.groupby("StationID")["AvailableReturnBikes"].diff()
    tdx25["date"] = tdx25["SrcUpdateTime"].dt.strftime("%Y-%m-%d")
    tdx25["hour"] = tdx25["SrcUpdateTime"].dt.hour.astype(np.int8)
    tdx25["minute"] = tdx25["SrcUpdateTime"].dt.minute.astype(np.int8)

    # Rapid positive jump (truck drop) & rapid negative jump (truck clear-out) within <= 15 min
    m_surge = (dt_sec > 0.0) & (dt_sec <= 900.0) & (d_rent >= 10.0) & (d_ret <= -8.0)
    m_clear = (dt_sec > 0.0) & (dt_sec <= 900.0) & (d_rent <= -10.0) & (d_ret >= 8.0)

    s_df = tdx25.loc[m_surge, ["StationID", "date", "hour", "minute"]].copy()
    s_df["jump_size"] = d_rent.loc[m_surge].to_numpy(dtype=np.float64)
    s_agg = s_df.groupby(["StationID", "date", "hour"]).agg(
        n_tdx_surge=("jump_size", "size"),
        max_tdx_surge=("jump_size", "max"),
        first_surge_min=("minute", "min"),
    ).reset_index().rename(columns={"StationID": "station_id"})

    c_df = tdx25.loc[m_clear, ["StationID", "date", "hour", "minute"]].copy()
    c_df["jump_size"] = (-d_rent.loc[m_clear]).to_numpy(dtype=np.float64)
    c_agg = c_df.groupby(["StationID", "date", "hour"]).agg(
        n_tdx_clear=("jump_size", "size"),
        max_tdx_clear=("jump_size", "max"),
        first_clear_min=("minute", "min"),
    ).reset_index().rename(columns={"StationID": "station_id"})

    q25 = ctx["q25"].merge(s_agg, on=["station_id", "date", "hour"], how="left")
    q25 = q25.merge(c_agg, on=["station_id", "date", "hour"], how="left")
    q25["has_tdx_surge"] = q25["n_tdx_surge"].fillna(0) > 0
    q25["has_tdx_clear"] = q25["n_tdx_clear"].fillna(0) > 0

    # Previous-hour TDX jump flags (strictly consecutive 1h lag!)
    dt_ts = pd.to_datetime(q25["datetime"])
    prev_dt_sec = (dt_ts - dt_ts.groupby(q25["station_id"]).shift(1)).dt.total_seconds()
    q25["prev_has_tdx_surge"] = (prev_dt_sec == 3600.0) & q25.groupby("station_id")["has_tdx_surge"].shift(1).fillna(False).astype(bool)
    q25["prev_has_tdx_clear"] = (prev_dt_sec == 3600.0) & q25.groupby("station_id")["has_tdx_clear"].shift(1).fillna(False).astype(bool)

    # Restrict to clean sunny semester weekday peak normal-op rows with all 4 regime predictions available
    base = (
        q25["is_full_normal_op"]
        & (~q25["is_tdx_blackout"])
        & q25["has_complete_weather"]
        & q25["has_incumbent_stock"]
        & (q25["rain_1h_mm"] == 0.0)
        & (q25["weekday"] == 1)
        & (q25["semester"] == 1)
        & q25["hour"].isin(PEAK_HOURS_SURGE)
        & q25["lam_P3F5_CAUSAL72H"].notna()
    )

    top20_empty = set(ctx["top20_rent_empty_24"])
    top20_full = set(ctx["top20_ret_full_24"])

    # Clean non-circular natural-experiment slices (both Rent Y+ surges and Return Y- clear-outs)
    slices = [
        (
            "Rent_TruckSurge_SameHr_TDXJump_All",
            "Rent Y+",
            "y_rent",
            "lam",
            base & q25["has_tdx_surge"],
            "net_truck_in",
            "All sunny semester-weekday peak hours with raw TDX intra-15m jump dRent>=+10 & dRet<=-8",
        ),
        (
            "Rent_TruckSurge_SameHr_Verified_Uncens",
            "Rent Y+",
            "y_rent",
            "lam",
            base & q25["has_tdx_surge"] & (q25["net_truck_in"] >= 10.0) & (q25["trough_bikes"] >= 1.0),
            "net_truck_in",
            "Conservation-verified truck drop (dRent>=+10 & NetTruck>=+10) staying uncensored (trough>=1)",
        ),
        (
            "Rent_PostTruck_NextHr_Verified_Uncens",
            "Rent Y+",
            "y_rent",
            "lam",
            base & (q25["prev_net_truck_in"] >= 10.0) & (q25["trough_bikes"] >= 1.0),
            "prev_net_truck_in",
            "Hour h immediately after verified truck drop (prev NetTruck>=+10), uncensored (trough>=1) on sunny peak",
        ),
        (
            "Rent_PostTruck_NextHr_TDXJump_Uncens",
            "Rent Y+",
            "y_rent",
            "lam",
            base & q25["prev_has_tdx_surge"] & (q25["prev_net_truck_in"] >= 10.0) & (q25["trough_bikes"] >= 1.0),
            "prev_net_truck_in",
            "Strict double-confirmed: prev-hour TDX jump + prev NetTruck>=+10, uncensored (trough>=1) on sunny peak",
        ),
        (
            "Rent_PostTruck_NextHr_ChronicEmpty_Top20_Uncens",
            "Rent Y+",
            "y_rent",
            "lam",
            base & q25["station_id"].isin(top20_empty) & (q25["prev_net_truck_in"] >= 10.0) & (q25["trough_bikes"] >= 1.0),
            "prev_net_truck_in",
            "2024-identified Top-20 chronic empty bottlenecks: hour h after verified truck drop, uncensored (trough>=1)",
        ),
        (
            "Rent_PostTruck_NextHr_Verified_All",
            "Rent Y+",
            "y_rent",
            "lam",
            base & (q25["prev_net_truck_in"] >= 10.0),
            "prev_net_truck_in",
            "All sunny peak hours after verified truck drop (prev NetTruck>=+10), incl. hours that re-emptied",
        ),
        (
            "Return_TruckClear_SameHr_Verified_Uncens",
            "Return Y-",
            "y_ret",
            "mu",
            base & q25["has_tdx_clear"] & (q25["net_truck_in"] <= -10.0) & (q25["minutes_full"] == 0.0),
            "net_truck_in",
            "Mirror: conservation-verified truck clear-out (dRent<=-10 & NetTruck<=-10) with minutes_full==0",
        ),
        (
            "Return_PostTruckClear_NextHr_Verified_Uncens",
            "Return Y-",
            "y_ret",
            "mu",
            base & (q25["prev_net_truck_in"] <= -10.0) & (q25["minutes_full"] == 0.0),
            "prev_net_truck_in",
            "Mirror: hour h after verified truck clear-out (prev NetTruck<=-10) with minutes_full==0 on sunny peak",
        ),
        (
            "Return_PostTruckClear_ChronicFull_Top20_Uncens",
            "Return Y-",
            "y_ret",
            "mu",
            base & q25["station_id"].isin(top20_full) & (q25["prev_net_truck_in"] <= -10.0) & (q25["minutes_full"] == 0.0),
            "prev_net_truck_in",
            "Mirror: 2024-identified Top-20 chronic full bottlenecks after verified truck clear-out (minutes_full==0)",
        ),
    ]

    models = [
        ("P3+F5", "P3F5"),
        ("HYB_B3+F5", "HYBB3F5"),
        ("M17+C14", "M17C14"),
    ]
    regimes = [
        ("CONST_60", "CONST60"),
        ("EXP_EMPTY_ONLY", "EMPTY"),
        ("EXP_CAUSAL_PAST72H", "CAUSAL72H"),
        ("EXP_TROUGH", "TROUGH"),
    ]

    rows: list[dict[str, Any]] = []
    for sl_name, side_lbl, y_col, pref, mask, trk_col, sl_note in slices:
        sub = q25[mask].reset_index(drop=True)
        n_obs = len(sub)
        if n_obs == 0:
            continue
        y_obs = sub[y_col].to_numpy(dtype=np.float64)
        mean_y = float(np.mean(y_obs))
        sum_y = float(np.sum(y_obs))
        mean_trk = float(np.nanmean(sub[trk_col].to_numpy(dtype=np.float64)))
        mean_st = float(np.mean(sub["I_actual_start"].to_numpy(dtype=np.float64)))
        n_stn = int(sub["station_id"].nunique())
        dates_s = sub["date"].to_numpy()

        for m_lbl, m_code in models:
            ref_col = f"{pref}_{m_code}_CONST60"
            p_ref = np.clip(sub[ref_col].to_numpy(dtype=np.float64), 0.0, 5000.0)
            se_ref = (y_obs - p_ref) ** 2
            ae_ref = np.abs(y_obs - p_ref)

            for r_lbl, r_code in regimes:
                p_col = f"{pref}_{m_code}_{r_code}"
                p_hat = np.clip(sub[p_col].to_numpy(dtype=np.float64), 0.0, 5000.0)
                se = (y_obs - p_hat) ** 2
                ae = np.abs(y_obs - p_hat)
                if r_lbl == "CONST_60":
                    t_mse, p_t_mse, p_w_mse = 0.0, 1.0, 1.0
                    t_ae, p_t_ae, p_w_ae = 0.0, 1.0, 1.0
                    dm_z, dm_p = 0.0, 1.0
                else:
                    t_mse, p_t_mse, p_w_mse = paired_tests_vs_ref(se, se_ref)
                    t_ae, p_t_ae, p_w_ae = paired_tests_vs_ref(ae, ae_ref)
                    dm_z, dm_p = dm_daily_hac(dates_s, se, se_ref)

                rows.append({
                    "slice_name": sl_name,
                    "side": side_lbl,
                    "model": m_lbl,
                    "exposure_regime": r_lbl,
                    "N_hours": int(n_obs),
                    "N_stations": n_stn,
                    "Mean_NetTruck_Bikes": mean_trk,
                    "Mean_Start_Stock": mean_st,
                    "Mean_Obs_Y": mean_y,
                    "Pred_60m": float(np.mean(p_hat)),
                    "Bias_pct": safe_bias_pct(float(np.sum(p_hat)), sum_y),
                    "MSE_Y": float(np.mean(se)),
                    "MAE_Y": float(np.mean(ae)),
                    "Paired_t_MSE_vs_CONST60": t_mse,
                    "Paired_p_MSE_vs_CONST60": p_t_mse,
                    "Wilcoxon_p_SE_vs_CONST60": p_w_mse,
                    "DM_z_DailyMSE_vs_CONST60": dm_z,
                    "DM_p_DailyMSE_vs_CONST60": dm_p,
                    "Paired_t_AE_vs_CONST60": t_ae,
                    "Wilcoxon_p_AE_vs_CONST60": p_w_ae,
                    "slice_note": sl_note,
                })

    df_e01 = pd.DataFrame(rows)
    df_e01.to_csv(BENCH_OUT / "eval_01_truck_surge_natural_exp.csv", index=False)
    print(f"[Module 1] Saved eval_01_truck_surge_natural_exp.csv ({len(df_e01)} rows) in {time.perf_counter() - t0:.1f}s", flush=True)
    return df_e01, q25


# ---------------------------------------------------------------------------
# Module 2: Natural Experiment 2 — Within-Cell Matched Supply-Rich vs Starved
# ---------------------------------------------------------------------------

def run_eval02_matched_peak_supply_audit(ctx: dict[str, Any], q25: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Exact Within-Cell Matched Supply-Rich vs Supply-Starved Proof on 2025 Real Data:
      - Strictly sunny (rain_1h_mm == 0), non-event (event_tier1 == 0), semester weekdays
        (weekday == 1, semester == 1), peak hours (07-10, 12, 16-19).
      - Grouped by exact (station_id, hour, day_regime) where day_regime in {normal_semester_weekday, exam_weekday}.
      - Supply-Rich: I_actual_start >= 0.4 * C_usable AND trough_bikes >= 5 (never empty!).
      - Supply-Starved: trough_bikes == 0 AND minutes_at_trough >= 15.
    Produces:
      1. Real Suppressed Demand Gap (aggregate, strict >=3/cell, Top-20 bottlenecks, per-station Top-20).
      2. Non-Circular Exposure Regime Evaluation directly against real Y on Supply-Rich days
         AND against cell-mean Supply-Rich Y for Supply-Starved days!
    """
    t0 = time.perf_counter()
    print("[Module 2] Running Exact Within-Cell Matched Supply-Rich vs Supply-Starved Audit...", flush=True)

    prof_map = ctx["profile"].set_index("station_id")["station_name_short"].to_dict()
    top20_empty = set(ctx["top20_rent_empty_24"])

    norm_pk = q25[
        q25["is_full_normal_op"]
        & (~q25["is_tdx_blackout"])
        & q25["has_complete_weather"]
        & q25["has_incumbent_stock"]
        & (q25["rain_1h_mm"] == 0.0)
        & (q25["event_tier1"] == 0)
        & (q25["weekday"] == 1)
        & (q25["semester"] == 1)
        & q25["hour"].isin(PEAK_HOURS_MATCH)
        & q25["lam_P3F5_CAUSAL72H"].notna()
    ].copy()

    norm_pk["day_regime"] = np.where(norm_pk["exam"] == 1, "exam_weekday", "normal_semester_weekday")
    norm_pk["is_supply_rich"] = (norm_pk["I_actual_start"] >= 0.4 * norm_pk["C_usable"]) & (norm_pk["trough_bikes"] >= 5.0)
    norm_pk["is_supply_starved"] = (norm_pk["trough_bikes"] == 0.0) & (norm_pk["minutes_at_trough"] >= 15.0)

    # Cell-level summary
    rich_sub = norm_pk[norm_pk["is_supply_rich"]]
    starv_sub = norm_pk[norm_pk["is_supply_starved"]]

    g_rich = rich_sub.groupby(["station_id", "hour", "day_regime"]).agg(
        n_rich=("y_rent", "size"),
        mean_y_rich=("y_rent", "mean"),
        mean_yret_rich=("y_ret", "mean"),
        mean_start_rich=("I_actual_start", "mean"),
    )
    g_starv = starv_sub.groupby(["station_id", "hour", "day_regime"]).agg(
        n_starved=("y_rent", "size"),
        mean_y_starved=("y_rent", "mean"),
        mean_yret_starved=("y_ret", "mean"),
        mean_start_starved=("I_actual_start", "mean"),
        mean_min_zero_starved=("minutes_at_trough", "mean"),
    )
    cells = g_rich.join(g_starv, how="inner").reset_index()
    cells["gap_bikes_hr"] = cells["mean_y_rich"] - cells["mean_y_starved"]
    cells["ratio_rich_over_starved"] = cells["mean_y_rich"] / np.maximum(cells["mean_y_starved"], 1e-6)
    cells["is_top20_empty_24"] = cells["station_id"].isin(top20_empty)

    # Tag matched cell info back onto norm_pk and q25 for Modules 4-5!
    matched_idx = cells[["station_id", "hour", "day_regime", "n_rich", "n_starved", "mean_y_rich", "mean_yret_rich"]].copy()
    norm_pk = norm_pk.merge(matched_idx, on=["station_id", "hour", "day_regime"], how="left")
    norm_pk["in_matched_cell"] = norm_pk["n_rich"].notna()

    out_rows: list[dict[str, Any]] = []
    baseline_gap_rows: list[dict[str, Any]] = []

    # --- Part A: Real Suppressed Demand Gap (Aggregate & Per-Station Top-20) ---
    gap_scopes = [
        ("All_Matched_Cells_ge1", cells, "All exact (station_id, hour, day_regime) cells with n_rich>=1 & n_starved>=1"),
        ("Strict_Matched_Cells_ge3", cells[(cells["n_rich"] >= 3) & (cells["n_starved"] >= 3)], "Strict matched cells with n_rich>=3 & n_starved>=3"),
        ("Top20_ChronicEmpty_Matched_ge1", cells[cells["is_top20_empty_24"]], "2024-identified Top-20 chronic empty bottlenecks (n_rich>=1 & n_starved>=1)"),
        ("Top20_ChronicEmpty_Matched_ge3", cells[cells["is_top20_empty_24"] & (cells["n_rich"] >= 3) & (cells["n_starved"] >= 3)], "2024-identified Top-20 chronic empty bottlenecks (n_rich>=3 & n_starved>=3)"),
    ]
    for sc_lbl, c_sub, sc_note in gap_scopes:
        if len(c_sub) == 0:
            continue
        t_gap, p_t_gap, p_w_gap = paired_tests_vs_ref(c_sub["mean_y_rich"].to_numpy(), c_sub["mean_y_starved"].to_numpy())
        m_r = float(c_sub["mean_y_rich"].mean())
        m_s = float(c_sub["mean_y_starved"].mean())
        row_g = {
            "section": "Suppressed_Demand_Gap",
            "scope": sc_lbl,
            "station_id": "ALL",
            "station_name_short": sc_lbl,
            "model": "REAL_DATA_ONLY",
            "exposure_regime": "REAL_OBSERVED",
            "N_matched_cells": int(len(c_sub)),
            "N_rich_obs": int(c_sub["n_rich"].sum()),
            "N_starved_obs": int(c_sub["n_starved"].sum()),
            "Mean_Y_SupplyRich": m_r,
            "Mean_Y_SupplyStarved": m_s,
            "Suppressed_Gap_Bikes_hr": m_r - m_s,
            "Ratio_Rich_over_Starved": m_r / max(m_s, 1e-9),
            "Pct_Cells_Rich_GT_Starved": float((c_sub["mean_y_rich"] > c_sub["mean_y_starved"]).mean() * 100.0),
            "Pred_60m": np.nan,
            "Bias_pct_vs_SupplyRich": np.nan,
            "MSE_vs_SupplyRich": np.nan,
            "MAE_vs_SupplyRich": np.nan,
            "Paired_t_vs_Ref": t_gap,
            "Paired_p_vs_Ref": p_t_gap,
            "Wilcoxon_p_vs_Ref": p_w_gap,
            "DM_z_Daily_vs_CONST60": np.nan,
            "DM_p_Daily_vs_CONST60": np.nan,
            "notes": sc_note,
        }
        out_rows.append(row_g)
        baseline_gap_rows.append(row_g)

    # Per-station Top-20 chronic empty breakdown
    top20_cells = cells[cells["is_top20_empty_24"]]
    for sid, grp in top20_cells.groupby("station_id"):
        t_g, p_tg, p_wg = paired_tests_vs_ref(grp["mean_y_rich"].to_numpy(), grp["mean_y_starved"].to_numpy())
        m_r = float(grp["mean_y_rich"].mean())
        m_s = float(grp["mean_y_starved"].mean())
        row_st = {
            "section": "Top20_Station_Gap",
            "scope": "Top20_ChronicEmpty_PerStation",
            "station_id": str(sid),
            "station_name_short": prof_map.get(str(sid), str(sid)),
            "model": "REAL_DATA_ONLY",
            "exposure_regime": "REAL_OBSERVED",
            "N_matched_cells": int(len(grp)),
            "N_rich_obs": int(grp["n_rich"].sum()),
            "N_starved_obs": int(grp["n_starved"].sum()),
            "Mean_Y_SupplyRich": m_r,
            "Mean_Y_SupplyStarved": m_s,
            "Suppressed_Gap_Bikes_hr": m_r - m_s,
            "Ratio_Rich_over_Starved": m_r / max(m_s, 1e-9),
            "Pct_Cells_Rich_GT_Starved": float((grp["mean_y_rich"] > grp["mean_y_starved"]).mean() * 100.0),
            "Pred_60m": np.nan,
            "Bias_pct_vs_SupplyRich": np.nan,
            "MSE_vs_SupplyRich": np.nan,
            "MAE_vs_SupplyRich": np.nan,
            "Paired_t_vs_Ref": t_g,
            "Paired_p_vs_Ref": p_tg,
            "Wilcoxon_p_vs_Ref": p_wg,
            "DM_z_Daily_vs_CONST60": np.nan,
            "DM_p_Daily_vs_CONST60": np.nan,
            "notes": "Exact within-cell (hour, day_regime) gap for 2024 Top-20 chronic empty bottleneck",
        }
        out_rows.append(row_st)
        baseline_gap_rows.append(row_st)

    # --- Part B: Non-Circular Exposure Regime Evaluation vs Real Supply-Rich Truth ---
    models = [("P3+F5", "P3F5"), ("HYB_B3+F5", "HYBB3F5"), ("M17+C14", "M17C14")]
    regimes = [
        ("CONST_60", "CONST60"),
        ("EXP_EMPTY_ONLY", "EMPTY"),
        ("EXP_CAUSAL_PAST72H", "CAUSAL72H"),
        ("EXP_TROUGH", "TROUGH"),
    ]

    # Four non-circular evaluation targets:
    #   1. All matched cells: Obs Y on Supply-Rich days (row-level)
    #   2. Top-20 chronic empty matched cells: Obs Y on Supply-Rich days (row-level)
    #   3. All matched cells (n_rich>=3 & n_starved>=3): Starved-day predictions evaluated against exact cell Mean_Y_SupplyRich
    #   4. Top-20 chronic empty matched cells: Starved-day predictions evaluated against exact cell Mean_Y_SupplyRich
    eval_slices = [
        (
            "ObsY_on_SupplyRich_AllMatched",
            norm_pk[norm_pk["in_matched_cell"] & norm_pk["is_supply_rich"]].reset_index(drop=True),
            "y_rent",
            "Row-level raw real Y+_2025 on Supply-Rich sunny days across all matched peak cells",
        ),
        (
            "ObsY_on_SupplyRich_Top20Empty",
            norm_pk[norm_pk["in_matched_cell"] & norm_pk["is_supply_rich"] & norm_pk["station_id"].isin(top20_empty)].reset_index(drop=True),
            "y_rent",
            "Row-level raw real Y+_2025 on Supply-Rich sunny days across 2024 Top-20 chronic empty bottlenecks",
        ),
        (
            "StarvedPred_vs_CellRichMean_AllMatched_ge3",
            norm_pk[norm_pk["in_matched_cell"] & norm_pk["is_supply_starved"] & (norm_pk["n_rich"] >= 3) & (norm_pk["n_starved"] >= 3)].reset_index(drop=True),
            "mean_y_rich",
            "Counterfactual audit: predictions on Supply-Starved days scored against exact cell Mean_Y_SupplyRich (n>=3)",
        ),
        (
            "StarvedPred_vs_CellRichMean_Top20Empty",
            norm_pk[norm_pk["in_matched_cell"] & norm_pk["is_supply_starved"] & norm_pk["station_id"].isin(top20_empty)].reset_index(drop=True),
            "mean_y_rich",
            "Counterfactual audit: Top-20 bottleneck Supply-Starved days scored against exact cell Mean_Y_SupplyRich",
        ),
    ]

    for sc_lbl, df_s, target_col, sc_note in eval_slices:
        if len(df_s) == 0:
            continue
        y_true = df_s[target_col].to_numpy(dtype=np.float64)
        dates_s = df_s["date"].to_numpy()
        n_cells_s = int(df_s.groupby(["station_id", "hour", "day_regime"]).ngroups)
        mean_y_rich = float(np.mean(y_true))
        sum_y_true = float(np.sum(y_true))

        for m_lbl, m_code in models:
            p_ref = np.clip(df_s[f"lam_{m_code}_CONST60"].to_numpy(dtype=np.float64), 0.0, 5000.0)
            se_ref = (y_true - p_ref) ** 2
            for r_lbl, r_code in regimes:
                p_hat = np.clip(df_s[f"lam_{m_code}_{r_code}"].to_numpy(dtype=np.float64), 0.0, 5000.0)
                se = (y_true - p_hat) ** 2
                ae = np.abs(y_true - p_hat)
                if r_lbl == "CONST_60":
                    t_s, p_ts, p_ws, dm_z, dm_p = 0.0, 1.0, 1.0, 0.0, 1.0
                else:
                    t_s, p_ts, p_ws = paired_tests_vs_ref(se, se_ref)
                    dm_z, dm_p = dm_daily_hac(dates_s, se, se_ref)
                out_rows.append({
                    "section": "ModelEval_vs_SupplyRich",
                    "scope": sc_lbl,
                    "station_id": "ALL",
                    "station_name_short": sc_lbl,
                    "model": m_lbl,
                    "exposure_regime": r_lbl,
                    "N_matched_cells": n_cells_s,
                    "N_rich_obs": int(len(df_s)) if target_col == "y_rent" else int(df_s.drop_duplicates(["station_id", "hour", "day_regime"])["n_rich"].sum()),
                    "N_starved_obs": 0 if target_col == "y_rent" else int(len(df_s)),
                    "Mean_Y_SupplyRich": mean_y_rich,
                    "Mean_Y_SupplyStarved": float(df_s["y_rent"].mean()) if target_col == "mean_y_rich" else np.nan,
                    "Suppressed_Gap_Bikes_hr": (mean_y_rich - float(df_s["y_rent"].mean())) if target_col == "mean_y_rich" else np.nan,
                    "Ratio_Rich_over_Starved": (mean_y_rich / max(float(df_s["y_rent"].mean()), 1e-9)) if target_col == "mean_y_rich" else np.nan,
                    "Pct_Cells_Rich_GT_Starved": np.nan,
                    "Pred_60m": float(np.mean(p_hat)),
                    "Bias_pct_vs_SupplyRich": safe_bias_pct(float(np.sum(p_hat)), sum_y_true),
                    "MSE_vs_SupplyRich": float(np.mean(se)),
                    "MAE_vs_SupplyRich": float(np.mean(ae)),
                    "Paired_t_vs_Ref": t_s,
                    "Paired_p_vs_Ref": p_ts,
                    "Wilcoxon_p_vs_Ref": p_ws,
                    "DM_z_Daily_vs_CONST60": dm_z,
                    "DM_p_Daily_vs_CONST60": dm_p,
                    "notes": sc_note,
                })

    df_e02 = pd.DataFrame(out_rows)
    df_e02.to_csv(BENCH_OUT / "eval_02_matched_peak_supply_audit.csv", index=False)
    pd.DataFrame(baseline_gap_rows).to_csv(BASE_OUT / "eval_baseline_matched_supply_summary.csv", index=False)

    # Also return matched-cell metadata dataframe keyed by (station_id, date, hour) for Modules 4-5!
    matched_meta = norm_pk[[
        "station_id", "date", "hour", "in_matched_cell", "is_supply_rich", "is_supply_starved",
        "mean_y_rich", "mean_yret_rich", "n_rich", "n_starved",
    ]].copy()
    print(f"[Module 2] Saved eval_02_matched_peak_supply_audit.csv ({len(df_e02)} rows, {len(cells)} matched cells) in {time.perf_counter() - t0:.1f}s", flush=True)
    return df_e02, matched_meta


# ---------------------------------------------------------------------------
# Module 3: Raw-TDX Minute-Level Pre-Zero Trajectory Forensics
# ---------------------------------------------------------------------------

def _integrate_raw_tdx_year(year: int) -> pd.DataFrame:
    """
    Fast vectorized ZOH (left-continuous I_{t-}) integration of raw TDX snapshots per (station_id, hour_ts):
      - Exact minutes spent at I==0, I==1, I==2, I==3, I>=4 inside each station-hour.
      - Exact PRE-ZERO minutes spent at I==1, I==2, I==3 strictly BEFORE first hit of I==0 in that hour.
    """
    tdx_path = KIT_PROC / "youbike_rental" / f"youbike_rental_in_field_{year}.parquet"
    df = pd.read_parquet(
        tdx_path,
        columns=["StationID", "ServiceStatus", "AvailableRentBikes", "SrcUpdateTime"],
    )
    df = df[df["ServiceStatus"] == "正常營運"].sort_values(["StationID", "SrcUpdateTime"]).reset_index(drop=True)

    # Convert timestamps to int64 nanoseconds (timezone-aware UTC epoch ns; 3600s = 3_600_000_000_000 ns)
    # Use as_unit("ns") because raw TDX parquets store datetime64[us, Asia/Taipei] (microseconds!).
    ts_ns = pd.DatetimeIndex(df["SrcUpdateTime"]).as_unit("ns").asi8
    HOUR_NS = np.int64(3_600_000_000_000)
    MIN_NS = 60_000_000_000.0
    MAX_GAP_NS = np.int64(2 * 3_600_000_000_000)  # ignore multi-hour TDX blackouts (> 2h)

    sid_codes, sid_uniques = pd.factorize(df["StationID"], sort=False)
    sid_codes = sid_codes.astype(np.int32)
    bikes = df["AvailableRentBikes"].to_numpy(dtype=np.int32)

    same_stn = sid_codes[:-1] == sid_codes[1:]
    t0 = ts_ns[:-1]
    t1 = ts_ns[1:]
    dt = t1 - t0
    valid = same_stn & (dt > 0) & (dt <= MAX_GAP_NS)

    v_sid = sid_codes[:-1][valid]
    v_b = bikes[:-1][valid]
    v_t0 = t0[valid]
    v_t1 = t1[valid]

    h0 = (v_t0 // HOUR_NS) * HOUR_NS
    h1 = (v_t1 // HOUR_NS) * HOUR_NS

    # Case 1: within same hour (vast majority ~95%+)
    same_h = h0 == h1
    # Case 2: crosses 1 hour boundary (h1 == h0 + HOUR_NS)
    cross1 = h1 == (h0 + HOUR_NS)
    # Case 3: crosses 2 hour boundaries (rare, h1 == h0 + 2*HOUR_NS)
    cross2 = h1 == (h0 + 2 * HOUR_NS)

    # Build expanded segment arrays (sid, hour_ns, start_ns, end_ns, bikes)
    seg_sid = np.concatenate([
        v_sid[same_h],
        v_sid[cross1], v_sid[cross1],
        v_sid[cross2], v_sid[cross2], v_sid[cross2],
    ])
    seg_h = np.concatenate([
        h0[same_h],
        h0[cross1], h1[cross1],
        h0[cross2], h0[cross2] + HOUR_NS, h1[cross2],
    ])
    seg_s = np.concatenate([
        v_t0[same_h],
        v_t0[cross1], h1[cross1],
        v_t0[cross2], h0[cross2] + HOUR_NS, h1[cross2],
    ])
    seg_e = np.concatenate([
        v_t1[same_h],
        h1[cross1], v_t1[cross1],
        h0[cross2] + HOUR_NS, h1[cross2], v_t1[cross2],
    ])
    seg_b = np.concatenate([
        v_b[same_h],
        v_b[cross1], v_b[cross1],
        v_b[cross2], v_b[cross2], v_b[cross2],
    ])

    dur_min = (seg_e - seg_s).astype(np.float64) / MIN_NS
    pos = dur_min > 0.0
    seg_sid = seg_sid[pos]
    seg_h = seg_h[pos]
    seg_s = seg_s[pos]
    seg_b = seg_b[pos]
    dur_min = dur_min[pos]

    # Build composite integer key for (sid, hour_idx)
    h_idx = (seg_h // HOUR_NS).astype(np.int64)
    min_h = int(h_idx.min())
    span_h = int(h_idx.max() - min_h + 1)
    comp_key = seg_sid.astype(np.int64) * span_h + (h_idx - min_h)

    # Find first timestamp of I == 0 within each (station, hour)
    is_i0 = seg_b == 0
    is_i1 = seg_b == 1
    is_i2 = seg_b == 2
    is_i3 = seg_b == 3
    is_i4 = seg_b >= 4

    # Map unique composite keys to dense 0..U-1
    uniq_keys, inv = np.unique(comp_key, return_inverse=True)
    U = uniq_keys.shape[0]

    # First zero timestamp per unique key (initialized to int64 max)
    INF_TS = np.iinfo(np.int64).max
    first_zero_ts = np.full(U, INF_TS, dtype=np.int64)
    if np.any(is_i0):
        np.minimum.at(first_zero_ts, inv[is_i0], seg_s[is_i0])

    seg_first_zero = first_zero_ts[inv]
    hit_zero_seg = seg_first_zero < INF_TS
    before_zero = hit_zero_seg & (seg_s < seg_first_zero)

    # Accumulate durations via fast np.bincount!
    tot_min = np.bincount(inv, weights=dur_min, minlength=U)
    m_i0 = np.bincount(inv, weights=np.where(is_i0, dur_min, 0.0), minlength=U)
    m_i1 = np.bincount(inv, weights=np.where(is_i1, dur_min, 0.0), minlength=U)
    m_i2 = np.bincount(inv, weights=np.where(is_i2, dur_min, 0.0), minlength=U)
    m_i3 = np.bincount(inv, weights=np.where(is_i3, dur_min, 0.0), minlength=U)
    m_i4 = np.bincount(inv, weights=np.where(is_i4, dur_min, 0.0), minlength=U)

    pre_i1 = np.bincount(inv, weights=np.where(before_zero & is_i1, dur_min, 0.0), minlength=U)
    pre_i2 = np.bincount(inv, weights=np.where(before_zero & is_i2, dur_min, 0.0), minlength=U)
    pre_i3 = np.bincount(inv, weights=np.where(before_zero & is_i3, dur_min, 0.0), minlength=U)

    # Reconstruct (station_id, date, hour) in Asia/Taipei
    out_sid_code = (uniq_keys // span_h).astype(np.int32)
    out_h_ns = ((uniq_keys % span_h) + min_h) * HOUR_NS
    out_ts = pd.to_datetime(out_h_ns, utc=True).tz_convert("Asia/Taipei")

    res = pd.DataFrame({
        "station_id": sid_uniques[out_sid_code].astype(str),
        "date": out_ts.strftime("%Y-%m-%d"),
        "hour": out_ts.hour.astype(np.int8),
        "raw_total_min": tot_min,
        "raw_min_I0": m_i0,
        "raw_min_I1": m_i1,
        "raw_min_I2": m_i2,
        "raw_min_I3": m_i3,
        "raw_min_Ige4": m_i4,
        "pre_zero_min_I1": pre_i1,
        "pre_zero_min_I2": pre_i2,
        "pre_zero_min_I3": pre_i3,
        "raw_hit_zero": first_zero_ts < INF_TS,
    })
    return res


def run_eval03_raw_tdx_prezero_trajectory(ctx: dict[str, Any]) -> pd.DataFrame:
    """
    Scan raw 2024 (high-freq) & 2025 (Q1 high-freq + Q2-Q4 sparse) TDX snapshots to quantify:
      1. Exact minute-level duration spent at I==0, 1, 2, 3 (pre-zero vs stalling at I=1/I=2!).
      2. Exact difference between true minute-level causal threshold exposure
         int I(I_{t-} > k_hat_{i,s-}) dt computed directly from raw TDX vs panel-level exp_rent_eff
         & panel-level exp_causal_past72h_rent!
    """
    t0 = time.perf_counter()
    print("[Module 3] Running Raw-TDX Minute-Level Pre-Zero Trajectory Forensics (2024 + 2025)...", flush=True)

    r24 = _integrate_raw_tdx_year(2024)
    r25 = _integrate_raw_tdx_year(2025)
    raw_all = pd.concat([r24, r25], ignore_index=True)

    panel = ctx["panel_full"][[
        "station_id", "date", "hour", "year", "month", "weekday",
        "valid_op", "trough_bikes", "exp_rent_eff",
        "k_hat_72h", "exp_empty_only_rent", "exp_causal_past72h_rent", "y_rent", "n_updates",
    ]].copy()
    panel = panel[panel["valid_op"] & panel["trough_bikes"].notna()].reset_index(drop=True)

    m = panel.merge(raw_all, on=["station_id", "date", "hour"], how="inner")
    # Restrict to well-covered hours (raw_total_min >= 50 min, i.e., no blackout gap)
    m = m[m["raw_total_min"] >= 50.0].reset_index(drop=True)

    # Compute exact raw minute-level causal threshold exposure: int I(I_{t-} > k_hat_72h) dt
    # Normalized cleanly to 60-min hour scale if raw_total_min in [50, 60] (actual observed minutes)
    kh = np.rint(m["k_hat_72h"].to_numpy(dtype=np.float64)).astype(np.int32)
    m0 = m["raw_min_I0"].to_numpy(dtype=np.float64)
    m1 = m["raw_min_I1"].to_numpy(dtype=np.float64)
    m2 = m["raw_min_I2"].to_numpy(dtype=np.float64)
    m3 = m["raw_min_I3"].to_numpy(dtype=np.float64)
    mtot = m["raw_total_min"].to_numpy(dtype=np.float64)

    cens_raw_causal = np.where(
        kh == 0, m0,
        np.where(kh == 1, m0 + m1,
                 np.where(kh == 2, m0 + m1 + m2, m0 + m1 + m2 + m3))
    )
    m["raw_exp_causal_khat"] = np.clip(mtot - cens_raw_causal, 0.0, 60.0)
    m["raw_exp_gt0"] = np.clip(mtot - m0, 0.0, 60.0)
    m["diff_rawCausal_minus_panelTrough"] = m["raw_exp_causal_khat"] - m["exp_rent_eff"]
    m["diff_rawCausal_minus_panelCausal72h"] = m["raw_exp_causal_khat"] - m["exp_causal_past72h_rent"]

    top20_empty = set(ctx["top20_rent_empty_24"])
    yr = m["year"].to_numpy()
    mo = m["month"].to_numpy()
    tb = m["trough_bikes"].to_numpy(dtype=np.float64)
    pk = (m["weekday"].to_numpy() == 1) & m["hour"].isin([8, 9, 10, 17, 18, 19]).to_numpy()
    is_t20 = m["station_id"].isin(top20_empty).to_numpy()

    periods = [
        ("2024_HighFreq", yr == 2024),
        ("2025_Q1_HighFreq", (yr == 2025) & (mo <= 3)),
        ("2025_Q2Q4_Sparse", (yr == 2025) & (mo >= 4)),
        ("2024_2025_HighFreq_Combined", (yr == 2024) | ((yr == 2025) & (mo <= 3))),
    ]

    cohorts = [
        ("All_NormalOp", np.ones(len(m), dtype=bool), "All well-covered normal-op station-hours"),
        ("HitZero_trough_eq_0", tb == 0.0, "Hours that hit I==0 (measures PRE-ZERO time spent at I=1,2,3 before hitting 0!)"),
        ("Stall_trough_eq_1", tb == 1.0, "Hours that stall at trough==1 and NEVER hit 0 (broken-bike fingerprint!)"),
        ("Stall_trough_eq_2", tb == 2.0, "Hours that stall at trough==2 and NEVER hit 0 or 1"),
        ("Stall_trough_eq_3", tb == 3.0, "Hours that stall at trough==3 and NEVER hit 0..2"),
        ("Abundant_trough_ge_4", tb >= 4.0, "Abundant-supply hours with trough>=4 (look-ahead bias zone for panel exp_rent_eff!)"),
        ("Top20_Peak_HitZero", is_t20 & pk & (tb == 0.0), "Top-20 chronic empty bottlenecks on weekday peaks hitting I==0"),
        ("Top20_Peak_Stall1", is_t20 & pk & (tb == 1.0), "Top-20 chronic empty bottlenecks on weekday peaks stalling at I==1"),
        ("Top20_Peak_Stall2", is_t20 & pk & (tb == 2.0), "Top-20 chronic empty bottlenecks on weekday peaks stalling at I==2"),
        ("Top20_Peak_All", is_t20 & pk, "All weekday-peak hours at Top-20 chronic empty bottlenecks"),
    ]

    rows: list[dict[str, Any]] = []
    for p_lbl, p_m in periods:
        for c_lbl, c_m, c_note in cohorts:
            mask = p_m & c_m
            n = int(np.sum(mask))
            if n == 0:
                continue
            sub = m.iloc[np.flatnonzero(mask)]
            rc = sub["raw_exp_causal_khat"].to_numpy(dtype=np.float64)
            pt = sub["exp_rent_eff"].to_numpy(dtype=np.float64)
            pc = sub["exp_causal_past72h_rent"].to_numpy(dtype=np.float64)
            d_pt = rc - pt
            d_pc = rc - pc

            # For HitZero cohorts, also compute pre-zero stats specifically among hours that actually passed through I=1
            p_i1 = sub["pre_zero_min_I1"].to_numpy(dtype=np.float64)
            m_i1 = sub["raw_min_I1"].to_numpy(dtype=np.float64)
            m_i2 = sub["raw_min_I2"].to_numpy(dtype=np.float64)
            pos_pre1 = p_i1 > 0.0

            corr_pt = float(np.corrcoef(rc, pt)[0, 1]) if (np.std(rc) > 1e-9 and np.std(pt) > 1e-9) else np.nan
            corr_pc = float(np.corrcoef(rc, pc)[0, 1]) if (np.std(rc) > 1e-9 and np.std(pc) > 1e-9) else np.nan

            rows.append({
                "period": p_lbl,
                "cohort": c_lbl,
                "N_hours": n,
                "Mean_n_updates": float(sub["n_updates"].mean()),
                "Mean_y_rent": float(sub["y_rent"].mean()),
                "Mean_k_hat_72h": float(sub["k_hat_72h"].mean()),
                "Mean_Min_I0": float(sub["raw_min_I0"].mean()),
                "Mean_Min_I1": float(np.mean(m_i1)),
                "Median_Min_I1": float(np.median(m_i1)),
                "P75_Min_I1": float(np.percentile(m_i1, 75)),
                "Mean_Min_I2": float(np.mean(m_i2)),
                "Mean_Min_I3": float(sub["raw_min_I3"].mean()),
                "Mean_PreZero_Min_I1": float(np.mean(p_i1)),
                "Median_PreZero_Min_I1_condPos": float(np.median(p_i1[pos_pre1])) if np.any(pos_pre1) else 0.0,
                "Pct_HitZero_Visited_I1": float(np.mean(pos_pre1) * 100.0),
                "Mean_PreZero_Min_I2": float(sub["pre_zero_min_I2"].mean()),
                "Mean_PreZero_Min_I3": float(sub["pre_zero_min_I3"].mean()),
                "Pct_Stuck_I1_ge15m": float(np.mean(m_i1 >= 15.0) * 100.0),
                "Mean_Raw_Exp_Causal_khat": float(np.mean(rc)),
                "Mean_Panel_Exp_Trough": float(np.mean(pt)),
                "Mean_Panel_Exp_Causal72h": float(np.mean(pc)),
                "Mean_Diff_RawCausal_minus_PanelTrough": float(np.mean(d_pt)),
                "MAE_RawCausal_vs_PanelTrough": float(np.mean(np.abs(d_pt))),
                "Pct_Diff_gt5m_vs_PanelTrough": float(np.mean(np.abs(d_pt) > 5.0) * 100.0),
                "Corr_RawCausal_PanelTrough": corr_pt,
                "Mean_Diff_RawCausal_minus_PanelCausal72h": float(np.mean(d_pc)),
                "MAE_RawCausal_vs_PanelCausal72h": float(np.mean(np.abs(d_pc))),
                "Pct_Diff_gt5m_vs_PanelCausal72h": float(np.mean(np.abs(d_pc) > 5.0) * 100.0),
                "Corr_RawCausal_PanelCausal72h": corr_pc,
                "cohort_note": c_note,
            })

    df_e03 = pd.DataFrame(rows)
    df_e03.to_csv(BENCH_OUT / "eval_03_raw_tdx_prezero_trajectory.csv", index=False)
    print(f"[Module 3] Saved eval_03_raw_tdx_prezero_trajectory.csv ({len(df_e03)} rows) in {time.perf_counter() - t0:.1f}s", flush=True)
    return df_e03


# ---------------------------------------------------------------------------
# Module 4: Ch. 3.6 Real-Data Policy 1-4 User-Regret Scoreboard
# ---------------------------------------------------------------------------

def _eval_policies_on_slice(
    df_sub: pd.DataFrame,
    tuned: dict[str, Any],
    slice_name: str,
    fleet_alloc_map_l60: dict[tuple[str, str, int], int] | None = None,
    fleet_alloc_map_q10: dict[tuple[str, str, int], int] | None = None,
    y_rent_col: str = "y_rent",
    y_ret_col: str = "y_ret",
    slice_note: str = "",
) -> list[dict[str, Any]]:
    """
    Evaluate Ch. 3.6 Policy 1-4 User-Regret Scoreboard (ZERO truck cost!) on a 2025 slice:
      Policy 1 (Status Quo):                  Q0_Incumbent_ActualTDX
      Policy 2 (Simple Heuristics):           Q1_HalfCapacity, Q3_Det_DROB_LD
      Policy 3 (Independent Queue):           Q6_Liang2024_MinimaxSL
      Policy 4 (Primary Flow-Conserving NB2): Q10a_MarkovCoupled_Latent60_FlowCons, Q10a_Latent60_Fleet_Nemp_Greedy
      Policy 4 (Lucas-Critique Ablation):     Q10_MarkovCoupled_NB2_Champion, Q10_Fleet_Nemp_Greedy
    """
    N = len(df_sub)
    if N == 0:
        return []

    beta_star = float(tuned["beta_liang"])
    C_a = df_sub["C_usable"].to_numpy(dtype=np.int32)
    yr = df_sub[y_rent_col].to_numpy(dtype=np.float64)
    yd = df_sub[y_ret_col].to_numpy(dtype=np.float64)
    x_inc = np.clip(df_sub["I_actual_start"].to_numpy(dtype=np.int32), 0, C_a)
    lam_p3 = df_sub["lam_p3f5"].to_numpy(dtype=np.float64)
    mu_p3 = df_sub["mu_p3f5"].to_numpy(dtype=np.float64)
    lam_mk = df_sub["lam_markov_causal"].to_numpy(dtype=np.float64)
    mu_mk = df_sub["mu_markov_champ"].to_numpy(dtype=np.float64)
    mu_mk_l60 = df_sub["mu_markov_latent60"].to_numpy(dtype=np.float64)
    reg = df_sub["nb2_regime_code"].to_numpy(dtype=np.int8)
    dates = df_sub["date"].to_numpy()

    policy_meta = [
        ("Policy_1_StatusQuo", "Q0_Incumbent_ActualTDX"),
        ("Policy_2_SimpleHeuristic", "Q1_HalfCapacity"),
        ("Policy_2_SimpleHeuristic", "Q3_Det_DROB_LD"),
        ("Policy_3_StochasticQueue", "Q6_Liang2024_MinimaxSL"),
        ("Policy_4_MarkovCoupled_NB2_Latent60", "Q10a_MarkovCoupled_Latent60_FlowCons"),
        ("Policy_4_MarkovCoupled_NB2_CausalDep_Ablation", "Q10_MarkovCoupled_NB2_Champion"),
    ]
    keys = list(zip(df_sub["station_id"].to_numpy(), df_sub["date"].to_numpy(), df_sub["hour"].to_numpy(dtype=np.int32)))
    has_fleet_l60 = fleet_alloc_map_l60 is not None
    if has_fleet_l60:
        x_flt_l60 = np.array([fleet_alloc_map_l60.get(k, -1) for k in keys], dtype=np.int32)
        flt_valid_l60 = x_flt_l60 >= 0
        if int(np.sum(flt_valid_l60)) > 0:
            policy_meta.append(("Policy_4_MarkovCoupled_NB2_Latent60_FleetNemp", "Q10a_Latent60_Fleet_Nemp_Greedy"))
        else:
            has_fleet_l60 = False
    else:
        flt_valid_l60 = np.zeros(N, dtype=bool)
        x_flt_l60 = np.zeros(N, dtype=np.int32)

    has_fleet_q10 = fleet_alloc_map_q10 is not None
    if has_fleet_q10:
        x_flt_q10 = np.array([fleet_alloc_map_q10.get(k, -1) for k in keys], dtype=np.int32)
        flt_valid_q10 = x_flt_q10 >= 0
        if int(np.sum(flt_valid_q10)) > 0:
            policy_meta.append(("Policy_4_MarkovCoupled_NB2_CausalDep_FleetNemp", "Q10_Fleet_Nemp_Greedy"))
        else:
            has_fleet_q10 = False
    else:
        flt_valid_q10 = np.zeros(N, dtype=bool)
        x_flt_q10 = np.zeros(N, dtype=np.int32)

    pol_names = [m for _, m in policy_meta]
    lr_vec = {p: np.zeros(N, dtype=np.float64) for p in pol_names}
    ld_vec = {p: np.zeros(N, dtype=np.float64) for p in pol_names}
    sv_vec = {p: np.zeros(N, dtype=np.float64) for p in pol_names}
    st_vec = {p: np.zeros(N, dtype=np.float64) for p in pol_names}
    infeas_a05 = np.zeros(N, dtype=np.float64)

    for c_val in np.unique(C_a):
        idx = np.flatnonzero(C_a == c_val)
        c_int = int(c_val)
        rc = np.arange(idx.shape[0])

        # Realized birth-death user-regret surface (exact non-circular ground truth!)
        Fr, Gr = api.solve_bd_1h_same_cap(yr[idx], yd[idx], c_int, tol=1e-9)
        _, _, pSr = api.solve_bd_first_passage_same_cap(yr[idx], yd[idx], c_int, tol=1e-9)

        # Planned P3+F5 queue (for Q6 & fixed-alpha=0.05 infeasibility diagnostic)
        Fp, Gp = api.solve_bd_1h_same_cap(lam_p3[idx], mu_p3[idx], c_int, tol=1e-9)
        iv6 = api.compute_liang_minimax_interval_batch(Fp, Gp, lam_p3[idx], mu_p3[idx], beta=beta_star)
        iv5 = api.compute_fixed_alpha_interval_batch(Fp, Gp, lam_p3[idx], mu_p3[idx], alpha=0.05)
        infeas_a05[idx] = iv5["infeasible"].astype(np.float64)

        # Planned Q10a (full-60m flow-conserving protagonist) & Q10 (CausalDep diagnostic) with unified n_nodes=3
        Fm_l60, Gm_l60 = np.empty_like(Fp), np.empty_like(Gp)
        Fm, Gm = np.empty_like(Fp), np.empty_like(Gp)
        for rcode, rname in enumerate(REG_KEY_LIST):
            rm = np.flatnonzero(reg[idx] == rcode)
            if rm.shape[0] == 0:
                continue
            ar = tuned["nb2_regimes"][rname]["alpha_rent"]
            ad = tuned["nb2_regimes"][rname]["alpha_ret"]
            Fm_l60[rm], Gm_l60[rm] = api.solve_nb2_quadrature_1h_same_cap(
                lam_p3[idx[rm]], mu_mk_l60[idx[rm]], c_int, ar, ad, n_nodes=3, tol=1e-8
            )
            Fm[rm], Gm[rm] = api.solve_nb2_quadrature_1h_same_cap(
                lam_mk[idx[rm]], mu_mk[idx[rm]], c_int, ar, ad, n_nodes=3, tol=1e-8
            )
        x10a = np.argmin(Fm_l60 + Gm_l60, axis=1).astype(np.int32)
        x10 = np.argmin(Fm + Gm, axis=1).astype(np.int32)

        x_map = {
            "Q0_Incumbent_ActualTDX": x_inc[idx],
            "Q1_HalfCapacity": np.full(idx.shape[0], c_int // 2, dtype=np.int32),
            "Q3_Det_DROB_LD": np.clip(np.rint(lam_p3[idx] - mu_p3[idx]).astype(np.int32), 0, c_int),
            "Q6_Liang2024_MinimaxSL": iv6["l_star"],
            "Q10a_MarkovCoupled_Latent60_FlowCons": x10a,
            "Q10_MarkovCoupled_NB2_Champion": x10,
        }
        if has_fleet_l60:
            x_map["Q10a_Latent60_Fleet_Nemp_Greedy"] = np.clip(np.where(flt_valid_l60[idx], x_flt_l60[idx], x10a), 0, c_int)
        if has_fleet_q10:
            x_map["Q10_Fleet_Nemp_Greedy"] = np.clip(np.where(flt_valid_q10[idx], x_flt_q10[idx], x10), 0, c_int)

        for p_name, xp in x_map.items():
            lr_vec[p_name][idx] = Fr[rc, xp]
            ld_vec[p_name][idx] = Gr[rc, xp]
            sv_vec[p_name][idx] = pSr[rc, xp]
            st_vec[p_name][idx] = xp.astype(np.float64)

    tot_dem = max(float(np.sum(yr + yd)), 1.0)
    loss_q0 = lr_vec["Q0_Incumbent_ActualTDX"] + ld_vec["Q0_Incumbent_ActualTDX"]
    mean_loss_q0 = float(np.mean(loss_q0))

    rows: list[dict[str, Any]] = []
    for tier_lbl, p_name in policy_meta:
        if p_name == "Q10a_Latent60_Fleet_Nemp_Greedy":
            mask_p = flt_valid_l60
        elif p_name == "Q10_Fleet_Nemp_Greedy":
            mask_p = flt_valid_q10
        else:
            mask_p = np.ones(N, dtype=bool)
        n_p = int(np.sum(mask_p))
        lr_p = lr_vec[p_name][mask_p]
        ld_p = ld_vec[p_name][mask_p]
        lt_p = lr_p + ld_p
        sv_p = sv_vec[p_name][mask_p]
        st_p = st_vec[p_name][mask_p]
        dem_p = max(float(np.sum(yr[mask_p] + yd[mask_p])), 1.0)
        q0_p = loss_q0[mask_p]

        mean_lt = float(np.mean(lt_p))
        mean_q0_p = float(np.mean(q0_p))
        rel_vs_q0 = (mean_lt / max(mean_q0_p, 1e-12) - 1.0) * 100.0
        if p_name == "Q0_Incumbent_ActualTDX":
            dm_z, dm_p = 0.0, 1.0
        else:
            dm_z, dm_p = dm_daily_hac(dates[mask_p], lt_p, q0_p)

        rows.append({
            "eval_slice": slice_name,
            "policy_tier": tier_lbl,
            "model": p_name,
            "N_station_hours": n_p,
            "Mean_Target_Stock": float(np.mean(st_p)),
            "Mean_Fill_Ratio_pct": float(np.mean(st_p / np.maximum(C_a[mask_p], 1)) * 100.0),
            "BD_Lost_Rent_hr": float(np.mean(lr_p)),
            "BD_Lost_Ret_hr": float(np.mean(ld_p)),
            "BD_Lost_Trips_hr": mean_lt,
            "Pct_Change_vs_Q0_Incumbent": rel_vs_q0,
            "BD_Realizable_SL_pct": 100.0 * max(0.0, dem_p - float(np.sum(lt_p))) / dem_p,
            "BD_Zero_Fail_Surv_pct": float(np.mean(sv_p) * 100.0),
            "Q5_FixedAlpha05_Infeas_pct": float(np.mean(infeas_a05[mask_p]) * 100.0),
            "DM_z_DailyLost_vs_Q0": dm_z,
            "DM_p_DailyLost_vs_Q0": dm_p,
            "slice_note": slice_note,
        })
    return rows


def _compute_fleet_nemp_greedy_allocations(
    df_snaps: pd.DataFrame,
    tuned: dict[str, Any],
    lam_col: str = "lam_p3f5",
    mu_col: str = "mu_markov_latent60",
    label: str = "Q10a_Latent60_Fleet_Nemp_Greedy",
) -> tuple[dict[tuple[str, str, int], int], float]:
    """
    Solve exact Ch. 3.4 discrete-convex greedy fleet allocation under each (date, hour)'s
    EXACT empirical in-field fleet N_emp(d, h) = sum(I_actual_start) with unified n_nodes=3.
    """
    t0 = time.perf_counter()
    df_s = df_snaps.reset_index(drop=True)
    N = len(df_s)
    C_a = df_s["C_usable"].to_numpy(dtype=np.int32)
    lam_mk = df_s[lam_col].to_numpy(dtype=np.float64)
    mu_mk = df_s[mu_col].to_numpy(dtype=np.float64)
    reg = df_s["nb2_regime_code"].to_numpy(dtype=np.int8)
    x_inc = np.clip(df_s["I_actual_start"].to_numpy(dtype=np.int32), 0, C_a)

    U10: list[np.ndarray | None] = [None] * N
    for c_val in np.unique(C_a):
        idx = np.flatnonzero(C_a == c_val)
        c_int = int(c_val)
        Fm = np.empty((idx.shape[0], c_int + 1), dtype=np.float64)
        Gm = np.empty((idx.shape[0], c_int + 1), dtype=np.float64)
        for rcode, rname in enumerate(REG_KEY_LIST):
            rm = np.flatnonzero(reg[idx] == rcode)
            if rm.shape[0] == 0:
                continue
            ar = tuned["nb2_regimes"][rname]["alpha_rent"]
            ad = tuned["nb2_regimes"][rname]["alpha_ret"]
            Fm[rm], Gm[rm] = api.solve_nb2_quadrature_1h_same_cap(
                lam_mk[idx[rm]], mu_mk[idx[rm]], c_int, ar, ad, n_nodes=3, tol=1e-8
            )
        Utot = Fm + Gm
        for k_loc, gi in enumerate(idx):
            U10[gi] = Utot[k_loc]

    alloc_map: dict[tuple[str, str, int], int] = {}
    sids = df_s["station_id"].to_numpy()
    dts = df_s["date"].to_numpy()
    hrs = df_s["hour"].to_numpy(dtype=np.int32)

    budgets: list[int] = []
    for (dt_v, hr_v), grp_idx in df_s.groupby(["date", "hour"]).groups.items():
        g_arr = np.asarray(grp_idx, dtype=np.int32)
        if g_arr.shape[0] < 115:
            continue
        tot_c = int(np.sum(C_a[g_arr]))
        n_emp = max(0, min(int(np.sum(x_inc[g_arr])), tot_c))
        budgets.append(n_emp)
        x_g = api.greedy_fleet_allocate([U10[i] for i in g_arr], n_emp)
        for k_loc, gi in enumerate(g_arr):
            alloc_map[(str(sids[gi]), str(dts[gi]), int(hrs[gi]))] = int(x_g[k_loc])

    mean_nemp = float(np.mean(budgets)) if budgets else np.nan
    print(f"  Solved {label} across {len(budgets):,} peak snapshots (mean N_emp={mean_nemp:.1f} bikes) in {time.perf_counter() - t0:.1f}s", flush=True)
    return alloc_map, mean_nemp


def run_eval04_policy_scoreboard(
    ctx: dict[str, Any],
    q25: pd.DataFrame,
    matched_meta: pd.DataFrame,
) -> tuple[pd.DataFrame, float]:
    """
    Build Chapter 3.6 Real-Data Policy 1-4 User-Regret Scoreboard (eval_04_policy_scoreboard_2025_real.csv)
    across:
      1. All_2025_NormalOp (unconstrained P1-P4 incl. primary Q10a_Latent60 & diagnostic Q10_CausalDep)
      2. Peak_Hours_2025_07_10_12_16_19 (all 9 peak hours, incl. exact Q10a & Q10 Fleet_Nemp_Greedy!)
      3. Peak_Trigger_07_12_16_Nemp1243 (exact parity with q_04 N_emp=1,243 snapshots!)
      4. Matched_SupplyRich_Peak_NonCircular (from eval_02: sunny peak supply-rich days in matched cells!)
      5. TruckReplenished_Peak_NonCircular (from eval_01: post-truck verified uncensored sunny peaks!)
    """
    t0 = time.perf_counter()
    print("[Module 4] Building Chapter 3.6 Real-Data Policy 1-4 User-Regret Scoreboard (Q10a Latent60 primary, n_nodes=3)...", flush=True)

    q25_m = q25.merge(matched_meta, on=["station_id", "date", "hour"], how="left")
    q25_m["in_matched_cell"] = q25_m["in_matched_cell"].fillna(False)
    q25_m["is_supply_rich"] = q25_m["is_supply_rich"].fillna(False)
    q25_m["is_supply_starved"] = q25_m["is_supply_starved"].fillna(False)

    norm_all = q25_m[
        q25_m["is_full_normal_op"]
        & (~q25_m["is_tdx_blackout"])
        & q25_m["has_complete_weather"]
        & q25_m["has_incumbent_stock"]
    ].reset_index(drop=True)

    # Compute exact Q10a (Latent60 primary) & Q10 (CausalDep diagnostic) Fleet_Nemp_Greedy across ALL peak hours
    peak_all_snaps = norm_all[norm_all["hour"].isin(PEAK_HOURS_SURGE)].reset_index(drop=True)
    fleet_map_l60, mean_nemp_peak = _compute_fleet_nemp_greedy_allocations(
        peak_all_snaps, ctx["tuned"],
        lam_col="lam_p3f5", mu_col="mu_markov_latent60", label="Q10a_Latent60_Fleet_Nemp_Greedy",
    )
    fleet_map_q10, _ = _compute_fleet_nemp_greedy_allocations(
        peak_all_snaps, ctx["tuned"],
        lam_col="lam_markov_causal", mu_col="mu_markov_champ", label="Q10_Fleet_Nemp_Greedy",
    )

    # Also record exact trigger-hour (07, 12, 16) mean N_emp (matches q_04 ~1,243 bikes!)
    trig_sub = norm_all[norm_all["hour"].isin(PEAK_HOURS_TRIGGER)].reset_index(drop=True)
    trig_snaps = trig_sub.groupby(["date", "hour"]).agg(n_stn=("station_id", "size"), tot_b=("I_actual_start", "sum"))
    trig_nemp = float(trig_snaps[trig_snaps["n_stn"] >= 115]["tot_b"].mean())

    rows: list[dict[str, Any]] = []

    # 1. All_2025_NormalOp
    print("  Evaluating Slice 1/5: All_2025_NormalOp (1.02M station-hours)...", flush=True)
    rows.extend(_eval_policies_on_slice(
        norm_all, ctx["tuned"], "All_2025_NormalOp",
        fleet_alloc_map_l60=None, fleet_alloc_map_q10=None,
        slice_note="All 2025 normal-op non-blackout station-hours (123 stations; unconstrained P1-P4, n_nodes=3)",
    ))

    # 2. Peak_Hours_2025_07_10_12_16_19
    pk9 = norm_all[norm_all["hour"].isin(PEAK_HOURS_MATCH)].reset_index(drop=True)
    print(f"  Evaluating Slice 2/5: Peak_Hours_2025_07_10_12_16_19 (N={len(pk9):,})...", flush=True)
    rows.extend(_eval_policies_on_slice(
        pk9, ctx["tuned"], "Peak_Hours_2025_07_10_12_16_19",
        fleet_alloc_map_l60=fleet_map_l60, fleet_alloc_map_q10=fleet_map_q10,
        slice_note="All 2025 peak hours (07-10, 12, 16-19) incl. exact empirical fleet N_emp greedy allocation (Q10a primary)",
    ))

    # 3. Peak_Trigger_07_12_16_Nemp1243
    print(f"  Evaluating Slice 3/5: Peak_Trigger_07_12_16_Nemp1243 (N={len(trig_sub):,}, mean N_emp={trig_nemp:.1f})...", flush=True)
    rows.extend(_eval_policies_on_slice(
        trig_sub, ctx["tuned"], "Peak_Trigger_07_12_16_Nemp1243",
        fleet_alloc_map_l60=fleet_map_l60, fleet_alloc_map_q10=fleet_map_q10,
        slice_note=f"2025 rebalancing trigger hours (07, 12, 16) at exact empirical fleet N_emp={trig_nemp:.1f} bikes (Q10a primary)",
    ))

    # 4. Matched_SupplyRich_Peak_NonCircular
    rich_sl = norm_all[norm_all["in_matched_cell"] & norm_all["is_supply_rich"]].reset_index(drop=True)
    print(f"  Evaluating Slice 4/5: Matched_SupplyRich_Peak_NonCircular (N={len(rich_sl):,})...", flush=True)
    rows.extend(_eval_policies_on_slice(
        rich_sl, ctx["tuned"], "Matched_SupplyRich_Peak_NonCircular",
        fleet_alloc_map_l60=fleet_map_l60, fleet_alloc_map_q10=fleet_map_q10,
        slice_note="Non-circular sunny semester-weekday peak Supply-Rich days in exact matched cells (eval_02)",
    ))

    # 5. TruckReplenished_Peak_NonCircular
    trk_sl = norm_all[
        (norm_all["rain_1h_mm"] == 0.0)
        & (norm_all["weekday"] == 1)
        & (norm_all["semester"] == 1)
        & norm_all["hour"].isin(PEAK_HOURS_SURGE)
        & (norm_all["prev_net_truck_in"] >= 10.0)
        & (norm_all["trough_bikes"] >= 1.0)
    ].reset_index(drop=True)
    print(f"  Evaluating Slice 5/5: TruckReplenished_Peak_NonCircular (N={len(trk_sl):,})...", flush=True)
    rows.extend(_eval_policies_on_slice(
        trk_sl, ctx["tuned"], "TruckReplenished_Peak_NonCircular",
        fleet_alloc_map_l60=fleet_map_l60, fleet_alloc_map_q10=fleet_map_q10,
        slice_note="Non-circular sunny semester-weekday peak hours immediately after verified truck drop (eval_01)",
    ))

    df_e04 = pd.DataFrame(rows)
    df_e04.to_csv(BENCH_OUT / "eval_04_policy_scoreboard_2025_real.csv", index=False)
    df_e04.to_csv(BASE_OUT / "eval_baseline_policy_scoreboard.csv", index=False)
    print(f"[Module 4] Saved eval_04_policy_scoreboard_2025_real.csv ({len(df_e04)} rows) in {time.perf_counter() - t0:.1f}s", flush=True)
    return df_e04, trig_nemp


# ---------------------------------------------------------------------------
# Module 5: Ch. 3.6 Exposure Arbiter Inside Queue User-Regret Scoreboard
# ---------------------------------------------------------------------------

def run_eval05_exposure_arbiter_ch36(
    ctx: dict[str, Any],
    q25: pd.DataFrame,
    matched_meta: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compare CONST_60 vs EXP_EMPTY_ONLY vs EXP_CAUSAL_PAST72H vs EXP_TROUGH (plus Oracle_Realized_Y)
    inside the Ch. 3.3/3.6 M_t/M_t/1/C_i Queue User-Regret Scoreboard (Q6_Liang2024_MinimaxSL &
    Q7_EqualUDF_MinLost & Q9_NB2_RiskAware) across non-circular Supply-Rich & Truck-Replenished slices!
    """
    t0 = time.perf_counter()
    print("[Module 5] Running Ch. 3.6 Exposure Arbiter inside M_t/M_t/1/C_i Queue User-Regret Scoreboard...", flush=True)

    beta_star = float(ctx["tuned"]["beta_liang"])
    top20_empty = set(ctx["top20_rent_empty_24"])

    q25_m = q25.merge(matched_meta, on=["station_id", "date", "hour"], how="left")
    q25_m["in_matched_cell"] = q25_m["in_matched_cell"].fillna(False)
    q25_m["is_supply_rich"] = q25_m["is_supply_rich"].fillna(False)
    q25_m["is_supply_starved"] = q25_m["is_supply_starved"].fillna(False)

    base = (
        q25_m["is_full_normal_op"]
        & (~q25_m["is_tdx_blackout"])
        & q25_m["has_complete_weather"]
        & q25_m["has_incumbent_stock"]
        & q25_m["lam_P3F5_CAUSAL72H"].notna()
        & q25_m["mu_P3F5_CAUSAL72H"].notna()
    )
    sunny_pk_10 = base & (q25_m["rain_1h_mm"] == 0.0) & (q25_m["weekday"] == 1) & (q25_m["semester"] == 1) & q25_m["hour"].isin(PEAK_HOURS_SURGE)

    arbiter_slices = [
        (
            "TruckReplenished_PostTruck_NextHr_Uncens",
            q25_m[sunny_pk_10 & (q25_m["prev_net_truck_in"] >= 10.0) & (q25_m["trough_bikes"] >= 1.0)].reset_index(drop=True),
            "y_rent", "y_ret",
            "Exogenous truck-replenished sunny peak hours (eval_01; trough>=1)",
        ),
        (
            "TruckReplenished_ChronicEmpty_Top20_Uncens",
            q25_m[sunny_pk_10 & q25_m["station_id"].isin(top20_empty) & (q25_m["prev_net_truck_in"] >= 10.0) & (q25_m["trough_bikes"] >= 1.0)].reset_index(drop=True),
            "y_rent", "y_ret",
            "Top-20 chronic empty bottlenecks after verified truck drop (eval_01; trough>=1)",
        ),
        (
            "Matched_SupplyRich_Peak_AllCells",
            q25_m[base & q25_m["in_matched_cell"] & q25_m["is_supply_rich"]].reset_index(drop=True),
            "y_rent", "y_ret",
            "Non-circular Supply-Rich sunny peak days across all matched cells (eval_02)",
        ),
        (
            "Matched_TwoSided_Uncensored_Peak",
            q25_m[base & q25_m["in_matched_cell"] & q25_m["is_supply_rich"] & (q25_m["minutes_full"] == 0.0)].reset_index(drop=True),
            "y_rent", "y_ret",
            "Strictly two-sided uncensored sunny peak hours (trough>=5 & minutes_full==0) in matched cells",
        ),
        (
            "Matched_SupplyRich_Peak_Top20Empty",
            q25_m[base & q25_m["in_matched_cell"] & q25_m["is_supply_rich"] & q25_m["station_id"].isin(top20_empty)].reset_index(drop=True),
            "y_rent", "y_ret",
            "Non-circular Supply-Rich sunny peak days across Top-20 chronic empty bottlenecks (eval_02)",
        ),
        (
            "Matched_StarvedDays_ScoredVs_CellSupplyRichMean",
            q25_m[base & q25_m["in_matched_cell"] & q25_m["is_supply_starved"] & (q25_m["n_rich"] >= 3) & (q25_m["n_starved"] >= 3)].reset_index(drop=True),
            "mean_y_rich", "mean_yret_rich",
            "Counterfactual Queue Arbiter: Supply-Starved peak plans scored on exact cell Supply-Rich mean (Y+_rich, Y-_rich)",
        ),
        (
            "Matched_StarvedDays_Top20Empty_ScoredVs_CellSupplyRichMean",
            q25_m[base & q25_m["in_matched_cell"] & q25_m["is_supply_starved"] & q25_m["station_id"].isin(top20_empty)].reset_index(drop=True),
            "mean_y_rich", "mean_yret_rich",
            "Counterfactual Queue Arbiter: Top-20 chronic empty Supply-Starved plans scored on exact cell Supply-Rich mean",
        ),
        (
            "Contrast_All2025_Peak_Top20Empty_Naive",
            q25_m[base & q25_m["station_id"].isin(top20_empty) & q25_m["hour"].isin(PEAK_HOURS_MATCH)].reset_index(drop=True),
            "y_rent", "y_ret",
            "Naive baseline (includes censored empty hours!) for contrast against non-circular slices above",
        ),
    ]

    regimes = [
        ("CONST_60", "CONST60"),
        ("EXP_EMPTY_ONLY", "EMPTY"),
        ("EXP_EMPTY_Rent_CONST60_Ret", "EMPTY_RENT_CONST60_RET"),
        ("EXP_CAUSAL_PAST72H", "CAUSAL72H"),
        ("EXP_TROUGH", "TROUGH"),
        ("Oracle_Realized_Y", "ORACLE"),
    ]
    model_specs = [
        ("P3+F5", "P3F5"),
        ("HYB_B3+F5", "HYBB3F5"),
    ]

    rows: list[dict[str, Any]] = []
    for sl_name, sub, yr_col, yd_col, sl_note in arbiter_slices:
        N = len(sub)
        if N == 0:
            continue
        t_sl = time.perf_counter()
        print(f"  [Eval 05] Slice {sl_name} (N={N:,})...", flush=True)
        C_a = sub["C_usable"].to_numpy(dtype=np.int32)
        yr = sub[yr_col].to_numpy(dtype=np.float64)
        yd = sub[yd_col].to_numpy(dtype=np.float64)
        reg = sub["nb2_regime_code"].to_numpy(dtype=np.int8)
        dates_s = sub["date"].to_numpy()
        tot_dem = max(float(np.sum(yr + yd)), 1.0)

        # Precompute realized BD surfaces by capacity ONCE per slice!
        Fr_by_C: dict[int, np.ndarray] = {}
        Gr_by_C: dict[int, np.ndarray] = {}
        pSr_by_C: dict[int, np.ndarray] = {}
        idx_by_C: dict[int, np.ndarray] = {}
        for c_val in np.unique(C_a):
            c_int = int(c_val)
            idx = np.flatnonzero(C_a == c_int)
            idx_by_C[c_int] = idx
            Fr_by_C[c_int], Gr_by_C[c_int] = api.solve_bd_1h_same_cap(yr[idx], yd[idx], c_int, tol=1e-9)
            _, _, pSr_by_C[c_int] = api.solve_bd_first_passage_same_cap(yr[idx], yd[idx], c_int, tol=1e-9)

        for m_lbl, m_code in model_specs:
            # Evaluate each exposure regime & store per-row loss arrays for paired tests vs CONST_60
            loss_q6_ref = None
            loss_q7_ref = None
            loss_q9_ref = None

            for r_lbl, r_code in regimes:
                if r_code == "ORACLE":
                    la = np.clip(yr.copy(), 0.0, 400.0)
                    mu = np.clip(yd.copy(), 0.0, 400.0)
                elif r_code == "EMPTY_RENT_CONST60_RET":
                    la = np.clip(sub[f"lam_{m_code}_EMPTY"].to_numpy(dtype=np.float64), 0.0, 400.0)
                    mu = np.clip(sub[f"mu_{m_code}_CONST60"].to_numpy(dtype=np.float64), 0.0, 400.0)
                else:
                    la = np.clip(sub[f"lam_{m_code}_{r_code}"].to_numpy(dtype=np.float64), 0.0, 400.0)
                    mu = np.clip(sub[f"mu_{m_code}_{r_code}"].to_numpy(dtype=np.float64), 0.0, 400.0)

                l6_r, l6_d, s6, x6_all = np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N)
                l7_r, l7_d, s7, x7_all = np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N)
                l9_r, l9_d, s9, x9_all = np.zeros(N), np.zeros(N), np.zeros(N), np.zeros(N)
                inf5 = np.zeros(N)

                for c_int, idx in idx_by_C.items():
                    rc = np.arange(idx.shape[0])
                    Fr, Gr, pSr = Fr_by_C[c_int], Gr_by_C[c_int], pSr_by_C[c_int]

                    Fp, Gp = api.solve_bd_1h_same_cap(la[idx], mu[idx], c_int, tol=1e-9)
                    iv6 = api.compute_liang_minimax_interval_batch(Fp, Gp, la[idx], mu[idx], beta=beta_star)
                    iv5 = api.compute_fixed_alpha_interval_batch(Fp, Gp, la[idx], mu[idx], alpha=0.05)
                    x6 = iv6["l_star"]
                    x7 = np.argmin(Fp + Gp, axis=1).astype(np.int32)

                    # NB2 risk-aware Q9 (unified n_nodes=3)
                    Fnb, Gnb = np.empty_like(Fp), np.empty_like(Gp)
                    for rcode, rname in enumerate(REG_KEY_LIST):
                        rm = np.flatnonzero(reg[idx] == rcode)
                        if rm.shape[0] == 0:
                            continue
                        ar = ctx["tuned"]["nb2_regimes"][rname]["alpha_rent"]
                        ad = ctx["tuned"]["nb2_regimes"][rname]["alpha_ret"]
                        Fnb[rm], Gnb[rm] = api.solve_nb2_quadrature_1h_same_cap(
                            la[idx[rm]], mu[idx[rm]], c_int, ar, ad, n_nodes=3, tol=1e-8
                        )
                    x9 = np.argmin(Fnb + Gnb, axis=1).astype(np.int32)

                    l6_r[idx], l6_d[idx], s6[idx], x6_all[idx] = Fr[rc, x6], Gr[rc, x6], pSr[rc, x6], x6
                    l7_r[idx], l7_d[idx], s7[idx], x7_all[idx] = Fr[rc, x7], Gr[rc, x7], pSr[rc, x7], x7
                    l9_r[idx], l9_d[idx], s9[idx], x9_all[idx] = Fr[rc, x9], Gr[rc, x9], pSr[rc, x9], x9
                    inf5[idx] = iv5["infeasible"].astype(np.float64)

                lt6 = l6_r + l6_d
                lt7 = l7_r + l7_d
                lt9 = l9_r + l9_d

                if r_lbl == "CONST_60":
                    loss_q6_ref = lt6.copy()
                    loss_q7_ref = lt7.copy()
                    loss_q9_ref = lt9.copy()

                for pol_lbl, lr_v, ld_v, lt_v, sv_v, x_v, ref_v in [
                    ("Q6_Liang2024_MinimaxSL", l6_r, l6_d, lt6, s6, x6_all, loss_q6_ref),
                    ("Q7_EqualUDF_MinLost", l7_r, l7_d, lt7, s7, x7_all, loss_q7_ref),
                    ("Q9_NB2_RiskAware", l9_r, l9_d, lt9, s9, x9_all, loss_q9_ref),
                ]:
                    mean_lt = float(np.mean(lt_v))
                    mean_ref = float(np.mean(ref_v))
                    delta_pct = (mean_lt / max(mean_ref, 1e-12) - 1.0) * 100.0
                    if r_lbl == "CONST_60":
                        t_s, p_ts, p_ws, dm_z, dm_p = 0.0, 1.0, 1.0, 0.0, 1.0
                    else:
                        t_s, p_ts, p_ws = paired_tests_vs_ref(lt_v, ref_v)
                        dm_z, dm_p = dm_daily_hac(dates_s, lt_v, ref_v)

                    rows.append({
                        "eval_slice": sl_name,
                        "demand_model": m_lbl,
                        "queue_policy": pol_lbl,
                        "exposure_regime": r_lbl,
                        "N_hours": int(N),
                        "Mean_Eval_Lam_hr": float(np.mean(yr)),
                        "Mean_Eval_Mu_hr": float(np.mean(yd)),
                        "Mean_Plan_Lam_hr": float(np.mean(la)),
                        "Mean_Plan_Mu_hr": float(np.mean(mu)),
                        "Mean_Target_Stock": float(np.mean(x_v)),
                        "BD_Lost_Rent_hr": float(np.mean(lr_v)),
                        "BD_Lost_Ret_hr": float(np.mean(ld_v)),
                        "BD_Lost_Trips_hr": mean_lt,
                        "Delta_Lost_vs_CONST60_pct": delta_pct,
                        "BD_Realizable_SL_pct": 100.0 * max(0.0, tot_dem - float(np.sum(lt_v))) / tot_dem,
                        "BD_Zero_Fail_Surv_pct": float(np.mean(sv_v) * 100.0),
                        "Q5_FixedAlpha05_Infeas_pct": float(np.mean(inf5) * 100.0),
                        "Paired_t_Lost_vs_CONST60": t_s,
                        "Paired_p_Lost_vs_CONST60": p_ts,
                        "Wilcoxon_p_Lost_vs_CONST60": p_ws,
                        "DM_z_DailyLost_vs_CONST60": dm_z,
                        "DM_p_DailyLost_vs_CONST60": dm_p,
                        "slice_note": sl_note,
                    })

    df_e05 = pd.DataFrame(rows)
    df_e05.to_csv(BENCH_OUT / "eval_05_exposure_ablation_ch36_score.csv", index=False)
    print(f"[Module 5] Saved eval_05_exposure_ablation_ch36_score.csv ({len(df_e05)} rows) in {time.perf_counter() - t0:.1f}s", flush=True)
    return df_e05


# ---------------------------------------------------------------------------
# Module 6: Integrity Audit & SHA-256 Master Summary Manifest
# ---------------------------------------------------------------------------

def build_eval_summary_manifest(
    ctx: dict[str, Any],
    df_e01: pd.DataFrame,
    df_e02: pd.DataFrame,
    df_e03: pd.DataFrame,
    df_e04: pd.DataFrame,
    df_e05: pd.DataFrame,
    trig_nemp: float,
    total_sec: float,
) -> dict[str, Any]:
    print("[Module 6] Running final integrity audit & writing eval_summary.json...", flush=True)

    artifact_files = sorted(
        list(BASE_OUT.glob("*.csv")) + list(BENCH_OUT.glob("*.csv"))
    )
    sha_map: dict[str, Any] = {}
    audit_issues: list[str] = []
    for fp in artifact_files:
        rel = str(fp.relative_to(SIM_DIR))
        df_c = pd.read_csv(fp)
        num = df_c.select_dtypes(include=[np.number])
        n_inf = int(np.isinf(num.to_numpy(dtype=np.float64)).sum()) if num.shape[1] > 0 else 0
        if n_inf > 0:
            audit_issues.append(f"{rel}: {n_inf} inf values")
        sha_map[rel] = {
            "sha256": sha256_file(fp),
            "bytes": int(fp.stat().st_size),
            "shape": [int(df_c.shape[0]), int(df_c.shape[1])],
        }

    # Check zero hardcoded absolute home paths in all .py files under simulation_eval/
    forbidden = "/" + "Users/"
    hardcoded_hits: list[str] = []
    for pf in sorted(SIM_DIR.rglob("*.py")):
        if forbidden in pf.read_text(encoding="utf-8"):
            hardcoded_hits.append(str(pf.relative_to(SIM_DIR)))

    # Extract key headline metrics for rapid verification and notebook banners
    e01_hl = df_e01[
        (df_e01["slice_name"] == "Rent_PostTruck_NextHr_Verified_Uncens") & (df_e01["model"] == "P3+F5")
    ][["exposure_regime", "N_hours", "Mean_Obs_Y", "Pred_60m", "Bias_pct", "MSE_Y", "MAE_Y", "DM_z_DailyMSE_vs_CONST60", "DM_p_DailyMSE_vs_CONST60"]].to_dict(orient="records")

    e02_gap = df_e02[df_e02["section"] == "Suppressed_Demand_Gap"][[
        "scope", "N_matched_cells", "N_rich_obs", "N_starved_obs",
        "Mean_Y_SupplyRich", "Mean_Y_SupplyStarved", "Suppressed_Gap_Bikes_hr", "Ratio_Rich_over_Starved",
    ]].to_dict(orient="records")

    e02_eval = df_e02[
        (df_e02["section"] == "ModelEval_vs_SupplyRich")
        & (df_e02["scope"].isin(["ObsY_on_SupplyRich_AllMatched", "ObsY_on_SupplyRich_Top20Empty", "StarvedPred_vs_CellRichMean_Top20Empty"]))
        & (df_e02["model"] == "P3+F5")
    ][["scope", "exposure_regime", "Mean_Y_SupplyRich", "Pred_60m", "Bias_pct_vs_SupplyRich", "MSE_vs_SupplyRich", "DM_z_Daily_vs_CONST60"]].to_dict(orient="records")

    e03_hl = df_e03[
        (df_e03["period"] == "2024_2025_HighFreq_Combined")
        & (df_e03["cohort"].isin(["HitZero_trough_eq_0", "Stall_trough_eq_1", "Stall_trough_eq_2", "Abundant_trough_ge_4", "Top20_Peak_HitZero", "Top20_Peak_Stall1"]))
    ][[
        "cohort", "N_hours", "Mean_Min_I0", "Mean_Min_I1", "Median_Min_I1",
        "Mean_PreZero_Min_I1", "Median_PreZero_Min_I1_condPos", "Pct_Stuck_I1_ge15m",
        "Mean_Raw_Exp_Causal_khat", "Mean_Panel_Exp_Trough", "Mean_Panel_Exp_Causal72h",
        "MAE_RawCausal_vs_PanelTrough", "MAE_RawCausal_vs_PanelCausal72h",
    ]].to_dict(orient="records")

    e04_hl = df_e04[df_e04["eval_slice"].isin(["All_2025_NormalOp", "Peak_Trigger_07_12_16_Nemp1243", "Matched_SupplyRich_Peak_NonCircular", "TruckReplenished_Peak_NonCircular"])][[
        "eval_slice", "policy_tier", "model", "N_station_hours", "BD_Lost_Trips_hr",
        "Pct_Change_vs_Q0_Incumbent", "BD_Realizable_SL_pct", "BD_Zero_Fail_Surv_pct",
    ]].to_dict(orient="records")

    e05_hl = df_e05[
        (df_e05["demand_model"] == "P3+F5")
        & (df_e05["queue_policy"] == "Q6_Liang2024_MinimaxSL")
    ][[
        "eval_slice", "exposure_regime", "N_hours", "Mean_Eval_Lam_hr", "Mean_Plan_Lam_hr",
        "BD_Lost_Trips_hr", "Delta_Lost_vs_CONST60_pct", "BD_Realizable_SL_pct", "DM_z_DailyLost_vs_CONST60", "DM_p_DailyLost_vs_CONST60",
    ]].to_dict(orient="records")

    base_summary = {
        "stage": "Stage_1_Real_2024_2025_Data_Only",
        "zero_truck_cost_policy": True,
        "zero_2025_leakage": True,
        "portable_relative_paths_pass": len(hardcoded_hits) == 0,
        "mean_empirical_fleet_Nemp_trigger_07_12_16": trig_nemp,
        "suppressed_demand_gap_summary": e02_gap,
        "policy_scoreboard_highlights": e04_hl,
    }
    with open(BASE_OUT / "eval_baseline_summary.json", "w", encoding="utf-8") as f:
        json.dump(base_summary, f, indent=2)

    # Include eval_baseline_summary.json in master SHA-256 map too
    bp = BASE_OUT / "eval_baseline_summary.json"
    sha_map[str(bp.relative_to(SIM_DIR))] = {
        "sha256": sha256_file(bp),
        "bytes": int(bp.stat().st_size),
    }

    master_summary = {
        "engine_version": "Ch3.6_Stage1_RealData_NonCircular_Eval_v1.0",
        "stage": "Stage_1_Real_2024_2025_Data_Only_No_Synthetic_Simulation",
        "zero_truck_cost_policy": True,
        "zero_2025_leakage": True,
        "portable_relative_paths_pass": len(hardcoded_hits) == 0,
        "hardcoded_path_hits": hardcoded_hits,
        "audit_issues": audit_issues,
        "total_runtime_seconds": round(total_sec, 2),
        "p3_causal72h_parity_diff_vs_exp10": ctx["p3_c72_parity_diff"],
        "mean_empirical_fleet_Nemp_trigger_07_12_16": trig_nemp,
        "top20_rent_empty_bottlenecks_2024": ctx["top20_rent_empty_24"],
        "top20_ret_full_bottlenecks_2024": ctx["top20_ret_full_24"],
        "highlights": {
            "eval_01_post_truck_p3f5": e01_hl,
            "eval_02_suppressed_gap": e02_gap,
            "eval_02_model_eval_p3f5": e02_eval,
            "eval_03_prezero_highfreq": e03_hl,
            "eval_04_policy_scoreboard": e04_hl,
            "eval_05_exposure_arbiter_q6_p3f5": e05_hl,
        },
        "artifacts_sha256": sha_map,
    }
    with open(BENCH_OUT / "eval_summary.json", "w", encoding="utf-8") as f:
        json.dump(master_summary, f, indent=2)

    assert len(audit_issues) == 0, f"Integrity audit failed: {audit_issues}"
    assert len(hardcoded_hits) == 0, f"Hardcoded absolute path found in: {hardcoded_hits}"
    print(f"[Module 6] Integrity Audit PASSED (0 infs, 0 hardcoded paths, {len(sha_map)} verified artifacts).", flush=True)
    return master_summary


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--finish-03-05", action="store_true", help="Regenerate eval_03, eval_05, and eval_summary.json using cached 4-regime predictions and saved eval_01/02/04.")
    parser.add_argument("--refresh-04-05", action="store_true", help="Refresh eval_04 (Q10a Latent60 primary, n_nodes=3), eval_05 (two-sided uncensored + decoupled regime), and eval_summary.json.")
    args = parser.parse_args()

    t_start = time.perf_counter()
    if args.refresh_04_05:
        ctx = build_2024_bottlenecks_and_4regime_predictions()
        _, q25_enriched = run_eval01_truck_surge_natural_exp(ctx)
        _, matched_meta = run_eval02_matched_peak_supply_audit(ctx, q25_enriched)
        df_e01 = pd.read_csv(BENCH_OUT / "eval_01_truck_surge_natural_exp.csv")
        df_e02 = pd.read_csv(BENCH_OUT / "eval_02_matched_peak_supply_audit.csv")
        df_e03 = pd.read_csv(BENCH_OUT / "eval_03_raw_tdx_prezero_trajectory.csv")
        df_e04, trig_nemp = run_eval04_policy_scoreboard(ctx, q25_enriched, matched_meta)
        df_e05 = run_eval05_exposure_arbiter_ch36(ctx, q25_enriched, matched_meta)
        total_sec = time.perf_counter() - t_start
        build_eval_summary_manifest(ctx, df_e01, df_e02, df_e03, df_e04, df_e05, trig_nemp, total_sec)
        print(f"\n=== Refreshed eval_04 + eval_05 + eval_summary.json in {total_sec:.1f}s ===", flush=True)
        return

    if args.finish_03_05:
        ctx = build_2024_bottlenecks_and_4regime_predictions()
        # Recompute lightweight truck flags & matched_meta (~5s) without rerunning eval_04 (already saved!)
        _, q25_enriched = run_eval01_truck_surge_natural_exp(ctx)
        _, matched_meta = run_eval02_matched_peak_supply_audit(ctx, q25_enriched)
        df_e03 = run_eval03_raw_tdx_prezero_trajectory(ctx)
        df_e05 = run_eval05_exposure_arbiter_ch36(ctx, q25_enriched, matched_meta)
        df_e01 = pd.read_csv(BENCH_OUT / "eval_01_truck_surge_natural_exp.csv")
        df_e02 = pd.read_csv(BENCH_OUT / "eval_02_matched_peak_supply_audit.csv")
        df_e04 = pd.read_csv(BENCH_OUT / "eval_04_policy_scoreboard_2025_real.csv")
        trig_sub = q25_enriched[
            q25_enriched["is_full_normal_op"]
            & (~q25_enriched["is_tdx_blackout"])
            & q25_enriched["has_complete_weather"]
            & q25_enriched["has_incumbent_stock"]
            & q25_enriched["hour"].isin(PEAK_HOURS_TRIGGER)
        ]
        trig_snaps = trig_sub.groupby(["date", "hour"]).agg(n_stn=("station_id", "size"), tot_b=("I_actual_start", "sum"))
        trig_nemp = float(trig_snaps[trig_snaps["n_stn"] >= 115]["tot_b"].mean())
        total_sec = time.perf_counter() - t_start
        build_eval_summary_manifest(ctx, df_e01, df_e02, df_e03, df_e04, df_e05, trig_nemp, total_sec)
        print(f"\n=== Finished eval_03 + eval_05 + eval_summary.json in {total_sec:.1f}s ===", flush=True)
        return

    ctx = build_2024_bottlenecks_and_4regime_predictions()
    df_e01, q25_enriched = run_eval01_truck_surge_natural_exp(ctx)
    df_e02, matched_meta = run_eval02_matched_peak_supply_audit(ctx, q25_enriched)
    df_e03 = run_eval03_raw_tdx_prezero_trajectory(ctx)
    df_e04, trig_nemp = run_eval04_policy_scoreboard(ctx, q25_enriched, matched_meta)
    df_e05 = run_eval05_exposure_arbiter_ch36(ctx, q25_enriched, matched_meta)
    total_sec = time.perf_counter() - t_start
    build_eval_summary_manifest(ctx, df_e01, df_e02, df_e03, df_e04, df_e05, trig_nemp, total_sec)
    print(f"\n=== ALL Ch. 3.6 Stage-1 Real-Data Evaluation Artifacts DONE in {total_sec:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()

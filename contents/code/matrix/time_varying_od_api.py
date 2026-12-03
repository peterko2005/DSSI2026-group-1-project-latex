"""
Lightweight Importable Runtime API for Chapter 3.4.1 Time-Varying Open-Network OD Matrix.

Loads compact factorized/daily parameters (~15-30 MB) from
`test/outputs_od_benchmark/od_champion_model_bundle.npz` instead of bloated multi-GB
dense (365 x 24 x 123 x 124) tensors.

All paths are strictly portable relative paths (zero hardcoded host paths).

Usage
-----
>>> from time_varying_od_api import TimeVaryingODModel
>>> od = TimeVaryingODModel()
>>> P = od.get_dynamic_matrix("2025-03-12", 8)            # 123 x 124 DataFrame, rows sum to 1.0
>>> K = od.get_delay_kernel("2025-03-12", 8)              # dict: p_same_hour, p_next_hour, p_ge2_hour
>>> mu_out = od.get_outside_inflow("2025-03-12", 8)       # 123-station Series (bikes/hr, OD7 P3+F5)
>>> mu_net = od.convolve_returns("2025-03-12", 8, lam_8, lam_7)  # 123-station Series (bikes/hr)
"""
from __future__ import annotations

import json
import math
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

OUTSIDE_ID = "區外"
PERIODS = ("學期", "假期")
DAY_REGIMES = ("mon_thu_work", "fri_work", "sat_off", "sun_holiday")


class TimeVaryingODModel:
    """Compact runtime engine for 123-station Time-Varying Open-Network OD Markov Matrix."""

    def __init__(self, bundle_path: str | Path | None = None, metadata_path: str | Path | None = None) -> None:
        base_dir = Path(__file__).resolve().parent
        default_dir = base_dir / "test" / "outputs_od_benchmark"
        self.bundle_path = Path(bundle_path) if bundle_path is not None else (default_dir / "od_champion_model_bundle.npz")
        self.metadata_path = Path(metadata_path) if metadata_path is not None else (default_dir / "od_champion_metadata.json")

        if not self.bundle_path.is_file():
            raise FileNotFoundError(
                f"Runtime bundle not found at {self.bundle_path}. Run `test/od_benchmark_engine.py` first."
            )

        data = np.load(self.bundle_path, allow_pickle=False)
        self.stations: list[str] = [str(x) for x in data["stations"].tolist()]
        self.dests: list[str] = [str(x) for x in data["dests"].tolist()]
        self.n_stations: int = len(self.stations)
        self.sid_to_i: dict[str, int] = {s: i for i, s in enumerate(self.stations)}

        # Base 192-regime arrays (cast to float64 and renormalize on load for <1e-14 exactness!)
        self._P_od4 = data["P_od4_192"].astype(np.float64)
        self._P_od4 /= self._P_od4.sum(axis=-1, keepdims=True)
        self._P_od5_base = data["P_od5_base_192"].astype(np.float64)
        self._P_od5_base /= self._P_od5_base.sum(axis=-1, keepdims=True)
        self._K_same = data["K_same_192"].astype(np.float64)
        self._K_next = data["K_next_192"].astype(np.float64)
        self._K_ge2 = data["K_ge2_192"].astype(np.float64)
        k_sum = np.maximum(self._K_same + self._K_next + self._K_ge2, 1e-12)
        self._K_same /= k_sum
        self._K_next /= k_sum
        self._K_ge2 /= k_sum
        self._out_static_hr = data["out_static_192_hr"].astype(np.float64)

        # Compact dynamic factors
        self._siphon_ops = data["siphon_ops"].astype(np.float64)
        self._d_human_km = data["d_human_km"].astype(np.float64)
        self._mrt_vec = data["mrt_vec"].astype(np.float64)

        self._all_dts: list[str] = [str(x) for x in data["all_dts"].tolist()]
        self._all_dates: list[str] = [str(x) for x in data["all_dates"].tolist()]
        self._dt_to_idx: dict[str, int] = {dt: i for i, dt in enumerate(self._all_dts)}
        self._date_to_idx: dict[str, int] = {d: i for i, d in enumerate(self._all_dates)}

        self._reg_ids = data["all_reg_ids"].astype(np.int32)
        self._cold_masks = data["all_cold_masks"].astype(np.int32)
        self._g_out = data["all_g_out"].astype(np.float64)
        self._g_dist = data["all_g_dist"].astype(np.float64)
        self._g_mrt = data["all_g_mrt"].astype(np.float64)
        self._b_ipf = data["all_b_ipf"].astype(np.float64)
        self._m_dest = data["all_m_dest"].astype(np.float64)
        self._m_out = data["all_m_out"].astype(np.float64)
        self._mu_out_od7_hr = data["all_mu_out_od7_hr"].astype(np.float64)
        self._E_ret_causal = data["all_E_ret_causal"].astype(np.float64)

        # Cache siphoned 192 matrices lazily on first request for each cold-start mask
        self._siph_cache: dict[int, np.ndarray] = {0: self._P_od5_base}

        if self.metadata_path.is_file():
            self.metadata: dict[str, Any] = json.loads(self.metadata_path.read_text(encoding="utf-8"))
            self.champion_name: str = str(self.metadata.get("champion_model", "OD9_Causal_F5_OD_Tracker"))
        else:
            self.metadata = {}
            self.champion_name = "OD9_Causal_F5_OD_Tracker"

    # ------------------------------------------------------------------
    # Internal Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_date_hour(date: str | pd.Timestamp, hour: int) -> tuple[str, int, str]:
        d_str = str(pd.Timestamp(date).date())
        h_int = int(hour)
        if not 0 <= h_int <= 23:
            raise ValueError(f"hour must be in 0..23, got {hour}")
        return d_str, h_int, f"{d_str} {h_int:02d}:00:00"

    def _lookup_t_d(self, date: str | pd.Timestamp, hour: int) -> tuple[int, int]:
        d_str, _, dt_str = self._normalize_date_hour(date, hour)
        if dt_str not in self._dt_to_idx:
            raise KeyError(f"Timestamp {dt_str} is outside the bundled 2024-2025 horizon.")
        return self._dt_to_idx[dt_str], self._date_to_idx[d_str]

    def _get_siphoned_base(self, cold_mask: int, reg_id: int) -> np.ndarray:
        if cold_mask not in self._siph_cache:
            S = self.n_stations
            P_s = self._P_od5_base.copy()
            P_s[:, :, :S] = np.einsum("rij,jk->rik", P_s[:, :, :S], self._siphon_ops[cold_mask])
            P_s /= P_s.sum(axis=-1, keepdims=True)
            self._siph_cache[cold_mask] = P_s
        return self._siph_cache[cold_mask][reg_id]

    def _resolve_variant(self, variant: str) -> str:
        if variant == "champion":
            if "OD9" in self.champion_name:
                return "OD9"
            if "OD8" in self.champion_name:
                return "OD8"
            return "OD9"
        v = variant.upper()
        for prefix in ("OD4", "OD5", "OD6", "OD7", "OD8", "OD9"):
            if v.startswith(prefix):
                return prefix
        raise ValueError(f"Unsupported variant '{variant}'. Use 'champion', 'OD4', 'OD5', 'OD6', 'OD8', or 'OD9'.")

    def _to_station_vector(self, vec: np.ndarray | pd.Series) -> np.ndarray:
        if isinstance(vec, pd.Series):
            arr = vec.reindex(self.stations).to_numpy(dtype=np.float64)
        else:
            arr = np.asarray(vec, dtype=np.float64)
        if arr.shape != (self.n_stations,):
            raise ValueError(f"Expected vector of shape ({self.n_stations},), got {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError("Input rate vector contains NaN or infinite values.")
        return arr

    # ------------------------------------------------------------------
    # Public Runtime API
    # ------------------------------------------------------------------

    def day_regime_of(self, date: str | pd.Timestamp) -> tuple[str, str]:
        """Return (period, day_regime) for a calendar date in 2024-2025."""
        t_idx, _ = self._lookup_t_d(date, 0)
        r_id = int(self._reg_ids[t_idx])
        p_code = r_id // 96
        r_code = (r_id % 96) // 24
        return PERIODS[p_code], DAY_REGIMES[r_code]

    def get_dynamic_matrix_array(self, date: str | pd.Timestamp, hour: int, variant: str = "champion") -> np.ndarray:
        """Fast raw (123, 124) float64 numpy array of P(dest | origin, date, hour)."""
        t_idx, d_idx = self._lookup_t_d(date, hour)
        r_id = int(self._reg_ids[t_idx])
        v = self._resolve_variant(variant)
        S = self.n_stations

        if v == "OD4":
            return self._P_od4[r_id].copy()

        P = self._get_siphoned_base(int(self._cold_masks[t_idx]), r_id).copy()
        if v == "OD5":
            return P

        # Apply OD6 exponential weather/campus tilting
        go = float(self._g_out[t_idx])
        gd = float(self._g_dist[t_idx])
        gm = float(self._g_mrt[t_idx])
        if abs(gd) > 1e-12 or abs(gm) > 1e-12:
            P[:, :S] *= np.exp(np.clip(gd * self._d_human_km + gm * self._mrt_vec[None, :], -6.0, 6.0))
        if abs(go) > 1e-12:
            P[:, S] *= math.exp(float(np.clip(go, -6.0, 6.0)))
        if v in ("OD6", "OD7"):
            P /= P.sum(axis=1, keepdims=True)
            return P

        # Apply OD8 KL-regularized Sinkhorn IPF column multipliers
        P[:, :S] *= self._b_ipf[t_idx][None, :]
        if v == "OD8":
            P /= P.sum(axis=1, keepdims=True)
            return P

        # Apply OD9 strictly causal daily online F5-OD multipliers (d' < d)
        P[:, :S] *= self._m_dest[d_idx][None, :]
        P[:, S] *= self._m_out[d_idx]
        P /= P.sum(axis=1, keepdims=True)
        return P

    def get_dynamic_matrix(self, date: str | pd.Timestamp, hour: int, variant: str = "champion") -> pd.DataFrame:
        """Return 123 x 124 transition DataFrame P(dest | origin, date, hour); every row sums to 1.0."""
        P = self.get_dynamic_matrix_array(date, hour, variant=variant)
        df = pd.DataFrame(P, index=self.stations, columns=self.dests)
        df.index.name = "origin_id"
        df.columns.name = "dest_id"
        return df

    def get_delay_kernel(self, date: str | pd.Timestamp, hour: int) -> dict[str, pd.DataFrame]:
        """Return 2-Tap / 3-Tap arrival delay kernels (p_same_hour, p_next_hour, p_ge2_hour) summing to 1.0."""
        t_idx, _ = self._lookup_t_d(date, hour)
        r_id = int(self._reg_ids[t_idx])
        out: dict[str, pd.DataFrame] = {}
        for name, arr in (
            ("p_same_hour", self._K_same[r_id]),
            ("p_next_hour", self._K_next[r_id]),
            ("p_ge2_hour", self._K_ge2[r_id]),
        ):
            df = pd.DataFrame(arr.copy(), index=self.stations, columns=self.dests)
            df.index.name = "origin_id"
            df.columns.name = "dest_id"
            out[name] = df
        return out

    def get_outside_inflow(
        self,
        date: str | pd.Timestamp,
        hour: int,
        variant: str = "champion",
        exposure_adjusted: bool = False,
    ) -> pd.Series:
        """
        Return exogenous outside inflow rate mu_out(date, hour) for all 123 stations (bikes/hr).
        - `variant="champion"` (or OD7/OD8/OD9): Dynamic P3_LowRank2_NoPol + F5_Adaptive_HQ_PG outside inflow.
        - `variant="OD4"` (or OD5/OD6): Teammate static 192-regime train_2024 outside inflow.
        - `exposure_adjusted=True`: scales latent 60-min rate by strictly causal dock-open minutes / 60.
        """
        t_idx, _ = self._lookup_t_d(date, hour)
        v = self._resolve_variant(variant)
        if v in ("OD4", "OD5", "OD6"):
            r_id = int(self._reg_ids[t_idx])
            vals = self._out_static_hr[r_id].copy()
        else:
            vals = self._mu_out_od7_hr[t_idx].copy()
        if exposure_adjusted:
            vals = vals * (self._E_ret_causal[t_idx] / 60.0)
        return pd.Series(vals, index=self.stations, name="outside_inflow_per_hr")

    def convolve_returns_array(
        self,
        date: str | pd.Timestamp,
        hour: int,
        lam_h: np.ndarray | pd.Series,
        lam_prev: np.ndarray | pd.Series | None = None,
        lam_prev2: np.ndarray | pd.Series | None = None,
        variant: str = "champion",
        include_outside: bool = True,
        exposure_adjusted_outside: bool = False,
    ) -> np.ndarray:
        """
        Fast vectorized open-network delayed return convolution (bikes/hr) -> (123,) float64 array:
          mu_net(t) = lam(t) @ (P_t * K_same_t)
                    + lam(t-1) @ (P_{t-1} * K_next_{t-1})
                    + lam(t-2) @ (P_{t-2} * K_ge2_{t-2})   [or K_ge2 merged onto t-1 if lam_prev2 is None]
                    + mu_out(t)
        """
        S = self.n_stations
        d_str, h_int, _ = self._normalize_date_hour(date, hour)
        t_idx, _ = self._lookup_t_d(d_str, h_int)
        r_id = int(self._reg_ids[t_idx])

        l0 = self._to_station_vector(lam_h)
        P0 = self.get_dynamic_matrix_array(d_str, h_int, variant=variant)[:, :S]
        K0 = self._K_same[r_id, :, :S]
        arr = l0 @ (P0 * K0)

        dt_cur = datetime.strptime(f"{d_str} {h_int:02d}:00:00", "%Y-%m-%d %H:%M:%S")
        if lam_prev is not None:
            l1 = self._to_station_vector(lam_prev)
            dt_p1 = dt_cur - timedelta(hours=1)
            dt_p1_str = dt_p1.strftime("%Y-%m-%d %H:%M:%S")
            if dt_p1_str in self._dt_to_idx:
                t1 = self._dt_to_idx[dt_p1_str]
                r1 = int(self._reg_ids[t1])
                P1 = self.get_dynamic_matrix_array(dt_p1.strftime("%Y-%m-%d"), dt_p1.hour, variant=variant)[:, :S]
                K1 = self._K_next[r1, :, :S] if lam_prev2 is not None else (self._K_next[r1, :, :S] + self._K_ge2[r1, :, :S])
                arr = arr + (l1 @ (P1 * K1))
            else:
                K1 = self._K_next[r_id, :, :S] if lam_prev2 is not None else (self._K_next[r_id, :, :S] + self._K_ge2[r_id, :, :S])
                arr = arr + (l1 @ (P0 * K1))

        if lam_prev2 is not None:
            l2 = self._to_station_vector(lam_prev2)
            dt_p2 = dt_cur - timedelta(hours=2)
            dt_p2_str = dt_p2.strftime("%Y-%m-%d %H:%M:%S")
            if dt_p2_str in self._dt_to_idx:
                t2 = self._dt_to_idx[dt_p2_str]
                r2 = int(self._reg_ids[t2])
                P2 = self.get_dynamic_matrix_array(dt_p2.strftime("%Y-%m-%d"), dt_p2.hour, variant=variant)[:, :S]
                K2 = self._K_ge2[r2, :, :S]
                arr = arr + (l2 @ (P2 * K2))

        if include_outside:
            mu_o = self.get_outside_inflow(d_str, h_int, variant=variant, exposure_adjusted=exposure_adjusted_outside).to_numpy()
            arr = arr + mu_o
        return arr

    def convolve_returns(
        self,
        date: str | pd.Timestamp,
        hour: int,
        lam_h: np.ndarray | pd.Series,
        lam_prev: np.ndarray | pd.Series | None = None,
        lam_prev2: np.ndarray | pd.Series | None = None,
        variant: str = "champion",
        include_outside: bool = True,
        exposure_adjusted_outside: bool = False,
    ) -> pd.Series:
        """Return 123-station convolved open-network return rate Series (bikes/hr)."""
        arr = self.convolve_returns_array(
            date=date, hour=hour, lam_h=lam_h, lam_prev=lam_prev, lam_prev2=lam_prev2,
            variant=variant, include_outside=include_outside,
            exposure_adjusted_outside=exposure_adjusted_outside,
        )
        return pd.Series(arr, index=self.stations, name="convolved_return_per_hr")


def _self_test() -> None:
    """Quick standalone verification: 0 NaN, 0 inf, row-sum=1.0, kernel-sum=1.0, parity with parquet!"""
    od = TimeVaryingODModel()
    print(f"Loaded TimeVaryingODModel | Champion={od.champion_name} | Stations={od.n_stations} | Bundle={od.bundle_path.stat().st_size/1e6:.2f} MB")

    test_slots = [
        ("2025-01-15", 8),   # Pre-coldstart winter vacation
        ("2025-03-12", 8),   # Semester morning peak (500119097 active)
        ("2025-05-10", 17),  # Heavy rain / weekend
        ("2025-10-15", 17),  # All 3 cold-start stations active!
        ("2025-12-20", 23),  # Late night Q4
    ]
    t0 = time.perf_counter()
    max_row_err = 0.0
    max_kern_err = 0.0
    for d, h in test_slots:
        for var in ("OD4", "OD5", "OD6", "OD8", "OD9", "champion"):
            P = od.get_dynamic_matrix(d, h, variant=var)
            v = P.to_numpy()
            assert P.shape == (123, 124)
            assert np.isfinite(v).all() and (v >= 0).all()
            err = float(np.abs(v.sum(axis=1) - 1.0).max())
            assert err < 1e-9, f"Row-sum violation {err} on {d} {h} {var}"
            max_row_err = max(max_row_err, err)
        K = od.get_delay_kernel(d, h)
        ksum = K["p_same_hour"].to_numpy() + K["p_next_hour"].to_numpy() + K["p_ge2_hour"].to_numpy()
        kerr = float(np.abs(ksum - 1.0).max())
        assert kerr < 1e-6, f"Kernel-sum violation {kerr} on {d} {h}"
        max_kern_err = max(max_kern_err, kerr)
        mu_o = od.get_outside_inflow(d, h)
        assert len(mu_o) == 123 and np.isfinite(mu_o.to_numpy()).all() and (mu_o.to_numpy() >= 0).all()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / (len(test_slots) * 6)

    # Exact parity check against od_champion_convolved_returns_2025.parquet on 2025-10-15 17:00!
    pq_path = od.bundle_path.parent / "od_champion_convolved_returns_2025.parquet"
    if pq_path.is_file():
        df25 = pd.read_parquet(pq_path, engine="pyarrow")
        s15 = df25[df25["datetime"] == "2025-10-15 15:00:00"].set_index("station_id")["lam_p3f5_causal_dep_hr"]
        s16 = df25[df25["datetime"] == "2025-10-15 16:00:00"].set_index("station_id")["lam_p3f5_causal_dep_hr"]
        s17 = df25[df25["datetime"] == "2025-10-15 17:00:00"].set_index("station_id")["lam_p3f5_causal_dep_hr"]
        mu_api = od.convolve_returns("2025-10-15", 17, s17, s16, s15, variant="champion", include_outside=True, exposure_adjusted_outside=True)
        mu_pq = df25[df25["datetime"] == "2025-10-15 17:00:00"].set_index("station_id")["mu_champ_convolved_hr"].reindex(od.stations)
        max_parity_diff = float(np.max(np.abs(mu_api.to_numpy() - mu_pq.to_numpy())))
        assert max_parity_diff < 1e-3, f"API vs Parquet convolution parity mismatch: {max_parity_diff}"
        print(f"API vs Parquet 3-Tap convolution parity max|diff| = {max_parity_diff:.2e} bikes/hr [PASS]")

    print(f"SELF-TEST PASS | max|row_sum-1|={max_row_err:.2e} | max|kern_sum-1|={max_kern_err:.2e} | {elapsed_ms:.2f} ms/call")


if __name__ == "__main__":
    _self_test()

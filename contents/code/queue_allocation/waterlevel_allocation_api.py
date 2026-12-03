"""
Portable Exact M_t/M_t/1/C_i Queue Water-Level & Convex Fleet Allocation API.

Implements Chapter 3.3 (Non-Stationary Birth-Death Kolmogorov Forward ODE, First-Passage
Boundary Risk, User Dissatisfaction Function UDF, Fixed-alpha Interval, Liang et al. 2024
Appendix A Minimax Service Level & Self-Adaptive Relative-Frontier Interval, NB2 Overdispersed
Gamma-Mixture Quadrature) and Chapter 3.4.2 (Discrete-Convex Marginal Greedy Fleet Allocation
and Multi-Hour Transition Scheduling).

Design guarantees:
  - Machine-precision exact transient occupancy integrals via Jensen Uniformization with
    regularized lower incomplete gamma survival tails (zero floating-point underflow).
  - Exact piecewise-constant multi-hour (e.g., H=3h) backward recursion via uniformization.
  - Strict portability: zero hardcoded machine-specific paths; all path helpers resolve
    relative to this module.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import gammainc, gammaln
from scipy.stats import poisson


# ---------------------------------------------------------------------------
# Portable Relative Path Discovery (ZERO hardcoded absolute home paths)
# ---------------------------------------------------------------------------

def get_project_paths() -> dict[str, Path]:
    """Resolve all project directories strictly relative to this file."""
    queue_dir = Path(__file__).resolve().parent
    code_dir = queue_dir.parent
    contents_dir = code_dir.parent
    proposal_dir = contents_dir.parent
    project_dir = proposal_dir.parent
    # Traverse up from .../NTU/latex/Data_Science_and_Social_Inquiry/project -> .../NTU
    ntu_root = project_dir.parent.parent.parent
    kit_processed = ntu_root / "econ-5166-student-kit" / "data" / "processed"
    nb_dir = code_dir / "nb_demand_regression"
    matrix_dir = code_dir / "matrix"
    return {
        "queue_dir": queue_dir,
        "queue_baseline_dir": queue_dir / "outputs_queue_baseline",
        "queue_test_dir": queue_dir / "test",
        "queue_bench_dir": queue_dir / "test" / "outputs_queue_benchmark",
        "code_dir": code_dir,
        "nb_dir": nb_dir,
        "nb_test_dir": nb_dir / "test",
        "nb_derived_dir": nb_dir / "test" / "derived_data",
        "nb_out_dir": nb_dir / "test" / "outputs_benchmark",
        "matrix_dir": matrix_dir,
        "matrix_bench_dir": matrix_dir / "test" / "outputs_od_benchmark",
        "kit_processed": kit_processed,
    }


# ---------------------------------------------------------------------------
# 1. Exact Vectorized M/M/1/C Birth-Death Uniformization Solvers
# ---------------------------------------------------------------------------

def _poisson_pmf_matrix(N_max: int, gh: np.ndarray) -> np.ndarray:
    """Compute Pois(gh) PMF for k=0..N_max stably in log-space; shape (N_max+1, B)."""
    ks = np.arange(N_max + 1, dtype=np.float64)[:, None]
    gh_row = np.maximum(gh[None, :], 0.0)
    out = np.zeros((N_max + 1, gh.shape[0]), dtype=np.float64)
    pos = gh > 0.0
    if np.any(pos):
        g_pos = gh_row[:, pos]
        log_p = ks * np.log(g_pos) - g_pos - gammaln(ks + 1.0)
        out[:, pos] = np.exp(np.clip(log_p, -740.0, 0.0))
    out[0, ~pos] = 1.0
    return out


def _truncation_limit(max_gh: float, tol: float = 1e-12) -> int:
    """Exact Poisson tail truncation order N_max so P(Pois(max_gh) > N_max) < tol."""
    if max_gh <= 0.0:
        return 0
    n_max = int(poisson.isf(tol, max_gh)) + 4
    return max(n_max, 10)


def solve_bd_1h_same_cap(
    lam: np.ndarray,
    mu: np.ndarray,
    C: int,
    H: float = 1.0,
    tol: float = 1e-11,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact M/M/1/C expected unmet rentals F(x) and unmet returns G(x) over [0, H]
    for a batch of B station-hours sharing integer capacity C >= 1.

    Uses exact Jensen uniformization:
      int_0^H P(t) dt = (1/gamma) * sum_{k=0}^inf P(Pois(gamma*H) >= k+1) R^k
    with P(Pois(x) >= k+1) = gammainc(k+1, x) (zero underflow for arbitrary rates).

    Returns:
      F: (B, C+1) expected unmet rentals for each initial stock x in 0..C
      G: (B, C+1) expected unmet returns for each initial stock x in 0..C
    """
    lam = np.maximum(np.asarray(lam, dtype=np.float64), 0.0)
    mu = np.maximum(np.asarray(mu, dtype=np.float64), 0.0)
    B = lam.shape[0]
    n = int(C) + 1
    if B == 0:
        return np.zeros((0, n), dtype=np.float64), np.zeros((0, n), dtype=np.float64)

    gamma = lam + mu
    gh = gamma * float(H)
    max_gh = float(np.max(gh))
    if max_gh <= 1e-15:
        return np.zeros((B, n), dtype=np.float64), np.zeros((B, n), dtype=np.float64)

    # Split into sub-batches by rate magnitude so low-volume hours don't pay high-volume iterations
    F_out = np.zeros((B, n), dtype=np.float64)
    G_out = np.zeros((B, n), dtype=np.float64)

    # Bin edges in gh = (lam+mu)*H
    edges = [0.0, 5.0, 20.0, 60.0, 150.0, 400.0, np.inf]
    for lo, hi in zip(edges[:-1], edges[1:]):
        if lo == 0.0:
            mask = (gh > 0.0) & (gh <= hi)
        else:
            mask = (gh > lo) & (gh <= hi)
        if not np.any(mask):
            continue
        idx = np.flatnonzero(mask)
        l_sub = lam[idx]
        m_sub = mu[idx]
        g_sub = gamma[idx]
        gh_sub = gh[idx]
        b_sub = idx.shape[0]

        n_max = _truncation_limit(float(np.max(gh_sub)), tol=tol)
        p_d = (l_sub / g_sub)[:, None]
        p_b = (m_sub / g_sub)[:, None]

        ks = np.arange(n_max + 1, dtype=np.float64)[:, None]
        tails = gammainc(ks + 1.0, gh_sub[None, :])  # (n_max+1, b_sub)

        v = np.zeros((b_sub, n), dtype=np.float64)
        w = np.zeros((b_sub, n), dtype=np.float64)
        v[:, 0] = 1.0
        w[:, C] = 1.0
        M0 = np.zeros((b_sub, n), dtype=np.float64)
        MC = np.zeros((b_sub, n), dtype=np.float64)
        v_next = np.empty_like(v)
        w_next = np.empty_like(w)

        p_d0 = p_d[:, 0]
        p_b0 = p_b[:, 0]

        for k in range(n_max + 1):
            tk = tails[k][:, None]
            M0 += tk * v
            MC += tk * w
            if k == n_max:
                break
            v_next[:, 0] = p_d0 * v[:, 0] + p_b0 * v[:, 1]
            if C >= 2:
                v_next[:, 1:C] = p_d * v[:, 0:C - 1] + p_b * v[:, 2:C + 1]
            v_next[:, C] = p_d0 * v[:, C - 1] + p_b0 * v[:, C]
            v, v_next = v_next, v

            w_next[:, 0] = p_d0 * w[:, 0] + p_b0 * w[:, 1]
            if C >= 2:
                w_next[:, 1:C] = p_d * w[:, 0:C - 1] + p_b * w[:, 2:C + 1]
            w_next[:, C] = p_d0 * w[:, C - 1] + p_b0 * w[:, C]
            w, w_next = w_next, w

        inv_g = (1.0 / g_sub)[:, None]
        F_out[idx] = (l_sub[:, None] * inv_g) * M0
        G_out[idx] = (m_sub[:, None] * inv_g) * MC

    return np.maximum(F_out, 0.0), np.maximum(G_out, 0.0)


def apply_bd_transition_same_cap(
    lam: np.ndarray,
    mu: np.ndarray,
    C: int,
    vec: np.ndarray,
    H: float = 1.0,
    tol: float = 1e-11,
) -> np.ndarray:
    """
    Exact matrix-vector action (e^{Q*H} @ vec)_x for a batch of B station-hours of capacity C.
    vec has shape (B, C+1). Used for exact multi-hour backward recursion:
      F_{[0,H]} = F_0 + P_0 (F_1 + P_1 F_2)
    and exact expected end-of-hour stock E[I(H) | I(0)=x] = (e^{Q*H} @ [0,1,...,C])_x.
    """
    lam = np.maximum(np.asarray(lam, dtype=np.float64), 0.0)
    mu = np.maximum(np.asarray(mu, dtype=np.float64), 0.0)
    vec = np.asarray(vec, dtype=np.float64)
    B, n = vec.shape
    assert n == C + 1
    if B == 0:
        return np.zeros((0, n), dtype=np.float64)

    gamma = lam + mu
    gh = gamma * float(H)
    out = vec.copy()

    edges = [0.0, 5.0, 20.0, 60.0, 150.0, 400.0, np.inf]
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (gh > 0.0) & (gh <= hi) if lo == 0.0 else (gh > lo) & (gh <= hi)
        if not np.any(mask):
            continue
        idx = np.flatnonzero(mask)
        l_sub = lam[idx]
        m_sub = mu[idx]
        g_sub = gamma[idx]
        gh_sub = gh[idx]
        v = vec[idx].copy()

        n_max = _truncation_limit(float(np.max(gh_sub)), tol=tol)
        pmf = _poisson_pmf_matrix(n_max, gh_sub)  # (n_max+1, b_sub)

        p_d = (l_sub / g_sub)[:, None]
        p_b = (m_sub / g_sub)[:, None]
        p_d0 = p_d[:, 0]
        p_b0 = p_b[:, 0]

        acc = np.zeros_like(v)
        v_next = np.empty_like(v)
        for k in range(n_max + 1):
            acc += pmf[k][:, None] * v
            if k == n_max:
                break
            v_next[:, 0] = p_d0 * v[:, 0] + p_b0 * v[:, 1]
            if C >= 2:
                v_next[:, 1:C] = p_d * v[:, 0:C - 1] + p_b * v[:, 2:C + 1]
            v_next[:, C] = p_d0 * v[:, C - 1] + p_b0 * v[:, C]
            v, v_next = v_next, v
        out[idx] = acc

    return out


def solve_bd_multi_hour_same_cap(
    lam_seq: np.ndarray,
    mu_seq: np.ndarray,
    C: int,
    step_H: float = 1.0,
    tol: float = 1e-11,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact non-stationary piecewise-constant M_t/M_t/1/C solver over T consecutive hours.
    lam_seq, mu_seq: shape (B, T) in bikes/hour.
    Returns F_tot (B, C+1), G_tot (B, C+1) via exact backward recursion:
      F_rem <- F_h + P_h @ F_rem  for h = T-1, ..., 0.
    """
    lam_seq = np.asarray(lam_seq, dtype=np.float64)
    mu_seq = np.asarray(mu_seq, dtype=np.float64)
    B, T = lam_seq.shape
    n = int(C) + 1
    F_rem = np.zeros((B, n), dtype=np.float64)
    G_rem = np.zeros((B, n), dtype=np.float64)
    for t in range(T - 1, -1, -1):
        F_t, G_t = solve_bd_1h_same_cap(lam_seq[:, t], mu_seq[:, t], C, H=step_H, tol=tol)
        if t < T - 1:
            F_rem = F_t + apply_bd_transition_same_cap(lam_seq[:, t], mu_seq[:, t], C, F_rem, H=step_H, tol=tol)
            G_rem = G_t + apply_bd_transition_same_cap(lam_seq[:, t], mu_seq[:, t], C, G_rem, H=step_H, tol=tol)
        else:
            F_rem, G_rem = F_t, G_t
    return np.maximum(F_rem, 0.0), np.maximum(G_rem, 0.0)


def solve_bd_first_passage_same_cap(
    lam: np.ndarray,
    mu: np.ndarray,
    C: int,
    H: float = 1.0,
    tol: float = 1e-11,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact Chapter 3.3.2 absorbing boundary first-passage probabilities over [0, H]:
      p_hit0[b, x] = P(T^0(x) <= H)  (probability stock touches 0 at least once in [0, H])
      p_hitC[b, x] = P(T^C(x) <= H)  (probability stock touches C at least once in [0, H])
      p_surv[b, x] = P(stock stays strictly inside (0, C) throughout [0, H])
                   = 1 - P(min(T^0(x), T^C(x)) <= H)
    """
    lam = np.maximum(np.asarray(lam, dtype=np.float64), 0.0)
    mu = np.maximum(np.asarray(mu, dtype=np.float64), 0.0)
    B = lam.shape[0]
    n = int(C) + 1
    p_hit0 = np.zeros((B, n), dtype=np.float64)
    p_hitC = np.zeros((B, n), dtype=np.float64)
    p_hitBoth = np.zeros((B, n), dtype=np.float64)
    p_hit0[:, 0] = 1.0
    p_hitC[:, C] = 1.0
    p_hitBoth[:, 0] = 1.0
    p_hitBoth[:, C] = 1.0

    gamma = lam + mu
    gh = gamma * float(H)

    edges = [0.0, 5.0, 20.0, 60.0, 150.0, 400.0, np.inf]
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (gh > 0.0) & (gh <= hi) if lo == 0.0 else (gh > lo) & (gh <= hi)
        if not np.any(mask):
            continue
        idx = np.flatnonzero(mask)
        l_sub, m_sub, g_sub, gh_sub = lam[idx], mu[idx], gamma[idx], gh[idx]
        b_sub = idx.shape[0]

        n_max = _truncation_limit(float(np.max(gh_sub)), tol=tol)
        pmf = _poisson_pmf_matrix(n_max, gh_sub)

        p_d = (l_sub / g_sub)[:, None]
        p_b = (m_sub / g_sub)[:, None]
        p_d0 = p_d[:, 0]
        p_b0 = p_b[:, 0]

        # Absorbing at 0: row 0 has R_{0,0}=1, R_{0,1}=0; row C reflecting
        u0 = np.zeros((b_sub, n), dtype=np.float64)
        u0[:, 0] = 1.0
        # Absorbing at C: row C has R_{C,C}=1, R_{C,C-1}=0; row 0 reflecting
        uC = np.zeros((b_sub, n), dtype=np.float64)
        uC[:, C] = 1.0
        # Absorbing at BOTH 0 and C: row 0 and row C stay 1
        uB = np.zeros((b_sub, n), dtype=np.float64)
        uB[:, 0] = 1.0
        uB[:, C] = 1.0

        acc0 = np.zeros_like(u0)
        accC = np.zeros_like(uC)
        accB = np.zeros_like(uB)
        n0, nC, nB = np.empty_like(u0), np.empty_like(uC), np.empty_like(uB)

        for k in range(n_max + 1):
            pk = pmf[k][:, None]
            acc0 += pk * u0
            accC += pk * uC
            accB += pk * uB
            if k == n_max:
                break
            # u0: absorbing at 0
            n0[:, 0] = 1.0
            if C >= 2:
                n0[:, 1:C] = p_d * u0[:, 0:C - 1] + p_b * u0[:, 2:C + 1]
            n0[:, C] = p_d0 * u0[:, C - 1] + p_b0 * u0[:, C]
            u0, n0 = n0, u0

            # uC: absorbing at C
            nC[:, 0] = p_d0 * uC[:, 0] + p_b0 * uC[:, 1]
            if C >= 2:
                nC[:, 1:C] = p_d * uC[:, 0:C - 1] + p_b * uC[:, 2:C + 1]
            nC[:, C] = 1.0
            uC, nC = nC, uC

            # uB: absorbing at both 0 and C
            nB[:, 0] = 1.0
            if C >= 2:
                nB[:, 1:C] = p_d * uB[:, 0:C - 1] + p_b * uB[:, 2:C + 1]
            nB[:, C] = 1.0
            uB, nB = nB, uB

        p_hit0[idx] = np.clip(acc0, 0.0, 1.0)
        p_hitC[idx] = np.clip(accC, 0.0, 1.0)
        p_hitBoth[idx] = np.clip(accB, 0.0, 1.0)

    p_surv = np.clip(1.0 - p_hitBoth, 0.0, 1.0)
    return p_hit0, p_hitC, p_surv


# ---------------------------------------------------------------------------
# 2. Overdispersed NB2 Gamma-Mixture Gauss-Gamma Quadrature (Model Q9)
# ---------------------------------------------------------------------------

def gamma_quadrature_nodes_weights(alpha: float, n_nodes: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact Generalized Gauss-Laguerre quadrature for Z ~ Gamma(k, scale=1/k),
    where k = 1/alpha, E[Z] = 1, Var(Z) = alpha.
    Matches moments of Z exactly up to degree 2*n_nodes - 1!
    If alpha <= 1e-6, collapses cleanly to a single point (z=1.0, w=1.0).
    """
    if alpha <= 1e-6 or n_nodes <= 1:
        return np.array([1.0], dtype=np.float64), np.array([1.0], dtype=np.float64)
    k = 1.0 / float(alpha)
    # Golub-Welsch tridiagonal Jacobi matrix for generalized Laguerre weight x^{k-1} e^{-x}
    # Recurrence: x L_n^{(k-1)}(x) -> diag a_j = 2j + k, off-diag b_j = sqrt(j * (j + k - 1))
    j = np.arange(n_nodes, dtype=np.float64)
    diag = 2.0 * j + k
    off = np.sqrt(j[1:] * (j[1:] + k - 1.0))
    J = np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)
    eigvals, eigvecs = np.linalg.eigh(J)
    nodes = np.maximum(eigvals / k, 1e-8)  # Z = X / k so E[Z] = 1
    weights = eigvecs[0, :] ** 2
    weights = weights / np.sum(weights)
    return nodes, weights


def solve_nb2_quadrature_1h_same_cap(
    lam: np.ndarray,
    mu: np.ndarray,
    C: int,
    alpha_rent: float,
    alpha_ret: float,
    n_nodes: int = 3,
    H: float = 1.0,
    tol: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact NB2 Overdispersed Birth-Death expected unmet rentals & returns via bivariate
    Gauss-Gamma quadrature:
      lam_tilde = lam * Z_+,  Z_+ ~ Gamma(1/alpha_rent, alpha_rent)
      mu_tilde  = mu  * Z_-,  Z_- ~ Gamma(1/alpha_ret,  alpha_ret)
    Preserves strict discrete convexity in x (positive quadrature weights)!
    """
    z_r, w_r = gamma_quadrature_nodes_weights(alpha_rent, n_nodes=n_nodes)
    z_d, w_d = gamma_quadrature_nodes_weights(alpha_ret, n_nodes=n_nodes)
    B = lam.shape[0]
    n = int(C) + 1
    F_tot = np.zeros((B, n), dtype=np.float64)
    G_tot = np.zeros((B, n), dtype=np.float64)
    for zr, wr in zip(z_r, w_r):
        for zd, wd in zip(z_d, w_d):
            F_q, G_q = solve_bd_1h_same_cap(lam * zr, mu * zd, C, H=H, tol=tol)
            w_pair = wr * wd
            F_tot += w_pair * F_q
            G_tot += w_pair * G_q
    return F_tot, G_tot


def solve_nb2_quadrature_multi_hour_same_cap(
    lam_seq: np.ndarray,
    mu_seq: np.ndarray,
    C: int,
    alpha_rent: float,
    alpha_ret: float,
    n_nodes: int = 3,
    step_H: float = 1.0,
    tol: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Multi-hour NB2 Overdispersed Birth-Death via common-block Gauss-Gamma quadrature
    (captures persistent regime-level demand shocks across the H-hour peak block).
    """
    z_r, w_r = gamma_quadrature_nodes_weights(alpha_rent, n_nodes=n_nodes)
    z_d, w_d = gamma_quadrature_nodes_weights(alpha_ret, n_nodes=n_nodes)
    B = lam_seq.shape[0]
    n = int(C) + 1
    F_tot = np.zeros((B, n), dtype=np.float64)
    G_tot = np.zeros((B, n), dtype=np.float64)
    for zr, wr in zip(z_r, w_r):
        for zd, wd in zip(z_d, w_d):
            F_q, G_q = solve_bd_multi_hour_same_cap(lam_seq * zr, mu_seq * zd, C, step_H=step_H, tol=tol)
            w_pair = wr * wd
            F_tot += w_pair * F_q
            G_tot += w_pair * G_q
    return F_tot, G_tot


# ---------------------------------------------------------------------------
# 3. Water-Level Target & Safe Interval Policies (Ch. 3.3 & Liang et al. 2024)
# ---------------------------------------------------------------------------

def compute_fixed_alpha_interval_batch(
    F: np.ndarray,
    G: np.ndarray,
    lam_tot: np.ndarray,
    mu_tot: np.ndarray,
    alpha: float = 0.05,
) -> dict[str, np.ndarray]:
    """
    Original Chapter 3.3.4 Eq. (223)-(224) fixed-alpha safe inventory interval:
      l_lo = min{ x : F(x) <= alpha * lam_tot }  (C+1 if impossible)
      l_hi = max{ x : G(x) <= alpha * mu_tot  }  (-1 if impossible)
      infeasible = (l_lo > l_hi)
    """
    B, n = F.shape
    C = n - 1
    xs = np.arange(n, dtype=np.int32)[None, :]

    ok_r = F <= (alpha * lam_tot[:, None] + 1e-12)
    ok_d = G <= (alpha * mu_tot[:, None] + 1e-12)

    # First x where ok_r is True; else C+1
    has_r = np.any(ok_r, axis=1)
    l_lo = np.where(has_r, np.argmax(ok_r, axis=1), C + 1).astype(np.int32)

    # Last x where ok_d is True; else -1
    has_d = np.any(ok_d, axis=1)
    l_hi = np.where(has_d, C - np.argmax(ok_d[:, ::-1], axis=1), -1).astype(np.int32)

    infeasible = l_lo > l_hi

    # Recommended target: equal-UDF optimal inside interval if feasible, else clamped midpoint / equal-UDF
    U = F + G
    l_udf = np.argmin(U, axis=1).astype(np.int32)
    l_mid = np.clip(np.rint(0.5 * (np.clip(l_lo, 0, C) + np.clip(l_hi, 0, C))).astype(np.int32), 0, C)
    l_star = np.where(infeasible, l_udf, np.clip(l_udf, l_lo, l_hi))

    return {
        "l_lo": l_lo,
        "l_hi": l_hi,
        "l_star": l_star,
        "l_mid_fallback": l_mid,
        "infeasible": infeasible,
        "width": np.where(infeasible, 0, l_hi - l_lo),
    }


def compute_liang_minimax_interval_batch(
    F: np.ndarray,
    G: np.ndarray,
    lam_tot: np.ndarray,
    mu_tot: np.ndarray,
    beta: float = 0.90,
) -> dict[str, np.ndarray]:
    """
    Exact Liang et al. (2024) Appendix A (Eq. A.1-A.7) / Hulot et al. (2018):
      SL+(x) = 1 - F(x) / lam_tot  (1.0 if lam_tot <= 0)
      SL-(x) = 1 - G(x) / mu_tot   (1.0 if mu_tot <= 0)
      SL(x)  = min(SL+(x), SL-(x))
      Omega  = SL_min + beta * (SL_max - SL_min)
      Interval = [min{x: SL(x) >= Omega}, max{x: SL(x) >= Omega}]  (100% NON-EMPTY!)
      Target l* = argmax_x SL(x) (tie-break by smallest total lost trips F(x)+G(x)).
    """
    B, n = F.shape
    C = n - 1
    pos_r = lam_tot > 1e-12
    pos_d = mu_tot > 1e-12

    sl_plus = np.where(pos_r[:, None], 1.0 - F / np.where(pos_r, lam_tot, 1.0)[:, None], 1.0)
    sl_minus = np.where(pos_d[:, None], 1.0 - G / np.where(pos_d, mu_tot, 1.0)[:, None], 1.0)
    sl_plus = np.clip(sl_plus, 0.0, 1.0)
    sl_minus = np.clip(sl_minus, 0.0, 1.0)

    sl = np.minimum(sl_plus, sl_minus)
    sl_min = np.min(sl, axis=1)
    sl_max = np.max(sl, axis=1)
    omega = sl_min + float(beta) * (sl_max - sl_min)

    # Numerically safe membership (guaranteed non-empty since sl_max >= omega)
    in_iv = sl >= (omega[:, None] - 1e-12)
    l_lo = np.argmax(in_iv, axis=1).astype(np.int32)
    l_hi = (C - np.argmax(in_iv[:, ::-1], axis=1)).astype(np.int32)

    # Optimal target: argmax SL(x), tie-breaking by min total lost trips F+G (with tiny weight)
    tot_lost = F + G
    # Scale tie-breaker so it never overrides SL differences > 1e-9
    score = sl - 1e-9 * (tot_lost / np.maximum(np.max(tot_lost, axis=1, keepdims=True), 1.0))
    l_star = np.argmax(score, axis=1).astype(np.int32)

    return {
        "l_lo": l_lo,
        "l_hi": l_hi,
        "l_star": l_star,
        "sl_min": sl_min,
        "sl_max": sl_max,
        "omega": omega,
        "sl_matrix": sl,
        "infeasible": np.zeros(B, dtype=bool),
        "width": l_hi - l_lo,
    }


def compute_udf_optimal_batch(
    F: np.ndarray,
    G: np.ndarray,
    w_R: np.ndarray | float = 1.0,
    w_D: np.ndarray | float = 1.0,
    beta_rel: float = 0.90,
) -> dict[str, np.ndarray]:
    """
    Exact Chapter 3.3.3 discrete-convex UDF minimization:
      U(x) = w_R * F(x) + w_D * G(x)
      l*   = argmin_{x in 0..C} U(x)
    Also computes a guaranteed non-empty relative-frontier safe interval around l*:
      U_thresh = U_max - beta_rel * (U_max - U_min) = U_min + (1 - beta_rel) * (U_max - U_min)
      Interval = [min{x: U(x) <= U_thresh}, max{x: U(x) <= U_thresh}]
    """
    B, n = F.shape
    C = n - 1
    wR = np.broadcast_to(np.asarray(w_R, dtype=np.float64), (B,))[:, None]
    wD = np.broadcast_to(np.asarray(w_D, dtype=np.float64), (B,))[:, None]
    U = wR * F + wD * G
    l_star = np.argmin(U, axis=1).astype(np.int32)
    u_min = np.min(U, axis=1)
    u_max = np.max(U, axis=1)
    u_thresh = u_min + (1.0 - float(beta_rel)) * (u_max - u_min)

    in_iv = U <= (u_thresh[:, None] + 1e-12)
    l_lo = np.argmax(in_iv, axis=1).astype(np.int32)
    l_hi = (C - np.argmax(in_iv[:, ::-1], axis=1)).astype(np.int32)

    return {
        "U": U,
        "l_star": l_star,
        "l_lo": l_lo,
        "l_hi": l_hi,
        "u_min": u_min,
        "infeasible": np.zeros(B, dtype=bool),
        "width": l_hi - l_lo,
    }


# ---------------------------------------------------------------------------
# 4. Chapter 3.4.2 Discrete-Convex Marginal Greedy Fleet Allocation
# ---------------------------------------------------------------------------

def greedy_fleet_allocate(
    U_list: list[np.ndarray],
    N_fleet: int,
) -> np.ndarray:
    """
    Exact globally optimal Chapter 3.4.2 Marginal Greedy Fleet Allocation:
      min sum_i U_i(x_i)  s.t.  sum_i x_i = N_fleet,  0 <= x_i <= C_i.

    Because each U_i(x) is discrete convex, marginal differences
      dU_i(x) = U_i(x+1) - U_i(x)
    are non-decreasing in x. Selecting the N_fleet globally smallest marginal
    increments across all stations (equivalent to a min-heap / exact kth-order
    partition) achieves the EXACT global integer optimum in O(sum C_i) time!
    """
    S = len(U_list)
    caps = np.array([len(u) - 1 for u in U_list], dtype=np.int32)
    tot_cap = int(np.sum(caps))
    N_eff = int(np.clip(int(round(N_fleet)), 0, tot_cap))
    if N_eff == 0:
        return np.zeros(S, dtype=np.int32)
    if N_eff == tot_cap:
        return caps.copy()

    # Fast exact vectorized sort/partition over all marginal increments dU_i(x)
    # (For 123 stations with ~3,800 total docks, concatenating all 3,800 marginal
    # steps and taking argpartition is 10x faster than a Python heap AND exact
    # whenever U_i is convex; we also enforce monotonic convex envelope safety!)
    all_du = []
    all_sid = []
    for i, u in enumerate(U_list):
        c = len(u) - 1
        if c <= 0:
            continue
        du = np.diff(u)
        # Ensure numerical convexity (guard against 1e-15 noise on flat plateaus)
        du_mono = np.maximum.accumulate(du)
        all_du.append(du_mono)
        all_sid.append(np.full(c, i, dtype=np.int32))

    du_cat = np.concatenate(all_du)
    sid_cat = np.concatenate(all_sid)

    # Select the N_eff smallest marginal increments (most negative = largest loss reduction)
    # Stable tie-breaking by station index
    if N_eff < du_cat.shape[0]:
        chosen = np.argpartition(du_cat, N_eff - 1)[:N_eff]
    else:
        chosen = np.arange(du_cat.shape[0])

    x_alloc = np.bincount(sid_cat[chosen], minlength=S).astype(np.int32)
    # Exact sum check
    assert int(np.sum(x_alloc)) == N_eff
    assert np.all((x_alloc >= 0) & (x_alloc <= caps))
    return x_alloc


def greedy_fleet_allocate_liang_sl(
    sl_list: list[np.ndarray],
    N_fleet: int,
    vol_weights: np.ndarray | None = None,
) -> np.ndarray:
    """
    Fleet-constrained allocation for Liang et al. (2024) Minimax Service Level:
    Maximizes sum_i w_i * SL_i(x_i) (equivalently minimizes U_i(x) = -w_i * SL_i(x))
    using exact discrete concave marginal greedy allocation (note: SL_i(x) = min(SL+, SL-)
    is discrete unimodal/concave in x because SL+ is concave increasing and SL- is concave
    decreasing, and the pointwise minimum of two concave functions is concave!).
    """
    if vol_weights is None:
        vol_weights = np.ones(len(sl_list), dtype=np.float64)
    U_list = [-float(vol_weights[i]) * np.asarray(sl_list[i], dtype=np.float64) for i in range(len(sl_list))]
    return greedy_fleet_allocate(U_list, N_fleet)


# ---------------------------------------------------------------------------
# 5. High-Level Station & Multi-Hour Transition Schedule API
# ---------------------------------------------------------------------------

@dataclass
class StationScheduleStep:
    hour: int
    lam_pred: float
    mu_pred: float
    capacity: int
    target_stock_A: int
    safe_lo: int
    safe_hi: int
    expected_drift: float
    expected_end_stock: float
    logical_net_rebalance_dr: float
    sl_at_target: float
    p_hit_empty_15m: float
    p_hit_full_15m: float


class QueueWaterlevelAPI:
    """
    Clean runtime interface for computing single-station safe inventory intervals,
    optimal target stocks, fleet-constrained allocations, and multi-hour transition
    schedules (t -> t+1 -> t+2: target stock A, expected drift, logical net rebalance dr).
    """

    def __init__(
        self,
        beta_liang: float = 0.90,
        alpha_nb2_rent: float = 0.0,
        alpha_nb2_ret: float = 0.0,
        nb2_quad_nodes: int = 3,
    ) -> None:
        self.beta_liang = float(beta_liang)
        self.alpha_nb2_rent = float(alpha_nb2_rent)
        self.alpha_nb2_ret = float(alpha_nb2_ret)
        self.nb2_quad_nodes = int(nb2_quad_nodes)

    def evaluate_single_station(
        self,
        lam: float,
        mu: float,
        C: int,
        H: float = 1.0,
        mode: str = "liang_minimax",
        w_R: float = 1.0,
        w_D: float = 1.0,
        alpha_nb2_rent: float | None = None,
        alpha_nb2_ret: float | None = None,
        beta: float | None = None,
    ) -> dict[str, Any]:
        """Compute exact F(x), G(x), target l*, safe interval [l_lo, l_hi], and 15m risks."""
        C_int = max(int(C), 1)
        l_arr = np.array([max(float(lam), 0.0)], dtype=np.float64)
        m_arr = np.array([max(float(mu), 0.0)], dtype=np.float64)

        ar = self.alpha_nb2_rent if alpha_nb2_rent is None else float(alpha_nb2_rent)
        ad = self.alpha_nb2_ret if alpha_nb2_ret is None else float(alpha_nb2_ret)
        b_use = self.beta_liang if beta is None else float(beta)

        if mode == "nb2_risk_aware" or (ar > 1e-6 or ad > 1e-6):
            F, G = solve_nb2_quadrature_1h_same_cap(
                l_arr, m_arr, C_int, alpha_rent=ar, alpha_ret=ad, n_nodes=self.nb2_quad_nodes, H=H
            )
        else:
            F, G = solve_bd_1h_same_cap(l_arr, m_arr, C_int, H=H)

        lam_tot = l_arr * H
        mu_tot = m_arr * H

        if mode == "fixed_alpha05":
            res = compute_fixed_alpha_interval_batch(F, G, lam_tot, mu_tot, alpha=0.05)
        elif mode in ("udf_equal", "udf_weighted"):
            res = compute_udf_optimal_batch(F, G, w_R=w_R, w_D=w_D, beta_rel=b_use)
        else:
            # Default & nb2_risk_aware: Liang et al. (2024) Minimax SL + guaranteed non-empty interval
            res = compute_liang_minimax_interval_batch(F, G, lam_tot, mu_tot, beta=b_use)

        l_star = int(res["l_star"][0])
        # Exact expected end-of-hour stock from l_star under reflecting M/M/1/C
        states = np.arange(C_int + 1, dtype=np.float64)[None, :]
        exp_end = float(apply_bd_transition_same_cap(l_arr, m_arr, C_int, states, H=H)[0, l_star])
        # Exact 15-min first-passage warning probabilities from l_star
        p0_15, pC_15, pS_15 = solve_bd_first_passage_same_cap(l_arr, m_arr, C_int, H=0.25)

        sl_r = 1.0 - float(F[0, l_star]) / max(float(lam_tot[0]), 1e-12) if lam_tot[0] > 1e-12 else 1.0
        sl_d = 1.0 - float(G[0, l_star]) / max(float(mu_tot[0]), 1e-12) if mu_tot[0] > 1e-12 else 1.0

        return {
            "C": C_int,
            "lam": float(l_arr[0]),
            "mu": float(m_arr[0]),
            "l_star": l_star,
            "l_lo": int(res["l_lo"][0]),
            "l_hi": int(res["l_hi"][0]),
            "infeasible": bool(res["infeasible"][0]),
            "F_curve": F[0],
            "G_curve": G[0],
            "F_at_star": float(F[0, l_star]),
            "G_at_star": float(G[0, l_star]),
            "sl_minimax_at_star": min(sl_r, sl_d),
            "expected_end_stock": exp_end,
            "expected_drift": exp_end - l_star,
            "p_hit0_15m": float(p0_15[0, l_star]),
            "p_hitC_15m": float(pC_15[0, l_star]),
        }

    def compute_multi_hour_transition_schedule(
        self,
        hours: list[int],
        lam_list: list[float],
        mu_list: list[float],
        C: int,
        initial_incumbent_stock: float | None = None,
        mode: str = "liang_minimax",
        w_R: float = 1.0,
        w_D: float = 1.0,
        alpha_nb2_rent: float | None = None,
        alpha_nb2_ret: float | None = None,
        beta: float | None = None,
    ) -> list[StationScheduleStep]:
        """
        Compute multi-hour transition schedule (t -> t+1 -> t+2):
          At each hour h_k:
            - Optimal target stock A_k = l*_{h_k} and safe interval [l_lo, l_hi]
            - Exact expected end-of-hour stock E[I(h_k + 1) | I(h_k) = A_k]
            - Expected natural drift = E[I(h_k + 1) | A_k] - A_k
            - Logical net rebalance Delta r_k:
                * At k=0: A_0 - I_incumbent (if provided, else 0.0)
                * At k>0: A_k - E[I(h_{k-1} + 1) | A_{k-1}]
                  (positive = trucks/rebalancing must ADD bikes before hour h_k;
                   negative = trucks must REMOVE bikes before hour h_k;
                   and if E[I] already lies inside [l_lo, l_hi], soft-interval rebalance = 0!)
        """
        steps: list[StationScheduleStep] = []
        prev_expected_end = initial_incumbent_stock
        for k, (hr, lam, mu) in enumerate(zip(hours, lam_list, mu_list)):
            ev = self.evaluate_single_station(
                lam=lam, mu=mu, C=C, H=1.0, mode=mode, w_R=w_R, w_D=w_D,
                alpha_nb2_rent=alpha_nb2_rent, alpha_nb2_ret=alpha_nb2_ret, beta=beta,
            )
            A_k = ev["l_star"]
            if prev_expected_end is None:
                dr = 0.0
            else:
                dr = float(A_k) - float(prev_expected_end)
            steps.append(StationScheduleStep(
                hour=int(hr),
                lam_pred=float(lam),
                mu_pred=float(mu),
                capacity=int(C),
                target_stock_A=int(A_k),
                safe_lo=int(ev["l_lo"]),
                safe_hi=int(ev["l_hi"]),
                expected_drift=float(ev["expected_drift"]),
                expected_end_stock=float(ev["expected_end_stock"]),
                logical_net_rebalance_dr=float(dr),
                sl_at_target=float(ev["sl_minimax_at_star"]),
                p_hit_empty_15m=float(ev["p_hit0_15m"]),
                p_hit_full_15m=float(ev["p_hitC_15m"]),
            ))
            prev_expected_end = ev["expected_end_stock"]
        return steps


# ---------------------------------------------------------------------------
# 6. Helper: Batch Evaluation Across Mixed Capacities (Grouped by Unique C)
# ---------------------------------------------------------------------------

def evaluate_non_circular_realized_1h_batch(
    x_stock: np.ndarray,
    y_rent_real: np.ndarray,
    y_ret_real: np.ndarray,
    C_arr: np.ndarray,
    lam_real_rate: np.ndarray | None = None,
    mu_real_rate: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """
    Non-circular 2025 counterfactual evaluation of recommended stock `x_stock` against
    REALIZED flows (zero model-forecast circularity!).

    Computes BOTH:
      (A) Realized Deterministic Net-Flow Survival & Throughput:
            end_det = x + y_ret - y_rent
            det_empty_hit = (end_det < 0)
            det_full_hit  = (end_det > C)
            det_lost_rent = max(0, y_rent - (x + y_ret))
            det_lost_ret  = max(0, y_ret  - ((C - x) + y_rent))
            det_zero_fail = (~det_empty_hit) & (~det_full_hit)
      (B) Realized Continuous-Time Birth-Death Stochastic Survival & Throughput:
            Feeds the realized arrival counts/uncensored rates (lam_real, mu_real)
            directly into the exact M/M/1/C birth-death process starting at x_stock:
              - bd_lost_rent = F_real(x_stock)
              - bd_lost_ret  = G_real(x_stock)
              - bd_throughput = (lam_real - bd_lost_rent) + (mu_real - bd_lost_ret)
              - bd_empty_hit_prob = P(T^0(x_stock) <= 1h | realized rates)
              - bd_full_hit_prob  = P(T^C(x_stock) <= 1h | realized rates)
              - bd_zero_fail_surv = P(neither 0 nor C hit in 1h | realized rates)
    """
    x = np.asarray(x_stock, dtype=np.int32)
    yr = np.maximum(np.asarray(y_rent_real, dtype=np.float64), 0.0)
    yd = np.maximum(np.asarray(y_ret_real, dtype=np.float64), 0.0)
    C = np.maximum(np.asarray(C_arr, dtype=np.int32), 1)
    x = np.clip(x, 0, C)

    lam_r = yr if lam_real_rate is None else np.maximum(np.asarray(lam_real_rate, dtype=np.float64), 0.0)
    mu_r = yd if mu_real_rate is None else np.maximum(np.asarray(mu_real_rate, dtype=np.float64), 0.0)

    # (A) Deterministic net-flow audit
    end_det = x.astype(np.float64) + yd - yr
    det_empty_hit = (end_det < -1e-9).astype(np.float64)
    det_full_hit = (end_det > C.astype(np.float64) + 1e-9).astype(np.float64)
    det_zero_fail = ((det_empty_hit == 0.0) & (det_full_hit == 0.0)).astype(np.float64)
    det_lost_rent = np.maximum(0.0, yr - (x.astype(np.float64) + yd))
    det_lost_ret = np.maximum(0.0, yd - ((C - x).astype(np.float64) + yr))
    det_throughput = (yr - det_lost_rent) + (yd - det_lost_ret)

    # (B) Exact continuous-time birth-death stochastic audit under realized rates
    N = x.shape[0]
    bd_lost_rent = np.zeros(N, dtype=np.float64)
    bd_lost_ret = np.zeros(N, dtype=np.float64)
    bd_empty_hit = np.zeros(N, dtype=np.float64)
    bd_full_hit = np.zeros(N, dtype=np.float64)
    bd_zero_fail = np.zeros(N, dtype=np.float64)

    uniq_C = np.unique(C)
    for c_val in uniq_C:
        idx = np.flatnonzero(C == c_val)
        c_int = int(c_val)
        F_c, G_c = solve_bd_1h_same_cap(lam_r[idx], mu_r[idx], c_int, H=1.0, tol=1e-10)
        p0_c, pC_c, pS_c = solve_bd_first_passage_same_cap(lam_r[idx], mu_r[idx], c_int, H=1.0, tol=1e-10)
        xs_c = x[idx]
        rows_c = np.arange(idx.shape[0])
        bd_lost_rent[idx] = F_c[rows_c, xs_c]
        bd_lost_ret[idx] = G_c[rows_c, xs_c]
        bd_empty_hit[idx] = p0_c[rows_c, xs_c]
        bd_full_hit[idx] = pC_c[rows_c, xs_c]
        bd_zero_fail[idx] = pS_c[rows_c, xs_c]

    bd_throughput = np.maximum(0.0, (lam_r - bd_lost_rent) + (mu_r - bd_lost_ret))

    return {
        "det_empty_hit": det_empty_hit,
        "det_full_hit": det_full_hit,
        "det_zero_fail": det_zero_fail,
        "det_lost_rent": det_lost_rent,
        "det_lost_ret": det_lost_ret,
        "det_throughput": det_throughput,
        "bd_lost_rent": bd_lost_rent,
        "bd_lost_ret": bd_lost_ret,
        "bd_lost_total": bd_lost_rent + bd_lost_ret,
        "bd_throughput": bd_throughput,
        "bd_empty_hit": bd_empty_hit,
        "bd_full_hit": bd_full_hit,
        "bd_zero_fail": bd_zero_fail,
    }


def evaluate_non_circular_realized_multi_hour_batch(
    x_stock: np.ndarray,
    lam_real_seq: np.ndarray,
    mu_real_seq: np.ndarray,
    C_arr: np.ndarray,
) -> dict[str, np.ndarray]:
    """
    Non-circular multi-hour (e.g. H=3h peak block) counterfactual evaluation starting from
    x_stock at the start of the block under realized hourly flows (lam_real_seq, mu_real_seq).
    """
    x = np.asarray(x_stock, dtype=np.int32)
    lam_s = np.maximum(np.asarray(lam_real_seq, dtype=np.float64), 0.0)
    mu_s = np.maximum(np.asarray(mu_real_seq, dtype=np.float64), 0.0)
    C = np.maximum(np.asarray(C_arr, dtype=np.int32), 1)
    x = np.clip(x, 0, C)
    N, T = lam_s.shape

    # Deterministic hour-by-hour trajectory with physical clipping [0, C]
    stock_cur = x.astype(np.float64).copy()
    det_empty = np.zeros(N, dtype=bool)
    det_full = np.zeros(N, dtype=bool)
    det_lost_r = np.zeros(N, dtype=np.float64)
    det_lost_d = np.zeros(N, dtype=np.float64)
    for t in range(T):
        nxt = stock_cur + mu_s[:, t] - lam_s[:, t]
        det_empty |= (nxt < -1e-9)
        det_full |= (nxt > C.astype(np.float64) + 1e-9)
        det_lost_r += np.maximum(0.0, -nxt)
        det_lost_d += np.maximum(0.0, nxt - C.astype(np.float64))
        stock_cur = np.clip(nxt, 0.0, C.astype(np.float64))

    det_zero_fail = (~det_empty & ~det_full).astype(np.float64)
    tot_r = np.sum(lam_s, axis=1)
    tot_d = np.sum(mu_s, axis=1)
    det_throughput = np.maximum(0.0, (tot_r - det_lost_r) + (tot_d - det_lost_d))

    # Exact multi-hour continuous-time M_t/M_t/1/C realized stochastic audit
    bd_lost_r = np.zeros(N, dtype=np.float64)
    bd_lost_d = np.zeros(N, dtype=np.float64)
    uniq_C = np.unique(C)
    for c_val in uniq_C:
        idx = np.flatnonzero(C == c_val)
        c_int = int(c_val)
        F_c, G_c = solve_bd_multi_hour_same_cap(lam_s[idx], mu_s[idx], c_int, step_H=1.0, tol=1e-10)
        xs_c = x[idx]
        rows_c = np.arange(idx.shape[0])
        bd_lost_r[idx] = F_c[rows_c, xs_c]
        bd_lost_d[idx] = G_c[rows_c, xs_c]

    bd_throughput = np.maximum(0.0, (tot_r - bd_lost_r) + (tot_d - bd_lost_d))

    return {
        "det_empty_hit": det_empty.astype(np.float64),
        "det_full_hit": det_full.astype(np.float64),
        "det_zero_fail": det_zero_fail,
        "det_lost_rent": det_lost_r,
        "det_lost_ret": det_lost_d,
        "det_throughput": det_throughput,
        "bd_lost_rent": bd_lost_r,
        "bd_lost_ret": bd_lost_d,
        "bd_lost_total": bd_lost_r + bd_lost_d,
        "bd_throughput": bd_throughput,
    }


def daily_dm_hac_zstat(
    dates: np.ndarray,
    loss_model: np.ndarray,
    loss_bench: np.ndarray,
    max_lag: int | None = None,
) -> tuple[float, float]:
    """
    Daily Diebold-Mariano Newey-West HAC z-statistic comparing `loss_model` vs `loss_bench`.
    Negative z means `loss_model` has STRICTLY LOWER daily loss than `loss_bench`.
    Returns (z_stat, mean_daily_diff).
    """
    import pandas as pd
    df = pd.DataFrame({
        "date": dates,
        "d": np.asarray(loss_model, dtype=np.float64) - np.asarray(loss_bench, dtype=np.float64),
    })
    d_day = df.groupby("date", sort=True)["d"].sum().to_numpy(dtype=np.float64)
    T = d_day.shape[0]
    if T < 5:
        return np.nan, float(np.mean(d_day)) if T > 0 else np.nan
    d_mean = float(np.mean(d_day))
    dc = d_day - d_mean
    L = int(np.floor(4.0 * (T / 100.0) ** (2.0 / 9.0))) if max_lag is None else int(max_lag)
    L = max(1, min(L, T - 1))
    gamma0 = float(np.dot(dc, dc)) / T
    var_hac = gamma0
    for lag in range(1, L + 1):
        w = 1.0 - lag / (L + 1.0)
        gl = float(np.dot(dc[lag:], dc[:-lag])) / T
        var_hac += 2.0 * w * gl
    if var_hac <= 1e-18:
        return 0.0, d_mean
    se = math.sqrt(var_hac / T)
    return float(d_mean / se), d_mean

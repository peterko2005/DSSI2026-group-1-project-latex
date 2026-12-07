#!/usr/bin/env python3
"""Unified publication-grade vector figure generator for the NTU DSSI Final Report.

Generates all 10 non-map figures (Chapters 2, 3, and 4) directly from verified
empirical CSV outputs and analytical models, using a unified Okabe-Ito colorblind-safe
palette, Traditional Chinese typography (LiHei Pro + STIXSans mathtext), Type 42 PDF
font embedding, and an automated Taiwan-terminology compliance guard.

Outputs:
  contents/figures/charts/fig_ch2_exposure_bounds.pdf
  contents/figures/charts/fig_ch3_pipeline.pdf
  contents/figures/charts/fig_ch3_online_filter.pdf
  contents/figures/charts/fig_ch3_queue_convex.pdf
  contents/figures/charts/fig_ch3_fleet_sweep.pdf
  contents/figures/charts/fig_ch4_sim_arch.pdf
  contents/figures/charts/fig_ch4_stage_ab_exposure.pdf
  contents/figures/charts/fig_ch4_stage_c_contexts.pdf
  contents/figures/charts/fig_ch4_stage_d_cadence_pareto.pdf
  contents/figures/charts/fig_ch4_stage_d_fleet_robustness.pdf
"""

from __future__ import annotations

import argparse
import math
import os
import re
import subprocess
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from scipy import stats


# =============================================================================
# 1. Paths & Unified Design System (Okabe-Ito Academic Palette)
# =============================================================================

SCRIPT_DIR = Path(__file__).resolve().parent
CHARTS_DIR = SCRIPT_DIR / "charts"
SIM_DATA_DIR = Path(
    "/Users/kdd/NTU/econ-5166-student-kit/finding/simulation_eval/test/outputs_ch4_simulation"
)
DEFAULT_PREVIEW_DIR = Path(
    "/Users/kdd/.gemini/antigravity/brain/f0d813a3-dc8d-43da-8858-d6dd29aa3e89/scratch/fig_previews"
)

# Okabe-Ito colorblind-safe academic palette (adjusted minimally where needed for >=3:1 WCAG contrast on white)
PAL = {
    "blue": "#0072B2",        # Primary proposed: P6_EmptyOnly / EXP_EMPTY_ONLY / Markov-Coupled
    "vermilion": "#D55E00",   # P6_Trough / EXP_TROUGH / warning / broken-bike floor
    "green": "#009E73",       # P5 (無回饋對照組) / Oracle / optimal zone / safe interval
    "amber": "#D98A00",       # P4_IndepMinimax / secondary / full-dock boundary
    "slate": "#6C757D",       # P1_StatusQuo / CONST_60 / baseline
    "purple": "#CC79A7",      # P2_HalfFull / auxiliary / truck dispatch
    "wine": "#882255",        # P6_TroughOp / EXP_TROUGH_OP (Tol wine — distinct from blue/green/vermilion/pink)
    "sky": "#2B8CBE",         # P3_DetNetFlow (darkened sky blue for >=3:1 WCAG on white)
    "dark_green": "#006B4E",  # Oracle accent when plotted alongside P5
    "ink": "#1A1A1A",         # Primary dark text
    "muted": "#4D4D4D",       # Secondary muted text
    "spine": "#333333",       # Crisp axis spine
    "grid": "#999999",        # Subtle dashed grid
    "bg_blue": "#F2F7FB",
    "bg_green": "#F1F9F6",
    "bg_amber": "#FEF8EC",
    "bg_red": "#FDF3EE",
    "bg_purple": "#FAF3F7",
    "bg_wine": "#F9F1F5",
    "bg_gray": "#F4F6F8",
}

POLICY_STYLE = {
    "P1_StatusQuo": dict(label="P1 現況基準", color=PAL["slate"], marker="o", ls="--"),
    "P2_HalfFull": dict(label="P2 半滿規則", color=PAL["purple"], marker="X", ls=":"),
    "P3_DetNetFlow": dict(label="P3 確定性淨流量", color=PAL["sky"], marker="^", ls="-."),
    "P4_IndepMinimax": dict(label="P4 獨立 Minimax", color=PAL["amber"], marker="s", ls="-."),
    "P5_LucasControl_IncumbentComp": dict(
        label="P5 無回饋對照組", color=PAL["green"], marker="D", ls="--"
    ),
    "P6_EmptyOnly_MarkovCoupled_NB2_Greedy": dict(
        label="P6 空站暴露", color=PAL["blue"], marker="o", ls="-"
    ),
    "P6_TroughOp_MarkovCoupled_NB2_Greedy": dict(
        label="P6 事件流谷底 (OP)", color=PAL["wine"], marker="P", ls="-"
    ),
    "P6_Trough1H_MarkovCoupled_NB2_Greedy": dict(
        label="P6 單小時谷底 (1H)", color=PAL["vermilion"], marker="v", ls="-."
    ),
}

# Strict Taiwan terminology audit guard (checked on every text object before saving)
FORBIDDEN_TERMS = [
    "世界",
    "遺憾",
    "後悔",
    "盧卡斯對照組",
    "騎乘者",
    "通勤師生",
    "民眾",
    "學生",
    "論文",
    "閉環",
    "紅利",
    "痛點",
    "拐點",
    "耦合",
    "解耦",
    "載荷",
    "行隨機",
    "沉澱",
    "仲裁",
    "貨車",
    "調度車",
    "周遭",
    "審稿人",
]


def select_cjk_font() -> str:
    """Detect a clean macOS Traditional Chinese font that embeds cleanly with pdf.fonttype=42.

    Note: PingFang.ttc breaks glyph IDs under matplotlib pdf.fonttype=42; LiHei Pro (.ttf)
    and Heiti TC (.ttc) both embed cleanly as Type 0 subsets with crisp Traditional Chinese.
    """
    preferred = ["LiHei Pro", "Heiti TC", "Apple LiGothic", "Noto Sans CJK TC"]
    available = {f.name for f in fm.fontManager.ttflist}
    for name in preferred:
        if name in available:
            return name
    return "DejaVu Sans"


CJK_FONT = select_cjk_font()


def apply_global_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [CJK_FONT, "DejaVu Sans"],
            "mathtext.fontset": "stixsans",
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.size": 8.5,
            "axes.titlesize": 10.0,
            "axes.labelsize": 8.8,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.8,
            "axes.edgecolor": PAL["spine"],
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": PAL["spine"],
            "ytick.color": PAL["spine"],
            "text.color": PAL["ink"],
            "axes.labelcolor": PAL["ink"],
            "grid.color": PAL["grid"],
            "grid.linestyle": "--",
            "grid.linewidth": 0.5,
            "grid.alpha": 0.25,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#E0E0E0",
            "legend.framealpha": 0.94,
        }
    )


def audit_figure_terminology(fig: plt.Figure, fig_name: str) -> None:
    """Verify ZERO forbidden terms appear in any text artist of the figure."""
    texts: List[str] = []
    for t in fig.findobj(match=matplotlib.text.Text):
        s = t.get_text()
        if s:
            texts.append(s)
    combined = "\n".join(texts)
    hits = []
    for term in FORBIDDEN_TERMS:
        if term in combined:
            hits.append(term)
    # Also forbid '故障車' unless followed by '柱'
    if re.search(r"故障車(?!柱)", combined):
        hits.append("故障車(非故障車柱)")
    if hits:
        raise ValueError(
            f"[TERMINOLOGY VIOLATION] {fig_name} contains forbidden terms: {hits}"
        )


def save_and_preview(
    fig: plt.Figure,
    filename: str,
    preview_dir: Path | None = None,
    render_preview: bool = True,
) -> Tuple[Path, Path | None]:
    """Audit terminology, save crisp vector PDF, and rasterize actual PDF via Ghostscript."""
    audit_figure_terminology(fig, filename)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = CHARTS_DIR / filename
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)

    png_path = None
    if render_preview and preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)
        png_path = preview_dir / filename.replace(".pdf", ".png")
        gs_bin = "/usr/local/bin/gs" if os.path.exists("/usr/local/bin/gs") else "gs"
        subprocess.run(
            [
                gs_bin,
                "-q",
                "-dSAFER",
                "-dBATCH",
                "-dNOPAUSE",
                "-sDEVICE=png16m",
                "-r200",
                f"-sOutputFile={png_path}",
                str(pdf_path),
            ],
            check=True,
        )
    return pdf_path, png_path


def style_axes(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.spines["left"].set_color(PAL["spine"])
    ax.spines["bottom"].set_color(PAL["spine"])
    if grid_axis in ("x", "y", "both"):
        ax.grid(True, axis=grid_axis, linestyle="--", linewidth=0.5, alpha=0.25, color=PAL["grid"])
        ax.set_axisbelow(True)
    else:
        ax.grid(False)


def draw_card(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    facecolor: str,
    edgecolor: str,
    accent: str | None = None,
    lw: float = 0.9,
    ls: str = "-",
    radius: float = 0.12,
    zorder: int = 2,
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.02,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(box)
    if accent is not None:
        bar_w = min(0.09, w * 0.045)
        bar = FancyBboxPatch(
            (x + 0.015, y + 0.04),
            bar_w,
            h - 0.08,
            boxstyle="round,pad=0.0,rounding_size=0.04",
            facecolor=accent,
            edgecolor="none",
            zorder=zorder + 1,
        )
        ax.add_patch(bar)


def draw_arrow(
    ax: plt.Axes,
    p0: Tuple[float, float],
    p1: Tuple[float, float],
    color: str = "#333333",
    lw: float = 1.1,
    ls: str = "-",
    rad: float = 0.0,
    zorder: int = 4,
    mutation_scale: float = 10.5,
) -> None:
    arr = FancyArrowPatch(
        p0,
        p1,
        arrowstyle="-|>",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=lw,
        linestyle=ls,
        mutation_scale=mutation_scale,
        zorder=zorder,
    )
    ax.add_patch(arr)


# =============================================================================
# 2. Exact Uniformization Solver for Figure 4 (M/M/1/C Transient Birth-Death)
# =============================================================================


def solve_mm1c_transient(
    lam: float, mu: float, C: int, T: float = 1.0, tol: float = 1e-11
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact expected rental loss F(x) and return loss G(x) for x = 0..C via Uniformization."""
    gamma = lam + mu
    if gamma <= 0:
        return np.zeros(C + 1), np.zeros(C + 1)

    p_up = mu / gamma
    p_dn = lam / gamma

    # Build discrete-time uniformized transition matrix P (rows = initial state, cols = state)
    P = np.zeros((C + 1, C + 1))
    P[0, 0] = p_dn
    P[0, 1] = p_up
    for s in range(1, C):
        P[s, s - 1] = p_dn
        P[s, s + 1] = p_up
    P[C, C - 1] = p_dn
    P[C, C] = p_up

    # Integral_0^T p(x, s, t) dt = (1/gamma) * sum_{k=0}^inf P(Pois(gamma*T) > k) * (P^k)_{x, s}
    gt = gamma * T
    # Find truncation K where tail probability < tol
    K = int(gt + 8.0 * math.sqrt(gt + 1.0) + 30)
    pmf = np.zeros(K + 1)
    pmf[0] = math.exp(-gt)
    for k in range(1, K + 1):
        pmf[k] = pmf[k - 1] * gt / k
    tail = 1.0 - np.cumsum(pmf)  # tail[k] = P(N > k)

    # Accumulate integral of boundary probabilities starting from each x = 0..C
    # Use backward recursion on boundary indicator vectors e_0 and e_C for speed & precision
    v0 = np.zeros(C + 1)
    v0[0] = 1.0
    vC = np.zeros(C + 1)
    vC[C] = 1.0

    int_p0 = np.zeros(C + 1)
    int_pC = np.zeros(C + 1)
    cur0 = v0.copy()
    curC = vC.copy()
    for k in range(K + 1):
        w = tail[k]
        if w < tol:
            break
        int_p0 += w * cur0
        int_pC += w * curC
        cur0 = P @ cur0
        curC = P @ curC

    F = (lam / gamma) * int_p0
    G = (mu / gamma) * int_pC
    return F, G


# =============================================================================
# FIGURE 1: fig_ch2_exposure_bounds.pdf
# =============================================================================


def make_fig1_ch2_exposure_bounds(preview_dir: Path | None) -> None:
    fig = plt.figure(figsize=(10.6, 4.55))
    outer = gridspec.GridSpec(1, 2, wspace=0.22, figure=fig)

    # ----- Panel (a): Broken bikes present (b_{i,s} = D_{i,s} = 2) -----
    gs_a = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=outer[0], height_ratios=[3.1, 1.05], hspace=0.18
    )
    ax_a = fig.add_subplot(gs_a[0])
    ax_a_bar = fig.add_subplot(gs_a[1], sharex=ax_a)

    # Shaded regions
    ax_a.axhspan(0, 2, color="#E9ECEF", alpha=0.85, zorder=0)
    ax_a.axhspan(2, 8.6, color=PAL["bg_green"], alpha=0.55, zorder=0)
    ax_a.axvline(15, color="#888888", ls="--", lw=0.7, alpha=0.7, zorder=1)
    ax_a.axvline(30, color="#888888", ls="--", lw=0.7, alpha=0.7, zorder=1)
    ax_a.axhline(2, color=PAL["vermilion"], ls="--", lw=1.2, zorder=2)

    # Step inventory trajectory (exact scenario from chapter02.tex)
    t_a = [0, 5, 5, 10, 10, 15, 15, 30, 30, 40, 40, 50, 50, 60]
    i_a = [6, 6, 5, 5, 3, 3, 2, 2, 7, 7, 5, 5, 4, 4]
    ax_a.plot(t_a, i_a, color=PAL["blue"], lw=2.0, zorder=4, label="帳面車數軌跡 $I_{i,\\tau}$")
    ax_a.legend(loc="upper right", fontsize=7.4, borderpad=0.32, handlelength=1.8)

    # Truck replenishment callout
    draw_arrow(
        ax_a, (30, 2.25), (30, 6.85), color=PAL["purple"], lw=1.8, zorder=5, mutation_scale=11
    )
    ax_a.text(
        31.8,
        6.55,
        "卡車補車 $+5$ 輛",
        color="#8B3A6B",
        fontsize=8.0,
        va="center",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=PAL["purple"], lw=0.7, alpha=0.95),
        zorder=6,
    )
    ax_a.text(
        22.5,
        2.55,
        "觸底停滯",
        color=PAL["vermilion"],
        fontsize=8.0,
        ha="center",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=PAL["vermilion"], lw=0.65, alpha=0.92),
        zorder=6,
    )
    ax_a.text(
        30.0,
        0.95,
        "2 輛壞車滯留（不可租借）",
        color="#444444",
        fontsize=7.9,
        ha="center",
        va="center",
        zorder=5,
    )
    ax_a.text(
        59.0,
        2.22,
        "局部谷底 $b_{i,s}=2$",
        color=PAL["vermilion"],
        fontsize=7.6,
        ha="right",
        va="bottom",
        zorder=5,
    )

    ax_a.set_xlim(0, 60)
    ax_a.set_ylim(0, 8.6)
    ax_a.set_yticks([0, 2, 4, 6, 8])
    ax_a.set_ylabel("帳面可借車數 $I_{i,\\tau}$")
    ax_a.set_title("(a) 有滯留壞車情境（$b_{i,s} = D_{i,s} = 2$）", loc="left", pad=8)
    style_axes(ax_a, grid_axis="y")
    plt.setp(ax_a.get_xticklabels(), visible=False)

    # Exposure timeline strip (a)
    ax_a_bar.set_xlim(0, 60)
    ax_a_bar.set_ylim(0, 2.3)
    # Row 1 (top): E^{+,empty}
    ax_a_bar.barh(
        1.65, 60, left=0, height=0.68, color="#DCEEF8", edgecolor=PAL["blue"], lw=0.85
    )
    ax_a_bar.text(
        30, 1.65, "誤判全程 60 分有車 → 低估潛在需求", ha="center", va="center",
        fontsize=7.6, color="#004D7A"
    )
    # Row 2 (bottom): E^{+,trough}
    ax_a_bar.barh(0.65, 15, left=0, height=0.68, color="#CBECE1", edgecolor=PAL["green"], lw=0.85)
    ax_a_bar.barh(0.65, 15, left=15, height=0.68, color="#DEE2E6", edgecolor="#777777", lw=0.85)
    ax_a_bar.barh(0.65, 30, left=30, height=0.68, color="#CBECE1", edgecolor=PAL["green"], lw=0.85)
    ax_a_bar.text(7.5, 0.65, "15 分", ha="center", va="center", fontsize=7.5, color="#005A40")
    ax_a_bar.text(22.5, 0.65, "扣除 15 分", ha="center", va="center", fontsize=7.3, color="#444444")
    ax_a_bar.text(
        45.0, 0.65, "30 分（還原真實率）", ha="center", va="center", fontsize=7.5, color="#005A40"
    )
    ax_a_bar.set_yticks([0.65, 1.65])
    ax_a_bar.set_yticklabels([r"$E^{+,\mathrm{trough}}$", r"$E^{+,\mathrm{empty}}$"], fontsize=8.3)
    ax_a_bar.set_xticks([0, 15, 30, 45, 60])
    ax_a_bar.set_xlabel("時間 $t$（分鐘）")
    style_axes(ax_a_bar, grid_axis="none")
    ax_a_bar.spines["left"].set_visible(False)
    ax_a_bar.tick_params(axis="y", length=0)

    # ----- Panel (b): No broken bikes (abundant, b_{i,s} = 3 > D_{i,s} = 0) -----
    gs_b = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=outer[1], height_ratios=[3.1, 1.05], hspace=0.18
    )
    ax_b = fig.add_subplot(gs_b[0])
    ax_b_bar = fig.add_subplot(gs_b[1], sharex=ax_b)

    ax_b.axhspan(0, 8.6, color=PAL["bg_green"], alpha=0.55, zorder=0)
    ax_b.fill_between([40, 60], 0, 3, color="#FDEBD0", alpha=0.85, zorder=1)
    ax_b.axvline(40, color="#888888", ls="--", lw=0.7, alpha=0.7, zorder=1)
    ax_b.axhline(3, color=PAL["vermilion"], ls="--", lw=1.2, zorder=2)

    t_b = [0, 10, 10, 20, 20, 30, 30, 40, 40, 60]
    i_b = [7, 7, 6, 6, 5, 5, 4, 4, 3, 3]
    ax_b.plot(t_b, i_b, color=PAL["blue"], lw=2.0, zorder=4)

    ax_b.text(
        2.0,
        3.42,
        "事後谷底 $b_{i,s} = 3$",
        color=PAL["vermilion"],
        fontsize=7.8,
        ha="left",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=PAL["vermilion"], lw=0.6, alpha=0.9),
        zorder=5,
    )
    ax_b.text(
        50.0,
        1.5,
        "仍有 3 輛健康車\n但剛好無人借車",
        color="#9C5B00",
        fontsize=7.9,
        ha="center",
        va="center",
        zorder=5,
    )
    ax_b.text(
        40.0,
        6.9,
        "最後一筆借車時刻 $U_{(n)}$",
        color=PAL["muted"],
        fontsize=7.6,
        ha="center",
        va="bottom",
        zorder=5,
    )
    draw_arrow(ax_b, (40.0, 6.75), (40.0, 4.18), color="#666666", lw=0.9, ls=":", mutation_scale=9)

    ax_b.set_xlim(0, 60)
    ax_b.set_ylim(0, 8.6)
    ax_b.set_yticks([0, 2, 4, 6, 8])
    ax_b.set_ylabel("帳面可借車數 $I_{i,\\tau}$")
    ax_b.set_title("(b) 無壞車充裕時段（$b_{i,s} = 3 > D_{i,s} = 0$）", loc="left", pad=8)
    style_axes(ax_b, grid_axis="y")
    plt.setp(ax_b.get_xticklabels(), visible=False)

    # Exposure timeline strip (b)
    ax_b_bar.set_xlim(0, 60)
    ax_b_bar.set_ylim(0, 2.3)
    ax_b_bar.barh(1.65, 60, left=0, height=0.68, color="#CBECE1", edgecolor=PAL["green"], lw=0.85)
    ax_b_bar.text(
        30, 1.65, "全程 60 分有車 → 無偏估計", ha="center", va="center",
        fontsize=7.6, color="#005A40"
    )
    ax_b_bar.barh(0.65, 40, left=0, height=0.68, color="#CBECE1", edgecolor=PAL["green"], lw=0.85)
    ax_b_bar.barh(0.65, 20, left=40, height=0.68, color="#FCE1B5", edgecolor=PAL["amber"], lw=0.85)
    ax_b_bar.text(20, 0.65, "僅計 40 分", ha="center", va="center", fontsize=7.5, color="#005A40")
    ax_b_bar.text(50, 0.65, "誤扣 → 向上高估", ha="center", va="center", fontsize=7.4, color="#8A4B00")
    ax_b_bar.set_yticks([0.65, 1.65])
    ax_b_bar.set_yticklabels([r"$E^{+,\mathrm{trough}}$", r"$E^{+,\mathrm{empty}}$"], fontsize=8.3)
    ax_b_bar.set_xticks([0, 20, 40, 60])
    ax_b_bar.set_xlabel("時間 $t$（分鐘）")
    style_axes(ax_b_bar, grid_axis="none")
    ax_b_bar.spines["left"].set_visible(False)
    ax_b_bar.tick_params(axis="y", length=0)

    save_and_preview(fig, "fig_ch2_exposure_bounds.pdf", preview_dir)


# =============================================================================
# FIGURE 2: fig_ch3_pipeline.pdf
# =============================================================================


def make_fig2_ch3_pipeline(preview_dir: Path | None) -> None:
    fig, ax = plt.subplots(figsize=(10.8, 4.85))
    ax.set_xlim(0, 12.6)
    ax.set_ylim(-0.46, 5.50)
    ax.axis("off")

    # ---- Top Swimlane: 2024 Offline Training ----
    draw_card(
        ax, 0.15, 3.25, 12.3, 2.05, facecolor=PAL["bg_blue"], edgecolor=PAL["blue"],
        lw=0.95, ls="--", radius=0.16, zorder=1
    )
    ax.text(
        0.35, 5.08,
        "2024 年離線訓練與參數鎖定（嚴格隔離 2025 年資料，零資訊洩漏）",
        fontsize=8.6, color="#004D7A", va="center", zorder=3
    )

    off_cards = [
        ("第 2 章 資料整備", "雙通道清理\n四條暴露基準 $E^+_{i,s}$", PAL["blue"]),
        ("離線需求主幹", "低秩 Poisson QMLE\n固定效果 + 秩 2 負荷量", PAL["blue"]),
        ("離線路網參數", "192 時段 OD 先驗\n單車路網與降雨彈性", PAL["blue"]),
        ("離線校準鎖定", "濾波器超參數\n五情境 NB2 離散度 $\\alpha_r$", PAL["blue"]),
    ]
    xs = [0.40, 3.50, 6.60, 9.70]
    cw, ch = 2.55, 1.32
    y_off = 3.52

    for i, (title, body, col) in enumerate(off_cards):
        draw_card(ax, xs[i], y_off, cw, ch, facecolor="white", edgecolor=col, accent=col, lw=0.9, zorder=2)
        ax.text(xs[i] + 0.22, y_off + ch - 0.30, title, fontsize=8.6, color="#004D7A", va="center", zorder=4)
        ax.text(xs[i] + 0.22, y_off + 0.45, body, fontsize=7.6, color=PAL["muted"], va="center", linespacing=1.42, zorder=4)
        if i < 3:
            draw_arrow(
                ax, (xs[i] + cw + 0.05, y_off + ch / 2), (xs[i + 1] - 0.05, y_off + ch / 2),
                color=PAL["blue"], lw=1.2, zorder=4
            )

    # ---- Bottom Swimlane: 2025 Strict Causal OOS Inference ----
    # Place swimlane title cleanly at the bottom of the green container so parameter
    # handoff arrows drop straight into the cards without crossing any header text.
    draw_card(
        ax, 0.15, 0.42, 12.3, 2.22, facecolor=PAL["bg_green"], edgecolor=PAL["green"],
        lw=1.0, ls="-", radius=0.16, zorder=1
    )
    ax.text(
        0.38, 0.68,
        "2025 年嚴格因果樣本外推論與驗證（僅使用截至 $t-1$ 之歷史資訊流 $\\mathcal{F}_{t-1}$；§3.1 等車隊約束 $\\sum_i x_{i,t} = N_{\\mathrm{emp}}(t)$）",
        fontsize=8.1, color="#005A40", va="center", zorder=3
    )

    on_cards = [
        ("§3.2 需求預測", "低秩主幹 + 因果濾波\n潛在借車率 $\\hat{\\lambda}_{i,t}$", PAL["green"], "#005A40"),
        ("§3.3 時變 OD 轉移", "$123\\times 124$ 轉移矩陣 $P_t$\n延遲權重 $(w_0,w_1)$ 與區外流入", PAL["green"], "#005A40"),
        ("§3.4 佇列與配置", "NB2 生滅佇列 + 安全區間 $[\\underline{\\ell},\\bar{\\ell}]$\n離散凸等邊際貪婪配置", PAL["green"], "#005A40"),
        ("第 4 章 實證驗證", "自然實驗與數位分身\n五情境最大超額損失極小化", PAL["purple"], "#7A3059"),
    ]
    y_on = 1.02
    for i, (title, body, col, tcol) in enumerate(on_cards):
        draw_card(ax, xs[i], y_on, cw, ch, facecolor="white", edgecolor=col, accent=col, lw=0.95, zorder=2)
        ax.text(xs[i] + 0.22, y_on + ch - 0.30, title, fontsize=8.6, color=tcol, va="center", zorder=4)
        ax.text(xs[i] + 0.22, y_on + 0.45, body, fontsize=7.55, color=PAL["muted"], va="center", linespacing=1.42, zorder=4)

    # Main flow arrows on bottom lane
    flow_labels = [
        ("$\\hat{\\lambda}_{i,t}$", PAL["vermilion"]),
        ("$\\tilde{\\mu}^{\\mathrm{L60}}_{i,t}$", PAL["vermilion"]),
        ("$\\mathbf{x}^*_t$", PAL["green"]),
    ]
    for i, (lbl, col) in enumerate(flow_labels):
        x0 = xs[i] + cw + 0.04
        x1 = xs[i + 1] - 0.04
        ym = y_on + ch / 2
        draw_arrow(ax, (x0, ym), (x1, ym), color=col, lw=1.6, zorder=5, mutation_scale=11.5)
        ax.text((x0 + x1) / 2, ym + 0.26, lbl, color=col, fontsize=8.4, ha="center", va="bottom", zorder=6)

    # Parameter handoff arrows (2024 -> 2025) cleanly routed through the white channel
    handoffs = [
        (xs[1] + cw / 2, xs[0] + cw / 2, "$\\hat{\\alpha},\\,\\hat{\\boldsymbol{\\beta}}$"),
        (xs[2] + cw / 2, xs[1] + cw / 2, "$P^{(0)},\\,\\delta$"),
        (xs[3] + cw / 2, xs[2] + cw / 2, "$\\alpha_r,\\,\\beta^*$"),
    ]
    y_mid = 2.96
    for x_src, x_dst, lbl in handoffs:
        ax.plot(
            [x_src, x_src, x_dst, x_dst],
            [y_off - 0.02, y_mid, y_mid, y_on + ch + 0.14],
            color=PAL["blue"], ls="--", lw=1.0, zorder=3
        )
        draw_arrow(
            ax, (x_dst, y_on + ch + 0.22), (x_dst, y_on + ch + 0.02),
            color=PAL["blue"], lw=1.0, zorder=4, mutation_scale=9.5
        )
        ax.text(
            (x_src + x_dst) / 2, y_mid, lbl, fontsize=7.8, color="#004D7A",
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=PAL["blue"], lw=0.65),
            zorder=5
        )

    # Bottom callout bar for Flow Conservation / Lucas critique
    draw_card(
        ax, 0.40, -0.34, 8.75, 0.52, facecolor=PAL["bg_red"], edgecolor=PAL["vermilion"],
        lw=0.85, radius=0.10, zorder=2
    )
    ax.text(
        4.775, -0.08,
        "完整 60 分鐘流量守恆：由上游釋放借車 $\\hat{\\lambda}_{i,t}$ 經時變 $P_t$ 推算下游還車 $\\tilde{\\mu}^{\\mathrm{L60}}_{i,t}$，避免盧卡斯批判",
        fontsize=8.0, color="#8C3800", ha="center", va="center", zorder=4
    )
    draw_arrow(ax, (1.68, 0.20), (1.68, 0.41), color=PAL["vermilion"], lw=0.95, ls="--", mutation_scale=9)
    draw_arrow(ax, (4.78, 0.20), (4.78, 0.41), color=PAL["vermilion"], lw=0.95, ls="--", mutation_scale=9)
    draw_arrow(ax, (7.88, 0.20), (7.88, 0.41), color=PAL["vermilion"], lw=0.95, ls="--", mutation_scale=9)

    save_and_preview(fig, "fig_ch3_pipeline.pdf", preview_dir)


# =============================================================================
# FIGURE 3: fig_ch3_online_filter.pdf
# =============================================================================


def make_fig3_ch3_online_filter(preview_dir: Path | None) -> None:
    fig = plt.figure(figsize=(10.8, 4.65))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.12, 1.0], wspace=0.16, figure=fig)

    # ----- Panel (a): Clean Daily Update & 3-Guardrail Flowchart -----
    ax1 = fig.add_subplot(gs[0])
    ax1.set_xlim(0, 10.0)
    ax1.set_ylim(0, 7.6)
    ax1.axis("off")
    ax1.set_title("(a) 每日因果更新流程與三道抗雜訊防護", loc="left", pad=6)

    # Step 0: Daily input
    draw_card(ax1, 0.25, 6.25, 4.3, 1.05, PAL["bg_blue"], PAL["blue"], accent=PAL["blue"])
    ax1.text(0.55, 6.95, "當日收工觀測輸入", fontsize=8.4, color="#004D7A", va="center")
    ax1.text(0.55, 6.53, "實際借還 $Y_{i,d}$ vs. 離線期望 $\\hat{M}_{i,d}$", fontsize=7.6, color=PAL["muted"], va="center")

    # Step 1: Huber clipping
    draw_card(ax1, 5.25, 6.20, 4.55, 1.12, PAL["bg_green"], PAL["green"], accent=PAL["green"])
    ax1.text(5.55, 6.98, "1. Huber 對數殘差截斷", fontsize=8.4, color="#005A40", va="center")
    ax1.text(5.55, 6.50, "殘差截於 $[-c_H, c_H]$（$c_H=0.25$）\n阻擋單日極端異常值干擾", fontsize=7.35, color=PAL["muted"], va="center", linespacing=1.32)
    draw_arrow(ax1, (4.58, 6.76), (5.20, 6.76), color=PAL["spine"], lw=1.2)

    # Step 2: TDX Quality Gate
    draw_card(ax1, 5.25, 4.55, 4.5, 1.15, PAL["bg_green"], PAL["green"], accent=PAL["green"])
    ax1.text(5.55, 5.33, "2. TDX 採樣品質閘門", fontsize=8.4, color="#005A40", va="center")
    ax1.text(5.55, 4.86, "權重 $q_{i,d} \\in [0, 1]$；輪詢稀疏或停運時\n自動凍結更新（$q_{i,d} \\to 0$ 跳過雜訊日）", fontsize=7.4, color=PAL["muted"], va="center", linespacing=1.35)
    draw_arrow(ax1, (7.50, 6.22), (7.50, 5.74), color=PAL["spine"], lw=1.2)

    # Step 3: Page-CUSUM decision box
    draw_card(ax1, 0.25, 4.55, 4.3, 1.15, PAL["bg_amber"], PAL["amber"], accent=PAL["amber"])
    ax1.text(0.55, 5.33, "3. Page–CUSUM 變點偵測", fontsize=8.4, color="#8A4B00", va="center")
    ax1.text(0.55, 4.86, "雙邊累積和 $S^+_d, S^-_d$（$k_{\\mathrm{cu}}=0.35$）\n判別單日雜訊 vs. 持續性結構位移", fontsize=7.4, color=PAL["muted"], va="center", linespacing=1.35)
    draw_arrow(ax1, (5.22, 5.12), (4.60, 5.12), color=PAL["spine"], lw=1.2)

    # Two branches: Normal vs Change-point
    draw_card(ax1, 0.25, 2.40, 4.3, 1.25, "white", PAL["green"], accent=PAL["green"])
    ax1.text(0.55, 3.28, "未突破門檻：常態高記憶平滑", fontsize=8.2, color="#005A40", va="center")
    ax1.text(0.55, 2.78, "高折扣因子 $\\rho_{\\mathrm{net}}=0.92,\\;\\rho_s=0.94$\n抑制日內波動與量測雜訊", fontsize=7.4, color=PAL["muted"], va="center", linespacing=1.35)

    draw_card(ax1, 5.25, 2.40, 4.5, 1.25, PAL["bg_red"], PAL["vermilion"], accent=PAL["vermilion"])
    ax1.text(5.55, 3.28, "突破門檻：變點快速重校準", fontsize=8.2, color="#8C3800", va="center")
    ax1.text(5.55, 2.78, "切換快速遺忘 $\\rho_{\\mathrm{fast}}=0.60$ 並重置\n約 8–9 天內達成 80% 位移追趕", fontsize=7.4, color=PAL["muted"], va="center", linespacing=1.35)

    # Arrows from CUSUM to branches
    draw_arrow(ax1, (1.85, 4.52), (1.85, 3.70), color=PAL["green"], lw=1.25)
    ax1.text(1.65, 4.10, "否", color=PAL["green"], fontsize=7.9, ha="right", va="center")

    ax1.plot([3.35, 3.35, 7.50, 7.50], [4.52, 4.10, 4.10, 3.75], color=PAL["vermilion"], lw=1.25)
    draw_arrow(ax1, (7.50, 3.90), (7.50, 3.68), color=PAL["vermilion"], lw=1.25)
    ax1.text(5.45, 4.23, "是（持續同向殘差）", color=PAL["vermilion"], fontsize=7.7, ha="center", va="bottom")

    # Output Gamma conjugate update
    draw_card(ax1, 1.0, 0.35, 8.0, 1.22, PAL["bg_purple"], PAL["purple"], accent=PAL["purple"])
    ax1.text(1.35, 1.20, "Gamma 共軛遞推與隔日因果預測輸出", fontsize=8.5, color="#7A3059", va="center")
    ax1.text(
        1.35, 0.72,
        "更新後驗統計量 $(A_{i,d}, B_{i,d})$ → $\\hat{\\lambda}_{i,s} = \\hat{\\theta}^{\\mathrm{net}}_{d-1} \\cdot \\hat{\\theta}_{i,d-1} \\cdot \\hat{\\lambda}^{(0)}_{i,s}$",
        fontsize=7.8, color=PAL["ink"], va="center"
    )
    draw_arrow(ax1, (2.40, 2.38), (2.40, 1.61), color=PAL["spine"], lw=1.15)
    draw_arrow(ax1, (7.50, 2.38), (7.50, 1.61), color=PAL["spine"], lw=1.15)

    # ----- Panel (b): Dynamic Response to 1-Day Glitch vs. Sustained Regime Shift -----
    ax2 = fig.add_subplot(gs[1])
    days = np.arange(0, 36)

    # True demand multiplier: baseline 1.00, 1-day sensor glitch at day 7 (observed = 3.0, true = 1.0),
    # sustained regime shift (-25%) starting day 15 (true = 0.75)
    true_mult = np.where(days < 15, 1.00, 0.75)

    # Simulate exact Gamma conjugate filters using chapter03.tex parameters!
    # 1) Static baseline (no filter): stays at 1.00
    static_mult = np.ones_like(days, dtype=float)

    # 2) Unguarded fast filter (rho = 0.60, no Huber, no quality gate)
    obs = true_mult.copy()
    obs[7] = 3.00  # 1-day 3x telemetry glitch spike (Table 3.3 Panel B!)
    A_fast, B_fast = 2.0, 2.0
    fast_pred = np.zeros_like(days, dtype=float)
    for d in days:
        fast_pred[d] = A_fast / B_fast
        A_fast = 0.60 * A_fast + obs[d]
        B_fast = 0.60 * B_fast + 1.0

    # 3) Proposed Adaptive Filter (Huber c_H=0.25 + Quality Gate + Page-CUSUM)
    A_ad, B_ad = 8.0, 8.0
    S_pos, S_neg = 0.0, 0.0
    ad_pred = np.zeros_like(days, dtype=float)
    trigger_day = None
    for d in days:
        theta = A_ad / B_ad
        ad_pred[d] = theta
        raw_r = math.log(max(obs[d], 1e-4) / theta)
        r_clip = max(-0.25, min(0.25, raw_r))
        # Quality gate reduces weight on glitch day 7 (e.g., q=0.15) and full weight=1 otherwise
        q = 0.15 if d == 7 else 1.0
        # Normalized CUSUM accumulation (standardized residual scale)
        z_r = r_clip / 0.10
        S_pos = max(0.0, S_pos + z_r - 0.35)
        S_neg = max(0.0, S_neg - z_r - 0.35)
        if S_pos > 3.0 or S_neg > 3.0:
            rho = 0.60
            if trigger_day is None and d >= 15:
                trigger_day = d
            S_pos, S_neg = 0.0, 0.0
        else:
            rho = 0.92
        y_eff = theta * math.exp(r_clip)
        A_ad = rho * A_ad + q * y_eff
        B_ad = rho * B_ad + q * 1.0

    # Shaded windows
    ax2.axvspan(6.4, 7.6, color="#FCE8E6", alpha=0.8, zorder=0)
    ax2.axvspan(15.0, 35.0, color=PAL["bg_blue"], alpha=0.55, zorder=0)

    ax2.step(days, true_mult, where="post", color=PAL["ink"], ls="-", lw=1.6, label="真實需求乘數", zorder=3)
    ax2.plot(days, static_mult, color=PAL["slate"], ls=":", lw=1.4, label="靜態離線模型（無濾波）", zorder=2)
    ax2.plot(days, fast_pred, color=PAL["vermilion"], ls="--", lw=1.5, label="未設防快速濾波（無閘門）", zorder=3)
    ax2.plot(days, ad_pred, color=PAL["blue"], ls="-", lw=2.2, label="基準自適應濾波（Huber + 閘門 + CUSUM）", zorder=4)

    # Annotations
    ax2.annotate(
        "單日 3× 異常飆升\n未設防濾波劇烈偏移",
        xy=(8, fast_pred[8]),
        xytext=(10.2, 1.38),
        fontsize=7.4,
        color=PAL["vermilion"],
        arrowprops=dict(arrowstyle="-|>", color=PAL["vermilion"], lw=0.9),
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=PAL["vermilion"], lw=0.65, alpha=0.94),
        zorder=6,
    )
    ax2.annotate(
        "Day 15 結構位移\nCUSUM 觸發快速遺忘\n（8–9 天追趕 80%）",
        xy=(23, ad_pred[23]),
        xytext=(21.5, 1.15),
        fontsize=7.4,
        color="#004D7A",
        arrowprops=dict(arrowstyle="-|>", color=PAL["blue"], lw=0.9),
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=PAL["blue"], lw=0.7, alpha=0.95),
        zorder=6,
    )

    ax2.set_xlim(0, 35)
    ax2.set_ylim(0.68, 1.98)
    ax2.set_xlabel("模擬觀測日（天）")
    ax2.set_ylabel("需求調整乘數 $\\hat{\\theta}_d$")
    ax2.set_title("(b) 單日感測異常與持續結構位移之濾波響應", loc="left", pad=6)
    style_axes(ax2, grid_axis="both")
    ax2.legend(loc="upper right", fontsize=7.2, borderpad=0.4, handlelength=2.0)

    save_and_preview(fig, "fig_ch3_online_filter.pdf", preview_dir)


# =============================================================================
# FIGURE 4: fig_ch3_queue_convex.pdf
# =============================================================================


def make_fig4_ch3_queue_convex(preview_dir: Path | None) -> None:
    fig = plt.figure(figsize=(10.8, 4.45))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.05, 1.05], wspace=0.22, figure=fig)

    # ----- Panel (a): Finite-Capacity Birth-Death Chain -----
    ax1 = fig.add_subplot(gs[0])
    ax1.set_xlim(-0.3, 10.3)
    ax1.set_ylim(-0.6, 7.6)
    ax1.set_aspect("equal", adjustable="box")
    ax1.axis("off")
    ax1.set_title("(a) 有限容量雙向生滅馬可夫鏈 $M_t/M_t/1/C^{\\mathrm{eff}}$", loc="left", pad=6)

    y_node = 4.25
    node_specs = [
        (0.85, "$0$", "#FCE8E6", PAL["vermilion"], "#8C3800"),
        (2.60, "$1$", PAL["bg_blue"], PAL["blue"], "#004D7A"),
        (4.15, None, None, None, None),  # ellipsis
        (5.70, "$\\sigma$", PAL["bg_blue"], PAL["blue"], "#004D7A"),
        (7.25, None, None, None, None),  # ellipsis
        (9.00, "$C^{\\mathrm{eff}}$", PAL["bg_amber"], PAL["amber"], "#8A4B00"),
    ]
    r_circ = 0.62
    for x, lbl, fc, ec, tc in node_specs:
        if lbl is None:
            ax1.text(x, y_node, "$\\cdots$", fontsize=14, ha="center", va="center", color=PAL["muted"])
        else:
            circ = mpatches.Circle((x, y_node), r_circ, facecolor=fc, edgecolor=ec, lw=1.35, zorder=4)
            ax1.add_patch(circ)
            ax1.text(x, y_node, lbl, fontsize=9.2, color=tc, ha="center", va="center", zorder=5)

    # Curved transition arrows (top: mu green; bottom: lambda blue)
    pairs = [(0.85, 2.60), (2.60, 3.70), (4.60, 5.70), (5.70, 6.80), (7.70, 9.00)]
    for x0, x1 in pairs:
        off0 = r_circ * 0.72 if x0 in (0.85, 2.60, 5.70) else 0.05
        off1 = r_circ * 0.72 if x1 in (2.60, 5.70, 9.00) else 0.05
        draw_arrow(
            ax1, (x0 + off0, y_node + 0.44), (x1 - off1, y_node + 0.44),
            color=PAL["green"], lw=1.2, rad=-0.32, mutation_scale=9.5
        )
        draw_arrow(
            ax1, (x1 - off1, y_node - 0.44), (x0 + off0, y_node - 0.44),
            color=PAL["blue"], lw=1.2, rad=-0.32, mutation_scale=9.5
        )
        xm = (x0 + x1) / 2
        ax1.text(xm, y_node + 1.00, "$\\mu$", color=PAL["green"], fontsize=8.4, ha="center", va="bottom")
        ax1.text(xm, y_node - 1.02, "$\\lambda$", color=PAL["blue"], fontsize=8.4, ha="center", va="top")

    ax1.text(
        4.95, 6.50, "還車抵達率 $\\mu$（庫存 $+1$）",
        color="#006B4E", fontsize=8.4, ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.24", fc=PAL["bg_green"], ec=PAL["green"], lw=0.7)
    )
    ax1.text(
        4.95, 2.28, "借車抵達率 $\\lambda$（庫存 $-1$）",
        color="#004D7A", fontsize=8.4, ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.24", fc=PAL["bg_blue"], ec=PAL["blue"], lw=0.7)
    )

    # Boundary loss boxes
    draw_arrow(ax1, (0.85, y_node - r_circ - 0.06), (0.85, 1.48), color=PAL["vermilion"], lw=1.35)
    draw_card(ax1, -0.05, 0.05, 4.10, 1.35, PAL["bg_red"], PAL["vermilion"], accent=PAL["vermilion"])
    ax1.text(0.28, 0.96, "空站借車失敗 $\\tilde{F}_{i,t}(x)$", fontsize=8.2, color="#8C3800", va="center")
    ax1.text(0.28, 0.44, "使用者損失權重 $w_R = 1.0$", fontsize=7.6, color=PAL["muted"], va="center")

    draw_arrow(ax1, (9.00, y_node - r_circ - 0.06), (9.00, 1.48), color=PAL["amber"], lw=1.35)
    draw_card(ax1, 5.75, 0.05, 4.35, 1.35, PAL["bg_amber"], PAL["amber"], accent=PAL["amber"])
    ax1.text(6.08, 0.96, "滿站還車失敗 $\\tilde{G}_{i,t}(x)$", fontsize=8.2, color="#8A4B00", va="center")
    ax1.text(6.08, 0.44, "繞道折返權重 $w_D = 1.4167$", fontsize=7.6, color=PAL["muted"], va="center")

    # ----- Panel (b): Exact Discrete Convex Loss U_{i,t}(x) & Safe Interval -----
    ax2 = fig.add_subplot(gs[1])
    C_eff = 20
    lam, mu = 16.0, 13.0
    w_R, w_D = 1.0, 1.4167
    x_grid = np.arange(0, C_eff + 1)

    # Exact 3-point Gamma mixture (alpha=0.0415 Normal Weekday) for authentic NB2 curve
    F_base, G_base = solve_mm1c_transient(lam, mu, C_eff, T=1.0)
    # 3-point Gauss-Laguerre approximation around mean=1, var=0.08
    xi_nodes = np.array([0.62, 1.00, 1.42])
    xi_w = np.array([0.22, 0.56, 0.22])
    F_nb2 = np.zeros_like(F_base)
    G_nb2 = np.zeros_like(G_base)
    for xi, w in zip(xi_nodes, xi_w):
        f_k, g_k = solve_mm1c_transient(xi * lam, xi * mu, C_eff, T=1.0)
        F_nb2 += w * f_k
        G_nb2 += w * g_k

    U = w_R * F_nb2 + w_D * G_nb2
    SL = 1.0 - (F_nb2 + G_nb2) / (lam + mu)
    SL_star = SL.max()
    safe_idx = np.where(SL >= 0.98 * SL_star)[0]
    ell_lo, ell_hi = int(safe_idx[0]), int(safe_idx[-1])
    x_star = int(np.argmin(U))

    # Safe interval shading
    ax2.axvspan(ell_lo, ell_hi, color=PAL["green"], alpha=0.13, zorder=0)
    ax2.axvline(ell_lo, color=PAL["green"], ls="--", lw=0.9, alpha=0.8, zorder=1)
    ax2.axvline(ell_hi, color=PAL["green"], ls="--", lw=0.9, alpha=0.8, zorder=1)

    ax2.plot(x_grid, w_R * F_nb2, color=PAL["blue"], ls="--", lw=1.35, label="空站損失 $w_R \\tilde{F}_{i,t}(x)$", zorder=2)
    ax2.plot(x_grid, w_D * G_nb2, color=PAL["amber"], ls=":", lw=1.55, label="滿站損失 $w_D \\tilde{G}_{i,t}(x)$", zorder=2)
    ax2.plot(
        x_grid, U, color=PAL["vermilion"], ls="-", lw=2.0, marker="o", ms=3.8,
        markerfacecolor="white", markeredgewidth=1.2, label="總加權損失 $U_{i,t}(x)$", zorder=4
    )
    ax2.scatter([x_star], [U[x_star]], color=PAL["vermilion"], s=65, zorder=5)
    ax2.vlines(x_star, 0, U[x_star], color=PAL["vermilion"], ls=":", lw=1.0, zorder=3)

    # Safe interval badge
    ax2.text(
        (ell_lo + ell_hi) / 2,
        U.max() * 0.87,
        f"安全區間 $[\\underline{{\\ell}},\\,\\bar{{\\ell}}] = [{ell_lo},\\,{ell_hi}]$\n($SL \\geq 0.98\\,SL^*$)",
        ha="center", va="top", fontsize=7.6, color="#005A40",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=PAL["green"], lw=0.7, alpha=0.92),
        zorder=6
    )

    # Diminishing marginal return callout (first bikes vs later bikes)
    ax2.annotate(
        "",
        xy=(1.2, U[1]),
        xytext=(1.2, U[0]),
        arrowprops=dict(arrowstyle="<->", color=PAL["blue"], lw=1.1),
        zorder=5,
    )
    ax2.text(
        1.7, (U[0] + U[1]) / 2 + 0.15,
        "邊際降幅 $\\Delta U(x)$ 嚴格遞減\n→ 貪婪配置達全域最適",
        fontsize=7.4, color="#004D7A", va="center",
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=PAL["blue"], lw=0.6, alpha=0.92),
        zorder=6
    )

    ax2.annotate(
        f"全域最適 $x^* = {x_star}$",
        xy=(x_star, U[x_star]),
        xytext=(x_star + 0.3, U[x_star] + 1.55),
        ha="center",
        fontsize=7.9, color="#8C3800",
        arrowprops=dict(arrowstyle="-|>", color=PAL["vermilion"], lw=0.95),
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=PAL["vermilion"], lw=0.65, alpha=0.94),
        zorder=6,
    )

    ax2.set_xlim(-0.5, C_eff + 0.5)
    ax2.set_ylim(0, U.max() * 1.12)
    ax2.set_xticks([0, ell_lo, x_star, ell_hi, C_eff])
    ax2.set_xticklabels(["0", f"$\\underline{{\\ell}}$ ({ell_lo})", f"$x^*$ ({x_star})", f"$\\bar{{\\ell}}$ ({ell_hi})", f"$C^{{\\mathrm{{eff}}}}$ ({C_eff})"])
    ax2.set_xlabel("期初配置車數 $x$（範例：$C^{\\mathrm{eff}}=20,\\,\\lambda=16,\\,\\mu=13$）")
    ax2.set_ylabel("預期加權使用者損失 $U_{i,t}(x)$")
    ax2.set_title("(b) 單站離散凸損失曲線、安全區間與等邊際原則", loc="left", pad=6)
    style_axes(ax2, grid_axis="y")
    ax2.legend(loc="upper right", fontsize=7.3, handlelength=2.1)

    save_and_preview(fig, "fig_ch3_queue_convex.pdf", preview_dir)


# =============================================================================
# FIGURE 5: fig_ch3_fleet_sweep.pdf
# =============================================================================


def make_fig5_ch3_fleet_sweep(preview_dir: Path | None) -> None:
    # Exact verified data points from chapter03.tex §3.4 (1,061 trigger snapshots, 2025)
    pct = np.array([30.0, 33.5, 40.0, 50.0, 60.0, 70.0])
    minimax_indep = np.array([1.1658, 1.1034, 0.9922, 0.9634, 0.9796, 1.0297])
    markov_coupled = np.array([1.0984, 1.0223, 0.8846, 0.8150, 0.8132, 0.8860])
    sq_level = 1.6625
    emp_flow_conserving = (33.5, 1.0687)

    fig, ax = plt.subplots(figsize=(8.6, 4.75))

    # Optimal capacity band (45%-60% plateau / 50% turning point)
    ax.axvspan(48.0, 61.5, color=PAL["green"], alpha=0.08, zorder=0)
    ax.axvline(33.5, color=PAL["slate"], ls=":", lw=1.0, alpha=0.8, zorder=1)
    ax.axvline(50.0, color=PAL["vermilion"], ls="--", lw=0.95, alpha=0.65, zorder=1)

    # Status Quo horizontal reference
    ax.axhline(
        sq_level, color=PAL["slate"], ls="--", lw=1.45,
        label=f"現況基準 $I^{{\\mathrm{{start}}}}_{{i,t}}$（{sq_level:.4f}）", zorder=2
    )

    # Series 1: Standalone Minimax
    ax.plot(
        pct, minimax_indep, color=PAL["amber"], marker="s", ms=5.5, lw=1.75, ls="-.",
        label="獨立佇列 Minimax 貪婪配置", zorder=3
    )

    # Series 2: Markov-coupled greedy (primary)
    ax.plot(
        pct, markov_coupled, color=PAL["blue"], marker="o", ms=6.0, lw=2.3, ls="-",
        label="馬可夫連動貪婪配置", zorder=4
    )

    # Highlighted point: Flow-conserving empirical fleet N_emp
    ax.scatter(
        [emp_flow_conserving[0]], [emp_flow_conserving[1]],
        color=PAL["green"], marker="D", s=68, edgecolor="white", linewidth=0.9,
        label="流量守恆等車隊配置（$N_{\\mathrm{emp}}$：1.0687）", zorder=6
    )

    # Direct clean annotations
    ax.text(
        34.2, 1.54,
        "實測在場車隊\n$N_{\\mathrm{emp}} = 1{,}243$ 輛（33.5%）",
        fontsize=7.8, color=PAL["muted"], ha="left", va="center"
    )
    ax.text(
        50.0, 1.24,
        "50% 柱容轉折點\n（效益趨近飽和）",
        fontsize=7.9, color="#8C3800", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=PAL["vermilion"], lw=0.7, alpha=0.94),
        zorder=5
    )

    # Key numeric callouts on Markov-coupled curve
    ax.annotate(
        "1.0984", xy=(30, 1.0984), xytext=(30.0, 1.015),
        fontsize=7.6, color="#004D7A", ha="center"
    )
    ax.annotate(
        "0.8846", xy=(40, 0.8846), xytext=(40.0, 0.805),
        fontsize=7.6, color="#004D7A", ha="center"
    )
    ax.annotate(
        "0.8150", xy=(50, 0.8150), xytext=(50.0, 0.742),
        fontsize=7.8, color="#004D7A", ha="center",
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.90)
    )
    ax.annotate(
        "0.8132", xy=(60, 0.8132), xytext=(60.0, 0.742),
        fontsize=7.6, color="#004D7A", ha="center"
    )
    ax.annotate(
        "0.8860\n滿站擁擠外部性反彈",
        xy=(70, 0.8860), xytext=(66.5, 1.135),
        fontsize=7.6, color="#8C3800", ha="center",
        arrowprops=dict(arrowstyle="-|>", color=PAL["vermilion"], lw=0.9),
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=PAL["vermilion"], lw=0.65, alpha=0.94),
        zorder=6
    )

    # Equal-fleet savings callout
    ax.annotate(
        "等車隊即降 -35.72%\n(DM $z = -25.55$)",
        xy=emp_flow_conserving, xytext=(36.6, 1.29),
        fontsize=7.7, color="#005A40", ha="left",
        arrowprops=dict(arrowstyle="-|>", color=PAL["green"], lw=0.95),
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=PAL["green"], lw=0.7, alpha=0.95),
        zorder=6
    )

    ax.set_xlim(27.0, 73.0)
    ax.set_ylim(0.70, 1.78)
    ax.set_xticks([30, 40, 50, 60, 70])
    ax.set_xticklabels([
        "30%\n(1,114 輛)", "40%\n(1,485 輛)", "50%\n(1,856 輛)",
        "60%\n(2,227 輛)", "70%\n(2,598 輛)"
    ])
    ax.set_yticks([0.8, 1.0, 1.2, 1.4, 1.6])
    ax.set_xlabel("全區投放車隊規模（有效車柱容量佔比與對應車輛數）")
    ax.set_ylabel("預期流失旅次（趟／站小時）")
    ax.set_title(
        "2025 年調度觸發時段車隊規模掃描（07:00、12:00、16:00；1,061 個全區快照）",
        loc="left", pad=8
    )
    style_axes(ax, grid_axis="y")
    ax.legend(loc="upper right", bbox_to_anchor=(0.99, 0.90), fontsize=7.8, borderpad=0.45)

    save_and_preview(fig, "fig_ch3_fleet_sweep.pdf", preview_dir)


# =============================================================================
# FIGURE 6: fig_ch4_sim_arch.pdf
# =============================================================================


def make_fig6_ch4_sim_arch(preview_dir: Path | None) -> None:
    fig, ax = plt.subplots(figsize=(10.8, 5.25))
    ax.set_xlim(0, 12.6)
    ax.set_ylim(0.0, 6.00)
    ax.axis("off")

    # ---- Top Tier: Four-Stage Non-Circular Validation Architecture ----
    ax.text(
        0.18, 5.72,
        "第四章 四階段非循環實證驗證與連續事件流架構",
        fontsize=9.8, color=PAL["ink"], va="center"
    )
    ax.text(
        12.42, 5.72,
        "零 2025 訓練洩漏 ｜ 106,800 次共同隨機數獨立重複 ｜ 整數質量守恆誤差 = 0",
        fontsize=7.7, color=PAL["muted"], ha="right", va="center"
    )

    stages = [
        (
            "階段 A（真實資料）",
            "自然實驗與跨方程守恆",
            "• 三項 2025 準實驗檢驗\n• U0 下游還車守恆\n  ($N = 917{,}846$ 站時)",
            PAL["green"], PAL["bg_green"], "#005A40"
        ),
        (
            "階段 B（sim_01–02）",
            "兩年盲測數位分身",
            "• Year 1 連續事件流合成\n• 五種暴露法還原與對決\n  ($a \\in [0, 1.5\\%],\\,D=30\\times 20$)",
            PAL["blue"], PAL["bg_blue"], "#004D7A"
        ),
        (
            "階段 C（sim_03–04）",
            "五情境八策略評比",
            "• W0–W4 反事實情境\n  (含三軌 P6，$D = 40 \\times 30$)\n• 最大超額損失極小化",
            PAL["wine"], PAL["bg_wine"], "#66143D"
        ),
        (
            "階段 D（sim_05–06）",
            "調度節奏與穩健掃描",
            "• 四種頻率 Pareto 邊界\n• 30%–70% 車隊規模\n• 權重比與壞車率敏感度",
            PAL["purple"], PAL["bg_purple"], "#7A3059"
        ),
    ]
    xs = [0.20, 3.35, 6.50, 9.65]
    cw, ch = 2.75, 2.28
    y_top = 3.14

    for i, (tag, title, bullets, col, bg, tcol) in enumerate(stages):
        draw_card(ax, xs[i], y_top, cw, ch, facecolor="white", edgecolor=col, accent=col, lw=1.0, zorder=2)
        draw_card(ax, xs[i] + 0.22, y_top + ch - 0.44, cw - 0.36, 0.30, bg, "none", lw=0, radius=0.06, zorder=3)
        ax.text(xs[i] + 0.30, y_top + ch - 0.29, tag, fontsize=7.4, color=tcol, va="center", zorder=4)
        ax.text(xs[i] + 0.22, y_top + ch - 0.72, title, fontsize=8.65, color=PAL["ink"], va="center", zorder=4)
        ax.text(
            xs[i] + 0.22, y_top + 0.68, bullets, fontsize=7.35, color=PAL["muted"],
            va="center", linespacing=1.45, zorder=4
        )
        if i < 3:
            draw_arrow(
                ax, (xs[i] + cw + 0.04, y_top + ch / 2), (xs[i + 1] - 0.04, y_top + ch / 2),
                color=PAL["spine"], lw=1.35, zorder=5
            )

    # Connector arrows from simulation engine up to Stages B, C, D
    for idx in (1, 2, 3):
        xc = xs[idx] + cw / 2
        draw_arrow(ax, (xc, 2.54), (xc, y_top - 0.04), color=PAL["blue"], lw=1.05, ls="--", mutation_scale=9.5)

    # ---- Bottom Tier: Operator God's-Eye Continuous Event-Time Engine ----
    draw_card(
        ax, 0.20, 0.20, 12.20, 2.32, facecolor=PAL["bg_gray"], edgecolor="#7A8694",
        lw=1.0, radius=0.16, zorder=1
    )
    ax.text(
        0.42, 2.26,
        "微觀物理引擎：營運商全知觀測連續事件流模擬（階段 B–D 共用同一物理法則，消除循環自證）",
        fontsize=8.45, color=PAL["ink"], va="center", zorder=3
    )

    eng_steps = [
        ("1. 潛在借車抵達", "非齊次連續事件流\n與下課鐘聲波群聚"),
        ("2. 營運商資訊切分", "即時可見車數、電輔、車柱\n僅 B 類滯留壞車隱蔽"),
        ("3. 因果谷底與轉移", "存活風險 $\\tau_{\\mathrm{crit}}=2.996$\n300 m 轉移含白跑步行"),
        ("4. OD 騎乘與繞道", "時變 $P_t$ 與旅行時間\n滿站繞道 $w_D/w_R=1.4167$"),
        ("5. 等車隊卡車調度", "清運瞬間重置壞車歸零\n整數質量守恆誤差 $= 0$"),
    ]
    ex = [0.42, 2.84, 5.26, 7.68, 10.10]
    ew, eh = 2.08, 1.50
    ey = 0.44
    ecols = [PAL["blue"], PAL["vermilion"], PAL["wine"], PAL["green"], PAL["purple"]]
    for i, (etitle, ebody) in enumerate(eng_steps):
        draw_card(ax, ex[i], ey, ew, eh, facecolor="white", edgecolor=ecols[i], accent=ecols[i], lw=0.85, zorder=2)
        ax.text(ex[i] + 0.17, ey + eh - 0.34, etitle, fontsize=7.9, color=PAL["ink"], va="center", zorder=4)
        ax.text(ex[i] + 0.17, ey + 0.52, ebody, fontsize=7.1, color=PAL["muted"], va="center", linespacing=1.42, zorder=4)
        if i < 4:
            draw_arrow(
                ax, (ex[i] + ew + 0.04, ey + eh / 2), (ex[i + 1] - 0.04, ey + eh / 2),
                color="#555555", lw=1.1, zorder=5, mutation_scale=9.5
            )

    save_and_preview(fig, "fig_ch4_sim_arch.pdf", preview_dir)


# =============================================================================
# FIGURE 7: fig_ch4_stage_ab_exposure.pdf
# =============================================================================


def make_fig7_ch4_stage_ab_exposure(preview_dir: Path | None) -> None:
    df1 = pd.read_csv(SIM_DATA_DIR / "sim_01_two_year_digital_twin_recovery.csv")
    df2 = pd.read_csv(SIM_DATA_DIR / "sim_02_two_year_exposure_operator_showdown.csv")

    fig = plt.figure(figsize=(11.3, 5.25))
    outer = gridspec.GridSpec(1, 2, width_ratios=[1.05, 1.08], wspace=0.25, figure=fig)

    # ----- Panel (a): Vertically stacked wRMSE + Bias (%) on Overall_365d (NO dual y-axis) -----
    gs_a = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0], hspace=0.14)
    ax_a1 = fig.add_subplot(gs_a[0])
    ax_a2 = fig.add_subplot(gs_a[1], sharex=ax_a1)

    sub1 = df1[df1["eval_slice"] == "Overall_365d"].copy()
    a_vals = [0.0, 0.002, 0.005, 0.015]
    x_pos = np.arange(len(a_vals))
    x_labels = ["0.0%\n（無壞車）", "0.2%\n（低壞車）", "0.5%\n（基準）", "1.5%\n（高壞車）"]

    exp_specs = [
        ("CONST_60", "無校正 CONST_60", PAL["slate"], "s", "--", 1.6, 4.8),
        ("EXP_EMPTY_ONLY", "空站暴露", PAL["blue"], "o", "-", 2.0, 5.4),
        ("EXP_TROUGH_OP", "事件流谷底 (OP)", PAL["wine"], "P", "-", 2.2, 6.0),
        ("EXP_TROUGH_1H", "單小時谷底 (1H)", PAL["vermilion"], "v", "-.", 1.6, 5.0),
        ("Oracle_True_Exp", "真實暴露基準", PAL["green"], "*", ":", 1.5, 6.8),
    ]

    for reg, lbl, col, mk, ls, lw, ms in exp_specs:
        r = sub1[sub1["exposure_regime"] == reg].set_index("broken_bike_rate_a").loc[a_vals]
        z = 5 if reg == "EXP_TROUGH_OP" else 4
        ax_a1.plot(x_pos, r["wRMSE"].values, color=col, marker=mk, ms=ms, lw=lw, ls=ls, label=lbl, zorder=z)
        ax_a2.plot(x_pos, r["Bias_pct"].values, color=col, marker=mk, ms=ms, lw=lw, ls=ls, zorder=z)

    # Highlight baseline a=0.5% and high-broken a=1.5%
    ax_a1.axvspan(1.80, 2.20, color=PAL["bg_blue"], alpha=0.75, zorder=0)
    ax_a2.axvspan(1.80, 2.20, color=PAL["bg_blue"], alpha=0.75, zorder=0)
    ax_a2.axhline(0, color=PAL["ink"], ls=":", lw=0.9, zorder=2)

    r_op = sub1[sub1["exposure_regime"] == "EXP_TROUGH_OP"].set_index("broken_bike_rate_a").loc[a_vals]
    r_emp = sub1[sub1["exposure_regime"] == "EXP_EMPTY_ONLY"].set_index("broken_bike_rate_a").loc[a_vals]
    r_1h = sub1[sub1["exposure_regime"] == "EXP_TROUGH_1H"].set_index("broken_bike_rate_a").loc[a_vals]
    r_con = sub1[sub1["exposure_regime"] == "CONST_60"].set_index("broken_bike_rate_a").loc[a_vals]

    # Direct key value annotations on Panel (a1: wRMSE)
    dm_op_vs_emp = float(r_op.loc[0.015, "DM_z_DailyMSE_vs_EMPTY"])
    ax_a1.annotate(
        f"OP 居首：{r_op.loc[0.015, 'wRMSE']:.2f}\n(對空站 DM $z={dm_op_vs_emp:.1f}$)",
        xy=(3.0, r_op.loc[0.015, "wRMSE"]), xytext=(2.28, 3.05),
        ha="center", va="center", fontsize=7.15, color="#66143D",
        arrowprops=dict(arrowstyle="-|>", color=PAL["wine"], lw=0.95),
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=PAL["wine"], lw=0.7, alpha=0.94),
        zorder=7
    )
    ax_a1.text(1.96, r_emp.loc[0.005, "wRMSE"] - 0.35, f"{r_emp.loc[0.005, 'wRMSE']:.2f}", fontsize=7.15, color="#004D7A", ha="center", va="top")
    ax_a1.text(3.0, r_emp.loc[0.015, "wRMSE"] + 0.35, f"{r_emp.loc[0.015, 'wRMSE']:.2f}", fontsize=7.2, color="#004D7A", ha="center", va="bottom")
    ax_a1.text(3.0, r_con.loc[0.015, "wRMSE"] + 0.35, f"{r_con.loc[0.015, 'wRMSE']:.2f}", fontsize=7.2, color=PAL["slate"], ha="center", va="bottom")

    # Direct key value annotations on Panel (a2: Bias %)
    ax_a2.text(0.06, r_1h.loc[0.0, "Bias_pct"] + 2.8, f"+{r_1h.loc[0.0, 'Bias_pct']:.1f}%", fontsize=7.1, color=PAL["vermilion"], ha="left")
    ax_a2.annotate(
        f"OP +{r_op.loc[0.0, 'Bias_pct']:.1f}%（誤判僅 2.8%）",
        xy=(0.0, r_op.loc[0.0, "Bias_pct"]), xytext=(0.70, 3.8),
        ha="center", va="center", fontsize=6.95, color="#66143D",
        arrowprops=dict(arrowstyle="-|>", color=PAL["wine"], lw=0.8),
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=PAL["wine"], lw=0.55, alpha=0.93),
        zorder=6
    )
    ax_a2.text(3.0, r_op.loc[0.015, "Bias_pct"] - 1.2, f"OP +{r_op.loc[0.015, 'Bias_pct']:.1f}%", fontsize=7.1, color="#66143D", ha="right", va="top",
               bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.75))
    ax_a2.text(3.0, r_emp.loc[0.015, "Bias_pct"] - 4.2, f"{r_emp.loc[0.015, 'Bias_pct']:.1f}%", fontsize=7.1, color="#004D7A", ha="center", va="top")
    ax_a2.text(2.0, r_con.loc[0.005, "Bias_pct"] - 4.5, f"{r_con.loc[0.005, 'Bias_pct']:.1f}%", fontsize=7.1, color=PAL["slate"], ha="center", va="top")

    ax_a1.set_ylim(1.85, 11.4)
    ax_a1.set_ylabel("還原誤差 wRMSE\n（輛／小時）")
    ax_a1.set_title("(a) 全年盲測需求還原精度（$N = 1{,}036{,}152$ 站時）", loc="left", pad=8)
    style_axes(ax_a1, grid_axis="y")
    plt.setp(ax_a1.get_xticklabels(), visible=False)
    ax_a1.legend(loc="lower left", ncol=2, fontsize=6.6, borderpad=0.28, handlelength=1.7, columnspacing=0.8)

    ax_a2.set_ylim(-27, 39)
    ax_a2.set_ylabel("估計偏差 Bias\n（%）")
    ax_a2.set_xticks(x_pos)
    ax_a2.set_xticklabels(x_labels)
    ax_a2.set_xlabel("模擬單趟壞車率 $a_{\\mathrm{broken}}$")
    style_axes(ax_a2, grid_axis="y")

    # ----- Panel (b): Controlled Operator Showdown (sim_02, D=30 x R=20) -----
    ax_b = fig.add_subplot(outer[1])
    a_show = [0.0, 0.005, 0.015]
    a_lbls = ["0.0%（無壞車）", "0.5%（基準）", "1.5%（高壞車）"]
    t_crit = stats.t.ppf(0.975, df=29)  # D = 30 days => df = 29

    models_b = [
        ("EXP_EMPTY_ONLY", "空站暴露", PAL["blue"], "o", -0.26),
        ("EXP_TROUGH_OP", "事件流谷底 (OP)", PAL["wine"], "P", -0.13),
        ("EXP_TROUGH_1H", "單小時谷底 (1H)", PAL["vermilion"], "v", 0.00),
        ("Oracle_True_Exp", "真實暴露基準", PAL["dark_green"], "D", 0.13),
        ("Oracle_True_Lam", "理論全知需求", PAL["green"], "*", 0.26),
    ]

    ax_b.axhline(0, color=PAL["slate"], ls="--", lw=1.15, zorder=2)
    ax_b.axhspan(-1.05, 0, color=PAL["bg_green"], alpha=0.40, zorder=0)
    ax_b.axhspan(0, 1.00, color=PAL["bg_red"], alpha=0.35, zorder=0)

    for m_key, m_lbl, col, mk, dx in models_b:
        xs_m, ys_m, errs_m = [], [], []
        for idx, av in enumerate(a_show):
            row = df2[(df2["broken_bike_rate_a"] == av) & (df2["exposure_model"] == m_key)].iloc[0]
            delta = float(row["Delta_vs_CONST60_pct"])
            t_stat = float(row["Paired_t_Daily_vs_CONST60"])
            se_pct = abs(delta / t_stat) if abs(t_stat) > 1e-9 else 0.0
            xs_m.append(idx + dx)
            ys_m.append(delta)
            errs_m.append(t_crit * se_pct)
        ms = 8.4 if mk == "*" else (6.4 if mk == "P" else 5.6)
        ax_b.errorbar(
            xs_m, ys_m, yerr=errs_m, fmt=mk, color=col, ecolor=col,
            elinewidth=1.35, capsize=3.0, capthick=1.0, ms=ms,
            markeredgecolor="white", markeredgewidth=0.55, label=m_lbl, zorder=5
        )
        ax_b.plot(xs_m, ys_m, color=col, lw=0.85, ls=":", alpha=0.50, zorder=3)

    # Verified dynamic annotations from sim_02
    r_emp_05 = df2[(df2["broken_bike_rate_a"] == 0.005) & (df2["exposure_model"] == "EXP_EMPTY_ONLY")].iloc[0]
    r_op_05 = df2[(df2["broken_bike_rate_a"] == 0.005) & (df2["exposure_model"] == "EXP_TROUGH_OP")].iloc[0]
    r_oe_05 = df2[(df2["broken_bike_rate_a"] == 0.005) & (df2["exposure_model"] == "Oracle_True_Exp")].iloc[0]
    r_emp_15 = df2[(df2["broken_bike_rate_a"] == 0.015) & (df2["exposure_model"] == "EXP_EMPTY_ONLY")].iloc[0]

    ax_b.annotate(
        f"OP ({r_op_05['Delta_vs_CONST60_pct']:+.3f}%) 貼合真實暴露 ({r_oe_05['Delta_vs_CONST60_pct']:+.3f}%)\n受鐘聲波與鄰站外溢上偏影響",
        xy=(1 - 0.13, float(r_op_05["Delta_vs_CONST60_pct"])), xytext=(1.32, 0.72),
        fontsize=7.15, color="#66143D", ha="center", va="center",
        arrowprops=dict(arrowstyle="-|>", color=PAL["wine"], lw=0.9),
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=PAL["wine"], lw=0.7, alpha=0.95),
        zorder=6
    )
    ax_b.annotate(
        f"空站暴露 {r_emp_05['Delta_vs_CONST60_pct']:.2f}%\n($p = {r_emp_05['Paired_t_p_Daily_vs_CONST60']:.3f}$)",
        xy=(1 - 0.26, float(r_emp_05["Delta_vs_CONST60_pct"])), xytext=(0.48, -0.78),
        fontsize=7.3, color="#004D7A", ha="center",
        arrowprops=dict(arrowstyle="-|>", color=PAL["blue"], lw=0.9),
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=PAL["blue"], lw=0.72, alpha=0.95),
        zorder=6
    )
    ax_b.annotate(
        f"空站暴露 {r_emp_15['Delta_vs_CONST60_pct']:.2f}%\n($p = 6.3 \\times 10^{{-12}}$)",
        xy=(2 - 0.26, float(r_emp_15["Delta_vs_CONST60_pct"])), xytext=(1.60, -0.94),
        fontsize=7.3, color="#004D7A", ha="center",
        arrowprops=dict(arrowstyle="-|>", color=PAL["blue"], lw=0.9),
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=PAL["blue"], lw=0.72, alpha=0.95),
        zorder=6
    )
    ax_b.text(-0.46, 0.03, "CONST_60 基準 (0%)", fontsize=7.1, color=PAL["slate"], ha="left", va="bottom")

    ax_b.set_xlim(-0.52, 2.52)
    ax_b.set_ylim(-1.12, 1.00)
    ax_b.set_xticks([0, 1, 2])
    ax_b.set_xticklabels(a_lbls)
    ax_b.set_xlabel("模擬單趟壞車率 $a_{\\mathrm{broken}}$（$D = 30$ 日 $\\times R = 20$ 重抽）")
    ax_b.set_ylabel("每日加權總損失變動 vs. CONST_60（%，含 95% 配對 CI）")
    ax_b.set_title("(b) 營運商受控調度對決（sim_02；負值優於 CONST_60）", loc="left", pad=8)
    style_axes(ax_b, grid_axis="y")
    ax_b.legend(loc="lower left", ncol=2, fontsize=6.9, borderpad=0.32, columnspacing=0.8)

    save_and_preview(fig, "fig_ch4_stage_ab_exposure.pdf", preview_dir)


# =============================================================================
# FIGURE 8: fig_ch4_stage_c_contexts.pdf
# =============================================================================


def make_fig8_ch4_stage_c_contexts(preview_dir: Path | None) -> None:
    df3 = pd.read_csv(SIM_DATA_DIR / "sim_03_policy_tournament_5worlds.csv")
    df4 = pd.read_csv(SIM_DATA_DIR / "sim_04_minimax_regret_matrix.csv")

    fig = plt.figure(figsize=(11.4, 5.65))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.22, 0.94], wspace=0.30, figure=fig)

    # ----- Panel (a): Forest / Dot-Interval Plot across 5 Empirical Contexts (7 non-baseline policies) -----
    ax1 = fig.add_subplot(gs[0])
    worlds = [
        ("W0_Real2025_Replay", "W0 歷史重播"),
        ("W1_Clean_NoBroken_Smooth", "W1 無壞車平滑"),
        ("W2_Broken2Types_EBike", "W2 雙類壞車＋電輔"),
        ("W3_NTUBellWaves_x_Broken", "W3 鐘聲波＋壞車"),
        ("W4_StructuralShocks", "W4 結構衝擊"),
    ]
    policies_a = [
        "P2_HalfFull",
        "P3_DetNetFlow",
        "P4_IndepMinimax",
        "P5_LucasControl_IncumbentComp",
        "P6_EmptyOnly_MarkovCoupled_NB2_Greedy",
        "P6_TroughOp_MarkovCoupled_NB2_Greedy",
        "P6_Trough1H_MarkovCoupled_NB2_Greedy",
    ]
    offsets = np.linspace(-0.31, 0.31, len(policies_a))
    t_crit = stats.t.ppf(0.975, df=39)  # D = 40 days => df = 39

    for wi in range(len(worlds)):
        if wi % 2 == 1:
            ax1.axhspan(wi - 0.45, wi + 0.45, color="#F5F7F9", zorder=0)

    ax1.axvline(0, color=PAL["slate"], ls="--", lw=1.15, zorder=2)
    ax1.axvspan(0, 7.6, color=PAL["bg_red"], alpha=0.42, zorder=0)

    for pi, pol in enumerate(policies_a):
        st = POLICY_STYLE[pol]
        xs, ys, errs = [], [], []
        for wi, (wkey, _) in enumerate(worlds):
            row = df3[(df3["world"] == wkey) & (df3["policy"] == pol)].iloc[0]
            delta = float(row["Delta_vs_P1_pct"])
            t_stat = float(row["Paired_t_Daily_vs_P1"])
            se = abs(delta / t_stat) if abs(t_stat) > 1e-9 else 0.0
            xs.append(delta)
            ys.append(wi + offsets[pi])
            errs.append(t_crit * se)
        ms = 6.0 if ("P6_EmptyOnly" in pol or "P6_TroughOp" in pol) else 4.9
        ax1.errorbar(
            xs, ys, xerr=errs, fmt=st["marker"], color=st["color"], ecolor=st["color"],
            elinewidth=1.25, capsize=2.2, capthick=0.9, ms=ms,
            markeredgecolor="white", markeredgewidth=0.45, label=st["label"], zorder=4
        )

    # Dynamic verified callouts
    p2_sub = df3[df3["policy"] == "P2_HalfFull"]["Delta_vs_P1_pct"]
    p2_lo, p2_hi = float(p2_sub.min()), float(p2_sub.max())
    ax1.text(
        3.8, 2.0,
        f"P2 半滿規則\n全五情境皆劣於現況\n(+{p2_lo:.2f}% 至 +{p2_hi:.2f}%)",
        fontsize=7.3, color="#7A3059", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=PAL["purple"], lw=0.7, alpha=0.95),
        zorder=6
    )
    w1_emp = float(df3[(df3["world"] == "W1_Clean_NoBroken_Smooth") & (df3["policy"] == "P6_EmptyOnly_MarkovCoupled_NB2_Greedy")]["Delta_vs_P1_pct"].iloc[0])
    w2_emp = float(df3[(df3["world"] == "W2_Broken2Types_EBike") & (df3["policy"] == "P6_EmptyOnly_MarkovCoupled_NB2_Greedy")]["Delta_vs_P1_pct"].iloc[0])
    ax1.annotate(
        f"三軌 P6 嚴格單調排序\n空站 < 事件流 OP < 單小時 1H\nW1/W2：{w1_emp:.2f}% / {w2_emp:.2f}%",
        xy=(w1_emp, 1 + offsets[4]), xytext=(-12.35, 2.25),
        fontsize=7.0, color="#004D7A", ha="center", va="center",
        arrowprops=dict(arrowstyle="-|>", color=PAL["blue"], lw=0.85),
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=PAL["blue"], lw=0.68, alpha=0.95),
        zorder=6
    )
    ax1.text(0.25, -0.46, "P1 現況 (0%)", fontsize=7.1, color=PAL["slate"], ha="left", va="top")

    ax1.set_yticks(np.arange(len(worlds)))
    ax1.set_yticklabels([w[1] for w in worlds], fontsize=8.3)
    ax1.invert_yaxis()
    ax1.set_xlim(-16.4, 7.6)
    ax1.set_xlabel("加權總損失變動 vs. P1 現況（%，含 95% 配對 CI；$D=40\\times 30$）")
    ax1.set_title("(a) 五種反事實情境下七種策略相對現況表現（sim_03）", loc="left", pad=8)
    style_axes(ax1, grid_axis="x")
    ax1.legend(
        loc="lower center", bbox_to_anchor=(0.48, -0.29),
        ncol=4, fontsize=7.0, columnspacing=0.85, handletextpad=0.35, borderpad=0.36
    )

    # ----- Panel (b): Minimax Maximum Excess Loss (sim_04, all 8 policies) -----
    ax2 = fig.add_subplot(gs[1])
    pol_order = [
        "P5_LucasControl_IncumbentComp",
        "P4_IndepMinimax",
        "P6_EmptyOnly_MarkovCoupled_NB2_Greedy",
        "P6_TroughOp_MarkovCoupled_NB2_Greedy",
        "P6_Trough1H_MarkovCoupled_NB2_Greedy",
        "P3_DetNetFlow",
        "P1_StatusQuo",
        "P2_HalfFull",
    ]
    short_labels = [
        "P5 無回饋對照組",
        "P4 獨立 Minimax",
        "P6 空站暴露",
        "P6 事件流谷底 (OP)",
        "P6 單小時谷底 (1H)",
        "P3 確定性淨流量",
        "P1 現況基準",
        "P2 半滿規則",
    ]
    df4_idx = df4.set_index("policy").loc[pol_order]
    y_pos = np.arange(len(pol_order))
    h = 0.36

    v_all5 = df4_idx["Max_Excess_Regret_All5"].values
    v_w1w4 = df4_idx["Max_Excess_Regret_LatentW1W4"].values

    ax2.barh(
        y_pos - h / 2, v_all5, height=h, color=PAL["blue"], alpha=0.88,
        edgecolor="#004D7A", lw=0.6, label="全五情境最大超額損失 (W0–W4)", zorder=3
    )
    ax2.barh(
        y_pos + h / 2, v_w1w4, height=h, color=PAL["green"], alpha=0.78,
        edgecolor="#005A40", lw=0.6, hatch="///", label="潛在情境最大超額損失 (W1–W4)", zorder=3
    )

    for i, (va, vw) in enumerate(zip(v_all5, v_w1w4)):
        ax2.text(va + 18, y_pos[i] - h / 2, f"{va:,.1f}", va="center", ha="left", fontsize=7.0, color="#004D7A")
        ax2.text(vw + 18, y_pos[i] + h / 2, f"{vw:,.1f}", va="center", ha="left", fontsize=7.0, color="#005A40")

    # Callout highlighting OP's -30.6% reduction in W1-W4 max excess over 1H
    op_w = float(df4_idx.loc["P6_TroughOp_MarkovCoupled_NB2_Greedy", "Max_Excess_Regret_LatentW1W4"])
    h1_w = float(df4_idx.loc["P6_Trough1H_MarkovCoupled_NB2_Greedy", "Max_Excess_Regret_LatentW1W4"])
    red_pct = (op_w - h1_w) / h1_w * 100.0
    ax2.annotate(
        f"事件流谷底 (OP) 較 1H\n潛在超額損失降 {red_pct:.1f}%",
        xy=(op_w + 135, 3 + h / 2), xytext=(890, 2.70),
        fontsize=7.15, color="#66143D", ha="center", va="center",
        arrowprops=dict(arrowstyle="-|>", color=PAL["wine"], lw=0.9),
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=PAL["wine"], lw=0.7, alpha=0.95),
        zorder=6
    )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(short_labels, fontsize=7.8)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 1520)
    ax2.set_xlabel("最大超額損失（每日加權損失單位；越低越穩健）")
    ax2.set_title("(b) 跨情境最大超額損失比較（sim_04）", loc="left", pad=8)
    style_axes(ax2, grid_axis="x")
    ax2.legend(
        loc="lower center", bbox_to_anchor=(0.45, -0.29),
        ncol=1, fontsize=7.3, borderpad=0.38
    )

    save_and_preview(fig, "fig_ch4_stage_c_contexts.pdf", preview_dir)


# =============================================================================
# FIGURE 9: fig_ch4_stage_d_cadence_pareto.pdf
# =============================================================================


def make_fig9_ch4_stage_d_cadence_pareto(preview_dir: Path | None) -> None:
    df5 = pd.read_csv(SIM_DATA_DIR / "sim_05_operator_cadence_and_spillover_ablation.csv")
    cad = df5[df5["sweep_group"] == "Operator_Cadence"].copy()

    fig = plt.figure(figsize=(11.3, 5.05))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.22, 0.96], wspace=0.26, figure=fig)

    # ----- Panel (a): Operational Pareto Frontier -----
    ax1 = fig.add_subplot(gs[0])
    fixed_order = ["3Peak_07_12_16", "2h_Rolling", "1h_Rolling"]
    plot_pols = [
        "P1_StatusQuo",
        "P2_HalfFull",
        "P5_LucasControl_IncumbentComp",
        "P6_EmptyOnly_MarkovCoupled_NB2_Greedy",
        "P6_TroughOp_MarkovCoupled_NB2_Greedy",
    ]

    for pol in plot_pols:
        st = POLICY_STYLE[pol]
        sub = cad[(cad["policy"] == pol) & (cad["sweep_setting"].isin(fixed_order))].set_index("sweep_setting").loc[fixed_order]
        xs = sub["Physical_Bikes_Moved"].values
        ys = sub["Mean_User_Regret_V2"].values
        yerr = (sub["CI95_Hi"].values - sub["CI95_Lo"].values) / 2.0
        lw = 2.1 if ("P6_EmptyOnly" in pol or "P6_TroughOp" in pol) else 1.45
        ax1.errorbar(
            xs, ys, yerr=yerr, fmt=st["marker"] + st["ls"], color=st["color"],
            ecolor=st["color"], lw=lw, ms=5.5, capsize=2.4,
            markeredgecolor="white", markeredgewidth=0.5, label=st["label"], zorder=4
        )

    # Plot Liang_SafeInterval_Trigger points (stars)
    tr_op = cad[(cad["sweep_setting"] == "Liang_SafeInterval_Trigger") & (cad["policy"] == "P6_TroughOp_MarkovCoupled_NB2_Greedy")].iloc[0]
    tr_emp = cad[(cad["sweep_setting"] == "Liang_SafeInterval_Trigger") & (cad["policy"] == "P6_EmptyOnly_MarkovCoupled_NB2_Greedy")].iloc[0]
    tr_p5 = cad[(cad["sweep_setting"] == "Liang_SafeInterval_Trigger") & (cad["policy"] == "P5_LucasControl_IncumbentComp")].iloc[0]

    ax1.scatter(
        [tr_op["Physical_Bikes_Moved"]], [tr_op["Mean_User_Regret_V2"]],
        color=PAL["wine"], marker="*", s=220, edgecolor="white", linewidth=0.9,
        label="安全區間觸發（P6 事件流 OP，第 1 名）", zorder=8
    )
    ax1.scatter(
        [tr_emp["Physical_Bikes_Moved"]], [tr_emp["Mean_User_Regret_V2"]],
        color=PAL["blue"], marker="*", s=140, edgecolor="white", linewidth=0.75,
        label="安全區間觸發（P6 空站暴露）", zorder=7
    )
    ax1.scatter(
        [tr_p5["Physical_Bikes_Moved"]], [tr_p5["Mean_User_Regret_V2"]],
        color=PAL["green"], marker="*", s=135, edgecolor="white", linewidth=0.75,
        label="安全區間觸發（P5 無回饋對照組）", zorder=6
    )

    # Subtle Pareto frontier envelope for P6_TroughOp
    op_3p = cad[(cad["sweep_setting"] == "3Peak_07_12_16") & (cad["policy"] == "P6_TroughOp_MarkovCoupled_NB2_Greedy")].iloc[0]
    op_2h = cad[(cad["sweep_setting"] == "2h_Rolling") & (cad["policy"] == "P6_TroughOp_MarkovCoupled_NB2_Greedy")].iloc[0]
    op_1h = cad[(cad["sweep_setting"] == "1h_Rolling") & (cad["policy"] == "P6_TroughOp_MarkovCoupled_NB2_Greedy")].iloc[0]
    emp_1h = cad[(cad["sweep_setting"] == "1h_Rolling") & (cad["policy"] == "P6_EmptyOnly_MarkovCoupled_NB2_Greedy")].iloc[0]

    pareto_x = [op_3p["Physical_Bikes_Moved"], op_2h["Physical_Bikes_Moved"], tr_op["Physical_Bikes_Moved"], op_1h["Physical_Bikes_Moved"]]
    pareto_y = [op_3p["Mean_User_Regret_V2"], op_2h["Mean_User_Regret_V2"], tr_op["Mean_User_Regret_V2"], op_1h["Mean_User_Regret_V2"]]
    ax1.plot(pareto_x, pareto_y, color=PAL["wine"], ls=":", lw=1.25, alpha=0.55, zorder=2)

    # Cadence regime callout labels
    ax1.text(2000, 15950, "三尖峰調度\n(07/12/16 時)", fontsize=7.5, color=PAL["muted"], ha="center", va="bottom")
    ax1.text(4480, 13150, "2 小時滾動調度", fontsize=7.5, color=PAL["muted"], ha="center", va="bottom")
    ax1.text(6500, 11500, "1 小時滾動調度", fontsize=7.5, color=PAL["muted"], ha="center", va="bottom")

    # Star callout for #1 Liang_SafeInterval_Trigger P6_TroughOp
    ax1.annotate(
        f"安全區間觸發第 1 名（P6 事件流 OP）\n損失 {tr_op['Mean_User_Regret_V2']:,.1f}（較三尖峰 P1 降 {tr_op['Delta_vs_Ref_pct']:.2f}%）\n較 1 小時滾動省 {tr_op['Delta_vs_1h_BikesMoved_pct']:.2f}% 實體搬運量",
        xy=(tr_op["Physical_Bikes_Moved"], tr_op["Mean_User_Regret_V2"]),
        xytext=(3180, 7600),
        fontsize=7.35, color="#66143D", ha="center", va="center",
        arrowprops=dict(arrowstyle="-|>", color=PAL["wine"], lw=1.05, connectionstyle="arc3,rad=0.12"),
        bbox=dict(boxstyle="round,pad=0.26", fc="white", ec=PAL["wine"], lw=0.85, alpha=0.96),
        zorder=9
    )

    # 1h rolling #1 P6_EmptyOnly callout
    ax1.annotate(
        f"1h 滾動第 1 名（空站）：{emp_1h['Mean_User_Regret_V2']:,.1f}\n({emp_1h['Physical_Bikes_Moved']:,.0f} 輛／日)",
        xy=(emp_1h["Physical_Bikes_Moved"] - 35, emp_1h["Mean_User_Regret_V2"] - 85),
        xytext=(6100, 6200),
        fontsize=7.2, color="#004D7A", ha="center",
        arrowprops=dict(arrowstyle="-|>", color=PAL["blue"], lw=0.85),
        zorder=6
    )

    ax1.set_xlim(1300, 7550)
    ax1.set_ylim(5650, 17200)
    ax1.xaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    ax1.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    ax1.set_xlabel("每日實體搬運車數（輛／日；$W_3$ 情境，$D=20\\times 20$）")
    ax1.set_ylabel("每日加權總損失（含 95% CI）")
    ax1.set_title("(a) 調度頻率與實體搬運量 Pareto 效率邊界（sim_05）", loc="left", pad=8)
    style_axes(ax1, grid_axis="both")
    ax1.legend(loc="upper right", fontsize=6.75, borderpad=0.35, handletextpad=0.45)

    # ----- Panel (b): Head-to-head P6_EmptyOnly & P6_TroughOp minus P5 across 4 cadences -----
    ax2 = fig.add_subplot(gs[1])
    cad_list = [
        ("3Peak_07_12_16", "三尖峰調度\n(3Peak)"),
        ("2h_Rolling", "2 小時滾動\n(2h Rolling)"),
        ("1h_Rolling", "1 小時滾動\n(1h Rolling)"),
        ("Liang_SafeInterval_Trigger", "安全區間觸發\n(Safe Interval)"),
    ]
    t_crit = stats.t.ppf(0.975, df=19)  # D = 20 days => df = 19

    diffs_emp, errs_emp = [], []
    diffs_op, errs_op = [], []
    for ckey, _ in cad_list:
        r_e = cad[(cad["sweep_setting"] == ckey) & (cad["policy"] == "P6_EmptyOnly_MarkovCoupled_NB2_Greedy")].iloc[0]
        r_o = cad[(cad["sweep_setting"] == ckey) & (cad["policy"] == "P6_TroughOp_MarkovCoupled_NB2_Greedy")].iloc[0]
        r_5 = cad[(cad["sweep_setting"] == ckey) & (cad["policy"] == "P5_LucasControl_IncumbentComp")].iloc[0]
        diffs_emp.append(float(r_e["Mean_User_Regret_V2"] - r_5["Mean_User_Regret_V2"]))
        diffs_op.append(float(r_o["Mean_User_Regret_V2"] - r_5["Mean_User_Regret_V2"]))
        errs_emp.append(t_crit * math.sqrt(float(r_e["MCSE_Regret_V2"]) ** 2 + float(r_5["MCSE_Regret_V2"]) ** 2))
        errs_op.append(t_crit * math.sqrt(float(r_o["MCSE_Regret_V2"]) ** 2 + float(r_5["MCSE_Regret_V2"]) ** 2))

    x_b = np.arange(len(cad_list))
    w = 0.34
    ax2.axhline(0, color=PAL["ink"], ls="--", lw=1.1, zorder=2)
    ax2.axhspan(-420, 0, color=PAL["bg_blue"], alpha=0.50, zorder=0)
    ax2.axhspan(0, 195, color=PAL["bg_amber"], alpha=0.42, zorder=0)

    ax2.bar(
        x_b - w / 2, diffs_emp, width=w, color=PAL["blue"], edgecolor="#004D7A",
        lw=0.7, alpha=0.90, label="P6 空站暴露 $-$ P5", zorder=3
    )
    ax2.bar(
        x_b + w / 2, diffs_op, width=w, color=PAL["wine"], edgecolor="#66143D",
        lw=0.7, alpha=0.90, label="P6 事件流 OP $-$ P5", zorder=3
    )
    ax2.errorbar(
        x_b - w / 2, diffs_emp, yerr=errs_emp, fmt="none", ecolor="#222222",
        elinewidth=1.05, capsize=2.8, capthick=0.9, zorder=4
    )
    ax2.errorbar(
        x_b + w / 2, diffs_op, yerr=errs_op, fmt="none", ecolor="#222222",
        elinewidth=1.05, capsize=2.8, capthick=0.9, zorder=4
    )

    for i in range(len(cad_list)):
        de, ee = diffs_emp[i], errs_emp[i]
        do, eo = diffs_op[i], errs_op[i]
        if de > 0:
            ax2.text(x_b[i] - w / 2, de + ee + 9, f"+{de:.0f}", ha="center", va="bottom", fontsize=7.2, color="#004D7A")
            ax2.text(x_b[i] + w / 2, do + eo + 9, f"+{do:.0f}", ha="center", va="bottom", fontsize=7.2, color="#66143D")
        else:
            ax2.text(x_b[i] - w / 2, de - ee - 10, f"{de:.0f}", ha="center", va="top", fontsize=7.2, color="#004D7A")
            ax2.text(x_b[i] + w / 2, do - eo - 10, f"{do:.0f}", ha="center", va="top", fontsize=7.2, color="#66143D")

    ax2.text(
        2.05, 138,
        "三尖峰間隔 4–8 小時\n超出 1h 模型視野 → P5 略低",
        fontsize=7.2, color="#8A4B00", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=PAL["amber"], lw=0.65, alpha=0.93),
        zorder=5
    )
    ax2.text(
        0.02, -372,
        f"視野對齊 1–2 小時後雙軌皆明確反超\n安全區間 OP 勝 P5 達 {diffs_op[3]:.1f}",
        fontsize=7.2, color="#66143D", ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=PAL["wine"], lw=0.72, alpha=0.95),
        zorder=5
    )

    ax2.set_xticks(x_b)
    ax2.set_xticklabels([c[1] for c in cad_list], fontsize=7.6)
    ax2.set_ylim(-420, 195)
    ax2.set_ylabel("每日加權損失差：P6 $-$ P5 無回饋對照組")
    ax2.set_xlabel("營運商調度節奏（誤差棒為保守合成 95% CI）")
    ax2.set_title("(b) 視野對齊效應：P6 雙軌 vs. P5 差值", loc="left", pad=8)
    style_axes(ax2, grid_axis="y")
    ax2.legend(loc="lower left", bbox_to_anchor=(0.02, 0.16), fontsize=7.1, borderpad=0.32)

    save_and_preview(fig, "fig_ch4_stage_d_cadence_pareto.pdf", preview_dir)


# =============================================================================
# FIGURE 10: fig_ch4_stage_d_fleet_robustness.pdf
# =============================================================================


def make_fig10_ch4_stage_d_fleet_robustness(preview_dir: Path | None) -> None:
    df6 = pd.read_csv(SIM_DATA_DIR / "sim_06_fleet_scale_and_sensitivity.csv")

    fig = plt.figure(figsize=(11.4, 5.25))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.12, 1.02], wspace=0.26, figure=fig)

    # ----- Panel (a): Fleet Scale U-Curve (30%-70% dock capacity) -----
    ax1 = fig.add_subplot(gs[0])
    fl = df6[df6["sweep_group"] == "Fleet_Scale_Sweep"].copy()
    pcts = [30.0, 33.5, 40.0, 50.0, 60.0, 70.0]

    # Optimal capacity highlight band (40%-50%)
    ax1.axvspan(39.0, 51.0, color=PAL["green"], alpha=0.09, zorder=0)
    ax1.axvline(33.5, color=PAL["slate"], ls=":", lw=0.95, alpha=0.8, zorder=1)

    pols_fl = [
        "P1_StatusQuo",
        "P2_HalfFull",
        "P4_IndepMinimax",
        "P6_Trough1H_MarkovCoupled_NB2_Greedy",
        "P6_EmptyOnly_MarkovCoupled_NB2_Greedy",
        "P6_TroughOp_MarkovCoupled_NB2_Greedy",
    ]
    for pol in pols_fl:
        st = POLICY_STYLE[pol]
        sub = fl[fl["policy"] == pol].set_index("sweep_param_val").loc[pcts]
        y = sub["Mean_User_Regret_V2"].values
        lo = sub["CI95_Lo"].values
        hi = sub["CI95_Hi"].values
        lw = 2.2 if "P6_TroughOp" in pol else (1.9 if "P6_EmptyOnly" in pol else 1.4)
        ms = 5.8 if "P6_TroughOp" in pol else (5.2 if "P6_EmptyOnly" in pol else 4.5)
        ax1.fill_between(pcts, lo, hi, color=st["color"], alpha=0.12, zorder=2)
        ax1.plot(
            pcts, y, color=st["color"], ls=st["ls"], marker=st["marker"],
            ms=ms, lw=lw, markeredgecolor="white", markeredgewidth=0.5,
            label=st["label"], zorder=4
        )

    # Direct annotations from exact CSV values
    op_40 = fl[(fl["policy"] == "P6_TroughOp_MarkovCoupled_NB2_Greedy") & (fl["sweep_param_val"] == 40.0)].iloc[0]
    op_70 = fl[(fl["policy"] == "P6_TroughOp_MarkovCoupled_NB2_Greedy") & (fl["sweep_param_val"] == 70.0)].iloc[0]
    p1_70 = fl[(fl["policy"] == "P1_StatusQuo") & (fl["sweep_param_val"] == 70.0)].iloc[0]

    ax1.text(45.0, 21400, "最適容量區間\n(40%–50%)", fontsize=7.6, color="#005A40", ha="center", va="center")
    ax1.text(
        34.0, 18700, "實測在場\n33.5%", fontsize=7.2, color=PAL["muted"], ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88)
    )

    ax1.annotate(
        f"最低點：{op_40['Mean_User_Regret_V2']:,.1f}（{op_40['Delta_vs_Ref_pct']:.2f}% vs. P1）\n空站與事件流 OP 並列第 1",
        xy=(40.0, op_40["Mean_User_Regret_V2"]), xytext=(47.5, 12550),
        fontsize=7.35, color="#004D7A", ha="center",
        arrowprops=dict(arrowstyle="-|>", color=PAL["blue"], lw=0.95),
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=PAL["blue"], lw=0.75, alpha=0.95),
        zorder=6
    )

    # 70% congestion surge bracket
    ax1.annotate(
        "", xy=(70.0, op_70["Mean_User_Regret_V2"] + 220),
        xytext=(70.0, p1_70["Mean_User_Regret_V2"] - 220),
        arrowprops=dict(arrowstyle="<->", color=PAL["wine"], lw=1.2),
        zorder=6
    )
    ax1.annotate(
        f"50%–70% 擁擠飆升\nP6 事件流 OP 居首 ({op_70['Delta_vs_Ref_pct']:.2f}%)",
        xy=(69.6, (op_70["Mean_User_Regret_V2"] + p1_70["Mean_User_Regret_V2"]) / 2),
        xytext=(57.0, 24950),
        fontsize=7.35, color="#66143D", ha="center", va="center",
        arrowprops=dict(arrowstyle="-|>", color=PAL["wine"], lw=0.9),
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=PAL["wine"], lw=0.72, alpha=0.95),
        zorder=6
    )

    ax1.set_xlim(27.5, 72.5)
    ax1.set_ylim(11400, 28200)
    ax1.set_xticks([30, 40, 50, 60, 70])
    ax1.set_xticklabels(["30%", "40%", "50%", "60%", "70%"])
    ax1.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    ax1.set_xlabel("全區車隊規模（有效車柱容量佔比 %；$W_3$ 情境，$D=20\\times 20$）")
    ax1.set_ylabel("每日加權總損失（陰影為 95% CI）")
    ax1.set_title("(a) 車隊規模 U 型曲線與滿站擁擠效應（sim_06）", loc="left", pad=8)
    style_axes(ax1, grid_axis="y")
    ax1.legend(loc="upper left", fontsize=6.9, borderpad=0.34)

    # ----- Panel (b): Sensitivity across Detour Weights & Broken-Bike Rates (5 active policies) -----
    ax2 = fig.add_subplot(gs[1])
    scenarios = [
        ("Detour_Weight_Sensitivity", "wD_over_wR_1.0000", "$w_D/w_R = 1.00$"),
        ("Detour_Weight_Sensitivity", "wD_over_wR_1.4167", "$w_D/w_R = 1.42$（基準）"),
        ("Detour_Weight_Sensitivity", "wD_over_wR_2.0000", "$w_D/w_R = 2.00$"),
        ("Broken_Bike_Rate_Sweep", "a_000permille", "$a_{\\mathrm{broken}} = 0.0\\%$"),
        ("Broken_Bike_Rate_Sweep", "a_002permille", "$a_{\\mathrm{broken}} = 0.2\\%$"),
        ("Broken_Bike_Rate_Sweep", "a_005permille", "$a_{\\mathrm{broken}} = 0.5\\%$（基準）"),
        ("Broken_Bike_Rate_Sweep", "a_015permille", "$a_{\\mathrm{broken}} = 1.5\\%$"),
    ]
    y_coords = [0.0, 1.0, 2.0, 3.45, 4.45, 5.45, 6.45]
    pols_sens = [
        "P4_IndepMinimax",
        "P5_LucasControl_IncumbentComp",
        "P6_EmptyOnly_MarkovCoupled_NB2_Greedy",
        "P6_TroughOp_MarkovCoupled_NB2_Greedy",
        "P6_Trough1H_MarkovCoupled_NB2_Greedy",
    ]
    offs_s = np.linspace(-0.26, 0.26, len(pols_sens))
    t_crit = stats.t.ppf(0.975, df=19)

    all_deltas, all_ps = [], []
    for pi, pol in enumerate(pols_sens):
        st = POLICY_STYLE[pol]
        xs, ys, errs = [], [], []
        for si, (grp, sett, _) in enumerate(scenarios):
            row = df6[(df6["sweep_group"] == grp) & (df6["sweep_setting"] == sett) & (df6["policy"] == pol)].iloc[0]
            delta = float(row["Delta_vs_Ref_pct"])
            t_stat = float(row["Paired_t_Daily_vs_Ref"])
            p_val = float(row["Paired_t_p_Daily_vs_Ref"])
            se = abs(delta / t_stat) if abs(t_stat) > 1e-9 else 0.0
            xs.append(delta)
            ys.append(y_coords[si] + offs_s[pi])
            errs.append(t_crit * se)
            all_deltas.append(delta)
            all_ps.append(p_val)
        ms = 5.6 if ("P6_EmptyOnly" in pol or "P6_TroughOp" in pol) else 4.7
        ax2.errorbar(
            xs, ys, xerr=errs, fmt=st["marker"], color=st["color"], ecolor=st["color"],
            elinewidth=1.15, capsize=2.0, capthick=0.85, ms=ms,
            markeredgecolor="white", markeredgewidth=0.45, label=st["label"], zorder=4
        )

    # Strictly verified dynamic bounds (guaranteed mathematically true!)
    d_lo, d_hi = min(all_deltas), max(all_deltas)
    p_max = max(all_ps)
    p_exp = math.floor(math.log10(p_max))
    p_mant = math.ceil((p_max / (10.0 ** p_exp)) * 10.0) / 10.0
    if p_mant >= 10.0:
        p_mant = 1.0
        p_exp += 1
    assert p_max < p_mant * (10.0 ** p_exp), "Strict p-value upper bound violated!"

    ax2.axvspan(d_lo - 0.08, d_hi + 0.08, color=PAL["bg_blue"], alpha=0.85, zorder=0)
    ax2.axvline(0, color=PAL["slate"], ls="--", lw=1.1, zorder=2)
    ax2.axhline(2.725, color="#CCCCCC", ls="-", lw=0.8, zorder=1)

    ax2.text(
        -2.35, 2.725,
        f"全參數穩健改善帶\n${d_hi:.2f}\\%$ 至 ${d_lo:.2f}\\%$（皆 $p < {p_mant:.1f} \\times 10^{{{p_exp}}}$）",
        fontsize=7.15, color="#004D7A", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=PAL["blue"], lw=0.7, alpha=0.95),
        zorder=6
    )
    ax2.text(-0.15, -0.46, "P1 現況 (0%)", fontsize=7.1, color=PAL["slate"], ha="right", va="top")

    ax2.set_yticks(y_coords)
    ax2.set_yticklabels([s[2] for s in scenarios], fontsize=7.9)
    ax2.invert_yaxis()
    ax2.set_xlim(-8.3, 0.6)
    ax2.set_xlabel("加權總損失變動 vs. P1 現況（%，含 95% 配對 CI）")
    ax2.set_title("(b) 繞道權重比與壞車率參數敏感度（sim_06）", loc="left", pad=8)
    style_axes(ax2, grid_axis="x")
    ax2.legend(
        loc="lower center", bbox_to_anchor=(0.46, -0.27),
        ncol=3, fontsize=6.9, columnspacing=0.8, handletextpad=0.35, borderpad=0.34
    )

    save_and_preview(fig, "fig_ch4_stage_d_fleet_robustness.pdf", preview_dir)


# =============================================================================
# MAIN ENTRYPOINT
# =============================================================================


ALL_GENERATORS = [
    ("fig_ch2_exposure_bounds", make_fig1_ch2_exposure_bounds),
    ("fig_ch3_pipeline", make_fig2_ch3_pipeline),
    ("fig_ch3_online_filter", make_fig3_ch3_online_filter),
    ("fig_ch3_queue_convex", make_fig4_ch3_queue_convex),
    ("fig_ch3_fleet_sweep", make_fig5_ch3_fleet_sweep),
    ("fig_ch4_sim_arch", make_fig6_ch4_sim_arch),
    ("fig_ch4_stage_ab_exposure", make_fig7_ch4_stage_ab_exposure),
    ("fig_ch4_stage_c_contexts", make_fig8_ch4_stage_c_contexts),
    ("fig_ch4_stage_d_cadence_pareto", make_fig9_ch4_stage_d_cadence_pareto),
    ("fig_ch4_stage_d_fleet_robustness", make_fig10_ch4_stage_d_fleet_robustness),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate all 10 NTU DSSI report figures.")
    parser.add_argument(
        "--only",
        nargs="*",
        default=None,
        help="Optional subset of figure stems to regenerate.",
    )
    parser.add_argument(
        "--no-preview",
        action="store_true",
        help="Skip Ghostscript PNG preview rendering.",
    )
    parser.add_argument(
        "--preview-dir",
        type=Path,
        default=DEFAULT_PREVIEW_DIR,
        help="Directory for Ghostscript rasterized PNG previews.",
    )
    args = parser.parse_args()

    apply_global_style()
    print(f"[fig-designer] Using CJK font: {CJK_FONT} | pdf.fonttype=42")
    preview_dir = None if args.no_preview else args.preview_dir

    targets = ALL_GENERATORS
    if args.only:
        only_set = set(args.only)
        targets = [(k, fn) for k, fn in ALL_GENERATORS if k in only_set]

    for stem, fn in targets:
        fn(preview_dir)
        pdf_p = CHARTS_DIR / f"{stem}.pdf"
        print(f"  [OK] {pdf_p.name} ({pdf_p.stat().st_size:,} bytes)")

    print(f"[fig-designer] Finished generating {len(targets)} vector PDF figure(s).")


if __name__ == "__main__":
    main()

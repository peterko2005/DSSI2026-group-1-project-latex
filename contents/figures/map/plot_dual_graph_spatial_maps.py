#!/usr/bin/env python3
"""
Publication-Grade Spatial Visualization of M16_CHAMPION_DualGraph_QMLE:
  1. map8_spatial_kernel_heatmap.png / .pdf
     - Continuous Gaussian Kernel Traffic-Height Heatmap (every station as a radial
       kernel center radiating smooth continuous demand intensity across NTU)
     - Concentric distance-decay circles for Sports Center Venue Kernel (kern_venue_300/600)
       and Geographic Graph Laplacian L_geo (sigma = 320m)
     - Inset exact mathematical decay curves W_geo(d) & K_venue(d)

  2. map9_dual_graph_Lgeo_vs_Lfunc.png / .pdf
     - Side-by-side comparison of Dual Graph Laplacians on the exact NTU basemap:
       Panel (A): L_geo Geographic Diffusion Graph (radial crowd/weather spillover, zero hard fence)
       Panel (B): L_func Functional Polarity Graph (cross-distance same-polarity sharing,
                  resolving A-rent / B-return polarity dilution even 174m apart!)

Uses the EXACT same Mercator pixel projection (ZOOM=17, TILE=256, LON_PAD=0.004, LAT_PAD=0.0015)
and 2600 x 1772 px basemaps as map_field_topology_capacity.png.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
from PIL import Image

MAP_DIR = Path(__file__).resolve().parent
CONTENTS_DIR = MAP_DIR.parent.parent
TEST_DIR = CONTENTS_DIR / "code" / "nb_demand_regression" / "test"
sys.path.insert(0, str(TEST_DIR))
import benchmark_engine as be


def setup_cjk_font() -> str:
    candidates = [
        "PingFang TC", "PingFang HK", "Heiti TC", "STHeiti",
        "Noto Sans TC", "Noto Sans CJK TC", "Microsoft JhengHei", "Arial Unicode MS",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    chosen = next((n for n in candidates if n in available), "DejaVu Sans")
    plt.rcParams.update({
        "font.family": chosen,
        "axes.unicode_minus": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    return chosen


def load_projection_and_data():
    """Reproduce exact pixel-aligned Mercator framing of map_field_topology_capacity.png."""
    TILE = 256
    LON_PAD, LAT_PAD = 0.004, 0.0015
    ZOOM = 17

    stn = pd.read_csv(TEST_DIR / "derived_data" / "station_continuous_features.csv", dtype={"station_id": str})
    stn["name"] = stn["station_name_short"].astype(str).str.removeprefix("YouBike2.0_")

    panel = pd.read_parquet(
        TEST_DIR / "derived_data" / "panel_minute_floored_2024_2025.parquet",
        columns=["station_id", "date", "y_rent", "y_ret"],
    )
    n_days = panel["date"].nunique()
    vol = panel.groupby("station_id").agg(tot_rent=("y_rent", "sum"), tot_ret=("y_ret", "sum")).reset_index()
    vol["daily_rent"] = vol["tot_rent"] / n_days
    vol["daily_ret"] = vol["tot_ret"] / n_days
    vol["daily_flow"] = (vol["tot_rent"] + vol["tot_ret"]) / n_days
    stn = stn.merge(vol, on="station_id", how="left").fillna({"daily_rent": 0.0, "daily_ret": 0.0, "daily_flow": 0.0})

    lon_min, lat_min = stn["PositionLon"].min() - LON_PAD, stn["PositionLat"].min() - LAT_PAD
    lon_max, lat_max = stn["PositionLon"].max() + LON_PAD, stn["PositionLat"].max() + LAT_PAD

    def lon_to_x(lon):
        return (np.asarray(lon, dtype=float) + 180.0) / 360.0 * (2 ** ZOOM) * TILE

    def lat_to_y(lat):
        r = np.radians(np.asarray(lat, dtype=float))
        return (1.0 - np.log(np.tan(r) + 1.0 / np.cos(r)) / np.pi) / 2.0 * (2 ** ZOOM) * TILE

    X0, Y0 = float(lon_to_x(lon_min)), float(lat_to_y(lat_max))
    MAP_W = int(round(float(lon_to_x(lon_max)) - X0))
    MAP_H = int(round(float(lat_to_y(lat_min)) - Y0))

    def to_px(lon, lat):
        return lon_to_x(lon) - X0, lat_to_y(lat) - Y0

    def px_to_lonlat(px, py):
        x = np.asarray(px, dtype=float) + X0
        y = np.asarray(py, dtype=float) + Y0
        n = (2 ** ZOOM) * TILE
        lon = x / n * 360.0 - 180.0
        lat = np.degrees(np.arctan(np.sinh(np.pi * (1.0 - 2.0 * y / n))))
        return lon, lat

    # Meters per pixel at NTU mean latitude (~25.018N)
    lat_mid = float(stn["PositionLat"].mean())
    m_per_px = 156543.03392 * math.cos(math.radians(lat_mid)) / (2 ** ZOOM)

    px, py = to_px(stn["PositionLon"].to_numpy(), stn["PositionLat"].to_numpy())
    stn["px"] = px
    stn["py"] = py

    # Load NTU campus polygon in pixel coordinates
    gj = json.loads((MAP_DIR / "ntu_campus_boundary.geojson").read_text(encoding="utf-8"))
    if "features" in gj:
        coords = gj["features"][0]["geometry"]["coordinates"][0]
    elif "geometry" in gj:
        coords = gj["geometry"]["coordinates"][0]
    else:
        coords = gj["coordinates"][0]
    poly_lon = np.array([c[0] for c in coords])
    poly_lat = np.array([c[1] for c in coords])
    poly_px, poly_py = to_px(poly_lon, poly_lat)

    return stn, (MAP_W, MAP_H, m_per_px, to_px, px_to_lonlat, poly_px, poly_py)


def make_transparent_thermal_cmap() -> mcolors.LinearSegmentedColormap:
    """Smooth continuous heatmap colormap: transparent -> butter -> amber -> vermilion -> crimson."""
    stops = [
        (0.00, (1.00, 0.99, 0.88, 0.00)),
        (0.08, (1.00, 0.96, 0.72, 0.22)),
        (0.22, (1.00, 0.86, 0.42, 0.44)),
        (0.45, (0.99, 0.60, 0.18, 0.62)),
        (0.70, (0.90, 0.26, 0.12, 0.74)),
        (0.90, (0.68, 0.05, 0.15, 0.82)),
        (1.00, (0.45, 0.00, 0.18, 0.88)),
    ]
    return mcolors.LinearSegmentedColormap.from_list("ntu_thermal", stops, N=256)


def make_opaque_thermal_cmap() -> mcolors.LinearSegmentedColormap:
    """Opaque version for crisp colorbar legend."""
    stops = [
        (0.00, "#fffde6"),
        (0.15, "#fee999"),
        (0.35, "#fec049"),
        (0.58, "#f56b20"),
        (0.80, "#ce221c"),
        (1.00, "#75002c"),
    ]
    return mcolors.LinearSegmentedColormap.from_list("ntu_thermal_opaque", stops, N=256)


def render_map8_spatial_kernel_heatmap(stn: pd.DataFrame, meta) -> None:
    MAP_W, MAP_H, m_per_px, to_px, px_to_lonlat, poly_px, poly_py = meta
    base_raw = Image.open(MAP_DIR / "basemap_osm_clean_raw.png").convert("RGBA")
    assert base_raw.size == (MAP_W, MAP_H), f"Basemap mismatch: {base_raw.size} vs {(MAP_W, MAP_H)}"

    # Compute continuous 2D Gaussian-kernel flow-height field across the full canvas
    # Grid resolution: 520 x 355 (~5 px per cell = ~5.4 meters, silky smooth)
    gx = np.linspace(0, MAP_W, 520)
    gy = np.linspace(0, MAP_H, 355)
    GX, GY = np.meshgrid(gx, gy)
    GLON, GLAT = px_to_lonlat(GX, GY)

    # Vectorized flat-earth accurate meter distance (exact to <0.05% over 3km)
    lat_ref = float(stn["PositionLat"].mean())
    m_per_deg_lat = 111132.95
    m_per_deg_lon = 111320.0 * math.cos(math.radians(lat_ref))

    sigma_heat_m = 165.0  # Smooth station-centered Gaussian kernel revealing hub ridges & spillovers
    H_field = np.zeros_like(GX, dtype=np.float64)
    for row in stn.itertuples(index=False):
        if row.daily_flow <= 0:
            continue
        dx_m = (GLON - row.PositionLon) * m_per_deg_lon
        dy_m = (GLAT - row.PositionLat) * m_per_deg_lat
        d2 = dx_m * dx_m + dy_m * dy_m
        H_field += row.daily_flow * np.exp(-0.5 * d2 / (sigma_heat_m ** 2))

    vmax = float(np.percentile(H_field[H_field > 10], 99.6))
    vmax_round = math.ceil(vmax / 500.0) * 500.0

    DPI = 220
    fig = plt.figure(figsize=(MAP_W / DPI, MAP_H / DPI), dpi=DPI)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.imshow(base_raw, zorder=0)
    ax.set_xlim(0, MAP_W)
    ax.set_ylim(MAP_H, 0)
    ax.set_axis_off()

    # Subtle NTU campus boundary outline (dashed golden-brown, zero solid tint blocking heatmap)
    ax.plot(poly_px, poly_py, color="#8c6d1f", lw=1.6, ls="--", alpha=0.72, zorder=2.5)

    # Smooth continuous thermal heatmap
    cmap_trans = make_transparent_thermal_cmap()
    ax.imshow(
        H_field,
        extent=(0, MAP_W, MAP_H, 0),
        origin="upper",
        cmap=cmap_trans,
        vmin=0.0,
        vmax=vmax_round,
        interpolation="bicubic",
        zorder=2.0,
    )

    # Crisp topographic elevation isolines on the flow-height field
    levels = [600, 1400, 2400, 3600, 4800]
    levels = [lv for lv in levels if lv < vmax_round * 0.96]
    cs = ax.contour(
        GX, GY, H_field, levels=levels,
        colors="#6e160d", linewidths=0.75, alpha=0.45, zorder=2.8
    )
    ax.clabel(cs, fmt=lambda v: f"{int(v):,}", fontsize=6.5, inline=True, inline_spacing=3)

    # --- Concentric Distance-Decay Circles A: NTU Sports Center (kern_venue_300/600) ---
    sc_lat, sc_lon = be.LANDMARKS["sports_center"]
    sc_px, sc_py = to_px(sc_lon, sc_lat)
    teal = "#00695c"
    for r_m, ls, lw, lbl in [
        (150, "-", 1.35, "150m  (K=0.61)"),
        (300, "--", 1.55, "300m  (K=0.37, 核心特徵尺度)"),
        (600, ":", 1.35, "600m  (K=0.14)"),
    ]:
        r_px = r_m / m_per_px
        ax.add_patch(Circle((sc_px, sc_py), r_px, facecolor="none", edgecolor=teal, lw=lw, ls=ls, alpha=0.92, zorder=5.0))
        # Label along upper-left 140-deg ray where map is clean gray
        ang = math.radians(-135)
        tx = sc_px + r_px * math.cos(ang)
        ty = sc_py + r_px * math.sin(ang)
        ax.text(
            tx, ty, lbl, fontsize=6.8, fontweight="bold", color=teal,
            ha="right", va="bottom", zorder=6.5,
            path_effects=[pe.withStroke(linewidth=2.6, foreground="white", alpha=0.92)],
        )
    ax.scatter([sc_px], [sc_py], s=85, marker="*", color=teal, edgecolor="white", lw=0.9, zorder=7.2)
    ax.annotate(
        "臺大綜合體育館\n地標場館核 K_venue(d)=exp(-d/300m)\n活動日借車核心暴增 +79.0%",
        xy=(sc_px, sc_py), xytext=(sc_px - 360, sc_py - 285),
        fontsize=7.3, fontweight="bold", color="#004d40",
        bbox=dict(boxstyle="round,pad=0.38", fc=(1, 1, 1, 0.93), ec=teal, lw=1.2),
        arrowprops=dict(arrowstyle="->", color=teal, lw=1.3, connectionstyle="arc3,rad=0.14"),
        zorder=8.0,
    )

    # --- Concentric Distance-Decay Circles B: Representative Station L_geo (sigma = 320m) ---
    # Pick MRT Tech Bldg (upper-right) so rings NEVER collide with Sports Center rings!
    tech = stn[stn["name"].str.startswith("捷運科技大樓站")].iloc[0]
    navy = "#1a3c87"
    for r_m, ls, lw, lbl, ang_deg in [
        (160, "-", 1.30, "0.5σ = 160m (W=0.88)", 35),
        (320, "--", 1.55, "1.0σ = 320m (W=0.61)", 50),
        (640, ":", 1.30, "2.0σ = 640m (W=0.14)", 66),
    ]:
        r_px = r_m / m_per_px
        ax.add_patch(Circle((tech["px"], tech["py"]), r_px, facecolor="none", edgecolor=navy, lw=lw, ls=ls, alpha=0.88, zorder=5.0))
        ang = math.radians(ang_deg)
        tx = tech["px"] + r_px * math.cos(ang)
        ty = tech["py"] + r_px * math.sin(ang)
        ax.text(
            tx, ty, lbl, fontsize=6.6, fontweight="bold", color=navy,
            ha="left", va="center", zorder=6.5,
            path_effects=[pe.withStroke(linewidth=2.5, foreground="white", alpha=0.92)],
        )
    ax.annotate(
        "單站地理平滑核（以捷運科技大樓站為例）\nW_geo(d) = exp(-½(d/320m)²)\n每座站皆為高斯中心，平滑共享降雨／政策／人潮",
        xy=(tech["px"], tech["py"]), xytext=(1970, 128),
        fontsize=7.0, fontweight="bold", color="#102960",
        bbox=dict(boxstyle="round,pad=0.38", fc=(1, 1, 1, 0.94), ec=navy, lw=1.2),
        arrowprops=dict(arrowstyle="->", color=navy, lw=1.3, connectionstyle="arc3,rad=0.14"),
        zorder=8.0,
    )

    # --- Plot all 123 real YouBike stations ---
    sizes = 10.0 + 38.0 * np.sqrt(stn["daily_flow"].to_numpy() / max(stn["daily_flow"].max(), 1.0))
    ax.scatter(
        stn["px"], stn["py"], s=sizes,
        facecolor="white", edgecolor="#3a1212", linewidth=0.95, alpha=0.92, zorder=6.0,
    )
    ax.scatter(
        stn["px"], stn["py"], s=sizes * 0.34,
        facecolor="#b71c1c", edgecolor="none", alpha=0.95, zorder=6.2,
    )

    # Clean labels for key demand peaks (dynamically formatted from panel daily_flow)
    hub_labels = [
        ("捷運公館站(2號出口)", "捷運公館站 ({flow:,} 輛/日)", (-235, 72)),
        ("臺大第一活動中心西南側", "第一活動中心 ({flow:,}/日)", (75, -42)),
        ("臺大小福樓東側", "小福樓 ({flow:,}/日)", (-135, -48)),
        ("臺大社科院西側", "社科院 ({flow:,}/日)", (65, -24)),
        ("臺大男一舍前", "男一舍／長興宿舍群", (58, 42)),
        ("臺灣科技大學後門", "臺科大後門 ({flow:,}/日)", (-255, -70)),
    ]
    for st_name, fmt, (dx, dy) in hub_labels:
        m = stn[stn["name"] == st_name]
        if len(m) == 0:
            continue
        r = m.iloc[0]
        txt = fmt.format(flow=int(round(r["daily_flow"])))
        ax.annotate(
            txt, xy=(r["px"], r["py"]), xytext=(r["px"] + dx, r["py"] + dy),
            fontsize=6.9, fontweight="bold", color="#260c0c",
            bbox=dict(boxstyle="round,pad=0.22", fc=(1, 1, 1, 0.85), ec="#9e2a2b", lw=0.75),
            arrowprops=dict(arrowstyle="-", color="#7a1c1c", lw=0.9, alpha=0.8),
            zorder=7.5,
        )

    # --- Title banner (top-left clean frosted card) ---
    n_stn = len(stn)
    ax.text(
        42, 42,
        "臺大 YouBike 2.0 連續空間高斯核流量熱成像與距離衰減場（M16 模型空間設計視覺化）\n"
        f"零人工硬切割：{n_stn} 座站點各自作為高斯中心疊加連續需求高度場 H(x)，並以徑向衰減權重刻畫地標外溢與鄰站平滑",
        fontsize=9.2, fontweight="bold", color="#1b1b1b", va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.52", fc=(1, 1, 1, 0.93), ec="#444444", lw=1.0),
        zorder=9.0,
    )

    # --- Bottom-left Inset: Mathematical Distance-Decay Curve (d in 0..900m) ---
    ax_in = fig.add_axes([0.025, 0.045, 0.255, 0.215], facecolor=(1, 1, 1, 0.94))
    d_m = np.linspace(0, 900, 200)
    w_geo = np.exp(-0.5 * (d_m / 320.0) ** 2)
    k_ven = np.exp(-d_m / 300.0)
    k_heat = np.exp(-0.5 * (d_m / 165.0) ** 2)
    ax_in.plot(d_m, w_geo, color=navy, lw=2.0, label=r"$W_{\mathrm{geo}}(d)=e^{-\frac{1}{2}(d/320)^2}$ (地理圖平滑)")
    ax_in.plot(d_m, k_ven, color=teal, lw=1.8, ls="--", label=r"$K_{\mathrm{venue}}(d)=e^{-d/300}$ (體育館核)")
    ax_in.plot(d_m, k_heat, color="#d84315", lw=1.6, ls=":", label=r"熱成像核 $\sigma=165\mathrm{m}$")
    ax_in.axvline(320, color=navy, ls=":", lw=0.9, alpha=0.7)
    ax_in.scatter([320], [math.exp(-0.5)], color=navy, s=22, zorder=5)
    ax_in.text(335, 0.63, "320m\n(0.61)", fontsize=6.5, color=navy, fontweight="bold")
    ax_in.set_title("距離衰減權重函數（連續無斷層）", fontsize=7.8, fontweight="bold", pad=4)
    ax_in.set_xlabel("站間／地標距離 d（公尺）", fontsize=6.8)
    ax_in.set_ylabel("權重 W(d)", fontsize=6.8)
    ax_in.set_xlim(0, 900)
    ax_in.set_ylim(0, 1.07)
    ax_in.tick_params(labelsize=6.3)
    ax_in.grid(alpha=0.25)
    ax_in.legend(fontsize=6.0, loc="upper right", framealpha=0.92)
    for sp in ax_in.spines.values():
        sp.set_edgecolor("#555555")
        sp.set_linewidth(0.8)

    # --- Bottom-right Colorbar Card ---
    cax_bg = fig.add_axes([0.695, 0.045, 0.282, 0.115], facecolor=(1, 1, 1, 0.94))
    cax_bg.set_xticks([]); cax_bg.set_yticks([])
    for sp in cax_bg.spines.values():
        sp.set_edgecolor("#555555")
        sp.set_linewidth(0.8)
    cax_bg.text(
        0.5, 0.80,
        f"連續空間核流量高度場 H(x)（輛／日，{n_stn} 站高斯疊加）",
        ha="center", va="center", fontsize=7.4, fontweight="bold", color="#222222", transform=cax_bg.transAxes,
    )
    cax = fig.add_axes([0.715, 0.072, 0.242, 0.028])
    norm = mcolors.Normalize(vmin=0.0, vmax=vmax_round)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=make_opaque_thermal_cmap()), cax=cax, orientation="horizontal")
    cb.ax.tick_params(labelsize=6.5)
    cb.set_ticks(np.linspace(0, vmax_round, 5))
    cb.ax.set_xticklabels([f"{int(v):,}" for v in np.linspace(0, vmax_round, 5)])

    # Scale bar (500m) near bottom-center
    bar_px = 500.0 / m_per_px
    bx0, by0 = 960, MAP_H - 72
    ax.add_patch(FancyBboxPatch((bx0 - 18, by0 - 34), bar_px + 36, 56, boxstyle="round,pad=4",
                                facecolor=(1, 1, 1, 0.88), edgecolor="#666666", lw=0.7, zorder=8.2))
    ax.plot([bx0, bx0 + bar_px], [by0, by0], color="#222222", lw=2.8, zorder=8.5)
    ax.plot([bx0, bx0], [by0 - 7, by0 + 7], color="#222222", lw=1.6, zorder=8.5)
    ax.plot([bx0 + bar_px, bx0 + bar_px], [by0 - 7, by0 + 7], color="#222222", lw=1.6, zorder=8.5)
    ax.text(bx0 + bar_px / 2, by0 - 12, "500 公尺", ha="center", va="bottom", fontsize=7.0, fontweight="bold", zorder=8.5)

    out_png = MAP_DIR / "map8_spatial_kernel_heatmap.png"
    out_pdf = MAP_DIR / "map8_spatial_kernel_heatmap.pdf"
    fig.savefig(out_png, dpi=DPI, pad_inches=0.0)
    fig.savefig(out_pdf, dpi=DPI, pad_inches=0.0)
    plt.close(fig)
    print(f"Saved {out_png.name} ({Image.open(out_png).size}) & {out_pdf.name}")


def render_map9_dual_graph_comparison(stn: pd.DataFrame, meta) -> None:
    MAP_W, MAP_H, m_per_px, to_px, px_to_lonlat, poly_px, poly_py = meta
    base_hi = Image.open(MAP_DIR / "basemap_ntu_campus_highlighted.png").convert("RGBA")
    assert base_hi.size == (MAP_W, MAP_H)

    # Compute exact L_geo and L_func weight matrices (unnormalized Gaussian weights in [0, 1])
    lat = stn["PositionLat"].to_numpy()
    lon = stn["PositionLon"].to_numpy()
    dmat = be.haversine_m(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
    W_geo = np.exp(-0.5 * (dmat / 320.0) ** 2)
    np.fill_diagonal(W_geo, 0.0)

    fcols = ["svd_func_1", "svd_func_2", "svd_func_3", "tidal_index_2024", "log_wd_we_ratio_2024"]
    F = stn[fcols].to_numpy(dtype=np.float64)
    sq_f = np.sum((F[:, None, :] - F[None, :, :]) ** 2, axis=-1)
    W_func = np.exp(-0.5 * sq_f / (1.5 ** 2))
    np.fill_diagonal(W_func, 0.0)

    # Concrete real nearby opposite-polarity pair (174m apart!)
    idx_a = stn.index[stn["name"] == "辛亥新生路口東南側"][0]
    idx_b = stn.index[stn["name"] == "臺大凝態館南側"][0]
    d_ab = dmat[idx_a, idx_b]
    wg_ab = W_geo[idx_a, idx_b]
    wf_ab = W_func[idx_a, idx_b]
    print(f"Pair check: {stn.loc[idx_a,'name']} vs {stn.loc[idx_b,'name']}: d={d_ab:.0f}m, W_geo={wg_ab:.3f}, W_func={wf_ab:.3f}")

    # Side-by-side 2-panel presentation canvas (aspect matches two NTU maps cleanly)
    fig = plt.figure(figsize=(18.5, 8.2), dpi=220, facecolor="white")
    fig.suptitle(
        "M16 雙圖拉普拉斯平滑機制對照：地理距離圖 L_geo（物理空間擴散） vs. 功能相似圖 L_func（跨距離同極性借力）",
        fontsize=14.0, fontweight="bold", y=0.975, color="#161616",
    )
    fig.text(
        0.5, 0.933,
        "核心理念：絕不人工硬切「校內／校外」區域邊界；物理擴散型衝擊（降雨、場館活動）沿地理圖平滑，潮汐極化型衝擊（開學早晚尖峰）沿功能圖平滑，徹底化解「A 借 B 還兩極稀釋」",
        ha="center", va="center", fontsize=9.8, color="#444444",
    )

    axL = fig.add_axes([0.015, 0.145, 0.475, 0.745])
    axR = fig.add_axes([0.510, 0.145, 0.475, 0.745])

    # =========================================================================
    # PANEL A: L_geo Geographic Diffusion Graph + Sports Center Continuous Kernel
    # =========================================================================
    axL.imshow(base_hi, zorder=0)
    axL.set_xlim(0, MAP_W)
    axL.set_ylim(MAP_H, 0)
    axL.set_axis_off()
    axL.set_title(
        "(A) 地理距離圖 L_geo（σ = 320m）：降雨、體育館活動、政策之連續物理擴散",
        fontsize=11.0, fontweight="bold", color="#004d40", pad=7,
    )

    # Translucent radial aura for Sports Center event kernel (showing zero hard campus fence!)
    gx = np.linspace(0, MAP_W, 340)
    gy = np.linspace(0, MAP_H, 232)
    GX, GY = np.meshgrid(gx, gy)
    GLON, GLAT = px_to_lonlat(GX, GY)
    sc_lat, sc_lon = be.LANDMARKS["sports_center"]
    sc_px, sc_py = to_px(sc_lon, sc_lat)
    d_sc = be.haversine_m(GLAT, GLON, sc_lat, sc_lon)
    k_sc = np.exp(-d_sc / 300.0)
    aura_cmap = mcolors.LinearSegmentedColormap.from_list(
        "sc_aura", [(0.0, (0.0, 0.55, 0.48, 0.0)), (0.25, (0.0, 0.55, 0.48, 0.14)), (0.65, (0.0, 0.48, 0.42, 0.34)), (1.0, (0.0, 0.35, 0.32, 0.52))]
    )
    axL.imshow(k_sc, extent=(0, MAP_W, MAP_H, 0), origin="upper", cmap=aura_cmap, vmin=0.08, vmax=1.0, zorder=1.8)
    for r_m, ls in [(300, "--"), (600, ":")]:
        axL.add_patch(Circle((sc_px, sc_py), r_m / m_per_px, facecolor="none", edgecolor="#00695c", lw=1.2, ls=ls, alpha=0.82, zorder=2.5))

    # Draw real L_geo edges (W_geo >= 0.55, i.e., d <= 350m) with crisp continuous alpha/width
    segs_g, widths_g, cols_g = [], [], []
    N = len(stn)
    pxs, pys = stn["px"].to_numpy(), stn["py"].to_numpy()
    for i in range(N):
        for j in range(i + 1, N):
            w = W_geo[i, j]
            if w >= 0.55:
                segs_g.append([(pxs[i], pys[i]), (pxs[j], pys[j])])
                widths_g.append(0.45 + 1.85 * (w - 0.55) / 0.45)
                cols_g.append((0.02, 0.46, 0.42, 0.14 + 0.52 * (w - 0.55) / 0.45))
    axL.add_collection(LineCollection(segs_g, linewidths=widths_g, colors=cols_g, zorder=3.0))

    # Nodes on Panel A (sized by daily flow, uniform clean teal-white style)
    sz = 18 + 65 * np.sqrt(stn["daily_flow"].to_numpy() / max(stn["daily_flow"].max(), 1.0))
    axL.scatter(pxs, pys, s=sz, facecolor="#ffffff", edgecolor="#005b4f", lw=1.0, zorder=5.0)
    axL.scatter(pxs, pys, s=sz * 0.35, facecolor="#00796b", edgecolor="none", zorder=5.2)
    axL.scatter([sc_px], [sc_py], s=110, marker="*", color="#004d40", edgecolor="white", lw=0.9, zorder=6.5)

    # Highlight the 174m pair on Panel A (strongly connected in L_geo!)
    axL.plot([pxs[idx_a], pxs[idx_b]], [pys[idx_a], pys[idx_b]], color="#d84315", lw=3.0, zorder=6.2)
    axL.scatter([pxs[idx_a], pxs[idx_b]], [pys[idx_a], pys[idx_b]], s=85, facecolor="#ffeb3b", edgecolor="#bf360c", lw=1.8, zorder=6.8)
    axL.annotate(
        f"跨校界鄰近站對（僅距 {d_ab:.0f}m）\n"
        f"辛亥新生路口 與 凝態館南側\n"
        f"W_geo = {wg_ab:.2f}（強相連！）\n"
        "→ 共享暴雨與體育館活動人潮（無圍牆斷層）",
        xy=((pxs[idx_a] + pxs[idx_b]) / 2, (pys[idx_a] + pys[idx_b]) / 2),
        xytext=(55, 250),
        fontsize=7.6, fontweight="bold", color="#7f1d1d",
        bbox=dict(boxstyle="round,pad=0.4", fc=(1, 1, 1, 0.94), ec="#d84315", lw=1.3),
        arrowprops=dict(arrowstyle="->", color="#d84315", lw=1.5, connectionstyle="arc3,rad=0.18"),
        zorder=8.5,
    )
    axL.annotate(
        "體育館活動核跨馬路連續輻射\n(300m / 600m 連續衰減，+79.0%)",
        xy=(sc_px + 280 / m_per_px * 0.55, sc_py - 280 / m_per_px * 0.72),
        xytext=(1080, 75),
        fontsize=7.4, fontweight="bold", color="#004d40",
        bbox=dict(boxstyle="round,pad=0.35", fc=(1, 1, 1, 0.93), ec="#00695c", lw=1.1),
        arrowprops=dict(arrowstyle="->", color="#00695c", lw=1.3, connectionstyle="arc3,rad=-0.12"),
        zorder=8.5,
    )

    # =========================================================================
    # PANEL B: L_func Functional Similarity Graph (Tidal Polarity Coloring!)
    # =========================================================================
    axR.imshow(base_hi, zorder=0)
    axR.set_xlim(0, MAP_W)
    axR.set_ylim(MAP_H, 0)
    axR.set_axis_off()
    axR.set_title(
        "(B) 功能相似圖 L_func（SVD 48 維波形）：學期潮汐跨距離同極性借力，絕不互相稀釋",
        fontsize=11.0, fontweight="bold", color="#1a3c87", pad=7,
    )

    tid = stn["tidal_index_2024"].to_numpy(dtype=np.float64)
    tid_norm = mcolors.TwoSlopeNorm(vmin=-1.8, vcenter=0.0, vmax=1.8)
    tid_cmap = plt.cm.RdBu_r  # Red = Morning Rent (Portal/Dorm), Blue = Morning Return (Teaching Hub)

    # Select top strong functional edges among high-volume stations with clear polarity so graph is crisp & legible!
    # Show top-2 functional neighbors for clearly polarized hubs (|tid| > 0.65 & daily_flow > 220)
    hub_mask = (stn["daily_flow"].to_numpy() > 200) & (np.abs(tid) > 0.60)
    drawn = set()
    for i in np.flatnonzero(hub_mask):
        # Find top 2 functional neighbors with same polarity & strong W_func (> 0.65)
        w_row = W_func[i].copy()
        w_row[~hub_mask] = 0.0
        w_row[tid * tid[i] <= 0] = 0.0  # same polarity
        top_js = np.argsort(w_row)[::-1][:2]
        for j in top_js:
            w = w_row[j]
            if w < 0.60:
                continue
            key = (min(i, j), max(i, j))
            if key in drawn:
                continue
            drawn.add(key)
            col = "#c62828" if tid[i] > 0 else "#1565c0"
            rad = 0.16 if (i + j) % 2 == 0 else -0.16
            arc = FancyArrowPatch(
                (pxs[i], pys[i]), (pxs[j], pys[j]),
                connectionstyle=f"arc3,rad={rad}",
                arrowstyle="-",
                color=col,
                linewidth=0.8 + 1.5 * (w - 0.60) / 0.40,
                alpha=0.30 + 0.42 * (w - 0.60) / 0.40,
                zorder=3.2,
            )
            axR.add_patch(arc)

    # Plot all 123 stations colored continuously by real tidal polarity!
    node_cols = tid_cmap(tid_norm(tid))
    axR.scatter(pxs, pys, s=sz * 1.15, facecolor=node_cols, edgecolor="#222222", lw=0.85, zorder=5.5)

    # Highlight the EXACT SAME 174m pair on Panel B -> DISCONNECTED in L_func!
    axR.plot([pxs[idx_a], pxs[idx_b]], [pys[idx_a], pys[idx_b]], color="#333333", lw=1.4, ls=":", zorder=6.0)
    mid_x, mid_y = (pxs[idx_a] + pxs[idx_b]) / 2, (pys[idx_a] + pys[idx_b]) / 2
    axR.scatter([mid_x], [mid_y], s=110, marker="X", color="#111111", edgecolor="white", lw=0.8, zorder=7.2)
    axR.scatter([pxs[idx_a], pxs[idx_b]], [pys[idx_a], pys[idx_b]], s=110,
                facecolor=[tid_cmap(tid_norm(tid[idx_a])), tid_cmap(tid_norm(tid[idx_b]))],
                edgecolor="#ffeb3b", lw=2.2, zorder=7.0)
    axR.annotate(
        f"同一對僅距 {d_ab:.0f}m 的站點：\n"
        f"• 辛亥新生路口（紅，早尖峰淨借出 tidal={tid[idx_a]:+.2f}）\n"
        f"• 凝態館南側（藍，早尖峰淨還入 tidal={tid[idx_b]:+.2f}）\n"
        f"在 L_func 中 W_func = {wf_ab:.2f} ≈ 0 → 自動切斷連結！\n"
        "紅站只借紅站力、藍站只借藍站力，徹底消除兩極稀釋",
        xy=(mid_x, mid_y), xytext=(42, 310),
        fontsize=7.3, fontweight="bold", color="#111111",
        bbox=dict(boxstyle="round,pad=0.4", fc=(1, 1, 1, 0.95), ec="#222222", lw=1.3),
        arrowprops=dict(arrowstyle="->", color="#111111", lw=1.4, connectionstyle="arc3,rad=0.14"),
        zorder=8.5,
    )

    # Label two iconic long-range same-polarity hubs
    for st_name, lbl, col_b, (dx, dy) in [
        ("捷運公館站(2號出口)", "捷運公館站\n(入口借出型)", "#b71c1c", (-310, 80)),
        ("捷運科技大樓站", "捷運科技大樓站\n(跨距離連公館/宿舍)", "#b71c1c", (-470, -60)),
        ("臺大第一活動中心西南側", "第一活動中心／教學群\n(早尖峰還入型)", "#0d47a1", (160, 120)),
    ]:
        m = stn[stn["name"].str.startswith(st_name)]
        if len(m) > 0:
            r = m.iloc[0]
            axR.annotate(
                lbl, xy=(r["px"], r["py"]), xytext=(r["px"] + dx, r["py"] + dy),
                fontsize=7.2, fontweight="bold", color=col_b,
                bbox=dict(boxstyle="round,pad=0.26", fc=(1, 1, 1, 0.90), ec=col_b, lw=0.95),
                arrowprops=dict(arrowstyle="->", color=col_b, lw=1.1),
                zorder=8.0,
            )

    # --- Bottom shared legend & continuous Tidal Polarity Colorbar ---
    # Left bottom box: Penalty equation explanation (proper mathtext, zero missing glyphs!)
    fig.text(
        0.018, 0.068,
        "雙圖拉普拉斯懲罰項：  "
        r"$\frac{1}{2}\sum_{m\in\mathrm{geo}} \mathbf{u}_m^{\top}(\lambda_r \mathbf{I}+\lambda_L \mathbf{L}_{\mathrm{geo}})\mathbf{u}_m \;+\; \frac{1}{2}\sum_{m\in\mathrm{func}} \mathbf{u}_m^{\top}(\lambda_r \mathbf{I}+\lambda_L \mathbf{L}_{\mathrm{func}})\mathbf{u}_m$"
        "\n• 左圖 " r"$\mathbf{L}_{\mathrm{geo}}$" "（綠色網格，320m 連續高斯核）：負責「降雨、體育館活動、校園活動、免費政策」4 組空間擴散斜率\n"
        "• 右圖 " r"$\mathbf{L}_{\mathrm{func}}$" "（紅／藍弧線，非監督 SVD 波形圖）：負責「學期早／中／晚／夜、學期週末、週五、暑假、開學」8 組潮汐極化斜率",
        fontsize=8.2, color="#222222", va="center", ha="left",
        bbox=dict(boxstyle="round,pad=0.45", fc="#f8f9fa", ec="#bbbbbb", lw=0.9),
    )

    # Right bottom colorbar: Tidal Polarity
    cax = fig.add_axes([0.56, 0.058, 0.37, 0.026])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=tid_norm, cmap=tid_cmap), cax=cax, orientation="horizontal")
    cb.set_ticks([-1.8, -0.9, 0.0, 0.9, 1.8])
    cb.ax.set_xticklabels(["-1.8\n(強教學還入型)", "-0.9", "0.0\n(雙向平衡)", "+0.9", "+1.8\n(強宿舍/捷運借出型)"])
    cb.ax.tick_params(labelsize=7.5)
    cax.set_title("右圖站點連續潮汐極性指標 tidal_index_2024（紅＝早借晚還源頭，藍＝早還晚借教學區）", fontsize=8.3, fontweight="bold", pad=5)

    out_png = MAP_DIR / "map9_dual_graph_Lgeo_vs_Lfunc.png"
    out_pdf = MAP_DIR / "map9_dual_graph_Lgeo_vs_Lfunc.pdf"
    fig.savefig(out_png, dpi=220, pad_inches=0.05)
    fig.savefig(out_pdf, dpi=220, pad_inches=0.05)
    plt.close(fig)
    print(f"Saved {out_png.name} ({Image.open(out_png).size}) & {out_pdf.name}")


def render_map10_from_derived(stn: pd.DataFrame) -> None:
    """Render map10_bike_network_dijkstra_vs_euclidean.png/.pdf for all 123 stations."""
    import bike_network_distance_benchmark as bndb

    G, meta = bndb.build_human_cyclist_graph(stn)
    d_net, _lm_net, snap_info = bndb.compute_dijkstra_distances(G, meta, stn)
    lat, lon = stn["PositionLat"].to_numpy(), stn["PositionLon"].to_numpy()
    d_eucl = be.haversine_m(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
    bndb.render_map10_human_cyclist(G, meta, stn, d_eucl, d_net, snap_info)


def main() -> None:
    chosen = setup_cjk_font()
    print(f"Font: {chosen}")
    stn, meta = load_projection_and_data()
    print(f"Loaded {len(stn)} stations, canvas={meta[0]}x{meta[1]}px, m/px={meta[2]:.4f}")
    render_map8_spatial_kernel_heatmap(stn, meta)
    render_map9_dual_graph_comparison(stn, meta)
    render_map10_from_derived(stn)
    print("All Dual-Graph & Human-Cyclist spatial visualization maps (map8/9/10) rendered cleanly!")


if __name__ == "__main__":
    main()

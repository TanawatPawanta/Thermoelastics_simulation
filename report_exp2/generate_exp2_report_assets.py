"""Reproducible generator for all figures, exact metrics, and the Overleaf zip archive in `report_exp2/`.

Usage:
    python report_exp2/generate_exp2_report_assets.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import zipfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import (
    MESH_PRESET_ORDER,
    CenterlineStudyReport,
    SimulationConfig,
    load_config,
    run_centerline_mesh_study,
    solve_steady_state_heat,
    with_mesh_sensitivity,
)
from src.heat_solver import _integrate_trapezoid

REPORT_DIR = Path(__file__).resolve().parent
FIGURES_DIR = REPORT_DIR / "figures"
METRICS_PATH = REPORT_DIR / "generated_metrics.json"
OVERLEAF_ZIP_PATH = REPORT_DIR / "overleaf_upload_exp2.zip"

EXP2_CASES: tuple[tuple[str, str, str], ...] = (
    ("config_F_al_smooth_bcs", "Setup F", "Smooth 4-Edge Dirichlet"),
    ("config_G_al_source_and_flux", "Setup G", "Uniform Source + Mixed Flux"),
    ("config_H_al_centerline_hotspot", "Setup H", "Centerline Gaussian Hotspot"),
)

CASE_COLORS: dict[str, str] = {
    "config_F_al_smooth_bcs": "#1f77b4",
    "config_G_al_source_and_flux": "#2ca02c",
    "config_H_al_centerline_hotspot": "#d62728",
}

REPORT_DPI = 220
TOLERANCE_PCT = 0.1


def _save_png(fig: plt.Figure, filename: str) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIGURES_DIR / filename
    fig.savefig(out_path, dpi=REPORT_DPI, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)
    return out_path


def _draw_insulation_rect(ax, x0: float, y0: float, width: float, height: float) -> None:
    rect = patches.Rectangle(
        (x0, y0),
        width,
        height,
        facecolor="#e0e0e0",
        edgecolor="#555555",
        hatch="///",
        linewidth=1.0,
        zorder=4,
    )
    ax.add_patch(rect)


def _draw_single_domain_on_axes(
    ax,
    case_name: str,
    short_label: str,
    subtitle: str,
    cfg: SimulationConfig,
    res,
    *,
    compact: bool = False,
) -> None:
    """Draw annotated physical domain schematic with y = Ly/2 centerline highlighted."""
    Lx = cfg.geometry.length_x
    Ly = cfg.geometry.length_y
    unit = cfg.visualization.temperature_unit
    bc_cfg = cfg.boundary_conditions
    ins_t = 0.060 * max(Lx, Ly)
    arrow_len = 0.105 * max(Lx, Ly)
    fs_edge = 7.7 if compact else 8.6
    fs_badge = 7.3 if compact else 8.2

    ax.pcolormesh(res.X, res.Y, res.T, shading="auto", cmap="coolwarm", alpha=0.80, zorder=1)
    ax.add_patch(patches.Rectangle((0, 0), Lx, Ly, fill=False, edgecolor="black", linewidth=1.5, zorder=5))

    # Interior heat-flux direction vectors
    ix = np.linspace(int(0.10 * (cfg.grid.nx - 1)), int(0.90 * (cfg.grid.nx - 1)), 7, dtype=int)
    iy = np.linspace(int(0.14 * (cfg.grid.ny - 1)), int(0.86 * (cfg.grid.ny - 1)), 5, dtype=int)
    sub_idx = np.ix_(iy, ix)
    qx_sub = res.qx[sub_idx]
    qy_sub = res.qy[sub_idx]
    mag_sub = np.hypot(qx_sub, qy_sub)
    max_mag = float(np.max(mag_sub)) if mag_sub.size else 0.0
    if max_mag > 0.0:
        scale_norm = np.maximum(mag_sub, 0.20 * max_mag)
        ax.quiver(
            res.X[sub_idx],
            res.Y[sub_idx],
            qx_sub / scale_norm,
            qy_sub / scale_norm,
            color="#1f2937",
            alpha=0.70,
            pivot="mid",
            scale=15.5,
            zorder=4,
        )

    # Highlight horizontal QoI centerline y = Ly/2
    ax.plot([0, Lx], [Ly / 2, Ly / 2], "--", color="#004d40", linewidth=2.3, zorder=6)
    ax.text(
        0.73 * Lx if cfg.heat_source.gaussian_sources else 0.50 * Lx,
        Ly / 2 + 0.032 * Ly,
        "QoI Cut: y = Ly/2 = 0.30 m",
        ha="center",
        va="bottom",
        fontsize=fs_badge,
        fontweight="bold",
        color="#00332c",
        bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "#004d40", "alpha": 0.88},
        zorder=8,
    )

    # Draw Gaussian hotspot 1-sigma and 2-sigma rings if present
    for gs in cfg.heat_source.gaussian_sources:
        c1 = patches.Circle(
            (gs.x0, gs.y0),
            gs.sigma,
            fill=False,
            edgecolor="#ffeb3b",
            linewidth=2.0,
            linestyle="-",
            zorder=7,
        )
        c2 = patches.Circle(
            (gs.x0, gs.y0),
            2.0 * gs.sigma,
            fill=False,
            edgecolor="#fff59d",
            linewidth=1.4,
            linestyle=":",
            zorder=7,
        )
        ax.add_patch(c1)
        ax.add_patch(c2)
        ax.plot(gs.x0, gs.y0, marker="*", markersize=11, color="#ffd600", markeredgecolor="black", zorder=8)
        ax.annotate(
            f"Gaussian Source\n(x₀={gs.x0:.2f}, y₀={gs.y0:.2f} m)\nσ={gs.sigma:.3f} m (1σ, 2σ)",
            xy=(gs.x0, gs.y0 + gs.sigma),
            xytext=(gs.x0 - 0.02, Ly - 0.11 * Ly),
            ha="center",
            va="center",
            fontsize=fs_badge - 0.4,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "#fffde7", "edgecolor": "#fbc02d", "alpha": 0.93},
            arrowprops={"arrowstyle": "->", "color": "#f57f17", "lw": 1.3},
            zorder=8,
        )

    t_min_v, t_max_v = float(res.T.min()), float(res.T.max())

    def _dirichlet_color(val: float) -> str:
        if t_max_v - t_min_v < 1e-6:
            return "#0d47a1"
        frac = (val - t_min_v) / (t_max_v - t_min_v)
        if frac >= 0.75:
            return "#b71c1c"
        if frac <= 0.25:
            return "#0d47a1"
        return "#e65100"

    # Left edge
    bcl = bc_cfg.left
    if bcl.type == "dirichlet":
        col = _dirichlet_color(bcl.value)
        ax.plot([0, 0], [0, Ly], color=col, linewidth=5.0, solid_capstyle="butt", zorder=6)
        ax.text(-0.04 * Lx, Ly / 2, f"Left (Dirichlet)\nT = {bcl.value:g} {unit}", ha="right", va="center", fontsize=fs_edge, color=col, fontweight="bold")
    elif bcl.value == 0.0:
        _draw_insulation_rect(ax, -ins_t, 0, ins_t, Ly)
        ax.text(-ins_t - 0.03 * Lx, Ly / 2, "Left (Neumann)\nInsulated", ha="right", va="center", fontsize=fs_edge, color="#424242", fontweight="bold")
    else:
        col = "#d84315" if bcl.value > 0 else "#0277bd"
        ax.plot([0, 0], [0, Ly], color=col, linewidth=5.0, solid_capstyle="butt", zorder=6)
        for ya in np.linspace(0.14 * Ly, 0.86 * Ly, 5):
            xy_to = (0.0, ya) if bcl.value > 0 else (-arrow_len, ya)
            xy_fr = (-arrow_len, ya) if bcl.value > 0 else (0.0, ya)
            ax.annotate("", xy=xy_to, xytext=xy_fr, arrowprops={"arrowstyle": "-|>", "color": col, "lw": 1.6}, zorder=7)
        mode = "Heating" if bcl.value > 0 else "Cooling"
        ax.text(-arrow_len - 0.03 * Lx, Ly / 2, f"Left ({mode})\nq_in = {bcl.value:+g} W/m²", ha="right", va="center", fontsize=fs_edge, color=col, fontweight="bold")

    # Right edge
    bcr = bc_cfg.right
    if bcr.type == "dirichlet":
        col = _dirichlet_color(bcr.value)
        ax.plot([Lx, Lx], [0, Ly], color=col, linewidth=5.0, solid_capstyle="butt", zorder=6)
        ax.text(Lx + 0.04 * Lx, Ly / 2, f"Right (Dirichlet)\nT = {bcr.value:g} {unit}", ha="left", va="center", fontsize=fs_edge, color=col, fontweight="bold")
    elif bcr.value == 0.0:
        _draw_insulation_rect(ax, Lx, 0, ins_t, Ly)
        ax.text(Lx + ins_t + 0.03 * Lx, Ly / 2, "Right (Neumann)\nInsulated", ha="left", va="center", fontsize=fs_edge, color="#424242", fontweight="bold")
    else:
        col = "#d84315" if bcr.value > 0 else "#0277bd"
        ax.plot([Lx, Lx], [0, Ly], color=col, linewidth=5.0, solid_capstyle="butt", zorder=6)
        for ya in np.linspace(0.14 * Ly, 0.86 * Ly, 5):
            xy_to = (Lx, ya) if bcr.value > 0 else (Lx + arrow_len, ya)
            xy_fr = (Lx + arrow_len, ya) if bcr.value > 0 else (Lx, ya)
            ax.annotate("", xy=xy_to, xytext=xy_fr, arrowprops={"arrowstyle": "-|>", "color": col, "lw": 1.6}, zorder=7)
        mode = "Heating" if bcr.value > 0 else "Cooling"
        ax.text(Lx + arrow_len + 0.03 * Lx, Ly / 2, f"Right ({mode})\nq_in = {bcr.value:+g} W/m²", ha="left", va="center", fontsize=fs_edge, color=col, fontweight="bold")

    # Top edge
    bct = bc_cfg.top
    if bct.type == "dirichlet":
        col = _dirichlet_color(bct.value)
        ax.plot([0, Lx], [Ly, Ly], color=col, linewidth=5.0, solid_capstyle="butt", zorder=6)
        ax.text(Lx / 2, Ly + 0.038 * max(Lx, Ly), f"Top (Dirichlet): T = {bct.value:g} {unit}", ha="center", va="bottom", fontsize=fs_edge, color=col, fontweight="bold")
    else:
        col = "#d84315" if bct.value > 0 else "#0277bd"
        ax.plot([0, Lx], [Ly, Ly], color=col, linewidth=5.0, solid_capstyle="butt", zorder=6)
        for xa in np.linspace(0.14 * Lx, 0.86 * Lx, 6):
            xy_to = (xa, Ly) if bct.value > 0 else (xa, Ly + arrow_len)
            xy_fr = (xa, Ly + arrow_len) if bct.value > 0 else (xa, Ly)
            ax.annotate("", xy=xy_to, xytext=xy_fr, arrowprops={"arrowstyle": "-|>", "color": col, "lw": 1.6}, zorder=7)
        mode = "Heating" if bct.value > 0 else "Cooling"
        ax.text(Lx / 2, Ly + arrow_len + 0.025 * max(Lx, Ly), f"Top ({mode}): q_in = {bct.value:+g} W/m²", ha="center", va="bottom", fontsize=fs_edge, color=col, fontweight="bold")

    # Bottom edge
    bcb = bc_cfg.bottom
    if bcb.type == "dirichlet":
        col = _dirichlet_color(bcb.value)
        ax.plot([0, Lx], [0, 0], color=col, linewidth=5.0, solid_capstyle="butt", zorder=6)
        ax.text(Lx / 2, -0.042 * max(Lx, Ly), f"Bottom (Dirichlet): T = {bcb.value:g} {unit}", ha="center", va="top", fontsize=fs_edge, color=col, fontweight="bold")
    else:
        col = "#d84315" if bcb.value > 0 else "#0277bd"
        ax.plot([0, Lx], [0, 0], color=col, linewidth=5.0, solid_capstyle="butt", zorder=6)
        for xa in np.linspace(0.14 * Lx, 0.86 * Lx, 6):
            xy_to = (xa, 0.0) if bcb.value > 0 else (xa, -arrow_len)
            xy_fr = (xa, -arrow_len) if bcb.value > 0 else (xa, 0.0)
            ax.annotate("", xy=xy_to, xytext=xy_fr, arrowprops={"arrowstyle": "-|>", "color": col, "lw": 1.6}, zorder=7)
        mode = "Heating" if bcb.value > 0 else "Cooling"
        ax.text(Lx / 2, -arrow_len - 0.026 * max(Lx, Ly), f"Bottom ({mode}): q_in = {bcb.value:+g} W/m²", ha="center", va="top", fontsize=fs_edge, color=col, fontweight="bold")

    if cfg.heat_source.gaussian_sources:
        gs = cfg.heat_source.gaussian_sources[0]
        q_line = f"Gaussian A_g = {gs.amplitude:,.0f} W/m³"
    elif abs(cfg.heat_source.uniform_q) > 0.0:
        q_line = f"Uniform Q₀ = {cfg.heat_source.uniform_q:,.0f} W/m³"
    else:
        q_line = "Source-Free (Q₀ = 0 W/m³)"

    badge = (
        f"{cfg.material.name} (k = {cfg.material.thermal_conductivity:g} W/(m·K))\n"
        f"Lx = {Lx:g} m × Ly = {Ly:g} m  |  {q_line}"
    )
    ax.text(
        Lx / 2,
        0.14 * Ly,
        badge,
        ha="center",
        va="center",
        fontsize=fs_badge,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#455a64", "alpha": 0.91},
        zorder=8,
    )

    ax.set_xlim(-0.44 * Lx, 1.46 * Lx)
    ax.set_ylim(-0.24 * max(Lx, Ly), Ly + 0.23 * max(Lx, Ly))
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"{short_label}: {subtitle}", fontsize=10.0 if compact else 10.6, fontweight="bold", pad=10)


def generate_per_case_figures(
    case_name: str,
    short_label: str,
    subtitle: str,
    cfg: SimulationConfig,
    report: CenterlineStudyReport,
) -> dict[str, object]:
    """Render domain schematic, 2D field+flux, and centerline profile+error plots for one setup."""
    cfg_ref = with_mesh_sensitivity(cfg, "extremely_fine")
    res_ref = solve_steady_state_heat(cfg_ref)
    Lx, Ly = cfg.geometry.length_x, cfg.geometry.length_y
    unit = cfg.visualization.temperature_unit

    # 1. Individual physical domain schematic
    fig_dom, ax_dom = plt.subplots(figsize=(8.3, 5.0))
    _draw_single_domain_on_axes(ax_dom, case_name, short_label, f"{subtitle} ({case_name})", cfg_ref, res_ref)
    fig_dom.tight_layout()
    _save_png(fig_dom, f"{case_name}_domain.png")

    # 2. 2D Temperature Field + Conductive Heat Flux Magnitude & Vectors
    fig_2d, (ax_t, ax_q) = plt.subplots(1, 2, figsize=(13.6, 4.9))
    cf_t = ax_t.contourf(res_ref.X, res_ref.Y, res_ref.T, levels=28, cmap="inferno")
    cs_t = ax_t.contour(res_ref.X, res_ref.Y, res_ref.T, levels=10, colors="white", linewidths=0.65, alpha=0.65)
    ax_t.clabel(cs_t, inline=True, fontsize=7.5, fmt="%.1f")
    ax_t.axhline(Ly / 2, color="#00e5ff", linestyle="--", linewidth=2.1, label=f"Centerline y = {Ly/2:.2f} m")
    ref_entry = report.entries[-1]
    ax_t.plot(
        ref_entry.x_peak,
        Ly / 2,
        marker="o",
        markersize=7.5,
        color="#00e5ff",
        markeredgecolor="black",
        label=f"Centerline Peak ({ref_entry.T_cl_max:.2f} {unit} at x={ref_entry.x_peak:.3f} m)",
    )
    cb_t = fig_2d.colorbar(cf_t, ax=ax_t, fraction=0.046, pad=0.04)
    cb_t.set_label(f"Temperature [{unit}]")
    ax_t.set_title(f"{short_label} — Steady-State Temperature T(x, y)", fontsize=10.2, fontweight="bold")
    ax_t.set_xlabel("x [m]")
    ax_t.set_ylabel("y [m]")
    ax_t.set_aspect("equal")
    ax_t.legend(loc="lower right", fontsize=7.6, framealpha=0.90)

    q_kw = res_ref.q_mag / 1000.0
    cf_q = ax_q.contourf(res_ref.X, res_ref.Y, q_kw, levels=28, cmap="viridis")
    step_x = max(1, cfg_ref.grid.nx // 16)
    step_y = max(1, cfg_ref.grid.ny // 10)
    sub = np.ix_(range(2, cfg_ref.grid.ny - 2, step_y), range(2, cfg_ref.grid.nx - 2, step_x))
    qm_sub = np.maximum(res_ref.q_mag[sub], 1e-9)
    ax_q.quiver(
        res_ref.X[sub],
        res_ref.Y[sub],
        res_ref.qx[sub] / qm_sub,
        res_ref.qy[sub] / qm_sub,
        color="white",
        alpha=0.78,
        pivot="mid",
        scale=19.0,
    )
    ax_q.axhline(Ly / 2, color="#ffeb3b", linestyle="--", linewidth=1.8)
    cb_q = fig_2d.colorbar(cf_q, ax=ax_q, fraction=0.046, pad=0.04)
    cb_q.set_label("Heat Flux Magnitude |q| [kW/m²]")
    ax_q.set_title(f"{short_label} — Conductive Heat Flux |q(x, y)|", fontsize=10.2, fontweight="bold")
    ax_q.set_xlabel("x [m]")
    ax_q.set_ylabel("y [m]")
    ax_q.set_aspect("equal")

    fig_2d.tight_layout()
    _save_png(fig_2d, f"{case_name}_field_and_flux.png")

    # 3. Centerline Profile Overlay (with Zoom Inset) + Pointwise Error Anatomy
    fig_cl, (ax_p, ax_e) = plt.subplots(1, 2, figsize=(13.6, 4.9))
    selected_presets = [
        ("extremely_coarse", "#d62728", "--", "o", 4.5),
        ("coarse", "#ff7f0e", "-.", "s", 3.8),
        ("normal", "#2ca02c", "-", "^", 3.5),
        ("fine", "#1f77b4", "-", None, 0.0),
        ("extremely_fine", "#111111", "-", None, 0.0),
    ]
    for p_name, col, ls, mk, ms in selected_presets:
        xp, tp = report.profiles_x[p_name]
        lw = 2.2 if p_name == "extremely_fine" else 1.5
        ax_p.plot(xp, tp, linestyle=ls, color=col, marker=mk, markersize=ms if mk else 0, linewidth=lw, label=p_name)

    ax_p.set_title(
        f"{short_label} — Centerline Profile T(x, Ly/2)\n(Indep. Preset: {report.independent_preset})",
        fontsize=10.1,
        fontweight="bold",
    )
    ax_p.set_xlabel("x [m]")
    ax_p.set_ylabel(f"Centerline Temperature T(x, Ly/2) [{unit}]")
    ax_p.grid(True, linestyle="--", alpha=0.35)

    # Add zoom inset around high-curvature zone
    if case_name == "config_F_al_smooth_bcs":
        zx0, zx1 = 0.04, 0.22
        ins_bounds = [0.53, 0.50, 0.43, 0.42]
        leg_loc_p = "lower left"
    elif case_name == "config_G_al_source_and_flux":
        zx0, zx1 = 0.72, 0.90
        ins_bounds = [0.50, 0.12, 0.44, 0.40]
        leg_loc_p = "upper left"
    else:
        zx0, zx1 = 0.27, 0.43
        ins_bounds = [0.54, 0.46, 0.42, 0.42]
        leg_loc_p = "upper left"

    ax_p.legend(loc=leg_loc_p, fontsize=7.9, framealpha=0.92)

    ax_ins = ax_p.inset_axes(ins_bounds)
    ymin_z, ymax_z = float("inf"), float("-inf")
    for p_name, col, ls, mk, ms in selected_presets:
        xp, tp = report.profiles_x[p_name]
        ax_ins.plot(xp, tp, linestyle=ls, color=col, marker=mk, markersize=max(2.5, ms - 1.0) if mk else 0, linewidth=1.3)
        # For Setup H zoom onto coarse..extremely_fine peak so extreme coarse outlier doesn't squash converged curves
        if case_name == "config_H_al_centerline_hotspot" and p_name == "extremely_coarse":
            continue
        mask = (xp >= zx0) & (xp <= zx1)
        if np.any(mask):
            ymin_z = min(ymin_z, float(np.min(tp[mask])))
            ymax_z = max(ymax_z, float(np.max(tp[mask])))
    pad_z = max(0.15, 0.10 * (ymax_z - ymin_z))
    ax_ins.set_xlim(zx0, zx1)
    ax_ins.set_ylim(ymin_z - pad_z, ymax_z + pad_z)
    ax_ins.grid(True, linestyle=":", alpha=0.45)
    ax_ins.tick_params(labelsize=7.0)
    ax_ins.set_title("Peak / Curvature Zoom", fontsize=7.4, fontweight="bold")

    # Right panel: pointwise |T_hat_m - T_ref| for presets 1..8
    x_ref = report.profiles_x["extremely_fine"][0]
    cmap_e = plt.get_cmap("plasma")
    non_ref_presets = MESH_PRESET_ORDER[:-1]
    for idx, p_name in enumerate(non_ref_presets):
        col = cmap_e(idx / max(1, len(non_ref_presets) - 1))
        err_curve = np.maximum(report.pointwise_err_x[p_name], 1e-7)
        lw = 2.2 if p_name == report.independent_preset else 1.35
        ls = "-" if p_name == report.independent_preset else "--" if idx < 2 else "-"
        lbl = f"{p_name} (*)" if p_name == report.independent_preset else p_name
        ax_e.semilogy(x_ref, err_curve, color=col, linewidth=lw, linestyle=ls, label=lbl)

    # 0.1% of peak reference temperature threshold line in degC
    t_thresh_abs = 0.001 * max(float(np.max(np.abs(report.profiles_x["extremely_fine"][1]))), 1.0)
    ax_e.axhline(
        t_thresh_abs,
        color="#111111",
        linestyle=":",
        linewidth=1.6,
        label=f"0.1% Threshold ({t_thresh_abs:.3f} {unit})",
    )
    ax_e.set_ylim(1e-5, 1e2)
    ax_e.set_title(
        rf"{short_label} — Pointwise Error $|\hat{{T}}_m(x) - T_{{\mathrm{{ref}}}}(x)|$",
        fontsize=10.1,
        fontweight="bold",
    )
    ax_e.set_xlabel("x [m]")
    ax_e.set_ylabel(f"Absolute Error [{unit}] (log scale)")
    ax_e.grid(True, which="both", linestyle="--", alpha=0.32)
    ax_e.legend(loc="best", fontsize=7.4, ncol=2)

    fig_cl.tight_layout()
    _save_png(fig_cl, f"{case_name}_centerline_study.png")

    # Collect summary metrics for JSON / LaTeX tables
    indep_entry = next(e for e in report.entries if e.sensitivity == report.independent_preset)
    # Compute observed log-log asymptotic slope across last 4 non-ref presets (normal..extra_fine)
    hs = np.array([e.h_max for e in report.entries[4:8]], dtype=np.float64)
    errs_inf = np.array([e.err_ref_cl_linf for e in report.entries[4:8]], dtype=np.float64)
    errs_l2 = np.array([e.err_ref_cl_l2 for e in report.entries[4:8]], dtype=np.float64)
    slope_inf = float(np.polyfit(np.log(hs), np.log(errs_inf), 1)[0])
    slope_l2 = float(np.polyfit(np.log(hs), np.log(errs_l2), 1)[0])

    return {
        "case_name": case_name,
        "short_label": short_label,
        "subtitle": subtitle,
        "material": cfg.material.name,
        "k": cfg.material.thermal_conductivity,
        "Lx": Lx,
        "Ly": Ly,
        "independent_preset": report.independent_preset,
        "indep_grid": f"{indep_entry.nx}x{indep_entry.ny}",
        "indep_nodes": indep_entry.n_nodes,
        "indep_h_max": indep_entry.h_max,
        "indep_err_linf": indep_entry.err_ref_cl_linf,
        "indep_err_l2": indep_entry.err_ref_cl_l2,
        "indep_time_ms": indep_entry.solve_time_ms,
        "ref_T_min_2d": float(res_ref.T.min()),
        "ref_T_max_2d": float(res_ref.T.max()),
        "ref_q_max_2d": float(res_ref.q_mag.max()),
        "ref_residual_rel": float(res_ref.residual_rel),
        "ref_boundary_heat_in": float(res_ref.boundary_heat_in),
        "ref_source_heat_in": float(res_ref.source_heat_in),
        "ref_energy_imbalance": float(res_ref.energy_balance),
        "observed_slope_linf": slope_inf,
        "observed_slope_l2": slope_l2,
        "entries": [
            {
                "sensitivity": e.sensitivity,
                "nx": e.nx,
                "ny": e.ny,
                "n_nodes": e.n_nodes,
                "dx": e.dx,
                "dy": e.dy,
                "h_max": e.h_max,
                "T_center": e.T_center,
                "T_cl_max": e.T_cl_max,
                "T_cl_mean": e.T_cl_mean,
                "x_peak": e.x_peak,
                "delta_cl_linf": e.delta_cl_linf,
                "err_ref_cl_linf": e.err_ref_cl_linf,
                "err_ref_cl_l2": e.err_ref_cl_l2,
                "solve_time_ms": e.solve_time_ms,
            }
            for e in report.entries
        ],
    }


def generate_comparative_figures(
    configs: dict[str, SimulationConfig],
    reports: dict[str, CenterlineStudyReport],
) -> dict[str, object]:
    """Generate the 5 cross-setup comparative & physical analysis figures."""
    # 1. 3-panel comparative domain schematic
    fig_doms, axes_d = plt.subplots(1, 3, figsize=(16.2, 4.8))
    for ax, (cname, slabel, sub) in zip(axes_d, EXP2_CASES):
        cfg_f = with_mesh_sensitivity(configs[cname], "fine")
        res_f = solve_steady_state_heat(cfg_f)
        _draw_single_domain_on_axes(ax, cname, slabel, sub, cfg_f, res_f, compact=True)
    fig_doms.tight_layout()
    _save_png(fig_doms, "exp2_domains_comparison.png")

    # 2. Log-log convergence of L_inf and L_2 centerline errors + consecutive delta
    fig_conv, (ax_inf, ax_l2) = plt.subplots(1, 2, figsize=(13.6, 5.1))
    markers = {"config_F_al_smooth_bcs": "o", "config_G_al_source_and_flux": "s", "config_H_al_centerline_hotspot": "^"}

    for cname, slabel, sub in EXP2_CASES:
        rep = reports[cname]
        col = CASE_COLORS[cname]
        mk = markers[cname]
        non_ref = rep.entries[:-1]
        h_nr = np.array([e.h_max for e in non_ref])
        e_inf = np.array([max(e.err_ref_cl_linf, 1e-8) for e in non_ref])
        e_2 = np.array([max(e.err_ref_cl_l2, 1e-8) for e in non_ref])

        ax_inf.loglog(h_nr, e_inf, marker=mk, color=col, linewidth=2.0, markersize=6, label=f"{slabel}: {sub} (Ref e_∞)")
        # Consecutive delta on presets 2..9
        h_d = np.array([e.h_max for e in rep.entries[1:]])
        d_inf = np.array([max(e.delta_cl_linf or 1e-8, 1e-8) for e in rep.entries[1:]])
        ax_inf.loglog(h_d, d_inf, linestyle=":", color=col, linewidth=1.3, alpha=0.8)

        ax_l2.loglog(h_nr, e_2, marker=mk, color=col, linewidth=2.0, markersize=6, label=f"{slabel}: {sub} (Ref e_2)")

        # Highlight Indep. Preset star if non-ref
        if rep.independent_preset and rep.independent_preset != "extremely_fine":
            ie = next(e for e in non_ref if e.sensitivity == rep.independent_preset)
            ax_inf.plot(ie.h_max, ie.err_ref_cl_linf, marker="*", markersize=14, color=col, markeredgecolor="black", zorder=9)
            ax_l2.plot(ie.h_max, ie.err_ref_cl_l2, marker="*", markersize=14, color=col, markeredgecolor="black", zorder=9)

    # Reference O(h^2) slope line
    h_guide = np.array([0.010, 0.120])
    for ax, title_str, ylabel_str in (
        (ax_inf, "(a) Centerline L_∞ Error e_ref,∞ (solid) & Step δ_∞ (dotted)", "Relative L_∞ Error [%]"),
        (ax_l2, "(b) Centerline RMS L_2 Error e_ref,2 vs Grid Spacing h_m", "Relative L_2 Error [%]"),
    ):
        ax.loglog(h_guide, 45.0 * (h_guide / 0.120) ** 2, "k--", linewidth=1.3, label="Reference O(h²) Slope")
        ax.axhline(TOLERANCE_PCT, color="#b71c1c", linestyle="-.", linewidth=1.5, label="0.1% Independence Threshold")
        ax.invert_xaxis()
        ax.set_xlabel("Effective Grid Spacing h_m = max(Δx, Δy) [m]  (finer →)")
        ax.set_ylabel(ylabel_str)
        ax.set_title(title_str, fontsize=10.1, fontweight="bold")
        ax.grid(True, which="both", linestyle="--", alpha=0.35)
        ax.legend(loc="lower left", fontsize=7.7)

    fig_conv.tight_layout()
    _save_png(fig_conv, "exp2_convergence_linf_l2.png")

    # 3. Scalar Centerline QoI Plateaus across all 9 presets
    fig_plat, axes_p = plt.subplots(1, 3, figsize=(15.4, 4.7))
    x_idx = np.arange(1, len(MESH_PRESET_ORDER) + 1)
    short_pnames = ["ext_c", "ex_c", "coarser", "coarse", "normal", "fine", "finer", "ex_f", "ext_f"]

    for cname, slabel, _ in EXP2_CASES:
        rep = reports[cname]
        col = CASE_COLORS[cname]
        mk = markers[cname]
        t_ctr = [e.T_center for e in rep.entries]
        t_max = [e.T_cl_max for e in rep.entries]
        t_avg = [e.T_cl_mean for e in rep.entries]

        axes_p[0].plot(x_idx, t_ctr, marker=mk, color=col, linewidth=1.9, label=slabel)
        axes_p[1].plot(x_idx, t_max, marker=mk, color=col, linewidth=1.9, label=slabel)
        axes_p[2].plot(x_idx, t_avg, marker=mk, color=col, linewidth=1.9, label=slabel)

        if rep.independent_preset:
            p_pos = MESH_PRESET_ORDER.index(rep.independent_preset) + 1
            ie = rep.entries[p_pos - 1]
            axes_p[0].plot(p_pos, ie.T_center, marker="*", markersize=13, color=col, markeredgecolor="black", zorder=8)
            axes_p[1].plot(p_pos, ie.T_cl_max, marker="*", markersize=13, color=col, markeredgecolor="black", zorder=8)
            axes_p[2].plot(p_pos, ie.T_cl_mean, marker="*", markersize=13, color=col, markeredgecolor="black", zorder=8)

    titles_p = [
        "(a) Plate Center Temperature T(Lx/2, Ly/2)",
        "(b) Centerline Peak Temperature T_cl,max",
        "(c) Line-Averaged Centerline Temperature T̄_cl",
    ]
    ylabels_p = ["T_center [°C]", "T_cl,max [°C]", "T̄_cl [°C]"]
    for ax, ttl, yl in zip(axes_p, titles_p, ylabels_p):
        ax.set_xticks(x_idx)
        ax.set_xticklabels(short_pnames, rotation=32, ha="right", fontsize=8.2)
        ax.set_title(ttl, fontsize=9.9, fontweight="bold")
        ax.set_ylabel(yl)
        ax.set_xlabel("COMSOL Mesh Preset m (★ = Indep. Preset)")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="best", fontsize=8.2)

    fig_plat.tight_layout()
    _save_png(fig_plat, "exp2_qoi_plateaus.png")

    # 4. Coarse-Grid Gaussian Source Aliasing Diagnostic (Setup H)
    cfg_h = configs["config_H_al_centerline_hotspot"]
    gs = cfg_h.heat_source.gaussian_sources[0]
    fig_alias, (ax_qsrc, ax_qpow) = plt.subplots(1, 2, figsize=(13.6, 4.8))

    x_cont = np.linspace(0.0, cfg_h.geometry.length_x, 500)
    q_cont = gs.amplitude * np.exp(-((x_cont - gs.x0) ** 2) / (2.0 * gs.sigma ** 2)) / 1e6
    ax_qsrc.plot(x_cont, q_cont, "k-", linewidth=2.3, label="Exact Centerline Source Q(x, Ly/2)")

    for p_name, col, ls, mk in (
        ("extremely_coarse", "#d62728", "--", "o"),
        ("coarser", "#ff7f0e", "-.", "s"),
        ("normal", "#2ca02c", "-", "^"),
    ):
        cfg_p = with_mesh_sensitivity(cfg_h, p_name)
        xp = np.linspace(0.0, cfg_h.geometry.length_x, cfg_p.grid.nx)
        qp = gs.amplitude * np.exp(-((xp - gs.x0) ** 2) / (2.0 * gs.sigma ** 2)) / 1e6
        ax_qsrc.plot(xp, qp, color=col, linestyle=ls, marker=mk, markersize=5.5, linewidth=1.6, label=f"{p_name} ({cfg_p.grid.nx}×{cfg_p.grid.ny})")

    ax_qsrc.axvspan(gs.x0 - gs.sigma, gs.x0 + gs.sigma, color="#fff59d", alpha=0.45, label="±1σ Core (2σ = 0.110 m)")
    ax_qsrc.set_title("(a) Centerline Gaussian Sampling vs Grid Spacing", fontsize=10.1, fontweight="bold")
    ax_qsrc.set_xlabel("x [m]")
    ax_qsrc.set_ylabel("Volumetric Source Q(x, Ly/2) [MW/m³]")
    ax_qsrc.grid(True, linestyle="--", alpha=0.35)
    ax_qsrc.legend(loc="upper right", fontsize=8.0)

    # Compute discrete 2D integrated source power and peak T across all 9 presets for Setup H
    q_powers_kw: list[float] = []
    t_peaks_h: list[float] = []
    h_ratios: list[float] = []
    for p_name in MESH_PRESET_ORDER:
        cfg_p = with_mesh_sensitivity(cfg_h, p_name)
        res_p = solve_steady_state_heat(cfg_p)
        q_powers_kw.append(float(res_p.source_heat_in) / 1000.0)
        h_ratios.append(max(res_p.dx, res_p.dy) / gs.sigma)
    for e in reports["config_H_al_centerline_hotspot"].entries:
        t_peaks_h.append(e.T_cl_max)

    q_exact_kw = float(
        solve_steady_state_heat(with_mesh_sensitivity(cfg_h, "extremely_fine")).source_heat_in
    ) / 1000.0

    ax_qpow_t = ax_qpow.twinx()
    l1 = ax_qpow.plot(
        x_idx,
        q_powers_kw,
        "s--",
        color="#6a1b9a",
        linewidth=1.9,
        markersize=6,
        label=r"Discrete Source Power $\dot{Q}_{\mathrm{source}}$ [kW/m]",
    )
    l2 = ax_qpow.axhline(
        q_exact_kw,
        color="#6a1b9a",
        linestyle=":",
        linewidth=1.3,
        label=rf"Converged $\dot{{Q}}_{{\mathrm{{source}}}}$ = {q_exact_kw:.2f} kW/m",
    )
    l3 = ax_qpow_t.plot(x_idx, t_peaks_h, "o-", color="#d62728", linewidth=2.1, markersize=6, label="Centerline Peak T_cl,max [°C]")

    ax_qpow.set_xticks(x_idx)
    ax_qpow.set_xticklabels(short_pnames, rotation=32, ha="right", fontsize=8.2)
    ax_qpow.set_xlabel("COMSOL Mesh Preset m")
    ax_qpow.set_ylabel(r"Integrated Source Power $\dot{Q}_{\mathrm{source}}$ [kW/m]", color="#6a1b9a")
    ax_qpow_t.set_ylabel("Centerline Peak Temperature T_cl,max [°C]", color="#d62728")
    ax_qpow.set_title("(b) Coarse-Grid Source Aliasing & Peak Overshoot", fontsize=10.1, fontweight="bold")
    ax_qpow.grid(True, linestyle="--", alpha=0.35)

    lines_all = l1 + [l2] + l3
    labels_all = [ln.get_label() for ln in lines_all]
    ax_qpow.legend(lines_all, labels_all, loc="upper right", fontsize=7.8)

    fig_alias.tight_layout()
    _save_png(fig_alias, "exp2_aliasing_setup_H.png")

    # 5. Computational Cost Scaling & Pareto Accuracy-vs-Nodes Frontier
    fig_cost, (ax_nodes, ax_pareto) = plt.subplots(1, 2, figsize=(13.6, 4.9))
    nodes_arr = [e.n_nodes for e in reports["config_F_al_smooth_bcs"].entries]
    ax_nodes_t = ax_nodes.twinx()
    b1 = ax_nodes.bar(x_idx - 0.18, nodes_arr, width=0.36, color="#90caf9", edgecolor="#1565c0", label="Total Grid Nodes N = Nx·Ny")

    mean_times = np.mean(
        [[e.solve_time_ms for e in reports[cname].entries] for cname, _, _ in EXP2_CASES],
        axis=0,
    )
    l_tm = ax_nodes_t.plot(x_idx + 0.10, mean_times, "o-", color="#b71c1c", linewidth=2.0, markersize=6, label="Mean Direct Solve Time [ms]")
    ax_nodes.set_yscale("log")
    ax_nodes_t.set_yscale("log")
    ax_nodes.set_xticks(x_idx)
    ax_nodes.set_xticklabels(short_pnames, rotation=32, ha="right", fontsize=8.2)
    ax_nodes.set_xlabel("COMSOL Mesh Preset m")
    ax_nodes.set_ylabel("Total Grid Nodes N (log scale)", color="#1565c0")
    ax_nodes_t.set_ylabel("Wall-Clock Solve Time [ms] (log scale)", color="#b71c1c")
    ax_nodes.set_title("(a) Structured Grid Size & SuperLU Solve Time", fontsize=10.1, fontweight="bold")
    ax_nodes.grid(True, which="both", linestyle="--", alpha=0.30)

    # Pareto frontier: e_ref_linf vs Nodes N
    for cname, slabel, sub in EXP2_CASES:
        rep = reports[cname]
        col = CASE_COLORS[cname]
        mk = markers[cname]
        n_nr = [e.n_nodes for e in rep.entries[:-1]]
        e_nr = [max(e.err_ref_cl_linf, 1e-5) for e in rep.entries[:-1]]
        ax_pareto.loglog(n_nr, e_nr, marker=mk, color=col, linewidth=2.0, markersize=6, label=f"{slabel}: {sub}")
        if rep.independent_preset and rep.independent_preset != "extremely_fine":
            ie = next(e for e in rep.entries if e.sensitivity == rep.independent_preset)
            ax_pareto.plot(ie.n_nodes, ie.err_ref_cl_linf, marker="*", markersize=15, color=col, markeredgecolor="black", zorder=9)
            ax_pareto.annotate(
                f"{slabel}: {ie.sensitivity}\n({ie.n_nodes} nodes)",
                xy=(ie.n_nodes, ie.err_ref_cl_linf),
                xytext=(ie.n_nodes * 1.25, ie.err_ref_cl_linf * 1.9),
                fontsize=7.8,
                fontweight="bold",
                color=col,
                arrowprops={"arrowstyle": "->", "color": col, "lw": 1.2},
            )

    ax_pareto.axhline(TOLERANCE_PCT, color="#b71c1c", linestyle="-.", linewidth=1.5, label="0.1% Independence Threshold")
    ax_pareto.set_xlabel("Total Grid Nodes N = Nx·Ny (computational cost →)")
    ax_pareto.set_ylabel("Centerline Relative L_∞ Error e_ref,∞ [%]")
    ax_pareto.set_title("(b) Accuracy vs. Node Count Pareto Frontier", fontsize=10.1, fontweight="bold")
    ax_pareto.grid(True, which="both", linestyle="--", alpha=0.35)
    ax_pareto.legend(loc="upper right", fontsize=8.0)

    fig_cost.tight_layout()
    _save_png(fig_cost, "exp2_cost_vs_accuracy.png")

    return {
        "aliasing_setup_H": {
            "presets": list(MESH_PRESET_ORDER),
            "h_over_sigma": h_ratios,
            "q_source_kw_per_m": q_powers_kw,
            "t_cl_max_degC": t_peaks_h,
        }
    }


def build_overleaf_zip() -> None:
    """Package `main.tex`, `references.bib`, and `figures/*.png` into `overleaf_upload_exp2.zip`."""
    tex_path = REPORT_DIR / "main.tex"
    bib_path = REPORT_DIR / "references.bib"
    if not tex_path.is_file() or not bib_path.is_file():
        return
    with zipfile.ZipFile(OVERLEAF_ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(tex_path, arcname="main.tex")
        zf.write(bib_path, arcname="references.bib")
        for png in sorted(FIGURES_DIR.glob("*.png")):
            zf.write(png, arcname=f"figures/{png.name}")


def main() -> None:
    configs: dict[str, SimulationConfig] = {}
    reports: dict[str, CenterlineStudyReport] = {}
    cases_payload: dict[str, object] = {}

    for cname, slabel, sub in EXP2_CASES:
        cfg = load_config(REPO_ROOT / "configs" / f"{cname}.yaml")
        rep = run_centerline_mesh_study(cfg, tolerance_pct=TOLERANCE_PCT, config_name=cname)
        configs[cname] = cfg
        reports[cname] = rep
        cases_payload[cname] = generate_per_case_figures(cname, slabel, sub, cfg, rep)

    comp_payload = generate_comparative_figures(configs, reports)

    metrics = {
        "tolerance_pct": TOLERANCE_PCT,
        "cases": cases_payload,
        "comparative": comp_payload,
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    build_overleaf_zip()
    png_count = len(list(FIGURES_DIR.glob("*.png")))
    print(f"Generated {png_count} PNG figures in {FIGURES_DIR} and metrics at {METRICS_PATH}.")


if __name__ == "__main__":
    main()

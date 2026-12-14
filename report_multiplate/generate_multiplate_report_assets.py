"""Reproducible generator for all figures and exact metrics in `report_multiplate/`.

Usage:
    python report_multiplate/generate_multiplate_report_assets.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import (
    SimulationConfig,
    extract_horizontal_slice,
    extract_vertical_slice,
    load_config,
    parse_config,
    resolve_cross_sections,
    solve_steady_state_heat,
    with_mesh_resolution,
)
from src.heat_solver import _integrate_trapezoid

REPORT_DIR = Path(__file__).resolve().parent
FIGURES_DIR = REPORT_DIR / "figures"
METRICS_PATH = REPORT_DIR / "generated_metrics.json"
REPORT_DPI = 220

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "axes.edgecolor": "#333333",
    }
)


def _save_png(fig: plt.Figure, filename: str) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIGURES_DIR / filename
    fig.savefig(out_path, dpi=REPORT_DPI, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)
    return out_path


def _area_mean_temperature(res, cfg: SimulationConfig) -> float:
    t_int_x = np.array(
        [_integrate_trapezoid(res.T[j, :], res.x) for j in range(cfg.grid.nz)],
        dtype=np.float64,
    )
    return float(
        _integrate_trapezoid(t_int_x, res.z)
        / (cfg.geometry.length_x * cfg.geometry.length_z)
    )


def _draw_interfaces(ax, cfg: SimulationConfig, res, *, show_labels: bool = True) -> None:
    for z_int in res.interface_z:
        ax.axhline(z_int, color="white", linewidth=2.6, alpha=0.88, zorder=4)
        ax.axhline(z_int, color="black", linestyle="--", linewidth=1.2, alpha=0.95, zorder=5)
    if show_labels and len(res.layer_names) > 1:
        x_pos = 0.025 * cfg.geometry.length_x
        for plate, (z_bot, z_top) in zip(cfg.resolved_plates, res.layer_bounds_z):
            ax.text(
                x_pos,
                0.5 * (z_bot + z_top),
                f"{plate.material.name} (k={plate.material.thermal_conductivity:g})",
                fontsize=7.8,
                color="white",
                va="center",
                ha="left",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="black", alpha=0.58, edgecolor="none"),
                zorder=6,
            )


def generate_interface_stencil_figure() -> Path:
    """Figure 1: Dual control volume at connection node (i, j) + 1D slope-kink schematic."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.0, 6.2), dpi=REPORT_DPI, gridspec_kw={"width_ratios": [1.45, 1.0]}
    )

    dx, dz1, dz2 = 1.6, 1.15, 1.45
    xi, zj = 0.0, 0.0
    x_left, x_right = -2.35, 2.55
    z_bot, z_top = -1.65, 2.00

    ax1.add_patch(patches.Rectangle((x_left, z_bot), x_right - x_left, zj - z_bot, facecolor="#fce8d5", edgecolor="none", zorder=0))
    ax1.add_patch(patches.Rectangle((x_left, zj), x_right - x_left, z_top - zj, facecolor="#dbeeff", edgecolor="none", zorder=0))

    for xv in (xi - dx, xi, xi + dx):
        ax1.plot([xv, xv], [z_bot, z_top], color="#999999", linestyle=":", linewidth=1.0, zorder=1)
    for zv in (zj - dz1, zj + dz2):
        ax1.plot([x_left, x_right], [zv, zv], color="#999999", linestyle=":", linewidth=1.0, zorder=1)

    ax1.plot([x_left, x_right], [zj, zj], color="#222222", linewidth=2.3, zorder=2)

    ax1.add_patch(patches.Rectangle((xi - dx / 2, zj - dz1 / 2), dx, dz1 / 2, facecolor="#f5b971", alpha=0.55, edgecolor="none", zorder=2))
    ax1.add_patch(patches.Rectangle((xi - dx / 2, zj), dx, dz2 / 2, facecolor="#7fb3e6", alpha=0.55, edgecolor="none", zorder=2))
    ax1.add_patch(patches.Rectangle((xi - dx / 2, zj - dz1 / 2), dx, (dz1 + dz2) / 2, facecolor="none", edgecolor="#1b4f72", linestyle="--", linewidth=2.0, zorder=4))

    ax1.plot([xi - dx, xi + dx], [zj, zj], color="#444444", linewidth=1.3, zorder=3)
    ax1.plot([xi, xi], [zj - dz1, zj + dz2], color="#444444", linewidth=1.3, zorder=3)

    for nx_, nz_, lbl, offset, ha in [
        (xi - dx, zj, r"$T_{i-1,\,j}$", (0, 14), "center"),
        (xi + dx, zj, r"$T_{i+1,\,j}$", (0, 14), "center"),
        (xi, zj - dz1, r"$T_{i,\,j-1}$", (12, -2), "left"),
        (xi, zj + dz2, r"$T_{i,\,j+1}$", (12, 2), "left"),
    ]:
        ax1.scatter([nx_], [nz_], s=70, facecolor="white", edgecolor="#222222", linewidth=1.8, zorder=6)
        ax1.annotate(lbl, xy=(nx_, nz_), xytext=offset, textcoords="offset points", fontsize=10.2, fontweight="bold", color="#222222", ha=ha, va="center", zorder=7)

    ax1.scatter([xi], [zj], s=110, facecolor="#c0392b", edgecolor="white", linewidth=1.8, zorder=7)
    ax1.annotate(r"$T_{i,j}$", xy=(xi, zj), xytext=(10, 11), textcoords="offset points", fontsize=11.2, fontweight="bold", color="#922b21", zorder=8)

    arrow_kw = dict(arrowstyle="-|>,head_length=0.55,head_width=0.32", color="#b03a2e", lw=2.0, zorder=6)
    ax1.annotate("", xy=(xi - dx / 2 - 0.38, zj - 0.12), xytext=(xi - dx / 2 + 0.18, zj - 0.12), arrowprops=arrow_kw)
    ax1.text(xi - dx / 2 - 0.45, zj - 0.46, r"$F_W = c_W (T_{i,j} - T_{i-1,j})$", fontsize=8.4, color="#78281f", ha="center", va="top", bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#c0392b", alpha=0.92), zorder=8)

    ax1.annotate("", xy=(xi + dx / 2 + 0.38, zj - 0.12), xytext=(xi + dx / 2 - 0.18, zj - 0.12), arrowprops=arrow_kw)
    ax1.text(xi + dx / 2 + 0.48, zj - 0.46, r"$F_E = c_E (T_{i,j} - T_{i+1,j})$", fontsize=8.4, color="#78281f", ha="center", va="top", bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#c0392b", alpha=0.92), zorder=8)

    ax1.annotate("", xy=(xi - 0.14, zj - dz1 / 2 - 0.32), xytext=(xi - 0.14, zj - dz1 / 2 + 0.18), arrowprops=arrow_kw)
    ax1.text(xi - 0.25, zj - dz1 / 2 - 0.48, r"$F_S = k_1 \frac{\Delta x}{\Delta z_1}(T_{i,j} - T_{i,j-1})$", fontsize=8.6, color="#78281f", ha="right", va="center", bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#c0392b", alpha=0.92), zorder=8)

    ax1.annotate("", xy=(xi - 0.14, zj + dz2 / 2 + 0.32), xytext=(xi - 0.14, zj + dz2 / 2 - 0.18), arrowprops=arrow_kw)
    ax1.text(xi - 0.25, zj + dz2 / 2 + 0.48, r"$F_N = k_2 \frac{\Delta x}{\Delta z_2}(T_{i,j} - T_{i,j+1})$", fontsize=8.6, color="#78281f", ha="right", va="center", bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#c0392b", alpha=0.92), zorder=8)

    dim_kw = dict(arrowstyle="<->", color="#2c3e50", lw=1.2)
    ax1.annotate("", xy=(xi - dx / 2, z_top - 0.18), xytext=(xi + dx / 2, z_top - 0.18), arrowprops=dim_kw)
    ax1.text(xi, z_top - 0.12, r"$\Delta x$", fontsize=9.6, ha="center", va="bottom", color="#2c3e50")

    x_dim_cv = xi + dx / 2 + 0.12
    ax1.annotate("", xy=(x_dim_cv, zj), xytext=(x_dim_cv, zj + dz2 / 2), arrowprops=dim_kw)
    ax1.text(x_dim_cv + 0.08, zj + dz2 / 4, r"$\frac{\Delta z_2}{2}$", fontsize=9.4, ha="left", va="center", color="#2c3e50")
    ax1.annotate("", xy=(x_dim_cv, zj - dz1 / 2), xytext=(x_dim_cv, zj), arrowprops=dim_kw)
    ax1.text(x_dim_cv + 0.08, zj - dz1 / 4, r"$\frac{\Delta z_1}{2}$", fontsize=9.4, ha="left", va="center", color="#2c3e50")

    x_dim_full = 2.15
    ax1.annotate("", xy=(x_dim_full, zj), xytext=(x_dim_full, zj + dz2), arrowprops=dim_kw)
    ax1.text(x_dim_full + 0.08, zj + dz2 / 2, r"$\Delta z_2$", fontsize=9.6, ha="left", va="center", color="#2c3e50")
    ax1.annotate("", xy=(x_dim_full, zj - dz1), xytext=(x_dim_full, zj), arrowprops=dim_kw)
    ax1.text(x_dim_full + 0.08, zj - dz1 / 2, r"$\Delta z_1$", fontsize=9.6, ha="left", va="center", color="#2c3e50")

    ax1.text(x_left + 0.10, z_top - 0.14, "Plate 2 (Upper)\n" + r"Conductivity $k_2$, Source $Q^+$", fontsize=9.0, fontweight="bold", color="#154360", va="top", ha="left")
    ax1.text(x_left + 0.10, z_bot + 0.10, "Plate 1 (Lower)\n" + r"Conductivity $k_1$, Source $Q^-$", fontsize=9.0, fontweight="bold", color="#7e3f12", va="bottom", ha="left")
    ax1.annotate(
        r"Interface $z = z_{\mathrm{int}}$",
        xy=(x_left + 0.36, zj),
        xytext=(x_left + 0.10, zj + 0.52),
        fontsize=8.6,
        fontweight="bold",
        color="#222222",
        ha="left",
        va="bottom",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#444444", alpha=0.92),
        arrowprops=dict(arrowstyle="->", color="#222222", lw=1.3),
        zorder=8,
    )
    ax1.text(xi - dx / 2 + 0.06, zj + dz2 / 2 - 0.08, r"$\Omega_{i,j}$", fontsize=9.5, fontweight="bold", color="#1b4f72", ha="left", va="top")

    ax1.set_xlim(x_left, x_right)
    ax1.set_ylim(z_bot, z_top)
    ax1.set_aspect("equal")
    ax1.set_xlabel("Horizontal coordinate $x$", fontsize=10.2)
    ax1.set_ylabel("Vertical coordinate $z$", fontsize=10.2)
    ax1.set_xticks([xi - dx, xi, xi + dx])
    ax1.set_xticklabels([r"$x_{i-1}$", r"$x_i$", r"$x_{i+1}$"], fontsize=9.4)
    ax1.set_yticks([zj - dz1, zj, zj + dz2])
    ax1.set_yticklabels([r"$z_{j-1}$", r"$z_j = z_{\mathrm{int}}$", r"$z_{j+1}$"], fontsize=9.4)
    ax1.set_title("(a) Dual Control Volume at Connection Node $(i, j)$", fontsize=11.0, fontweight="bold", pad=10)

    # Panel (b): 1D vertical profile kink
    H1, H2 = 0.30, 0.30
    k1_v, k2_v = 160.0, 25.0
    T_bot, T_top = 120.0, 20.0
    T_int_v = T_bot - ((H1 / k1_v) / (H1 / k1_v + H2 / k2_v)) * (T_bot - T_top)
    z1 = np.linspace(0.0, H1, 40)
    z2 = np.linspace(H1, H1 + H2, 40)
    T1 = T_bot + (T_int_v - T_bot) * (z1 / H1)
    T2 = T_int_v + (T_top - T_int_v) * ((z2 - H1) / H2)

    ax2.axhspan(0.0, H1, facecolor="#fce8d5", alpha=0.85, zorder=0)
    ax2.axhspan(H1, H1 + H2, facecolor="#dbeeff", alpha=0.85, zorder=0)
    ax2.axhline(H1, color="#222222", linewidth=2.0, zorder=2)
    ax2.plot(T1, z1, color="#b95a00", linewidth=3.0, label=r"Plate 1 (high $k_1$)", zorder=4)
    ax2.plot(T2, z2, color="#1b4f72", linewidth=3.0, label=r"Plate 2 (low $k_2$)", zorder=4)
    ax2.scatter([T_int_v], [H1], s=100, facecolor="#c0392b", edgecolor="white", linewidth=1.8, zorder=6)
    ax2.annotate(
        "Shared Interface Node\n" + r"$T^- = T^+ = T_{\mathrm{int}}$",
        xy=(T_int_v, H1),
        xytext=(T_int_v - 46, H1 - 0.09),
        fontsize=8.8,
        fontweight="bold",
        color="#922b21",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#c0392b", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.6, connectionstyle="arc3,rad=0.15"),
        zorder=7,
    )
    ax2.text(48, 0.11, "High $k_1$:\nSmall $|\\partial T/\\partial z|$", fontsize=8.8, color="#7e3f12", fontweight="bold", ha="center", bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor="#d38b47", alpha=0.9))
    ax2.text(86, 0.47, "Low $k_2$:\nSteep $|\\partial T/\\partial z|$", fontsize=8.8, color="#154360", fontweight="bold", ha="center", bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor="#5499c7", alpha=0.9))
    ax2.set_xlim(10, 130)
    ax2.set_ylim(0.0, H1 + H2)
    ax2.grid(True, linestyle="--", alpha=0.45)
    ax2.set_xlabel("Temperature $T(z)$ [°C]", fontsize=10.2)
    ax2.set_ylabel("Vertical coordinate $z$ [m]", fontsize=10.2)
    ax2.set_yticks([0.0, H1, H1 + H2])
    ax2.set_yticklabels(["0 (Bottom)", r"$z_{\mathrm{int}}$", r"$L_z$ (Top)"], fontsize=9.4)
    ax2.set_title("(b) Continuous $T$ & Flux-Conserving Slope Kink", fontsize=11.0, fontweight="bold", pad=10)
    ax2.legend(loc="lower left", fontsize=8.6, framealpha=0.92)

    fig.tight_layout()
    return _save_png(fig, "interface_node_stencil.png")


def generate_domain_schematics(cfg_i: SimulationConfig, cfg_j: SimulationConfig) -> Path:
    """Figure 2: Annotated physical domain schematics for Case I (2-plate) and Case J (3-plate)."""
    fig, (ax_i, ax_j) = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=REPORT_DPI)

    plate_colors = {
        "Copper C110": "#f3c19d",
        "Stainless Steel 304": "#cfd8dc",
        "Aluminum 6061": "#bbdefb",
    }

    for ax, cfg, title in [
        (ax_i, cfg_i, "Case I: 2-Plate Vertical Composite (Cu + SS304)"),
        (ax_j, cfg_j, "Case J: 3-Plate Composite + Per-Layer BCs & Hotspot"),
    ]:
        Lx, Lz = cfg.geometry.length_x, cfg.geometry.length_z
        z0 = 0.0
        for plate in cfg.resolved_plates:
            z1 = z0 + plate.length_z
            fc = plate_colors.get(plate.material.name, "#e0e0e0")
            ax.add_patch(patches.Rectangle((0.0, z0), Lx, plate.length_z, facecolor=fc, edgecolor="#222222", linewidth=1.4, zorder=1))
            ax.text(
                0.5 * Lx,
                0.5 * (z0 + z1),
                f"{plate.name}\n$k = {plate.material.thermal_conductivity:g}$ W/(m·K), $H = {plate.length_z:.2f}$ m",
                ha="center",
                va="center",
                fontsize=8.3,
                fontweight="bold",
                color="#1a1a1a",
                zorder=4,
            )
            # Highlight per-plate side overrides
            if plate.left_bc is not None:
                ax.plot([0.0, 0.0], [z0, z1], color="#c62828", linewidth=4.5, zorder=5)
                ax.text(-0.03, 0.5 * (z0 + z1), f"Left:\n$T={plate.left_bc.value:g}$°C", ha="right", va="center", fontsize=7.8, color="#b71c1c", fontweight="bold")
            if plate.right_bc is not None:
                ax.plot([Lx, Lx], [z0, z1], color="#1565c0", linewidth=4.5, zorder=5)
                ax.text(Lx + 0.03, 0.5 * (z0 + z1), f"Right:\n$T={plate.right_bc.value:g}$°C", ha="left", va="center", fontsize=7.8, color="#0d47a1", fontweight="bold")
            z0 = z1

        # Gaussian hotspot marker if present
        for src in cfg.heat_source.gaussian_sources:
            circ = patches.Circle((src.x0, src.z0), radius=src.sigma, facecolor="#ff5722", alpha=0.35, edgecolor="#bf360c", linewidth=1.5, linestyle="--", zorder=3)
            ax.add_patch(circ)
            ax.scatter([src.x0], [src.z0], color="#bf360c", s=38, zorder=5)
            ax.annotate(
                f"Gaussian Hotspot\n$A_g={src.amplitude/1e6:.1f}$ MW/m³, $\\sigma={src.sigma}$ m",
                xy=(src.x0, src.z0),
                xytext=(src.x0 + 0.14, src.z0 + 0.04),
                fontsize=7.4,
                color="#bf360c",
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#bf360c", alpha=0.9),
                arrowprops=dict(arrowstyle="->", color="#bf360c", lw=1.2),
                zorder=6,
            )

        # Top & bottom BC annotations
        bc = cfg.boundary_conditions
        top_lbl = f"Top ($z={Lz:.2f}$ m): $T = {bc.top.value:g}$ °C" if bc.top.type == "dirichlet" else f"Top: $q_{{in}} = {bc.top.value:g}$ W/m²"
        bot_lbl = f"Bottom ($z=0$): $T = {bc.bottom.value:g}$ °C" if bc.bottom.type == "dirichlet" else f"Bottom ($z=0$): $q_{{in}} = +{bc.bottom.value:g}$ W/m²"
        ax.text(0.5 * Lx, Lz + 0.04, top_lbl, ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#0d47a1")
        ax.text(0.5 * Lx, -0.05, bot_lbl, ha="center", va="top", fontsize=8.4, fontweight="bold", color="#b71c1c")

        if not any(p.left_bc is not None for p in cfg.resolved_plates):
            ax.text(-0.03, 0.5 * Lz, "Left:\nInsulated\n($q_{in}=0$)", ha="right", va="center", fontsize=7.8, color="#444444")
        if not any(p.right_bc is not None for p in cfg.resolved_plates):
            ax.text(Lx + 0.03, 0.5 * Lz, "Right:\nInsulated\n($q_{in}=0$)", ha="left", va="center", fontsize=7.8, color="#444444")

        ax.set_xlim(-0.24, Lx + 0.24)
        ax.set_ylim(-0.14, Lz + 0.14)
        ax.set_aspect("equal")
        ax.set_xlabel("x [m]", fontsize=9.8)
        ax.set_ylabel("z [m]", fontsize=9.8)
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=10)

    fig.tight_layout()
    return _save_png(fig, "multiplate_domains.png")


def generate_case_field_and_flux(cfg: SimulationConfig, res, filename: str, title_prefix: str) -> Path:
    """2-panel figure: (a) 2D temperature field with isotherms & interfaces, (b) heat flux vectors & |q|."""
    unit = cfg.visualization.temperature_unit
    stride = cfg.visualization.quiver_stride
    fig, (ax_t, ax_q) = plt.subplots(1, 2, figsize=(13.2, 4.7), dpi=REPORT_DPI)

    cf = ax_t.contourf(res.X, res.Z, res.T, levels=20, cmap=cfg.visualization.colormap)
    cs = ax_t.contour(res.X, res.Z, res.T, levels=10, colors="white", linewidths=0.7, alpha=0.78)
    ax_t.clabel(cs, inline=True, fontsize=7.5, fmt="%.1f")
    _draw_interfaces(ax_t, cfg, res, show_labels=True)
    fig.colorbar(cf, ax=ax_t, pad=0.03, label=f"Temperature [{unit}]")
    ax_t.set_aspect("equal")
    ax_t.set_xlabel("x [m]")
    ax_t.set_ylabel("z [m]")
    ax_t.set_title(f"{title_prefix} — 2D Temperature Field (XZ)", fontsize=10.4, fontweight="bold")

    im_q = ax_q.pcolormesh(res.X, res.Z, res.q_mag, shading="auto", cmap="viridis")
    ax_q.quiver(
        res.X[::stride, ::stride],
        res.Z[::stride, ::stride],
        res.qx[::stride, ::stride],
        res.qz[::stride, ::stride],
        color="white",
        alpha=0.82,
        pivot="mid",
    )
    _draw_interfaces(ax_q, cfg, res, show_labels=False)
    fig.colorbar(im_q, ax=ax_q, pad=0.03, label="Heat Flux Magnitude |q| [W/m²]")
    ax_q.set_aspect("equal")
    ax_q.set_xlabel("x [m]")
    ax_q.set_ylabel("z [m]")
    ax_q.set_title(f"{title_prefix} — Heat Flux Magnitude & Vectors", fontsize=10.4, fontweight="bold")

    fig.tight_layout()
    return _save_png(fig, filename)


def generate_case_cross_sections(
    cfg: SimulationConfig,
    res,
    filename: str,
    title_prefix: str,
    *,
    analytical_z_profile: tuple[np.ndarray, np.ndarray] | None = None,
) -> Path:
    """3-panel selectable cross-section figure matching steady_state_heat_2d.ipynb Visualization 4."""
    unit = cfg.visualization.temperature_unit
    x_slices, z_slices = resolve_cross_sections(cfg)
    horiz_palette = ["#0097a7", "#0288d1", "#7b1fa2"]
    vert_palette = ["#2e7d32", "#ef6c00", "#c62828"]

    fig, (ax_map, ax_hx, ax_vz) = plt.subplots(
        1, 3, figsize=(15.4, 4.4), dpi=REPORT_DPI, gridspec_kw={"width_ratios": [1.3, 1.0, 1.0]}
    )

    im_map = ax_map.pcolormesh(res.X, res.Z, res.T, shading="auto", cmap=cfg.visualization.colormap)
    _draw_interfaces(ax_map, cfg, res, show_labels=False)
    for idx, z_loc in enumerate(z_slices):
        col = horiz_palette[idx % len(horiz_palette)]
        ax_map.axhline(z_loc, color="white", linewidth=2.8, alpha=0.8)
        ax_map.axhline(z_loc, color=col, linestyle="--", linewidth=1.8, label=f"z = {z_loc:.2f} m")
    for idx, x_loc in enumerate(x_slices):
        col = vert_palette[idx % len(vert_palette)]
        ax_map.axvline(x_loc, color="white", linewidth=2.8, alpha=0.8)
        ax_map.axvline(x_loc, color=col, linestyle="-.", linewidth=1.8, label=f"x = {x_loc:.2f} m")
    fig.colorbar(im_map, ax=ax_map, fraction=0.046, pad=0.04, label=f"T [{unit}]")
    ax_map.set_aspect("equal")
    ax_map.set_xlabel("x [m]")
    ax_map.set_ylabel("z [m]")
    ax_map.set_title(f"{title_prefix} — Slice Locations", fontsize=10.0, fontweight="bold")
    ax_map.legend(loc="upper right", fontsize=7.4, framealpha=0.92)

    h_arrs = []
    for idx, z_loc in enumerate(z_slices):
        col = horiz_palette[idx % len(horiz_palette)]
        t_hx = extract_horizontal_slice(res, z_loc)
        h_arrs.append(t_hx)
        ax_hx.plot(res.x, t_hx, linewidth=2.1, color=col, label=f"z = {z_loc:.2f} m")
    ax_hx.grid(True, linestyle="--", alpha=0.45)
    ax_hx.set_xlabel("x [m]")
    ax_hx.set_ylabel(f"Temperature [{unit}]")
    ax_hx.set_title("Horizontal Cross-Sections T(x, z_s)", fontsize=10.0, fontweight="bold")
    ax_hx.legend(fontsize=7.8, loc="best")

    for idx, x_loc in enumerate(x_slices):
        col = vert_palette[idx % len(vert_palette)]
        t_vz = extract_vertical_slice(res, x_loc)
        ax_vz.plot(res.z, t_vz, linewidth=2.2, color=col, label=f"FVM x = {x_loc:.2f} m")
    if analytical_z_profile is not None:
        ax_vz.plot(analytical_z_profile[0], analytical_z_profile[1], "k:", linewidth=1.8, label="Exact Analytical")
    for z_int in res.interface_z:
        ax_vz.axvline(z_int, color="black", linestyle="--", linewidth=1.2, alpha=0.75, label=f"Interface z={z_int:.2f} m")
    ax_vz.grid(True, linestyle="--", alpha=0.45)
    ax_vz.set_xlabel("z [m]")
    ax_vz.set_ylabel(f"Temperature [{unit}]")
    ax_vz.set_title("Vertical Cross-Sections T(x_s, z)", fontsize=10.0, fontweight="bold")
    ax_vz.legend(fontsize=7.6, loc="best")

    fig.tight_layout()
    return _save_png(fig, filename)


def run_analytical_benchmarks() -> tuple[dict[str, Any], Path]:
    """Run 3 analytical multi-plate benchmarks and generate verification figure."""
    metrics: dict[str, Any] = {}

    # Benchmark 1: 2-plate non-uniform dz (H1=0.25, H2=0.35, dz=0.02 -> dz1 != dz2)
    H1, H2, k1, k2, T_B, T_T = 0.25, 0.35, 401.0, 16.2, 120.0, 20.0
    cfg_b1 = parse_config(
        {
            "geometry": {"length_x": 1.0},
            "plates": [
                {"name": "Cu", "length_z": H1, "material": {"name": "Copper C110", "thermal_conductivity": k1}},
                {"name": "SS", "length_z": H2, "material": {"name": "Stainless Steel 304", "thermal_conductivity": k2}},
            ],
            "mesh": {"dx": 0.05, "dz": 0.02},
            "boundary_conditions": {
                "left": {"type": "neumann", "value": 0.0},
                "right": {"type": "neumann", "value": 0.0},
                "bottom": {"type": "dirichlet", "value": T_B},
                "top": {"type": "dirichlet", "value": T_T},
            },
        }
    )
    res_b1 = solve_steady_state_heat(cfg_b1)
    q_b1 = (T_B - T_T) / (H1 / k1 + H2 / k2)
    t_int_b1 = T_B - q_b1 * (H1 / k1)
    T_ex_b1 = np.where(res_b1.Z <= H1 + 1e-12, T_B - (q_b1 / k1) * res_b1.Z, t_int_b1 - (q_b1 / k2) * (res_b1.Z - H1))
    metrics["bench_2plate_nonuniform_dz"] = {
        "dz_layers_m": list(res_b1.dz_layers),
        "T_int_exact_C": float(t_int_b1),
        "q_z_exact_W_per_m2": float(q_b1),
        "T_max_abs_err_C": float(np.max(np.abs(res_b1.T - T_ex_b1))),
        "qz_max_rel_err": float(np.max(np.abs(res_b1.qz - q_b1)) / abs(q_b1)),
        "energy_balance_W_per_m": float(res_b1.energy_balance),
    }

    # Benchmark 2: 3-plate series (H = 0.20, 0.15, 0.25; Cu / SS / Al)
    H3 = (0.20, 0.15, 0.25)
    K3 = (401.0, 16.2, 167.0)
    TB3, TT3 = 150.0, 30.0
    cfg_b2 = parse_config(
        {
            "geometry": {"length_x": 0.8},
            "plates": [
                {"name": f"P{i+1}", "length_z": h, "material": {"name": f"M{i+1}", "thermal_conductivity": k}}
                for i, (h, k) in enumerate(zip(H3, K3))
            ],
            "mesh": {"dx": 0.04, "dz": 0.02},
            "boundary_conditions": {
                "left": {"type": "neumann", "value": 0.0},
                "right": {"type": "neumann", "value": 0.0},
                "bottom": {"type": "dirichlet", "value": TB3},
                "top": {"type": "dirichlet", "value": TT3},
            },
        }
    )
    res_b2 = solve_steady_state_heat(cfg_b2)
    R3 = [h / k for h, k in zip(H3, K3)]
    q_b2 = (TB3 - TT3) / sum(R3)
    T1_b2 = TB3 - q_b2 * R3[0]
    T2_b2 = T1_b2 - q_b2 * R3[1]
    z1_b2, z2_b2 = H3[0], H3[0] + H3[1]
    T_ex_b2 = np.where(
        res_b2.Z <= z1_b2 + 1e-12,
        TB3 - (q_b2 / K3[0]) * res_b2.Z,
        np.where(
            res_b2.Z <= z2_b2 + 1e-12,
            T1_b2 - (q_b2 / K3[1]) * (res_b2.Z - z1_b2),
            T2_b2 - (q_b2 / K3[2]) * (res_b2.Z - z2_b2),
        ),
    )
    metrics["bench_3plate_series"] = {
        "T_int1_exact_C": float(T1_b2),
        "T_int2_exact_C": float(T2_b2),
        "q_z_exact_W_per_m2": float(q_b2),
        "T_max_abs_err_C": float(np.max(np.abs(res_b2.T - T_ex_b2))),
        "qz_max_rel_err": float(np.max(np.abs(res_b2.qz - q_b2)) / abs(q_b2)),
        "energy_balance_W_per_m": float(res_b2.energy_balance),
    }

    # Benchmark 3: 2-plate horizontal parallel conduction
    cfg_b3 = parse_config(
        {
            "geometry": {"length_x": 1.0},
            "plates": [
                {"name": "Cu", "length_z": 0.30, "material": {"name": "Copper C110", "thermal_conductivity": 401.0}},
                {"name": "SS", "length_z": 0.30, "material": {"name": "Stainless Steel 304", "thermal_conductivity": 16.2}},
            ],
            "mesh": {"dx": 0.05, "dz": 0.05},
            "boundary_conditions": {
                "left": {"type": "dirichlet", "value": 100.0},
                "right": {"type": "dirichlet", "value": 20.0},
                "bottom": {"type": "neumann", "value": 0.0},
                "top": {"type": "neumann", "value": 0.0},
            },
        }
    )
    res_b3 = solve_steady_state_heat(cfg_b3)
    T_ex_b3 = 100.0 - 80.0 * res_b3.X
    qx1_ex, qx2_ex = 401.0 * 80.0, 16.2 * 80.0
    metrics["bench_2plate_parallel"] = {
        "T_max_abs_err_C": float(np.max(np.abs(res_b3.T - T_ex_b3))),
        "qx_layer1_exact_W_per_m2": qx1_ex,
        "qx_layer2_exact_W_per_m2": qx2_ex,
        "qx_layer1_max_err_W_per_m2": float(np.max(np.abs(res_b3.qx[1:5, :] - qx1_ex))),
        "qx_layer2_max_err_W_per_m2": float(np.max(np.abs(res_b3.qx[7:12, :] - qx2_ex))),
        "energy_balance_W_per_m": float(res_b3.energy_balance),
    }

    # Plot analytical benchmarks
    fig, (ax_ser, ax_par) = plt.subplots(1, 2, figsize=(13.2, 4.7), dpi=REPORT_DPI)

    ax_ser.plot(res_b1.z, T_ex_b1[:, 0], "k-", linewidth=2.2, label="2-Plate Exact ($H_1=0.25, H_2=0.35$)")
    ax_ser.plot(res_b1.z[::2], res_b1.T[::2, 0], "ro", markersize=5.2, markerfacecolor="none", label="2-Plate FVM (non-uniform $\\Delta z$)")
    ax_ser.plot(res_b2.z, T_ex_b2[:, 0], "b-", linewidth=2.2, label="3-Plate Exact (Cu / SS304 / Al6061)")
    ax_ser.plot(res_b2.z[::2], res_b2.T[::2, 0], "gs", markersize=4.8, markerfacecolor="none", label="3-Plate FVM")
    ax_ser.axvline(0.25, color="#c0392b", linestyle=":", linewidth=1.2, alpha=0.7)
    ax_ser.axvline(0.20, color="#1565c0", linestyle="--", linewidth=1.1, alpha=0.65)
    ax_ser.axvline(0.35, color="#1565c0", linestyle="--", linewidth=1.1, alpha=0.65)
    ax_ser.grid(True, linestyle="--", alpha=0.45)
    ax_ser.set_xlabel("Vertical coordinate z [m]")
    ax_ser.set_ylabel("Temperature T(z) [°C]")
    ax_ser.set_title("(a) 1D Vertical Series Benchmarks (Machine-Precision Match)", fontsize=10.2, fontweight="bold")
    ax_ser.legend(fontsize=7.8, loc="lower left")

    # Parallel conduction: plot q_x(0.5, z) across z showing exact 24.75x jump at z = 0.30 m
    mid_x_b3 = res_b3.x.size // 2
    ax_par.step(res_b3.z, res_b3.qx[:, mid_x_b3] / 1000.0, where="mid", color="#1b4f72", linewidth=2.4, label="FVM $q_x(0.5, z)$")
    ax_par.axhline(qx1_ex / 1000.0, color="#b95a00", linestyle="--", linewidth=1.5, label=f"Exact Cu: {qx1_ex/1000:.2f} kW/m²")
    ax_par.axhline(qx2_ex / 1000.0, color="#2e7d32", linestyle="--", linewidth=1.5, label=f"Exact SS304: {qx2_ex/1000:.2f} kW/m²")
    ax_par.axvline(0.30, color="black", linestyle=":", linewidth=1.5, label="Interface z = 0.30 m")
    ax_par.grid(True, linestyle="--", alpha=0.45)
    ax_par.set_xlabel("Vertical coordinate z [m]")
    ax_par.set_ylabel("Horizontal Heat Flux $q_x$ [kW/m²]")
    ax_par.set_title("(b) 1D Horizontal Parallel Conduction (Exact Flux Partition)", fontsize=10.2, fontweight="bold")
    ax_par.legend(fontsize=7.8, loc="center right")

    fig.tight_layout()
    fig_path = _save_png(fig, "analytical_benchmarks.png")
    return metrics, fig_path


def run_resolution_study_case_j(cfg_j: SimulationConfig) -> tuple[list[dict[str, Any]], Path]:
    """Run (dx, dz) mesh resolution sweep on 3-plate Case J from 0.05 m down to 0.005 m."""
    spacings = (0.05, 0.04, 0.025, 0.02, 0.01, 0.005)
    rows: list[dict[str, Any]] = []
    for h in spacings:
        cfg_h = with_mesh_resolution(cfg_j, dx=h, dz=h)
        t0 = time.perf_counter()
        res = solve_steady_state_heat(cfg_h)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        t_mean = _area_mean_temperature(res, cfg_h)
        t_int1_mid = float(extract_horizontal_slice(res, 0.20)[cfg_h.grid.nx // 2])
        t_int2_mid = float(extract_horizontal_slice(res, 0.40)[cfg_h.grid.nx // 2])
        rows.append(
            {
                "h_m": h,
                "nx": cfg_h.grid.nx,
                "nz": cfg_h.grid.nz,
                "n_nodes": cfg_h.grid.nx * cfg_h.grid.nz,
                "T_max_C": float(np.max(res.T)),
                "T_mean_C": t_mean,
                "T_int1_mid_C": t_int1_mid,
                "T_int2_mid_C": t_int2_mid,
                "q_mag_max_W_per_m2": float(np.max(res.q_mag)),
                "residual_rel": float(res.residual_rel),
                "energy_balance_W_per_m": float(res.energy_balance),
                "solve_time_ms": float(elapsed_ms),
            }
        )

    ref = rows[-1]
    for row in rows:
        row["err_T_max_pct"] = abs(row["T_max_C"] - ref["T_max_C"]) / ref["T_max_C"] * 100.0
        row["err_T_mean_pct"] = abs(row["T_mean_C"] - ref["T_mean_C"]) / ref["T_mean_C"] * 100.0
        row["err_T_int1_pct"] = abs(row["T_int1_mid_C"] - ref["T_int1_mid_C"]) / ref["T_int1_mid_C"] * 100.0
        row["err_T_int2_pct"] = abs(row["T_int2_mid_C"] - ref["T_int2_mid_C"]) / ref["T_int2_mid_C"] * 100.0
        row["err_max_pct"] = max(row["err_T_max_pct"], row["err_T_mean_pct"], row["err_T_int1_pct"], row["err_T_int2_pct"])

    fig, (ax_err, ax_qoi) = plt.subplots(1, 2, figsize=(13.2, 4.7), dpi=REPORT_DPI)

    h_vals = np.array([r["h_m"] for r in rows[:-1]])
    e_tmax = np.array([r["err_T_max_pct"] for r in rows[:-1]])
    e_tmean = np.array([r["err_T_mean_pct"] for r in rows[:-1]])
    e_int1 = np.array([r["err_T_int1_pct"] for r in rows[:-1]])
    e_int2 = np.array([r["err_T_int2_pct"] for r in rows[:-1]])

    ax_err.loglog(h_vals, e_tmax, "o-", linewidth=2.1, color="#c62828", label="$T_{\\max}$")
    ax_err.loglog(h_vals, e_tmean, "s-", linewidth=2.0, color="#1565c0", label="$T_{\\mathrm{mean}}$")
    ax_err.loglog(h_vals, e_int1, "^--", linewidth=1.8, color="#ef6c00", label="$T(0.5, 0.20)$ (Interface 1)")
    ax_err.loglog(h_vals, e_int2, "D--", linewidth=1.8, color="#2e7d32", label="$T(0.5, 0.40)$ (Interface 2)")
    h_guide = np.array([0.01, 0.05])
    ax_err.loglog(h_guide, 450.0 * (h_guide ** 2), "k:", linewidth=1.4, label="$O(h^2)$ reference slope")
    ax_err.axhline(0.1, color="crimson", linestyle=":", linewidth=1.4, label="0.1% threshold")
    ax_err.invert_xaxis()
    ax_err.grid(True, which="both", linestyle="--", alpha=0.4)
    ax_err.set_xlabel("Configured Mesh Spacing $h = \\Delta x = \\Delta z$ [m]  (coarser $\\to$ finer)")
    ax_err.set_ylabel("Relative Deviation vs. $h=0.005$ m Reference [%]")
    ax_err.set_title("(a) Case J Mesh Resolution Convergence", fontsize=10.4, fontweight="bold")
    ax_err.legend(fontsize=7.8, loc="lower left")

    h_all = np.array([r["h_m"] for r in rows])
    labels = [f"{r['h_m']:.3f}\n({r['nx']}×{r['nz']})" for r in rows]
    x_idx = np.arange(len(rows))
    ax_qoi.plot(x_idx, [r["T_max_C"] for r in rows], "o-", color="#c62828", linewidth=2.1, label="$T_{\\max}$ [°C]")
    ax_qoi.set_xticks(x_idx)
    ax_qoi.set_xticklabels(labels, fontsize=8.0)
    ax_qoi.set_xlabel("Mesh Resolution $h$ [m] (Grid $N_x \\times N_z$)")
    ax_qoi.set_ylabel("Peak Temperature $T_{\\max}$ [°C]", color="#c62828")
    ax_qoi.grid(True, linestyle="--", alpha=0.4)
    ax_qoi.set_title("(b) $T_{\\max}$ Stabilization & Direct Solve Runtime", fontsize=10.4, fontweight="bold")

    ax_time = ax_qoi.twinx()
    ax_time.bar(x_idx, [r["solve_time_ms"] for r in rows], width=0.45, color="#3182bd", alpha=0.35, label="Solve time [ms]")
    ax_time.set_ylabel("Sparse Solve Time [ms]", color="#3182bd")

    h1, l1 = ax_qoi.get_legend_handles_labels()
    h2, l2 = ax_time.get_legend_handles_labels()
    ax_qoi.legend(h1 + h2, l1 + l2, loc="center left", fontsize=8.2)

    fig.tight_layout()
    fig_path = _save_png(fig, "config_J_resolution_study.png")
    return rows, fig_path


def main() -> None:
    cfg_i = load_config(REPO_ROOT / "configs" / "config_I_multimaterial_2plates.yaml")
    cfg_j = load_config(REPO_ROOT / "configs" / "config_J_multimaterial_3plates.yaml")

    t0 = time.perf_counter()
    res_i = solve_steady_state_heat(cfg_i)
    time_i_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    res_j = solve_steady_state_heat(cfg_j)
    time_j_ms = (time.perf_counter() - t0) * 1000.0

    # Exact analytical profile for Case I
    H1, H2, k1, k2, T_B, T_T = 0.30, 0.30, 401.0, 16.2, 120.0, 20.0
    q_i_exact = (T_B - T_T) / (H1 / k1 + H2 / k2)
    T_int_i_exact = T_B - q_i_exact * (H1 / k1)
    z_fine = np.linspace(0.0, 0.60, 200)
    T_i_exact_curve = np.where(z_fine <= H1, T_B - (q_i_exact / k1) * z_fine, T_int_i_exact - (q_i_exact / k2) * (z_fine - H1))

    # Generate all 8 figures (no zip!)
    generate_interface_stencil_figure()
    generate_domain_schematics(cfg_i, cfg_j)
    generate_case_field_and_flux(cfg_i, res_i, "config_I_temperature_flux.png", "Case I (2-Plate)")
    generate_case_cross_sections(
        cfg_i,
        res_i,
        "config_I_cross_sections.png",
        "Case I (2-Plate)",
        analytical_z_profile=(z_fine, T_i_exact_curve),
    )
    generate_case_field_and_flux(cfg_j, res_j, "config_J_temperature_flux.png", "Case J (3-Plate)")
    generate_case_cross_sections(cfg_j, res_j, "config_J_cross_sections.png", "Case J (3-Plate)")

    bench_metrics, _ = run_analytical_benchmarks()
    res_study_rows, _ = run_resolution_study_case_j(cfg_j)

    # Collect exact metrics for LaTeX tables & prose
    T_i_exact_grid = np.where(
        res_i.Z <= H1 + 1e-12,
        T_B - (q_i_exact / k1) * res_i.Z,
        T_int_i_exact - (q_i_exact / k2) * (res_i.Z - H1),
    )
    metrics: dict[str, Any] = {
        "case_I": {
            "nx": cfg_i.grid.nx,
            "nz": cfg_i.grid.nz,
            "n_nodes": cfg_i.grid.nx * cfg_i.grid.nz,
            "dx_m": res_i.dx,
            "dz_m": res_i.dz,
            "k_eff_W_per_mK": cfg_i.material.thermal_conductivity,
            "T_min_C": float(np.min(res_i.T)),
            "T_max_C": float(np.max(res_i.T)),
            "T_mean_C": _area_mean_temperature(res_i, cfg_i),
            "T_int_C": float(extract_horizontal_slice(res_i, 0.30)[cfg_i.grid.nx // 2]),
            "T_int_exact_C": float(T_int_i_exact),
            "T_max_err_vs_exact_C": float(np.max(np.abs(res_i.T - T_i_exact_grid))),
            "q_z_exact_W_per_m2": float(q_i_exact),
            "q_mag_max_W_per_m2": float(np.max(res_i.q_mag)),
            "residual_rel": float(res_i.residual_rel),
            "energy_balance_W_per_m": float(res_i.energy_balance),
            "solve_time_ms": float(time_i_ms),
            "slice_z_015_C": float(extract_horizontal_slice(res_i, 0.15)[cfg_i.grid.nx // 2]),
            "slice_z_030_C": float(extract_horizontal_slice(res_i, 0.30)[cfg_i.grid.nx // 2]),
            "slice_z_045_C": float(extract_horizontal_slice(res_i, 0.45)[cfg_i.grid.nx // 2]),
        },
        "case_J": {
            "nx": cfg_j.grid.nx,
            "nz": cfg_j.grid.nz,
            "n_nodes": cfg_j.grid.nx * cfg_j.grid.nz,
            "dx_m": res_j.dx,
            "dz_m": res_j.dz,
            "k_eff_W_per_mK": cfg_j.material.thermal_conductivity,
            "T_min_C": float(np.min(res_j.T)),
            "T_max_C": float(np.max(res_j.T)),
            "T_mean_C": _area_mean_temperature(res_j, cfg_j),
            "T_int1_mid_C": float(extract_horizontal_slice(res_j, 0.20)[cfg_j.grid.nx // 2]),
            "T_int2_mid_C": float(extract_horizontal_slice(res_j, 0.40)[cfg_j.grid.nx // 2]),
            "q_mag_max_W_per_m2": float(np.max(res_j.q_mag)),
            "boundary_heat_in_W_per_m": float(res_j.boundary_heat_in),
            "source_heat_in_W_per_m": float(res_j.source_heat_in),
            "energy_balance_W_per_m": float(res_j.energy_balance),
            "residual_rel": float(res_j.residual_rel),
            "solve_time_ms": float(time_j_ms),
            "slices_x_peaks_C": {
                f"{x_loc:.2f}": float(np.max(extract_vertical_slice(res_j, x_loc)))
                for x_loc in resolve_cross_sections(cfg_j)[0]
            },
            "slices_z_peaks_C": {
                f"{z_loc:.2f}": float(np.max(extract_horizontal_slice(res_j, z_loc)))
                for z_loc in resolve_cross_sections(cfg_j)[1]
            },
        },
        "benchmarks": bench_metrics,
        "case_J_resolution_study": res_study_rows,
    }

    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Generated {len(list(FIGURES_DIR.glob('*.png')))} figures in {FIGURES_DIR}")
    print(f"Wrote verified metrics to {METRICS_PATH}")


if __name__ == "__main__":
    main()

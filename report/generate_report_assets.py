"""Reproducible generator for all figures, metrics, and the Overleaf zip archive in `report/`.

Usage:
    python report/generate_report_assets.py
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
    BoundaryCondition,
    BoundaryConditionsConfig,
    GeometryConfig,
    GridConfig,
    HeatSourceConfig,
    MaterialConfig,
    OutputConfig,
    SimulationConfig,
    VisualizationConfig,
    load_config,
    run_mesh_independence_study,
    solve_steady_state_heat,
    with_mesh_sensitivity,
)
from src.heat_solver import _integrate_trapezoid

REPORT_DIR = Path(__file__).resolve().parent
FIGURES_DIR = REPORT_DIR / "figures"
METRICS_PATH = REPORT_DIR / "generated_metrics.json"
OVERLEAF_ZIP_PATH = REPORT_DIR / "overleaf_upload.zip"

CASE_NAMES: tuple[str, ...] = (
    "config_A_1d_linear",
    "config_B_uniform_source",
    "config_C_asymmetric_bcs",
    "config_D_high_flux_cooling",
    "config_E_mixed_bottom_flux",
)

REPORT_DPI = 220
SHOWCASE_PRESET = "extra_fine"
TOLERANCE_PCT = 0.1


def _make_benchmark_config(
    *,
    k: float,
    Lx: float,
    Ly: float,
    nx: int,
    ny: int,
    uniform_q: float = 0.0,
    left: tuple[str, float],
    right: tuple[str, float],
    top: tuple[str, float],
    bottom: tuple[str, float],
) -> SimulationConfig:
    return SimulationConfig(
        material=MaterialConfig(name="BenchmarkMaterial", thermal_conductivity=k),
        geometry=GeometryConfig(length_x=Lx, length_y=Ly),
        grid=GridConfig(nx=nx, ny=ny, sensitivity="custom"),
        heat_source=HeatSourceConfig(uniform_q=uniform_q),
        boundary_conditions=BoundaryConditionsConfig(
            left=BoundaryCondition(type=left[0], value=left[1]),  # type: ignore[arg-type]
            right=BoundaryCondition(type=right[0], value=right[1]),  # type: ignore[arg-type]
            top=BoundaryCondition(type=top[0], value=top[1]),  # type: ignore[arg-type]
            bottom=BoundaryCondition(type=bottom[0], value=bottom[1]),  # type: ignore[arg-type]
        ),
        output=OutputConfig(save_results=False),
        visualization=VisualizationConfig(figure_dpi=REPORT_DPI),
    )


def _area_mean_temperature(res, cfg: SimulationConfig) -> float:
    t_int_x = np.array(
        [_integrate_trapezoid(res.T[j, :], res.x) for j in range(cfg.grid.ny)],
        dtype=np.float64,
    )
    return float(
        _integrate_trapezoid(t_int_x, res.y)
        / (cfg.geometry.length_x * cfg.geometry.length_y)
    )


def _save_png(fig: plt.Figure, filename: str) -> Path:
    out_path = FIGURES_DIR / filename
    fig.savefig(out_path, dpi=REPORT_DPI, bbox_inches="tight", pad_inches=0.18)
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


def _generate_1d_domains_schematic() -> None:
    """Render 3-panel physical domain schematic for Section 4.1 1D benchmarks."""
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.7))
    W, H = 1.0, 0.56
    ins_t = 0.055
    xg = np.linspace(0, W, 160)
    yg = np.linspace(0, H, 90)
    X, Y = np.meshgrid(xg, yg)

    # (a) Dirichlet-Dirichlet
    ax = axes[0]
    ax.pcolormesh(X, Y, 120.0 - 100.0 * (X / W), shading="auto", cmap="coolwarm", alpha=0.84, zorder=1)
    ax.add_patch(patches.Rectangle((0, 0), W, H, fill=False, edgecolor="black", linewidth=1.6, zorder=5))
    _draw_insulation_rect(ax, 0, H, W, ins_t)
    _draw_insulation_rect(ax, 0, -ins_t, W, ins_t)
    ax.plot([0, 0], [0, H], color="#b71c1c", linewidth=5.0, solid_capstyle="butt", zorder=6)
    ax.plot([W, W], [0, H], color="#0d47a1", linewidth=5.0, solid_capstyle="butt", zorder=6)
    for y_pos in (0.15 * H, 0.85 * H):
        for x_s in (0.16, 0.44, 0.72):
            ax.annotate("", xy=(x_s + 0.14, y_pos), xytext=(x_s, y_pos),
                        arrowprops={"arrowstyle": "->", "color": "#222222", "lw": 1.6}, zorder=6)
    ax.plot([0, W], [H / 2, H / 2], "--", color="#004d40", linewidth=2.0, zorder=6)
    ax.text(W / 2, H / 2 + 0.03, "Centerline slice y = Ly/2", ha="center", va="bottom", fontsize=8.3,
            fontweight="bold", color="#00332c",
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "none", "alpha": 0.84}, zorder=7)
    ax.text(W / 2, 0.15 * H + 0.035, "q_x = const > 0  (dT/dy = 0)", ha="center", va="bottom", fontsize=7.8, zorder=7)
    ax.text(W / 2, H + ins_t + 0.022, "Top: Insulated (q_in = 0)", ha="center", va="bottom", fontsize=8.3)
    ax.text(W / 2, -ins_t - 0.025, "Bottom: Insulated (q_in = 0)", ha="center", va="top", fontsize=8.3)
    ax.text(-0.045, H / 2, "Left (Dirichlet)\nT_L = 120 °C", ha="right", va="center", fontsize=8.3, color="#b71c1c", fontweight="bold")
    ax.text(W + 0.045, H / 2, "Right (Dirichlet)\nT_R = 20 °C", ha="left", va="center", fontsize=8.3, color="#0d47a1", fontweight="bold")
    ax.set_title("(a) Benchmark 1: Dirichlet–Dirichlet\n2.0 m × 0.8 m (41 × 17), Q₀ = 0", fontsize=9.8, fontweight="bold", pad=12)

    # (b) Dirichlet-Neumann
    ax = axes[1]
    ax.pcolormesh(X, Y, 30.0 + 30.0 * (X / W), shading="auto", cmap="coolwarm", alpha=0.84, zorder=1)
    ax.add_patch(patches.Rectangle((0, 0), W, H, fill=False, edgecolor="black", linewidth=1.6, zorder=5))
    _draw_insulation_rect(ax, 0, H, W, ins_t)
    _draw_insulation_rect(ax, 0, -ins_t, W, ins_t)
    ax.plot([0, 0], [0, H], color="#0d47a1", linewidth=5.0, solid_capstyle="butt", zorder=6)
    ax.plot([W, W], [0, H], color="#e65100", linewidth=5.0, solid_capstyle="butt", zorder=6)
    for y_arr in np.linspace(0.12 * H, 0.88 * H, 5):
        ax.annotate("", xy=(W + 0.005, y_arr), xytext=(W + 0.11, y_arr),
                    arrowprops={"arrowstyle": "-|>", "color": "#d84315", "lw": 1.7}, zorder=7)
    for y_pos in (0.15 * H, 0.85 * H):
        for x_e in (0.16, 0.44, 0.72):
            ax.annotate("", xy=(x_e, y_pos), xytext=(x_e + 0.14, y_pos),
                        arrowprops={"arrowstyle": "->", "color": "#222222", "lw": 1.6}, zorder=6)
    ax.plot([0, W], [H / 2, H / 2], "--", color="#004d40", linewidth=2.0, zorder=6)
    ax.text(W / 2, H / 2 + 0.03, "Centerline slice y = Ly/2", ha="center", va="bottom", fontsize=8.3,
            fontweight="bold", color="#00332c",
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "none", "alpha": 0.84}, zorder=7)
    ax.text(W / 2, 0.15 * H + 0.035, "q_x = -q_in < 0  (flows left)", ha="center", va="bottom", fontsize=7.8, zorder=7)
    ax.text(W / 2, H + ins_t + 0.022, "Top: Insulated (q_in = 0)", ha="center", va="bottom", fontsize=8.3)
    ax.text(W / 2, -ins_t - 0.025, "Bottom: Insulated (q_in = 0)", ha="center", va="top", fontsize=8.3)
    ax.text(-0.045, H / 2, "Left (Dirichlet)\nT_L = 30 °C", ha="right", va="center", fontsize=8.3, color="#0d47a1", fontweight="bold")
    ax.text(W + 0.125, H / 2, "Right (Neumann)\nq_in = +4000 W/m²", ha="left", va="center", fontsize=8.3, color="#bf360c", fontweight="bold")
    ax.set_title("(b) Benchmark 2: Dirichlet–Neumann\n1.5 m × 0.6 m (31 × 15), Q₀ = 0", fontsize=9.8, fontweight="bold", pad=12)

    # (c) Uniform source
    ax = axes[2]
    ax.pcolormesh(X, Y, 25.0 + 250.0 * (1.0 - (X / W) ** 2), shading="auto", cmap="coolwarm", alpha=0.84, zorder=1)
    ax.add_patch(patches.Rectangle((0, 0), W, H, fill=False, edgecolor="black", linewidth=1.6, zorder=5))
    _draw_insulation_rect(ax, -ins_t, H, W + ins_t, ins_t)
    _draw_insulation_rect(ax, -ins_t, -ins_t, W + ins_t, ins_t)
    _draw_insulation_rect(ax, -ins_t, 0, ins_t, H)
    ax.plot([W, W], [0, H], color="#0d47a1", linewidth=5.0, solid_capstyle="butt", zorder=6)
    for xv, alen in ((0.20, 0.07), (0.45, 0.13), (0.73, 0.19)):
        for y_pos in (0.15 * H, 0.85 * H):
            ax.annotate("", xy=(xv + alen, y_pos), xytext=(xv, y_pos),
                        arrowprops={"arrowstyle": "->", "color": "#222222", "lw": 1.7}, zorder=6)
    ax.plot([0, W], [H / 2, H / 2], "--", color="#004d40", linewidth=2.0, zorder=6)
    ax.text(W / 2, H / 2 + 0.03, "Centerline slice y = Ly/2", ha="center", va="bottom", fontsize=8.3,
            fontweight="bold", color="#00332c",
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "none", "alpha": 0.84}, zorder=7)
    ax.text(W / 2, 0.33 * H, "Uniform Q₀ = 60,000 W/m³\nq_x(x) = Q₀·x  (grows rightward)", ha="center", va="center",
            fontsize=7.6, bbox={"boxstyle": "round,pad=0.2", "facecolor": "#fff8e1", "edgecolor": "#ffb300", "alpha": 0.92}, zorder=7)
    ax.text(W / 2, H + ins_t + 0.022, "Top: Insulated (q_in = 0)", ha="center", va="bottom", fontsize=8.3)
    ax.text(W / 2, -ins_t - 0.025, "Bottom: Insulated (q_in = 0)", ha="center", va="top", fontsize=8.3)
    ax.text(-ins_t - 0.035, H / 2, "Left (Neumann)\nInsulated\nq_in = 0", ha="right", va="center", fontsize=8.3, color="#424242", fontweight="bold")
    ax.text(W + 0.045, H / 2, "Right (Dirichlet)\nT_R = 25 °C", ha="left", va="center", fontsize=8.3, color="#0d47a1", fontweight="bold")
    ax.set_title("(c) Benchmark 3: Uniform Source Q₀\n1.0 m × 0.5 m (41 × 15)", fontsize=9.8, fontweight="bold", pad=12)

    for ax in axes:
        ax.set_xlim(-0.38, W + 0.42)
        ax.set_ylim(-0.18, H + 0.18)
        ax.set_aspect("equal")
        ax.axis("off")

    fig.tight_layout()
    _save_png(fig, "verification_1d_domains.png")


def _generate_2d_mms_domain_schematic(Lx: float, Ly: float, k: float) -> None:
    """Render physical domain schematic for Section 4.2 2D Method of Manufactured Solutions."""
    fig, ax = plt.subplots(figsize=(7.6, 5.1))
    xg = np.linspace(0.0, Lx, 121)
    yg = np.linspace(0.0, Ly, 91)
    X, Y = np.meshgrid(xg, yg, indexing="xy")
    T_ex = np.sin(np.pi * X / Lx) * np.sin(np.pi * Y / Ly)
    dT_dy, dT_dx = np.gradient(T_ex, yg[1] - yg[0], xg[1] - xg[0])
    qx, qy = -k * dT_dx, -k * dT_dy

    ax.pcolormesh(X, Y, T_ex, shading="auto", cmap="coolwarm", alpha=0.82, zorder=1)
    st = 12
    ax.quiver(
        X[st:-st:st, st:-st:st],
        Y[st:-st:st, st:-st:st],
        qx[st:-st:st, st:-st:st],
        qy[st:-st:st, st:-st:st],
        color="#1f2937",
        alpha=0.8,
        pivot="mid",
        zorder=4,
    )
    ax.add_patch(patches.Rectangle((0, 0), Lx, Ly, fill=False, edgecolor="#0d47a1", linewidth=4.8, zorder=6))

    ax.text(
        Lx / 2,
        Ly / 2,
        "Manufactured Volumetric Source\nQ_exact(x,y) = k·π²(1/Lx² + 1/Ly²)·sin(πx/Lx)sin(πy/Ly)\nPeak T_exact(Lx/2, Ly/2) = 1.0 °C",
        ha="center",
        va="center",
        fontsize=8.3,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#fb8c00", "alpha": 0.92},
        zorder=7,
    )

    ax.text(Lx / 2, Ly + 0.035, "Top (Dirichlet): T_b = 0 °C", ha="center", va="bottom", fontsize=9, color="#0d47a1", fontweight="bold")
    ax.text(Lx / 2, -0.04, "Bottom (Dirichlet): T_b = 0 °C  |  Width Lx = 1.2 m", ha="center", va="top", fontsize=9, color="#0d47a1", fontweight="bold")
    ax.text(-0.04, Ly / 2, "Left (Dirichlet)\nT_b = 0 °C\nHeight Ly = 0.9 m", ha="right", va="center", fontsize=8.8, color="#0d47a1", fontweight="bold")
    ax.text(Lx + 0.04, Ly / 2, "Right (Dirichlet)\nT_b = 0 °C\nk = 80 W/(m·K)", ha="left", va="center", fontsize=8.8, color="#0d47a1", fontweight="bold")

    ax.set_xlim(-0.36, Lx + 0.36)
    ax.set_ylim(-0.14, Ly + 0.14)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Section 4.2 Physical Domain — 2D Manufactured Benchmark (1.2 m × 0.9 m)", fontsize=10.5, fontweight="bold", pad=10)
    fig.tight_layout()
    _save_png(fig, "verification_2d_mms_domain.png")


def _generate_case_domain_schematic(case_name: str, cfg: SimulationConfig, res) -> None:
    """Render annotated 2D physical domain schematic for any SimulationConfig."""
    Lx = cfg.geometry.length_x
    Ly = cfg.geometry.length_y
    unit = cfg.visualization.temperature_unit
    bc_cfg = cfg.boundary_conditions
    ins_t = 0.065 * max(Lx, Ly)
    arrow_len = 0.11 * max(Lx, Ly)

    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    ax.pcolormesh(res.X, res.Y, res.T, shading="auto", cmap="coolwarm", alpha=0.80, zorder=1)
    ax.add_patch(patches.Rectangle((0, 0), Lx, Ly, fill=False, edgecolor="black", linewidth=1.5, zorder=5))

    # Subsampled interior heat-flow direction arrows (kept strictly inside the plate)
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
            alpha=0.74,
            pivot="mid",
            scale=15.0,
            zorder=4,
        )

    # Centerlines
    ax.plot([0, Lx], [Ly / 2, Ly / 2], "--", color="#006064", linewidth=1.4, alpha=0.85, zorder=5)
    ax.plot([Lx / 2, Lx / 2], [0, Ly], "--", color="#1b5e20", linewidth=1.4, alpha=0.85, zorder=5)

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

    # --- Render each of the 4 edges ---
    # Left edge (x = 0)
    bcl = bc_cfg.left
    if bcl.type == "dirichlet":
        col = _dirichlet_color(bcl.value)
        ax.plot([0, 0], [0, Ly], color=col, linewidth=5.0, solid_capstyle="butt", zorder=6)
        ax.text(-0.04 * Lx, Ly / 2, f"Left (Dirichlet)\nT = {bcl.value:g} {unit}", ha="right", va="center", fontsize=8.6, color=col, fontweight="bold")
    elif bcl.value == 0.0:
        _draw_insulation_rect(ax, -ins_t, 0, ins_t, Ly)
        ax.text(-ins_t - 0.03 * Lx, Ly / 2, "Left (Neumann)\nInsulated (q_in = 0)", ha="right", va="center", fontsize=8.5, color="#424242", fontweight="bold")
    else:
        col = "#d84315" if bcl.value > 0 else "#0277bd"
        ax.plot([0, 0], [0, Ly], color=col, linewidth=5.0, solid_capstyle="butt", zorder=6)
        for ya in np.linspace(0.14 * Ly, 0.86 * Ly, 5):
            if bcl.value > 0:
                ax.annotate("", xy=(0.0, ya), xytext=(-arrow_len, ya), arrowprops={"arrowstyle": "-|>", "color": col, "lw": 1.7}, zorder=7)
            else:
                ax.annotate("", xy=(-arrow_len, ya), xytext=(0.0, ya), arrowprops={"arrowstyle": "-|>", "color": col, "lw": 1.7}, zorder=7)
        mode = "Heating" if bcl.value > 0 else "Cooling"
        ax.text(-arrow_len - 0.03 * Lx, Ly / 2, f"Left (Neumann {mode})\nq_in = {bcl.value:+g} W/m²", ha="right", va="center", fontsize=8.5, color=col, fontweight="bold")

    # Right edge (x = Lx)
    bcr = bc_cfg.right
    if bcr.type == "dirichlet":
        col = _dirichlet_color(bcr.value)
        ax.plot([Lx, Lx], [0, Ly], color=col, linewidth=5.0, solid_capstyle="butt", zorder=6)
        ax.text(Lx + 0.04 * Lx, Ly / 2, f"Right (Dirichlet)\nT = {bcr.value:g} {unit}", ha="left", va="center", fontsize=8.6, color=col, fontweight="bold")
    elif bcr.value == 0.0:
        _draw_insulation_rect(ax, Lx, 0, ins_t, Ly)
        ax.text(Lx + ins_t + 0.03 * Lx, Ly / 2, "Right (Neumann)\nInsulated (q_in = 0)", ha="left", va="center", fontsize=8.5, color="#424242", fontweight="bold")
    else:
        col = "#d84315" if bcr.value > 0 else "#0277bd"
        ax.plot([Lx, Lx], [0, Ly], color=col, linewidth=5.0, solid_capstyle="butt", zorder=6)
        for ya in np.linspace(0.14 * Ly, 0.86 * Ly, 5):
            if bcr.value > 0:
                ax.annotate("", xy=(Lx, ya), xytext=(Lx + arrow_len, ya), arrowprops={"arrowstyle": "-|>", "color": col, "lw": 1.7}, zorder=7)
            else:
                ax.annotate("", xy=(Lx + arrow_len, ya), xytext=(Lx, ya), arrowprops={"arrowstyle": "-|>", "color": col, "lw": 1.7}, zorder=7)
        mode = "Heating" if bcr.value > 0 else "Cooling"
        ax.text(Lx + arrow_len + 0.03 * Lx, Ly / 2, f"Right (Neumann {mode})\nq_in = {bcr.value:+g} W/m²", ha="left", va="center", fontsize=8.5, color=col, fontweight="bold")

    # Top edge (y = Ly)
    bct = bc_cfg.top
    if bct.type == "dirichlet":
        col = _dirichlet_color(bct.value)
        ax.plot([0, Lx], [Ly, Ly], color=col, linewidth=5.0, solid_capstyle="butt", zorder=6)
        ax.text(Lx / 2, Ly + 0.04 * max(Lx, Ly), f"Top (Dirichlet): T = {bct.value:g} {unit}", ha="center", va="bottom", fontsize=8.8, color=col, fontweight="bold")
    elif bct.value == 0.0:
        _draw_insulation_rect(ax, 0, Ly, Lx, ins_t)
        ax.text(Lx / 2, Ly + ins_t + 0.025 * max(Lx, Ly), "Top (Neumann): Insulated (q_in = 0 W/m²)", ha="center", va="bottom", fontsize=8.6, color="#424242", fontweight="bold")
    else:
        col = "#d84315" if bct.value > 0 else "#0277bd"
        ax.plot([0, Lx], [Ly, Ly], color=col, linewidth=5.0, solid_capstyle="butt", zorder=6)
        for xa in np.linspace(0.14 * Lx, 0.86 * Lx, 6):
            if bct.value > 0:
                ax.annotate("", xy=(xa, Ly), xytext=(xa, Ly + arrow_len), arrowprops={"arrowstyle": "-|>", "color": col, "lw": 1.7}, zorder=7)
            else:
                ax.annotate("", xy=(xa, Ly + arrow_len), xytext=(xa, Ly), arrowprops={"arrowstyle": "-|>", "color": col, "lw": 1.7}, zorder=7)
        mode = "Heating" if bct.value > 0 else "Cooling"
        ax.text(Lx / 2, Ly + arrow_len + 0.025 * max(Lx, Ly), f"Top (Neumann {mode}): q_in = {bct.value:+g} W/m²", ha="center", va="bottom", fontsize=8.6, color=col, fontweight="bold")

    # Bottom edge (y = 0)
    bcb = bc_cfg.bottom
    if bcb.type == "dirichlet":
        col = _dirichlet_color(bcb.value)
        ax.plot([0, Lx], [0, 0], color=col, linewidth=5.0, solid_capstyle="butt", zorder=6)
        ax.text(Lx / 2, -0.045 * max(Lx, Ly), f"Bottom (Dirichlet): T = {bcb.value:g} {unit}", ha="center", va="top", fontsize=8.8, color=col, fontweight="bold")
    elif bcb.value == 0.0:
        _draw_insulation_rect(ax, 0, -ins_t, Lx, ins_t)
        ax.text(Lx / 2, -ins_t - 0.028 * max(Lx, Ly), "Bottom (Neumann): Insulated (q_in = 0 W/m²)", ha="center", va="top", fontsize=8.6, color="#424242", fontweight="bold")
    else:
        col = "#d84315" if bcb.value > 0 else "#0277bd"
        ax.plot([0, Lx], [0, 0], color=col, linewidth=5.0, solid_capstyle="butt", zorder=6)
        for xa in np.linspace(0.14 * Lx, 0.86 * Lx, 6):
            if bcb.value > 0:
                ax.annotate("", xy=(xa, 0.0), xytext=(xa, -arrow_len), arrowprops={"arrowstyle": "-|>", "color": col, "lw": 1.7}, zorder=7)
            else:
                ax.annotate("", xy=(xa, -arrow_len), xytext=(xa, 0.0), arrowprops={"arrowstyle": "-|>", "color": col, "lw": 1.7}, zorder=7)
        mode = "Heating" if bcb.value > 0 else "Cooling"
        ax.text(Lx / 2, -arrow_len - 0.028 * max(Lx, Ly), f"Bottom (Neumann {mode}): q_in = {bcb.value:+g} W/m²", ha="center", va="top", fontsize=8.6, color=col, fontweight="bold")

    # Interior material + dimensions + heat source badge
    q_line = (
        f"Uniform Source Q₀ = {cfg.heat_source.uniform_q:,.0f} W/m³"
        if abs(cfg.heat_source.uniform_q) > 0.0
        else "No Internal Source (Q₀ = 0 W/m³)"
    )
    badge = (
        f"{cfg.material.name}  (k = {cfg.material.thermal_conductivity:g} W/(m·K))\n"
        f"Domain: Lx = {Lx:g} m × Ly = {Ly:g} m  |  {q_line}"
    )
    ax.text(
        Lx / 2,
        0.16 * Ly,
        badge,
        ha="center",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "edgecolor": "#455a64", "alpha": 0.90},
        zorder=8,
    )

    ax.set_xlim(-0.42 * Lx, 1.42 * Lx)
    ax.set_ylim(-0.24 * max(Lx, Ly), Ly + 0.24 * max(Lx, Ly))
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"Physical Domain & Boundary Schematic — {case_name}", fontsize=10.3, fontweight="bold", pad=10)
    fig.tight_layout()
    _save_png(fig, f"{case_name}_domain.png")


def generate_verification_benchmarks() -> dict[str, object]:
    """Generate Section 4 1D and 2D verification figures and return exact error metrics."""
    _generate_1d_domains_schematic()
    # --- 1D Analytical Benchmarks ---
    # (a) Dirichlet-Dirichlet linear conduction
    T_L1, T_R1, Lx1, k1 = 120.0, 20.0, 2.0, 150.0
    cfg_1a = _make_benchmark_config(
        k=k1,
        Lx=Lx1,
        Ly=0.8,
        nx=41,
        ny=17,
        left=("dirichlet", T_L1),
        right=("dirichlet", T_R1),
        top=("neumann", 0.0),
        bottom=("neumann", 0.0),
    )
    res_1a = solve_steady_state_heat(cfg_1a)
    exact_1a = T_L1 + (T_R1 - T_L1) * (res_1a.X / Lx1)
    err_1a = float(np.max(np.abs(res_1a.T - exact_1a)))
    rel_1a = err_1a / float(np.max(np.abs(exact_1a)))

    # (b) Dirichlet-Neumann prescribed inward flux
    T_L2, q_in2, k2, Lx2 = 30.0, 4000.0, 200.0, 1.5
    cfg_1b = _make_benchmark_config(
        k=k2,
        Lx=Lx2,
        Ly=0.6,
        nx=31,
        ny=15,
        left=("dirichlet", T_L2),
        right=("neumann", q_in2),
        top=("neumann", 0.0),
        bottom=("neumann", 0.0),
    )
    res_1b = solve_steady_state_heat(cfg_1b)
    exact_1b = T_L2 + (q_in2 / k2) * res_1b.X
    err_1b = float(np.max(np.abs(res_1b.T - exact_1b)))
    rel_1b = err_1b / float(np.max(np.abs(exact_1b)))

    # (c) Parabolic uniform heat generation
    T_R3, Q0_3, k3, Lx3 = 25.0, 60000.0, 120.0, 1.0
    cfg_1c = _make_benchmark_config(
        k=k3,
        Lx=Lx3,
        Ly=0.5,
        nx=41,
        ny=15,
        uniform_q=Q0_3,
        left=("neumann", 0.0),
        right=("dirichlet", T_R3),
        top=("neumann", 0.0),
        bottom=("neumann", 0.0),
    )
    res_1c = solve_steady_state_heat(cfg_1c)
    exact_1c = T_R3 + (Q0_3 / (2.0 * k3)) * (Lx3 ** 2 - res_1c.X ** 2)
    err_1c = float(np.max(np.abs(res_1c.T - exact_1c)))
    rel_1c = err_1c / float(np.max(np.abs(exact_1c)))

    fig1d, axes = plt.subplots(1, 3, figsize=(14.5, 4.1))
    specs = [
        (
            axes[0],
            res_1a.x,
            res_1a.T[cfg_1a.grid.ny // 2, :],
            exact_1a[0, :],
            "(a) Dirichlet–Dirichlet Linear",
            f"Max |e| = {err_1a:.2e} °C",
        ),
        (
            axes[1],
            res_1b.x,
            res_1b.T[cfg_1b.grid.ny // 2, :],
            exact_1b[0, :],
            "(b) Dirichlet–Neumann Flux",
            f"Max |e| = {err_1b:.2e} °C",
        ),
        (
            axes[2],
            res_1c.x,
            res_1c.T[cfg_1c.grid.ny // 2, :],
            exact_1c[0, :],
            "(c) Uniform Heat Source Q₀",
            f"Max |e| = {err_1c:.2e} °C",
        ),
    ]
    for ax, x_arr, t_num, t_ex, title, err_label in specs:
        ax.plot(x_arr, t_ex, "-", color="#1f77b4", linewidth=2.2, label="Analytical exact")
        ax.plot(
            x_arr[::3],
            t_num[::3],
            "o",
            color="#d95f02",
            markersize=5.5,
            label="FDM numerical (subsampled)",
        )
        ax.set_xlabel("x [m]")
        ax.set_ylabel("Temperature [°C]")
        ax.set_title(title)
        ax.grid(True, linestyle="--", alpha=0.45)
        ax.text(
            0.05,
            0.08,
            err_label,
            transform=ax.transAxes,
            fontsize=8.5,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.88},
        )
        ax.legend(fontsize=8, loc="upper right")
    fig1d.tight_layout()
    _save_png(fig1d, "verification_1d_benchmarks.png")

    # --- 2D Method of Manufactured Solutions (MMS) ---
    k_mms, Lx_mms, Ly_mms = 80.0, 1.2, 0.9
    _generate_2d_mms_domain_schematic(Lx=Lx_mms, Ly=Ly_mms, k=k_mms)
    mms_rows: list[dict[str, float | int | None]] = []
    sample_err_field: np.ndarray | None = None
    sample_X: np.ndarray | None = None
    sample_Y: np.ndarray | None = None

    grid_sizes = (11, 21, 41, 81, 161)
    for idx, n in enumerate(grid_sizes):
        cfg_m = _make_benchmark_config(
            k=k_mms,
            Lx=Lx_mms,
            Ly=Ly_mms,
            nx=n,
            ny=n,
            left=("dirichlet", 0.0),
            right=("dirichlet", 0.0),
            top=("dirichlet", 0.0),
            bottom=("dirichlet", 0.0),
        )
        x = np.linspace(0.0, Lx_mms, n)
        y = np.linspace(0.0, Ly_mms, n)
        X, Y = np.meshgrid(x, y, indexing="xy")
        T_ex = np.sin(np.pi * X / Lx_mms) * np.sin(np.pi * Y / Ly_mms)
        Q_ex = k_mms * (np.pi ** 2) * (1.0 / (Lx_mms ** 2) + 1.0 / (Ly_mms ** 2)) * T_ex

        res_m = solve_steady_state_heat(cfg_m, custom_q=Q_ex)
        diff = np.abs(res_m.T - T_ex)
        l_inf = float(np.max(diff))
        l_2 = float(np.sqrt(np.mean(diff ** 2)))
        h_max = max(res_m.dx, res_m.dy)

        if n == 81:
            sample_err_field = diff
            sample_X, sample_Y = X, Y

        order_inf = (
            float(np.log2(float(mms_rows[idx - 1]["l_inf"]) / l_inf)) if idx > 0 else None
        )
        order_l2 = (
            float(np.log2(float(mms_rows[idx - 1]["l_2"]) / l_2)) if idx > 0 else None
        )
        mms_rows.append(
            {
                "n": n,
                "n_nodes": n * n,
                "dx": res_m.dx,
                "dy": res_m.dy,
                "h_max": h_max,
                "l_inf": l_inf,
                "l_2": l_2,
                "order_inf": order_inf,
                "order_l2": order_l2,
            }
        )

    assert sample_err_field is not None and sample_X is not None and sample_Y is not None
    fig2d, (ax_map, ax_conv) = plt.subplots(1, 2, figsize=(12.8, 4.6))

    cf = ax_map.contourf(sample_X, sample_Y, sample_err_field, levels=18, cmap="magma")
    fig2d.colorbar(cf, ax=ax_map, fraction=0.046, pad=0.04, label="|T - T_exact| [°C]")
    ax_map.set_aspect("equal")
    ax_map.set_xlabel("x [m]")
    ax_map.set_ylabel("y [m]")
    ax_map.set_title("(a) Pointwise Error Field |T - T_exact| (81 × 81)")

    h_arr = np.array([float(r["h_max"]) for r in mms_rows])
    linf_arr = np.array([float(r["l_inf"]) for r in mms_rows])
    l2_arr = np.array([float(r["l_2"]) for r in mms_rows])

    ax_conv.loglog(h_arr, linf_arr, "o-", linewidth=2.1, color="#d95f02", label="L∞ max error")
    ax_conv.loglog(h_arr, l2_arr, "s--", linewidth=2.0, color="#1b9e77", label="L₂ RMS error")
    ref_line = linf_arr[0] * (h_arr / h_arr[0]) ** 2
    ax_conv.loglog(
        h_arr,
        1.35 * ref_line,
        "k:",
        linewidth=1.5,
        label="Theoretical O(h²) slope = 2.0",
    )
    ax_conv.invert_xaxis()
    ax_conv.grid(True, which="both", linestyle="--", alpha=0.45)
    ax_conv.set_xlabel("Effective Grid Spacing h_max [m]  (coarser → finer)")
    ax_conv.set_ylabel("Temperature Error Norm [°C]")
    ax_conv.set_title("(b) 2D MMS Grid Refinement Convergence")
    ax_conv.legend(fontsize=8.5)

    fig2d.tight_layout()
    _save_png(fig2d, "verification_2d_mms_convergence.png")

    return {
        "benchmarks_1d": {
            "dirichlet_dirichlet": {"max_abs_err": err_1a, "rel_err": rel_1a, "qx": float(res_1a.qx[0, 0])},
            "dirichlet_neumann": {"max_abs_err": err_1b, "rel_err": rel_1b, "qx": float(res_1b.qx[0, 0])},
            "uniform_source": {"max_abs_err": err_1c, "rel_err": rel_1c, "T_max": float(res_1c.T.max())},
        },
        "mms_2d": mms_rows,
    }


def _format_bc_label(side_name: str, bc: BoundaryCondition, unit: str) -> str:
    if bc.type == "dirichlet":
        return f"{side_name}: T = {bc.value:g} {unit}"
    if bc.value == 0.0:
        return f"{side_name}: Insulated (q_in = 0)"
    return f"{side_name}: q_in = {bc.value:g} W/m²"


def generate_case_figures(case_name: str) -> dict[str, object]:
    """Solve `case_name` at `SHOWCASE_PRESET` and save domain + 4 diagnostic figures."""
    base_cfg = load_config(REPO_ROOT / "configs" / f"{case_name}.yaml")
    cfg = with_mesh_sensitivity(base_cfg, SHOWCASE_PRESET)
    res = solve_steady_state_heat(cfg)
    _generate_case_domain_schematic(case_name, cfg, res)
    unit = cfg.visualization.temperature_unit

    mid_y_idx = cfg.grid.ny // 2
    mid_x_idx = cfg.grid.nx // 2
    y_mid = float(res.y[mid_y_idx])
    x_mid = float(res.x[mid_x_idx])
    t_area_mean = _area_mean_temperature(res, cfg)
    q_right = float(_integrate_trapezoid(res.qx[:, -1], res.y))
    q_left = float(_integrate_trapezoid(res.qx[:, 0], res.y))

    # 1. 2D Temperature Field & Isotherms
    fig1, ax1 = plt.subplots(figsize=(8.2, 5.0))
    cf = ax1.contourf(
        res.X,
        res.Y,
        res.T,
        levels=cfg.visualization.contour_levels,
        cmap=cfg.visualization.colormap,
    )
    cs = ax1.contour(
        res.X,
        res.Y,
        res.T,
        levels=max(6, cfg.visualization.contour_levels // 2),
        colors="white",
        linewidths=0.75,
        alpha=0.8,
    )
    ax1.clabel(cs, inline=True, fontsize=8, fmt="%.1f")
    cbar1 = fig1.colorbar(cf, ax=ax1, pad=0.08)
    cbar1.set_label(f"Temperature [{unit}]")
    ax1.set_aspect("equal")
    ax1.set_xlabel("x [m]")
    ax1.set_ylabel("y [m]")
    ax1.set_title(f"2D Temperature & Isotherms — {cfg.material.name} ({case_name})", pad=22)

    bc_cfg = cfg.boundary_conditions
    ax1.text(0.5, 1.03, _format_bc_label("Top", bc_cfg.top, unit), transform=ax1.transAxes,
             ha="center", va="bottom", fontsize=8.5)
    ax1.text(0.5, -0.18, _format_bc_label("Bottom", bc_cfg.bottom, unit), transform=ax1.transAxes,
             ha="center", va="top", fontsize=8.5)
    ax1.text(-0.14, 0.5, _format_bc_label("Left", bc_cfg.left, unit), transform=ax1.transAxes,
             ha="right", va="center", rotation=90, fontsize=8.5)
    ax1.text(1.015, 0.5, _format_bc_label("Right", bc_cfg.right, unit), transform=ax1.transAxes,
             ha="left", va="center", rotation=90, fontsize=8.5)
    fig1.tight_layout()
    _save_png(fig1, f"{case_name}_temperature_2d.png")

    # 2. Heat Flux Vectors & Magnitude
    stride = max(cfg.grid.nx // 16, 3)
    fig2, (ax_vec, ax_mag) = plt.subplots(1, 2, figsize=(12.8, 4.6))
    im_t = ax_vec.pcolormesh(res.X, res.Y, res.T, shading="auto", cmap=cfg.visualization.colormap)
    ax_vec.quiver(
        res.X[::stride, ::stride],
        res.Y[::stride, ::stride],
        res.qx[::stride, ::stride],
        res.qy[::stride, ::stride],
        color="cyan",
        alpha=0.88,
        pivot="mid",
    )
    fig2.colorbar(im_t, ax=ax_vec, fraction=0.046, pad=0.04, label=f"Temperature [{unit}]")
    ax_vec.set_aspect("equal")
    ax_vec.set_xlabel("x [m]")
    ax_vec.set_ylabel("y [m]")
    ax_vec.set_title("Conductive Heat Flux Vectors q = -k∇T")

    im_q = ax_mag.pcolormesh(res.X, res.Y, res.q_mag, shading="auto", cmap="viridis")
    fig2.colorbar(im_q, ax=ax_mag, fraction=0.046, pad=0.04, label="Heat Flux Magnitude |q| [W/m²]")
    ax_mag.set_aspect("equal")
    ax_mag.set_xlabel("x [m]")
    ax_mag.set_ylabel("y [m]")
    ax_mag.set_title("Heat Flux Magnitude |q|")
    fig2.tight_layout()
    _save_png(fig2, f"{case_name}_heat_flux.png")

    # 3. 3D Temperature Surface
    fig3 = plt.figure(figsize=(8.4, 5.4))
    ax3 = fig3.add_subplot(111, projection="3d")
    surf = ax3.plot_surface(
        res.X, res.Y, res.T, cmap=cfg.visualization.colormap, edgecolor="none", antialiased=True
    )
    fig3.colorbar(surf, ax=ax3, shrink=0.65, pad=0.12, label=f"Temperature [{unit}]")
    ax3.set_xlabel("x [m]", labelpad=8)
    ax3.set_ylabel("y [m]", labelpad=8)
    ax3.set_zlabel(f"T [{unit}]", labelpad=8)
    ax3.set_title(f"3D Steady-State Temperature Surface — {case_name}")
    ax3.view_init(elev=28, azim=-55)
    fig3.subplots_adjust(left=0.06, right=0.95, top=0.92, bottom=0.08)
    _save_png(fig3, f"{case_name}_temperature_3d.png")

    # 4. 3-Panel Centerline Locations & 1D Slices
    color_h = "#0097a7"
    color_v = "#2e7d32"
    fig4, (ax_map, ax_hx, ax_vy) = plt.subplots(
        1, 3, figsize=(15.0, 4.3), gridspec_kw={"width_ratios": [1.3, 1.0, 1.0]}
    )
    im_map = ax_map.pcolormesh(res.X, res.Y, res.T, shading="auto", cmap=cfg.visualization.colormap)
    ax_map.axhline(y_mid, color="white", linewidth=3.2, alpha=0.85)
    ax_map.axhline(y_mid, color=color_h, linestyle="--", linewidth=2.0, label=f"Horizontal: y = {y_mid:.3f} m")
    ax_map.axvline(x_mid, color="white", linewidth=3.2, alpha=0.85)
    ax_map.axvline(x_mid, color=color_v, linestyle="--", linewidth=2.0, label=f"Vertical: x = {x_mid:.3f} m")
    ax_map.plot(x_mid, y_mid, marker="o", markersize=6, markerfacecolor="white", markeredgecolor="black", zorder=5)
    fig4.colorbar(im_map, ax=ax_map, fraction=0.046, pad=0.04, label=f"Temperature [{unit}]")
    ax_map.set_aspect("equal")
    ax_map.set_xlabel("x [m]")
    ax_map.set_ylabel("y [m]")
    ax_map.set_title("Centerline Locations on 2D Plate")
    ax_map.legend(loc="upper right", fontsize=7.8, framealpha=0.9)

    def _stabilize_ylim(ax, values: np.ndarray) -> None:
        if float(np.ptp(values)) < 1e-6:
            val = float(np.mean(values))
            span = max(0.05 * float(np.ptp(res.T)), 1.0)
            ax.set_ylim(val - span, val + span)

    t_hx = res.T[mid_y_idx, :]
    ax_hx.plot(res.x, t_hx, linewidth=2.2, color=color_h)
    ax_hx.axvline(x_mid, color=color_v, linestyle=":", linewidth=1.2, alpha=0.75)
    _stabilize_ylim(ax_hx, t_hx)
    ax_hx.grid(True, linestyle="--", alpha=0.5)
    ax_hx.set_xlabel("x [m]")
    ax_hx.set_ylabel(f"Temperature [{unit}]")
    ax_hx.set_title(f"Horizontal Slice at y = {y_mid:.3f} m")

    t_vy = res.T[:, mid_x_idx]
    ax_vy.plot(res.y, t_vy, linewidth=2.2, color=color_v)
    ax_vy.axvline(y_mid, color=color_h, linestyle=":", linewidth=1.2, alpha=0.75)
    _stabilize_ylim(ax_vy, t_vy)
    ax_vy.grid(True, linestyle="--", alpha=0.5)
    ax_vy.set_xlabel("y [m]")
    ax_vy.set_ylabel(f"Temperature [{unit}]")
    ax_vy.set_title(f"Vertical Slice at x = {x_mid:.3f} m")
    fig4.tight_layout()
    _save_png(fig4, f"{case_name}_cross_sections.png")

    return {
        "case_name": case_name,
        "material": {
            "name": cfg.material.name,
            "k": cfg.material.thermal_conductivity,
            "rho": cfg.material.density,
            "cp": cfg.material.specific_heat,
        },
        "geometry": {"Lx": cfg.geometry.length_x, "Ly": cfg.geometry.length_y},
        "showcase_mesh": {
            "preset": cfg.grid.sensitivity,
            "nx": cfg.grid.nx,
            "ny": cfg.grid.ny,
            "n_nodes": cfg.grid.nx * cfg.grid.ny,
            "dx": res.dx,
            "dy": res.dy,
        },
        "uniform_q": cfg.heat_source.uniform_q,
        "bcs": {
            side: {
                "type": getattr(cfg.boundary_conditions, side).type,
                "value": getattr(cfg.boundary_conditions, side).value,
            }
            for side in ("left", "right", "top", "bottom")
        },
        "metrics": {
            "T_min": float(res.T.min()),
            "T_max": float(res.T.max()),
            "T_area_mean": t_area_mean,
            "T_center": float(res.T[mid_y_idx, mid_x_idx]),
            "q_mag_max": float(res.q_mag.max()),
            "q_mag_mean": float(res.q_mag.mean()),
            "Q_left": q_left,
            "Q_right": q_right,
            "residual_abs": res.residual_max,
            "residual_rel": res.residual_rel,
            "boundary_heat_in": res.boundary_heat_in,
            "source_heat_in": res.source_heat_in,
            "energy_balance": res.energy_balance,
        },
    }


def generate_mesh_study_figures() -> dict[str, object]:
    """Run the 9-preset mesh study across Cases A-E and generate Section 6 figures."""
    reports = {}
    for name in CASE_NAMES:
        cfg = load_config(REPO_ROOT / "configs" / f"{name}.yaml")
        reports[name] = run_mesh_independence_study(
            cfg, presets=MESH_PRESET_ORDER, tolerance_pct=TOLERANCE_PCT, config_name=name
        )

    palette = {
        "config_A_1d_linear": "#7f7f7f",
        "config_B_uniform_source": "#d95f02",
        "config_C_asymmetric_bcs": "#7570b3",
        "config_D_high_flux_cooling": "#1b9e77",
        "config_E_mixed_bottom_flux": "#1f77b4",
    }

    # 1. Convergence Error Plot
    fig_err, (ax_ref, ax_consec) = plt.subplots(1, 2, figsize=(13.2, 4.8))
    for name, rep in reports.items():
        color = palette[name]
        h_vals = np.array([e.h_max for e in rep.entries[:-1]])
        e_ref = np.array([max(e.err_ref_max, 1e-12) for e in rep.entries[:-1]])
        ax_ref.loglog(h_vals, e_ref, marker="o", linewidth=2.0, label=name, color=color)

        h_c = np.array([e.h_max for e in rep.entries[1:]])
        d_vals = np.array([max(e.delta_max or 0.0, 1e-12) for e in rep.entries[1:]])
        ax_consec.loglog(h_c, d_vals, marker="s", linewidth=2.0, label=name, color=color)

    h_guide = np.array([0.015, 0.12])
    ax_ref.loglog(h_guide, 120.0 * (h_guide ** 2), "k--", linewidth=1.2, alpha=0.65, label="O(h²) slope")
    ax_consec.loglog(h_guide, 120.0 * (h_guide ** 2), "k--", linewidth=1.2, alpha=0.65, label="O(h²) slope")

    for ax, title, ylabel in [
        (ax_ref, "(a) Max Deviation vs. Finest Reference e_ref", "Max Reference Error e_ref [%]"),
        (ax_consec, "(b) Max Consecutive Refinement Change δ_m", "Max Consecutive Change δ_m [%]"),
    ]:
        ax.axhline(TOLERANCE_PCT, color="crimson", linestyle=":", linewidth=1.6, label=f"Tolerance ({TOLERANCE_PCT:g}%)")
        ax.invert_xaxis()
        ax.grid(True, which="both", linestyle="--", alpha=0.4)
        ax.set_xlabel("Effective Mesh Spacing h_max [m]  (coarser → finer)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_ylim(1e-5, 1e2)
        ax.legend(fontsize=7.8, loc="lower left")

    fig_err.tight_layout()
    _save_png(fig_err, "mesh_study_convergence_error.png")

    # 2. Monitored QoI Plateaus (4 nonlinear 2D cases B-E)
    short_labels = [
        "Ext.\nCoarse",
        "Extra\nCoarse",
        "Coarser",
        "Coarse",
        "Normal",
        "Fine",
        "Finer",
        "Extra\nFine",
        "Ext.\nFine",
    ]
    x_idx = np.arange(len(MESH_PRESET_ORDER))
    nonlinear_names = [n for n in CASE_NAMES if not reports[n].is_exact_linear]

    fig_qoi, axes = plt.subplots(len(nonlinear_names), 2, figsize=(13.2, 3.05 * len(nonlinear_names)))
    for row_idx, name in enumerate(nonlinear_names):
        rep = reports[name]
        ax_t, ax_q = axes[row_idx]
        u = rep.temperature_unit

        t_ctr = [e.T_center for e in rep.entries]
        t_mean = [e.T_mean for e in rep.entries]
        t_max = [e.T_max for e in rep.entries]
        q_right = [e.Q_right for e in rep.entries]

        ax_t.plot(x_idx, t_ctr, "o-", linewidth=2.0, label="T_center")
        ax_t.plot(x_idx, t_mean, "s--", linewidth=1.8, label="T_mean (area)")
        ax_t.plot(x_idx, t_max, "^:", linewidth=1.8, label="T_max")
        ax_t.set_ylabel(f"Temperature [{u}]")
        ax_t.set_title(f"{name} — Temperature QoIs")

        ax_q.plot(x_idx, q_right, "D-", linewidth=2.0, color="#1b9e77", label="Q_right")
        if float(np.ptp(q_right)) < 1e-4 * max(abs(float(np.mean(q_right))), 1.0):
            q_mid = float(np.mean(q_right))
            q_span = max(0.05 * abs(q_mid), 1.0)
            ax_q.set_ylim(q_mid - q_span, q_mid + q_span)
        ax_q.set_ylabel("Q_right [W/m]")
        ax_q.set_title(f"{name} — Right-Edge Heat Rate")

        if rep.independent_preset in MESH_PRESET_ORDER:
            m_star = MESH_PRESET_ORDER.index(rep.independent_preset)
            for ax in (ax_t, ax_q):
                ax.axvline(
                    m_star,
                    color="crimson",
                    linestyle="--",
                    linewidth=1.4,
                    label=f"Indep.: {rep.independent_preset}",
                )

        for ax in (ax_t, ax_q):
            ax.set_xticks(x_idx)
            ax.set_xticklabels(short_labels, fontsize=7.8)
            ax.grid(True, linestyle="--", alpha=0.45)
            ax.legend(fontsize=7.3, loc="best")

    fig_qoi.tight_layout()
    _save_png(fig_qoi, "mesh_study_qoi_plateaus.png")

    # 3. Computational Cost & Centerline Profile Convergence
    fig_cost, (ax_cost, ax_prof) = plt.subplots(1, 2, figsize=(13.2, 4.5))
    ref_rep = reports["config_E_mixed_bottom_flux"]
    nodes = [e.n_nodes for e in ref_rep.entries]
    times = [e.solve_time_ms for e in ref_rep.entries]

    ax_cost.bar(x_idx, times, color="#3182bd", alpha=0.78, label="Solve time [ms]")
    ax_cost.set_xticks(x_idx)
    ax_cost.set_xticklabels(short_labels, fontsize=8)
    ax_cost.set_ylabel("Solve Time [ms]", color="#3182bd")
    ax_cost.set_title("(a) Computational Cost vs. COMSOL Mesh Preset (1.0 × 0.6 m)")
    ax_cost.grid(True, axis="y", linestyle="--", alpha=0.4)

    ax_nodes = ax_cost.twinx()
    ax_nodes.plot(x_idx, nodes, "o-", color="#d95f02", linewidth=2.0, label="Total nodes N")
    ax_nodes.set_ylabel("Total Grid Nodes N", color="#d95f02")
    h1, l1 = ax_cost.get_legend_handles_labels()
    h2, l2 = ax_nodes.get_legend_handles_labels()
    ax_cost.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.3)

    showcase_rep = reports["config_D_high_flux_cooling"]
    selected_presets = ["extremely_coarse", "coarse", "normal", "fine", "extremely_fine"]
    styles = ["o--", "s--", "^-.", "-", "-"]
    widths = [1.5, 1.5, 1.8, 2.0, 2.4]
    for preset, st, lw in zip(selected_presets, styles, widths):
        x_arr, t_arr = showcase_rep.profiles_x[preset]
        ax_prof.plot(x_arr, t_arr, st, linewidth=lw, markersize=4, label=preset)

    ax_prof.grid(True, linestyle="--", alpha=0.45)
    ax_prof.set_xlabel("x [m]")
    ax_prof.set_ylabel(f"Centerline Temperature T(x, Ly/2) [{showcase_rep.temperature_unit}]")
    ax_prof.set_title("(b) Centerline Convergence — config_D_high_flux_cooling")
    ax_prof.legend(fontsize=8.3)

    fig_cost.tight_layout()
    _save_png(fig_cost, "mesh_study_cost_and_profiles.png")

    serialized_studies: dict[str, object] = {}
    for name, rep in reports.items():
        serialized_studies[name] = {
            "material_name": rep.material_name,
            "tolerance_pct": rep.tolerance_pct,
            "independent_preset": rep.independent_preset,
            "is_exact_linear": rep.is_exact_linear,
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
                    "T_mean": e.T_mean,
                    "T_max": e.T_max,
                    "Q_right": e.Q_right,
                    "q_mag_max": e.q_mag_max,
                    "residual_rel": e.residual_rel,
                    "energy_balance": e.energy_balance,
                    "solve_time_ms": e.solve_time_ms,
                    "delta_max": e.delta_max,
                    "err_ref_max": e.err_ref_max,
                }
                for e in rep.entries
            ],
        }
    return serialized_studies


def build_overleaf_zip() -> Path | None:
    """Bundle `main.tex`, `references.bib`, and `figures/*.png` into `overleaf_upload.zip`."""
    tex_path = REPORT_DIR / "main.tex"
    bib_path = REPORT_DIR / "references.bib"
    if not tex_path.is_file() or not bib_path.is_file():
        return None

    with zipfile.ZipFile(OVERLEAF_ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(tex_path, arcname="main.tex")
        zf.write(bib_path, arcname="references.bib")
        for img in sorted(FIGURES_DIR.glob("*.png")):
            zf.write(img, arcname=f"figures/{img.name}")
    return OVERLEAF_ZIP_PATH


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    print("1. Generating analytical verification benchmarks...")
    verification_data = generate_verification_benchmarks()

    print(f"2. Generating 5-case showcase figures at preset '{SHOWCASE_PRESET}'...")
    cases_data = {name: generate_case_figures(name) for name in CASE_NAMES}

    print("3. Running 9-level COMSOL mesh independence sweeps and generating study plots...")
    mesh_study_data = generate_mesh_study_figures()

    payload = {
        "showcase_preset": SHOWCASE_PRESET,
        "tolerance_pct": TOLERANCE_PCT,
        "verification": verification_data,
        "cases": cases_data,
        "mesh_study": mesh_study_data,
    }
    METRICS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"4. Wrote exact solver metrics to: {METRICS_PATH}")

    zip_path = build_overleaf_zip()
    if zip_path is not None:
        print(f"5. Updated Overleaf upload bundle: {zip_path}")
    else:
        print("5. Skipped Overleaf zip (main.tex / references.bib not yet created).")

    png_count = len(list(FIGURES_DIR.glob("*.png")))
    print(f"Done — {png_count} figures generated in {FIGURES_DIR}.")


if __name__ == "__main__":
    main()

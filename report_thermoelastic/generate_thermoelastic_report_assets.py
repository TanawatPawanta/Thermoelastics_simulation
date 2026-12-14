"""Generate publication-grade figures and metrics for report_thermoelastic/.

Runs all 5 verification benchmarks, solves Cases K, L, M (plus bottom-heated
extended Cases K2 and L2) under plane_stress and plane_strain, performs a
12-level isotropic mesh independence study (dx = dz = h from 0.050 m down to
0.0015 m, up to 535,736 mechanical DOFs) on Cases K2, L2, and M with explicit
center-point temperature and displacement tracking, saves all numbers to
report_thermoelastic/generated_metrics.json, and renders 12 high-DPI PNG
figures under report_thermoelastic/figures/ without writing to result/.
"""

from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config_loader import (
    load_config,
    parse_config,
    with_mechanics_model,
    with_mesh_resolution,
)
from src.heat_solver import solve_steady_state_heat
from src.thermoelastic_solver import (
    extract_field_horizontal_slice,
    extract_field_vertical_slice,
    solve_mechanical_deformation,
    solve_thermoelastic,
)

REPORT_DIR = Path(__file__).resolve().parent
FIGURES_DIR = REPORT_DIR / "figures"
METRICS_PATH = REPORT_DIR / "generated_metrics.json"

CONFIG_PATHS = {
    "K": REPO_ROOT / "configs" / "config_K_thermoelastic_free_plate.yaml",
    "K2": REPO_ROOT / "configs" / "config_K2_thermoelastic_bottom_heat.yaml",
    "L": REPO_ROOT / "configs" / "config_L_thermoelastic_bimetallic.yaml",
    "L2": REPO_ROOT / "configs" / "config_L2_thermoelastic_bimetallic_bottom_heat.yaml",
    "M": REPO_ROOT / "configs" / "config_M_thermoelastic_3plates.yaml",
}

# 12 isotropic levels (dx = dz = h), extended down to 0.0020 m and 0.0015 m
H_LEVELS_12: list[float] = [
    0.0500,
    0.0250,
    0.0200,
    0.0125,
    0.0100,
    0.00625,
    0.0050,
    0.0040,
    0.003125,
    0.0025,
    0.0020,
    0.0015,
]

# 10 levels for Case L Timoshenko benchmark curve (Fig. 2b)
H_LEVELS_L_TIMO: list[float] = H_LEVELS_12[:10]

DPI = 300

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.6,
    "ytick.labelsize": 8.6,
    "legend.fontsize": 8.0,
    "figure.titlesize": 12.0,
})


def _eval_bilinear(x_1d: np.ndarray, z_1d: np.ndarray, field: np.ndarray, xq: float, zq: float) -> float:
    """Evaluate 2D field (nz, nx) at exact (xq, zq) via nodal lookup or bilinear interpolation."""
    ix = int(np.searchsorted(x_1d, xq))
    iz = int(np.searchsorted(z_1d, zq))
    ix0 = max(0, min(ix - 1, len(x_1d) - 2))
    ix1 = ix0 + 1
    iz0 = max(0, min(iz - 1, len(z_1d) - 2))
    iz1 = iz0 + 1
    if ix < len(x_1d) and abs(x_1d[ix] - xq) < 1e-12:
        ix0 = ix1 = ix
    if iz < len(z_1d) and abs(z_1d[iz] - zq) < 1e-12:
        iz0 = iz1 = iz

    tx = 0.0 if ix0 == ix1 else float((xq - x_1d[ix0]) / (x_1d[ix1] - x_1d[ix0]))
    tz = 0.0 if iz0 == iz1 else float((zq - z_1d[iz0]) / (z_1d[iz1] - z_1d[iz0]))

    v00 = float(field[iz0, ix0])
    v10 = float(field[iz0, ix1])
    v01 = float(field[iz1, ix0])
    v11 = float(field[iz1, ix1])
    return (1.0 - tx) * (1.0 - tz) * v00 + tx * (1.0 - tz) * v10 + (1.0 - tx) * tz * v01 + tx * tz * v11


def _make_single_raw(
    *,
    lx: float = 1.0,
    lz: float = 0.6,
    dx: float = 0.05,
    dz: float = 0.05,
    E: float = 70e9,
    nu: float = 0.30,
    alpha: float = 20e-6,
    T_bc: float = 120.0,
    T_ref: float = 20.0,
    model: str = "plane_stress",
    mech_bcs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if mech_bcs is None:
        mech_bcs = {
            "left": {"type": "roller_x"},
            "right": {"type": "free"},
            "bottom": {"type": "roller_z"},
            "top": {"type": "free"},
        }
    return {
        "material": {
            "name": "Benchmark Alloy",
            "thermal_conductivity": 150.0,
            "youngs_modulus": E,
            "poissons_ratio": nu,
            "thermal_expansion": alpha,
        },
        "geometry": {"length_x": lx, "length_z": lz},
        "mesh": {"dx": dx, "dz": dz},
        "boundary_conditions": {
            "left": {"type": "dirichlet", "value": T_bc},
            "right": {"type": "dirichlet", "value": T_bc},
            "top": {"type": "dirichlet", "value": T_bc},
            "bottom": {"type": "dirichlet", "value": T_bc},
        },
        "mechanics": {
            "enabled": True,
            "model": model,
            "reference_temperature": T_ref,
            "boundary_conditions": mech_bcs,
        },
    }


def timoshenko_tip_deflection(cfg) -> float:
    """1D Timoshenko (1925) analytical bimetallic cantilever tip deflection [m]."""
    p1, p2 = cfg.resolved_plates
    H1, H2 = p1.length_z, p2.length_z
    E1 = p1.material.youngs_modulus or 0.0
    E2 = p2.material.youngs_modulus or 0.0
    a1 = p1.material.thermal_expansion or 0.0
    a2 = p2.material.thermal_expansion or 0.0
    dT = 120.0 - cfg.mechanics.reference_temperature
    m = H1 / H2
    n = E1 / E2
    H_tot = H1 + H2
    kappa = (
        6.0 * (a1 - a2) * dT * ((1.0 + m) ** 2)
    ) / (H_tot * (3.0 * ((1.0 + m) ** 2) + (1.0 + m * n) * (m ** 2 + 1.0 / (m * n))))
    return 0.5 * kappa * (cfg.geometry.length_x ** 2)


def run_verification_benchmarks() -> dict[str, Any]:
    """Run all 5 analytical & manufactured-solution verification benchmarks."""
    bench: dict[str, Any] = {}

    b1: dict[str, Any] = {}
    for model in ("plane_stress", "plane_strain"):
        cfg = parse_config(_make_single_raw(model=model))
        res = solve_thermoelastic(cfg)
        alpha, nu, dT = 20e-6, 0.30, 100.0
        eff_alpha = alpha if model == "plane_stress" else (1.0 + nu) * alpha
        b1[model] = {
            "ux_max_err_m": float(np.max(np.abs(res.ux - eff_alpha * dT * res.thermal.X))),
            "uz_max_err_m": float(np.max(np.abs(res.uz - eff_alpha * dT * res.thermal.Z))),
            "max_inplane_stress_Pa": float(
                max(np.max(np.abs(res.sigma_xx)), np.max(np.abs(res.sigma_zz)), np.max(np.abs(res.tau_xz)))
            ),
            "sigma_yy_mean_MPa": float(np.mean(res.sigma_yy) / 1e6),
            "residual_rel": res.residual_rel,
        }
    bench["free_expansion"] = b1

    b2: dict[str, Any] = {}
    clamped = {s: {"type": "fixed"} for s in ("left", "right", "top", "bottom")}
    for model in ("plane_stress", "plane_strain"):
        cfg = parse_config(_make_single_raw(model=model, mech_bcs=clamped))
        res = solve_thermoelastic(cfg)
        E, nu, alpha, dT = 70e9, 0.30, 20e-6, 100.0
        beta = (E * alpha / (1.0 - nu)) if model == "plane_stress" else (E * alpha / (1.0 - 2.0 * nu))
        exact_sigma = -beta * dT
        b2[model] = {
            "exact_sigma_MPa": exact_sigma / 1e6,
            "max_u_m": float(np.max(res.u_mag)),
            "sigma_xx_err_Pa": float(np.max(np.abs(res.sigma_xx - exact_sigma))),
            "sigma_zz_err_Pa": float(np.max(np.abs(res.sigma_zz - exact_sigma))),
            "residual_rel": res.residual_rel,
        }
    bench["clamped_compression"] = b2

    E, nu = 100e9, 0.25
    mu = E / (2.0 * (1.0 + nu))
    lam = E * nu / (1.0 - nu ** 2)
    h_mms = [0.05, 0.025, 0.0125]
    errs_mms: list[float] = []
    for h in h_mms:
        cfg = parse_config(
            _make_single_raw(
                lx=1.0, lz=1.0, dx=h, dz=h, E=E, nu=nu, alpha=0.0,
                T_bc=20.0, T_ref=20.0, mech_bcs=clamped,
            )
        )
        th = solve_steady_state_heat(cfg)
        X, Z = th.X, th.Z
        kx, kz = math.pi, math.pi
        sx, cx = np.sin(kx * X), np.cos(kx * X)
        sz, cz = np.sin(kz * Z), np.cos(kz * Z)
        ux_ex = 1e-3 * sx * sz
        uz_ex = 0.5e-3 * sx * sz
        fx = -((lam + 2.0 * mu) * (-(kx ** 2) * ux_ex) + mu * (-(kz ** 2) * ux_ex) + (lam + mu) * (0.5e-3 * kx * kz * cx * cz))
        fz = -(mu * (-(kx ** 2) * uz_ex) + (lam + 2.0 * mu) * (-(kz ** 2) * uz_ex) + (lam + mu) * (1e-3 * kx * kz * cx * cz))
        res = solve_mechanical_deformation(cfg, th, body_force=(fx, fz))
        errs_mms.append(max(float(np.max(np.abs(res.ux - ux_ex))), float(np.max(np.abs(res.uz - uz_ex)))))
    bench["manufactured_2d"] = {
        "h_values": h_mms,
        "linf_errors_m": errs_mms,
        "rates": [float(math.log2(errs_mms[0] / errs_mms[1])), float(math.log2(errs_mms[1] / errs_mms[2]))],
    }

    alpha_m, dT_m = 18e-6, 100.0
    raw_2p = {
        "geometry": {"length_x": 1.0},
        "plates": [
            {
                "name": "StiffLower", "length_z": 0.25,
                "material": {"name": "Mat1", "thermal_conductivity": 200.0, "youngs_modulus": 200e9, "poissons_ratio": 0.30, "thermal_expansion": alpha_m},
            },
            {
                "name": "SoftUpper", "length_z": 0.35,
                "material": {"name": "Mat2", "thermal_conductivity": 50.0, "youngs_modulus": 70e9, "poissons_ratio": 0.30, "thermal_expansion": alpha_m},
            },
        ],
        "mesh": {"dx": 0.05, "dz": 0.025},
        "boundary_conditions": {s: {"type": "dirichlet", "value": 120.0} for s in ("left", "right", "top", "bottom")},
        "mechanics": {
            "enabled": True, "model": "plane_stress", "reference_temperature": 20.0,
            "boundary_conditions": {"left": {"type": "roller_x"}, "right": {"type": "free"}, "bottom": {"type": "roller_z"}, "top": {"type": "free"}},
        },
    }
    res_2p = solve_thermoelastic(parse_config(raw_2p))
    bench["two_plate_matched_alpha"] = {
        "ux_max_err_m": float(np.max(np.abs(res_2p.ux - alpha_m * dT_m * res_2p.thermal.X))),
        "uz_max_err_m": float(np.max(np.abs(res_2p.uz - alpha_m * dT_m * res_2p.thermal.Z))),
        "max_sigma_vm_Pa": float(np.max(res_2p.sigma_vm)),
        "residual_rel": res_2p.residual_rel,
    }

    # Benchmark 5: Case L Timoshenko analytical + 10-level convergence curve
    cfg_L = load_config(CONFIG_PATHS["L"])
    l_timo_curve: list[dict[str, float]] = []
    for h in H_LEVELS_L_TIMO:
        cfg_h = with_mesh_resolution(cfg_L, dx=h, dz=h)
        res_h = solve_thermoelastic(cfg_h)
        l_timo_curve.append({
            "h": h,
            "uz_tip_mm": _eval_bilinear(res_h.thermal.x, res_h.thermal.z, res_h.uz, 1.0, 0.10) * 1e3,
        })
        del res_h
        gc.collect()
    bench["timoshenko_case_L"] = {
        "uz_tip_analytical_mm": timoshenko_tip_deflection(cfg_L) * 1e3,
        "uz_center_analytical_mm": 0.25 * timoshenko_tip_deflection(cfg_L) * 1e3,
        "convergence_curve": l_timo_curve,
    }
    return bench


def summarize_result(cfg, res, solve_ms: float) -> dict[str, Any]:
    """Extract thermal, mechanical, and exact center-point (Lx/2, Lz/2) metrics."""
    th = res.thermal
    nx, nz = cfg.grid.nx, cfg.grid.nz
    xc = 0.5 * cfg.geometry.length_x
    zc = 0.5 * cfg.geometry.length_z

    t_c = _eval_bilinear(th.x, th.z, th.T, xc, zc)
    ux_c = _eval_bilinear(th.x, th.z, res.ux, xc, zc) * 1e3
    uz_c = _eval_bilinear(th.x, th.z, res.uz, xc, zc) * 1e3
    umag_c = math.hypot(ux_c, uz_c)
    svm_c = _eval_bilinear(th.x, th.z, res.sigma_vm, xc, zc) / 1e6
    uz_tip = _eval_bilinear(th.x, th.z, res.uz, cfg.geometry.length_x, zc) * 1e3
    ux_tip = _eval_bilinear(th.x, th.z, res.ux, cfg.geometry.length_x, zc) * 1e3

    return {
        "nx": nx,
        "nz": nz,
        "nodes": nx * nz,
        "mech_dofs": 2 * nx * nz,
        "solve_ms": solve_ms,
        "center_coord": [xc, zc],
        "T_center": t_c,
        "T_min": float(np.min(th.T)),
        "T_max": float(np.max(th.T)),
        "T_mean": float(np.mean(th.T)),
        "q_mag_max": float(np.max(th.q_mag)),
        "thermal_residual_rel": th.residual_rel,
        "ux_center_mm": ux_c,
        "uz_center_mm": uz_c,
        "u_mag_center_mm": umag_c,
        "u_mag_max_mm": float(np.max(res.u_mag) * 1e3),
        "ux_min_mm": float(np.min(res.ux) * 1e3),
        "ux_max_mm": float(np.max(res.ux) * 1e3),
        "uz_min_mm": float(np.min(res.uz) * 1e3),
        "uz_max_mm": float(np.max(res.uz) * 1e3),
        "uz_tip_mid_mm": uz_tip,
        "ux_tip_mid_mm": ux_tip,
        "sigma_vm_max_MPa": float(np.max(res.sigma_vm) / 1e6),
        "sigma_vm_center_MPa": svm_c,
        "sigma_xx_min_MPa": float(np.min(res.sigma_xx) / 1e6),
        "sigma_xx_max_MPa": float(np.max(res.sigma_xx) / 1e6),
        "sigma_zz_min_MPa": float(np.min(res.sigma_zz) / 1e6),
        "sigma_zz_max_MPa": float(np.max(res.sigma_zz) / 1e6),
        "sigma_yy_min_MPa": float(np.min(res.sigma_yy) / 1e6),
        "sigma_yy_max_MPa": float(np.max(res.sigma_yy) / 1e6),
        "tau_xz_abs_max_MPa": float(np.max(np.abs(res.tau_xz)) / 1e6),
        "mech_residual_rel": res.residual_rel,
    }


def run_12level_isotropic_study() -> dict[str, Any]:
    """Run 12-level dx = dz = h mesh independence study on Cases K2, L2, and M."""
    study: dict[str, Any] = {"h_levels": H_LEVELS_12, "cases": {}}
    for key in ("K2", "L2", "M"):
        base_cfg = load_config(CONFIG_PATHS[key])
        rows: list[dict[str, Any]] = []
        print(f"Running 12-level isotropic study for Case {key}...")
        for lv_idx, h in enumerate(H_LEVELS_12, start=1):
            cfg_h = with_mesh_resolution(base_cfg, dx=h, dz=h)
            t0 = time.perf_counter()
            th = solve_steady_state_heat(cfg_h)
            t1 = time.perf_counter()
            res = solve_mechanical_deformation(cfg_h, th)
            t2 = time.perf_counter()
            row = summarize_result(cfg_h, res, (t2 - t0) * 1e3)
            row["level"] = lv_idx
            row["h"] = h
            row["thermal_ms"] = (t1 - t0) * 1e3
            row["mech_ms"] = (t2 - t1) * 1e3
            rows.append(row)
            print(
                f"  Case {key} L{lv_idx:02d} h={h:.5f} m ({row['nx']}x{row['nz']}, {row['mech_dofs']} DOFs): "
                f"Tc={row['T_center']:.4f} C, |u|c={row['u_mag_center_mm']:.5f} mm, "
                f"u_max={row['u_mag_max_mm']:.5f} mm, {row['solve_ms']:.1f} ms"
            )
            del th, res
            gc.collect()

        ref = rows[-1]
        for idx, r in enumerate(rows):
            for metric, err_key in (
                ("T_center", "T_center_rel_err_pct"),
                ("u_mag_center_mm", "u_center_rel_err_pct"),
                ("u_mag_max_mm", "u_max_rel_err_pct"),
                ("uz_tip_mid_mm", "uz_tip_rel_err_pct"),
                ("sigma_vm_center_MPa", "sigma_vm_center_rel_err_pct"),
            ):
                denom = abs(ref[metric])
                r[err_key] = (abs(r[metric] - ref[metric]) / denom * 100.0) if denom > 1e-12 else 0.0

        def _obs_order(val_key: str) -> float | None:
            # Dyadic triple: h = 0.010 (idx 4), 0.005 (idx 6), 0.0025 (idx 9)
            v1, v2, v3 = rows[4][val_key], rows[6][val_key], rows[9][val_key]
            d1, d2 = abs(v1 - v2), abs(v2 - v3)
            return float(math.log2(d1 / d2)) if (d1 > 1e-12 and d2 > 1e-12) else None

        rec_05 = next(
            (r["h"] for r in rows if r["T_center_rel_err_pct"] < 0.5 and r["u_center_rel_err_pct"] < 0.5),
            rows[-1]["h"],
        )
        rec_01 = next(
            (r["h"] for r in rows if r["T_center_rel_err_pct"] < 0.1 and r["u_center_rel_err_pct"] < 0.1),
            rows[-1]["h"],
        )

        study["cases"][key] = {
            "levels": rows,
            "obs_order_u_center_dyadic": _obs_order("u_mag_center_mm"),
            "obs_order_T_center_dyadic": _obs_order("T_center"),
            "obs_order_uz_tip_dyadic": _obs_order("uz_tip_mid_mm") if key == "L2" else None,
            "recommended_h_0p5pct": rec_05,
            "recommended_h_0p1pct": rec_01,
        }
    return study


# ==============================================================================
# Figure Generation (12 figures, all titled "Fig. X <figurename>")
# ==============================================================================

def _extract_layer_polygon(Xd, Zd, x0_idx, x1_idx, z0_idx, z1_idx):
    bottom = np.column_stack([Xd[z0_idx, x0_idx:x1_idx + 1], Zd[z0_idx, x0_idx:x1_idx + 1]])
    right = np.column_stack([Xd[z0_idx:z1_idx + 1, x1_idx], Zd[z0_idx:z1_idx + 1, x1_idx]])
    top = np.column_stack([Xd[z1_idx, x0_idx:x1_idx + 1][::-1], Zd[z1_idx, x0_idx:x1_idx + 1][::-1]])
    left = np.column_stack([Xd[z0_idx:z1_idx + 1, x0_idx][::-1], Zd[z0_idx:z1_idx + 1, x0_idx][::-1]])
    return np.vstack([bottom, right, top, left])


def _overlay_interfaces(ax, th) -> None:
    for z_int in th.interface_z:
        ax.axhline(z_int, color="white", linewidth=2.2, alpha=0.85, zorder=4)
        ax.axhline(z_int, color="black", linestyle="--", linewidth=1.1, alpha=0.95, zorder=5)


def make_fig01_architecture_and_stencil() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=DPI, gridspec_kw={"width_ratios": [1.08, 1.0]})
    fig.suptitle("Fig. 1 Coupled Thermoelastic Solver Architecture and Discretization", fontweight="bold", y=0.98)

    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 10)
    ax1.axis("off")
    ax1.set_title("(a) Weakly Coupled Thermal-Mechanical Pipeline", fontweight="bold", pad=6)

    boxes = [
        (0.6, 7.6, 8.8, 1.6, "#eef4fb", "#2c5f8a",
         "1. YAML Config & Interface-Aligned XZ Grid\n(Lx, plates H_m, k_m, E_m, nu_m, alpha_m, dx, dz, thermal & mech BCs)"),
        (0.6, 5.2, 8.8, 1.6, "#fff3e6", "#b85d19",
         "2. Thermal Solver (Conservative Vertex-Centered FVM)\n-div(k grad T) = Q  ->  T(x,z), q=(qx,qz), Delta T = T - T_ref"),
        (0.6, 2.8, 8.8, 1.6, "#eaf7ee", "#2e7d32",
         "3. Mechanical Solver (2nd-Order Navier-Cauchy FDM)\nA_mech u = b_mech(Delta T)  ->  ux(x,z), uz(x,z)  [plane stress / strain]"),
        (0.6, 0.4, 8.8, 1.6, "#f5eef8", "#6a1b9a",
         "4. Post-Processing & Diagnostics\nStrains (eps_xx, eps_zz, gamma_xz), Stresses (sigma_xx, sigma_zz, tau_xz, sigma_vM)"),
    ]
    for x, y, w, h, fc, ec, txt in boxes:
        ax1.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.18", facecolor=fc, edgecolor=ec, lw=1.4))
        ax1.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.3, color="#1a1a1a")
    for y_top, y_bot in [(7.55, 6.88), (5.15, 4.48), (2.75, 2.08)]:
        ax1.annotate("", xy=(5.0, y_bot), xytext=(5.0, y_top), arrowprops=dict(arrowstyle="->", color="#333333", lw=1.8))

    ax2.set_xlim(-1.55, 2.35)
    ax2.set_ylim(-2.45, 2.55)
    ax2.set_aspect("equal")
    ax2.set_title("(b) Multi-Material Interface Stencil (2nd-Order FDM)", fontweight="bold", pad=6)
    ax2.add_patch(Rectangle((-1.4, 0.0), 3.6, 2.35, facecolor="#dce9f5", edgecolor="none", alpha=0.75, zorder=1))
    ax2.add_patch(Rectangle((-1.4, -2.35), 3.6, 2.35, facecolor="#f5dfd0", edgecolor="none", alpha=0.75, zorder=1))
    ax2.axhline(0.0, color="#111111", linestyle="--", lw=2.0, zorder=3)
    for gx in (-1, 0, 1):
        ax2.axvline(gx, color="#999999", lw=0.7, ls=":", zorder=2)
    for gy in (-2, -1, 0, 1, 2):
        ax2.axhline(gy, color="#999999", lw=0.7, ls=":", zorder=2)

    ax2.scatter([0], [0], s=95, color="#c62828", edgecolor="black", zorder=6, label="Interface node (i, j)")
    ax2.scatter([0, 0], [1, 2], s=65, color="#1565c0", zorder=6, label="Upper 3-pt stencil (+)")
    ax2.scatter([0, 0], [-1, -2], s=65, color="#bf360c", zorder=6, label="Lower 3-pt stencil (-)")
    ax2.scatter([-1, 1], [0, 0], s=60, color="#2e7d32", zorder=6, label="Tangential central pts")
    ax2.plot([0, 0], [0, 2], color="#1565c0", lw=1.8, zorder=5)
    ax2.plot([0, 0], [0, -2], color="#bf360c", lw=1.8, zorder=5)
    ax2.plot([-1, 1], [0, 0], color="#2e7d32", lw=1.8, zorder=5)
    ax2.text(1.25, 1.55, "Plate m+1\n" + r"($E_+, \nu_+, \alpha_+$)", fontsize=8.5, fontweight="bold", color="#10365c")
    ax2.text(1.25, -1.65, "Plate m\n" + r"($E_-, \nu_-, \alpha_-$)", fontsize=8.5, fontweight="bold", color="#612207")
    ax2.text(0.14, 0.20, r"$\mathbf{u}^- = \mathbf{u}^+$", fontsize=8.2, fontweight="bold", color="#8e0000")
    ax2.text(0.14, -0.45, r"$\tau_{xz}^- = \tau_{xz}^+,\ \sigma_{zz}^- = \sigma_{zz}^+$", fontsize=8.0, color="#111111",
             bbox=dict(boxstyle="round,pad=0.18", facecolor="white", alpha=0.88, edgecolor="#777777"))
    ax2.set_xticks([-1, 0, 1])
    ax2.set_xticklabels([r"$x_{i-1}$", r"$x_i$", r"$x_{i+1}$"])
    ax2.set_yticks([-2, -1, 0, 1, 2])
    ax2.set_yticklabels([r"$z_{j-2}$", r"$z_{j-1}$", r"$z_{\mathrm{int}}$", r"$z_{j+1}$", r"$z_{j+2}$"])
    ax2.legend(loc="upper left", fontsize=7.4, framealpha=0.92)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(FIGURES_DIR / "fig01_architecture_and_stencil.png", dpi=DPI)
    plt.close(fig)


def make_fig02_verification_convergence(bench: dict[str, Any]) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6), dpi=DPI)
    fig.suptitle("Fig. 2 Verification Benchmarks and Spatial Convergence", fontweight="bold", y=0.98)

    h_vals = np.array(bench["manufactured_2d"]["h_values"])
    errs = np.array(bench["manufactured_2d"]["linf_errors_m"])
    rates = bench["manufactured_2d"]["rates"]
    ax1.loglog(h_vals, errs, "o-", color="#1565c0", lw=2.0, markersize=7, label=f"2D Navier-Cauchy FDM (rates: {rates[0]:.2f}, {rates[1]:.2f})")
    ax1.loglog(h_vals, errs[0] * (h_vals / h_vals[0]) ** 2, "k--", lw=1.3, label=r"Reference $O(h^2)$ slope")
    ax1.invert_xaxis()
    ax1.grid(True, which="both", ls=":", alpha=0.55)
    ax1.set_xlabel(r"Grid spacing $h = \Delta x = \Delta z$ [m]")
    ax1.set_ylabel(r"$L_\infty$ displacement error $\|\mathbf{u} - \mathbf{u}_{\mathrm{exact}}\|_\infty$ [m]")
    ax1.set_title("(a) 2D Manufactured Navier-Cauchy Convergence", fontweight="bold")
    ax1.legend(loc="lower left", framealpha=0.92)

    curve = bench["timoshenko_case_L"]["convergence_curve"]
    hs = [r["h"] for r in curve]
    uz_tips = [r["uz_tip_mm"] for r in curve]
    timo_mm = bench["timoshenko_case_L"]["uz_tip_analytical_mm"]
    ax2.semilogx(hs, uz_tips, "s-", color="#c62828", lw=2.0, markersize=6, label="2D Navier-Cauchy FDM ($u_z(1.0, 0.10)$)")
    ax2.axhline(timo_mm, color="#2e7d32", ls="--", lw=1.7, label=f"1D Timoshenko (1925): {timo_mm:.3f} mm")
    ax2.invert_xaxis()
    ax2.grid(True, which="both", ls=":", alpha=0.55)
    ax2.set_xlabel(r"Isotropic grid spacing $h = \Delta x = \Delta z$ [m]")
    ax2.set_ylabel(r"Mid-plane tip deflection $u_z(1.0, 0.10)$ [mm]")
    ax2.set_title("(b) Case L Bimetallic Tip Deflection vs. Timoshenko", fontweight="bold")
    ax2.legend(loc="best", framealpha=0.92)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(FIGURES_DIR / "fig02_verification_convergence.png", dpi=DPI)
    plt.close(fig)


def make_fig03_case_K_overview(cfg_K, res_K) -> None:
    th = res_K.thermal
    Lx, Lz = cfg_K.geometry.length_x, cfg_K.geometry.length_z
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), dpi=DPI)
    fig.suptitle("Fig. 3 Case K Single-Plate Thermal Expansion and Bowing (Aluminum 6061)", fontweight="bold", y=0.98)

    ax = axes[0, 0]
    cf = ax.contourf(th.X, th.Z, th.T, levels=20, cmap="inferno")
    cs = ax.contour(th.X, th.Z, th.T, levels=10, colors="white", linewidths=0.7, alpha=0.75)
    ax.clabel(cs, inline=True, fontsize=7.5, fmt="%.0f")
    stride = 5
    ax.quiver(th.X[::stride, ::stride], th.Z[::stride, ::stride], th.qx[::stride, ::stride], th.qz[::stride, ::stride], color="cyan", alpha=0.8, pivot="mid")
    fig.colorbar(cf, ax=ax, pad=0.03, label="Temperature [°C]")
    ax.set_aspect("equal"); ax.set_xlabel("x [m]"); ax.set_ylabel("z [m]")
    ax.set_title("(a) Temperature Field $T(x,z)$ and Heat Flux", fontweight="bold")

    ax = axes[0, 1]
    scale = 45.0
    Xd, Zd = th.X + scale * res_K.ux, th.Z + scale * res_K.uz
    im = ax.pcolormesh(Xd, Zd, res_K.u_mag * 1e3, shading="auto", cmap="plasma")
    ax.plot([0, Lx, Lx, 0, 0], [0, 0, Lz, Lz, 0], "k--", lw=1.3, label="Original outline")
    ax.plot([0, 0], [0, Lz], color="#0277bd", lw=3.0, ls=(0, (3, 1.5)), label="Roller-x / Roller-z")
    ax.plot([0, Lx], [0, 0], color="#0277bd", lw=3.0, ls=(0, (3, 1.5)))
    fig.colorbar(im, ax=ax, pad=0.03, label="Displacement |u| [mm]")
    ax.set_aspect("equal"); ax.set_xlim(-0.04, 1.12); ax.set_ylim(-0.04, 0.70); ax.set_xlabel("x [m]"); ax.set_ylabel("z [m]")
    ax.set_title(f"(b) Deformed Shape ({scale:.0f}x scale) and Roller BCs", fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.6, framealpha=0.9)

    ax = axes[1, 0]
    im_s = ax.pcolormesh(th.X, th.Z, res_K.sigma_vm / 1e6, shading="auto", cmap="turbo")
    fig.colorbar(im_s, ax=ax, pad=0.03, label=r"von Mises $\sigma_{\mathrm{vM}}$ [MPa]")
    ax.set_aspect("equal"); ax.set_xlabel("x [m]"); ax.set_ylabel("z [m]")
    ax.set_title(r"(c) von Mises Equivalent Stress $\sigma_{\mathrm{vM}}$ [MPa]", fontweight="bold")

    ax = axes[1, 1]
    ux_v = extract_field_vertical_slice(res_K, "ux", 0.50) * 1e3
    uz_v = extract_field_vertical_slice(res_K, "uz", 0.50) * 1e3
    sxx_v = extract_field_vertical_slice(res_K, "sigma_xx", 0.50) / 1e6
    l1 = ax.plot(th.z, ux_v, color="#1565c0", lw=2.0, label=r"$u_x(0.50, z)$ [mm]")
    l2 = ax.plot(th.z, uz_v, color="#2e7d32", lw=2.0, ls="--", label=r"$u_z(0.50, z)$ [mm]")
    ax.set_xlabel("z [m]"); ax.set_ylabel("Displacement [mm]"); ax.grid(True, ls=":", alpha=0.55)
    ax_r = ax.twinx()
    l3 = ax_r.plot(th.z, sxx_v, color="#c62828", lw=2.0, ls="-.", label=r"$\sigma_{xx}(0.50, z)$ [MPa]")
    ax_r.set_ylabel(r"Normal Stress $\sigma_{xx}$ [MPa]", color="#c62828")
    ax_r.tick_params(axis="y", colors="#c62828")
    lines = l1 + l2 + l3
    ax.legend(lines, [ln.get_label() for ln in lines], loc="upper right", fontsize=7.8, framealpha=0.92)
    ax.set_title("(d) Vertical Centerline Profiles at $x = 0.50$ m", fontweight="bold")

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    fig.savefig(FIGURES_DIR / "fig03_case_K_overview.png", dpi=DPI)
    plt.close(fig)


def make_fig04_case_L_bimetallic_bending(cfg_L, res_L) -> None:
    th = res_L.thermal
    X, Z, ux, uz = th.X, th.Z, res_L.ux, res_L.uz
    iface_j = int(np.argmin(np.abs(th.z - 0.10)))
    tip_i, top_j = X.shape[1] - 1, Z.shape[0] - 1
    tip_ux_mm, tip_uz_mm = ux[iface_j, tip_i] * 1e3, uz[iface_j, tip_i] * 1e3

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.6, 7.2), dpi=DPI, gridspec_kw={"height_ratios": [1.0, 1.15], "hspace": 0.36})
    fig.suptitle("Fig. 4 Case L Bimetallic Cantilever Domain and Thermal Bending", fontweight="bold", y=0.97)

    Lx, H1, H2 = 1.00, 0.10, 0.10
    ax1.add_patch(Rectangle((-0.055, -0.045), 0.055, 0.29, facecolor="#e0e0e0", edgecolor="#444444", hatch="////", lw=1.2, zorder=2))
    ax1.plot([0.0, 0.0], [-0.045, 0.245], color="#222222", lw=2.2, zorder=4)
    ax1.add_patch(Rectangle((0.0, 0.0), Lx, H1, facecolor="#d98a5f", edgecolor="#3b2314", lw=1.3, alpha=0.92, zorder=3))
    ax1.add_patch(Rectangle((0.0, H1), Lx, H2, facecolor="#7fa6c9", edgecolor="#1e364d", lw=1.3, alpha=0.92, zorder=3))
    ax1.plot([0.0, Lx], [H1, H1], color="#111111", ls="--", lw=2.0, zorder=5)
    ax1.text(0.50, 0.05, r"Plate 1 (Bottom): Copper C110  |  $H_1 = 0.10\ \mathrm{m},\ \alpha_1 = 16.5\times 10^{-6}\ \mathrm{K}^{-1},\ E_1 = 117\ \mathrm{GPa}$",
             ha="center", va="center", fontsize=8.4, fontweight="bold", color="#231208", zorder=6)
    ax1.text(0.50, 0.15, r"Plate 2 (Top): Invar 36  |  $H_2 = 0.10\ \mathrm{m},\ \alpha_2 = 1.2\times 10^{-6}\ \mathrm{K}^{-1},\ E_2 = 141\ \mathrm{GPa}$",
             ha="center", va="center", fontsize=8.4, fontweight="bold", color="#0c1c2c", zorder=6)
    ax1.annotate("Fixed / Clamped\n" + r"($x = 0$): $u_x = u_z = 0$", xy=(-0.03, 0.10), xytext=(-0.21, 0.10),
                 ha="center", va="center", fontsize=8.4, bbox=dict(boxstyle="round,pad=0.32", facecolor="#f4f4f4", edgecolor="#555555"),
                 arrowprops=dict(arrowstyle="->", color="#333333", lw=1.2), zorder=7)
    ax1.annotate(r"Bonded interface ($z = 0.10\ \mathrm{m}$): continuous $\mathbf{u}, \sigma_{zz}, \tau_{xz}, T, q_z$",
                 xy=(0.78, H1), xytext=(0.76, -0.095), ha="center", va="center", fontsize=8.3,
                 bbox=dict(boxstyle="round,pad=0.28", facecolor="#fff8e1", edgecolor="#9e7b1b"),
                 arrowprops=dict(arrowstyle="->", color="#7a5e0d", lw=1.2, connectionstyle="arc3,rad=0.18"), zorder=7)
    ax1.annotate(r"Top ($z=0.20$ m): Free ($\boldsymbol{\sigma}\cdot\mathbf{n}=\mathbf{0}$)", xy=(0.28, 0.20), xytext=(0.25, 0.312),
                 ha="center", va="center", fontsize=8.3, bbox=dict(boxstyle="round,pad=0.26", facecolor="#eef5fb", edgecolor="#4d79a1"),
                 arrowprops=dict(arrowstyle="->", color="#2e567a", lw=1.2), zorder=7)
    ax1.annotate(r"Bottom ($z=0$): Free ($\boldsymbol{\sigma}\cdot\mathbf{n}=\mathbf{0}$)", xy=(0.24, 0.00), xytext=(0.22, -0.095),
                 ha="center", va="center", fontsize=8.3, bbox=dict(boxstyle="round,pad=0.26", facecolor="#fdf0e9", edgecolor="#a65c37"),
                 arrowprops=dict(arrowstyle="->", color="#8a4420", lw=1.2), zorder=7)
    ax1.annotate("Right tip ($x=1.00$ m):\nFree edge", xy=(1.00, 0.10), xytext=(1.22, 0.10),
                 ha="center", va="center", fontsize=8.3, bbox=dict(boxstyle="round,pad=0.30", facecolor="#f4f4f4", edgecolor="#555555"),
                 arrowprops=dict(arrowstyle="->", color="#333333", lw=1.2), zorder=7)
    ax1.text(0.90, 0.312, r"Uniform heating: $T = 120\,^\circ\mathrm{C},\ T_{\mathrm{ref}} = 20\,^\circ\mathrm{C}$ ($\Delta T = +100\ \mathrm{K}$) | Plane stress",
             ha="center", va="center", fontsize=8.3, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.28", facecolor="#ffeaea", edgecolor="#b23b3b"), zorder=7)
    ax1.set_title("(a) Undeformed Physical Domain ($XZ$ Plane, $1.00\\ \\mathrm{m} \\times 0.20\\ \\mathrm{m}$)", fontweight="bold")
    ax1.set_xlim(-0.34, 1.36); ax1.set_ylim(-0.15, 0.37); ax1.set_xlabel("x [m]"); ax1.set_ylabel("z [m]"); ax1.grid(True, ls=":", alpha=0.35)

    scale = 20.0
    Xd, Zd = X + scale * ux, Z + scale * uz
    ax2.add_patch(Rectangle((0.0, 0.0), Lx, 0.20, facecolor="none", edgecolor="#777777", ls="--", lw=1.3, zorder=2, label="Undeformed outline"))
    ax2.plot([0.0, Lx], [H1, H1], color="#888888", ls=":", lw=1.1, zorder=2)
    ax2.add_patch(Rectangle((-0.055, -0.045), 0.055, 0.41, facecolor="#e0e0e0", edgecolor="#444444", hatch="////", lw=1.2, zorder=2))
    ax2.plot([0.0, 0.0], [-0.045, 0.365], color="#222222", lw=2.2, zorder=4)
    ax2.add_patch(Polygon(_extract_layer_polygon(Xd, Zd, 0, tip_i, 0, iface_j), closed=True, facecolor="#d98a5f", edgecolor="#3b2314", lw=1.3, alpha=0.90, zorder=3, label="Deformed Copper C110 (20x)"))
    ax2.add_patch(Polygon(_extract_layer_polygon(Xd, Zd, 0, tip_i, iface_j, top_j), closed=True, facecolor="#7fa6c9", edgecolor="#1e364d", lw=1.3, alpha=0.90, zorder=3, label="Deformed Invar 36 (20x)"))
    ax2.plot(Xd[iface_j, :], Zd[iface_j, :], color="#111111", lw=1.7, zorder=5)

    x0, z0, xd, zd = X[iface_j, tip_i], Z[iface_j, tip_i], Xd[iface_j, tip_i], Zd[iface_j, tip_i]
    ax2.plot([x0], [z0], "o", color="#555555", markersize=5.0, zorder=6)
    ax2.plot([xd], [zd], "o", color="#c62828", markersize=6.0, zorder=6)
    ax2.annotate("", xy=(xd, zd), xytext=(x0, z0), arrowprops=dict(arrowstyle="->", color="#c62828", lw=1.9), zorder=6)
    ax2.annotate(
        f"Mid-plane tip deflection (true scale):\n$u_z(1.00, 0.10) = {tip_uz_mm:+.3f}$ mm (upward)\n$u_x(1.00, 0.10) = {tip_ux_mm:+.3f}$ mm",
        xy=(xd, zd), xytext=(1.04, 0.425), ha="center", va="center", fontsize=8.4,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#fff3f3", edgecolor="#c62828"),
        arrowprops=dict(arrowstyle="->", color="#c62828", lw=1.2, connectionstyle="arc3,rad=-0.15"), zorder=7,
    )
    ax2.text(
        0.34, 0.425,
        r"Differential expansion: Copper ($\alpha_1 = 16.5\times 10^{-6}\ \mathrm{K}^{-1}$) expands $\approx 13.8\times$ more than Invar." + "\n"
        "Rigid bonding forces internal interface shear and upward (+z) bending.",
        ha="center", va="center", fontsize=8.3, bbox=dict(boxstyle="round,pad=0.32", facecolor="#f7f9fc", edgecolor="#4d79a1"), zorder=7,
    )
    ax2.set_title("(b) Solved Deformed Shape ($20\\times$ Magnified Displacement, Default $51 \\times 21$ Mesh)", fontweight="bold")
    ax2.set_xlim(-0.34, 1.36); ax2.set_ylim(-0.08, 0.51); ax2.set_xlabel("x [m]"); ax2.set_ylabel("z [m]")
    ax2.legend(loc="lower left", fontsize=8.0, framealpha=0.95, ncol=3); ax2.grid(True, ls=":", alpha=0.35)

    fig.subplots_adjust(left=0.07, right=0.98, top=0.89, bottom=0.075, hspace=0.36)
    fig.savefig(FIGURES_DIR / "fig04_case_L_bimetallic_bending.png", dpi=DPI)
    plt.close(fig)


def make_fig05_case_L_stresses_and_interface(res_L) -> dict[str, float]:
    th = res_L.thermal
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 7.2), dpi=DPI)
    fig.suptitle("Fig. 5 Case L Stress Components and Interface Traction Continuity", fontweight="bold", y=0.98)

    for ax, fld, cmap_n, title in (
        (axes[0, 0], res_L.sigma_xx / 1e6, "coolwarm", r"(a) Axial Normal Stress $\sigma_{xx}$ [MPa]"),
        (axes[0, 1], res_L.sigma_zz / 1e6, "coolwarm", r"(b) Vertical Normal Stress $\sigma_{zz}$ [MPa]"),
        (axes[1, 0], res_L.tau_xz / 1e6, "PuOr", r"(c) In-Plane Shear Stress $\tau_{xz}$ [MPa]"),
    ):
        im = ax.pcolormesh(th.X, th.Z, fld, shading="auto", cmap=cmap_n)
        _overlay_interfaces(ax, th)
        fig.colorbar(im, ax=ax, pad=0.03, label="Stress [MPa]")
        ax.set_aspect("equal"); ax.set_xlabel("x [m]"); ax.set_ylabel("z [m]"); ax.set_title(title, fontweight="bold")

    ax = axes[1, 1]
    sxx_v = extract_field_vertical_slice(res_L, "sigma_xx", 0.50) / 1e6
    szz_v = extract_field_vertical_slice(res_L, "sigma_zz", 0.50) / 1e6
    txz_v = extract_field_vertical_slice(res_L, "tau_xz", 0.50) / 1e6
    ax.plot(th.z, sxx_v, color="#c62828", lw=2.2, label=r"$\sigma_{xx}(0.50, z)$ (jumps across interface)")
    ax.plot(th.z, szz_v, color="#1565c0", lw=2.0, ls="--", label=r"$\sigma_{zz}(0.50, z)$ (continuous)")
    ax.plot(th.z, txz_v, color="#2e7d32", lw=2.0, ls="-.", label=r"$\tau_{xz}(0.50, z)$ (continuous)")
    ax.axvline(0.10, color="black", ls=":", lw=1.4, label="Bonded interface $z = 0.10$ m")
    ax.axhline(0.0, color="#888888", lw=0.8, alpha=0.6)
    ax.grid(True, ls=":", alpha=0.55); ax.set_xlabel("z [m]"); ax.set_ylabel("Stress [MPa]")
    ax.set_title("(d) Vertical Stress Profile at $x = 0.50$ m", fontweight="bold")
    ax.legend(loc="best", fontsize=7.6, framealpha=0.92)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    fig.savefig(FIGURES_DIR / "fig05_case_L_stresses_and_interface.png", dpi=DPI)
    plt.close(fig)

    j_int = int(np.argmin(np.abs(th.z - 0.10)))
    return {
        "x0p5_sigma_xx_below_MPa": float(sxx_v[j_int - 1]),
        "x0p5_sigma_xx_above_MPa": float(sxx_v[j_int + 1]),
        "x0p5_sigma_zz_iface_MPa": float(szz_v[j_int]),
        "x0p5_tau_xz_iface_MPa": float(txz_v[j_int]),
    }


def make_fig06_case_M_thermal_and_deformation(cfg_M, res_M) -> None:
    th = res_M.thermal
    Lx, Lz = cfg_M.geometry.length_x, cfg_M.geometry.length_z
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=DPI)
    fig.suptitle("Fig. 6 Case M Three-Plate Composite Thermal Field and Deformation", fontweight="bold", y=0.98)

    cf = ax1.contourf(th.X, th.Z, th.T, levels=20, cmap="inferno")
    cs = ax1.contour(th.X, th.Z, th.T, levels=10, colors="white", linewidths=0.7, alpha=0.75)
    ax1.clabel(cs, inline=True, fontsize=7.5, fmt="%.0f")
    _overlay_interfaces(ax1, th)
    for plate, (z0, z1) in zip(cfg_M.resolved_plates, th.layer_bounds_z):
        ax1.text(0.02, 0.5 * (z0 + z1), f"{plate.material.name}\n(k={plate.material.thermal_conductivity:g})",
                 color="white", fontsize=7.4, va="center", ha="left",
                 bbox=dict(boxstyle="round,pad=0.18", facecolor="black", alpha=0.55, edgecolor="none"), zorder=6)
    fig.colorbar(cf, ax=ax1, pad=0.03, label="Temperature [°C]")
    ax1.set_aspect("equal"); ax1.set_xlabel("x [m]"); ax1.set_ylabel("z [m]")
    ax1.set_title("(a) Steady-State Temperature Field (Gaussian Hotspot)", fontweight="bold")

    scale = 32.0
    Xd, Zd = th.X + scale * res_M.ux, th.Z + scale * res_M.uz
    im = ax2.pcolormesh(Xd, Zd, res_M.u_mag * 1e3, shading="auto", cmap="plasma")
    ax2.plot([0, Lx, Lx, 0, 0], [0, 0, Lz, Lz, 0], "k--", lw=1.2, label="Original outline")
    for z_int in th.interface_z:
        j_int = int(np.argmin(np.abs(th.z - z_int)))
        ax2.plot(Xd[j_int, :], Zd[j_int, :], color="white", lw=1.9)
    ax2.plot([0, 0], [0.0, 0.2], color="#111111", lw=3.6, label="P1 Left: Fixed")
    ax2.plot([1.0, 1.0], [0.4, 0.6], color="#0277bd", lw=3.2, ls=(0, (3, 1.5)), label="P3 Right: Roller-x / Bottom: Roller-z")
    ax2.plot([0.0, 1.0], [0.0, 0.0], color="#0277bd", lw=3.2, ls=(0, (3, 1.5)))
    fig.colorbar(im, ax=ax2, pad=0.03, label="Displacement |u| [mm]")
    ax2.set_aspect("equal"); ax2.set_xlim(-0.06, 1.12); ax2.set_ylim(-0.04, 0.72); ax2.set_xlabel("x [m]"); ax2.set_ylabel("z [m]")
    ax2.set_title(f"(b) Deformed Shape ({scale:.0f}x scale) & Per-Layer BCs", fontweight="bold")
    ax2.legend(loc="upper left", fontsize=7.4, framealpha=0.92)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(FIGURES_DIR / "fig06_case_M_thermal_and_deformation.png", dpi=DPI)
    plt.close(fig)


def make_fig07_case_M_stresses_and_slices(res_M) -> None:
    th = res_M.thermal
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.2), dpi=DPI)
    fig.suptitle("Fig. 7 Case M Thermal Stress Fields and Cross-Section Profiles", fontweight="bold", y=0.98)

    im1 = axes[0, 0].pcolormesh(th.X, th.Z, res_M.sigma_xx / 1e6, shading="auto", cmap="coolwarm")
    _overlay_interfaces(axes[0, 0], th)
    fig.colorbar(im1, ax=axes[0, 0], pad=0.03, label=r"$\sigma_{xx}$ [MPa]")
    axes[0, 0].set_aspect("equal"); axes[0, 0].set_xlabel("x [m]"); axes[0, 0].set_ylabel("z [m]")
    axes[0, 0].set_title(r"(a) Horizontal Normal Stress $\sigma_{xx}$ [MPa]", fontweight="bold")

    im2 = axes[0, 1].pcolormesh(th.X, th.Z, res_M.sigma_vm / 1e6, shading="auto", cmap="turbo")
    _overlay_interfaces(axes[0, 1], th)
    fig.colorbar(im2, ax=axes[0, 1], pad=0.03, label=r"$\sigma_{\mathrm{vM}}$ [MPa]")
    axes[0, 1].set_aspect("equal"); axes[0, 1].set_xlabel("x [m]"); axes[0, 1].set_ylabel("z [m]")
    axes[0, 1].set_title(r"(b) von Mises Equivalent Stress $\sigma_{\mathrm{vM}}$ [MPa]", fontweight="bold")

    for z_loc, col in zip((0.10, 0.30, 0.50), ("#0097a7", "#0288d1", "#7b1fa2")):
        axes[1, 0].plot(th.x, extract_field_horizontal_slice(res_M, "u_mag", z_loc) * 1e3, lw=2.0, color=col, label=f"z = {z_loc:.2f} m")
    axes[1, 0].grid(True, ls=":", alpha=0.55); axes[1, 0].set_xlabel("x [m]"); axes[1, 0].set_ylabel("Displacement |u| [mm]")
    axes[1, 0].set_title(r"(c) Horizontal Displacement Slices $|\mathbf{u}|(x, z_s)$", fontweight="bold"); axes[1, 0].legend(loc="best", framealpha=0.92)

    for x_loc, col in zip((0.25, 0.50, 0.75), ("#2e7d32", "#ef6c00", "#c62828")):
        axes[1, 1].plot(th.z, extract_field_vertical_slice(res_M, "sigma_xx", x_loc) / 1e6, lw=2.0, color=col, label=f"x = {x_loc:.2f} m")
    for z_int in th.interface_z:
        axes[1, 1].axvline(z_int, color="black", ls="--", lw=1.2, alpha=0.75)
    axes[1, 1].grid(True, ls=":", alpha=0.55); axes[1, 1].set_xlabel("z [m]"); axes[1, 1].set_ylabel(r"Normal Stress $\sigma_{xx}$ [MPa]")
    axes[1, 1].set_title(r"(d) Vertical Stress Slices $\sigma_{xx}(x_s, z)$ (Interfaces at $z=0.2, 0.4$ m)", fontweight="bold"); axes[1, 1].legend(loc="best", framealpha=0.92)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    fig.savefig(FIGURES_DIR / "fig07_case_M_stresses_and_slices.png", dpi=DPI)
    plt.close(fig)


def make_fig08_plane_stress_vs_strain(ps_vs_pe: dict[str, Any]) -> None:
    cases = ["K", "L", "M"]
    labels = ["Case K\n(Single Al)", "Case L\n(Bimetallic)", "Case M\n(3-Plate)"]
    x = np.arange(len(cases))
    w = 0.35

    u_ps = [ps_vs_pe[k]["plane_stress"]["u_mag_max_mm"] for k in cases]
    u_pe = [ps_vs_pe[k]["plane_strain"]["u_mag_max_mm"] for k in cases]
    s_ps = [ps_vs_pe[k]["plane_stress"]["sigma_vm_max_MPa"] for k in cases]
    s_pe = [ps_vs_pe[k]["plane_strain"]["sigma_vm_max_MPa"] for k in cases]
    syy_min = [abs(ps_vs_pe[k]["plane_strain"]["sigma_yy_min_MPa"]) for k in cases]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.2, 4.4), dpi=DPI)
    fig.suptitle("Fig. 8 Plane Stress vs. Plane Strain Comparison Across Cases K, L, and M", fontweight="bold", y=0.98)

    ax1.bar(x - w / 2, u_ps, w, color="#1976d2", label="Plane stress")
    ax1.bar(x + w / 2, u_pe, w, color="#ef6c00", label="Plane strain")
    ax1.set_xticks(x); ax1.set_xticklabels(labels); ax1.set_ylabel("Max displacement |u| [mm]")
    ax1.set_title("(a) Peak Displacement Magnitude", fontweight="bold"); ax1.grid(True, axis="y", ls=":", alpha=0.55); ax1.legend(framealpha=0.92)

    ax2.bar(x - w / 2, s_ps, w, color="#1976d2", label="Plane stress")
    ax2.bar(x + w / 2, s_pe, w, color="#ef6c00", label="Plane strain")
    ax2.set_xticks(x); ax2.set_xticklabels(labels); ax2.set_yscale("log"); ax2.set_ylabel(r"Max von Mises $\sigma_{\mathrm{vM}}$ [MPa] (log)")
    ax2.set_title("(b) Peak von Mises Stress", fontweight="bold"); ax2.grid(True, axis="y", which="both", ls=":", alpha=0.55); ax2.legend(framealpha=0.92)

    ax3.bar(x, syy_min, 0.5, color="#6a1b9a")
    for xi, val in zip(x, syy_min):
        ax3.text(xi, val * 1.04, f"{val:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax3.set_xticks(x); ax3.set_xticklabels(labels); ax3.set_ylabel(r"Peak compressive $|\sigma_{yy,\min}|$ [MPa]")
    ax3.set_title(r"(c) Out-of-Plane $|\sigma_{yy}|$ (Plane Strain)", fontweight="bold")
    ax3.set_ylim(0, max(syy_min) * 1.18); ax3.grid(True, axis="y", ls=":", alpha=0.55)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    fig.savefig(FIGURES_DIR / "fig08_plane_stress_vs_strain.png", dpi=DPI)
    plt.close(fig)


def make_fig09_case_K2_mesh_independence(res_K2, study: dict[str, Any]) -> None:
    th = res_K2.thermal
    rows = study["cases"]["K2"]["levels"]
    hs = np.array([r["h"] for r in rows])
    tc = [r["T_center"] for r in rows]
    uc = [r["u_mag_center_mm"] for r in rows]
    umax = [r["u_mag_max_mm"] for r in rows]
    tc_err = [max(r["T_center_rel_err_pct"], 1e-12) for r in rows[:-1]]
    uc_err = [max(r["u_center_rel_err_pct"], 1e-12) for r in rows[:-1]]
    umax_err = [max(r["u_max_rel_err_pct"], 1e-12) for r in rows[:-1]]

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.2), dpi=DPI)
    fig.suptitle(r"Fig. 9 Case K2 Bottom-Heated Aluminum 12-Level Isotropic Mesh Independence ($\Delta x = \Delta z = h$)", fontweight="bold", y=0.98)

    # (a) 2D bottom-heated temperature field
    ax = axes[0, 0]
    cf = ax.contourf(th.X, th.Z, th.T, levels=20, cmap="inferno")
    cs = ax.contour(th.X, th.Z, th.T, levels=10, colors="white", linewidths=0.7, alpha=0.75)
    ax.clabel(cs, inline=True, fontsize=7.4, fmt="%.0f")
    ax.plot([0.50], [0.30], "c*", markersize=9, markeredgecolor="black", label="Center (0.50, 0.30) m")
    fig.colorbar(cf, ax=ax, pad=0.03, label="Temperature [°C]")
    ax.set_aspect("equal"); ax.set_xlabel("x [m]"); ax.set_ylabel("z [m]")
    ax.set_title("(a) 2D Bottom-Heated Temperature Field $T(x,z)$", fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.6, framealpha=0.9)

    # (b) Center-point temperature vs h
    ax = axes[0, 1]
    ax.semilogx(hs, tc, "o-", color="#ef6c00", lw=2.0, markersize=5.2, label=r"Center $T(0.50, 0.30)$")
    ax.axhline(tc[-1], color="#666666", ls=":", lw=1.2, label=f"Ref ($h=0.0015$ m): {tc[-1]:.3f} °C")
    ax.invert_xaxis(); ax.grid(True, which="both", ls=":", alpha=0.55)
    ax.set_xlabel(r"Isotropic mesh size $h = \Delta x = \Delta z$ [m]"); ax.set_ylabel(r"Center Temperature [$^\circ$C]")
    ax.set_title("(b) Center-Point Temperature Convergence (12 Levels)", fontweight="bold")
    ax.legend(loc="best", framealpha=0.92)

    # (c) Center & peak displacement vs h
    ax = axes[1, 0]
    l1 = ax.semilogx(hs, uc, "o-", color="#1565c0", lw=2.0, markersize=5.2, label=r"Center $|\mathbf{u}(0.50, 0.30)|$")
    ax.invert_xaxis(); ax.grid(True, which="both", ls=":", alpha=0.55)
    ax.set_xlabel(r"Isotropic mesh size $h = \Delta x = \Delta z$ [m]"); ax.set_ylabel(r"Center $|\mathbf{u}_c|$ [mm]", color="#1565c0")
    ax.tick_params(axis="y", colors="#1565c0")
    ax_r = ax.twinx()
    l2 = ax_r.semilogx(hs, umax, "s--", color="#2e7d32", lw=2.0, markersize=5.0, label=r"Peak $\max|\mathbf{u}|$")
    ax_r.set_ylabel(r"Peak $\max|\mathbf{u}|$ [mm]", color="#2e7d32"); ax_r.tick_params(axis="y", colors="#2e7d32")
    lines = l1 + l2
    ax.legend(lines, [ln.get_label() for ln in lines], loc="center right", framealpha=0.92)
    ax.set_title("(c) Center & Peak Displacement Convergence (12 Levels)", fontweight="bold")

    # (d) Log-log relative error vs h_ref = 0.0015 m
    ax = axes[1, 1]
    hs_e = hs[:-1]
    ax.loglog(hs_e, tc_err, "D-", color="#ef6c00", lw=1.9, markersize=5.0, label=r"Center $T_c$ rel. err")
    ax.loglog(hs_e, uc_err, "o-", color="#1565c0", lw=2.0, markersize=5.2, label=r"Center $|\mathbf{u}_c|$ rel. err")
    ax.loglog(hs_e, umax_err, "s--", color="#2e7d32", lw=1.9, markersize=4.8, label=r"Peak $\max|\mathbf{u}|$ rel. err")
    ax.loglog(hs_e, tc_err[0] * (hs_e / hs_e[0]) ** 2, "k:", lw=1.3, label=r"$O(h^2)$ reference slope")
    ax.axhline(0.5, color="#888888", ls="--", lw=1.0); ax.axhline(0.1, color="#555555", ls="-.", lw=1.0)
    ax.invert_xaxis(); ax.grid(True, which="both", ls=":", alpha=0.55)
    ax.set_xlabel(r"Isotropic mesh size $h = \Delta x = \Delta z$ [m]"); ax.set_ylabel(r"Relative error vs. $h_{\mathrm{ref}} = 0.0015$ m [%]")
    ax.set_title("(d) Log-Log Convergence Error vs. Finest Mesh", fontweight="bold")
    ax.legend(loc="lower left", fontsize=7.5, framealpha=0.92)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    fig.savefig(FIGURES_DIR / "fig09_case_K2_mesh_independence.png", dpi=DPI)
    plt.close(fig)


def make_fig10_case_L2_mesh_independence(res_L2, study: dict[str, Any]) -> None:
    th = res_L2.thermal
    rows = study["cases"]["L2"]["levels"]
    hs = np.array([r["h"] for r in rows])
    tc = [r["T_center"] for r in rows]
    uc = [r["u_mag_center_mm"] for r in rows]
    uz_tip = [r["uz_tip_mid_mm"] for r in rows]
    tc_err = [max(r["T_center_rel_err_pct"], 1e-12) for r in rows[:-1]]
    uc_err = [max(r["u_center_rel_err_pct"], 1e-12) for r in rows[:-1]]
    tip_err = [max(r["uz_tip_rel_err_pct"], 1e-12) for r in rows[:-1]]

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.2), dpi=DPI)
    fig.suptitle(r"Fig. 10 Case L2 Bottom-Heated Bimetallic 12-Level Isotropic Mesh Independence ($\Delta x = \Delta z = h$)", fontweight="bold", y=0.98)

    # (a) 2D bottom-heated temperature field across Cu/Invar interface
    ax = axes[0, 0]
    cf = ax.contourf(th.X, th.Z, th.T, levels=20, cmap="inferno")
    cs = ax.contour(th.X, th.Z, th.T, levels=8, colors="white", linewidths=0.7, alpha=0.75)
    ax.clabel(cs, inline=True, fontsize=7.3, fmt="%.0f")
    _overlay_interfaces(ax, th)
    ax.plot([0.50], [0.10], "c*", markersize=9, markeredgecolor="black", zorder=7, label="Center (0.50, 0.10) m")
    fig.colorbar(cf, ax=ax, pad=0.03, label="Temperature [°C]")
    ax.set_aspect("equal"); ax.set_xlabel("x [m]"); ax.set_ylabel("z [m]")
    ax.set_title("(a) 2D Bottom-Heated Temperature Field (Cu / Invar)", fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.6, framealpha=0.9)

    # (b) Center-point temperature vs h
    ax = axes[0, 1]
    ax.semilogx(hs, tc, "o-", color="#ef6c00", lw=2.0, markersize=5.2, label=r"Interface Center $T(0.50, 0.10)$")
    ax.axhline(tc[-1], color="#666666", ls=":", lw=1.2, label=f"Ref ($h=0.0015$ m): {tc[-1]:.3f} °C")
    ax.invert_xaxis(); ax.grid(True, which="both", ls=":", alpha=0.55)
    ax.set_xlabel(r"Isotropic mesh size $h = \Delta x = \Delta z$ [m]"); ax.set_ylabel(r"Center Temperature [$^\circ$C]")
    ax.set_title("(b) Center-Point Temperature Convergence (12 Levels)", fontweight="bold")
    ax.legend(loc="best", framealpha=0.92)

    # (c) Center displacement & tip deflection vs h
    ax = axes[1, 0]
    l1 = ax.semilogx(hs, uc, "o-", color="#c62828", lw=2.0, markersize=5.2, label=r"Center $|\mathbf{u}(0.50, 0.10)|$")
    ax.invert_xaxis(); ax.grid(True, which="both", ls=":", alpha=0.55)
    ax.set_xlabel(r"Isotropic mesh size $h = \Delta x = \Delta z$ [m]"); ax.set_ylabel(r"Center $|\mathbf{u}_c|$ [mm]", color="#c62828")
    ax.tick_params(axis="y", colors="#c62828")
    ax_r = ax.twinx()
    l2 = ax_r.semilogx(hs, uz_tip, "s--", color="#1565c0", lw=2.0, markersize=5.0, label=r"Tip $u_z(1.00, 0.10)$")
    ax_r.set_ylabel(r"Tip Deflection $u_z(1.00, 0.10)$ [mm]", color="#1565c0"); ax_r.tick_params(axis="y", colors="#1565c0")
    lines = l1 + l2
    ax.legend(lines, [ln.get_label() for ln in lines], loc="upper right", framealpha=0.92)
    ax.set_title("(c) Center & Tip Deflection Convergence (12 Levels)", fontweight="bold")

    # (d) Log-log relative error vs h_ref = 0.0015 m
    ax = axes[1, 1]
    hs_e = hs[:-1]
    ax.loglog(hs_e, tc_err, "D-", color="#ef6c00", lw=1.9, markersize=5.0, label=r"Center $T_c$ rel. err")
    ax.loglog(hs_e, uc_err, "o-", color="#c62828", lw=2.0, markersize=5.2, label=r"Center $|\mathbf{u}_c|$ rel. err")
    ax.loglog(hs_e, tip_err, "s--", color="#1565c0", lw=1.9, markersize=4.8, label=r"Tip $u_z(1.0, 0.1)$ rel. err")
    ax.loglog(hs_e, tc_err[0] * (hs_e / hs_e[0]) ** 2, "k:", lw=1.3, label=r"$O(h^2)$ reference slope")
    ax.axhline(1.0, color="#888888", ls="--", lw=1.0); ax.axhline(0.1, color="#555555", ls="-.", lw=1.0)
    ax.invert_xaxis(); ax.grid(True, which="both", ls=":", alpha=0.55)
    ax.set_xlabel(r"Isotropic mesh size $h = \Delta x = \Delta z$ [m]"); ax.set_ylabel(r"Relative error vs. $h_{\mathrm{ref}} = 0.0015$ m [%]")
    ax.set_title("(d) Log-Log Convergence Error vs. Finest Mesh", fontweight="bold")
    ax.legend(loc="lower left", fontsize=7.5, framealpha=0.92)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    fig.savefig(FIGURES_DIR / "fig10_case_L2_mesh_independence.png", dpi=DPI)
    plt.close(fig)


def make_fig11_case_M_mesh_independence(study: dict[str, Any]) -> None:
    rows = study["cases"]["M"]["levels"]
    hs = np.array([r["h"] for r in rows])
    tc = [r["T_center"] for r in rows]
    uc = [r["u_mag_center_mm"] for r in rows]
    umax = [r["u_mag_max_mm"] for r in rows]
    svm_c = [r["sigma_vm_center_MPa"] for r in rows]
    tc_err = [max(r["T_center_rel_err_pct"], 1e-12) for r in rows[:-1]]
    uc_err = [max(r["u_center_rel_err_pct"], 1e-12) for r in rows[:-1]]
    umax_err = [max(r["u_max_rel_err_pct"], 1e-12) for r in rows[:-1]]

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.2), dpi=DPI)
    fig.suptitle(r"Fig. 11 Case M Three-Plate Composite 12-Level Isotropic Mesh Independence ($\Delta x = \Delta z = h$)", fontweight="bold", y=0.98)

    ax = axes[0, 0]
    ax.semilogx(hs, tc, "o-", color="#ef6c00", lw=2.0, markersize=5.2, label=r"Hotspot Center $T(0.50, 0.30)$")
    ax.axhline(tc[-1], color="#666666", ls=":", lw=1.2, label=f"Ref ($h=0.0015$ m): {tc[-1]:.3f} °C")
    ax.invert_xaxis(); ax.grid(True, which="both", ls=":", alpha=0.55)
    ax.set_xlabel(r"Isotropic mesh size $h = \Delta x = \Delta z$ [m]"); ax.set_ylabel(r"Center Temperature [$^\circ$C]")
    ax.set_title("(a) Hotspot Center Temperature Convergence (12 Levels)", fontweight="bold")
    ax.legend(loc="upper right", framealpha=0.92)

    ax = axes[0, 1]
    l1 = ax.semilogx(hs, uc, "o-", color="#2e7d32", lw=2.0, markersize=5.2, label=r"Center $|\mathbf{u}(0.50, 0.30)|$")
    ax.invert_xaxis(); ax.grid(True, which="both", ls=":", alpha=0.55)
    ax.set_xlabel(r"Isotropic mesh size $h = \Delta x = \Delta z$ [m]"); ax.set_ylabel(r"Center $|\mathbf{u}_c|$ [mm]", color="#2e7d32")
    ax.tick_params(axis="y", colors="#2e7d32")
    ax_r = ax.twinx()
    l2 = ax_r.semilogx(hs, umax, "s--", color="#6a1b9a", lw=2.0, markersize=5.0, label=r"Peak $\max|\mathbf{u}|$")
    ax_r.set_ylabel(r"Peak $\max|\mathbf{u}|$ [mm]", color="#6a1b9a"); ax_r.tick_params(axis="y", colors="#6a1b9a")
    lines = l1 + l2
    ax.legend(lines, [ln.get_label() for ln in lines], loc="upper right", framealpha=0.92)
    ax.set_title("(b) Center & Peak Displacement Convergence (12 Levels)", fontweight="bold")

    ax = axes[1, 0]
    hs_e = hs[:-1]
    ax.loglog(hs_e, tc_err, "D-", color="#ef6c00", lw=1.9, markersize=5.0, label=r"Center $T_c$ rel. err")
    ax.loglog(hs_e, uc_err, "o-", color="#2e7d32", lw=2.0, markersize=5.2, label=r"Center $|\mathbf{u}_c|$ rel. err")
    ax.loglog(hs_e, umax_err, "s--", color="#6a1b9a", lw=1.9, markersize=4.8, label=r"Peak $\max|\mathbf{u}|$ rel. err")
    ax.loglog(hs_e, tc_err[0] * (hs_e / hs_e[0]) ** 2, "k:", lw=1.3, label=r"$O(h^2)$ reference slope")
    ax.axhline(0.5, color="#888888", ls="--", lw=1.0); ax.axhline(0.1, color="#555555", ls="-.", lw=1.0)
    ax.invert_xaxis(); ax.grid(True, which="both", ls=":", alpha=0.55)
    ax.set_xlabel(r"Isotropic mesh size $h = \Delta x = \Delta z$ [m]"); ax.set_ylabel(r"Relative error vs. $h_{\mathrm{ref}} = 0.0015$ m [%]")
    ax.set_title("(c) Log-Log Convergence Error vs. Finest Mesh", fontweight="bold")
    ax.legend(loc="lower left", fontsize=7.4, framealpha=0.92)

    ax = axes[1, 1]
    ax.semilogx(hs, svm_c, "^-", color="#c62828", lw=2.0, markersize=5.2, label=r"Center $\sigma_{\mathrm{vM}}(0.50, 0.30)$")
    ax.axhline(svm_c[-1], color="#666666", ls=":", lw=1.2, label=f"Ref ($h=0.0015$ m): {svm_c[-1]:.2f} MPa")
    ax.invert_xaxis(); ax.grid(True, which="both", ls=":", alpha=0.55)
    ax.set_xlabel(r"Isotropic mesh size $h = \Delta x = \Delta z$ [m]"); ax.set_ylabel(r"Center von Mises $\sigma_{\mathrm{vM}}$ [MPa]")
    ax.set_title("(d) Interior Center Stress Convergence (Away from Singular Corners)", fontweight="bold")
    ax.legend(loc="best", framealpha=0.92)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    fig.savefig(FIGURES_DIR / "fig11_case_M_mesh_independence.png", dpi=DPI)
    plt.close(fig)


def make_fig12_global_convergence_and_cost(study: dict[str, Any]) -> None:
    hs = np.array(study["h_levels"])
    hs_e = hs[:-1]
    colors = {"K2": "#1565c0", "L2": "#c62828", "M": "#2e7d32"}
    markers = {"K2": "o", "L2": "s", "M": "^"}
    labels = {"K2": "Case K2 (Bottom-Heated Al)", "L2": "Case L2 (Bottom-Heated Cu/Invar)", "M": "Case M (3-Plate Composite)"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.7), dpi=DPI)
    fig.suptitle(r"Fig. 12 Cross-Case 12-Level Convergence and Computational Cost ($\Delta x = \Delta z = h$)", fontweight="bold", y=0.98)

    for k in ("K2", "L2", "M"):
        err_u = [max(r["u_center_rel_err_pct"], 1e-12) for r in study["cases"][k]["levels"][:-1]]
        err_t = [max(r["T_center_rel_err_pct"], 1e-12) for r in study["cases"][k]["levels"][:-1]]
        ax1.loglog(hs_e, err_u, marker=markers[k], color=colors[k], lw=2.0, markersize=5.2, label=f"{k}: |u_c| err")
        ax1.loglog(hs_e, err_t, marker=markers[k], color=colors[k], ls="--", lw=1.5, markersize=4.2, alpha=0.8, label=f"{k}: T_c err")
    ax1.axhline(0.5, color="#888888", ls="--", lw=1.0); ax1.axhline(0.1, color="#555555", ls="-.", lw=1.0)
    ax1.invert_xaxis(); ax1.grid(True, which="both", ls=":", alpha=0.55)
    ax1.set_xlabel(r"Isotropic mesh size $h = \Delta x = \Delta z$ [m]")
    ax1.set_ylabel(r"Relative error vs. $h_{\mathrm{ref}} = 0.0015$ m [%]")
    ax1.set_title("(a) Center-Point $T_c$ & $|\\mathbf{u}_c|$ Convergence Overlay", fontweight="bold")
    ax1.legend(loc="lower left", fontsize=7.2, ncol=2, framealpha=0.92)

    for k in ("K2", "L2", "M"):
        dofs = [r["mech_dofs"] for r in study["cases"][k]["levels"]]
        ms = [r["solve_ms"] for r in study["cases"][k]["levels"]]
        ax2.loglog(dofs, ms, marker=markers[k], color=colors[k], lw=2.0, markersize=5.4, label=labels[k])
    ax2.grid(True, which="both", ls=":", alpha=0.55)
    ax2.set_xlabel("Mechanical Degrees of Freedom ($2N$)")
    ax2.set_ylabel("Coupled Solve Time (Thermal + Mechanical) [ms]")
    ax2.set_title("(b) Solve Time Scaling Across 12 Levels (up to 535,736 DOFs)", fontweight="bold")
    ax2.legend(loc="upper left", framealpha=0.92)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig.savefig(FIGURES_DIR / "fig12_global_convergence_and_cost.png", dpi=DPI)
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    # Remove legacy fig09/fig10 names if present so figures/ has exact 12 figures
    for old_name in ("fig09_center_point_convergence.png", "fig10_global_convergence_and_cost.png"):
        old_p = FIGURES_DIR / old_name
        if old_p.exists():
            old_p.unlink()

    metrics: dict[str, Any] = {}

    print("1. Running 5 verification benchmarks...")
    metrics["benchmarks"] = run_verification_benchmarks()

    print("2. Solving default Cases K, K2, L, L2, M under plane_stress and plane_strain...")
    ps_vs_pe: dict[str, Any] = {}
    default_results: dict[str, tuple[Any, Any]] = {}
    for key in ("K", "K2", "L", "L2", "M"):
        cfg_base = load_config(CONFIG_PATHS[key])
        ps_vs_pe[key] = {}
        for model in ("plane_stress", "plane_strain"):
            cfg_m = with_mechanics_model(cfg_base, model)
            t0 = time.perf_counter()
            res_m = solve_thermoelastic(cfg_m)
            dt_ms = (time.perf_counter() - t0) * 1e3
            ps_vs_pe[key][model] = summarize_result(cfg_m, res_m, dt_ms)
            if model == "plane_stress":
                default_results[key] = (cfg_m, res_m)
    metrics["plane_stress_vs_strain"] = ps_vs_pe

    print("3. Running 12-level isotropic mesh independence study (dx = dz = h down to 0.0015 m)...")
    metrics["mesh_independence_12level"] = run_12level_isotropic_study()

    print("4. Rendering 12 high-DPI figures (300 DPI)...")
    make_fig01_architecture_and_stencil()
    make_fig02_verification_convergence(metrics["benchmarks"])
    make_fig03_case_K_overview(*default_results["K"])
    make_fig04_case_L_bimetallic_bending(*default_results["L"])
    metrics["case_L_interface_slice"] = make_fig05_case_L_stresses_and_interface(default_results["L"][1])
    make_fig06_case_M_thermal_and_deformation(*default_results["M"])
    make_fig07_case_M_stresses_and_slices(default_results["M"][1])
    make_fig08_plane_stress_vs_strain(ps_vs_pe)
    make_fig09_case_K2_mesh_independence(default_results["K2"][1], metrics["mesh_independence_12level"])
    make_fig10_case_L2_mesh_independence(default_results["L2"][1], metrics["mesh_independence_12level"])
    make_fig11_case_M_mesh_independence(metrics["mesh_independence_12level"])
    make_fig12_global_convergence_and_cost(metrics["mesh_independence_12level"])

    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pngs = sorted(FIGURES_DIR.glob("*.png"))
    print(f"Done! Wrote {METRICS_PATH} and {len(pngs)} figures in {FIGURES_DIR}.")


if __name__ == "__main__":
    main()

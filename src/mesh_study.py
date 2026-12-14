"""COMSOL-style mesh independence study utilities for 2D steady-state heat conduction (XZ plane).

For each monitored Quantity of Interest (QoI) $\\phi$ across ordered mesh presets
$m = 1, \\dots, M$:

- Consecutive relative percentage change:
  $$\\delta_m(\\phi) = \\frac{|\\phi_m - \\phi_{m-1}|}{\\max(|\\phi_m|,\\; \\epsilon_0)} \\times 100\\% \\tag{1.a}$$

- Relative percentage deviation from the finest reference preset $\\phi_{\\text{ref}}$:
  $$e_{\\text{ref}, m}(\\phi) = \\frac{|\\phi_m - \\phi_{\\text{ref}}|}{\\max(|\\phi_{\\text{ref}}|,\\; \\epsilon_0)} \\times 100\\% \\tag{1.b}$$

where:
- $\\phi_m$ is the QoI value evaluated on mesh preset $m$,
- $\\phi_{m-1}$ is the QoI value evaluated on the preceding coarser preset,
- $\\phi_{\\text{ref}}$ is the QoI value on the finest preset in the sweep,
- $\\epsilon_0 = 10^{-12}$ is a numerical floor preventing division by zero.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Sequence

import numpy as np
from scipy.interpolate import CubicSpline

from .config_loader import (
    MESH_PRESET_ORDER,
    SimulationConfig,
    with_mesh_sensitivity,
)
from .heat_solver import (
    _integrate_trapezoid,
    extract_horizontal_slice,
    solve_steady_state_heat,
)

_FLOOR = 1e-12


def _rel_pct(val: float, ref: float) -> float:
    return abs(val - ref) / max(abs(ref), _FLOOR) * 100.0


@dataclass(frozen=True)
class MeshStudyEntry:
    """Single mesh-level measurement in a mesh independence study."""

    sensitivity: str
    nx: int
    nz: int
    n_nodes: int
    dx: float
    dz: float
    h_max: float
    T_center: float
    T_mean: float
    T_max: float
    Q_right: float  # Integrated heat transfer rate across right edge [W/m]
    q_mag_max: float
    residual_rel: float
    energy_balance: float
    solve_time_ms: float
    delta_T_center: float | None
    delta_T_mean: float | None
    delta_T_max: float | None
    delta_Q_right: float | None
    delta_max: float | None
    err_ref_T_center: float
    err_ref_T_mean: float
    err_ref_T_max: float
    err_ref_Q_right: float
    err_ref_max: float


@dataclass(frozen=True)
class MeshStudyReport:
    """Aggregated results of a COMSOL-style mesh independence study."""

    config_name: str
    material_name: str
    temperature_unit: str
    tolerance_pct: float
    entries: tuple[MeshStudyEntry, ...]
    independent_preset: str | None
    is_exact_linear: bool
    profiles_x: dict[str, tuple[np.ndarray, np.ndarray]]  # preset -> (x, T_mid_z)


def run_mesh_independence_study(
    config: SimulationConfig,
    presets: Sequence[str] = MESH_PRESET_ORDER,
    tolerance_pct: float = 0.1,
    config_name: str | None = None,
) -> MeshStudyReport:
    """Sweep `config` across COMSOL mesh sensitivity presets and assess mesh independence."""
    if not presets:
        raise ValueError("presets must contain at least one mesh sensitivity level.")
    if tolerance_pct <= 0.0:
        raise ValueError(f"tolerance_pct must be > 0, got {tolerance_pct}.")

    label = (
        config_name
        if config_name is not None
        else (config.source_path.stem if config.source_path is not None else config.output.run_name)
    )

    raw_rows: list[dict[str, float | int | str]] = []
    profiles_x: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for preset in presets:
        cfg_m = with_mesh_sensitivity(config, preset)
        t0 = time.perf_counter()
        res = solve_steady_state_heat(cfg_m)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        mid_z_coord = 0.5 * cfg_m.geometry.length_z
        mid_x = cfg_m.grid.nx // 2
        t_mid_z_profile = extract_horizontal_slice(res, mid_z_coord)
        q_right = _integrate_trapezoid(res.qx[:, -1], res.z)

        # True 2D area-averaged temperature (avoids O(h) boundary-node count bias of np.mean)
        t_int_x = np.array(
            [_integrate_trapezoid(res.T[j, :], res.x) for j in range(cfg_m.grid.nz)],
            dtype=np.float64,
        )
        t_area_mean = _integrate_trapezoid(t_int_x, res.z) / (
            cfg_m.geometry.length_x * cfg_m.geometry.length_z
        )

        profiles_x[preset] = (res.x.copy(), t_mid_z_profile)
        raw_rows.append(
            {
                "sensitivity": preset,
                "nx": cfg_m.grid.nx,
                "nz": cfg_m.grid.nz,
                "n_nodes": cfg_m.grid.nx * cfg_m.grid.nz,
                "dx": res.dx,
                "dz": res.dz,
                "h_max": max(res.dx, res.dz),
                "T_center": float(t_mid_z_profile[mid_x]),
                "T_mean": float(t_area_mean),
                "T_max": float(np.max(res.T)),
                "Q_right": float(q_right),
                "q_mag_max": float(np.max(res.q_mag)),
                "residual_rel": float(res.residual_rel),
                "energy_balance": float(res.energy_balance),
                "solve_time_ms": float(elapsed_ms),
            }
        )

    ref = raw_rows[-1]
    entries: list[MeshStudyEntry] = []

    for idx, row in enumerate(raw_rows):
        if idx == 0:
            d_tc = d_tm = d_tx = d_qr = d_max = None
        else:
            prev = raw_rows[idx - 1]
            d_tc = _rel_pct(float(row["T_center"]), float(prev["T_center"]))
            d_tm = _rel_pct(float(row["T_mean"]), float(prev["T_mean"]))
            d_tx = _rel_pct(float(row["T_max"]), float(prev["T_max"]))
            d_qr = _rel_pct(float(row["Q_right"]), float(prev["Q_right"]))
            # Primary convergence metric uses well-posed temperature QoIs (T_center, T_mean, T_max)
            # because boundary flux Q_right can diverge logarithmically at discontinuous Dirichlet corners.
            d_max = max(d_tc, d_tm, d_tx)

        e_tc = _rel_pct(float(row["T_center"]), float(ref["T_center"]))
        e_tm = _rel_pct(float(row["T_mean"]), float(ref["T_mean"]))
        e_tx = _rel_pct(float(row["T_max"]), float(ref["T_max"]))
        e_qr = _rel_pct(float(row["Q_right"]), float(ref["Q_right"]))
        e_max = max(e_tc, e_tm, e_tx)

        entries.append(
            MeshStudyEntry(
                sensitivity=str(row["sensitivity"]),
                nx=int(row["nx"]),
                nz=int(row["nz"]),
                n_nodes=int(row["n_nodes"]),
                dx=float(row["dx"]),
                dz=float(row["dz"]),
                h_max=float(row["h_max"]),
                T_center=float(row["T_center"]),
                T_mean=float(row["T_mean"]),
                T_max=float(row["T_max"]),
                Q_right=float(row["Q_right"]),
                q_mag_max=float(row["q_mag_max"]),
                residual_rel=float(row["residual_rel"]),
                energy_balance=float(row["energy_balance"]),
                solve_time_ms=float(row["solve_time_ms"]),
                delta_T_center=d_tc,
                delta_T_mean=d_tm,
                delta_T_max=d_tx,
                delta_Q_right=d_qr,
                delta_max=d_max,
                err_ref_T_center=e_tc,
                err_ref_T_mean=e_tm,
                err_ref_T_max=e_tx,
                err_ref_Q_right=e_qr,
                err_ref_max=e_max,
            )
        )

    # Exact/linear check: all presets match the finest reference to machine tolerance
    is_exact_linear = all(entry.err_ref_max < 1e-8 for entry in entries)

    # Identify coarsest preset m* such that all subsequent consecutive changes <= tolerance_pct
    # AND deviation from the finest reference <= tolerance_pct.
    independent_preset: str | None = None
    if is_exact_linear:
        independent_preset = entries[0].sensitivity
    else:
        for i in range(1, len(entries)):
            tail = entries[i:]
            if all(
                (e.delta_max is not None and e.delta_max <= tolerance_pct)
                and e.err_ref_max <= tolerance_pct
                for e in tail
            ):
                independent_preset = entries[i].sensitivity
                break

    return MeshStudyReport(
        config_name=label,
        material_name=config.material.name,
        temperature_unit=config.visualization.temperature_unit,
        tolerance_pct=tolerance_pct,
        entries=tuple(entries),
        independent_preset=independent_preset,
        is_exact_linear=is_exact_linear,
        profiles_x=profiles_x,
    )


def format_mesh_study_table(report: MeshStudyReport) -> str:
    """Format a `MeshStudyReport` as an aligned plain-text summary table."""
    u = report.temperature_unit
    header = (
        f"{'Preset':<17} | {'Grid':<9} | {'Nodes':>6} | {'h [m]':>7} | "
        f"{'T_ctr ['+u+']':>11} | {'T_mean':>8} | {'T_max':>8} | "
        f"{'Q_right [W/m]':>13} | {'Max d%':>8} | {'Ref e%':>8} | {'Time [ms]':>9}"
    )
    sep = "-" * len(header)
    lines = [
        f"Mesh Independence Study — {report.config_name} ({report.material_name}), tol = {report.tolerance_pct:g}%",
        sep,
        header,
        sep,
    ]
    for e in report.entries:
        d_str = "   —    " if e.delta_max is None else f"{e.delta_max:7.4f}%"
        e_str = f"{e.err_ref_max:7.4f}%"
        mark = " *" if e.sensitivity == report.independent_preset else ""
        lines.append(
            f"{e.sensitivity:<17} | {f'{e.nx}x{e.nz}':<9} | {e.n_nodes:>6d} | {e.h_max:7.4f} | "
            f"{e.T_center:11.4f} | {e.T_mean:8.4f} | {e.T_max:8.4f} | "
            f"{e.Q_right:13.2f} | {d_str:>8} | {e_str:>8} | {e.solve_time_ms:9.2f}{mark}"
        )
    lines.append(sep)
    if report.is_exact_linear:
        lines.append(
            f"Recommended preset: '{report.independent_preset}' "
            "(exact linear solution — zero discretization error across all meshes)."
        )
    elif report.independent_preset is not None:
        lines.append(
            f"Recommended mesh-independent preset (*): '{report.independent_preset}' "
            f"(all QoIs within {report.tolerance_pct:g}%)."
        )
    else:
        lines.append(
            f"Not yet converged within {report.tolerance_pct:g}% by '{report.entries[-1].sensitivity}'."
        )
    return "\n".join(lines)


def format_multi_config_summary(reports: Sequence[MeshStudyReport]) -> str:
    """Format a compact cross-config comparison table of mesh-independence results."""
    header = (
        f"{'Config':<26} | {'Material':<20} | {'Indep. Preset':<17} | "
        f"{'Grid':<9} | {'T_ctr':>8} | {'T_max':>8} | {'Q_right':>10} | {'Max e_ref%':>10}"
    )
    sep = "-" * len(header)
    lines = ["Cross-Config Mesh Independence Summary", sep, header, sep]
    for rep in reports:
        chosen = next(
            (e for e in rep.entries if e.sensitivity == rep.independent_preset),
            rep.entries[-1],
        )
        preset_str = rep.independent_preset or "not converged"
        lines.append(
            f"{rep.config_name:<26} | {rep.material_name:<20} | {preset_str:<17} | "
            f"{f'{chosen.nx}x{chosen.nz}':<9} | {chosen.T_center:8.3f} | {chosen.T_max:8.3f} | "
            f"{chosen.Q_right:10.2f} | {chosen.err_ref_max:9.4f}%"
        )
    lines.append(sep)
    return "\n".join(lines)


@dataclass(frozen=True)
class CenterlineStudyEntry:
    """Single mesh-level measurement when QoI is the horizontal centerline T(x, Lz/2)."""

    sensitivity: str
    nx: int
    nz: int
    n_nodes: int
    dx: float
    dz: float
    h_max: float
    T_center: float
    T_cl_mean: float
    T_cl_max: float
    x_peak: float
    solve_time_ms: float
    delta_cl_linf: float | None  # Eq. (1.a): consecutive max-norm profile change [%]
    err_ref_cl_linf: float       # Eq. (1.b): max-norm profile deviation vs finest ref [%]
    err_ref_cl_l2: float         # Eq. (1.c): RMS L2 profile deviation vs finest ref [%]


@dataclass(frozen=True)
class CenterlineStudyReport:
    """Results of a horizontal centerline temperature T(x, Lz/2) mesh independence study."""

    config_name: str
    material_name: str
    temperature_unit: str
    tolerance_pct: float
    entries: tuple[CenterlineStudyEntry, ...]
    independent_preset: str | None
    is_exact_linear: bool
    x_ref: np.ndarray
    t_ref: np.ndarray
    profiles_x: dict[str, tuple[np.ndarray, np.ndarray]]     # preset -> native (x_m, T_cl_m)
    pointwise_err_x: dict[str, np.ndarray]                   # preset -> |T_hat_m(x_ref) - T_ref(x_ref)|


def run_centerline_mesh_study(
    config: SimulationConfig,
    presets: Sequence[str] = MESH_PRESET_ORDER,
    tolerance_pct: float = 0.1,
    config_name: str | None = None,
) -> CenterlineStudyReport:
    """Sweep `config` across COMSOL presets using horizontal centerline T(x, Lz/2) as QoI.

    Each coarse/intermediate centerline profile $T_m(x, L_z/2)$ is reconstructed onto the
    finest reference coordinate grid $\\mathcal{X}_{\\text{ref}}$ via $O(h^4)$ cubic spline
    interpolation (`CubicSpline`) so full-curve $L_\\infty$ and $L_2$ errors are measured
    across $x \\in [0, L_x]$ without $O(h^2)$ linear-facet interpolation bias.
    """
    if not presets:
        raise ValueError("presets must contain at least one mesh sensitivity level.")
    if tolerance_pct <= 0.0:
        raise ValueError(f"tolerance_pct must be > 0, got {tolerance_pct}.")

    label = (
        config_name
        if config_name is not None
        else (config.source_path.stem if config.source_path is not None else config.output.run_name)
    )
    Lx = config.geometry.length_x
    mid_z_coord = 0.5 * config.geometry.length_z

    raw_rows: list[dict[str, object]] = []
    profiles_x: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for preset in presets:
        cfg_m = with_mesh_sensitivity(config, preset)
        t0 = time.perf_counter()
        res = solve_steady_state_heat(cfg_m)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        mid_x = cfg_m.grid.nx // 2
        x_m = res.x.copy()
        t_cl_m = extract_horizontal_slice(res, mid_z_coord)
        t_cl_mean = _integrate_trapezoid(t_cl_m, x_m) / Lx

        profiles_x[preset] = (x_m, t_cl_m)
        raw_rows.append(
            {
                "sensitivity": preset,
                "nx": cfg_m.grid.nx,
                "nz": cfg_m.grid.nz,
                "n_nodes": cfg_m.grid.nx * cfg_m.grid.nz,
                "dx": res.dx,
                "dz": res.dz,
                "h_max": max(res.dx, res.dz),
                "T_center": float(t_cl_m[mid_x]),
                "T_cl_mean": float(t_cl_mean),
                "solve_time_ms": float(elapsed_ms),
                "x_m": x_m,
                "t_cl_m": t_cl_m,
            }
        )

    x_ref = np.asarray(raw_rows[-1]["x_m"], dtype=np.float64)
    t_ref = np.asarray(raw_rows[-1]["t_cl_m"], dtype=np.float64)
    ref_linf_norm = max(float(np.max(np.abs(t_ref))), _FLOOR)
    ref_l2_norm = max(float(np.sqrt(_integrate_trapezoid(t_ref ** 2, x_ref) / Lx)), _FLOOR)

    reconstructed: list[np.ndarray] = []
    for idx, row in enumerate(raw_rows):
        if idx == len(raw_rows) - 1:
            reconstructed.append(t_ref.copy())
        else:
            cs = CubicSpline(
                np.asarray(row["x_m"], dtype=np.float64),
                np.asarray(row["t_cl_m"], dtype=np.float64),
            )
            reconstructed.append(np.asarray(cs(x_ref), dtype=np.float64))

    entries: list[CenterlineStudyEntry] = []
    pointwise_err_x: dict[str, np.ndarray] = {}

    for idx, row in enumerate(raw_rows):
        t_hat = reconstructed[idx]
        err_vec = np.abs(t_hat - t_ref)
        preset_key = str(row["sensitivity"])
        pointwise_err_x[preset_key] = err_vec

        err_linf = float(np.max(err_vec)) / ref_linf_norm * 100.0
        err_l2 = (
            float(np.sqrt(_integrate_trapezoid(err_vec ** 2, x_ref) / Lx))
            / ref_l2_norm
            * 100.0
        )

        if idx == 0:
            delta_linf: float | None = None
        else:
            diff_prev = np.abs(t_hat - reconstructed[idx - 1])
            cur_norm = max(float(np.max(np.abs(t_hat))), _FLOOR)
            delta_linf = float(np.max(diff_prev)) / cur_norm * 100.0

        peak_idx = int(np.argmax(t_hat))
        entries.append(
            CenterlineStudyEntry(
                sensitivity=preset_key,
                nx=int(row["nx"]),  # type: ignore[arg-type]
                nz=int(row["nz"]),  # type: ignore[arg-type]
                n_nodes=int(row["n_nodes"]),  # type: ignore[arg-type]
                dx=float(row["dx"]),  # type: ignore[arg-type]
                dz=float(row["dz"]),  # type: ignore[arg-type]
                h_max=float(row["h_max"]),  # type: ignore[arg-type]
                T_center=float(row["T_center"]),  # type: ignore[arg-type]
                T_cl_mean=float(row["T_cl_mean"]),  # type: ignore[arg-type]
                T_cl_max=float(t_hat[peak_idx]),
                x_peak=float(x_ref[peak_idx]),
                solve_time_ms=float(row["solve_time_ms"]),  # type: ignore[arg-type]
                delta_cl_linf=delta_linf,
                err_ref_cl_linf=err_linf,
                err_ref_cl_l2=err_l2,
            )
        )

    is_exact_linear = all(e.err_ref_cl_linf < 1e-8 for e in entries)
    independent_preset: str | None = None
    if is_exact_linear:
        independent_preset = entries[0].sensitivity
    else:
        for i in range(1, len(entries)):
            tail = entries[i:]
            if all(
                (e.delta_cl_linf is not None and e.delta_cl_linf <= tolerance_pct)
                and e.err_ref_cl_linf <= tolerance_pct
                for e in tail
            ):
                independent_preset = entries[i].sensitivity
                break

    return CenterlineStudyReport(
        config_name=label,
        material_name=config.material.name,
        temperature_unit=config.visualization.temperature_unit,
        tolerance_pct=tolerance_pct,
        entries=tuple(entries),
        independent_preset=independent_preset,
        is_exact_linear=is_exact_linear,
        x_ref=x_ref,
        t_ref=t_ref,
        profiles_x=profiles_x,
        pointwise_err_x=pointwise_err_x,
    )


def format_centerline_study_table(report: CenterlineStudyReport) -> str:
    """Format a `CenterlineStudyReport` as an aligned plain-text table."""
    u = report.temperature_unit
    header = (
        f"{'Preset':<17} | {'Grid':<9} | {'Nodes':>6} | {'h [m]':>7} | "
        f"{'T_ctr ['+u+']':>11} | {'T_cl_max':>9} | {'x_peak':>6} | "
        f"{'d_Linf%':>8} | {'e_Linf%':>8} | {'e_L2%':>8} | {'Time [ms]':>9}"
    )
    sep = "-" * len(header)
    lines = [
        f"Centerline T(x, Lz/2) Mesh Study — {report.config_name} ({report.material_name}), tol = {report.tolerance_pct:g}%",
        sep,
        header,
        sep,
    ]
    for e in report.entries:
        d_str = "   —    " if e.delta_cl_linf is None else f"{e.delta_cl_linf:7.4f}%"
        mark = " *" if e.sensitivity == report.independent_preset else ""
        lines.append(
            f"{e.sensitivity:<17} | {f'{e.nx}x{e.nz}':<9} | {e.n_nodes:>6d} | {e.h_max:7.4f} | "
            f"{e.T_center:11.4f} | {e.T_cl_max:9.4f} | {e.x_peak:6.3f} | "
            f"{d_str:>8} | {e.err_ref_cl_linf:7.4f}% | {e.err_ref_cl_l2:7.4f}% | {e.solve_time_ms:9.2f}{mark}"
        )
    lines.append(sep)
    if report.independent_preset is not None:
        lines.append(
            f"Recommended centerline mesh-independent preset (*): '{report.independent_preset}' "
            f"(centerline L_inf error <= {report.tolerance_pct:g}%)."
        )
    else:
        lines.append(
            f"Not yet converged within {report.tolerance_pct:g}% by '{report.entries[-1].sensitivity}'."
        )
    return "\n".join(lines)


def format_centerline_comparison_summary(reports: Sequence[CenterlineStudyReport]) -> str:
    """Format a compact cross-setup summary table for same-material centerline experiments."""
    header = (
        f"{'Config':<32} | {'Material':<15} | {'Indep. Preset':<17} | "
        f"{'Grid':<9} | {'Nodes':>6} | {'T_cl_max':>9} | {'e_Linf%':>8} | {'e_L2%':>8} | {'Time [ms]':>9}"
    )
    sep = "-" * len(header)
    lines = ["Same-Material Centerline T(x, Lz/2) Mesh Independence Comparison", sep, header, sep]
    for rep in reports:
        chosen = next(
            (e for e in rep.entries if e.sensitivity == rep.independent_preset),
            rep.entries[-1],
        )
        preset_str = rep.independent_preset or "not converged"
        lines.append(
            f"{rep.config_name:<32} | {rep.material_name:<15} | {preset_str:<17} | "
            f"{f'{chosen.nx}x{chosen.nz}':<9} | {chosen.n_nodes:>6d} | {chosen.T_cl_max:9.3f} | "
            f"{chosen.err_ref_cl_linf:7.4f}% | {chosen.err_ref_cl_l2:7.4f}% | {chosen.solve_time_ms:9.2f}"
        )
    lines.append(sep)
    return "\n".join(lines)

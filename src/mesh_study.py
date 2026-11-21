"""COMSOL-style mesh independence study utilities for 2D steady-state heat conduction.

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

from .config_loader import (
    MESH_PRESET_ORDER,
    SimulationConfig,
    with_mesh_sensitivity,
)
from .heat_solver import _integrate_trapezoid, solve_steady_state_heat

_FLOOR = 1e-12


def _rel_pct(val: float, ref: float) -> float:
    return abs(val - ref) / max(abs(ref), _FLOOR) * 100.0


@dataclass(frozen=True)
class MeshStudyEntry:
    """Single mesh-level measurement in a mesh independence study."""

    sensitivity: str
    nx: int
    ny: int
    n_nodes: int
    dx: float
    dy: float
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
    profiles_x: dict[str, tuple[np.ndarray, np.ndarray]]  # preset -> (x, T_mid_y)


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

        mid_y = cfg_m.grid.ny // 2
        mid_x = cfg_m.grid.nx // 2
        q_right = _integrate_trapezoid(res.qx[:, -1], res.y)

        # True 2D area-averaged temperature (avoids O(h) boundary-node count bias of np.mean)
        t_int_x = np.array(
            [_integrate_trapezoid(res.T[j, :], res.x) for j in range(cfg_m.grid.ny)],
            dtype=np.float64,
        )
        t_area_mean = _integrate_trapezoid(t_int_x, res.y) / (
            cfg_m.geometry.length_x * cfg_m.geometry.length_y
        )

        profiles_x[preset] = (res.x.copy(), res.T[mid_y, :].copy())
        raw_rows.append(
            {
                "sensitivity": preset,
                "nx": cfg_m.grid.nx,
                "ny": cfg_m.grid.ny,
                "n_nodes": cfg_m.grid.nx * cfg_m.grid.ny,
                "dx": res.dx,
                "dy": res.dy,
                "h_max": max(res.dx, res.dy),
                "T_center": float(res.T[mid_y, mid_x]),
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
                ny=int(row["ny"]),
                n_nodes=int(row["n_nodes"]),
                dx=float(row["dx"]),
                dy=float(row["dy"]),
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
            f"{e.sensitivity:<17} | {f'{e.nx}x{e.ny}':<9} | {e.n_nodes:>6d} | {e.h_max:7.4f} | "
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
            f"{f'{chosen.nx}x{chosen.ny}':<9} | {chosen.T_center:8.3f} | {chosen.T_max:8.3f} | "
            f"{chosen.Q_right:10.2f} | {chosen.err_ref_max:9.4f}%"
        )
    lines.append(sep)
    return "\n".join(lines)

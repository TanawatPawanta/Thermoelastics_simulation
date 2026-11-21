"""Conditional persistence utilities for saving simulation solutions and figures."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from .config_loader import SimulationConfig
from .heat_solver import SimulationResult
from .mesh_study import MeshStudyReport


def _resolve_result_root(config: SimulationConfig, base_dir: str | Path | None = None) -> Path:
    root = Path(config.output.result_dir)
    if not root.is_absolute() and base_dir is not None:
        root = Path(base_dir) / root
    return root


def save_solution(
    result: SimulationResult,
    config: SimulationConfig,
    base_dir: str | Path | None = None,
) -> dict[str, Path] | None:
    """Save numerical fields (.npz) and summary (.json) when saving is enabled.

    Returns `None` and performs no disk writes when `config.output.save_results`
    or `config.output.save_solution` is `False`.
    """
    if not config.output.save_results or not config.output.save_solution:
        return None

    solutions_dir = _resolve_result_root(config, base_dir=base_dir) / "solutions"
    solutions_dir.mkdir(parents=True, exist_ok=True)

    run_name = config.output.run_name
    npz_path = solutions_dir / f"{run_name}_solution.npz"
    summary_path = solutions_dir / f"{run_name}_summary.json"

    np.savez_compressed(
        npz_path,
        x=result.x,
        y=result.y,
        X=result.X,
        Y=result.Y,
        T=result.T,
        qx=result.qx,
        qy=result.qy,
        q_mag=result.q_mag,
        Q=result.Q,
    )

    summary: dict[str, Any] = {
        "run_name": run_name,
        "config_path": str(config.source_path) if config.source_path is not None else None,
        "material": {
            "name": config.material.name,
            "thermal_conductivity_W_per_mK": config.material.thermal_conductivity,
            "density_kg_per_m3": config.material.density,
            "specific_heat_J_per_kgK": config.material.specific_heat,
        },
        "geometry": {
            "length_x_m": config.geometry.length_x,
            "length_y_m": config.geometry.length_y,
        },
        "grid": {
            "mesh_sensitivity": config.grid.sensitivity,
            "nx": config.grid.nx,
            "ny": config.grid.ny,
            "dx_m": result.dx,
            "dy_m": result.dy,
        },
        "boundary_conditions": {
            "left": {
                "type": config.boundary_conditions.left.type,
                "value": config.boundary_conditions.left.value,
            },
            "right": {
                "type": config.boundary_conditions.right.type,
                "value": config.boundary_conditions.right.value,
            },
            "top": {
                "type": config.boundary_conditions.top.type,
                "value": config.boundary_conditions.top.value,
            },
            "bottom": {
                "type": config.boundary_conditions.bottom.type,
                "value": config.boundary_conditions.bottom.value,
            },
        },
        "metrics": {
            "temperature_unit": config.visualization.temperature_unit,
            "T_min": float(np.min(result.T)),
            "T_max": float(np.max(result.T)),
            "T_mean": float(np.mean(result.T)),
            "q_mag_max_W_per_m2": float(np.max(result.q_mag)),
            "linear_residual_inf": result.residual_max,
            "linear_residual_rel": result.residual_rel,
            "boundary_heat_in_W_per_m": result.boundary_heat_in,
            "source_heat_in_W_per_m": result.source_heat_in,
            "energy_balance_W_per_m": result.energy_balance,
        },
    }

    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    return {"npz": npz_path, "summary": summary_path}


def save_figure(
    fig: Any,
    name: str,
    config: SimulationConfig,
    base_dir: str | Path | None = None,
) -> Path | None:
    """Save a Matplotlib figure as PNG when saving is enabled.

    Returns `None` and performs no disk writes when `config.output.save_results`
    or `config.output.save_figures` is `False`.
    """
    if not config.output.save_results or not config.output.save_figures:
        return None

    figures_dir = _resolve_result_root(config, base_dir=base_dir) / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    fig_path = figures_dir / f"{config.output.run_name}_{name}.png"
    fig.savefig(
        fig_path,
        dpi=config.visualization.figure_dpi,
        bbox_inches="tight",
        pad_inches=0.2,
    )
    return fig_path


def save_mesh_study_report(
    report: MeshStudyReport,
    config: SimulationConfig,
    base_dir: str | Path | None = None,
) -> Path | None:
    """Save a mesh independence study table as CSV when saving is enabled.

    Returns `None` and performs no disk writes when `config.output.save_results`
    or `config.output.save_solution` is `False`.
    """
    if not config.output.save_results or not config.output.save_solution:
        return None

    solutions_dir = _resolve_result_root(config, base_dir=base_dir) / "solutions"
    solutions_dir.mkdir(parents=True, exist_ok=True)

    csv_path = solutions_dir / f"{report.config_name}_mesh_study.csv"
    fieldnames = [
        "sensitivity",
        "nx",
        "ny",
        "n_nodes",
        "dx",
        "dy",
        "h_max",
        "T_center",
        "T_mean",
        "T_max",
        "Q_right",
        "q_mag_max",
        "residual_rel",
        "energy_balance",
        "solve_time_ms",
        "delta_T_center",
        "delta_T_mean",
        "delta_T_max",
        "delta_Q_right",
        "delta_max",
        "err_ref_T_center",
        "err_ref_T_mean",
        "err_ref_T_max",
        "err_ref_Q_right",
        "err_ref_max",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for entry in report.entries:
            writer.writerow({name: getattr(entry, name) for name in fieldnames})

    return csv_path

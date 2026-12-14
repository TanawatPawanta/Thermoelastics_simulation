"""Conditional persistence utilities for saving simulation solutions and figures (XZ plane)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from .config_loader import SimulationConfig
from .heat_solver import SimulationResult
from .mesh_study import MeshStudyReport
from .thermoelastic_solver import ThermoelasticResult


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
        z=result.z,
        X=result.X,
        Z=result.Z,
        T=result.T,
        qx=result.qx,
        qz=result.qz,
        q_mag=result.q_mag,
        Q=result.Q,
        k_field=result.k_field,
        interface_z=np.asarray(result.interface_z, dtype=np.float64),
    )

    plates_summary: list[dict[str, Any]] = []
    for plate, (z_bot, z_top) in zip(config.resolved_plates, result.layer_bounds_z):
        plates_summary.append(
            {
                "name": plate.name,
                "material": plate.material.name,
                "thermal_conductivity_W_per_mK": plate.material.thermal_conductivity,
                "z_bounds_m": [z_bot, z_top],
                "length_z_m": plate.length_z,
                "uniform_q_W_per_m3": plate.uniform_q,
                "left_bc": (
                    {"type": plate.left_bc.type, "value": plate.left_bc.value}
                    if plate.left_bc is not None
                    else None
                ),
                "right_bc": (
                    {"type": plate.right_bc.type, "value": plate.right_bc.value}
                    if plate.right_bc is not None
                    else None
                ),
            }
        )

    summary: dict[str, Any] = {
        "run_name": run_name,
        "config_path": str(config.source_path) if config.source_path is not None else None,
        "is_multimaterial": config.is_multimaterial,
        "material": {
            "name": config.material.name,
            "thermal_conductivity_W_per_mK": config.material.thermal_conductivity,
            "density_kg_per_m3": config.material.density,
            "specific_heat_J_per_kgK": config.material.specific_heat,
        },
        "plates": plates_summary,
        "geometry": {
            "length_x_m": config.geometry.length_x,
            "length_z_m": config.geometry.length_z,
            "interface_z_m": list(result.interface_z),
        },
        "grid": {
            "mesh_sensitivity": config.grid.sensitivity,
            "nx": config.grid.nx,
            "nz": config.grid.nz,
            "dx_m": result.dx,
            "dz_m": result.dz,
            "dz_layers_m": list(result.dz_layers),
            "target_dx_m": config.grid.target_dx,
            "target_dz_m": config.grid.target_dz,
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
        "visualization": {
            "temperature_unit": config.visualization.temperature_unit,
            "cross_section_x_m": (
                list(config.visualization.cross_section_x)
                if config.visualization.cross_section_x is not None
                else None
            ),
            "cross_section_z_m": (
                list(config.visualization.cross_section_z)
                if config.visualization.cross_section_z is not None
                else None
            ),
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
        "nz",
        "n_nodes",
        "dx",
        "dz",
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


def save_thermoelastic_solution(
    result: ThermoelasticResult,
    config: SimulationConfig,
    base_dir: str | Path | None = None,
) -> dict[str, Path] | None:
    """Save coupled thermal + mechanical fields (.npz) and summary (.json) when saving is enabled.

    Returns `None` and performs no disk writes when `config.output.save_results`
    or `config.output.save_solution` is `False`.
    """
    if not config.output.save_results or not config.output.save_solution:
        return None

    solutions_dir = _resolve_result_root(config, base_dir=base_dir) / "solutions"
    solutions_dir.mkdir(parents=True, exist_ok=True)

    run_name = config.output.run_name
    npz_path = solutions_dir / f"{run_name}_thermoelastic.npz"
    summary_path = solutions_dir / f"{run_name}_thermoelastic_summary.json"
    th = result.thermal

    np.savez_compressed(
        npz_path,
        x=th.x,
        z=th.z,
        X=th.X,
        Z=th.Z,
        T=th.T,
        qx=th.qx,
        qz=th.qz,
        q_mag=th.q_mag,
        Q=th.Q,
        k_field=th.k_field,
        interface_z=np.asarray(th.interface_z, dtype=np.float64),
        ux=result.ux,
        uz=result.uz,
        u_mag=result.u_mag,
        eps_xx=result.eps_xx,
        eps_zz=result.eps_zz,
        gamma_xz=result.gamma_xz,
        sigma_xx=result.sigma_xx,
        sigma_zz=result.sigma_zz,
        tau_xz=result.tau_xz,
        sigma_yy=result.sigma_yy,
        sigma_vm=result.sigma_vm,
    )

    summary: dict[str, Any] = {
        "run_name": run_name,
        "config_path": str(config.source_path) if config.source_path is not None else None,
        "is_multimaterial": config.is_multimaterial,
        "mechanics_model": result.model,
        "reference_temperature": result.reference_temperature,
        "geometry": {
            "length_x_m": config.geometry.length_x,
            "length_z_m": config.geometry.length_z,
            "interface_z_m": list(th.interface_z),
        },
        "grid": {
            "mesh_sensitivity": config.grid.sensitivity,
            "nx": config.grid.nx,
            "nz": config.grid.nz,
            "dx_m": th.dx,
            "dz_m": th.dz,
        },
        "thermal_metrics": {
            "temperature_unit": config.visualization.temperature_unit,
            "T_min": float(np.min(th.T)),
            "T_max": float(np.max(th.T)),
            "T_mean": float(np.mean(th.T)),
            "q_mag_max_W_per_m2": float(np.max(th.q_mag)),
            "linear_residual_rel": th.residual_rel,
            "energy_balance_W_per_m": th.energy_balance,
        },
        "mechanical_metrics": {
            "ux_min_m": float(np.min(result.ux)),
            "ux_max_m": float(np.max(result.ux)),
            "uz_min_m": float(np.min(result.uz)),
            "uz_max_m": float(np.max(result.uz)),
            "u_mag_max_m": float(np.max(result.u_mag)),
            "sigma_xx_min_Pa": float(np.min(result.sigma_xx)),
            "sigma_xx_max_Pa": float(np.max(result.sigma_xx)),
            "sigma_zz_min_Pa": float(np.min(result.sigma_zz)),
            "sigma_zz_max_Pa": float(np.max(result.sigma_zz)),
            "tau_xz_max_Pa": float(np.max(np.abs(result.tau_xz))),
            "sigma_vm_max_Pa": float(np.max(result.sigma_vm)),
            "linear_residual_inf": result.residual_max,
            "linear_residual_rel": result.residual_rel,
        },
    }

    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    return {"npz": npz_path, "summary": summary_path}

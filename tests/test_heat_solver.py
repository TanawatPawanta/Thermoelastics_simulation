"""Automated verification suite for 2D steady-state heat conduction simulation (XZ plane)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat
import numpy as np

from src import (
    DEFAULT_MESH_DX,
    DEFAULT_MESH_DZ,
    MESH_PRESET_ORDER,
    BoundaryCondition,
    BoundaryConditionsConfig,
    GeometryConfig,
    GridConfig,
    HeatSourceConfig,
    MaterialConfig,
    OutputConfig,
    PlateLayerConfig,
    SimulationConfig,
    VisualizationConfig,
    extract_horizontal_slice,
    extract_vertical_slice,
    load_config,
    parse_config,
    resolve_cross_sections,
    resolve_mesh_grid,
    resolve_mesh_resolution,
    run_centerline_mesh_study,
    run_mesh_independence_study,
    save_figure,
    save_mesh_study_report,
    save_solution,
    solve_steady_state_heat,
    with_cross_sections,
    with_mesh_resolution,
    with_mesh_sensitivity,
    with_save_results,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_E_PATH = REPO_ROOT / "configs" / "config_E_mixed_bottom_flux.yaml"
CONFIG_A_PATH = REPO_ROOT / "configs" / "config_A_1d_linear.yaml"
CONFIG_I_PATH = REPO_ROOT / "configs" / "config_I_multimaterial_2plates.yaml"
CONFIG_J_PATH = REPO_ROOT / "configs" / "config_J_multimaterial_3plates.yaml"
NOTEBOOK_PATH = REPO_ROOT / "steady_state_heat_2d.ipynb"
STUDY_NOTEBOOK_PATH = REPO_ROOT / "mesh_independence_study.ipynb"
CENTERLINE_NOTEBOOK_PATH = REPO_ROOT / "centerline_mesh_study.ipynb"


def _make_config(
    *,
    k: float = 100.0,
    Lx: float = 1.0,
    Lz: float = 0.5,
    nx: int = 41,
    nz: int = 21,
    uniform_q: float = 0.0,
    left: tuple[str, float] = ("dirichlet", 100.0),
    right: tuple[str, float] = ("dirichlet", 20.0),
    top: tuple[str, float] = ("neumann", 0.0),
    bottom: tuple[str, float] = ("neumann", 0.0),
    save_results: bool = False,
    result_dir: str = "result",
    run_name: str = "test_run",
) -> SimulationConfig:
    return SimulationConfig(
        material=MaterialConfig(name="TestMaterial", thermal_conductivity=k),
        geometry=GeometryConfig(length_x=Lx, length_z=Lz),
        grid=GridConfig(nx=nx, nz=nz, sensitivity="custom"),
        heat_source=HeatSourceConfig(uniform_q=uniform_q),
        boundary_conditions=BoundaryConditionsConfig(
            left=BoundaryCondition(type=left[0], value=left[1]),  # type: ignore[arg-type]
            right=BoundaryCondition(type=right[0], value=right[1]),  # type: ignore[arg-type]
            top=BoundaryCondition(type=top[0], value=top[1]),  # type: ignore[arg-type]
            bottom=BoundaryCondition(type=bottom[0], value=bottom[1]),  # type: ignore[arg-type]
        ),
        output=OutputConfig(
            save_results=save_results,
            result_dir=result_dir,
            run_name=run_name,
        ),
        visualization=VisualizationConfig(),
    )


class TestConfigLoader(unittest.TestCase):
    def test_load_default_yaml_uses_resolution_mode(self) -> None:
        cfg = load_config(CONFIG_E_PATH)
        self.assertEqual(cfg.material.name, "Aluminum 6061")
        self.assertAlmostEqual(cfg.material.thermal_conductivity, 167.0)
        self.assertAlmostEqual(cfg.geometry.length_x, 1.0)
        self.assertAlmostEqual(cfg.geometry.length_z, 0.6)
        self.assertEqual(cfg.grid.sensitivity, "resolution")
        self.assertAlmostEqual(cfg.grid.target_dx, 0.02)  # type: ignore[arg-type]
        self.assertAlmostEqual(cfg.grid.target_dz, 0.02)  # type: ignore[arg-type]
        self.assertEqual(cfg.grid.nx, 51)
        self.assertEqual(cfg.grid.nz, 31)
        self.assertFalse(cfg.output.save_results)
        self.assertEqual(cfg.output.result_dir, "result")

    def test_omitted_mesh_section_defaults_to_dx_dz_resolution(self) -> None:
        raw = {
            "material": {"name": "Al", "thermal_conductivity": 100.0},
            "geometry": {"length_x": 1.0, "length_z": 0.6},
            "boundary_conditions": {
                "left": {"type": "dirichlet", "value": 100.0},
                "right": {"type": "dirichlet", "value": 20.0},
                "top": {"type": "neumann", "value": 0.0},
                "bottom": {"type": "neumann", "value": 0.0},
            },
        }
        cfg = parse_config(raw)
        self.assertEqual(cfg.grid.sensitivity, "resolution")
        self.assertAlmostEqual(cfg.grid.target_dx, DEFAULT_MESH_DX)  # type: ignore[arg-type]
        self.assertAlmostEqual(cfg.grid.target_dz, DEFAULT_MESH_DZ)  # type: ignore[arg-type]
        self.assertEqual(cfg.grid.nx, 51)
        self.assertEqual(cfg.grid.nz, 31)

    def test_mesh_resolution_rounding_and_validation(self) -> None:
        geom = GeometryConfig(length_x=1.0, length_z=0.6)
        grid = resolve_mesh_resolution(0.03, 0.05, geom)
        self.assertEqual(grid.sensitivity, "resolution")
        self.assertEqual(grid.nx, 34)  # round(1.0 / 0.03) = 33 -> 34 nodes
        self.assertEqual(grid.nz, 13)  # round(0.6 / 0.05) = 12 -> 13 nodes

        with self.assertRaises(ValueError):
            resolve_mesh_resolution(-0.01, 0.02, geom)

        # Partial dx without dz rejected
        raw = {
            "material": {"name": "Al", "thermal_conductivity": 100.0},
            "geometry": {"length_x": 1.0, "length_z": 0.6},
            "mesh": {"dx": 0.02},
            "boundary_conditions": {
                "left": {"type": "dirichlet", "value": 100.0},
                "right": {"type": "dirichlet", "value": 20.0},
                "top": {"type": "neumann", "value": 0.0},
                "bottom": {"type": "neumann", "value": 0.0},
            },
        }
        with self.assertRaises(ValueError):
            parse_config(raw)

        # Combining dx/dz with non-resolution COMSOL preset rejected
        raw["mesh"] = {"dx": 0.02, "dz": 0.02, "sensitivity": "fine"}
        with self.assertRaises(ValueError):
            parse_config(raw)

    def test_with_mesh_resolution_override(self) -> None:
        cfg = load_config(CONFIG_E_PATH)
        fine_cfg = with_mesh_resolution(cfg, dx=0.01, dz=0.01)
        self.assertEqual(fine_cfg.grid.nx, 101)
        self.assertEqual(fine_cfg.grid.nz, 61)
        self.assertEqual(cfg.grid.nx, 51)

    def test_comsol_presets_strictly_increasing_odd_nodes(self) -> None:
        geom = GeometryConfig(length_x=1.0, length_z=0.6)
        prev_nodes = 0
        for preset in MESH_PRESET_ORDER:
            grid = resolve_mesh_grid(preset, geom)
            self.assertEqual(grid.sensitivity, preset)
            self.assertEqual(grid.nx % 2, 1)
            self.assertEqual(grid.nz % 2, 1)
            n_nodes = grid.nx * grid.nz
            self.assertGreater(n_nodes, prev_nodes)
            prev_nodes = n_nodes

    def test_reject_invalid_mesh_sensitivity(self) -> None:
        geom = GeometryConfig(length_x=1.0, length_z=0.6)
        with self.assertRaises(ValueError):
            resolve_mesh_grid("ultra_mega_fine", geom)
        with self.assertRaises(ValueError):
            resolve_mesh_grid("custom", geom, nx=2, nz=10)

    def test_with_mesh_sensitivity_override(self) -> None:
        cfg = load_config(CONFIG_E_PATH)
        coarse_cfg = with_mesh_sensitivity(cfg, "coarse")
        self.assertEqual(coarse_cfg.grid.sensitivity, "coarse")
        self.assertEqual(coarse_cfg.grid.nx, 19)
        self.assertEqual(coarse_cfg.grid.nz, 13)
        self.assertEqual(cfg.grid.sensitivity, "resolution")

    def test_reject_all_neumann(self) -> None:
        raw = {
            "material": {"name": "Al", "thermal_conductivity": 100.0},
            "geometry": {"length_x": 1.0, "length_z": 1.0},
            "grid": {"nx": 11, "nz": 11},
            "boundary_conditions": {
                "left": {"type": "neumann", "value": 0.0},
                "right": {"type": "neumann", "value": 0.0},
                "top": {"type": "neumann", "value": 0.0},
                "bottom": {"type": "neumann", "value": 0.0},
            },
        }
        with self.assertRaises(ValueError):
            parse_config(raw)

    def test_reject_invalid_bc_type(self) -> None:
        raw = {
            "material": {"name": "Al", "thermal_conductivity": 100.0},
            "geometry": {"length_x": 1.0, "length_z": 1.0},
            "grid": {"nx": 11, "nz": 11},
            "boundary_conditions": {
                "left": {"type": "dirichlet", "value": 100.0},
                "right": {"type": "robin", "value": 10.0},
                "top": {"type": "neumann", "value": 0.0},
                "bottom": {"type": "neumann", "value": 0.0},
            },
        }
        with self.assertRaises(ValueError):
            parse_config(raw)

    def test_reject_non_positive_k_and_tiny_grid(self) -> None:
        base = {
            "material": {"name": "Al", "thermal_conductivity": -5.0},
            "geometry": {"length_x": 1.0, "length_z": 1.0},
            "grid": {"nx": 11, "nz": 11},
            "boundary_conditions": {
                "left": {"type": "dirichlet", "value": 100.0},
                "right": {"type": "dirichlet", "value": 20.0},
                "top": {"type": "neumann", "value": 0.0},
                "bottom": {"type": "neumann", "value": 0.0},
            },
        }
        with self.assertRaises(ValueError):
            parse_config(base)

        base["material"]["thermal_conductivity"] = 50.0
        base["grid"]["nx"] = 2
        with self.assertRaises(ValueError):
            parse_config(base)

    def test_with_save_results_override(self) -> None:
        cfg = load_config(CONFIG_E_PATH)
        self.assertFalse(cfg.output.save_results)
        cfg_on = with_save_results(cfg, True)
        self.assertTrue(cfg_on.output.save_results)
        self.assertFalse(cfg.output.save_results)

    def test_multimaterial_validation_errors(self) -> None:
        base = {
            "geometry": {"length_x": 1.0, "length_z": 0.99},  # Mismatched with 0.3 + 0.3
            "plates": [
                {
                    "name": "P1",
                    "length_z": 0.3,
                    "material": {"name": "Cu", "thermal_conductivity": 401.0},
                },
                {
                    "name": "P2",
                    "length_z": 0.3,
                    "material": {"name": "SS", "thermal_conductivity": 16.2},
                },
            ],
            "boundary_conditions": {
                "left": {"type": "neumann", "value": 0.0},
                "right": {"type": "neumann", "value": 0.0},
                "top": {"type": "dirichlet", "value": 20.0},
                "bottom": {"type": "dirichlet", "value": 100.0},
            },
        }
        with self.assertRaises(ValueError):
            parse_config(base)

        # Reject unsupported per-plate top/bottom override
        base["geometry"].pop("length_z")
        base["plates"][0]["boundary_conditions"] = {"top": {"type": "dirichlet", "value": 50.0}}
        with self.assertRaises(ValueError):
            parse_config(base)

        # Reject all-Neumann multi-material stack
        base["plates"][0].pop("boundary_conditions")
        base["boundary_conditions"]["top"] = {"type": "neumann", "value": 0.0}
        base["boundary_conditions"]["bottom"] = {"type": "neumann", "value": 0.0}
        with self.assertRaises(ValueError):
            parse_config(base)


class TestHeatSolverPhysics(unittest.TestCase):
    def test_1d_dirichlet_dirichlet_linear(self) -> None:
        """Verify 1D linear conduction: T(x) = T_L + (T_R - T_L) * x / L_x."""
        T_L, T_R, Lx, k = 120.0, 20.0, 2.0, 150.0
        cfg = _make_config(
            k=k,
            Lx=Lx,
            Lz=0.8,
            nx=41,
            nz=17,
            left=("dirichlet", T_L),
            right=("dirichlet", T_R),
            top=("neumann", 0.0),
            bottom=("neumann", 0.0),
        )
        res = solve_steady_state_heat(cfg)
        T_exact = T_L + (T_R - T_L) * (res.X / Lx)
        max_err = float(np.max(np.abs(res.T - T_exact)))
        self.assertLess(max_err, 1e-11)

        expected_qx = -k * (T_R - T_L) / Lx
        self.assertLess(float(np.max(np.abs(res.qx - expected_qx))), 1e-9)
        self.assertLess(float(np.max(np.abs(res.qz))), 1e-9)

    def test_1d_dirichlet_neumann_prescribed_flux(self) -> None:
        """Verify 1D prescribed flux: T(x) = T_L + (q_in / k) * x."""
        T_L, q_in, k, Lx = 30.0, 4000.0, 200.0, 1.5
        cfg = _make_config(
            k=k,
            Lx=Lx,
            Lz=0.6,
            nx=31,
            nz=15,
            left=("dirichlet", T_L),
            right=("neumann", q_in),
            top=("neumann", 0.0),
            bottom=("neumann", 0.0),
        )
        res = solve_steady_state_heat(cfg)
        T_exact = T_L + (q_in / k) * res.X
        max_err = float(np.max(np.abs(res.T - T_exact)))
        self.assertLess(max_err, 1e-11)

        self.assertLess(float(np.max(np.abs(res.qx - (-q_in)))), 1e-9)
        self.assertLess(abs(res.energy_balance), 1e-9)

    def test_1d_uniform_heat_generation_parabolic(self) -> None:
        """Verify 1D parabolic source: T(x) = T_R + Q0 / (2k) * (L_x^2 - x^2)."""
        T_R, Q0, k, Lx = 25.0, 60000.0, 120.0, 1.0
        cfg = _make_config(
            k=k,
            Lx=Lx,
            Lz=0.5,
            nx=41,
            nz=15,
            uniform_q=Q0,
            left=("neumann", 0.0),
            right=("dirichlet", T_R),
            top=("neumann", 0.0),
            bottom=("neumann", 0.0),
        )
        res = solve_steady_state_heat(cfg)
        T_exact = T_R + (Q0 / (2.0 * k)) * (Lx ** 2 - res.X ** 2)
        max_err = float(np.max(np.abs(res.T - T_exact)))
        rel_err = max_err / float(np.max(np.abs(T_exact)))
        self.assertLess(max_err, 1e-10)
        self.assertLess(rel_err, 1e-12)
        self.assertLess(abs(res.energy_balance), 1e-8)

    def test_2d_manufactured_solution_second_order_convergence(self) -> None:
        """Verify 2D manufactured solution and O(h^2) grid convergence rate in XZ."""
        k, Lx, Lz = 80.0, 1.2, 0.9
        errors: list[float] = []
        for n in (21, 41, 81):
            cfg = _make_config(
                k=k,
                Lx=Lx,
                Lz=Lz,
                nx=n,
                nz=n,
                left=("dirichlet", 0.0),
                right=("dirichlet", 0.0),
                top=("dirichlet", 0.0),
                bottom=("dirichlet", 0.0),
            )
            x = np.linspace(0.0, Lx, n)
            z = np.linspace(0.0, Lz, n)
            X, Z = np.meshgrid(x, z, indexing="xy")

            T_exact = np.sin(np.pi * X / Lx) * np.sin(np.pi * Z / Lz)
            Q_exact = (
                k
                * (np.pi ** 2)
                * (1.0 / (Lx ** 2) + 1.0 / (Lz ** 2))
                * T_exact
            )
            res = solve_steady_state_heat(cfg, custom_q=Q_exact)
            errors.append(float(np.max(np.abs(res.T - T_exact))))

        rate_1 = np.log2(errors[0] / errors[1])
        rate_2 = np.log2(errors[1] / errors[2])
        self.assertGreater(rate_1, 1.95)
        self.assertGreater(rate_2, 1.98)
        self.assertLess(errors[-1], 2e-4)

    def test_default_config_energy_conservation_and_residual(self) -> None:
        cfg = load_config(CONFIG_E_PATH)
        res = solve_steady_state_heat(cfg)
        self.assertLess(res.residual_rel, 1e-12)
        q_scale = max(abs(cfg.boundary_conditions.bottom.value * cfg.geometry.length_x), 1.0)
        self.assertLess(abs(res.energy_balance) / q_scale, 0.05)


class TestMultiMaterialPlates(unittest.TestCase):
    def test_1d_vertical_2plate_series_exact_nonuniform_dz(self) -> None:
        """Verify 2-plate series conduction with non-divisible layer heights (dz1 != dz2)."""
        H1, H2 = 0.25, 0.35
        k1, k2 = 401.0, 16.2
        T_B, T_T = 120.0, 20.0
        raw = {
            "geometry": {"length_x": 1.0},
            "plates": [
                {"name": "Cu", "length_z": H1, "material": {"name": "Copper", "thermal_conductivity": k1}},
                {"name": "SS", "length_z": H2, "material": {"name": "Steel", "thermal_conductivity": k2}},
            ],
            "mesh": {"dx": 0.05, "dz": 0.02},  # 0.25/0.02=12.5->12, 0.35/0.02=17.5->18 => dz1 != dz2
            "boundary_conditions": {
                "left": {"type": "neumann", "value": 0.0},
                "right": {"type": "neumann", "value": 0.0},
                "bottom": {"type": "dirichlet", "value": T_B},
                "top": {"type": "dirichlet", "value": T_T},
            },
        }
        cfg = parse_config(raw)
        res = solve_steady_state_heat(cfg)

        self.assertTrue(cfg.is_multimaterial)
        self.assertEqual(len(res.interface_z), 1)
        self.assertAlmostEqual(res.interface_z[0], H1)
        self.assertNotAlmostEqual(res.dz_layers[0], res.dz_layers[1])

        # Exact analytical piecewise-linear temperature and uniform heat flux q_z
        R1, R2 = H1 / k1, H2 / k2
        q_exact = (T_B - T_T) / (R1 + R2)
        T_int_exact = T_B - q_exact * R1

        T_exact = np.where(
            res.Z <= H1 + 1e-12,
            T_B - (q_exact / k1) * res.Z,
            T_int_exact - (q_exact / k2) * (res.Z - H1),
        )
        self.assertLess(float(np.max(np.abs(res.T - T_exact))), 1e-11)
        self.assertLess(float(np.max(np.abs(res.qz - q_exact))) / abs(q_exact), 1e-11)
        self.assertLess(float(np.max(np.abs(res.qx))), 1e-9)
        self.assertLess(abs(res.energy_balance), 1e-8)

    def test_1d_vertical_3plate_series_exact(self) -> None:
        """Verify 3-plate vertical series conduction matches analytical piecewise-linear solution."""
        H = (0.20, 0.15, 0.25)
        K = (401.0, 16.2, 167.0)
        T_B, T_T = 150.0, 30.0
        raw = {
            "geometry": {"length_x": 0.8},
            "plates": [
                {"name": f"P{idx+1}", "length_z": h, "material": {"name": f"M{idx+1}", "thermal_conductivity": k}}
                for idx, (h, k) in enumerate(zip(H, K))
            ],
            "mesh": {"dx": 0.04, "dz": 0.02},
            "boundary_conditions": {
                "left": {"type": "neumann", "value": 0.0},
                "right": {"type": "neumann", "value": 0.0},
                "bottom": {"type": "dirichlet", "value": T_B},
                "top": {"type": "dirichlet", "value": T_T},
            },
        }
        cfg = parse_config(raw)
        res = solve_steady_state_heat(cfg)

        R = [h / k for h, k in zip(H, K)]
        q_exact = (T_B - T_T) / sum(R)
        T1 = T_B - q_exact * R[0]
        T2 = T1 - q_exact * R[1]
        z1, z2 = H[0], H[0] + H[1]

        T_exact = np.where(
            res.Z <= z1 + 1e-12,
            T_B - (q_exact / K[0]) * res.Z,
            np.where(
                res.Z <= z2 + 1e-12,
                T1 - (q_exact / K[1]) * (res.Z - z1),
                T2 - (q_exact / K[2]) * (res.Z - z2),
            ),
        )
        self.assertLess(float(np.max(np.abs(res.T - T_exact))), 1e-11)
        self.assertLess(float(np.max(np.abs(res.qz - q_exact))) / abs(q_exact), 1e-11)
        self.assertLess(abs(res.energy_balance), 1e-8)

    def test_1d_horizontal_2plate_parallel_exact(self) -> None:
        """Verify 2-plate horizontal parallel conduction: exact T(x) and per-layer qx."""
        Lx, H1, H2 = 1.0, 0.30, 0.30
        k1, k2 = 401.0, 16.2
        T_L, T_R = 100.0, 20.0
        raw = {
            "geometry": {"length_x": Lx},
            "plates": [
                {"name": "Cu", "length_z": H1, "material": {"name": "Copper", "thermal_conductivity": k1}},
                {"name": "SS", "length_z": H2, "material": {"name": "Steel", "thermal_conductivity": k2}},
            ],
            "mesh": {"dx": 0.05, "dz": 0.05},
            "boundary_conditions": {
                "left": {"type": "dirichlet", "value": T_L},
                "right": {"type": "dirichlet", "value": T_R},
                "bottom": {"type": "neumann", "value": 0.0},
                "top": {"type": "neumann", "value": 0.0},
            },
        }
        cfg = parse_config(raw)
        res = solve_steady_state_heat(cfg)

        T_exact = T_L + (T_R - T_L) * (res.X / Lx)
        self.assertLess(float(np.max(np.abs(res.T - T_exact))), 1e-11)
        self.assertLess(float(np.max(np.abs(res.qz))), 1e-9)

        # Verify distinct horizontal heat flux in each plate interior
        qx1_exact = -k1 * (T_R - T_L) / Lx
        qx2_exact = -k2 * (T_R - T_L) / Lx
        self.assertLess(float(np.max(np.abs(res.qx[1:5, :] - qx1_exact))), 1e-9)
        self.assertLess(float(np.max(np.abs(res.qx[7:12, :] - qx2_exact))), 1e-9)
        self.assertLess(abs(res.energy_balance), 1e-8)

    def test_load_and_solve_config_I_and_J(self) -> None:
        cfg_i = load_config(CONFIG_I_PATH)
        self.assertTrue(cfg_i.is_multimaterial)
        self.assertEqual(len(cfg_i.resolved_plates), 2)
        res_i = solve_steady_state_heat(cfg_i)
        self.assertLess(res_i.residual_rel, 1e-12)
        self.assertEqual(res_i.interface_z, (0.30,))
        self.assertLess(abs(res_i.energy_balance), 1e-8)

        cfg_j = load_config(CONFIG_J_PATH)
        self.assertTrue(cfg_j.is_multimaterial)
        self.assertEqual(len(cfg_j.resolved_plates), 3)
        self.assertIsNotNone(cfg_j.resolved_plates[0].left_bc)
        self.assertIsNotNone(cfg_j.resolved_plates[2].right_bc)
        res_j = solve_steady_state_heat(cfg_j)
        self.assertLess(res_j.residual_rel, 1e-12)
        self.assertEqual(len(res_j.interface_z), 2)
        self.assertAlmostEqual(res_j.interface_z[0], 0.20)
        self.assertAlmostEqual(res_j.interface_z[1], 0.40)


class TestCrossSectionVisualization(unittest.TestCase):
    def test_default_and_custom_cross_section_resolution(self) -> None:
        cfg = load_config(CONFIG_E_PATH)
        xs, zs = resolve_cross_sections(cfg)
        self.assertEqual(xs, (0.5,))
        self.assertEqual(zs, (0.3,))

        cfg_ov = with_cross_sections(cfg, cross_section_x=[0.2, 0.8], cross_section_z=0.15)
        xs2, zs2 = resolve_cross_sections(cfg_ov)
        self.assertEqual(xs2, (0.2, 0.8))
        self.assertEqual(zs2, (0.15,))

        # Out-of-bounds and empty list rejected
        with self.assertRaises(ValueError):
            with_cross_sections(cfg, cross_section_x=1.5)
        with self.assertRaises(ValueError):
            with_cross_sections(cfg, cross_section_z=-0.01)
        with self.assertRaises(ValueError):
            with_cross_sections(cfg, cross_section_x=[])

    def test_exact_and_interpolated_slice_extraction(self) -> None:
        cfg = _make_config(
            k=100.0,
            Lx=1.0,
            Lz=0.6,
            nx=11,
            nz=7,
            left=("dirichlet", 100.0),
            right=("dirichlet", 20.0),
            top=("neumann", 0.0),
            bottom=("neumann", 0.0),
        )
        res = solve_steady_state_heat(cfg)

        # Exact grid node x = 0.50 -> T = 60.0 everywhere along z
        v_exact = extract_vertical_slice(res, 0.50)
        np.testing.assert_allclose(v_exact, 60.0, atol=1e-11)

        # Mid-cell interpolated x = 0.25 (between 0.2 and 0.3) -> T = 80.0
        v_interp = extract_vertical_slice(res, 0.25)
        np.testing.assert_allclose(v_interp, 80.0, atol=1e-11)

        # Horizontal slice at mid-cell z = 0.25 -> linear 100 -> 20
        h_interp = extract_horizontal_slice(res, 0.25)
        np.testing.assert_allclose(h_interp, 100.0 - 80.0 * res.x, atol=1e-11)

        with self.assertRaises(ValueError):
            extract_horizontal_slice(res, 0.9)
        with self.assertRaises(ValueError):
            extract_vertical_slice(res, -0.1)


class TestMeshIndependenceStudy(unittest.TestCase):
    def test_all_five_configs_load(self) -> None:
        expected = [
            "config_A_1d_linear.yaml",
            "config_B_uniform_source.yaml",
            "config_C_asymmetric_bcs.yaml",
            "config_D_high_flux_cooling.yaml",
            "config_E_mixed_bottom_flux.yaml",
        ]
        for fname in expected:
            cfg = load_config(REPO_ROOT / "configs" / fname)
            self.assertEqual(cfg.grid.sensitivity, "resolution")

    def test_study_config_A_is_exact_linear(self) -> None:
        cfg = load_config(CONFIG_A_PATH)
        report = run_mesh_independence_study(cfg, tolerance_pct=0.1)
        self.assertEqual(len(report.entries), len(MESH_PRESET_ORDER))
        self.assertTrue(report.is_exact_linear)
        self.assertEqual(report.independent_preset, "extremely_coarse")

    def test_study_default_config_converges(self) -> None:
        cfg = load_config(CONFIG_E_PATH)
        report = run_mesh_independence_study(cfg, tolerance_pct=0.5)
        self.assertFalse(report.is_exact_linear)
        self.assertIsNotNone(report.independent_preset)
        self.assertGreater(report.entries[0].err_ref_max, report.entries[-2].err_ref_max)

    def test_save_mesh_study_report_respects_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _make_config(save_results=False, result_dir=tmpdir, run_name="study_test")
            rep = run_mesh_independence_study(cfg, presets=("coarse", "normal"))
            self.assertIsNone(save_mesh_study_report(rep, cfg))

            cfg_on = with_save_results(cfg, True)
            csv_path = save_mesh_study_report(rep, cfg_on)
            self.assertIsNotNone(csv_path)
            assert csv_path is not None
            self.assertTrue(csv_path.is_file())


class TestCenterlineMeshStudy(unittest.TestCase):
    def test_exp2_same_material_configs_and_convergence_ordering(self) -> None:
        names = (
            "config_F_al_smooth_bcs",
            "config_G_al_source_and_flux",
            "config_H_al_centerline_hotspot",
        )
        cfgs = [load_config(REPO_ROOT / "configs" / f"{n}.yaml") for n in names]

        for cfg in cfgs[1:]:
            self.assertEqual(cfg.material.name, cfgs[0].material.name)
            self.assertAlmostEqual(
                cfg.material.thermal_conductivity, cfgs[0].material.thermal_conductivity
            )
            self.assertEqual(cfg.geometry, cfgs[0].geometry)

        reports = [
            run_centerline_mesh_study(cfg, tolerance_pct=0.1, config_name=n)
            for cfg, n in zip(cfgs, names)
        ]
        for rep in reports:
            self.assertIsNotNone(rep.independent_preset)
            self.assertGreater(rep.entries[0].err_ref_cl_linf, rep.entries[-2].err_ref_cl_linf)

        idx_f = MESH_PRESET_ORDER.index(reports[0].independent_preset)  # type: ignore[arg-type]
        idx_h = MESH_PRESET_ORDER.index(reports[2].independent_preset)  # type: ignore[arg-type]
        self.assertGreaterEqual(idx_h, idx_f)


class TestOutputSavingFlag(unittest.TestCase):
    def test_save_flag_false_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _make_config(save_results=False, result_dir=tmpdir, run_name="nosave")
            res = solve_steady_state_heat(cfg)
            fig, ax = plt.subplots()
            ax.plot(res.x, res.T[0, :])
            try:
                sol_out = save_solution(res, cfg)
                fig_out = save_figure(fig, "plot", cfg)
            finally:
                plt.close(fig)

            self.assertIsNone(sol_out)
            self.assertIsNone(fig_out)
            self.assertEqual(list(Path(tmpdir).rglob("*")), [])

    def test_save_flag_true_writes_solution_and_figure(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _make_config(save_results=True, result_dir=tmpdir, run_name="saved_case")
            res = solve_steady_state_heat(cfg)
            fig, ax = plt.subplots()
            ax.plot(res.x, res.T[0, :])
            try:
                sol_out = save_solution(res, cfg)
                fig_out = save_figure(fig, "slice", cfg)
            finally:
                plt.close(fig)

            self.assertIsNotNone(sol_out)
            self.assertIsNotNone(fig_out)
            assert sol_out is not None and fig_out is not None

            self.assertTrue(sol_out["npz"].is_file())
            self.assertTrue(sol_out["summary"].is_file())
            self.assertTrue(fig_out.is_file())
            self.assertEqual(sol_out["npz"].parent.name, "solutions")
            self.assertEqual(fig_out.parent.name, "figures")

            with np.load(sol_out["npz"]) as data:
                np.testing.assert_allclose(data["T"], res.T)
                np.testing.assert_allclose(data["z"], res.z)
                np.testing.assert_allclose(data["qz"], res.qz)
                np.testing.assert_allclose(data["k_field"], res.k_field)
            summary = json.loads(sol_out["summary"].read_text(encoding="utf-8"))
            self.assertEqual(summary["run_name"], "saved_case")
            self.assertAlmostEqual(summary["metrics"]["T_max"], float(res.T.max()))
            self.assertIn("length_z_m", summary["geometry"])


class TestNotebookExecution(unittest.TestCase):
    def _run_notebook(self, nb_path: Path) -> None:
        nb = nbformat.read(nb_path, as_version=4)
        nbformat.validate(nb)

        namespace: dict[str, object] = {}
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")
            for idx, cell in enumerate(nb.cells):
                if cell.cell_type == "code":
                    try:
                        exec(
                            compile(cell.source, f"{nb_path.name}#cell-{idx}", "exec"),
                            namespace,
                        )
                    finally:
                        plt.close("all")

        solutions_files = [
            p for p in (REPO_ROOT / "result" / "solutions").iterdir() if p.name != ".gitkeep"
        ]
        figures_files = [
            p for p in (REPO_ROOT / "result" / "figures").iterdir() if p.name != ".gitkeep"
        ]
        self.assertEqual(solutions_files, [])
        self.assertEqual(figures_files, [])

    def test_notebook_valid_and_all_cells_execute(self) -> None:
        self._run_notebook(NOTEBOOK_PATH)

    def test_centerline_study_notebook_valid_and_executes(self) -> None:
        self._run_notebook(CENTERLINE_NOTEBOOK_PATH)

    def test_mesh_study_notebook_valid_and_executes(self) -> None:
        self._run_notebook(STUDY_NOTEBOOK_PATH)


if __name__ == "__main__":
    unittest.main()

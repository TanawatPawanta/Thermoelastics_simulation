"""Automated verification suite for 2D steady-state heat conduction simulation."""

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
    parse_config,
    save_figure,
    save_solution,
    solve_steady_state_heat,
    with_save_results,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "default.yaml"
NOTEBOOK_PATH = REPO_ROOT / "steady_state_heat_2d.ipynb"


def _make_config(
    *,
    k: float = 100.0,
    Lx: float = 1.0,
    Ly: float = 0.5,
    nx: int = 41,
    ny: int = 21,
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
        geometry=GeometryConfig(length_x=Lx, length_y=Ly),
        grid=GridConfig(nx=nx, ny=ny),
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
    def test_load_default_yaml(self) -> None:
        cfg = load_config(DEFAULT_CONFIG_PATH)
        self.assertEqual(cfg.material.name, "Aluminum 6061")
        self.assertAlmostEqual(cfg.material.thermal_conductivity, 167.0)
        self.assertEqual(cfg.grid.nx, 81)
        self.assertEqual(cfg.grid.ny, 49)
        self.assertFalse(cfg.output.save_results)
        self.assertEqual(cfg.output.result_dir, "result")

    def test_reject_all_neumann(self) -> None:
        raw = {
            "material": {"name": "Al", "thermal_conductivity": 100.0},
            "geometry": {"length_x": 1.0, "length_y": 1.0},
            "grid": {"nx": 11, "ny": 11},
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
            "geometry": {"length_x": 1.0, "length_y": 1.0},
            "grid": {"nx": 11, "ny": 11},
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
            "geometry": {"length_x": 1.0, "length_y": 1.0},
            "grid": {"nx": 11, "ny": 11},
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
        cfg = load_config(DEFAULT_CONFIG_PATH)
        self.assertFalse(cfg.output.save_results)
        cfg_on = with_save_results(cfg, True)
        self.assertTrue(cfg_on.output.save_results)
        self.assertFalse(cfg.output.save_results)


class TestHeatSolverPhysics(unittest.TestCase):
    def test_1d_dirichlet_dirichlet_linear(self) -> None:
        """Verify Eq. (7.a): T(x) = T_L + (T_R - T_L) * x / L_x."""
        T_L, T_R, Lx, k = 120.0, 20.0, 2.0, 150.0
        cfg = _make_config(
            k=k,
            Lx=Lx,
            Ly=0.8,
            nx=41,
            ny=17,
            left=("dirichlet", T_L),
            right=("dirichlet", T_R),
            top=("neumann", 0.0),
            bottom=("neumann", 0.0),
        )
        res = solve_steady_state_heat(cfg)
        T_exact = T_L + (T_R - T_L) * (res.X / Lx)
        max_err = float(np.max(np.abs(res.T - T_exact)))
        self.assertLess(max_err, 1e-11)

        # Verify constant heat flux q_x = -k * (T_R - T_L) / L_x, q_y = 0
        expected_qx = -k * (T_R - T_L) / Lx
        self.assertLess(float(np.max(np.abs(res.qx - expected_qx))), 1e-9)
        self.assertLess(float(np.max(np.abs(res.qy))), 1e-9)

    def test_1d_dirichlet_neumann_prescribed_flux(self) -> None:
        """Verify Eq. (7.b): T(x) = T_L + (q_in / k) * x."""
        T_L, q_in, k, Lx = 30.0, 4000.0, 200.0, 1.5
        cfg = _make_config(
            k=k,
            Lx=Lx,
            Ly=0.6,
            nx=31,
            ny=15,
            left=("dirichlet", T_L),
            right=("neumann", q_in),
            top=("neumann", 0.0),
            bottom=("neumann", 0.0),
        )
        res = solve_steady_state_heat(cfg)
        T_exact = T_L + (q_in / k) * res.X
        max_err = float(np.max(np.abs(res.T - T_exact)))
        self.assertLess(max_err, 1e-11)

        # Inward flux at right edge means heat flows left (q_x = -q_in)
        self.assertLess(float(np.max(np.abs(res.qx - (-q_in)))), 1e-9)
        self.assertLess(abs(res.energy_balance), 1e-9)

    def test_1d_uniform_heat_generation_parabolic(self) -> None:
        """Verify Eq. (7.c): T(x) = T_R + Q0 / (2k) * (L_x^2 - x^2)."""
        T_R, Q0, k, Lx = 25.0, 60000.0, 120.0, 1.0
        cfg = _make_config(
            k=k,
            Lx=Lx,
            Ly=0.5,
            nx=41,
            ny=15,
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
        """Verify Eqs. (8.a)-(8.b) and O(h^2) grid convergence rate."""
        k, Lx, Ly = 80.0, 1.2, 0.9
        errors: list[float] = []
        for n in (21, 41, 81):
            cfg = _make_config(
                k=k,
                Lx=Lx,
                Ly=Ly,
                nx=n,
                ny=n,
                left=("dirichlet", 0.0),
                right=("dirichlet", 0.0),
                top=("dirichlet", 0.0),
                bottom=("dirichlet", 0.0),
            )
            x = np.linspace(0.0, Lx, n)
            y = np.linspace(0.0, Ly, n)
            X, Y = np.meshgrid(x, y, indexing="xy")

            T_exact = np.sin(np.pi * X / Lx) * np.sin(np.pi * Y / Ly)
            Q_exact = (
                k
                * (np.pi ** 2)
                * (1.0 / (Lx ** 2) + 1.0 / (Ly ** 2))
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
        cfg = load_config(DEFAULT_CONFIG_PATH)
        res = solve_steady_state_heat(cfg)
        self.assertLess(res.residual_rel, 1e-12)
        # Bottom edge injects 5000 W/m^2 * 1.0 m = 5000 W/m; net boundary balance should be small
        q_scale = max(abs(cfg.boundary_conditions.bottom.value * cfg.geometry.length_x), 1.0)
        self.assertLess(abs(res.energy_balance) / q_scale, 0.03)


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
            summary = json.loads(sol_out["summary"].read_text(encoding="utf-8"))
            self.assertEqual(summary["run_name"], "saved_case")
            self.assertAlmostEqual(summary["metrics"]["T_max"], float(res.T.max()))


class TestNotebookExecution(unittest.TestCase):
    def test_notebook_valid_and_all_cells_execute(self) -> None:
        nb = nbformat.read(NOTEBOOK_PATH, as_version=4)
        nbformat.validate(nb)

        namespace: dict[str, object] = {}
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")
            for idx, cell in enumerate(nb.cells):
                if cell.cell_type == "code":
                    try:
                        exec(
                            compile(cell.source, f"{NOTEBOOK_PATH.name}#cell-{idx}", "exec"),
                            namespace,
                        )
                    finally:
                        plt.close("all")

        # Verify default config has save_results=False so no artifacts were dumped into result/
        solutions_files = [
            p for p in (REPO_ROOT / "result" / "solutions").iterdir() if p.name != ".gitkeep"
        ]
        figures_files = [
            p for p in (REPO_ROOT / "result" / "figures").iterdir() if p.name != ".gitkeep"
        ]
        self.assertEqual(solutions_files, [])
        self.assertEqual(figures_files, [])


if __name__ == "__main__":
    unittest.main()

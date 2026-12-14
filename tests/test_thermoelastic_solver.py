"""Automated verification suite for 2D coupled linear thermoelasticity (Navier-Cauchy FDM)."""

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
    load_config,
    parse_config,
    save_thermoelastic_solution,
    solve_mechanical_deformation,
    solve_steady_state_heat,
    solve_thermoelastic,
    with_mechanics_model,
    with_save_results,
)
from src.thermoelastic_solver import _effective_moduli

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_K_PATH = REPO_ROOT / "configs" / "config_K_thermoelastic_free_plate.yaml"
CONFIG_K2_PATH = REPO_ROOT / "configs" / "config_K2_thermoelastic_bottom_heat.yaml"
CONFIG_L_PATH = REPO_ROOT / "configs" / "config_L_thermoelastic_bimetallic.yaml"
CONFIG_L2_PATH = REPO_ROOT / "configs" / "config_L2_thermoelastic_bimetallic_bottom_heat.yaml"
CONFIG_M_PATH = REPO_ROOT / "configs" / "config_M_thermoelastic_3plates.yaml"
THERMO_NOTEBOOK_PATH = REPO_ROOT / "thermoelastic_2d.ipynb"


def _make_single_thermo_raw(
    *,
    E: float = 100e9,
    nu: float = 0.3,
    alpha: float = 12e-6,
    k: float = 100.0,
    Lx: float = 1.0,
    Lz: float = 0.5,
    dx: float = 0.05,
    dz: float = 0.05,
    T_val: float = 120.0,
    T_ref: float = 20.0,
    model: str = "plane_stress",
    mech_bcs: dict[str, dict[str, object]] | None = None,
    point_constraints: list[dict[str, object]] | None = None,
    save_results: bool = False,
    result_dir: str = "result",
    run_name: str = "thermo_test",
) -> dict[str, object]:
    if mech_bcs is None:
        mech_bcs = {
            "left": {"type": "roller_x"},
            "right": {"type": "free"},
            "bottom": {"type": "roller_z"},
            "top": {"type": "free"},
        }
    return {
        "material": {
            "name": "TestAlloy",
            "thermal_conductivity": k,
            "youngs_modulus": E,
            "poissons_ratio": nu,
            "thermal_expansion": alpha,
        },
        "geometry": {"length_x": Lx, "length_z": Lz},
        "mesh": {"dx": dx, "dz": dz},
        "boundary_conditions": {
            "left": {"type": "dirichlet", "value": T_val},
            "right": {"type": "dirichlet", "value": T_val},
            "top": {"type": "dirichlet", "value": T_val},
            "bottom": {"type": "dirichlet", "value": T_val},
        },
        "mechanics": {
            "enabled": True,
            "model": model,
            "reference_temperature": T_ref,
            "boundary_conditions": mech_bcs,
            "point_constraints": point_constraints or [],
        },
        "output": {
            "save_results": save_results,
            "result_dir": result_dir,
            "run_name": run_name,
        },
    }


class TestThermoelasticConfig(unittest.TestCase):
    def test_load_configs_K_L_M(self) -> None:
        cfg_k = load_config(CONFIG_K_PATH)
        self.assertTrue(cfg_k.has_mechanics)
        assert cfg_k.mechanics is not None
        self.assertEqual(cfg_k.mechanics.model, "plane_stress")
        self.assertFalse(cfg_k.is_multimaterial)

        cfg_l = load_config(CONFIG_L_PATH)
        self.assertTrue(cfg_l.has_mechanics)
        self.assertTrue(cfg_l.is_multimaterial)
        self.assertEqual(len(cfg_l.resolved_plates), 2)

        cfg_m = load_config(CONFIG_M_PATH)
        self.assertTrue(cfg_m.has_mechanics)
        self.assertEqual(len(cfg_m.resolved_plates), 3)
        self.assertIsNotNone(cfg_m.resolved_plates[0].left_mech_bc)
        self.assertIsNotNone(cfg_m.resolved_plates[2].right_mech_bc)

    def test_with_mechanics_model_override(self) -> None:
        cfg = load_config(CONFIG_K_PATH)
        cfg_ps = with_mechanics_model(cfg, "plane_strain")
        assert cfg_ps.mechanics is not None and cfg.mechanics is not None
        self.assertEqual(cfg_ps.mechanics.model, "plane_strain")
        self.assertEqual(cfg.mechanics.model, "plane_stress")

    def test_reject_invalid_mechanical_configs(self) -> None:
        # Missing mechanical properties when mechanics enabled
        raw = _make_single_thermo_raw()
        del raw["material"]["youngs_modulus"]  # type: ignore[index]
        with self.assertRaises(ValueError):
            parse_config(raw)

        # Invalid Poisson's ratio >= 0.5
        raw_nu = _make_single_thermo_raw(nu=0.5)
        with self.assertRaises(ValueError):
            parse_config(raw_nu)

        # Under-constrained (all free edges, no point_constraints)
        raw_free = _make_single_thermo_raw(
            mech_bcs={
                "left": {"type": "free"},
                "right": {"type": "free"},
                "top": {"type": "free"},
                "bottom": {"type": "free"},
            }
        )
        with self.assertRaises(ValueError):
            parse_config(raw_free)


class TestThermoelasticPhysics(unittest.TestCase):
    def test_free_uniform_thermal_expansion_plane_stress_and_strain(self) -> None:
        """Verify exact free thermal expansion with zero stress in both models."""
        E, nu, alpha = 70e9, 0.33, 20e-6
        T_val, T_ref = 120.0, 20.0
        dT = T_val - T_ref

        # 1. Plane stress: ux = alpha*dT*x, uz = alpha*dT*z, all stresses = 0
        cfg_ps = parse_config(
            _make_single_thermo_raw(
                E=E, nu=nu, alpha=alpha, T_val=T_val, T_ref=T_ref, model="plane_stress"
            )
        )
        res_ps = solve_thermoelastic(cfg_ps)
        ux_exact = alpha * dT * res_ps.thermal.X
        uz_exact = alpha * dT * res_ps.thermal.Z
        self.assertLess(float(np.max(np.abs(res_ps.ux - ux_exact))), 1e-11)
        self.assertLess(float(np.max(np.abs(res_ps.uz - uz_exact))), 1e-11)
        self.assertLess(float(np.max(res_ps.sigma_vm)), 1e-3)

        # 2. Plane strain: ux = (1+nu)*alpha*dT*x, uz = (1+nu)*alpha*dT*z, sigma_yy = -E*alpha*dT
        cfg_pe = parse_config(
            _make_single_thermo_raw(
                E=E, nu=nu, alpha=alpha, T_val=T_val, T_ref=T_ref, model="plane_strain"
            )
        )
        res_pe = solve_thermoelastic(cfg_pe)
        ux_exact_pe = (1.0 + nu) * alpha * dT * res_pe.thermal.X
        uz_exact_pe = (1.0 + nu) * alpha * dT * res_pe.thermal.Z
        self.assertLess(float(np.max(np.abs(res_pe.ux - ux_exact_pe))), 1e-11)
        self.assertLess(float(np.max(np.abs(res_pe.uz - uz_exact_pe))), 1e-11)
        self.assertLess(float(np.max(np.abs(res_pe.sigma_xx))), 1e-3)
        self.assertLess(float(np.max(np.abs(res_pe.sigma_zz))), 1e-3)
        self.assertLess(float(np.max(np.abs(res_pe.sigma_yy - (-E * alpha * dT)))), 1e-2)

    def test_fully_constrained_thermal_stress_plane_stress_and_strain(self) -> None:
        """Verify fully clamped plate under uniform heating produces exact biaxial compression."""
        E, nu, alpha = 100e9, 0.30, 15e-6
        dT = 100.0
        fixed_bcs = {
            "left": {"type": "fixed"},
            "right": {"type": "fixed"},
            "top": {"type": "fixed"},
            "bottom": {"type": "fixed"},
        }

        for model in ("plane_stress", "plane_strain"):
            cfg = parse_config(
                _make_single_thermo_raw(
                    E=E, nu=nu, alpha=alpha, T_val=120.0, T_ref=20.0, model=model, mech_bcs=fixed_bcs
                )
            )
            res = solve_thermoelastic(cfg)
            _, _, beta = _effective_moduli(E, nu, alpha, model)  # type: ignore[arg-type]
            expected_sigma = -beta * dT

            self.assertLess(float(np.max(res.u_mag)), 1e-14)
            self.assertLess(float(np.max(np.abs(res.sigma_xx - expected_sigma))) / abs(expected_sigma), 1e-11)
            self.assertLess(float(np.max(np.abs(res.sigma_zz - expected_sigma))) / abs(expected_sigma), 1e-11)
            self.assertLess(float(np.max(np.abs(res.tau_xz))), 1e-5)

    def test_2d_manufactured_navier_cauchy_second_order_convergence(self) -> None:
        """Verify 2nd-order O(h^2) convergence of Navier-Cauchy FDM on 2D coupled displacement."""
        E, nu, alpha = 80e9, 0.3, 0.0
        Lx, Lz = 1.0, 0.8
        lam, mu, _ = _effective_moduli(E, nu, alpha, "plane_stress")
        fixed_bcs = {
            "left": {"type": "fixed"},
            "right": {"type": "fixed"},
            "top": {"type": "fixed"},
            "bottom": {"type": "fixed"},
        }

        errors: list[float] = []
        for n in (17, 33, 65):
            raw = _make_single_thermo_raw(
                E=E, nu=nu, alpha=alpha, Lx=Lx, Lz=Lz, T_val=20.0, T_ref=20.0, mech_bcs=fixed_bcs
            )
            raw["mesh"] = {"sensitivity": "custom", "nx": n, "nz": n}
            cfg = parse_config(raw)
            th = solve_steady_state_heat(cfg)

            X, Z = th.X, th.Z
            kx, kz = np.pi / Lx, np.pi / Lz
            sx, cx = np.sin(kx * X), np.cos(kx * X)
            sz, cz = np.sin(kz * Z), np.cos(kz * Z)

            ux_ex = 1e-3 * sx * sz
            uz_ex = 0.5e-3 * sx * sz

            ux_xx = -(kx ** 2) * ux_ex
            ux_zz = -(kz ** 2) * ux_ex
            ux_xz = 1e-3 * kx * kz * cx * cz
            uz_xx = -(kx ** 2) * uz_ex
            uz_zz = -(kz ** 2) * uz_ex
            uz_xz = 0.5e-3 * kx * kz * cx * cz

            # -nabla . sigma = f
            fx = -((lam + 2.0 * mu) * ux_xx + mu * ux_zz + (lam + mu) * uz_xz)
            fz = -(mu * uz_xx + (lam + 2.0 * mu) * uz_zz + (lam + mu) * ux_xz)

            res = solve_mechanical_deformation(cfg, th, body_force=(fx, fz))
            err = max(
                float(np.max(np.abs(res.ux - ux_ex))),
                float(np.max(np.abs(res.uz - uz_ex))),
            )
            errors.append(err)

        rate_1 = np.log2(errors[0] / errors[1])
        rate_2 = np.log2(errors[1] / errors[2])
        self.assertGreater(rate_1, 1.95)
        self.assertGreater(rate_2, 1.98)


class TestMultiMaterialThermoelasticity(unittest.TestCase):
    def test_2plate_free_expansion_matching_alpha_different_E(self) -> None:
        """2 plates with different E1 != E2 but matching alpha expand stress-free across interface."""
        alpha = 18e-6
        dT = 100.0
        raw = {
            "geometry": {"length_x": 1.0},
            "plates": [
                {
                    "name": "StiffLower",
                    "length_z": 0.25,
                    "material": {
                        "name": "Mat1",
                        "thermal_conductivity": 200.0,
                        "youngs_modulus": 200e9,
                        "poissons_ratio": 0.3,
                        "thermal_expansion": alpha,
                    },
                },
                {
                    "name": "SoftUpper",
                    "length_z": 0.35,
                    "material": {
                        "name": "Mat2",
                        "thermal_conductivity": 50.0,
                        "youngs_modulus": 70e9,
                        "poissons_ratio": 0.3,
                        "thermal_expansion": alpha,
                    },
                },
            ],
            "mesh": {"dx": 0.05, "dz": 0.02},
            "boundary_conditions": {
                "left": {"type": "dirichlet", "value": 120.0},
                "right": {"type": "dirichlet", "value": 120.0},
                "top": {"type": "dirichlet", "value": 120.0},
                "bottom": {"type": "dirichlet", "value": 120.0},
            },
            "mechanics": {
                "enabled": True,
                "model": "plane_stress",
                "reference_temperature": 20.0,
                "boundary_conditions": {
                    "left": {"type": "roller_x"},
                    "right": {"type": "free"},
                    "bottom": {"type": "roller_z"},
                    "top": {"type": "free"},
                },
            },
        }
        cfg = parse_config(raw)
        res = solve_thermoelastic(cfg)
        self.assertLess(float(np.max(np.abs(res.ux - alpha * dT * res.thermal.X))), 1e-11)
        self.assertLess(float(np.max(np.abs(res.uz - alpha * dT * res.thermal.Z))), 1e-11)
        self.assertLess(float(np.max(res.sigma_vm)), 1e-2)

    def test_config_L_bimetallic_cantilever_vs_timoshenko(self) -> None:
        """Verify Cu/Invar bimetallic cantilever bends upward in close agreement with Timoshenko."""
        cfg = load_config(CONFIG_L_PATH)
        res = solve_thermoelastic(cfg)
        self.assertLess(res.residual_rel, 1e-10)

        # Mid-plane tip deflection at x = Lx, z = 0.10 m must be strongly upward (> 0)
        j_mid = cfg.grid.nz // 2
        uz_tip = float(res.uz[j_mid, -1])
        self.assertGreater(uz_tip, 0.0)

        # Timoshenko curvature formula (Eq. 8)
        p1, p2 = cfg.resolved_plates
        H1, H2 = p1.length_z, p2.length_z
        E1 = p1.material.youngs_modulus or 0.0
        E2 = p2.material.youngs_modulus or 0.0
        a1 = p1.material.thermal_expansion or 0.0
        a2 = p2.material.thermal_expansion or 0.0
        dT = 100.0
        m = H1 / H2
        n = E1 / E2
        H_tot = H1 + H2
        kappa = (
            6.0 * (a1 - a2) * dT * ((1.0 + m) ** 2)
        ) / (H_tot * (3.0 * ((1.0 + m) ** 2) + (1.0 + m * n) * (m ** 2 + 1.0 / (m * n))))
        uz_timoshenko = 0.5 * kappa * (cfg.geometry.length_x ** 2)

        rel_diff = abs(uz_tip - uz_timoshenko) / uz_timoshenko
        self.assertLess(rel_diff, 0.18)

        # Refining mesh (dx=0.01, dz=0.005) converges strictly closer to Timoshenko
        from src import with_mesh_resolution

        cfg_fine = with_mesh_resolution(cfg, dx=0.01, dz=0.005)
        res_fine = solve_thermoelastic(cfg_fine)
        uz_tip_fine = float(res_fine.uz[cfg_fine.grid.nz // 2, -1])
        rel_diff_fine = abs(uz_tip_fine - uz_timoshenko) / uz_timoshenko
        self.assertLess(rel_diff_fine, rel_diff)
        self.assertLess(rel_diff_fine, 0.10)

    def test_config_K_and_M_solve_cleanly(self) -> None:
        for path in (CONFIG_K_PATH, CONFIG_M_PATH):
            cfg = load_config(path)
            res = solve_thermoelastic(cfg)
            self.assertLess(res.residual_rel, 1e-10)
            self.assertGreater(float(np.max(res.u_mag)), 0.0)
            self.assertGreater(float(np.max(res.sigma_vm)), 0.0)

    def test_config_K2_and_L2_bottom_heated_solve_cleanly(self) -> None:
        for path in (CONFIG_K2_PATH, CONFIG_L2_PATH):
            cfg = load_config(path)
            res = solve_thermoelastic(cfg)
            self.assertLess(res.thermal.residual_rel, 1e-10)
            self.assertLess(res.residual_rel, 1e-10)
            # Non-uniform 2D bottom-heated temperature field
            self.assertGreater(float(np.ptp(res.thermal.T)), 20.0)
            self.assertGreater(float(np.max(res.thermal.T[0, :])), float(np.max(res.thermal.T[-1, :])))
            self.assertGreater(float(np.max(res.u_mag)), 0.0)
            self.assertGreater(float(np.max(res.sigma_vm)), 0.0)
        # Case L2 bimetallic cantilever with bottom Copper heating must bend upward (+z) at free tip
        cfg_l2 = load_config(CONFIG_L2_PATH)
        res_l2 = solve_thermoelastic(cfg_l2)
        self.assertGreater(float(res_l2.uz[cfg_l2.grid.nz // 2, -1]), 0.0)


class TestThermoelasticPersistenceAndNotebook(unittest.TestCase):
    def test_save_thermoelastic_solution_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = with_save_results(load_config(CONFIG_K_PATH), False)
            cfg = parse_config(
                _make_single_thermo_raw(save_results=False, result_dir=tmpdir, run_name="no_save")
            )
            res = solve_thermoelastic(cfg)
            self.assertIsNone(save_thermoelastic_solution(res, cfg))
            self.assertEqual(list(Path(tmpdir).rglob("*")), [])

            cfg_on = with_save_results(cfg, True)
            out = save_thermoelastic_solution(res, cfg_on)
            self.assertIsNotNone(out)
            assert out is not None
            self.assertTrue(out["npz"].is_file())
            self.assertTrue(out["summary"].is_file())
            with np.load(out["npz"]) as data:
                np.testing.assert_allclose(data["ux"], res.ux)
                np.testing.assert_allclose(data["sigma_vm"], res.sigma_vm)
            summary = json.loads(out["summary"].read_text(encoding="utf-8"))
            self.assertEqual(summary["mechanics_model"], "plane_stress")

    def test_thermoelastic_notebook_valid_and_executes(self) -> None:
        nb = nbformat.read(THERMO_NOTEBOOK_PATH, as_version=4)
        nbformat.validate(nb)

        namespace: dict[str, object] = {}
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")
            for idx, cell in enumerate(nb.cells):
                if cell.cell_type == "code":
                    try:
                        exec(
                            compile(cell.source, f"{THERMO_NOTEBOOK_PATH.name}#cell-{idx}", "exec"),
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


if __name__ == "__main__":
    unittest.main()

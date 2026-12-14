"""2D steady-state linear thermoelasticity solver in the XZ plane (Navier-Cauchy FDM).

Given a steady-state temperature field $T(x, z)$ on $\\Omega = [0, L_x] \\times [0, L_z]$
and stress-free reference temperature $T_{\\text{ref}}$, the small-strain kinematics are:

$$\\varepsilon_{xx} = \\frac{\\partial u_x}{\\partial x}, \\qquad
  \\varepsilon_{zz} = \\frac{\\partial u_z}{\\partial z}, \\qquad
  \\gamma_{xz} = \\frac{\\partial u_x}{\\partial z} + \\frac{\\partial u_z}{\\partial x} \\tag{1}$$

where:
- $\\mathbf{u} = (u_x, u_z)$ is the 2D displacement vector field [m],
- $\\varepsilon_{xx}, \\varepsilon_{zz}$ are the normal strains [dimensionless],
- $\\gamma_{xz}$ is the engineering shear strain [dimensionless].

For isotropic plate $m$ with Young's modulus $E_m > 0$ [Pa], Poisson's ratio
$\\nu_m \\in (-1, 0.5)$ [dimensionless], and thermal expansion coefficient $\\alpha_m \\ge 0$ [1/K]:

$$\\mu_m = \\frac{E_m}{2(1 + \\nu_m)} \\tag{2.a}$$

$$\\lambda_m^* = \\frac{E_m \\nu_m}{1 - \\nu_m^2}, \\qquad
  \\beta_m^* = \\frac{E_m \\alpha_m}{1 - \\nu_m} \\qquad (\\text{plane stress}) \\tag{2.b}$$

$$\\lambda_m^* = \\frac{E_m \\nu_m}{(1 + \\nu_m)(1 - 2\\nu_m)}, \\qquad
  \\beta_m^* = \\frac{E_m \\alpha_m}{1 - 2\\nu_m} \\qquad (\\text{plane strain}) \\tag{2.c}$$

where $\\mu_m$ is the shear modulus [Pa], $\\lambda_m^*$ is the effective first Lam\\'e parameter [Pa],
and $\\beta_m^*$ is the effective thermal stress modulus [Pa/K]. With temperature rise
$\\Delta T(x, z) = T(x, z) - T_{\\text{ref}}$ [K], the Duhamel-Neumann stresses [Pa] are:

$$\\sigma_{xx} = (\\lambda_m^* + 2\\mu_m)\\frac{\\partial u_x}{\\partial x} + \\lambda_m^*\\frac{\\partial u_z}{\\partial z} - \\beta_m^* \\Delta T \\tag{3.a}$$

$$\\sigma_{zz} = \\lambda_m^*\\frac{\\partial u_x}{\\partial x} + (\\lambda_m^* + 2\\mu_m)\\frac{\\partial u_z}{\\partial z} - \\beta_m^* \\Delta T \\tag{3.b}$$

$$\\tau_{xz} = \\mu_m \\left(\\frac{\\partial u_x}{\\partial z} + \\frac{\\partial u_z}{\\partial x}\\right) \\tag{3.c}$$

and the von Mises equivalent stress $\\sigma_{\\text{vM}}$ [Pa] is:

$$\\sigma_{\\text{vM}} = \\sqrt{\\frac{1}{2}\\Big[(\\sigma_{xx} - \\sigma_{zz})^2 + (\\sigma_{zz} - \\sigma_{yy})^2 + (\\sigma_{yy} - \\sigma_{xx})^2\\Big] + 3\\tau_{xz}^2} \\tag{4}$$

where $\\sigma_{yy} = 0$ in plane stress and $\\sigma_{yy} = \\nu_m(\\sigma_{xx} + \\sigma_{zz}) - E_m \\alpha_m \\Delta T$
in plane strain. Inside each homogeneous plate $m$, static equilibrium yields the coupled
Navier-Cauchy PDEs:

$$(\\lambda_m^* + 2\\mu_m)\\frac{\\partial^2 u_x}{\\partial x^2} + \\mu_m \\frac{\\partial^2 u_x}{\\partial z^2} + (\\lambda_m^* + \\mu_m)\\frac{\\partial^2 u_z}{\\partial x \\partial z} = \\beta_m^* \\frac{\\partial T}{\\partial x} \\tag{5.a}$$

$$\\mu_m \\frac{\\partial^2 u_z}{\\partial x^2} + (\\lambda_m^* + 2\\mu_m)\\frac{\\partial^2 u_z}{\\partial z^2} + (\\lambda_m^* + \\mu_m)\\frac{\\partial^2 u_x}{\\partial x \\partial z} = \\beta_m^* \\frac{\\partial T}{\\partial z} \\tag{5.b}$$

Across internal horizontal material interfaces $z = z_{\\text{int}, m}$, shared nodal displacements
enforce $\\mathbf{u}^- = \\mathbf{u}^+$, while 2nd-order 3-point one-sided differences enforce
shear and normal traction continuity ($\\tau_{xz}^- = \\tau_{xz}^+$ and $\\sigma_{zz}^- = \\sigma_{zz}^+$):

$$\\mu_- \\left(\\left.\\frac{\\partial u_x}{\\partial z}\\right|_- + \\frac{\\partial u_z}{\\partial x}\\right) = \\mu_+ \\left(\\left.\\frac{\\partial u_x}{\\partial z}\\right|_+ + \\frac{\\partial u_z}{\\partial x}\\right) \\tag{6.a}$$

$$\\lambda_-^*\\frac{\\partial u_x}{\\partial x} + (\\lambda_-^* + 2\\mu_-)\\left.\\frac{\\partial u_z}{\\partial z}\\right|_- - \\beta_-^* \\Delta T = \\lambda_+^*\\frac{\\partial u_x}{\\partial x} + (\\lambda_+^* + 2\\mu_+)\\left.\\frac{\\partial u_z}{\\partial z}\\right|_+ - \\beta_+^* \\Delta T \\tag{6.b}$$
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import norm as sparse_norm
from scipy.sparse.linalg import spsolve

from .config_loader import (
    MechanicalBoundaryCondition,
    MechanicalModel,
    SimulationConfig,
    _allocate_custom_layer_intervals,
)
from .heat_solver import SimulationResult, solve_steady_state_heat


@dataclass(frozen=True)
class ThermoelasticResult:
    """Coupled 2D steady-state thermal, displacement, strain, and stress fields (XZ plane)."""

    thermal: SimulationResult
    model: MechanicalModel
    reference_temperature: float
    ux: np.ndarray  # Horizontal displacement field, shape (nz, nx) [m]
    uz: np.ndarray  # Vertical displacement field, shape (nz, nx) [m]
    u_mag: np.ndarray  # Displacement magnitude |u|, shape (nz, nx) [m]
    eps_xx: np.ndarray  # Horizontal normal strain, shape (nz, nx) [dimensionless]
    eps_zz: np.ndarray  # Vertical normal strain, shape (nz, nx) [dimensionless]
    gamma_xz: np.ndarray  # Engineering shear strain, shape (nz, nx) [dimensionless]
    sigma_xx: np.ndarray  # Horizontal normal stress, shape (nz, nx) [Pa]
    sigma_zz: np.ndarray  # Vertical normal stress, shape (nz, nx) [Pa]
    tau_xz: np.ndarray  # In-plane shear stress, shape (nz, nx) [Pa]
    sigma_yy: np.ndarray  # Out-of-plane normal stress, shape (nz, nx) [Pa]
    sigma_vm: np.ndarray  # von Mises equivalent stress, shape (nz, nx) [Pa]
    residual_max: float  # Infinity norm ||A*u - b||_inf of the mechanical linear system
    residual_rel: float  # Relative residual ||A*u - b||_inf / (||A||_inf * ||u||_inf + ||b||_inf)


def _effective_moduli(
    E: float,
    nu: float,
    alpha: float,
    model: MechanicalModel,
) -> tuple[float, float, float]:
    """Return effective (lambda*, mu, beta*) for plane_stress or plane_strain."""
    mu = E / (2.0 * (1.0 + nu))
    if model == "plane_stress":
        lam = E * nu / (1.0 - nu ** 2)
        beta = E * alpha / (1.0 - nu)
    elif model == "plane_strain":
        lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        beta = E * alpha / (1.0 - 2.0 * nu)
    else:  # pragma: no cover
        raise ValueError(f"Unsupported mechanical model: {model!r}")
    return lam, mu, beta


def _dof_idx(j: int, i: int, nx: int, comp: int) -> int:
    """Global sparse matrix DOF index (`comp=0` -> ux, `comp=1` -> uz)."""
    return 2 * (j * nx + i) + comp


def _add_dx(
    A: lil_matrix,
    row: int,
    j: int,
    i: int,
    comp: int,
    nx: int,
    dx: float,
    coeff: float,
) -> None:
    """Add `coeff * d(u_comp)/dx` at node (i, j) using 2nd-order FDM."""
    if coeff == 0.0:
        return
    inv2dx = coeff / (2.0 * dx)
    if i == 0:
        A[row, _dof_idx(j, 0, nx, comp)] += -3.0 * inv2dx
        A[row, _dof_idx(j, 1, nx, comp)] += 4.0 * inv2dx
        A[row, _dof_idx(j, 2, nx, comp)] += -1.0 * inv2dx
    elif i == nx - 1:
        A[row, _dof_idx(j, nx - 1, nx, comp)] += 3.0 * inv2dx
        A[row, _dof_idx(j, nx - 2, nx, comp)] += -4.0 * inv2dx
        A[row, _dof_idx(j, nx - 3, nx, comp)] += 1.0 * inv2dx
    else:
        A[row, _dof_idx(j, i + 1, nx, comp)] += 1.0 * inv2dx
        A[row, _dof_idx(j, i - 1, nx, comp)] += -1.0 * inv2dx


def _add_dz_layer(
    A: lil_matrix,
    row: int,
    j: int,
    i: int,
    comp: int,
    nx: int,
    j_start: int,
    j_end: int,
    dz_m: float,
    coeff: float,
) -> None:
    """Add `coeff * d(u_comp)/dz` within plate rows [j_start, j_end] using 2nd-order FDM."""
    if coeff == 0.0:
        return
    inv2dz = coeff / (2.0 * dz_m)
    if j == j_start:
        A[row, _dof_idx(j_start, i, nx, comp)] += -3.0 * inv2dz
        A[row, _dof_idx(j_start + 1, i, nx, comp)] += 4.0 * inv2dz
        A[row, _dof_idx(j_start + 2, i, nx, comp)] += -1.0 * inv2dz
    elif j == j_end:
        A[row, _dof_idx(j_end, i, nx, comp)] += 3.0 * inv2dz
        A[row, _dof_idx(j_end - 1, i, nx, comp)] += -4.0 * inv2dz
        A[row, _dof_idx(j_end - 2, i, nx, comp)] += 1.0 * inv2dz
    else:
        A[row, _dof_idx(j + 1, i, nx, comp)] += 1.0 * inv2dz
        A[row, _dof_idx(j - 1, i, nx, comp)] += -1.0 * inv2dz


def _compute_layerwise_temperature_gradients(
    T: np.ndarray,
    dx: float,
    layer_row_ranges: list[tuple[int, int]],
    dz_layers: tuple[float, ...],
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Compute 2nd-order temperature gradients dT/dx and per-layer dT/dz."""
    _, dT_dx = np.gradient(T, 1.0, dx, edge_order=2)
    dT_dz_layers: list[np.ndarray] = []
    for (j_start, j_end), dz_m in zip(layer_row_ranges, dz_layers):
        dT_dz_m, _ = np.gradient(T[j_start : j_end + 1, :], dz_m, dx, edge_order=2)
        dT_dz_layers.append(dT_dz_m)
    return dT_dx, dT_dz_layers


def solve_mechanical_deformation(
    config: SimulationConfig,
    thermal_result: SimulationResult,
    body_force: tuple[np.ndarray, np.ndarray] | None = None,
) -> ThermoelasticResult:
    """Solve 2D steady-state linear thermoelasticity via 2nd-order Navier-Cauchy FDM.

    Parameters
    ----------
    config:
        Validated `SimulationConfig` with `mechanics` enabled and mechanical properties
        (`youngs_modulus`, `poissons_ratio`, `thermal_expansion`) defined on all plates.
    thermal_result:
        Previously computed `SimulationResult` providing $T(x, z)$ on the XZ grid.
    body_force:
        Optional tuple `(fx, fz)` of 2D volumetric body-force arrays [N/m^3] of shape
        `(nz, nx)`, useful for gravity or manufactured-solution verification.
    """
    if not config.has_mechanics or config.mechanics is None:
        raise ValueError("Mechanical solver requires `mechanics` to be enabled in SimulationConfig.")

    mech = config.mechanics
    model = mech.model
    T_ref = mech.reference_temperature
    mbc = mech.boundary_conditions
    plates = config.resolved_plates

    x = thermal_result.x
    z = thermal_result.z
    nx = len(x)
    nz = len(z)
    dx = thermal_result.dx
    T = thermal_result.T
    delta_T = T - T_ref

    if body_force is not None:
        fx_arr = np.asarray(body_force[0], dtype=np.float64)
        fz_arr = np.asarray(body_force[1], dtype=np.float64)
        if fx_arr.shape != (nz, nx) or fz_arr.shape != (nz, nx):
            raise ValueError(
                f"body_force arrays must have shape {(nz, nx)}, got {fx_arr.shape} and {fz_arr.shape}."
            )
    else:
        fx_arr = np.zeros((nz, nx), dtype=np.float64)
        fz_arr = np.zeros((nz, nx), dtype=np.float64)

    # Reconstruct per-plate row ranges and spacings matching thermal_result
    if (
        len(config.grid.layer_intervals_z) == len(plates)
        and sum(config.grid.layer_intervals_z) + 1 == nz
    ):
        layer_intervals = config.grid.layer_intervals_z
    else:
        layer_intervals = _allocate_custom_layer_intervals(nz - 1, [p.length_z for p in plates])

    layer_row_ranges: list[tuple[int, int]] = []
    dz_layers: list[float] = []
    layer_moduli: list[tuple[float, float, float, float, float, float]] = []
    layer_left_bcs: list[MechanicalBoundaryCondition] = []
    layer_right_bcs: list[MechanicalBoundaryCondition] = []

    j_cursor = 0
    for plate, n_int_z in zip(plates, layer_intervals):
        j_start = j_cursor
        j_end = j_cursor + n_int_z
        layer_row_ranges.append((j_start, j_end))
        dz_layers.append(plate.length_z / n_int_z)

        assert (
            plate.material.youngs_modulus is not None
            and plate.material.poissons_ratio is not None
            and plate.material.thermal_expansion is not None
        )
        E_m = plate.material.youngs_modulus
        nu_m = plate.material.poissons_ratio
        alpha_m = plate.material.thermal_expansion
        lam_m, mu_m, beta_m = _effective_moduli(E_m, nu_m, alpha_m, model)
        layer_moduli.append((E_m, nu_m, alpha_m, lam_m, mu_m, beta_m))

        layer_left_bcs.append(plate.left_mech_bc if plate.left_mech_bc is not None else mbc.left)
        layer_right_bcs.append(
            plate.right_mech_bc if plate.right_mech_bc is not None else mbc.right
        )
        j_cursor = j_end

    # Map row indices -> owning layer(s)
    interface_rows: dict[int, int] = {}  # j -> upper layer index m (shares m-1 and m)
    interior_layer_of_row: list[int] = [0] * nz
    for m, (j_start, j_end) in enumerate(layer_row_ranges):
        for j in range(j_start, j_end + 1):
            interior_layer_of_row[j] = m
        if m > 0:
            interface_rows[j_start] = m

    # Map point constraints onto nearest grid vertex
    pt_ux: dict[tuple[int, int], list[float]] = {}
    pt_uz: dict[tuple[int, int], list[float]] = {}
    for pt in mech.point_constraints:
        i_pin = int(np.argmin(np.abs(x - pt.x)))
        j_pin = int(np.argmin(np.abs(z - pt.z)))
        if pt.ux is not None:
            pt_ux.setdefault((j_pin, i_pin), []).append(pt.ux)
        if pt.uz is not None:
            pt_uz.setdefault((j_pin, i_pin), []).append(pt.uz)

    dT_dx, dT_dz_layers = _compute_layerwise_temperature_gradients(
        T, dx, layer_row_ranges, tuple(dz_layers)
    )

    n_dofs = 2 * nx * nz
    A = lil_matrix((n_dofs, n_dofs), dtype=np.float64)
    b = np.zeros(n_dofs, dtype=np.float64)

    for j in range(nz):
        on_bottom = j == 0
        on_top = j == nz - 1
        is_interface = j in interface_rows

        for i in range(nx):
            on_left = i == 0
            on_right = i == nx - 1

            row_x = _dof_idx(j, i, nx, 0)
            row_z = _dof_idx(j, i, nx, 1)

            # 1. Collect Dirichlet constraints independently for ux and uz
            dir_ux: list[float] = list(pt_ux.get((j, i), ()))
            dir_uz: list[float] = list(pt_uz.get((j, i), ()))

            if on_left:
                if is_interface:
                    m_hi = interface_rows[j]
                    for b_side in (layer_left_bcs[m_hi - 1], layer_left_bcs[m_hi]):
                        if b_side.ux is not None:
                            dir_ux.append(b_side.ux)
                        if b_side.uz is not None:
                            dir_uz.append(b_side.uz)
                else:
                    b_side = layer_left_bcs[interior_layer_of_row[j]]
                    if b_side.ux is not None:
                        dir_ux.append(b_side.ux)
                    if b_side.uz is not None:
                        dir_uz.append(b_side.uz)

            if on_right:
                if is_interface:
                    m_hi = interface_rows[j]
                    for b_side in (layer_right_bcs[m_hi - 1], layer_right_bcs[m_hi]):
                        if b_side.ux is not None:
                            dir_ux.append(b_side.ux)
                        if b_side.uz is not None:
                            dir_uz.append(b_side.uz)
                else:
                    b_side = layer_right_bcs[interior_layer_of_row[j]]
                    if b_side.ux is not None:
                        dir_ux.append(b_side.ux)
                    if b_side.uz is not None:
                        dir_uz.append(b_side.uz)

            if on_bottom:
                if mbc.bottom.ux is not None:
                    dir_ux.append(mbc.bottom.ux)
                if mbc.bottom.uz is not None:
                    dir_uz.append(mbc.bottom.uz)

            if on_top:
                if mbc.top.ux is not None:
                    dir_ux.append(mbc.top.ux)
                if mbc.top.uz is not None:
                    dir_uz.append(mbc.top.uz)

            if dir_ux:
                A[row_x, row_x] = 1.0
                b[row_x] = float(np.mean(dir_ux))
            if dir_uz:
                A[row_z, row_z] = 1.0
                b[row_z] = float(np.mean(dir_uz))

            if dir_ux and dir_uz:
                continue

            # 2. Interior node inside a homogeneous plate (Eqs. 5.a - 5.b)
            if not (on_left or on_right or on_bottom or on_top or is_interface):
                m = interior_layer_of_row[j]
                _, _, _, lam, mu, beta = layer_moduli[m]
                dz_m = dz_layers[m]
                inv_dx2 = 1.0 / (dx * dx)
                inv_dz2 = 1.0 / (dz_m * dz_m)
                inv_4dxdz = 1.0 / (4.0 * dx * dz_m)
                c_cross = -(lam + mu) * inv_4dxdz
                dT_dz_m = dT_dz_layers[m][j - layer_row_ranges[m][0], i]

                if not dir_ux:
                    c_xx = lam + 2.0 * mu
                    A[row_x, row_x] = 2.0 * c_xx * inv_dx2 + 2.0 * mu * inv_dz2
                    A[row_x, _dof_idx(j, i - 1, nx, 0)] = -c_xx * inv_dx2
                    A[row_x, _dof_idx(j, i + 1, nx, 0)] = -c_xx * inv_dx2
                    A[row_x, _dof_idx(j - 1, i, nx, 0)] = -mu * inv_dz2
                    A[row_x, _dof_idx(j + 1, i, nx, 0)] = -mu * inv_dz2

                    A[row_x, _dof_idx(j + 1, i + 1, nx, 1)] = c_cross
                    A[row_x, _dof_idx(j - 1, i - 1, nx, 1)] = c_cross
                    A[row_x, _dof_idx(j - 1, i + 1, nx, 1)] = -c_cross
                    A[row_x, _dof_idx(j + 1, i - 1, nx, 1)] = -c_cross
                    b[row_x] = -beta * float(dT_dx[j, i]) + float(fx_arr[j, i])

                if not dir_uz:
                    c_zz = lam + 2.0 * mu
                    A[row_z, row_z] = 2.0 * mu * inv_dx2 + 2.0 * c_zz * inv_dz2
                    A[row_z, _dof_idx(j, i - 1, nx, 1)] = -mu * inv_dx2
                    A[row_z, _dof_idx(j, i + 1, nx, 1)] = -mu * inv_dx2
                    A[row_z, _dof_idx(j - 1, i, nx, 1)] = -c_zz * inv_dz2
                    A[row_z, _dof_idx(j + 1, i, nx, 1)] = -c_zz * inv_dz2

                    A[row_z, _dof_idx(j + 1, i + 1, nx, 0)] = c_cross
                    A[row_z, _dof_idx(j - 1, i - 1, nx, 0)] = c_cross
                    A[row_z, _dof_idx(j - 1, i + 1, nx, 0)] = -c_cross
                    A[row_z, _dof_idx(j + 1, i - 1, nx, 0)] = -c_cross
                    b[row_z] = -beta * float(dT_dz_m) + float(fz_arr[j, i])
                continue

            # 3. Interior horizontal interface node (Eqs. 6.a - 6.b)
            if is_interface and not (on_left or on_right):
                m_hi = interface_rows[j]
                m_lo = m_hi - 1
                j_lo_s, j_lo_e = layer_row_ranges[m_lo]
                j_hi_s, j_hi_e = layer_row_ranges[m_hi]
                _, _, _, lam_lo, mu_lo, beta_lo = layer_moduli[m_lo]
                _, _, _, lam_hi, mu_hi, beta_hi = layer_moduli[m_hi]
                dz_lo = dz_layers[m_lo]
                dz_hi = dz_layers[m_hi]

                # tau_xz^- - tau_xz^+ = 0
                if not dir_ux:
                    _add_dz_layer(A, row_x, j, i, 0, nx, j_lo_s, j_lo_e, dz_lo, mu_lo)
                    _add_dx(A, row_x, j, i, 1, nx, dx, mu_lo)
                    _add_dz_layer(A, row_x, j, i, 0, nx, j_hi_s, j_hi_e, dz_hi, -mu_hi)
                    _add_dx(A, row_x, j, i, 1, nx, dx, -mu_hi)
                    b[row_x] = 0.0

                # sigma_zz^- - sigma_zz^+ = 0
                if not dir_uz:
                    _add_dx(A, row_z, j, i, 0, nx, dx, lam_lo)
                    _add_dz_layer(
                        A, row_z, j, i, 1, nx, j_lo_s, j_lo_e, dz_lo, lam_lo + 2.0 * mu_lo
                    )
                    _add_dx(A, row_z, j, i, 0, nx, dx, -lam_hi)
                    _add_dz_layer(
                        A, row_z, j, i, 1, nx, j_hi_s, j_hi_e, dz_hi, -(lam_hi + 2.0 * mu_hi)
                    )
                    b[row_z] = (beta_lo - beta_hi) * float(delta_T[j, i])
                continue

            # 4. Corner nodes (left/right meets bottom/top)
            if (on_left or on_right) and (on_bottom or on_top):
                m = 0 if on_bottom else len(plates) - 1
                j_s, j_e = layer_row_ranges[m]
                dz_m = dz_layers[m]
                _, _, _, lam, mu, beta = layer_moduli[m]

                sign_x = -1.0 if on_left else 1.0
                sign_z = -1.0 if on_bottom else 1.0
                b_side = layer_left_bcs[m] if on_left else layer_right_bcs[m]
                b_cap = mbc.bottom if on_bottom else mbc.top

                # row_x: sign_x * sigma_xx = tx_side
                if not dir_ux:
                    _add_dx(A, row_x, j, i, 0, nx, dx, sign_x * (lam + 2.0 * mu))
                    _add_dz_layer(A, row_x, j, i, 1, nx, j_s, j_e, dz_m, sign_x * lam)
                    b[row_x] = sign_x * beta * float(delta_T[j, i]) + b_side.tx

                # row_z: sign_z * sigma_zz = tz_cap
                if not dir_uz:
                    _add_dx(A, row_z, j, i, 0, nx, dx, sign_z * lam)
                    _add_dz_layer(
                        A, row_z, j, i, 1, nx, j_s, j_e, dz_m, sign_z * (lam + 2.0 * mu)
                    )
                    b[row_z] = sign_z * beta * float(delta_T[j, i]) + b_cap.tz
                continue

            # 5. Non-corner Left / Right edges (including interface side nodes)
            if on_left or on_right:
                sign_x = -1.0 if on_left else 1.0
                side_bcs = layer_left_bcs if on_left else layer_right_bcs

                if is_interface:
                    m_hi = interface_rows[j]
                    m_lo = m_hi - 1
                    dz_lo, dz_hi = dz_layers[m_lo], dz_layers[m_hi]
                    w_lo = dz_lo / (dz_lo + dz_hi)
                    w_hi = dz_hi / (dz_lo + dz_hi)
                    layers_here = [(m_lo, w_lo), (m_hi, w_hi)]
                else:
                    layers_here = [(interior_layer_of_row[j], 1.0)]

                if not dir_ux:
                    rhs_x = 0.0
                    for m_idx, w in layers_here:
                        j_s, j_e = layer_row_ranges[m_idx]
                        dz_m = dz_layers[m_idx]
                        _, _, _, lam, mu, beta = layer_moduli[m_idx]
                        _add_dx(A, row_x, j, i, 0, nx, dx, w * sign_x * (lam + 2.0 * mu))
                        _add_dz_layer(A, row_x, j, i, 1, nx, j_s, j_e, dz_m, w * sign_x * lam)
                        rhs_x += w * (sign_x * beta * float(delta_T[j, i]) + side_bcs[m_idx].tx)
                    b[row_x] = rhs_x

                if not dir_uz:
                    rhs_z = 0.0
                    for m_idx, w in layers_here:
                        j_s, j_e = layer_row_ranges[m_idx]
                        dz_m = dz_layers[m_idx]
                        _, _, _, _, mu, _ = layer_moduli[m_idx]
                        _add_dz_layer(A, row_z, j, i, 0, nx, j_s, j_e, dz_m, w * sign_x * mu)
                        _add_dx(A, row_z, j, i, 1, nx, dx, w * sign_x * mu)
                        rhs_z += w * side_bcs[m_idx].tz
                    b[row_z] = rhs_z
                continue

            # 6. Non-corner Bottom / Top edges
            m = 0 if on_bottom else len(plates) - 1
            j_s, j_e = layer_row_ranges[m]
            dz_m = dz_layers[m]
            _, _, _, lam, mu, beta = layer_moduli[m]
            sign_z = -1.0 if on_bottom else 1.0
            b_cap = mbc.bottom if on_bottom else mbc.top

            if not dir_ux:
                _add_dz_layer(A, row_x, j, i, 0, nx, j_s, j_e, dz_m, sign_z * mu)
                _add_dx(A, row_x, j, i, 1, nx, dx, sign_z * mu)
                b[row_x] = b_cap.tx

            if not dir_uz:
                _add_dx(A, row_z, j, i, 0, nx, dx, sign_z * lam)
                _add_dz_layer(A, row_z, j, i, 1, nx, j_s, j_e, dz_m, sign_z * (lam + 2.0 * mu))
                b[row_z] = sign_z * beta * float(delta_T[j, i]) + b_cap.tz

    A_csr = A.tocsr()
    u_vec = spsolve(A_csr, b)
    residual_max = float(np.max(np.abs(A_csr @ u_vec - b)))
    a_inf = float(sparse_norm(A_csr, np.inf))
    u_inf = float(np.max(np.abs(u_vec)))
    b_inf = float(np.max(np.abs(b)))
    residual_rel = float(residual_max / max(a_inf * u_inf + b_inf, 1.0))

    ux = u_vec[0::2].reshape((nz, nx))
    uz = u_vec[1::2].reshape((nz, nx))
    u_mag = np.hypot(ux, uz)

    # Layer-wise 2nd-order strain & Duhamel-Neumann stress recovery (Eqs. 3.a - 4)
    eps_xx = np.zeros((nz, nx), dtype=np.float64)
    eps_zz = np.zeros((nz, nx), dtype=np.float64)
    gamma_xz = np.zeros((nz, nx), dtype=np.float64)
    sigma_xx = np.zeros((nz, nx), dtype=np.float64)
    sigma_zz = np.zeros((nz, nx), dtype=np.float64)
    tau_xz = np.zeros((nz, nx), dtype=np.float64)
    sigma_yy = np.zeros((nz, nx), dtype=np.float64)
    sigma_vm = np.zeros((nz, nx), dtype=np.float64)

    prev_top_stress: dict[str, np.ndarray] | None = None
    prev_dz: float = 0.0

    for m, ((j_start, j_end), dz_m, (E_m, nu_m, alpha_m, lam_m, mu_m, beta_m)) in enumerate(
        zip(layer_row_ranges, dz_layers, layer_moduli)
    ):
        ux_m = ux[j_start : j_end + 1, :]
        uz_m = uz[j_start : j_end + 1, :]
        dT_m = delta_T[j_start : j_end + 1, :]

        dux_dz_m, dux_dx_m = np.gradient(ux_m, dz_m, dx, edge_order=2)
        duz_dz_m, duz_dx_m = np.gradient(uz_m, dz_m, dx, edge_order=2)

        exx_m = dux_dx_m
        ezz_m = duz_dz_m
        gxz_m = dux_dz_m + duz_dx_m

        sxx_m = (lam_m + 2.0 * mu_m) * exx_m + lam_m * ezz_m - beta_m * dT_m
        szz_m = lam_m * exx_m + (lam_m + 2.0 * mu_m) * ezz_m - beta_m * dT_m
        txz_m = mu_m * gxz_m
        if model == "plane_strain":
            syy_m = nu_m * (sxx_m + szz_m) - E_m * alpha_m * dT_m
        else:
            syy_m = np.zeros_like(sxx_m)

        svm_m = np.sqrt(
            0.5 * ((sxx_m - szz_m) ** 2 + (szz_m - syy_m) ** 2 + (syy_m - sxx_m) ** 2)
            + 3.0 * txz_m ** 2
        )

        row_lo = j_start if m == 0 else j_start + 1
        off = row_lo - j_start
        eps_xx[row_lo : j_end + 1, :] = exx_m[off:, :]
        eps_zz[row_lo : j_end + 1, :] = ezz_m[off:, :]
        gamma_xz[row_lo : j_end + 1, :] = gxz_m[off:, :]
        sigma_xx[row_lo : j_end + 1, :] = sxx_m[off:, :]
        sigma_zz[row_lo : j_end + 1, :] = szz_m[off:, :]
        tau_xz[row_lo : j_end + 1, :] = txz_m[off:, :]
        sigma_yy[row_lo : j_end + 1, :] = syy_m[off:, :]
        sigma_vm[row_lo : j_end + 1, :] = svm_m[off:, :]

        # At shared horizontal interface j_start (m > 0): average continuous normal/shear
        # traction (sigma_zz, tau_xz) and thickness-weight discontinuous in-plane components
        if m > 0 and prev_top_stress is not None:
            w_prev = prev_dz / (prev_dz + dz_m)
            w_cur = dz_m / (prev_dz + dz_m)

            eps_xx[j_start, :] = w_prev * prev_top_stress["exx"] + w_cur * exx_m[0, :]
            eps_zz[j_start, :] = w_prev * prev_top_stress["ezz"] + w_cur * ezz_m[0, :]
            gamma_xz[j_start, :] = w_prev * prev_top_stress["gxz"] + w_cur * gxz_m[0, :]

            sigma_zz[j_start, :] = 0.5 * (prev_top_stress["szz"] + szz_m[0, :])
            tau_xz[j_start, :] = 0.5 * (prev_top_stress["txz"] + txz_m[0, :])
            sigma_xx[j_start, :] = w_prev * prev_top_stress["sxx"] + w_cur * sxx_m[0, :]
            sigma_yy[j_start, :] = w_prev * prev_top_stress["syy"] + w_cur * syy_m[0, :]
            sigma_vm[j_start, :] = w_prev * prev_top_stress["svm"] + w_cur * svm_m[0, :]

        prev_top_stress = {
            "exx": exx_m[-1, :].copy(),
            "ezz": ezz_m[-1, :].copy(),
            "gxz": gxz_m[-1, :].copy(),
            "sxx": sxx_m[-1, :].copy(),
            "szz": szz_m[-1, :].copy(),
            "txz": txz_m[-1, :].copy(),
            "syy": syy_m[-1, :].copy(),
            "svm": svm_m[-1, :].copy(),
        }
        prev_dz = dz_m

    return ThermoelasticResult(
        thermal=thermal_result,
        model=model,
        reference_temperature=T_ref,
        ux=ux,
        uz=uz,
        u_mag=u_mag,
        eps_xx=eps_xx,
        eps_zz=eps_zz,
        gamma_xz=gamma_xz,
        sigma_xx=sigma_xx,
        sigma_zz=sigma_zz,
        tau_xz=tau_xz,
        sigma_yy=sigma_yy,
        sigma_vm=sigma_vm,
        residual_max=residual_max,
        residual_rel=residual_rel,
    )


def solve_thermoelastic(
    config: SimulationConfig,
    custom_q: np.ndarray | None = None,
) -> ThermoelasticResult:
    """Solve sequentially coupled 2D steady-state heat conduction + mechanical deformation."""
    thermal_result = solve_steady_state_heat(config, custom_q=custom_q)
    return solve_mechanical_deformation(config, thermal_result)


def _get_result_field(result: ThermoelasticResult, field_name: str) -> np.ndarray:
    field_map: dict[str, np.ndarray] = {
        "T": result.thermal.T,
        "qx": result.thermal.qx,
        "qz": result.thermal.qz,
        "q_mag": result.thermal.q_mag,
        "ux": result.ux,
        "uz": result.uz,
        "u_mag": result.u_mag,
        "eps_xx": result.eps_xx,
        "eps_zz": result.eps_zz,
        "gamma_xz": result.gamma_xz,
        "sigma_xx": result.sigma_xx,
        "sigma_zz": result.sigma_zz,
        "tau_xz": result.tau_xz,
        "sigma_yy": result.sigma_yy,
        "sigma_vm": result.sigma_vm,
    }
    if field_name not in field_map:
        raise ValueError(
            f"Unknown field {field_name!r}; expected one of {sorted(field_map)}."
        )
    return field_map[field_name]


def extract_field_horizontal_slice(
    result: ThermoelasticResult, field_name: str, z_loc: float
) -> np.ndarray:
    """Extract 1D horizontal profile `field(x, z_loc)` along `result.thermal.x`."""
    arr = _get_result_field(result, field_name)
    z_arr = result.thermal.z
    z_min, z_max = float(z_arr[0]), float(z_arr[-1])
    if z_loc < z_min - 1e-12 or z_loc > z_max + 1e-12:
        raise ValueError(f"z_loc={z_loc} lies outside domain [{z_min}, {z_max}].")
    z_clamped = float(np.clip(z_loc, z_min, z_max))

    idx = int(np.searchsorted(z_arr, z_clamped, side="left"))
    if idx < len(z_arr) and abs(float(z_arr[idx]) - z_clamped) <= 1e-12:
        return arr[idx, :].copy()
    if idx > 0 and abs(float(z_arr[idx - 1]) - z_clamped) <= 1e-12:
        return arr[idx - 1, :].copy()

    j0 = max(0, idx - 1)
    j1 = min(len(z_arr) - 1, idx)
    alpha = (z_clamped - float(z_arr[j0])) / float(z_arr[j1] - z_arr[j0])
    return ((1.0 - alpha) * arr[j0, :] + alpha * arr[j1, :]).copy()


def extract_field_vertical_slice(
    result: ThermoelasticResult, field_name: str, x_loc: float
) -> np.ndarray:
    """Extract 1D vertical profile `field(x_loc, z)` along `result.thermal.z`."""
    arr = _get_result_field(result, field_name)
    x_arr = result.thermal.x
    x_min, x_max = float(x_arr[0]), float(x_arr[-1])
    if x_loc < x_min - 1e-12 or x_loc > x_max + 1e-12:
        raise ValueError(f"x_loc={x_loc} lies outside domain [{x_min}, {x_max}].")
    x_clamped = float(np.clip(x_loc, x_min, x_max))

    idx = int(np.searchsorted(x_arr, x_clamped, side="left"))
    if idx < len(x_arr) and abs(float(x_arr[idx]) - x_clamped) <= 1e-12:
        return arr[:, idx].copy()
    if idx > 0 and abs(float(x_arr[idx - 1]) - x_clamped) <= 1e-12:
        return arr[:, idx - 1].copy()

    i0 = max(0, idx - 1)
    i1 = min(len(x_arr) - 1, idx)
    alpha = (x_clamped - float(x_arr[i0])) / float(x_arr[i1] - x_arr[i0])
    return ((1.0 - alpha) * arr[:, i0] + alpha * arr[:, i1]).copy()

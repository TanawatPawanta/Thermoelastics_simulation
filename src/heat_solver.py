"""2D steady-state heat conduction solver in the XZ plane using conservative FVM.

Governing steady-state heat conduction PDE on $\\Omega = [0, L_x] \\times [0, L_z]$ for
homogeneous or vertically stacked multi-material plates:

$$-\\nabla \\cdot \\big(k(x, z)\\,\\nabla T\\big) = -\\frac{\\partial}{\\partial x}\\!\\left(k \\frac{\\partial T}{\\partial x}\\right) - \\frac{\\partial}{\\partial z}\\!\\left(k \\frac{\\partial T}{\\partial z}\\right) = Q(x, z) \\tag{1}$$

where:
- $T = T(x, z)$ is the steady-state temperature field [degC or K],
- $k = k(x, z) > 0$ is the piecewise-constant isotropic thermal conductivity [W/(m*K)],
- $x, z$ are the horizontal and vertical spatial coordinates along plate width $L_x$ and total height $L_z$ [m],
- $Q(x, z)$ is the internal volumetric heat generation rate [W/m^3].

Fourier's law gives the conductive heat flux vector:

$$\\mathbf{q} = -k \\nabla T = (q_x, q_z) = \\left( -k \\frac{\\partial T}{\\partial x}, -k \\frac{\\partial T}{\\partial z} \\right) \\tag{2}$$

where $\\mathbf{q} = (q_x, q_z)$ is the heat flux vector [W/m^2] and $\\nabla T$ is the
temperature gradient [K/m].

External boundary conditions per segment:
- Dirichlet:
  $$T = T_b \\tag{3.a}$$
- Neumann (prescribed inward heat flux $q_{\\text{in}}$):
  $$k \\frac{\\partial T}{\\partial n_{\\text{out}}} = -\\mathbf{q} \\cdot \\mathbf{n}_{\\text{out}} = q_{\\text{in}} \\tag{3.b}$$

where $T_b$ is the fixed boundary temperature [degC or K], $\\mathbf{n}_{\\text{out}}$ is
the outward unit normal vector [dimensionless], and $q_{\\text{in}}$ is the inward heat
flux [W/m^2] ($0$ = insulated, $>0$ = heat entering domain).

At every internal horizontal interface $z = z_{\\text{int}, m}$ between lower plate $m$
and upper plate $m + 1$, perfect thermal contact enforces:

$$T(x, z_{\\text{int}, m}^-) = T(x, z_{\\text{int}, m}^+) \\tag{4.a}$$

$$-k_m \\left.\\frac{\\partial T}{\\partial z}\\right|_{z_{\\text{int}, m}^-} = -k_{m+1} \\left.\\frac{\\partial T}{\\partial z}\\right|_{z_{\\text{int}, m}^+} \\tag{4.b}$$
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import norm as sparse_norm
from scipy.sparse.linalg import spsolve

from .config_loader import (
    BoundaryCondition,
    SimulationConfig,
    _allocate_custom_layer_intervals,
    _parse_cross_section_coords,
)


def _integrate_trapezoid(values: np.ndarray, coords: np.ndarray) -> float:
    """Trapezoidal integration compatible with NumPy 1.x and 2.x."""
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(values, coords))
    return float(np.trapz(values, coords))  # pragma: no cover


@dataclass(frozen=True)
class SimulationResult:
    """Computed 2D steady-state temperature, heat flux, and conductivity fields (XZ plane)."""

    x: np.ndarray  # 1D x-coordinates, shape (nx,) [m]
    z: np.ndarray  # 1D z-coordinates, shape (nz,) [m]
    X: np.ndarray  # 2D x-mesh, shape (nz, nx) [m]
    Z: np.ndarray  # 2D z-mesh, shape (nz, nx) [m]
    T: np.ndarray  # Steady-state temperature field, shape (nz, nx) [degC or K]
    qx: np.ndarray  # x-component of heat flux, shape (nz, nx) [W/m^2]
    qz: np.ndarray  # z-component of heat flux, shape (nz, nx) [W/m^2]
    q_mag: np.ndarray  # Heat flux magnitude |q|, shape (nz, nx) [W/m^2]
    Q: np.ndarray  # Volumetric heat source field, shape (nz, nx) [W/m^3]
    k_field: np.ndarray  # Nodal thermal conductivity field, shape (nz, nx) [W/(m*K)]
    dx: float  # Grid spacing along x [m]
    dz: float  # Maximum vertical grid spacing along z [m]
    dz_layers: tuple[float, ...]  # Per-plate vertical grid spacing [m]
    interface_z: tuple[float, ...]  # Internal horizontal interface z-coordinates [m]
    layer_names: tuple[str, ...]  # Plate names ordered bottom-to-top
    layer_bounds_z: tuple[tuple[float, float], ...]  # (z_bot, z_top) bounds per plate [m]
    residual_max: float  # Infinity norm ||A*t - b||_inf of the linear system
    residual_rel: float  # Relative residual ||A*t - b||_inf / (||A||_inf * ||t||_inf + ||b||_inf)
    boundary_heat_in: float  # Net inward heat rate across all 4 boundaries [W/m]
    source_heat_in: float  # Total internal heat generation rate [W/m]
    energy_balance: float  # boundary_heat_in + source_heat_in (0 at exact steady state) [W/m]


def evaluate_heat_source(
    X: np.ndarray,
    Z: np.ndarray,
    config: SimulationConfig,
) -> np.ndarray:
    """Evaluate global volumetric heat generation Q(x, z) [W/m^3] on the 2D XZ grid."""
    Q = np.full_like(X, fill_value=config.heat_source.uniform_q, dtype=np.float64)
    for src in config.heat_source.gaussian_sources:
        r2 = (X - src.x0) ** 2 + (Z - src.z0) ** 2
        Q += src.amplitude * np.exp(-r2 / (2.0 * src.sigma ** 2))
    return Q


def resolve_cross_sections(
    config: SimulationConfig,
    cross_section_x: float | Sequence[float] | None = None,
    cross_section_z: float | Sequence[float] | None = None,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Resolve vertical (x) and horizontal (z) cross-section coordinates in meters.

    Precedence: explicit override -> `config.visualization` -> plate centerline `(Lx/2, Lz/2)`.
    """
    Lx = config.geometry.length_x
    Lz = config.geometry.length_z

    if cross_section_x is not None:
        x_locs = _parse_cross_section_coords(cross_section_x, "cross_section_x", Lx)
    else:
        x_locs = config.visualization.cross_section_x

    if cross_section_z is not None:
        z_locs = _parse_cross_section_coords(cross_section_z, "cross_section_z", Lz)
    else:
        z_locs = config.visualization.cross_section_z

    resolved_x = x_locs if x_locs is not None else (0.5 * Lx,)
    resolved_z = z_locs if z_locs is not None else (0.5 * Lz,)
    return resolved_x, resolved_z


def extract_horizontal_slice(result: SimulationResult, z_loc: float) -> np.ndarray:
    """Extract 1D horizontal temperature profile T(x, z_loc) along `result.x`.

    Returns exact nodal values when `z_loc` coincides with a grid line and linearly
    interpolates between bracketing vertical grid rows otherwise.
    """
    z_arr = result.z
    z_min, z_max = float(z_arr[0]), float(z_arr[-1])
    if z_loc < z_min - 1e-12 or z_loc > z_max + 1e-12:
        raise ValueError(f"z_loc={z_loc} lies outside domain [{z_min}, {z_max}].")
    z_clamped = float(np.clip(z_loc, z_min, z_max))

    idx = int(np.searchsorted(z_arr, z_clamped, side="left"))
    if idx < len(z_arr) and abs(float(z_arr[idx]) - z_clamped) <= 1e-12:
        return result.T[idx, :].copy()
    if idx > 0 and abs(float(z_arr[idx - 1]) - z_clamped) <= 1e-12:
        return result.T[idx - 1, :].copy()

    j0 = max(0, idx - 1)
    j1 = min(len(z_arr) - 1, idx)
    alpha = (z_clamped - float(z_arr[j0])) / float(z_arr[j1] - z_arr[j0])
    return ((1.0 - alpha) * result.T[j0, :] + alpha * result.T[j1, :]).copy()


def extract_vertical_slice(result: SimulationResult, x_loc: float) -> np.ndarray:
    """Extract 1D vertical temperature profile T(x_loc, z) along `result.z`.

    Returns exact nodal values when `x_loc` coincides with a grid column and linearly
    interpolates between bracketing horizontal grid columns otherwise.
    """
    x_arr = result.x
    x_min, x_max = float(x_arr[0]), float(x_arr[-1])
    if x_loc < x_min - 1e-12 or x_loc > x_max + 1e-12:
        raise ValueError(f"x_loc={x_loc} lies outside domain [{x_min}, {x_max}].")
    x_clamped = float(np.clip(x_loc, x_min, x_max))

    idx = int(np.searchsorted(x_arr, x_clamped, side="left"))
    if idx < len(x_arr) and abs(float(x_arr[idx]) - x_clamped) <= 1e-12:
        return result.T[:, idx].copy()
    if idx > 0 and abs(float(x_arr[idx - 1]) - x_clamped) <= 1e-12:
        return result.T[:, idx - 1].copy()

    i0 = max(0, idx - 1)
    i1 = min(len(x_arr) - 1, idx)
    alpha = (x_clamped - float(x_arr[i0])) / float(x_arr[i1] - x_arr[i0])
    return ((1.0 - alpha) * result.T[:, i0] + alpha * result.T[:, i1]).copy()


def solve_steady_state_heat(
    config: SimulationConfig,
    custom_q: np.ndarray | None = None,
) -> SimulationResult:
    """Solve the 2D steady-state heat conduction equation via conservative sparse FVM.

    Supports both single-material plates and $M \\ge 2$ vertically stacked multi-material
    plates with perfect thermal contact at every horizontal interface and optional
    per-plate left/right boundary conditions.

    Parameters
    ----------
    config:
        Validated `SimulationConfig` containing material/plates, geometry, grid, heat
        source, and boundary condition parameters.
    custom_q:
        Optional custom 2D heat source array of shape `(nz, nx)` [W/m^3]. When omitted,
        `Q(x, z)` is evaluated from `config.heat_source` plus any per-plate `uniform_q`.

    Returns
    -------
    SimulationResult
        Temperature field, heat flux components, conductivity field, interface metadata,
        linear residual, and global energy balance.
    """
    Lx = config.geometry.length_x
    nx = config.grid.nx
    nz = config.grid.nz
    bc = config.boundary_conditions
    plates = config.resolved_plates

    # Determine per-plate vertical interval counts so every interface lands on an exact node
    if (
        len(config.grid.layer_intervals_z) == len(plates)
        and sum(config.grid.layer_intervals_z) + 1 == nz
    ):
        layer_intervals = config.grid.layer_intervals_z
    else:
        layer_intervals = _allocate_custom_layer_intervals(
            nz - 1, [p.length_z for p in plates]
        )

    # Build interface-aligned 1D coordinates and per-cell vertical material/BC arrays
    x = np.linspace(0.0, Lx, nx, dtype=np.float64)
    dx = Lx / (nx - 1)

    z_segments: list[np.ndarray] = []
    k_cell = np.empty(nz - 1, dtype=np.float64)
    q_layer_cell = np.empty(nz - 1, dtype=np.float64)
    left_bc_cell: list[BoundaryCondition] = []
    right_bc_cell: list[BoundaryCondition] = []

    layer_row_ranges: list[tuple[int, int]] = []
    dz_layers: list[float] = []
    interface_z: list[float] = []
    layer_names: list[str] = []
    layer_bounds_z: list[tuple[float, float]] = []

    z_cursor = 0.0
    j_cursor = 0
    for m, (plate, n_int_z) in enumerate(zip(plates, layer_intervals)):
        z_bot = z_cursor
        z_top = z_bot + plate.length_z
        z_seg = np.linspace(z_bot, z_top, n_int_z + 1, dtype=np.float64)
        z_segments.append(z_seg if m == 0 else z_seg[1:])

        j_start = j_cursor
        j_end = j_cursor + n_int_z
        layer_row_ranges.append((j_start, j_end))
        dz_layers.append(plate.length_z / n_int_z)
        layer_names.append(plate.name)
        layer_bounds_z.append((z_bot, z_top))
        if m < len(plates) - 1:
            interface_z.append(z_top)

        p_left = plate.left_bc if plate.left_bc is not None else bc.left
        p_right = plate.right_bc if plate.right_bc is not None else bc.right
        for e in range(j_start, j_end):
            k_cell[e] = plate.material.thermal_conductivity
            q_layer_cell[e] = plate.uniform_q
            left_bc_cell.append(p_left)
            right_bc_cell.append(p_right)

        z_cursor = z_top
        j_cursor = j_end

    z = np.concatenate(z_segments)
    dz = float(np.max(np.diff(z)))
    X, Z = np.meshgrid(x, z, indexing="xy")

    if custom_q is not None:
        Q_global = np.asarray(custom_q, dtype=np.float64)
        if Q_global.shape != (nz, nx):
            raise ValueError(f"custom_q must have shape {(nz, nx)}, got {Q_global.shape}.")
        use_layer_q = False
    else:
        Q_global = evaluate_heat_source(X, Z, config)
        use_layer_q = True

    n_nodes = nx * nz
    A = lil_matrix((n_nodes, n_nodes), dtype=np.float64)
    b = np.zeros(n_nodes, dtype=np.float64)
    Q_nodal = np.zeros((nz, nx), dtype=np.float64)

    for j in range(nz):
        on_bottom = j == 0
        on_top = j == nz - 1
        row_offset = j * nx

        dz_minus = float(z[j] - z[j - 1]) if not on_bottom else 0.0
        dz_plus = float(z[j + 1] - z[j]) if not on_top else 0.0
        h_S = 0.5 * dz_minus
        h_N = 0.5 * dz_plus
        H_j = h_S + h_N

        k_minus = float(k_cell[j - 1]) if not on_bottom else 0.0
        k_plus = float(k_cell[j]) if not on_top else 0.0
        q_lay_minus = float(q_layer_cell[j - 1]) if (use_layer_q and not on_bottom) else 0.0
        q_lay_plus = float(q_layer_cell[j]) if (use_layer_q and not on_top) else 0.0

        c_horz = (k_minus * h_S + k_plus * h_N) / dx

        for i in range(nx):
            on_left = i == 0
            on_right = i == nx - 1
            p = row_offset + i

            q_base = float(Q_global[j, i])
            q_minus = q_base + q_lay_minus
            q_plus = q_base + q_lay_plus
            Q_nodal[j, i] = (q_minus * h_S + q_plus * h_N) / H_j

            # Collect active Dirichlet values touching node (i, j) (Eq. 3.a)
            dirichlet_values: list[float] = []
            if on_left:
                if not on_bottom and left_bc_cell[j - 1].type == "dirichlet":
                    dirichlet_values.append(left_bc_cell[j - 1].value)
                if not on_top and left_bc_cell[j].type == "dirichlet":
                    dirichlet_values.append(left_bc_cell[j].value)
            if on_right:
                if not on_bottom and right_bc_cell[j - 1].type == "dirichlet":
                    dirichlet_values.append(right_bc_cell[j - 1].value)
                if not on_top and right_bc_cell[j].type == "dirichlet":
                    dirichlet_values.append(right_bc_cell[j].value)
            if on_bottom and bc.bottom.type == "dirichlet":
                dirichlet_values.append(bc.bottom.value)
            if on_top and bc.top.type == "dirichlet":
                dirichlet_values.append(bc.top.value)

            if dirichlet_values:
                A[p, p] = 1.0
                b[p] = float(np.mean(dirichlet_values))
                continue

            # Conservative vertex-centered FVM control-volume balance (Eq. 6)
            w_W = 0.0 if on_left else 0.5 * dx
            w_E = 0.0 if on_right else 0.5 * dx
            W_i = w_W + w_E

            c_W = c_horz if not on_left else 0.0
            c_E = c_horz if not on_right else 0.0
            c_S = (k_minus * W_i / dz_minus) if not on_bottom else 0.0
            c_N = (k_plus * W_i / dz_plus) if not on_top else 0.0

            A[p, p] = c_W + c_E + c_S + c_N
            if not on_left:
                A[p, p - 1] = -c_W
            if not on_right:
                A[p, p + 1] = -c_E
            if not on_bottom:
                A[p, p - nx] = -c_S
            if not on_top:
                A[p, p + nx] = -c_N

            rhs = W_i * (q_minus * h_S + q_plus * h_N)
            if on_left:
                if not on_bottom:
                    rhs += left_bc_cell[j - 1].value * h_S
                if not on_top:
                    rhs += left_bc_cell[j].value * h_N
            if on_right:
                if not on_bottom:
                    rhs += right_bc_cell[j - 1].value * h_S
                if not on_top:
                    rhs += right_bc_cell[j].value * h_N
            if on_bottom:
                rhs += bc.bottom.value * W_i
            if on_top:
                rhs += bc.top.value * W_i

            b[p] = rhs

    A_csr = A.tocsr()
    t_vec = spsolve(A_csr, b)
    residual_max = float(np.max(np.abs(A_csr @ t_vec - b)))
    a_inf = float(sparse_norm(A_csr, np.inf))
    t_inf = float(np.max(np.abs(t_vec)))
    b_inf = float(np.max(np.abs(b)))
    residual_rel = float(residual_max / max(a_inf * t_inf + b_inf, 1.0))

    T = t_vec.reshape((nz, nx))

    # Layer-wise 2nd-order Fourier heat flux (Eq. 2) and exact per-layer energy balance
    qx = np.zeros((nz, nx), dtype=np.float64)
    qz = np.zeros((nz, nx), dtype=np.float64)
    k_field = np.zeros((nz, nx), dtype=np.float64)

    q_in_left = 0.0
    q_in_right = 0.0
    source_heat_in = 0.0
    prev_qz_top: np.ndarray | None = None
    prev_k_dz: tuple[float, float] | None = None

    for m, (plate, (j_start, j_end), dz_m) in enumerate(
        zip(plates, layer_row_ranges, dz_layers)
    ):
        k_m = plate.material.thermal_conductivity
        z_m = z[j_start : j_end + 1]
        T_m = T[j_start : j_end + 1, :]
        dT_dz_m, dT_dx_m = np.gradient(T_m, dz_m, dx, edge_order=2)
        qx_m = -k_m * dT_dx_m
        qz_m = -k_m * dT_dz_m

        # Populate interior and outer rows of plate m
        row_lo = j_start if m == 0 else j_start + 1
        qx[row_lo : j_end + 1, :] = qx_m[row_lo - j_start :, :]
        qz[row_lo : j_end + 1, :] = qz_m[row_lo - j_start :, :]
        k_field[row_lo : j_end + 1, :] = k_m

        # At shared horizontal interface j_start (m > 0): average continuous qz, weight kx
        if m > 0 and prev_qz_top is not None and prev_k_dz is not None:
            k_prev, dz_prev = prev_k_dz
            k_bar = (k_prev * dz_prev + k_m * dz_m) / (dz_prev + dz_m)
            qz[j_start, :] = 0.5 * (prev_qz_top + qz_m[0, :])
            qx[j_start, :] = -k_bar * dT_dx_m[0, :]
            k_field[j_start, :] = k_bar

        prev_qz_top = qz_m[-1, :].copy()
        prev_k_dz = (k_m, dz_m)

        # Layer-wise boundary and volumetric source integrals [W/m]
        q_in_left += _integrate_trapezoid(qx_m[:, 0], z_m)
        q_in_right += _integrate_trapezoid(-qx_m[:, -1], z_m)

        Q_m = Q_global[j_start : j_end + 1, :] + (plate.uniform_q if use_layer_q else 0.0)
        q_int_x_m = np.array(
            [_integrate_trapezoid(Q_m[r, :], x) for r in range(Q_m.shape[0])],
            dtype=np.float64,
        )
        source_heat_in += _integrate_trapezoid(q_int_x_m, z_m)

    q_mag = np.hypot(qx, qz)

    q_in_bottom = _integrate_trapezoid(qz[0, :], x)
    q_in_top = _integrate_trapezoid(-qz[-1, :], x)
    boundary_heat_in = q_in_left + q_in_right + q_in_bottom + q_in_top
    energy_balance = boundary_heat_in + source_heat_in

    return SimulationResult(
        x=x,
        z=z,
        X=X,
        Z=Z,
        T=T,
        qx=qx,
        qz=qz,
        q_mag=q_mag,
        Q=Q_nodal,
        k_field=k_field,
        dx=dx,
        dz=dz,
        dz_layers=tuple(dz_layers),
        interface_z=tuple(interface_z),
        layer_names=tuple(layer_names),
        layer_bounds_z=tuple(layer_bounds_z),
        residual_max=residual_max,
        residual_rel=residual_rel,
        boundary_heat_in=boundary_heat_in,
        source_heat_in=source_heat_in,
        energy_balance=energy_balance,
    )

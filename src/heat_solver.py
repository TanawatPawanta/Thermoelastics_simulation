"""2D steady-state heat conduction solver using SciPy sparse finite differences.

Governing steady-state heat conduction PDE on $\\Omega = [0, L_x] \\times [0, L_y]$:

$$-k \\left( \\frac{\\partial^2 T}{\\partial x^2} + \\frac{\\partial^2 T}{\\partial y^2} \\right) = Q(x, y) \\tag{1}$$

where:
- $T = T(x, y)$ is the steady-state temperature field [degC or K],
- $k > 0$ is the isotropic thermal conductivity [W/(m*K)],
- $x, y$ are spatial coordinates along plate width $L_x$ and height $L_y$ [m],
- $Q(x, y)$ is the internal volumetric heat generation rate [W/m^3].

Fourier's law gives the conductive heat flux vector:

$$\\mathbf{q} = -k \\nabla T = (q_x, q_y) = \\left( -k \\frac{\\partial T}{\\partial x}, -k \\frac{\\partial T}{\\partial y} \\right) \\tag{2}$$

where $\\mathbf{q} = (q_x, q_y)$ is the heat flux vector [W/m^2] and $\\nabla T$ is the
temperature gradient [K/m].

Boundary conditions per edge:
- Dirichlet:
  $$T = T_b \\tag{3.a}$$
- Neumann (prescribed inward heat flux $q_{\\text{in}}$):
  $$k \\frac{\\partial T}{\\partial n_{\\text{out}}} = -\\mathbf{q} \\cdot \\mathbf{n}_{\\text{out}} = q_{\\text{in}} \\tag{3.b}$$

where $T_b$ is the fixed boundary temperature [degC or K], $\\mathbf{n}_{\\text{out}}$ is
the outward unit normal vector [dimensionless], and $q_{\\text{in}}$ is the inward heat
flux [W/m^2] ($0$ = insulated, $>0$ = heat entering domain).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import norm as sparse_norm
from scipy.sparse.linalg import spsolve

from .config_loader import SimulationConfig


def _integrate_trapezoid(values: np.ndarray, coords: np.ndarray) -> float:
    """Trapezoidal integration compatible with NumPy 1.x and 2.x."""
    if hasattr(np, "trapezoid"):
        return float(np.trapezoid(values, coords))
    return float(np.trapz(values, coords))  # pragma: no cover


@dataclass(frozen=True)
class SimulationResult:
    """Computed 2D steady-state temperature and heat flux fields."""

    x: np.ndarray  # 1D x-coordinates, shape (nx,) [m]
    y: np.ndarray  # 1D y-coordinates, shape (ny,) [m]
    X: np.ndarray  # 2D x-mesh, shape (ny, nx) [m]
    Y: np.ndarray  # 2D y-mesh, shape (ny, nx) [m]
    T: np.ndarray  # Steady-state temperature field, shape (ny, nx) [degC or K]
    qx: np.ndarray  # x-component of heat flux, shape (ny, nx) [W/m^2]
    qy: np.ndarray  # y-component of heat flux, shape (ny, nx) [W/m^2]
    q_mag: np.ndarray  # Heat flux magnitude |q|, shape (ny, nx) [W/m^2]
    Q: np.ndarray  # Volumetric heat source field, shape (ny, nx) [W/m^3]
    dx: float  # Grid spacing along x [m]
    dy: float  # Grid spacing along y [m]
    residual_max: float  # Infinity norm ||A*t - b||_inf of the linear system
    residual_rel: float  # Relative residual ||A*t - b||_inf / (||A||_inf * ||t||_inf + ||b||_inf)
    boundary_heat_in: float  # Net inward heat rate across all 4 boundaries [W/m]
    source_heat_in: float  # Total internal heat generation rate [W/m]
    energy_balance: float  # boundary_heat_in + source_heat_in (0 at exact steady state) [W/m]


def evaluate_heat_source(
    X: np.ndarray,
    Y: np.ndarray,
    config: SimulationConfig,
) -> np.ndarray:
    """Evaluate total volumetric heat generation Q(x, y) [W/m^3] on the 2D grid."""
    Q = np.full_like(X, fill_value=config.heat_source.uniform_q, dtype=np.float64)
    for src in config.heat_source.gaussian_sources:
        r2 = (X - src.x0) ** 2 + (Y - src.y0) ** 2
        Q += src.amplitude * np.exp(-r2 / (2.0 * src.sigma ** 2))
    return Q


def solve_steady_state_heat(
    config: SimulationConfig,
    custom_q: np.ndarray | None = None,
) -> SimulationResult:
    """Solve the 2D steady-state heat conduction equation via sparse 2nd-order FDM.

    Parameters
    ----------
    config:
        Validated `SimulationConfig` containing material, geometry, grid, heat source,
        and boundary condition parameters.
    custom_q:
        Optional custom 2D heat source array of shape `(ny, nx)` [W/m^3]. When omitted,
        `Q(x, y)` is evaluated from `config.heat_source`.

    Returns
    -------
    SimulationResult
        Temperature field, heat flux components, linear residual, and energy balance.
    """
    k = config.material.thermal_conductivity
    Lx = config.geometry.length_x
    Ly = config.geometry.length_y
    nx = config.grid.nx
    ny = config.grid.ny
    bc = config.boundary_conditions

    x = np.linspace(0.0, Lx, nx, dtype=np.float64)
    y = np.linspace(0.0, Ly, ny, dtype=np.float64)
    dx = Lx / (nx - 1)
    dy = Ly / (ny - 1)
    X, Y = np.meshgrid(x, y, indexing="xy")

    if custom_q is not None:
        Q = np.asarray(custom_q, dtype=np.float64)
        if Q.shape != (ny, nx):
            raise ValueError(f"custom_q must have shape {(ny, nx)}, got {Q.shape}.")
    else:
        Q = evaluate_heat_source(X, Y, config)

    n_nodes = nx * ny
    A = lil_matrix((n_nodes, n_nodes), dtype=np.float64)
    b = np.zeros(n_nodes, dtype=np.float64)

    inv_dx2 = 1.0 / (dx * dx)
    inv_dy2 = 1.0 / (dy * dy)
    diag_pde = 2.0 * k * (inv_dx2 + inv_dy2)

    for j in range(ny):
        on_bottom = j == 0
        on_top = j == ny - 1
        row_offset = j * nx

        for i in range(nx):
            on_left = i == 0
            on_right = i == nx - 1
            p = row_offset + i

            # Check if this node belongs to any Dirichlet boundary edge (Eq. 3.a).
            dirichlet_values: list[float] = []
            if on_left and bc.left.type == "dirichlet":
                dirichlet_values.append(bc.left.value)
            if on_right and bc.right.type == "dirichlet":
                dirichlet_values.append(bc.right.value)
            if on_bottom and bc.bottom.type == "dirichlet":
                dirichlet_values.append(bc.bottom.value)
            if on_top and bc.top.type == "dirichlet":
                dirichlet_values.append(bc.top.value)

            if dirichlet_values:
                A[p, p] = 1.0
                b[p] = float(np.mean(dirichlet_values))
                continue

            # Interior node, Neumann edge node, or Neumann-Neumann corner node:
            # 2nd-order central difference with ghost-node elimination for Eq. (3.b).
            rhs = float(Q[j, i])
            A[p, p] = diag_pde

            # x-direction stencil
            if on_left:
                A[p, p + 1] = -2.0 * k * inv_dx2
                rhs += (2.0 / dx) * bc.left.value
            elif on_right:
                A[p, p - 1] = -2.0 * k * inv_dx2
                rhs += (2.0 / dx) * bc.right.value
            else:
                A[p, p - 1] = -k * inv_dx2
                A[p, p + 1] = -k * inv_dx2

            # y-direction stencil
            if on_bottom:
                A[p, p + nx] = -2.0 * k * inv_dy2
                rhs += (2.0 / dy) * bc.bottom.value
            elif on_top:
                A[p, p - nx] = -2.0 * k * inv_dy2
                rhs += (2.0 / dy) * bc.top.value
            else:
                A[p, p - nx] = -k * inv_dy2
                A[p, p + nx] = -k * inv_dy2

            b[p] = rhs

    A_csr = A.tocsr()
    t_vec = spsolve(A_csr, b)
    residual_max = float(np.max(np.abs(A_csr @ t_vec - b)))
    a_inf = float(sparse_norm(A_csr, np.inf))
    t_inf = float(np.max(np.abs(t_vec)))
    b_inf = float(np.max(np.abs(b)))
    residual_rel = float(residual_max / max(a_inf * t_inf + b_inf, 1.0))

    T = t_vec.reshape((ny, nx))

    # Fourier's law (Eq. 2) using 2nd-order accurate gradients throughout including edges.
    dT_dy, dT_dx = np.gradient(T, dy, dx, edge_order=2)
    qx = -k * dT_dx
    qy = -k * dT_dy
    q_mag = np.hypot(qx, qy)

    # Global steady-state energy balance per unit plate thickness [W/m]:
    # integral_boundary(q_in ds) + integral_domain(Q dA) = 0
    q_in_left = _integrate_trapezoid(qx[:, 0], y)
    q_in_right = _integrate_trapezoid(-qx[:, -1], y)
    q_in_bottom = _integrate_trapezoid(qy[0, :], x)
    q_in_top = _integrate_trapezoid(-qy[-1, :], x)
    boundary_heat_in = q_in_left + q_in_right + q_in_bottom + q_in_top

    q_int_x = np.array([_integrate_trapezoid(Q[j, :], x) for j in range(ny)], dtype=np.float64)
    source_heat_in = _integrate_trapezoid(q_int_x, y)
    energy_balance = boundary_heat_in + source_heat_in

    return SimulationResult(
        x=x,
        y=y,
        X=X,
        Y=Y,
        T=T,
        qx=qx,
        qy=qy,
        q_mag=q_mag,
        Q=Q,
        dx=dx,
        dy=dy,
        residual_max=residual_max,
        residual_rel=residual_rel,
        boundary_heat_in=boundary_heat_in,
        source_heat_in=source_heat_in,
        energy_balance=energy_balance,
    )

# Thermoelastics Simulation — 2D Steady-State Heat Conduction

A modular Python simulation and visualization toolkit for the **2D steady-state heat conduction equation** on a rectangular plate using `numpy`, `scipy`, `matplotlib`, and Jupyter Notebook. All simulation parameters are separated into YAML configuration files under `configs/`, with flag-controlled saving of numerical solutions and figures into `result/`.

---

## Governing Equations

Consider a 2D rectangular plate $\Omega = [0, L_x] \times [0, L_y]$, where $x, y$ are the horizontal and vertical spatial coordinates [m], and $L_x, L_y$ are the plate width and height [m].

For a homogeneous isotropic material, steady-state heat conduction is governed by:

$$
-k \left( \frac{\partial^2 T}{\partial x^2} + \frac{\partial^2 T}{\partial y^2} \right) = Q(x, y) \qquad (1)
$$

where:
- $T = T(x, y)$ is the steady-state temperature field [°C or K],
- $k > 0$ is the material thermal conductivity [W/(m·K)],
- $Q(x, y)$ is the internal volumetric heat generation rate [W/m³].

By Fourier's law, the conductive heat flux vector field is:

$$
\mathbf{q} = -k \nabla T = \left( q_x,\; q_y \right) = \left( -k \frac{\partial T}{\partial x},\; -k \frac{\partial T}{\partial y} \right) \qquad (2)
$$

where $\mathbf{q} = (q_x, q_y)$ is the conductive heat flux vector [W/m²] and $\nabla T = (\partial T / \partial x,\, \partial T / \partial y)$ is the temperature gradient [K/m].

Each boundary edge (`left`, `right`, `top`, `bottom`) independently supports:

- **Dirichlet** (fixed temperature):

$$
T = T_b \qquad (3.\text{a})
$$

- **Neumann** (prescribed inward heat flux):

$$
k \frac{\partial T}{\partial n_{\text{out}}} = -\mathbf{q} \cdot \mathbf{n}_{\text{out}} = q_{\text{in}} \qquad (3.\text{b})
$$

where:
- $T_b$ is the prescribed boundary temperature [°C or K],
- $\mathbf{n}_{\text{out}}$ is the outward unit normal vector on the edge [dimensionless],
- $\partial T / \partial n_{\text{out}} = \nabla T \cdot \mathbf{n}_{\text{out}}$ is the outward normal temperature derivative [K/m],
- $q_{\text{in}}$ is the prescribed inward heat flux [W/m²] ($q_{\text{in}} = 0$ represents an insulated/adiabatic edge; $q_{\text{in}} > 0$ represents heat entering the plate).

At least one edge must use a Dirichlet boundary condition (Eq. (3.a)) so the steady-state temperature solution is unique. Eq. (1) and Eqs. (3.a)–(3.b) are discretized on a uniform $N_x \times N_y$ grid (where $N_x, N_y$ are the grid node counts along $x$ and $y$) using second-order central finite differences with ghost-node elimination on Neumann edges and corners, then solved directly via `scipy.sparse.linalg.spsolve`:

$$
A \mathbf{t} = \mathbf{b} \qquad (4)
$$

where $A$ is the sparse conduction matrix, $\mathbf{t}$ is the vector of nodal temperatures, and $\mathbf{b}$ is the right-hand-side load vector.

---

## Project Structure

```text
Thermoelastics_simulation/
├── README.md                        # Project documentation
├── AGENTS.md                        # Workspace notation & agent rules
├── requirements.txt                 # Python dependencies
├── steady_state_heat_2d.ipynb       # Main notebook (single run & 2D/3D/1D visualizations)
├── mesh_independence_study.ipynb    # COMSOL-style 9-preset mesh independence experiment
├── configs/
│   ├── config_A_1d_linear.yaml         # 1D linear conduction: Dirichlet L/R, insulated T/B
│   ├── config_B_uniform_source.yaml    # 2D Stainless Steel plate with uniform heat source Q0
│   ├── config_C_asymmetric_bcs.yaml    # 2D Copper plate with 4-edge asymmetric Dirichlet BCs
│   ├── config_D_high_flux_cooling.yaml # 2D Steel plate: 1 Dirichlet + 3 Neumann (heat/cool)
│   └── config_E_mixed_bottom_flux.yaml # 2D Aluminum plate: Dirichlet L/R + bottom heating
├── result/
│   ├── solutions/                   # Saved numerical solutions (.npz, .json, .csv)
│   └── figures/                     # Saved visualization images (.png)
├── src/
│   ├── __init__.py                  # Package exports
│   ├── config_loader.py             # Typed YAML config dataclasses & COMSOL mesh resolver
│   ├── heat_solver.py               # 2D steady-state SciPy sparse FDM solver
│   ├── mesh_study.py                # Mesh independence sweep & convergence diagnostics
│   └── io_utils.py                  # Flag-gated solution, study CSV & figure saving
└── tests/
    └── test_heat_solver.py          # Analytical benchmarks, mesh study & notebook tests
```

---

## Setup & Quick Start

1. **Install dependencies** (Python 3.10+):
   ```powershell
   pip install -r requirements.txt
   ```

2. **Configure simulation parameters** in any YAML file under `configs/` (e.g., `configs/config_E_mixed_bottom_flux.yaml`):
   - `material`: material name, `thermal_conductivity` ($k$), plus optional `density` ($\rho$) and `specific_heat` ($c_p$).
   - `geometry`: rectangular dimensions `length_x` ($L_x$) and `length_y` ($L_y$).
   - `mesh`: COMSOL-style `sensitivity` preset (`extremely_coarse`, `extra_coarse`, `coarser`, `coarse`, `normal`, `fine`, `finer`, `extra_fine`, `extremely_fine`, or `custom` with explicit `nx` and `ny`).
   - `heat_source`: `uniform_q` and optional list of 2D `gaussian_sources`.
   - `boundary_conditions`: `dirichlet` or `neumann` on `left`, `right`, `top`, `bottom`.
   - `output`:
     - `save_results`: `false` (display only, writes nothing to disk) or `true` (saves to `result/`).
     - `result_dir`: root output directory (`"result"`).
     - `run_name`: filename prefix for saved files.
     - `save_solution` / `save_figures`: fine-grained toggles for `.npz`/`.json` and `.png` outputs.
   - `visualization`: temperature unit label, colormap, contour levels, quiver stride, and figure DPI.

3. **Run the Jupyter notebook**:
   ```powershell
   jupyter notebook steady_state_heat_2d.ipynb
   ```
   Execute all cells to compute the steady-state temperature field, print solver diagnostics (min/max/mean $T$, max $|\mathbf{q}|$, relative linear residual, global energy balance), and render:
   1. 2D temperature heatmap with labeled isotherms and edge BC annotations.
   2. Conductive heat flux vector field (`quiver`) and flux magnitude $|\mathbf{q}|$.
   3. 3D steady-state temperature surface plot.
   4. 1D horizontal ($y = L_y/2$) and vertical ($x = L_x/2$) centerline profiles.

   You can also override `output.save_results` directly inside the notebook by setting `SAVE_RESULTS_OVERRIDE = True` or `False` in the first code cell.

4. **Run the COMSOL-style mesh independence study**:
   ```powershell
   jupyter notebook mesh_independence_study.ipynb
   ```
   Sweeps all 5 configurations in `configs/` across all 9 COMSOL mesh presets (`extremely_coarse` $\to$ `extremely_fine`), evaluates convergence metrics against the finest reference mesh and consecutive refinements, and identifies the mesh-independent preset for each scenario.

---

## Verification Tests

Run the automated test suite (config validation, 1D analytical benchmarks, 2D manufactured $O(h^2)$ convergence test, `save_results` toggle tests, and notebook execution smoke test):

```powershell
python -m unittest discover -s tests -v
```

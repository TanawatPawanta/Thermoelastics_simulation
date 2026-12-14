# Implementation Plan: XZ Coordinates, Default `(dx, dz)` Mesh Resolution, Multi-Material Stacked Plates & Selectable Cross-Sections

## 1. Goal Description

This implementation plan details four coordinated upgrades to the 2D steady-state heat conduction simulation toolkit:

1. **XY $\to$ XZ Coordinate Notation Migration**: Standardize all spatial coordinates, geometry dimensions, grid parameters, heat flux components, heat source centers, YAML keys, notebooks, tests, and project documentation from $(x, y)$ to $(x, z)$ — horizontal coordinate $x \in [0, L_x]$ and vertical coordinate $z \in [0, L_z]$ — while leaving archived LaTeX reports (`report/` and `report_exp2/`) and `tests/test_report_assets.py` unchanged.
2. **Mesh Resolution Configuration (`dx`, `dz`) as Default**: Add direct cell-spacing mesh sizing (`mesh.dx`, `mesh.dz` [m]) as the default configuration mode across `src/config_loader.py` and all YAML configs (`dx = 0.02 m`, `dz = 0.02 m`), while preserving COMSOL `sensitivity` presets (`extremely_coarse` $\to$ `extremely_fine`) and explicit `custom` (`nx`, `nz`) modes for mesh independence studies.
3. **Vertically Stacked Multi-Material Plates**: Generalize the solver from a single homogeneous plate to $M \ge 1$ rectangular plates connected vertically along $+z$ with perfect thermal contact at every horizontal interface and optional per-layer `left`/`right` boundary conditions, plus two new ready-to-run YAML scenarios (`configs/config_I_multimaterial_2plates.yaml` and `configs/config_J_multimaterial_3plates.yaml`).
4. **Selectable Visualization Cross-Sections**: Allow users to select single or multiple horizontal ($z = z_s$) and vertical ($x = x_s$) cross-section locations in meters via `visualization.cross_section_x` and `visualization.cross_section_z` (defaulting to centerline $L_x/2$, $L_z/2$ when `null`/omitted) as well as notebook-level overrides, along with material interface overlays on 2D and 1D plots.

---

## 2. Mathematical Formulation & Numerical Discretization

Consider a 2D rectangular composite domain $\Omega = [0, L_x] \times [0, L_z]$ formed by $M \ge 1$ vertically stacked rectangular plates of shared horizontal width $L_x$ [m] and individual vertical heights $H_1, \dots, H_M$ [m], ordered bottom-to-top from $z = 0$ to total height $L_z = \sum_{m=1}^{M} H_m$ [m].

Steady-state heat conduction in heterogeneous isotropic media is governed by the divergence-form PDE in Eq. (1):

$$-\nabla \cdot \big(k(x, z)\,\nabla T\big) = -\frac{\partial}{\partial x}\!\left(k \frac{\partial T}{\partial x}\right) - \frac{\partial}{\partial z}\!\left(k \frac{\partial T}{\partial z}\right) = Q(x, z) \tag{1}$$

where:
- $T = T(x, z)$ is the steady-state temperature field [°C or K],
- $x \in [0, L_x]$ and $z \in [0, L_z]$ are the horizontal and vertical spatial coordinates [m],
- $\nabla = (\partial/\partial x,\, \partial/\partial z)$ is the spatial gradient operator [1/m],
- $k = k(x, z) > 0$ is the piecewise-constant isotropic thermal conductivity ($k = k_m$ within plate $m$) [W/(m·K)],
- $Q(x, z)$ is the internal volumetric heat generation rate [W/m³].

Fourier's law, given by Eq. (2), defines the conductive heat flux vector:

$$\mathbf{q} = -k\,\nabla T = (q_x,\; q_z) = \left(-k \frac{\partial T}{\partial x},\; -k \frac{\partial T}{\partial z}\right) \tag{2}$$

where $\mathbf{q} = (q_x, q_z)$ is the conductive heat flux vector [W/m²] and $\nabla T = (\partial T / \partial x,\, \partial T / \partial z)$ is the temperature gradient [K/m].

External boundary segments (`top` at $z = L_z$, `bottom` at $z = 0$, and global or per-layer `left` at $x = 0$ and `right` at $x = L_x$) independently support Dirichlet conditions (Eq. (3.a)) or Neumann conditions (Eq. (3.b)):

$$T = T_b \tag{3.a}$$

$$k \frac{\partial T}{\partial n_{\text{out}}} = -\mathbf{q} \cdot \mathbf{n}_{\text{out}} = q_{\text{in}} \tag{3.b}$$

where:
- $T_b$ is the fixed boundary temperature [°C or K],
- $\mathbf{n}_{\text{out}}$ is the outward unit normal vector on the boundary [dimensionless],
- $\partial T / \partial n_{\text{out}}$ is the outward normal temperature derivative [K/m],
- $q_{\text{in}}$ is the prescribed inward heat flux [W/m²] ($0$ = insulated/adiabatic, $>0$ = heat entering domain, $<0$ = heat leaving domain).

At every internal horizontal interface $z = z_{\text{int}, m}$ between lower plate $m$ and upper plate $m + 1$, perfect thermal contact enforces temperature continuity (Eq. (4.a)) and normal heat flux continuity (Eq. (4.b)):

$$T(x, z_{\text{int}, m}^-) = T(x, z_{\text{int}, m}^+) \tag{4.a}$$

$$-k_m \left.\frac{\partial T}{\partial z}\right|_{z_{\text{int}, m}^-} = -k_{m+1} \left.\frac{\partial T}{\partial z}\right|_{z_{\text{int}, m}^+} \tag{4.b}$$

where:
- $z_{\text{int}, m}$ is the vertical coordinate of the $m$-th internal plate interface [m],
- $z_{\text{int}, m}^-$ and $z_{\text{int}, m}^+$ denote one-sided limits from the lower and upper plates [m],
- $k_m$ and $k_{m+1}$ are the thermal conductivities of plate $m$ and plate $m+1$ [W/(m·K)].

### Interface-Aligned Grid & Conservative Vertex-Centered FVM

In the default mesh resolution mode (`dx`, `dz`), each plate $m$ is discretized into an integer number of uniform vertical intervals using Eq. (5.a) and Eq. (5.b) so that every internal interface $z_{\text{int}, m}$ coincides **exactly** with a grid node row $j = j_{\text{int}, m}$ (even when plate heights are not exact integer multiples of $\Delta z_{\text{cfg}}$):

$$n_{\text{int}, x} = \max\!\left(2,\; \operatorname{round}\!\left(\frac{L_x}{\Delta x_{\text{cfg}}}\right)\right), \qquad N_x = n_{\text{int}, x} + 1 \tag{5.a}$$

$$n_{\text{int}, z, m} = \max\!\left(2,\; \operatorname{round}\!\left(\frac{H_m}{\Delta z_{\text{cfg}}}\right)\right), \qquad N_z = 1 + \sum_{m=1}^{M} n_{\text{int}, z, m} \tag{5.b}$$

where:
- $\Delta x_{\text{cfg}}, \Delta z_{\text{cfg}} > 0$ are the configured target mesh cell spacings along $x$ and $z$ [m],
- $n_{\text{int}, x}$ and $n_{\text{int}, z, m}$ are the interval counts along $x$ and across plate $m$ in $z$ [dimensionless],
- $N_x$ and $N_z$ are the resulting nodal counts along $x$ and $z$ [dimensionless].

This yields uniform horizontal spacing $\Delta x = L_x / n_{\text{int}, x}$ [m] and per-layer vertical spacing $\Delta z_m = H_m / n_{\text{int}, z, m}$ [m].

Integrating Eq. (1) over the dual control volume centered at any non-Dirichlet node $(i, j)$ (with $0 \le i < N_x$, $0 \le j < N_z$) gives the flux-conserving discrete balance in Eq. (6):

$$(c_W + c_E + c_S + c_N)\,T_{i,j} - c_W T_{i-1,j} - c_E T_{i+1,j} - c_S T_{i,j-1} - c_N T_{i,j+1} = b_{i,j} \tag{6}$$

with directional conductances in Eq. (6.a) and Eq. (6.b), and control-volume load term in Eq. (6.c):

$$c_W = \frac{k_- h_S + k_+ h_N}{\Delta x} \;\;(i > 0), \qquad c_E = \frac{k_- h_S + k_+ h_N}{\Delta x} \;\;(i < N_x - 1) \tag{6.a}$$

$$c_S = \frac{k_- W_i}{\Delta z_-} \;\;(j > 0), \qquad c_N = \frac{k_+ W_i}{\Delta z_+} \;\;(j < N_z - 1) \tag{6.b}$$

$$b_{i,j} = W_i \left(Q_{i,j}^- h_S + Q_{i,j}^+ h_N\right) + Q_{\text{Neu}, i, j} \tag{6.c}$$

where:
- $T_{i,j}$ is the nodal temperature at grid index $(i, j)$ [°C or K],
- $c_W, c_E, c_S, c_N$ are the west, east, south, and north control-volume face conductances [W/(m·K)] (zero on outer domain edges where no neighbor exists),
- $w_W, w_E \in \{0, \Delta x / 2\}$ are the west and east control-volume half-widths [m], and $W_i = w_W + w_E$ is the total control-volume width [m],
- $\Delta z_- = z_j - z_{j-1}$ (when $j > 0$) and $\Delta z_+ = z_{j+1} - z_j$ (when $j < N_z - 1$) are the lower and upper vertical cell spacings [m],
- $h_S \in \{0, \Delta z_- / 2\}$ and $h_N \in \{0, \Delta z_+ / 2\}$ are the south and north control-volume half-heights [m],
- $k_-$ and $k_+$ are the thermal conductivities in the lower and upper half-cells [W/(m·K)],
- $b_{i,j}$ is the assembled right-hand-side load at node $(i, j)$ [W/m],
- $Q_{i,j}^-$ and $Q_{i,j}^+$ are the volumetric heat generation rates in the lower and upper half-cells [W/m³],
- $Q_{\text{Neu}, i, j}$ is the integrated inward Neumann heat rate [W/m] over active Neumann faces of the control volume (split as $q_{\text{in}}^- h_S + q_{\text{in}}^+ h_N$ at a side interface node if adjacent layers prescribe different side Neumann fluxes).

> [!NOTE]
> For homogeneous single-material plates ($M = 1$, $k_- = k_+ = k$, $\Delta z_- = \Delta z_+ = \Delta z$), Eq. (6) reduces algebraically **identically** to the existing 2nd-order central finite-difference discretization with ghost-node Neumann elimination. For multi-material vertical stacks, Eq. (6) automatically enforces Eq. (4.a) and Eq. (4.b), preserves exact local and global energy conservation, yields a symmetric positive-definite system on free nodes, and recovers 1D series ($z$) and parallel ($x$) composite analytical solutions to machine precision.

---

## 3. System Architecture

```mermaid
flowchart LR
    A["YAML Config\n(single material or plates list,\nmesh dx/dz default, viz slices)"] --> B["config_loader.py\n(XZ Geometry, PlateLayerConfig,\nMesh Resolution & Preset Resolver)"]
    B --> C["heat_solver.py\n(Interface-Aligned z-Grid,\nConservative FVM Assembly,\nLayer-Wise Flux & Slice Extraction)"]
    C --> D["io_utils.py\n(.npz / .json / .csv in XZ + layer metadata)"]
    C --> E["mesh_study.py\n(XZ Preset Sweeps & Centerline T(x, Lz/2))"]
    C --> F["Notebooks\n(2D/3D XZ Plots, Interface Overlays,\nSelectable Cross-Section Profiles)"]
```

---

## 4. Target YAML Configuration Schema

### Single-Material Config (Default `dx`, `dz` Resolution + Optional Cross-Sections)

```yaml
material:
  name: "Aluminum 6061"
  thermal_conductivity: 167.0   # k [W/(m*K)]
  density: 2700.0               # rho [kg/m^3]
  specific_heat: 896.0          # cp [J/(kg*K)]

geometry:
  length_x: 1.0                 # Lx [m]
  length_z: 0.6                 # Lz [m]

mesh:
  # Default resolution mode (cell spacing in meters):
  dx: 0.02                      # Target horizontal cell spacing [m]
  dz: 0.02                      # Target vertical cell spacing [m]
  # Optional COMSOL-style mesh sensitivity presets (used for mesh studies):
  # sensitivity: "fine"
  # Optional explicit node counts (used only when sensitivity == "custom"):
  # nx: 51
  # nz: 31

heat_source:
  uniform_q: 0.0                # Uniform volumetric heat generation Q0 [W/m^3]
  gaussian_sources: []          # Each entry: {x0, z0, amplitude, sigma}

boundary_conditions:
  left:
    type: "dirichlet"
    value: 100.0
  right:
    type: "dirichlet"
    value: 20.0
  top:
    type: "neumann"
    value: 0.0
  bottom:
    type: "neumann"
    value: 5000.0

visualization:
  temperature_unit: "°C"
  colormap: "inferno"
  contour_levels: 20
  quiver_stride: 5
  figure_dpi: 120
  cross_section_x: null         # null -> centerline Lx/2; or float / list of floats [m]
  cross_section_z: null         # null -> centerline Lz/2; or float / list of floats [m]
```

### Vertically Stacked Multi-Material Plates (`plates:` List, Ordered Bottom-to-Top)

```yaml
geometry:
  length_x: 1.0                 # Shared horizontal width Lx [m]
  # length_z is automatically summed from plate thicknesses (0.60 m)

plates:                         # Ordered bottom (z = 0) -> top (z = Lz)
  - name: "Bottom Copper Plate"
    length_z: 0.20              # H1 [m] -> z in [0.00, 0.20] m
    material:
      name: "Copper C110"
      thermal_conductivity: 401.0
      density: 8960.0
      specific_heat: 385.0
    uniform_q: 0.0
    boundary_conditions:        # Optional per-layer left/right BC overrides
      left:
        type: "dirichlet"
        value: 140.0

  - name: "Middle Steel Barrier"
    length_z: 0.20              # H2 [m] -> z in [0.20, 0.40] m
    material:
      name: "Stainless Steel 304"
      thermal_conductivity: 16.2
      density: 8000.0
      specific_heat: 500.0
    uniform_q: 0.0              # Inherits global left/right BCs when omitted

  - name: "Top Aluminum Plate"
    length_z: 0.20              # H3 [m] -> z in [0.40, 0.60] m
    material:
      name: "Aluminum 6061"
      thermal_conductivity: 167.0
      density: 2700.0
      specific_heat: 896.0
    uniform_q: 0.0
    boundary_conditions:
      right:
        type: "dirichlet"
        value: 25.0

mesh:
  dx: 0.02
  dz: 0.02

heat_source:
  uniform_q: 0.0
  gaussian_sources:
    - x0: 0.50
      z0: 0.30
      amplitude: 1500000.0
      sigma: 0.05

boundary_conditions:            # Global BCs (top & bottom apply to outer caps;
  left:                         # left & right serve as defaults for plates without overrides)
    type: "neumann"
    value: 0.0
  right:
    type: "neumann"
    value: 0.0
  top:
    type: "dirichlet"
    value: 25.0
  bottom:
    type: "neumann"
    value: 8000.0

visualization:
  temperature_unit: "°C"
  colormap: "inferno"
  contour_levels: 20
  quiver_stride: 4
  figure_dpi: 120
  cross_section_x: [0.25, 0.50, 0.75]
  cross_section_z: [0.10, 0.30, 0.50]
```

---

## 5. Proposed Changes by Component

### Component 1: Configuration & Schema (`src/config_loader.py`)
- **[MODIFY]** [src/config_loader.py](file:///c:/Users/Asus%20ROG/Documents/GitHub/Thermoelastics_simulation/src/config_loader.py)
  - Add constants `DEFAULT_MESH_DX: float = 0.02`, `DEFAULT_MESH_DZ: float = 0.02`, and include `"resolution"` in `VALID_MESH_SENSITIVITIES`.
  - Rename `GeometryConfig.length_y` $\to$ `length_z`, `GridConfig.ny` $\to$ `nz` (plus optional `target_dx`, `target_dz`, and `layer_intervals_z: tuple[int, ...] = ()`), and `GaussianSource.y0` $\to$ `z0` (updating docstring Eq. (1) to $Q_g(x, z)$).
  - Add `PlateLayerConfig(name, material, length_z, uniform_q=0.0, left_bc=None, right_bc=None)` and `SimulationConfig.plates: tuple[PlateLayerConfig, ...]` (1 item for single-material configs, $M \ge 2$ bottom-to-top for multi-material stacks), plus an `is_multimaterial` property and series-effective `material` summary.
  - Extend `VisualizationConfig` with `cross_section_x: tuple[float, ...] | None = None` and `cross_section_z: tuple[float, ...] | None = None`, parsed via `_parse_cross_section_coords(...)` (accepting `null`/omitted, a single float, or a non-empty list of floats validated in $[0, L_x]$ / $[0, L_z]$).
  - Add `resolve_mesh_resolution(dx, dz, geometry, plates=())` implementing Eq. (5.a) and Eq. (5.b).
  - Update `resolve_mesh_grid(...)` to support `"resolution"`, COMSOL presets (rounding per-layer vertical intervals up to even integers $\ge 2$ so every layer midpoint and interface lands on an exact grid row), and `"custom"` (`nz >= 2 * len(plates) + 1`, distributing `nz - 1` proportionally across layers).
  - Add `with_mesh_resolution(config, dx, dz)` and `with_cross_sections(config, cross_section_x=..., cross_section_z=...)`, and update `with_mesh_sensitivity(...)` to forward `config.plates`.
  - Update `parse_config(...)`:
    - Omitted/empty `mesh:` defaults to `dx = 0.02`, `dz = 0.02` (`sensitivity = "resolution"`).
    - `mesh:` with `dx`/`dz` uses resolution mode by default; `mesh.sensitivity` selects COMSOL presets or `custom`; legacy `grid:` (`nx`, `nz`) remains supported for compatibility.
    - Support `plates:` list (computing total `length_z` and validating consistency if `geometry.length_z` is also specified) alongside traditional single-material `material:` + `geometry.length_z`.
    - Validate that at least one active boundary segment (`top`, `bottom`, or any plate's resolved `left`/`right`) uses `"dirichlet"`.

### Component 2: Solver & Cross-Section Extraction (`src/heat_solver.py`)
- **[MODIFY]** [src/heat_solver.py](file:///c:/Users/Asus%20ROG/Documents/GitHub/Thermoelastics_simulation/src/heat_solver.py)
  - Update docstring equations to $(x, z)$ coordinates (Eqs. (1)–(4.b)).
  - Rename `SimulationResult` fields `y`, `Y`, `qy`, `dy` $\to$ `z`, `Z`, `qz`, `dz`; add `k_field`, `dz_layers`, `interface_z`, `layer_names`, and `layer_bounds_z`.
  - Construct interface-aligned 1D `z` coordinates from `config.plates` and `config.grid.layer_intervals_z`.
  - Assemble the sparse matrix $A \mathbf{t} = \mathbf{b}$ via Eq. (6) and Eqs. (6.a)–(6.c), applying Dirichlet precedence at boundary/corner/interface-edge nodes.
  - Compute 2nd-order gradients (`np.gradient`) layer-by-layer within each plate so $q_z = -k_m\,\partial T / \partial z$ has zero differentiation smearing across material interfaces; average $q_z^-$ and $q_z^+$ at shared interface nodes and use thickness-weighted $\bar{k}_{\text{int}}$ for $q_x$ on interfaces.
  - Integrate left/right heat fluxes and volumetric heat source layer-by-layer along $z$ for exact multi-material global energy balance.
  - Add `resolve_cross_sections(config, cross_section_x=None, cross_section_z=None)`, `extract_horizontal_slice(result, z_loc)`, and `extract_vertical_slice(result, x_loc)` (exact nodal lookup when aligned with a grid coordinate, linear interpolation between bracketing rows/columns otherwise).

### Component 3: Mesh Study, I/O & Package Exports (`src/mesh_study.py`, `src/io_utils.py`, `src/__init__.py`)
- **[MODIFY]** [src/mesh_study.py](file:///c:/Users/Asus%20ROG/Documents/GitHub/Thermoelastics_simulation/src/mesh_study.py) — rename `ny`/`dy`/`length_y`/`y` $\to$ `nz`/`dz`/`length_z`/`z` and $T(x, L_y/2) \to T(x, L_z/2)$ in docstrings, dataclasses, functions, and formatted summary tables.
- **[MODIFY]** [src/io_utils.py](file:///c:/Users/Asus%20ROG/Documents/GitHub/Thermoelastics_simulation/src/io_utils.py) — save `x, z, X, Z, T, qx, qz, q_mag, Q, k_field, interface_z` into `.npz`; update `.json` summary keys (`length_z_m`, `nz`, `dz_m`, `target_dx_m`, `target_dz_m`, `plates`, `visualization.cross_section_x_m`, `visualization.cross_section_z_m`) and `.csv` columns (`nz`, `dz`).
- **[MODIFY]** [src/__init__.py](file:///c:/Users/Asus%20ROG/Documents/GitHub/Thermoelastics_simulation/src/__init__.py) — export `DEFAULT_MESH_DX`, `DEFAULT_MESH_DZ`, `PlateLayerConfig`, `resolve_mesh_resolution`, `with_mesh_resolution`, `with_cross_sections`, `resolve_cross_sections`, `extract_horizontal_slice`, and `extract_vertical_slice`.

### Component 4: YAML Scenarios (`configs/`)
- **[MODIFY]** `configs/config_A_1d_linear.yaml` through `configs/config_H_al_centerline_hotspot.yaml`
  - Migrate `length_y` $\to$ `length_z`, `y0` $\to$ `z0`, and $(x, y) \to (x, z)$ comments.
  - Set default mesh to `dx: 0.02`, `dz: 0.02` (keeping commented COMSOL preset and custom examples).
  - Add `cross_section_x: null` and `cross_section_z: null` under `visualization:`.
- **[NEW]** `configs/config_I_multimaterial_2plates.yaml`
  - 2-plate vertical composite ($L_x = 1.0\text{ m}$, $L_z = 0.60\text{ m}$): Copper C110 ($H_1 = 0.30\text{ m}$, $k_1 = 401.0\text{ W/(m·K)}$) bottom + Stainless Steel 304 ($H_2 = 0.30\text{ m}$, $k_2 = 16.2\text{ W/(m·K)}$) top; bottom Dirichlet $120\,^\circ\text{C}$, top Dirichlet $20\,^\circ\text{C}$, insulated left/right; `dx: 0.02`, `dz: 0.02`; `cross_section_x: [0.50]`, `cross_section_z: [0.15, 0.30, 0.45]`.
- **[NEW]** `configs/config_J_multimaterial_3plates.yaml`
  - 3-plate vertical composite ($L_x = 1.0\text{ m}$, $L_z = 0.60\text{ m}$): Copper C110 ($H_1 = 0.20\text{ m}$, per-layer left Dirichlet $140\,^\circ\text{C}$) + Stainless Steel 304 ($H_2 = 0.20\text{ m}$, insulated sides, localized Gaussian source at $x_0 = 0.50\text{ m}, z_0 = 0.30\text{ m}$) + Aluminum 6061 ($H_3 = 0.20\text{ m}$, per-layer right Dirichlet $25\,^\circ\text{C}$); bottom Neumann $+8000\text{ W/m}^2$, top Dirichlet $25\,^\circ\text{C}$; `dx: 0.02`, `dz: 0.02`; `cross_section_x: [0.25, 0.50, 0.75]`, `cross_section_z: [0.10, 0.30, 0.50]`.

### Component 5: Jupyter Notebooks & Documentation
- **[MODIFY]** [steady_state_heat_2d.ipynb](file:///c:/Users/Asus%20ROG/Documents/GitHub/Thermoelastics_simulation/steady_state_heat_2d.ipynb)
  - Update markdown equations and axis labels to $(x, z)$, including multi-material interface continuity equations.
  - Add `MESH_DX_OVERRIDE`, `MESH_DZ_OVERRIDE`, `CROSS_SECTION_X_OVERRIDE`, and `CROSS_SECTION_Z_OVERRIDE` in Cell 2, plus per-plate stack summary printout when multi-material.
  - Draw horizontal material interface lines and plate labels on 2D plots (Viz 1, Viz 2, Viz 4 panel 1).
  - Upgrade Viz 4 to render all selected horizontal cross-sections $T(x, z_s)$ and vertical cross-sections $T(x_s, z)$ (with interface markers on the $z$-profile panel).
- **[MODIFY]** [mesh_independence_study.ipynb](file:///c:/Users/Asus%20ROG/Documents/GitHub/Thermoelastics_simulation/mesh_independence_study.ipynb) and [centerline_mesh_study.ipynb](file:///c:/Users/Asus%20ROG/Documents/GitHub/Thermoelastics_simulation/centerline_mesh_study.ipynb) — update $(x, y) \to (x, z)$ in markdown, labels, and code.
- **[MODIFY]** [README.md](file:///c:/Users/Asus%20ROG/Documents/GitHub/Thermoelastics_simulation/README.md) — update equations (using `\tag{n}`), project structure, default `dx`/`dz` mesh docs, multi-material `plates:` docs, and cross-section visualization docs.

### Component 6: Automated Tests (`tests/test_heat_solver.py`)
- **[MODIFY]** [tests/test_heat_solver.py](file:///c:/Users/Asus%20ROG/Documents/GitHub/Thermoelastics_simulation/tests/test_heat_solver.py)
  - Migrate existing tests to XZ coordinates and default `resolution` mesh mode.
  - Add tests for:
    - Default/explicit `(dx, dz)` mesh resolution, rounding, validation, and `with_mesh_resolution`.
    - Exact 1D vertical 2-plate series analytical benchmark (including non-divisible layer heights where $\Delta z_1 \ne \Delta z_2$), verifying interface temperature (Eq. (7)) to $< 10^{-11}$ and heat flux $q_z$ to $< 10^{-9}$:
      $$T_{\text{int}} = T_B - \frac{H_1 / k_1}{H_1 / k_1 + H_2 / k_2}(T_B - T_T) \tag{7}$$
      where $T_{\text{int}}$ is the interface temperature [°C or K], $T_B$ and $T_T$ are the prescribed bottom and top Dirichlet temperatures [°C or K], $H_1, H_2$ are the lower and upper plate thicknesses [m], and $k_1, k_2$ are their thermal conductivities [W/(m·K)].
    - Exact 1D vertical 3-plate series conduction and 1D horizontal 2-plate parallel conduction benchmarks.
    - Per-layer `left`/`right` BCs, `config_I` & `config_J` loading/solving/energy balance, and multi-material validation errors.
    - Cross-section parsing, bounds validation, and exact/interpolated slicing (`extract_horizontal_slice`, `extract_vertical_slice`).
    - All three notebook execution tests plus a multi-material notebook execution test.

---

## 6. Verification Plan

### Automated Tests
Run the full verification suite:

```powershell
python -m unittest discover -s tests -v
```

Expected outcome: All tests in `tests/test_heat_solver.py` and `tests/test_report_assets.py` pass (`OK`), with zero unintended files written into `result/`.

### Manual Verification
1. Open `steady_state_heat_2d.ipynb` in Jupyter and run with `config_name = "config_I_multimaterial_2plates"` to inspect the 2-plate contour plot with the horizontal interface line at $z = 0.30\text{ m}$ and the piecewise-linear temperature slope kink in the vertical slice $T(x_s, z)$.
2. Run with `config_name = "config_J_multimaterial_3plates"` to inspect the 3-plate stack, per-layer side BCs, and multiple cross-sections (`cross_section_x = [0.25, 0.50, 0.75]`, `cross_section_z = [0.10, 0.30, 0.50]`).
3. Test `CROSS_SECTION_X_OVERRIDE = 0.20` and `CROSS_SECTION_Z_OVERRIDE = [0.12, 0.48]` in Cell 2 and confirm Visualization 4 updates the dashed slice markers and 1D profile plots accordingly.
4. Run `mesh_independence_study.ipynb` and `centerline_mesh_study.ipynb` to confirm clean rendering with XZ notation.

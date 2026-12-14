# Thermoelastics Simulation — Heat Conduction, 1D/2D Mechanical Deformation & SolidWorks Validation

A modular Python simulation, validation, and visualization toolkit for:
1. **2D Steady-State Heat Conduction** on single-material or vertically stacked multi-material plates (conservative FVM).
2. **1D & 2D Linear Elastic Mechanical Deformation** (2nd-order FDM) with direct **SolidWorks 3D FEA validation** across axial tension and cantilever bending.
3. **2D Weakly Coupled Linear Thermoelasticity** combining thermal FVM with 2D Navier–Cauchy FDM deformation and stress recovery.

All simulation parameters are separated into a **split YAML configuration architecture**: reusable material definitions in `configs/materials/mat_*.yaml` referenced by simulation configs in `configs/config_*.yaml`.

---

## Governing Equations

### 1. 2D Steady-State Heat Conduction (XZ Plane)

On a 2D rectangular domain $\Omega = [0, L_x] \times [0, L_z]$ formed by $M \ge 1$ vertically stacked plates (width $L_x$ [m], layer heights $H_1, \dots, H_M$ [m]), steady-state heat conduction is governed by **Eq. (1)** and Fourier's law **Eq. (2)**:

$$-\nabla \cdot \big(k(x, z)\,\nabla T\big) = Q(x, z) \tag{1}$$

$$\mathbf{q} = -k\,\nabla T = \left(-k\frac{\partial T}{\partial x},\; -k\frac{\partial T}{\partial z}\right) \tag{2}$$

where $T(x, z)$ is steady-state temperature [$^\circ\text{C}$ or K], $k(x, z) > 0$ is isotropic thermal conductivity [$\text{W/(m}\cdot\text{K)}$], $Q(x, z)$ is internal volumetric heat generation [$\text{W/m}^3$], and $\mathbf{q} = (q_x, q_z)$ is conductive heat flux [$\text{W/m}^2$]. External edges support Dirichlet ($T = T_b$, **Eq. (3.a)**) and Neumann ($k\,\partial T / \partial n_{\text{out}} = q_{\text{in}}$, **Eq. (3.b)**) boundary conditions, with temperature and normal heat-flux continuity across internal horizontal plate interfaces.

### 2. 1D Linear Elastic Axial Deformation

For a 1D axial bar of length $L$ [m], Young's modulus $E(x)$ [Pa], and cross-sectional area $A(x)$ [$\text{m}^2$] under distributed axial load $q(x)$ [N/m], static equilibrium is governed by **Eq. (3)**:

$$-\frac{d}{dx}\!\left(E(x)A(x)\,\frac{du}{dx}\right) = q(x), \qquad F_x(x) = E(x)A(x)\,\frac{du}{dx} \tag{3}$$

where $u(x)$ is axial displacement [m] and $F_x(x)$ is the internal axial force along the $x$-axis [N]. Discretized with a conservative 2nd-order half-node FDM stencil and ghost-node Neumann tip boundary condition ($F_x(L) = P$).

### 3. 2D Linear Elasticity & Coupled Thermoelasticity (XZ Plane)

With 2D displacement $\mathbf{u} = (u_x, u_z)$ [m], small-strain kinematics ($\varepsilon_{xx} = \partial u_x / \partial x$, $\varepsilon_{zz} = \partial u_z / \partial z$, $\gamma_{xz} = \partial u_x / \partial z + \partial u_z / \partial x$), and temperature rise $\Delta T(x, z) = T(x, z) - T_{\text{ref}}$ [K] ($\Delta T = 0$ for purely mechanical problems), the Duhamel–Neumann stresses [Pa] are given by **Eqs. (4.a)–(4.c)**:

$$\sigma_{xx} = (\lambda_m^* + 2\mu_m)\,\varepsilon_{xx} + \lambda_m^*\,\varepsilon_{zz} - \beta_m^*\,\Delta T \tag{4.a}$$

$$\sigma_{zz} = \lambda_m^*\,\varepsilon_{xx} + (\lambda_m^* + 2\mu_m)\,\varepsilon_{zz} - \beta_m^*\,\Delta T \tag{4.b}$$

$$\tau_{xz} = \mu_m\,\gamma_{xz} \tag{4.c}$$

where $\mu_m = \frac{E_m}{2(1+\nu_m)}$ is shear modulus [Pa], and $\lambda_m^*$ [Pa] and $\beta_m^*$ [Pa/K] are the effective Lamé and thermal-stress moduli for `plane_stress` ($\lambda_m^* = \frac{E_m\nu_m}{1-\nu_m^2}$, $\beta_m^* = \frac{E_m\alpha_m}{1-\nu_m}$) or `plane_strain` ($\lambda_m^* = \frac{E_m\nu_m}{(1+\nu_m)(1-2\nu_m)}$, $\beta_m^* = \frac{E_m\alpha_m}{1-2\nu_m}$), computed from Young's modulus $E_m$ [Pa], Poisson's ratio $\nu_m$ [dimensionless], and thermal expansion coefficient $\alpha_m$ [1/K].

Inside each homogeneous layer $m$, static equilibrium yields the coupled 2D Navier–Cauchy PDEs, **Eqs. (5.a)–(5.b)**:

$$-(\lambda_m^* + 2\mu_m)\frac{\partial^2 u_x}{\partial x^2} - \mu_m\frac{\partial^2 u_x}{\partial z^2} - (\lambda_m^* + \mu_m)\frac{\partial^2 u_z}{\partial x \partial z} = b_x - \beta_m^*\frac{\partial T}{\partial x} \tag{5.a}$$

$$-\mu_m\frac{\partial^2 u_z}{\partial x^2} - (\lambda_m^* + 2\mu_m)\frac{\partial^2 u_z}{\partial z^2} - (\lambda_m^* + \mu_m)\frac{\partial^2 u_x}{\partial x \partial z} = b_z - \beta_m^*\frac{\partial T}{\partial z} \tag{5.b}$$

where $b_x, b_z$ are volumetric body forces [$\text{N/m}^3$]. Discretized with a 9-point 2nd-order FDM interior stencil, 3-point one-sided traction boundaries (supporting uniform axial tension $t_x = F_x / (L_z t)$ and parabolic Timoshenko shear $t_z(z) = \frac{3 F_z}{2 L_z t}[1 - (2z/L_z - 1)^2]$), and 2nd-order traction continuity across internal multi-material interfaces.

---

## SolidWorks 3D FEA Validation Highlights

Rectangular link ($L_x = 0.50\text{ m}$, $L_z = 0.05\text{ m}$, thickness $t = 0.01\text{ m}$), fixed at $x = 0$, validated directly against SolidWorks Static Simulation CSV exports in `result/SW/`:

| Study | Material | Metric | 1D FDM | 2D Plane-Stress FDM | SolidWorks 3D FEA | 2D vs. SW |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| **Axial Tension ($F_x = +25\text{ N}$)** | 1060 Alloy | Tip $u_{\text{mag}}(L)$ [$\mu\text{m}$] | $0.3623$ | **$0.3618$** | $0.3615$ | **0.074%** |
| **Axial Tension ($F_x = +25\text{ N}$)** | 1023 Carbon Steel | Tip $u_{\text{mag}}(L)$ [$\mu\text{m}$] | $0.1220$ | **$0.1218$** | $0.1217$ | **0.087%** |
| **Axial Tension ($F_x = +25\text{ N}$)** | 1023 Carbon Steel | Mid-span $\sigma_{\text{vM}}$ [kPa] | $50.000$ | **$50.000$** | $50.000$ | **0.000%** |
| **Axial Tension ($F_x = +25\text{ N}$)** | 1023 Carbon Steel | Corner $\sigma_{\text{vM}}$ peak [kPa] | $50.00$ | **$76.46$** | $73.94$ | *(captured)* |
| **Cantilever Bending ($F_z = -25\text{ N}$)** | 1023 Carbon Steel | Tip $u_x(L, 0)$ [$\mu\text{m}$] | — | **$-3.621$** | $-3.670$ | **1.35%** |
| **Cantilever Bending ($F_z = -25\text{ N}$)** | 1023 Carbon Steel | Full 2D face $u_x$ RMS (3,022 nodes) | — | **$10.13\text{ nm}$** | — | **0.28%** |
| **Cantilever Bending ($F_z = -25\text{ N}$)** | 1023 Carbon Steel | Full 2D face $\varepsilon_{xx}$ RMS (1,423 elems) | — | **$0.086\,\mu\varepsilon$** | — | **0.65%** |

---

## Project Structure

```text
Thermoelastics_simulation/
├── README.md                              # Project documentation
├── AGENTS.md                              # Workspace equation & figure labeling rules
├── requirements.txt                       # Python dependencies
├── mechanical_deformation_1d.ipynb        # Step-by-step 1D FDM tutorial (uniform, sine O(dx^2), tapered)
├── sw_validation_1d.ipynb                 # Standalone 1D FDM vs. SolidWorks validation notebook
├── sw_validation_2d.ipynb                 # Standalone 2D Navier-Cauchy FDM vs. SolidWorks (tension & bending)
├── compare_1d_2d_sw.ipynb                 # Side-by-side 1D FDM vs. 2D FDM vs. SolidWorks comparison plots
├── steady_state_heat_2d.ipynb             # 2D steady-state heat conduction (XZ + 3D surface + slices)
├── thermoelastic_2d.ipynb                 # Coupled 2D thermal + mechanical deformation & stress notebook
├── mesh_independence_study.ipynb          # Experiment Set 1: 5-config 9-preset mesh study
├── centerline_mesh_study.ipynb            # Experiment Set 2: same-material centerline T(x, Lz/2) study
├── configs/
│   ├── materials/                         # Reusable material property library (mat_*.yaml)
│   │   ├── mat_1023_carbon_steel.yaml     # 1023 Carbon Steel Sheet (SS) (SolidWorks Steel library)
│   │   ├── mat_1060_alloy.yaml            # 1060 Aluminium Alloy (SolidWorks Aluminium Alloys library)
│   │   ├── mat_aluminum_6061.yaml         # Aluminum 6061
│   │   ├── mat_copper_c110.yaml           # Copper C110
│   │   ├── mat_invar_36.yaml              # Invar 36
│   │   └── mat_stainless_steel_304.yaml   # Stainless Steel 304
│   ├── config_1060_alloy.yaml             # 1D SW validation: 1060 Alloy link (+25 N tension)
│   ├── config_1023_carbon_steel.yaml      # 1D SW validation: 1023 Carbon Steel link (+25 N tension)
│   ├── config_1060_alloy_2d.yaml          # 2D SW validation: 1060 Alloy plane stress (+25 N tension)
│   ├── config_1023_carbon_steel_2d.yaml   # 2D SW validation: 1023 Carbon Steel plane stress (+25 N tension)
│   ├── config_1023_carbon_steel_2d_bending.yaml # 2D SW validation: cantilever bending (Fz = -25 N)
│   ├── config_A..H_*.yaml                 # Single-material 2D heat conduction & mesh-study configs
│   ├── config_I..J_multimaterial_*.yaml   # 2-plate and 3-plate stacked thermal composite configs
│   └── config_K..M_thermoelastic_*.yaml   # Coupled 2D thermoelastic single, bimetallic & 3-plate configs
├── result/
│   ├── SW/                                # Exported SolidWorks Simulation CSVs (displacement, stress, strain)
│   ├── solutions/                         # Saved numerical solutions (.npz, .json, .csv)
│   └── figures/                           # Saved visualization images (.png)
├── src/
│   ├── __init__.py                        # Package exports
│   ├── config_loader.py                   # Split material/simulation YAML loader, dataclasses & mesh presets
│   ├── heat_solver.py                     # 2D XZ conservative sparse FVM thermal solver
│   ├── thermoelastic_solver.py            # 2nd-order Navier-Cauchy FDM thermoelasticity solver
│   ├── mesh_study.py                      # Mesh independence sweep & convergence diagnostics
│   └── io_utils.py                        # Flag-gated solution & figure saving
└── tests/
    ├── test_heat_solver.py                # Thermal single & multi-material benchmarks & notebook tests
    ├── test_thermoelastic_solver.py       # Thermoelastic analytical, O(h^2), bimetallic & notebook tests
    └── test_report_assets.py              # LaTeX report integrity checks
```

---

## Split Configuration System

Every simulation config in `configs/config_*.yaml` references its material(s) by name from `configs/materials/`:

```yaml
# Example: configs/config_1023_carbon_steel_2d_bending.yaml
material: mat_1023_carbon_steel   # Auto-resolved from configs/materials/mat_1023_carbon_steel.yaml

mechanics:
  model: "plane_stress"
mesh:
  dx: 0.005
  dz: 0.0025
boundary_conditions:
  left:  { type: "fixed" }
  right: { type: "traction", Fx: 0.0, Fz: -25.0 }
  top:   { type: "free" }
  bottom: { type: "free" }
validation:
  probe_edge: "bottom"
  solidworks_displacement_csv: "result/SW/Carbon_Displacement_Fz.csv"
  solidworks_stress_csv: "result/SW/Carbon_Stress_Fz.csv"
  solidworks_strain_csv: "result/SW/Carbon_Strain_Fz.csv"
```

Multi-plate stacks (`config_I`, `config_J`, `config_L`, `config_M`) use the same `material: mat_<name>` reference inside each `plates[]` layer entry. Both `src.load_config(...)` (thermal/thermoelastic) and `src.load_mechanical_config(...)` (1D/2D SolidWorks mechanical validation) resolve `configs/materials/` automatically.

---

## Setup & Verification

1. **Install dependencies** (Python 3.10+):
   ```powershell
   pip install -r requirements.txt
   ```

2. **Run any Jupyter notebook**:
   ```powershell
   jupyter notebook mechanical_deformation_1d.ipynb
   jupyter notebook sw_validation_1d.ipynb
   jupyter notebook sw_validation_2d.ipynb
   jupyter notebook compare_1d_2d_sw.ipynb
   jupyter notebook steady_state_heat_2d.ipynb
   jupyter notebook thermoelastic_2d.ipynb
   ```

3. **Run the automated test suite** (61 tests covering config loading, thermal FVM, thermoelastic FDM, mesh studies, notebooks, and LaTeX report assets):
   ```powershell
   python -m unittest discover -s tests -v
   ```

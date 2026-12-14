"""Configuration dataclasses and YAML loader for 2D steady-state heat simulation (XZ plane)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
import math
from pathlib import Path
from typing import Any, Literal

import yaml

BoundaryType = Literal["dirichlet", "neumann"]
VALID_BOUNDARY_TYPES: set[str] = {"dirichlet", "neumann"}

MechanicalModel = Literal["plane_stress", "plane_strain"]
VALID_MECHANICAL_MODELS: set[str] = {"plane_stress", "plane_strain"}

MechanicalBCType = Literal[
    "fixed",
    "free",
    "roller_x",
    "roller_z",
    "displacement",
    "traction",
]
VALID_MECHANICAL_BC_TYPES: set[str] = {
    "fixed",
    "free",
    "roller_x",
    "roller_z",
    "displacement",
    "traction",
}

# Default mesh resolution cell spacings [m]
DEFAULT_MESH_DX: float = 0.02
DEFAULT_MESH_DZ: float = 0.02

# COMSOL Multiphysics–style mesh sensitivity presets ordered coarsest -> finest.
# Each value is the dimensionless target element-size ratio alpha_m = h_target / max(Lx, Lz).
MESH_PRESET_ORDER: tuple[str, ...] = (
    "extremely_coarse",
    "extra_coarse",
    "coarser",
    "coarse",
    "normal",
    "fine",
    "finer",
    "extra_fine",
    "extremely_fine",
)

MESH_SENSITIVITY_PRESETS: dict[str, float] = {
    "extremely_coarse": 1.0 / 6.0,
    "extra_coarse": 1.0 / 8.0,
    "coarser": 1.0 / 12.0,
    "coarse": 1.0 / 18.0,
    "normal": 1.0 / 28.0,
    "fine": 1.0 / 44.0,
    "finer": 1.0 / 64.0,
    "extra_fine": 1.0 / 96.0,
    "extremely_fine": 1.0 / 144.0,
}

VALID_MESH_SENSITIVITIES: set[str] = set(MESH_PRESET_ORDER) | {"resolution", "custom"}


@dataclass(frozen=True)
class MaterialConfig:
    """Thermophysical and optional linear thermoelastic material properties."""

    name: str
    thermal_conductivity: float  # k [W/(m*K)]
    density: float | None = None  # rho [kg/m^3]
    specific_heat: float | None = None  # cp [J/(kg*K)]
    youngs_modulus: float | None = None  # E [Pa]
    poissons_ratio: float | None = None  # nu [dimensionless]
    thermal_expansion: float | None = None  # alpha [1/K]


@dataclass(frozen=True)
class GeometryConfig:
    """Rectangular 2D plate dimensions in the XZ plane."""

    length_x: float  # Horizontal plate width Lx [m]
    length_z: float  # Total vertical plate height Lz [m]


@dataclass(frozen=True)
class BoundaryCondition:
    """Single edge boundary condition (Dirichlet or Neumann)."""

    type: BoundaryType
    value: float  # T_b [degC or K] for dirichlet; q_in [W/m^2] for neumann


@dataclass(frozen=True)
class MechanicalBoundaryCondition:
    """Single edge mechanical boundary condition.

    Supported types:
    - `fixed`: ux = 0, uz = 0
    - `free`: tx = 0, tz = 0 (zero traction)
    - `roller_x`: ux prescribed (default 0.0), z-direction traction tz prescribed (default 0.0)
    - `roller_z`: uz prescribed (default 0.0), x-direction traction tx prescribed (default 0.0)
    - `displacement`: prescribed ux and/or uz [m] (unconstrained component uses tx/tz)
    - `traction`: prescribed surface traction (tx, tz) [Pa]
    """

    type: MechanicalBCType
    ux: float | None = None
    uz: float | None = None
    tx: float = 0.0
    tz: float = 0.0


@dataclass(frozen=True)
class MechanicalBoundaryConditionsConfig:
    """Global mechanical boundary conditions on all four outer edges."""

    left: MechanicalBoundaryCondition
    right: MechanicalBoundaryCondition
    top: MechanicalBoundaryCondition
    bottom: MechanicalBoundaryCondition


@dataclass(frozen=True)
class PointConstraint:
    """Single-node displacement pin snapped to the nearest grid vertex."""

    x: float
    z: float
    ux: float | None = None
    uz: float | None = None


@dataclass(frozen=True)
class MechanicsConfig:
    """Coupled 2D linear thermoelasticity configuration."""

    boundary_conditions: MechanicalBoundaryConditionsConfig
    enabled: bool = True
    model: MechanicalModel = "plane_stress"
    reference_temperature: float = 20.0
    point_constraints: tuple[PointConstraint, ...] = ()
    deformation_scale: float | None = None


@dataclass(frozen=True)
class PlateLayerConfig:
    """Single horizontal plate layer within a vertically stacked composite domain.

    Plates are ordered bottom-to-top along the +z axis from z = 0 to z = Lz.
    """

    name: str
    material: MaterialConfig
    length_z: float  # Plate vertical thickness H_m [m]
    uniform_q: float = 0.0  # Layer-specific volumetric heat generation [W/m^3]
    left_bc: BoundaryCondition | None = None  # Optional left-edge thermal BC override
    right_bc: BoundaryCondition | None = None  # Optional right-edge thermal BC override
    left_mech_bc: MechanicalBoundaryCondition | None = None  # Optional left mechanical BC
    right_mech_bc: MechanicalBoundaryCondition | None = None  # Optional right mechanical BC


@dataclass(frozen=True)
class GridConfig:
    """Resolved structured grid node counts, mesh mode, and per-layer z intervals."""

    nx: int  # Number of nodes along x (>= 3)
    nz: int  # Number of nodes along z (>= 3)
    sensitivity: str = "resolution"  # "resolution", COMSOL preset name, or "custom"
    target_dx: float | None = None  # Configured target horizontal spacing dx [m]
    target_dz: float | None = None  # Configured target vertical spacing dz [m]
    layer_intervals_z: tuple[int, ...] = ()  # Exact z-interval count per stacked plate


@dataclass(frozen=True)
class GaussianSource:
    """Localized 2D Gaussian volumetric heat source in the XZ plane.

    Contribution to the heat source field Q(x, z):

    $$Q_g(x, z) = A_g \\exp\\!\\left( -\\frac{(x - x_0)^2 + (z - z_0)^2}{2 \\sigma^2} \\right) \\tag{1}$$

    where:
    - $Q_g(x, z)$ is the volumetric heat generation rate [W/m^3],
    - $A_g$ (`amplitude`) is the peak volumetric heat generation [W/m^3],
    - $x, z$ are the horizontal and vertical spatial coordinates [m],
    - $x_0, z_0$ (`x0`, `z0`) are the source center coordinates [m],
    - $\\sigma$ (`sigma`) is the Gaussian spread radius [m].
    """

    x0: float
    z0: float
    amplitude: float
    sigma: float


@dataclass(frozen=True)
class HeatSourceConfig:
    """Internal volumetric heat generation configuration."""

    uniform_q: float = 0.0  # Global uniform Q0 [W/m^3]
    gaussian_sources: tuple[GaussianSource, ...] = ()


@dataclass(frozen=True)
class BoundaryConditionsConfig:
    """Global boundary conditions on all four edges of the rectangular plate stack."""

    left: BoundaryCondition
    right: BoundaryCondition
    top: BoundaryCondition
    bottom: BoundaryCondition


@dataclass(frozen=True)
class OutputConfig:
    """Output persistence settings controlled by `save_results`."""

    save_results: bool = False
    result_dir: str = "result"
    run_name: str = "default"
    save_solution: bool = True
    save_figures: bool = True


@dataclass(frozen=True)
class VisualizationConfig:
    """Plot styling, rendering, and selectable cross-section options."""

    temperature_unit: str = "°C"
    colormap: str = "inferno"
    contour_levels: int = 20
    quiver_stride: int = 5
    figure_dpi: int = 120
    cross_section_x: tuple[float, ...] | None = None  # Vertical slice x-locations [m] (None -> Lx/2)
    cross_section_z: tuple[float, ...] | None = None  # Horizontal slice z-locations [m] (None -> Lz/2)


@dataclass(frozen=True)
class SimulationConfig:
    """Top-level immutable simulation configuration."""

    material: MaterialConfig
    geometry: GeometryConfig
    grid: GridConfig
    heat_source: HeatSourceConfig
    boundary_conditions: BoundaryConditionsConfig
    output: OutputConfig
    visualization: VisualizationConfig
    plates: tuple[PlateLayerConfig, ...] = ()
    mechanics: MechanicsConfig | None = None
    source_path: Path | None = None

    @property
    def has_mechanics(self) -> bool:
        """True when coupled thermoelastic deformation solving is enabled."""
        return self.mechanics is not None and self.mechanics.enabled

    @property
    def resolved_plates(self) -> tuple[PlateLayerConfig, ...]:
        """Return the ordered bottom-to-top plate layers (1 entry for single-material)."""
        if self.plates:
            return self.plates
        return (
            PlateLayerConfig(
                name=self.material.name,
                material=self.material,
                length_z=self.geometry.length_z,
            ),
        )

    @property
    def is_multimaterial(self) -> bool:
        """True when the configuration stacks two or more plates vertically along z."""
        return len(self.resolved_plates) > 1


def _require_mapping(data: Any, section_name: str) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError(f"Config section '{section_name}' must be a mapping.")
    return data


def _require_finite_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"'{field_name}' must be a finite number, got {value!r}.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"'{field_name}' must be finite, got {value!r}.")
    return result


def _require_positive_float(value: Any, field_name: str) -> float:
    result = _require_finite_float(value, field_name)
    if result <= 0.0:
        raise ValueError(f"'{field_name}' must be > 0, got {result}.")
    return result


def _require_int(value: Any, field_name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"'{field_name}' must be an integer, got {value!r}.")
    if value < minimum:
        raise ValueError(f"'{field_name}' must be >= {minimum}, got {value}.")
    return value


def _require_bool(value: Any, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"'{field_name}' must be a boolean (true/false), got {value!r}.")
    return value


def _require_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"'{field_name}' must be a non-empty string, got {value!r}.")
    return value.strip()


def _resolve_material_ref(
    mat_ref: str,
    source_path: Path | None = None,
) -> tuple[dict[str, Any], Path]:
    """Resolve a material reference string (e.g. 'mat_aluminum_6061') to its YAML dict and path."""
    ref = mat_ref.strip()
    if not ref:
        raise ValueError("Material reference string cannot be empty.")
    filename = ref if ref.endswith(".yaml") else f"{ref}.yaml"

    candidates: list[Path] = []
    if source_path is not None:
        base = Path(source_path).resolve().parent
        candidates.append(base / "materials" / filename)
        candidates.append(base / filename)
    repo_materials = Path(__file__).resolve().parent.parent / "configs" / "materials" / filename
    if repo_materials not in candidates:
        candidates.append(repo_materials)

    mat_path = next((p for p in candidates if p.is_file()), None)
    if mat_path is None:
        searched = ", ".join(str(p) for p in candidates)
        raise FileNotFoundError(f"Material config '{mat_ref}' not found (searched: {searched}).")

    with mat_path.open("r", encoding="utf-8") as handle:
        mat_doc = yaml.safe_load(handle)
    if not isinstance(mat_doc, dict) or "material" not in mat_doc:
        raise ValueError(f"Material config '{mat_path}' must contain a top-level 'material' mapping.")
    return mat_doc, mat_path


def _parse_material(
    raw: Any,
    section_name: str,
    source_path: Path | None = None,
) -> MaterialConfig:
    if isinstance(raw, str):
        mat_doc, _ = _resolve_material_ref(raw, source_path=source_path)
        raw = mat_doc["material"]
    mat_raw = _require_mapping(raw, section_name)
    mat_name = _require_non_empty_str(mat_raw.get("name", "Unnamed Material"), f"{section_name}.name")
    k = _require_positive_float(
        mat_raw.get("thermal_conductivity"), f"{section_name}.thermal_conductivity"
    )
    density = (
        _require_positive_float(mat_raw["density"], f"{section_name}.density")
        if mat_raw.get("density") is not None
        else None
    )
    specific_heat = (
        _require_positive_float(mat_raw["specific_heat"], f"{section_name}.specific_heat")
        if mat_raw.get("specific_heat") is not None
        else None
    )
    youngs_modulus = (
        _require_positive_float(mat_raw["youngs_modulus"], f"{section_name}.youngs_modulus")
        if mat_raw.get("youngs_modulus") is not None
        else None
    )
    poissons_ratio: float | None = None
    if mat_raw.get("poissons_ratio") is not None:
        nu = _require_finite_float(mat_raw["poissons_ratio"], f"{section_name}.poissons_ratio")
        if nu <= -1.0 or nu >= 0.5:
            raise ValueError(
                f"'{section_name}.poissons_ratio' must satisfy -1.0 < nu < 0.5, got {nu}."
            )
        poissons_ratio = nu
    thermal_expansion: float | None = None
    if mat_raw.get("thermal_expansion") is not None:
        alpha = _require_finite_float(
            mat_raw["thermal_expansion"], f"{section_name}.thermal_expansion"
        )
        if alpha < 0.0:
            raise ValueError(
                f"'{section_name}.thermal_expansion' must be >= 0, got {alpha}."
            )
        thermal_expansion = alpha

    return MaterialConfig(
        name=mat_name,
        thermal_conductivity=k,
        density=density,
        specific_heat=specific_heat,
        youngs_modulus=youngs_modulus,
        poissons_ratio=poissons_ratio,
        thermal_expansion=thermal_expansion,
    )


def _parse_mechanical_boundary_condition(
    raw: Any, section_name: str
) -> MechanicalBoundaryCondition:
    section = _require_mapping(raw, section_name)
    bc_type_raw = section.get("type")
    if not isinstance(bc_type_raw, str):
        raise ValueError(f"'{section_name}.type' must be a string, got {bc_type_raw!r}.")
    bc_type = bc_type_raw.strip().lower()
    if bc_type not in VALID_MECHANICAL_BC_TYPES:
        raise ValueError(
            f"'{section_name}.type' must be one of "
            f"{sorted(VALID_MECHANICAL_BC_TYPES)}, got {bc_type_raw!r}."
        )

    if bc_type == "fixed":
        return MechanicalBoundaryCondition(type="fixed", ux=0.0, uz=0.0, tx=0.0, tz=0.0)
    if bc_type == "free":
        return MechanicalBoundaryCondition(type="free", ux=None, uz=None, tx=0.0, tz=0.0)
    if bc_type == "roller_x":
        ux = _require_finite_float(section.get("ux", 0.0), f"{section_name}.ux")
        tz = _require_finite_float(section.get("tz", 0.0), f"{section_name}.tz")
        return MechanicalBoundaryCondition(type="roller_x", ux=ux, uz=None, tx=0.0, tz=tz)
    if bc_type == "roller_z":
        uz = _require_finite_float(section.get("uz", 0.0), f"{section_name}.uz")
        tx = _require_finite_float(section.get("tx", 0.0), f"{section_name}.tx")
        return MechanicalBoundaryCondition(type="roller_z", ux=None, uz=uz, tx=tx, tz=0.0)
    if bc_type == "displacement":
        ux = (
            _require_finite_float(section["ux"], f"{section_name}.ux")
            if section.get("ux") is not None
            else None
        )
        uz = (
            _require_finite_float(section["uz"], f"{section_name}.uz")
            if section.get("uz") is not None
            else None
        )
        if ux is None and uz is None:
            raise ValueError(
                f"'{section_name}' with type 'displacement' must specify 'ux' and/or 'uz'."
            )
        tx = _require_finite_float(section.get("tx", 0.0), f"{section_name}.tx")
        tz = _require_finite_float(section.get("tz", 0.0), f"{section_name}.tz")
        return MechanicalBoundaryCondition(type="displacement", ux=ux, uz=uz, tx=tx, tz=tz)

    # traction
    tx = _require_finite_float(section.get("tx", 0.0), f"{section_name}.tx")
    tz = _require_finite_float(section.get("tz", 0.0), f"{section_name}.tz")
    return MechanicalBoundaryCondition(type="traction", ux=None, uz=None, tx=tx, tz=tz)


def _parse_point_constraint(
    raw: Any, section_name: str, length_x: float, length_z: float
) -> PointConstraint:
    section = _require_mapping(raw, section_name)
    x = _require_finite_float(section.get("x"), f"{section_name}.x")
    z = _require_finite_float(section.get("z"), f"{section_name}.z")
    if x < 0.0 or x > length_x:
        raise ValueError(f"'{section_name}.x' must lie within [0, {length_x}], got {x}.")
    if z < 0.0 or z > length_z:
        raise ValueError(f"'{section_name}.z' must lie within [0, {length_z}], got {z}.")
    ux = (
        _require_finite_float(section["ux"], f"{section_name}.ux")
        if section.get("ux") is not None
        else None
    )
    uz = (
        _require_finite_float(section["uz"], f"{section_name}.uz")
        if section.get("uz") is not None
        else None
    )
    if ux is None and uz is None:
        raise ValueError(f"'{section_name}' must prescribe at least one of 'ux' or 'uz'.")
    return PointConstraint(x=x, z=z, ux=ux, uz=uz)


def _parse_boundary_condition(raw: Any, edge_name: str) -> BoundaryCondition:
    section = _require_mapping(raw, f"boundary_conditions.{edge_name}")
    bc_type_raw = section.get("type")
    if not isinstance(bc_type_raw, str):
        raise ValueError(
            f"'boundary_conditions.{edge_name}.type' must be a string, got {bc_type_raw!r}."
        )
    bc_type = bc_type_raw.strip().lower()
    if bc_type not in VALID_BOUNDARY_TYPES:
        raise ValueError(
            f"'boundary_conditions.{edge_name}.type' must be one of "
            f"{sorted(VALID_BOUNDARY_TYPES)}, got {bc_type_raw!r}."
        )
    value = _require_finite_float(section.get("value"), f"boundary_conditions.{edge_name}.value")
    return BoundaryCondition(type=bc_type, value=value)  # type: ignore[arg-type]


def _parse_cross_section_coords(
    raw: Any,
    field_name: str,
    max_length: float,
) -> tuple[float, ...] | None:
    """Parse optional cross-section coordinate(s) in meters within [0, max_length]."""
    if raw is None:
        return None
    if isinstance(raw, (list, tuple)):
        if len(raw) == 0:
            raise ValueError(
                f"'{field_name}' must be null, a number, or a non-empty list of numbers."
            )
        coords: list[float] = []
        for idx, item in enumerate(raw):
            val = _require_finite_float(item, f"{field_name}[{idx}]")
            if val < 0.0 or val > max_length:
                raise ValueError(
                    f"'{field_name}[{idx}]' must lie within [0, {max_length}], got {val}."
                )
            coords.append(val)
        return tuple(coords)

    val = _require_finite_float(raw, field_name)
    if val < 0.0 or val > max_length:
        raise ValueError(f"'{field_name}' must lie within [0, {max_length}], got {val}.")
    return (val,)


def _allocate_custom_layer_intervals(
    total_intervals: int,
    layer_heights: Sequence[float],
) -> tuple[int, ...]:
    """Allocate `total_intervals` proportionally across layers (>= 2 intervals per layer)."""
    n_layers = len(layer_heights)
    if n_layers <= 1:
        return (total_intervals,)
    min_required = 2 * n_layers
    if total_intervals < min_required:
        raise ValueError(
            f"Custom grid requires at least {min_required + 1} nodes along z for "
            f"{n_layers} stacked plates, got {total_intervals + 1}."
        )
    remaining = total_intervals - min_required
    total_h = sum(layer_heights)
    raw_extra = [remaining * (h / total_h) for h in layer_heights]
    floors = [int(math.floor(val)) for val in raw_extra]
    leftover = remaining - sum(floors)
    order = sorted(
        range(n_layers),
        key=lambda idx: (raw_extra[idx] - floors[idx], layer_heights[idx]),
        reverse=True,
    )
    for idx in order[:leftover]:
        floors[idx] += 1
    return tuple(2 + extra for extra in floors)


def resolve_mesh_resolution(
    dx: float,
    dz: float,
    geometry: GeometryConfig,
    plates: Sequence[PlateLayerConfig] = (),
) -> GridConfig:
    """Resolve target mesh cell spacings (dx, dz) into an interface-aligned grid.

    Each plate layer $m$ of vertical thickness $H_m$ receives an integer number of
    uniform intervals $n_{\\text{int}, z, m} = \\max(2, \\operatorname{round}(H_m / \\Delta z))$
    so every internal plate interface lies on an exact grid node.
    """
    target_dx = _require_positive_float(dx, "mesh.dx")
    target_dz = _require_positive_float(dz, "mesh.dz")

    n_int_x = max(2, int(round(geometry.length_x / target_dx)))
    layer_heights = [p.length_z for p in plates] if plates else [geometry.length_z]
    layer_intervals = tuple(max(2, int(round(h / target_dz))) for h in layer_heights)

    return GridConfig(
        nx=n_int_x + 1,
        nz=sum(layer_intervals) + 1,
        sensitivity="resolution",
        target_dx=target_dx,
        target_dz=target_dz,
        layer_intervals_z=layer_intervals,
    )


def resolve_mesh_grid(
    sensitivity: str,
    geometry: GeometryConfig,
    nx: int | None = None,
    nz: int | None = None,
    dx: float | None = None,
    dz: float | None = None,
    plates: Sequence[PlateLayerConfig] = (),
) -> GridConfig:
    """Resolve mesh settings (`resolution`, COMSOL preset, or `custom`) into a `GridConfig`.

    For COMSOL presets, interval counts along x and within each plate along z are rounded
    up to even integers (>= 2) so that nodal counts are odd and every plate midpoint and
    interface coincides with an exact grid node.
    """
    if not isinstance(sensitivity, str):
        raise ValueError(f"'mesh.sensitivity' must be a string, got {sensitivity!r}.")
    key = sensitivity.strip().lower().replace(" ", "_").replace("-", "_")
    if key not in VALID_MESH_SENSITIVITIES:
        raise ValueError(
            f"'mesh.sensitivity' must be one of "
            f"{list(MESH_PRESET_ORDER) + ['resolution', 'custom']}, got {sensitivity!r}."
        )

    layer_heights = [p.length_z for p in plates] if plates else [geometry.length_z]

    if key == "resolution":
        resolved_dx = DEFAULT_MESH_DX if dx is None else dx
        resolved_dz = DEFAULT_MESH_DZ if dz is None else dz
        return resolve_mesh_resolution(resolved_dx, resolved_dz, geometry, plates=plates)

    if key == "custom":
        resolved_nx = _require_int(nx, "mesh.nx", minimum=3)
        min_nz = max(3, 2 * len(layer_heights) + 1)
        resolved_nz = _require_int(nz, "mesh.nz", minimum=min_nz)
        layer_intervals = _allocate_custom_layer_intervals(resolved_nz - 1, layer_heights)
        return GridConfig(
            nx=resolved_nx,
            nz=resolved_nz,
            sensitivity="custom",
            layer_intervals_z=layer_intervals,
        )

    alpha = MESH_SENSITIVITY_PRESETS[key]
    l_char = max(geometry.length_x, geometry.length_z)
    h_target = alpha * l_char

    # Round interval counts up to even integers (>= 2) -> odd node counts (>= 3)
    n_int_x = max(2, 2 * math.ceil(geometry.length_x / (2.0 * h_target) - 1e-12))
    layer_intervals = tuple(
        max(2, 2 * math.ceil(h / (2.0 * h_target) - 1e-12)) for h in layer_heights
    )
    return GridConfig(
        nx=n_int_x + 1,
        nz=sum(layer_intervals) + 1,
        sensitivity=key,
        layer_intervals_z=layer_intervals,
    )


def _summarize_composite_material(plates: Sequence[PlateLayerConfig]) -> MaterialConfig:
    """Build a summary MaterialConfig for a multi-material vertical plate stack."""
    if len(plates) == 1:
        return plates[0].material

    unique_names: list[str] = []
    for plate in plates:
        if plate.material.name not in unique_names:
            unique_names.append(plate.material.name)
    total_z = sum(p.length_z for p in plates)
    series_r = sum(p.length_z / p.material.thermal_conductivity for p in plates)
    k_eff = total_z / series_r

    densities = [p.material.density for p in plates]
    density_eff = (
        sum(p.length_z * d for p, d in zip(plates, densities) if d is not None) / total_z
        if all(d is not None for d in densities)
        else None
    )
    cps = [p.material.specific_heat for p in plates]
    cp_eff = (
        sum(p.length_z * cp for p, cp in zip(plates, cps) if cp is not None) / total_z
        if all(cp is not None for cp in cps)
        else None
    )
    youngs = [p.material.youngs_modulus for p in plates]
    e_eff = (
        sum(p.length_z * e for p, e in zip(plates, youngs) if e is not None) / total_z
        if all(e is not None for e in youngs)
        else None
    )
    nus = [p.material.poissons_ratio for p in plates]
    nu_eff = (
        sum(p.length_z * nu for p, nu in zip(plates, nus) if nu is not None) / total_z
        if all(nu is not None for nu in nus)
        else None
    )
    alphas = [p.material.thermal_expansion for p in plates]
    alpha_eff = (
        sum(p.length_z * a for p, a in zip(plates, alphas) if a is not None) / total_z
        if all(a is not None for a in alphas)
        else None
    )
    return MaterialConfig(
        name=f"Composite ({' / '.join(unique_names)})",
        thermal_conductivity=k_eff,
        density=density_eff,
        specific_heat=cp_eff,
        youngs_modulus=e_eff,
        poissons_ratio=nu_eff,
        thermal_expansion=alpha_eff,
    )


def parse_config(raw: dict[str, Any], source_path: Path | None = None) -> SimulationConfig:
    """Validate and convert a raw YAML dictionary into a `SimulationConfig`."""
    root = _require_mapping(raw, "root")

    # Geometry & Material / Stacked Plates
    geom_raw = _require_mapping(root.get("geometry"), "geometry")
    length_x = _require_positive_float(geom_raw.get("length_x"), "geometry.length_x")

    plates: list[PlateLayerConfig] = []
    if "plates" in root and root["plates"] is not None:
        raw_plates = root["plates"]
        if not isinstance(raw_plates, list) or len(raw_plates) == 0:
            raise ValueError("Config section 'plates' must be a non-empty list of plate definitions.")
        for idx, p_raw in enumerate(raw_plates):
            p_map = _require_mapping(p_raw, f"plates[{idx}]")
            p_mat = _parse_material(
                p_map.get("material"), f"plates[{idx}].material", source_path=source_path
            )
            p_name = _require_non_empty_str(
                p_map.get("name", f"Plate {idx + 1} ({p_mat.name})"),
                f"plates[{idx}].name",
            )
            p_len_z = _require_positive_float(p_map.get("length_z"), f"plates[{idx}].length_z")
            p_q = _require_finite_float(p_map.get("uniform_q", 0.0), f"plates[{idx}].uniform_q")

            p_left_bc: BoundaryCondition | None = None
            p_right_bc: BoundaryCondition | None = None
            if p_map.get("boundary_conditions") is not None:
                p_bc_map = _require_mapping(
                    p_map["boundary_conditions"], f"plates[{idx}].boundary_conditions"
                )
                unsupported = set(p_bc_map.keys()) - {"left", "right"}
                if unsupported:
                    raise ValueError(
                        f"Per-plate boundary conditions only support 'left' and 'right', "
                        f"got unsupported keys {sorted(unsupported)} in plates[{idx}]."
                    )
                if "left" in p_bc_map and p_bc_map["left"] is not None:
                    p_left_bc = _parse_boundary_condition(
                        p_bc_map["left"], f"plates[{idx}].left"
                    )
                if "right" in p_bc_map and p_bc_map["right"] is not None:
                    p_right_bc = _parse_boundary_condition(
                        p_bc_map["right"], f"plates[{idx}].right"
                    )

            p_left_mech_bc: MechanicalBoundaryCondition | None = None
            p_right_mech_bc: MechanicalBoundaryCondition | None = None
            if p_map.get("mechanical_boundary_conditions") is not None:
                p_mbc_map = _require_mapping(
                    p_map["mechanical_boundary_conditions"],
                    f"plates[{idx}].mechanical_boundary_conditions",
                )
                unsupported_m = set(p_mbc_map.keys()) - {"left", "right"}
                if unsupported_m:
                    raise ValueError(
                        f"Per-plate mechanical boundary conditions only support 'left' and 'right', "
                        f"got unsupported keys {sorted(unsupported_m)} in plates[{idx}]."
                    )
                if "left" in p_mbc_map and p_mbc_map["left"] is not None:
                    p_left_mech_bc = _parse_mechanical_boundary_condition(
                        p_mbc_map["left"],
                        f"plates[{idx}].mechanical_boundary_conditions.left",
                    )
                if "right" in p_mbc_map and p_mbc_map["right"] is not None:
                    p_right_mech_bc = _parse_mechanical_boundary_condition(
                        p_mbc_map["right"],
                        f"plates[{idx}].mechanical_boundary_conditions.right",
                    )

            plates.append(
                PlateLayerConfig(
                    name=p_name,
                    material=p_mat,
                    length_z=p_len_z,
                    uniform_q=p_q,
                    left_bc=p_left_bc,
                    right_bc=p_right_bc,
                    left_mech_bc=p_left_mech_bc,
                    right_mech_bc=p_right_mech_bc,
                )
            )

        total_z = sum(p.length_z for p in plates)
        if geom_raw.get("length_z") is not None:
            declared_z = _require_positive_float(geom_raw.get("length_z"), "geometry.length_z")
            if not math.isclose(declared_z, total_z, rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError(
                    f"'geometry.length_z' ({declared_z}) must equal the sum of plate thicknesses "
                    f"({total_z})."
                )
        length_z = total_z
        material = _summarize_composite_material(plates)
    else:
        material = _parse_material(root.get("material"), "material", source_path=source_path)
        length_z = _require_positive_float(geom_raw.get("length_z"), "geometry.length_z")
        plates = [
            PlateLayerConfig(
                name=material.name,
                material=material,
                length_z=length_z,
            )
        ]

    geometry = GeometryConfig(length_x=length_x, length_z=length_z)
    plates_tuple = tuple(plates)

    # Mesh / Grid (defaults to resolution mode via dx & dz; also supports COMSOL presets & custom)
    if "mesh" in root and root["mesh"] is not None:
        mesh_raw = _require_mapping(root["mesh"], "mesh")
        has_dx = mesh_raw.get("dx") is not None
        has_dz = mesh_raw.get("dz") is not None
        sensitivity = mesh_raw.get("sensitivity")

        if has_dx or has_dz:
            if not (has_dx and has_dz):
                raise ValueError(
                    "Config section 'mesh' requires both 'dx' and 'dz' when specifying mesh resolution."
                )
            if sensitivity is not None:
                sens_key = str(sensitivity).strip().lower().replace(" ", "_").replace("-", "_")
                if sens_key != "resolution":
                    raise ValueError(
                        "Config section 'mesh' cannot combine 'dx'/'dz' with a non-'resolution' "
                        f"sensitivity preset ({sensitivity!r})."
                    )
            grid = resolve_mesh_resolution(
                dx=mesh_raw["dx"],
                dz=mesh_raw["dz"],
                geometry=geometry,
                plates=plates_tuple,
            )
        elif sensitivity is not None:
            grid = resolve_mesh_grid(
                sensitivity=sensitivity,
                geometry=geometry,
                nx=mesh_raw.get("nx"),
                nz=mesh_raw.get("nz"),
                dx=mesh_raw.get("dx"),
                dz=mesh_raw.get("dz"),
                plates=plates_tuple,
            )
        elif mesh_raw.get("nx") is not None or mesh_raw.get("nz") is not None:
            grid = resolve_mesh_grid(
                sensitivity="custom",
                geometry=geometry,
                nx=mesh_raw.get("nx"),
                nz=mesh_raw.get("nz"),
                plates=plates_tuple,
            )
        else:
            grid = resolve_mesh_resolution(
                dx=DEFAULT_MESH_DX,
                dz=DEFAULT_MESH_DZ,
                geometry=geometry,
                plates=plates_tuple,
            )
    elif "grid" in root and root["grid"] is not None:
        grid_raw = _require_mapping(root["grid"], "grid")
        if grid_raw.get("dx") is not None or grid_raw.get("dz") is not None:
            if not (grid_raw.get("dx") is not None and grid_raw.get("dz") is not None):
                raise ValueError(
                    "Config section 'grid' requires both 'dx' and 'dz' when specifying mesh resolution."
                )
            grid = resolve_mesh_resolution(
                dx=grid_raw["dx"],
                dz=grid_raw["dz"],
                geometry=geometry,
                plates=plates_tuple,
            )
        elif grid_raw.get("sensitivity") is not None:
            grid = resolve_mesh_grid(
                sensitivity=grid_raw["sensitivity"],
                geometry=geometry,
                nx=grid_raw.get("nx"),
                nz=grid_raw.get("nz"),
                plates=plates_tuple,
            )
        else:
            grid = resolve_mesh_grid(
                sensitivity="custom",
                geometry=geometry,
                nx=grid_raw.get("nx"),
                nz=grid_raw.get("nz"),
                plates=plates_tuple,
            )
    else:
        grid = resolve_mesh_resolution(
            dx=DEFAULT_MESH_DX,
            dz=DEFAULT_MESH_DZ,
            geometry=geometry,
            plates=plates_tuple,
        )

    # Heat source (optional section)
    hs_raw = root.get("heat_source") or {}
    hs_map = _require_mapping(hs_raw, "heat_source")
    uniform_q = _require_finite_float(hs_map.get("uniform_q", 0.0), "heat_source.uniform_q")
    raw_gaussians = hs_map.get("gaussian_sources") or []
    if not isinstance(raw_gaussians, list):
        raise ValueError("'heat_source.gaussian_sources' must be a list.")
    gaussians: list[GaussianSource] = []
    for idx, g_raw in enumerate(raw_gaussians):
        g_map = _require_mapping(g_raw, f"heat_source.gaussian_sources[{idx}]")
        gaussians.append(
            GaussianSource(
                x0=_require_finite_float(g_map.get("x0"), f"heat_source.gaussian_sources[{idx}].x0"),
                z0=_require_finite_float(g_map.get("z0"), f"heat_source.gaussian_sources[{idx}].z0"),
                amplitude=_require_finite_float(
                    g_map.get("amplitude"), f"heat_source.gaussian_sources[{idx}].amplitude"
                ),
                sigma=_require_positive_float(
                    g_map.get("sigma"), f"heat_source.gaussian_sources[{idx}].sigma"
                ),
            )
        )
    heat_source = HeatSourceConfig(uniform_q=uniform_q, gaussian_sources=tuple(gaussians))

    # Boundary conditions
    bc_raw = _require_mapping(root.get("boundary_conditions"), "boundary_conditions")
    boundary_conditions = BoundaryConditionsConfig(
        left=_parse_boundary_condition(bc_raw.get("left"), "left"),
        right=_parse_boundary_condition(bc_raw.get("right"), "right"),
        top=_parse_boundary_condition(bc_raw.get("top"), "top"),
        bottom=_parse_boundary_condition(bc_raw.get("bottom"), "bottom"),
    )

    # Ensure at least one active boundary segment is Dirichlet
    active_bcs: list[BoundaryCondition] = [boundary_conditions.top, boundary_conditions.bottom]
    for plate in plates_tuple:
        active_bcs.append(plate.left_bc if plate.left_bc is not None else boundary_conditions.left)
        active_bcs.append(plate.right_bc if plate.right_bc is not None else boundary_conditions.right)
    if not any(edge.type == "dirichlet" for edge in active_bcs):
        raise ValueError(
            "At least one boundary edge (or per-plate side edge) must use 'dirichlet' to "
            "guarantee a unique steady-state temperature solution (all-Neumann systems are singular)."
        )

    # Output flags (optional section)
    out_raw = root.get("output") or {}
    out_map = _require_mapping(out_raw, "output")
    output = OutputConfig(
        save_results=_require_bool(out_map.get("save_results", False), "output.save_results"),
        result_dir=_require_non_empty_str(out_map.get("result_dir", "result"), "output.result_dir"),
        run_name=_require_non_empty_str(out_map.get("run_name", "default"), "output.run_name"),
        save_solution=_require_bool(out_map.get("save_solution", True), "output.save_solution"),
        save_figures=_require_bool(out_map.get("save_figures", True), "output.save_figures"),
    )

    # Visualization (optional section)
    viz_raw = root.get("visualization") or {}
    viz_map = _require_mapping(viz_raw, "visualization")
    visualization = VisualizationConfig(
        temperature_unit=_require_non_empty_str(
            viz_map.get("temperature_unit", "°C"), "visualization.temperature_unit"
        ),
        colormap=_require_non_empty_str(
            viz_map.get("colormap", "inferno"), "visualization.colormap"
        ),
        contour_levels=_require_int(
            viz_map.get("contour_levels", 20), "visualization.contour_levels", minimum=2
        ),
        quiver_stride=_require_int(
            viz_map.get("quiver_stride", 5), "visualization.quiver_stride", minimum=1
        ),
        figure_dpi=_require_int(
            viz_map.get("figure_dpi", 120), "visualization.figure_dpi", minimum=50
        ),
        cross_section_x=_parse_cross_section_coords(
            viz_map.get("cross_section_x"), "visualization.cross_section_x", length_x
        ),
        cross_section_z=_parse_cross_section_coords(
            viz_map.get("cross_section_z"), "visualization.cross_section_z", length_z
        ),
    )

    # Mechanics (optional section for coupled thermoelasticity)
    mechanics: MechanicsConfig | None = None
    if root.get("mechanics") is not None:
        mech_raw = _require_mapping(root["mechanics"], "mechanics")
        mech_enabled = _require_bool(mech_raw.get("enabled", True), "mechanics.enabled")
        if mech_enabled:
            for idx, plate in enumerate(plates_tuple):
                if (
                    plate.material.youngs_modulus is None
                    or plate.material.poissons_ratio is None
                    or plate.material.thermal_expansion is None
                ):
                    raise ValueError(
                        f"Plate '{plate.name}' (index {idx}) must define 'youngs_modulus', "
                        "'poissons_ratio', and 'thermal_expansion' when mechanics is enabled."
                    )

            model_raw = mech_raw.get("model", "plane_stress")
            if not isinstance(model_raw, str):
                raise ValueError(f"'mechanics.model' must be a string, got {model_raw!r}.")
            model_key = model_raw.strip().lower().replace("-", "_").replace(" ", "_")
            if model_key not in VALID_MECHANICAL_MODELS:
                raise ValueError(
                    f"'mechanics.model' must be one of {sorted(VALID_MECHANICAL_MODELS)}, "
                    f"got {model_raw!r}."
                )

            t_ref = _require_finite_float(
                mech_raw.get("reference_temperature", 20.0),
                "mechanics.reference_temperature",
            )
            def_scale = (
                _require_positive_float(
                    mech_raw["deformation_scale"], "mechanics.deformation_scale"
                )
                if mech_raw.get("deformation_scale") is not None
                else None
            )

            mbc_raw = _require_mapping(
                mech_raw.get("boundary_conditions"), "mechanics.boundary_conditions"
            )
            mech_bcs = MechanicalBoundaryConditionsConfig(
                left=_parse_mechanical_boundary_condition(
                    mbc_raw.get("left"), "mechanics.boundary_conditions.left"
                ),
                right=_parse_mechanical_boundary_condition(
                    mbc_raw.get("right"), "mechanics.boundary_conditions.right"
                ),
                top=_parse_mechanical_boundary_condition(
                    mbc_raw.get("top"), "mechanics.boundary_conditions.top"
                ),
                bottom=_parse_mechanical_boundary_condition(
                    mbc_raw.get("bottom"), "mechanics.boundary_conditions.bottom"
                ),
            )

            raw_pts = mech_raw.get("point_constraints") or []
            if not isinstance(raw_pts, list):
                raise ValueError("'mechanics.point_constraints' must be a list.")
            point_constraints = tuple(
                _parse_point_constraint(
                    pt_raw,
                    f"mechanics.point_constraints[{idx}]",
                    length_x,
                    length_z,
                )
                for idx, pt_raw in enumerate(raw_pts)
            )

            # Verify both ux and uz have at least one kinematic constraint to block rigid-body modes
            active_mbcs: list[MechanicalBoundaryCondition] = [mech_bcs.top, mech_bcs.bottom]
            for plate in plates_tuple:
                active_mbcs.append(
                    plate.left_mech_bc if plate.left_mech_bc is not None else mech_bcs.left
                )
                active_mbcs.append(
                    plate.right_mech_bc if plate.right_mech_bc is not None else mech_bcs.right
                )
            has_ux_pin = any(m.ux is not None for m in active_mbcs) or any(
                pt.ux is not None for pt in point_constraints
            )
            has_uz_pin = any(m.uz is not None for m in active_mbcs) or any(
                pt.uz is not None for pt in point_constraints
            )
            if not (has_ux_pin and has_uz_pin):
                raise ValueError(
                    "Mechanical boundary conditions are under-constrained: at least one constraint "
                    "on ux and one constraint on uz must be active across edges, per-plate overrides, "
                    "or point_constraints to prevent rigid-body motion."
                )

            mechanics = MechanicsConfig(
                enabled=True,
                model=model_key,  # type: ignore[arg-type]
                reference_temperature=t_ref,
                boundary_conditions=mech_bcs,
                point_constraints=point_constraints,
                deformation_scale=def_scale,
            )

    return SimulationConfig(
        material=material,
        geometry=geometry,
        grid=grid,
        heat_source=heat_source,
        boundary_conditions=boundary_conditions,
        output=output,
        visualization=visualization,
        plates=plates_tuple,
        mechanics=mechanics,
        source_path=source_path,
    )


def load_config(path: str | Path) -> SimulationConfig:
    """Load and validate a simulation configuration from a YAML file."""
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    if raw is None:
        raise ValueError(f"Configuration file is empty: {config_path}")

    return parse_config(raw, source_path=config_path.resolve())


def load_mechanical_config(path: str | Path) -> dict[str, Any]:
    """Load a pure-mechanical 1D/2D YAML config and resolve its referenced `mat_*.yaml` file."""
    config_path = Path(path).resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        sim_cfg = yaml.safe_load(handle)
    if not isinstance(sim_cfg, dict):
        raise ValueError(f"Configuration file must contain a YAML mapping: {config_path}")

    mat_ref = sim_cfg.get("material")
    if isinstance(mat_ref, str):
        mat_doc, mat_path = _resolve_material_ref(mat_ref, source_path=config_path)
        sim_cfg["material"] = mat_doc["material"]
        if "geometry" not in sim_cfg and "geometry" in mat_doc:
            sim_cfg["geometry"] = mat_doc["geometry"]
        sim_cfg["_material_path"] = mat_path
    else:
        sim_cfg["_material_path"] = config_path

    sim_cfg["_source_path"] = config_path
    return sim_cfg


def with_save_results(config: SimulationConfig, save_results: bool) -> SimulationConfig:
    """Return a copy of `config` with `output.save_results` overridden."""
    flag = _require_bool(save_results, "save_results")
    return replace(config, output=replace(config.output, save_results=flag))


def with_mesh_sensitivity(config: SimulationConfig, sensitivity: str) -> SimulationConfig:
    """Return a copy of `config` with `grid` resolved for a COMSOL mesh sensitivity preset."""
    resolved = resolve_mesh_grid(
        sensitivity=sensitivity,
        geometry=config.geometry,
        plates=config.resolved_plates,
    )
    return replace(config, grid=resolved)


def with_mesh_resolution(
    config: SimulationConfig,
    dx: float,
    dz: float,
) -> SimulationConfig:
    """Return a copy of `config` with `grid` resolved for explicit cell spacings (dx, dz)."""
    resolved = resolve_mesh_resolution(
        dx=dx,
        dz=dz,
        geometry=config.geometry,
        plates=config.resolved_plates,
    )
    return replace(config, grid=resolved)


def with_cross_sections(
    config: SimulationConfig,
    cross_section_x: float | Sequence[float] | None = None,
    cross_section_z: float | Sequence[float] | None = None,
) -> SimulationConfig:
    """Return a copy of `config` with selectable cross-section locations overridden."""
    parsed_x = _parse_cross_section_coords(
        cross_section_x, "visualization.cross_section_x", config.geometry.length_x
    )
    parsed_z = _parse_cross_section_coords(
        cross_section_z, "visualization.cross_section_z", config.geometry.length_z
    )
    return replace(
        config,
        visualization=replace(
            config.visualization,
            cross_section_x=parsed_x,
            cross_section_z=parsed_z,
        ),
    )


def with_mechanics_model(config: SimulationConfig, model: str) -> SimulationConfig:
    """Return a copy of `config` with `mechanics.model` overridden (`plane_stress` or `plane_strain`)."""
    if config.mechanics is None:
        raise ValueError("Cannot override mechanics model when 'mechanics' is not configured.")
    if not isinstance(model, str):
        raise ValueError(f"'model' must be a string, got {model!r}.")
    key = model.strip().lower().replace("-", "_").replace(" ", "_")
    if key not in VALID_MECHANICAL_MODELS:
        raise ValueError(
            f"'model' must be one of {sorted(VALID_MECHANICAL_MODELS)}, got {model!r}."
        )
    return replace(
        config,
        mechanics=replace(config.mechanics, model=key),  # type: ignore[arg-type]
    )

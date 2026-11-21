"""Configuration dataclasses and YAML loader for 2D steady-state heat simulation."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from pathlib import Path
from typing import Any, Literal

import yaml

BoundaryType = Literal["dirichlet", "neumann"]
VALID_BOUNDARY_TYPES: set[str] = {"dirichlet", "neumann"}


@dataclass(frozen=True)
class MaterialConfig:
    """Thermophysical material properties."""

    name: str
    thermal_conductivity: float  # k [W/(m*K)]
    density: float | None = None  # rho [kg/m^3]
    specific_heat: float | None = None  # cp [J/(kg*K)]


@dataclass(frozen=True)
class GeometryConfig:
    """Rectangular 2D plate dimensions."""

    length_x: float  # Lx [m]
    length_y: float  # Ly [m]


@dataclass(frozen=True)
class GridConfig:
    """Uniform structured grid node counts."""

    nx: int  # Number of nodes along x (>= 3)
    ny: int  # Number of nodes along y (>= 3)


@dataclass(frozen=True)
class GaussianSource:
    """Localized 2D Gaussian volumetric heat source.

    Contribution to the heat source field Q(x, y):

    $$Q_g(x, y) = A_g \\exp\\!\\left( -\\frac{(x - x_0)^2 + (y - y_0)^2}{2 \\sigma^2} \\right) \\tag{1}$$

    where:
    - $Q_g(x, y)$ is the volumetric heat generation rate [W/m^3],
    - $A_g$ (`amplitude`) is the peak volumetric heat generation [W/m^3],
    - $x, y$ are the spatial coordinates [m],
    - $x_0, y_0$ (`x0`, `y0`) are the source center coordinates [m],
    - $\\sigma$ (`sigma`) is the Gaussian spread radius [m].
    """

    x0: float
    y0: float
    amplitude: float
    sigma: float


@dataclass(frozen=True)
class HeatSourceConfig:
    """Internal volumetric heat generation configuration."""

    uniform_q: float = 0.0  # Q0 [W/m^3]
    gaussian_sources: tuple[GaussianSource, ...] = ()


@dataclass(frozen=True)
class BoundaryCondition:
    """Single edge boundary condition (Dirichlet or Neumann)."""

    type: BoundaryType
    value: float  # T_b [degC or K] for dirichlet; q_in [W/m^2] for neumann


@dataclass(frozen=True)
class BoundaryConditionsConfig:
    """Boundary conditions on all four edges of the rectangular plate."""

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
    """Plot styling and rendering options."""

    temperature_unit: str = "°C"
    colormap: str = "inferno"
    contour_levels: int = 20
    quiver_stride: int = 5
    figure_dpi: int = 120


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
    source_path: Path | None = None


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


def parse_config(raw: dict[str, Any], source_path: Path | None = None) -> SimulationConfig:
    """Validate and convert a raw YAML dictionary into a `SimulationConfig`."""
    root = _require_mapping(raw, "root")

    # Material
    mat_raw = _require_mapping(root.get("material"), "material")
    mat_name = _require_non_empty_str(mat_raw.get("name", "Unnamed Material"), "material.name")
    k = _require_positive_float(
        mat_raw.get("thermal_conductivity"), "material.thermal_conductivity"
    )
    density = (
        _require_positive_float(mat_raw["density"], "material.density")
        if mat_raw.get("density") is not None
        else None
    )
    specific_heat = (
        _require_positive_float(mat_raw["specific_heat"], "material.specific_heat")
        if mat_raw.get("specific_heat") is not None
        else None
    )
    material = MaterialConfig(
        name=mat_name,
        thermal_conductivity=k,
        density=density,
        specific_heat=specific_heat,
    )

    # Geometry
    geom_raw = _require_mapping(root.get("geometry"), "geometry")
    geometry = GeometryConfig(
        length_x=_require_positive_float(geom_raw.get("length_x"), "geometry.length_x"),
        length_y=_require_positive_float(geom_raw.get("length_y"), "geometry.length_y"),
    )

    # Grid
    grid_raw = _require_mapping(root.get("grid"), "grid")
    grid = GridConfig(
        nx=_require_int(grid_raw.get("nx"), "grid.nx", minimum=3),
        ny=_require_int(grid_raw.get("ny"), "grid.ny", minimum=3),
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
                y0=_require_finite_float(g_map.get("y0"), f"heat_source.gaussian_sources[{idx}].y0"),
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
    all_edges = (
        boundary_conditions.left,
        boundary_conditions.right,
        boundary_conditions.top,
        boundary_conditions.bottom,
    )
    if not any(edge.type == "dirichlet" for edge in all_edges):
        raise ValueError(
            "At least one boundary edge must use 'dirichlet' to guarantee a unique "
            "steady-state temperature solution (all-Neumann systems are singular)."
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
    )

    return SimulationConfig(
        material=material,
        geometry=geometry,
        grid=grid,
        heat_source=heat_source,
        boundary_conditions=boundary_conditions,
        output=output,
        visualization=visualization,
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


def with_save_results(config: SimulationConfig, save_results: bool) -> SimulationConfig:
    """Return a copy of `config` with `output.save_results` overridden."""
    flag = _require_bool(save_results, "save_results")
    return replace(config, output=replace(config.output, save_results=flag))

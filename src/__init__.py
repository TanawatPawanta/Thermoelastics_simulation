"""2D steady-state heat conduction simulation package."""

from .config_loader import (
    BoundaryCondition,
    BoundaryConditionsConfig,
    GaussianSource,
    GeometryConfig,
    GridConfig,
    HeatSourceConfig,
    MaterialConfig,
    OutputConfig,
    SimulationConfig,
    VisualizationConfig,
    load_config,
    parse_config,
    with_save_results,
)
from .heat_solver import SimulationResult, evaluate_heat_source, solve_steady_state_heat
from .io_utils import save_figure, save_solution

__all__ = [
    "BoundaryCondition",
    "BoundaryConditionsConfig",
    "GaussianSource",
    "GeometryConfig",
    "GridConfig",
    "HeatSourceConfig",
    "MaterialConfig",
    "OutputConfig",
    "SimulationConfig",
    "SimulationResult",
    "VisualizationConfig",
    "evaluate_heat_source",
    "load_config",
    "parse_config",
    "save_figure",
    "save_solution",
    "solve_steady_state_heat",
    "with_save_results",
]

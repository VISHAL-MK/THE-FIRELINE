"""Configuration constants, cell state enums, schema mappings, and default parameters."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
BENCHMARK_DIR = ARTIFACTS_DIR / "benchmarks"

# Spatial & temporal resolution
GRID_SIZE = 64
GRID_SHAPE: Tuple[int, int] = (GRID_SIZE, GRID_SIZE)
CELL_SIZE_M = 100.0
CELL_AREA_HA = 1.0
TICK_MINUTES = 10.0
TICK_SECONDS = 600
PHYSICS_SUBSTEPS = 5  # delta_t = 2.0 min per sub-step
SUBSTEP_MINUTES = TICK_MINUTES / PHYSICS_SUBSTEPS

# Discrete cell states
STATE_UNBURNED = 0
STATE_BURNING = 1
STATE_BURNED = 2
STATE_SUPPRESSED = 3
STATE_NON_BURNABLE = 4

STATE_NAMES: Dict[int, str] = {
    STATE_UNBURNED: "Unburned",
    STATE_BURNING: "Active Burning",
    STATE_BURNED: "Burned Out",
    STATE_SUPPRESSED: "Suppressed / Firebreak",
    STATE_NON_BURNABLE: "Non-Burnable",
}


@dataclass
class PhysicsParams:
    """Parameters governing Rothermel-inspired cellular automata spread."""

    base_spread_rate: float = 0.21  # dimensionless base hazard per minute
    wind_coeff: float = 0.22  # sensitivity to wind speed (m/s)
    wind_align_exp: float = 1.45  # directional elongation factor
    slope_coeff: float = 3.2  # uphill spread multiplier
    moisture_extinction: float = 0.34  # M_ext fraction
    retardant_block_strength: float = 0.94  # how strongly retardant suppresses spread
    burn_rate_base: float = 0.0085  # fuel load consumed per minute (~35-55 min residence time)
    burn_rate_wind_coeff: float = 0.0008
    burn_rate_dryness_coeff: float = 0.011
    intensity_threshold_safety: float = 0.62  # ground crews avoid cells >= this intensity
    spot_intensity_threshold: float = 0.72  # ember spotting trigger
    spot_wind_threshold_ms: float = 6.5  # minimum wind speed for ember spotting
    spot_base_prob: float = 0.0055  # per-substep probability per high-intensity cell
    spot_min_cells: int = 2
    spot_max_cells: int = 5
    fuel_decay_retardant: float = 0.0008  # slight weathering per minute


@dataclass
class SchemaMapping:
    """Column name mapping so real hackathon CSVs can be dropped in cleanly."""

    terrain_file: str = "terrain_grid.csv"
    weather_file: str = "weather_timeseries.csv"
    assets_file: str = "assets.csv"
    history_file: str = "historical_ignitions.csv"
    units_file: str = "units.csv"

    # Common column mappings
    col_step: str = "step"
    col_timestamp: str = "timestamp"
    col_row: str = "row"
    col_col: str = "col"
    col_source_id: str = "source_id"
    col_reliability: str = "reliability"
    col_elevation: str = "elevation_m"
    col_vegetation: str = "vegetation_density"
    col_moisture: str = "fuel_moisture"
    col_fuel_type: str = "fuel_type"
    col_is_water: str = "is_water"
    col_is_road: str = "is_road"
    col_wind_speed: str = "wind_speed"
    col_wind_dir: str = "wind_dir_deg"
    col_temp_c: str = "temp_c"
    col_humidity: str = "humidity_pct"
    wind_speed_unit: str = "m/s"  # "m/s" or "km/h"


@dataclass
class UnitSpec:
    """Static capabilities for a firefighting unit type."""

    unit_id: str
    unit_type: str  # ground_crew | fire_engine | bulldozer | air_tanker
    base_row: int
    base_col: int
    speed_cells_per_step: float
    max_capacity: float
    action_radius: int  # Chebyshev radius (0 = target cell, 1 = 3x3)
    retardant_power: float  # added retardant level [0, 1] per action
    cooldown_steps: int  # refill cooldown ticks at base
    is_aerial: bool = False
    safety_max_intensity: float = 0.62


DEFAULT_UNIT_SPECS: List[UnitSpec] = [
    UnitSpec("GC-1", "ground_crew", 10, 50, 2.5, 8.0, 0, 0.85, 2, False, 0.60),
    UnitSpec("GC-2", "ground_crew", 52, 16, 2.5, 8.0, 0, 0.85, 2, False, 0.60),
    UnitSpec("GC-3", "ground_crew", 10, 50, 2.5, 8.0, 0, 0.85, 2, False, 0.60),
    UnitSpec("FE-1", "fire_engine", 10, 50, 4.0, 12.0, 1, 0.72, 3, False, 0.72),
    UnitSpec("FE-2", "fire_engine", 52, 16, 4.0, 12.0, 1, 0.72, 3, False, 0.72),
    UnitSpec("BD-1", "bulldozer", 10, 50, 1.8, 16.0, 0, 1.00, 3, False, 0.55),
    UnitSpec("AT-1", "air_tanker", 52, 16, 11.0, 6.0, 1, 0.90, 4, True, 99.0),
]

DEFAULT_BASE_COORDS: List[Tuple[int, int]] = [(10, 50), (52, 16)]

# 8-connected neighbor offsets: (dr, dc, distance_m)
NEIGHBORS_8: List[Tuple[int, int, float]] = [
    (-1, 0, 100.0),
    (1, 0, 100.0),
    (0, -1, 100.0),
    (0, 1, 100.0),
    (-1, -1, 141.421356),
    (-1, 1, 141.421356),
    (1, -1, 141.421356),
    (1, 1, 141.421356),
]

# Feature metadata kept modular so THE BLACKOUT can append staleness/missingness channels seamlessly
BLACKOUT_OPTIONAL_CHANNELS: List[str] = [
    "staleness_steps",
    "missing_mask",
    "conflict_variance",
]

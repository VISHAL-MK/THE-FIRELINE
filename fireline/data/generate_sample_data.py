"""Generate realistic, messy synthetic datasets for THE FIRELINE.

Outputs CSV files under `fireline/data/raw/` exercising:
- 64x64 hill terrain (Nilgiris-inspired ridges, valley river/lake, road corridor)
- Multi-source sensor conflicts & duplicates
- Outliers / physically impossible values (negative moisture, fuel > 1, spikes, wind > 360)
- Spatial & temporal missing values
- Settlements / critical assets (Value-at-Risk)
- Historical wildfire ignition points (for LightGBM training)
- Firefighting unit specifications
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from fireline.core.config import (
    DEFAULT_UNIT_SPECS,
    GRID_SIZE,
    RAW_DATA_DIR,
)


def _gaussian_bump(rr: np.ndarray, cc: np.ndarray, r0: float, c0: float, sr: float, sc: float, amp: float) -> np.ndarray:
    return amp * np.exp(-(((rr - r0) ** 2) / (2.0 * sr**2) + ((cc - c0) ** 2) / (2.0 * sc**2)))


def generate_landscape(seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    rr, cc = np.meshgrid(np.arange(GRID_SIZE), np.arange(GRID_SIZE), indexing="ij")

    # Rolling hilly elevation (meters, roughly 1800–2450 m like Ooty hills)
    elevation = (
        1860.0
        + _gaussian_bump(rr, cc, 24, 24, 13, 14, 340.0)
        + _gaussian_bump(rr, cc, 18, 42, 11, 10, 290.0)
        + _gaussian_bump(rr, cc, 46, 36, 12, 14, 240.0)
        + _gaussian_bump(rr, cc, 36, 12, 9, 9, 170.0)
        + 25.0 * np.sin(rr / 6.0) * np.cos(cc / 7.5)
        + rng.normal(0.0, 5.5, size=(GRID_SIZE, GRID_SIZE))
    )

    # River/lake non-burnable water feature winding through the center-south-east
    river_center_c = 28.0 + 7.5 * np.sin(rr / 8.5)
    river_mask = (np.abs(cc - river_center_c) <= 1.0) & (rr >= 26) & (rr <= 54)
    lake_mask = ((rr - 40) / 3.8) ** 2 + ((cc - 28) / 4.8) ** 2 <= 1.0
    # Leave a dry ridge bridge at r=26..30 so fire can flank around the lake
    water_mask = (river_mask & (rr > 34)) | lake_mask
    elevation[water_mask] = np.minimum(elevation[water_mask], 1840.0)

    # Subtle rocky ridge outcrop (non-burnable)
    rock_mask = ((rr - 23) / 2.2) ** 2 + ((cc - 23) / 3.1) ** 2 <= 1.0

    # Winding access road connecting west-south base (52, 16) to east-north base (10, 50)
    road_c = np.round(16.0 + (50.0 - 16.0) * ((52.0 - rr) / 42.0) + 4.5 * np.sin((rr - 10.0) / 7.0)).astype(int)
    road_mask = np.zeros((GRID_SIZE, GRID_SIZE), dtype=bool)
    for r in range(8, 56):
        c = int(np.clip(road_c[r, 0], 1, GRID_SIZE - 2))
        road_mask[r, c] = True
    road_mask &= ~water_mask

    # Vegetation density [0, 1] with realistic forest/scrub patches
    veg = (
        0.58
        + 0.24 * np.sin((rr + 4) / 7.2) * np.cos((cc - 6) / 6.8)
        + _gaussian_bump(rr, cc, 28, 34, 14, 14, 0.22)
        + _gaussian_bump(rr, cc, 15, 38, 9, 12, 0.16)
        + rng.normal(0.0, 0.06, size=(GRID_SIZE, GRID_SIZE))
    )
    veg = np.clip(veg, 0.18, 0.96)
    veg[road_mask] = 0.08
    veg[water_mask | rock_mask] = 0.0

    # Fuel moisture fraction [0.06, 0.34] (drier on exposed SW/central ridges, damper near water)
    from scipy.ndimage import distance_transform_edt

    dist_water = distance_transform_edt(~water_mask)
    moisture = (
        0.13
        + 0.00018 * (2150.0 - elevation)
        + 0.16 * np.exp(-dist_water / 5.5)
        + 0.025 * np.cos((rr - cc) / 11.0)
        + rng.normal(0.0, 0.015, size=(GRID_SIZE, GRID_SIZE))
    )
    moisture = np.clip(moisture, 0.06, 0.36)
    moisture[water_mask] = 1.0

    # Fuel type codes
    fuel_type = np.where(veg > 0.72, "eucalyptus_forest", np.where(veg > 0.45, "shola_scrub", "grassland"))
    fuel_type[road_mask] = "road"
    fuel_type[rock_mask] = "rock"
    fuel_type[water_mask] = "water"

    return {
        "elevation": elevation,
        "vegetation": veg,
        "moisture": moisture,
        "fuel_type": fuel_type,
        "water_mask": water_mask | rock_mask,
        "road_mask": road_mask,
    }


def generate_raw_datasets(out_dir: Path = RAW_DATA_DIR, seed: int = 42) -> dict:
    """Create raw CSV files containing intentional realistic anomalies."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    land = generate_landscape(seed=seed)

    # 1) Terrain grid CSV (4096 clean rows + duplicates + conflicts + outliers + missing)
    rows = []
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            rows.append(
                {
                    "step": 0,
                    "row": r,
                    "col": c,
                    "source_id": "dem_sat_v2",
                    "reliability": 0.90,
                    "elevation_m": round(float(land["elevation"][r, c]), 2),
                    "vegetation_density": round(float(land["vegetation"][r, c]), 4),
                    "fuel_moisture": round(float(land["moisture"][r, c]), 4),
                    "fuel_type": str(land["fuel_type"][r, c]),
                    "is_water": int(land["water_mask"][r, c]),
                    "is_road": int(land["road_mask"][r, c]),
                }
            )
    terrain_df = pd.DataFrame(rows)

    # Inject spatial missing values (sensor dropout patches)
    miss_elev_idx = rng.choice(len(terrain_df), size=48, replace=False)
    miss_veg_idx = rng.choice(len(terrain_df), size=42, replace=False)
    miss_moist_idx = rng.choice(len(terrain_df), size=36, replace=False)
    terrain_df.loc[miss_elev_idx, "elevation_m"] = np.nan
    terrain_df.loc[miss_veg_idx, "vegetation_density"] = np.nan
    terrain_df.loc[miss_moist_idx, "fuel_moisture"] = np.nan

    # Inject outliers / physically impossible values
    neg_moist_idx = rng.choice(len(terrain_df), size=14, replace=False)
    high_fuel_idx = rng.choice(len(terrain_df), size=16, replace=False)
    spike_elev_idx = rng.choice(len(terrain_df), size=10, replace=False)
    terrain_df.loc[neg_moist_idx, "fuel_moisture"] = -rng.uniform(0.05, 0.25, size=len(neg_moist_idx))
    terrain_df.loc[high_fuel_idx, "vegetation_density"] = rng.uniform(1.12, 1.85, size=len(high_fuel_idx))
    terrain_df.loc[spike_elev_idx, "elevation_m"] = rng.uniform(4200.0, 8800.0, size=len(spike_elev_idx))

    # Inject exact duplicates (same step, row, col, source_id)
    dup_rows = terrain_df.sample(n=35, random_state=seed).copy()

    # Inject multi-source conflicts (different source_id, lower reliability, slightly noisy values)
    conflict_rows = terrain_df.sample(n=60, random_state=seed + 1).copy()
    conflict_rows["source_id"] = "drone_lidar_b"
    conflict_rows["reliability"] = 0.65
    conflict_rows["fuel_moisture"] = (
        conflict_rows["fuel_moisture"].fillna(0.16) + rng.normal(0.05, 0.03, size=len(conflict_rows))
    ).round(4)
    conflict_rows["vegetation_density"] = (
        conflict_rows["vegetation_density"].fillna(0.55) + rng.normal(-0.08, 0.04, size=len(conflict_rows))
    ).round(4)

    terrain_dirty = pd.concat([terrain_df, dup_rows, conflict_rows], ignore_index=True)
    terrain_dirty.to_csv(out_dir / "terrain_grid.csv", index=False)

    # 2) Weather time series (72 steps = 12 hours at 10-min intervals)
    n_steps = 72
    weather_rows = []
    for t in range(n_steps):
        # Smooth diurnal shift with a notable wind veer around step 18-30
        base_dir = 42.0 + 14.0 * math.sin(t / 12.0)  # blowing toward NE (from SW)
        if t >= 18:
            base_dir += 32.0 * min(1.0, (t - 18) / 8.0)  # veer toward E-NE
        base_speed = 7.2 + 2.4 * math.sin(t / 7.5) + rng.normal(0.0, 0.4)
        temp_c = 25.0 + 4.5 * math.sin((t - 6) / 14.0) + rng.normal(0.0, 0.3)
        hum = 34.0 - 11.0 * math.sin((t - 6) / 14.0) + rng.normal(0.0, 1.2)
        hour = (10 + (t * 10) // 60) % 24
        minute = (t * 10) % 60
        weather_rows.append(
            {
                "step": t,
                "timestamp": f"2026-12-24T{hour:02d}:{minute:02d}:00",
                "wind_speed": round(float(max(1.5, base_speed)), 2),
                "wind_dir_deg": round(float(base_dir % 360.0), 2),
                "temp_c": round(float(temp_c), 2),
                "humidity_pct": round(float(np.clip(hum, 8.0, 95.0)), 2),
            }
        )
    weather_df = pd.DataFrame(weather_rows)
    # Inject weather anomalies (out-of-range angle + missing readings)
    weather_df.loc[5, "wind_dir_deg"] = 392.5
    weather_df.loc[19, "wind_dir_deg"] = -22.0
    weather_df.loc[[8, 9, 27, 44], "wind_speed"] = np.nan
    weather_df.loc[[12, 33], "humidity_pct"] = np.nan
    weather_df.loc[[15], "temp_c"] = np.nan
    weather_df.to_csv(out_dir / "weather_timeseries.csv", index=False)

    # 3) Critical assets & settlements (high Value-at-Risk zones)
    assets = [
        {"asset_id": "TOWN-NE", "name": "Coonoor Ridge Settlement", "asset_type": "settlement", "row": 12, "col": 49, "priority": 10.0, "radius_cells": 4},
        {"asset_id": "SUB-E", "name": "East Power Substation", "asset_type": "infrastructure", "row": 22, "col": 46, "priority": 8.5, "radius_cells": 2},
        {"asset_id": "RES-N", "name": "Shola Reserve Station", "asset_type": "ecological", "row": 16, "col": 34, "priority": 7.5, "radius_cells": 3},
        {"asset_id": "FARM-SE", "name": "Tea Estate Mill", "asset_type": "economic", "row": 36, "col": 48, "priority": 7.0, "radius_cells": 3},
        {"asset_id": "DEPOT-SW", "name": "South Fire Base Depot", "asset_type": "infrastructure", "row": 52, "col": 16, "priority": 6.0, "radius_cells": 2},
        {"asset_id": "TOWER-C", "name": "Comms Relay Tower", "asset_type": "infrastructure", "row": 24, "col": 25, "priority": 6.5, "radius_cells": 2},
    ]
    pd.DataFrame(assets).to_csv(out_dir / "assets.csv", index=False)

    # 4) Historical ignitions (correlated with dryness, vegetation, slope & road proximity)
    from scipy.ndimage import distance_transform_edt

    gy, gx = np.gradient(land["elevation"], 100.0)
    slope = np.hypot(gy, gx)
    flam = land["vegetation"] * (1.0 - np.clip(land["moisture"], 0.0, 1.0))
    road_dist = distance_transform_edt(~land["road_mask"])
    road_bonus = np.exp(-road_dist / 5.0)
    risk_score = 3.1 * flam + 2.4 * np.clip(slope, 0.0, 0.8) + 0.9 * road_bonus
    risk_score[land["water_mask"]] = 0.0
    probs = risk_score / np.maximum(risk_score.sum(), 1e-8)

    hist_indices = rng.choice(GRID_SIZE * GRID_SIZE, size=280, replace=True, p=probs.ravel())
    hist_rows = []
    for i, flat_idx in enumerate(hist_indices):
        r, c = divmod(int(flat_idx), GRID_SIZE)
        hist_rows.append(
            {
                "event_id": f"HIST-{i+1:04d}",
                "row": r,
                "col": c,
                "month": int(rng.choice([1, 2, 3, 4, 5, 11, 12], p=[0.12, 0.18, 0.24, 0.20, 0.10, 0.08, 0.08])),
                "wind_speed": round(float(rng.uniform(3.5, 12.0)), 2),
                "temp_c": round(float(rng.uniform(22.0, 34.0)), 1),
                "humidity_pct": round(float(rng.uniform(14.0, 48.0)), 1),
                "ignited": 1,
            }
        )
    pd.DataFrame(hist_rows).to_csv(out_dir / "historical_ignitions.csv", index=False)

    # 5) Firefighting units roster
    unit_rows = [
        {
            "unit_id": u.unit_id,
            "unit_type": u.unit_type,
            "base_row": u.base_row,
            "base_col": u.base_col,
            "speed_cells_per_step": u.speed_cells_per_step,
            "max_capacity": u.max_capacity,
            "action_radius": u.action_radius,
            "retardant_power": u.retardant_power,
            "cooldown_steps": u.cooldown_steps,
            "is_aerial": int(u.is_aerial),
            "safety_max_intensity": u.safety_max_intensity,
        }
        for u in DEFAULT_UNIT_SPECS
    ]
    pd.DataFrame(unit_rows).to_csv(out_dir / "units.csv", index=False)

    return {
        "terrain_rows": len(terrain_dirty),
        "weather_steps": len(weather_df),
        "assets": len(assets),
        "historical_ignitions": len(hist_rows),
        "units": len(unit_rows),
        "out_dir": str(out_dir),
    }


if __name__ == "__main__":
    summary = generate_raw_datasets()
    print(f"Generated synthetic raw datasets: {summary}")

"""Reproducible data preprocessing & integration pipeline for THE FIRELINE.

Outputs:
- `fireline/data/processed/snapshot_v1.npz`: clean, aligned (64, 64) arrays + weather time series + masks
- `fireline/data/processed/data_quality_report.json`: transparent audit log for UI & judges

Explicitly handles:
1. Schema & unit standardization (10-min steps, wind -> m/s, angle -> [0, 360), moisture -> [0, 1])
2. Deduplication by (step, row, col, source_id)
3. Multi-source conflict resolution via reliability-weighted median + conflict_flag channel
4. Outlier / physically impossible value flagging & clamping
5. Spatial imputation via nearest/bilinear neighbor fill + spatial missing_mask
6. Temporal weather imputation via forward-fill + linear interpolation + weather missing_mask
7. Feature engineering: slope magnitude, gradient (dr, dc), flammability, Value-at-Risk, historical ignition density
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt, gaussian_filter

from fireline.core.config import (
    CELL_SIZE_M,
    DEFAULT_BASE_COORDS,
    GRID_SHAPE,
    GRID_SIZE,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    SchemaMapping,
)


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    mask = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not np.any(mask):
        return float("nan")
    v = values[mask]
    w = weights[mask]
    order = np.argsort(v)
    v = v[order]
    w = w[order]
    cum_w = np.cumsum(w)
    cutoff = 0.5 * cum_w[-1]
    return float(v[np.searchsorted(cum_w, cutoff)])


def _spatial_impute(arr: np.ndarray, valid_mask: np.ndarray) -> Tuple[np.ndarray, int]:
    """Fill missing spatial cells using nearest-neighbor EDT followed by mild local smoothing on filled cells."""
    missing = ~valid_mask | ~np.isfinite(arr)
    n_missing = int(np.sum(missing))
    if n_missing == 0:
        return arr.copy(), 0
    out = arr.copy()
    _, indices = distance_transform_edt(missing, return_indices=True)
    nearest_fill = arr[tuple(indices)]
    out[missing] = nearest_fill[missing]
    # Smooth only imputed positions slightly so they blend bilinearly with valid neighbors
    smooth = gaussian_filter(out, sigma=0.85, mode="nearest")
    out[missing] = smooth[missing]
    return out, n_missing


def wind_vector_rc(wind_speed_ms: float, wind_dir_deg: float) -> Tuple[float, float]:
    """Convert meteorological-style direction (0=North/up, 90=East/right, clockwise) to (dr, dc) vector.

    Here `wind_dir_deg` is the direction the wind is blowing TOWARD so that:
    - 0 deg -> blowing North (dr = -1, dc = 0)
    - 90 deg -> blowing East (dr = 0, dc = +1)
    - 45 deg -> blowing NE (dr = -0.707, dc = +0.707)
    """
    rad = math.radians(wind_dir_deg)
    dr = -math.cos(rad) * wind_speed_ms
    dc = math.sin(rad) * wind_speed_ms
    return dr, dc


def compute_wind_slope_alignment(
    grad_r: np.ndarray,
    grad_c: np.ndarray,
    wind_speed_ms: float,
    wind_dir_deg: float,
) -> np.ndarray:
    """Dot product between wind vector and local uphill terrain gradient."""
    wr, wc = wind_vector_rc(wind_speed_ms, wind_dir_deg)
    return wr * grad_r + wc * grad_c


def run_preprocessing(
    raw_dir: Path = RAW_DATA_DIR,
    out_dir: Path = PROCESSED_DATA_DIR,
    schema: SchemaMapping = SchemaMapping(),
    snapshot_name: str = "snapshot_v1.npz",
) -> Tuple[Path, dict]:
    """Execute full preprocessing pipeline and persist .npz snapshot + quality JSON."""
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {
        "schema": asdict(schema),
        "grid_shape": list(GRID_SHAPE),
        "cell_size_m": CELL_SIZE_M,
        "tick_minutes": 10.0,
        "terrain": {},
        "weather": {},
        "assets": {},
        "history": {},
        "units": {},
        "blackout_ready_channels": ["missing_mask", "conflict_flag", "conflict_variance", "weather_missing_mask"],
    }

    # --- 1) Load & Clean Terrain Grid ---
    terrain_path = raw_dir / schema.terrain_file
    if not terrain_path.exists():
        raise FileNotFoundError(f"Missing raw terrain file: {terrain_path}. Run generate_sample_data.py first.")
    tdf = pd.read_csv(terrain_path)
    rows_ingested = int(len(tdf))

    # Standardize columns
    r_col, c_col = schema.col_row, schema.col_col
    s_col = schema.col_step if schema.col_step in tdf.columns else None
    src_col = schema.col_source_id if schema.col_source_id in tdf.columns else None
    rel_col = schema.col_reliability if schema.col_reliability in tdf.columns else None

    if s_col is None:
        tdf["_step"] = 0
        s_col = "_step"
    if src_col is None:
        tdf["_source_id"] = "default"
        src_col = "_source_id"
    if rel_col is None:
        tdf["_reliability"] = 1.0
        rel_col = "_reliability"

    # Clamp grid bounds validation
    valid_bounds = (
        (tdf[r_col] >= 0) & (tdf[r_col] < GRID_SIZE) & (tdf[c_col] >= 0) & (tdf[c_col] < GRID_SIZE)
    )
    out_of_bounds = int((~valid_bounds).sum())
    tdf = tdf[valid_bounds].copy()

    # Deduplicate by (step, row, col, source_id)
    before_dedup = len(tdf)
    tdf = tdf.drop_duplicates(subset=[s_col, r_col, c_col, src_col], keep="first").copy()
    duplicates_removed = int(before_dedup - len(tdf))

    # Detect & clamp outliers explicitly BEFORE conflict fusion
    outliers = {
        "negative_moisture": 0,
        "moisture_gt_1": 0,
        "fuel_gt_1": 0,
        "fuel_lt_0": 0,
        "elevation_spike": 0,
    }
    moist_vals = pd.to_numeric(tdf[schema.col_moisture], errors="coerce")
    neg_m = moist_vals < 0.0
    hi_m = moist_vals > 1.0
    outliers["negative_moisture"] = int(neg_m.sum())
    outliers["moisture_gt_1"] = int(hi_m.sum())
    tdf[schema.col_moisture] = moist_vals.clip(0.0, 1.0)

    veg_vals = pd.to_numeric(tdf[schema.col_vegetation], errors="coerce")
    hi_v = veg_vals > 1.0
    lo_v = veg_vals < 0.0
    outliers["fuel_gt_1"] = int(hi_v.sum())
    outliers["fuel_lt_0"] = int(lo_v.sum())
    tdf[schema.col_vegetation] = veg_vals.clip(0.0, 1.0)

    elev_vals = pd.to_numeric(tdf[schema.col_elevation], errors="coerce")
    med_elev = float(np.nanmedian(elev_vals)) if np.any(np.isfinite(elev_vals)) else 2000.0
    elev_spike = (elev_vals > med_elev + 1200.0) | (elev_vals < med_elev - 1200.0) | (elev_vals < -450.0)
    outliers["elevation_spike"] = int(elev_spike.sum())
    # Mark extreme spikes as NaN so spatial interpolation recovers physically plausible elevation
    tdf.loc[elev_spike, schema.col_elevation] = np.nan

    # Initialize target (64, 64) grids
    elevation = np.full(GRID_SHAPE, np.nan, dtype=np.float32)
    vegetation = np.full(GRID_SHAPE, np.nan, dtype=np.float32)
    moisture = np.full(GRID_SHAPE, np.nan, dtype=np.float32)
    water_mask = np.zeros(GRID_SHAPE, dtype=np.uint8)
    road_mask = np.zeros(GRID_SHAPE, dtype=np.uint8)
    conflict_flag = np.zeros(GRID_SHAPE, dtype=np.uint8)
    conflict_variance = np.zeros(GRID_SHAPE, dtype=np.float32)
    fuel_type_grid = np.full(GRID_SHAPE, 0, dtype=np.uint8)  # 0=grass, 1=scrub, 2=forest, 3=road, 4=water/rock

    fuel_type_map = {
        "grassland": 0,
        "shola_scrub": 1,
        "eucalyptus_forest": 2,
        "road": 3,
        "rock": 4,
        "water": 4,
    }

    # Resolve multi-source conflicts via reliability-weighted median
    conflicts_resolved = 0
    grouped = tdf.groupby([r_col, c_col], sort=False)
    for (r, c), grp in grouped:
        ri, ci = int(r), int(c)
        if len(grp) == 1:
            row0 = grp.iloc[0]
            elevation[ri, ci] = row0[schema.col_elevation]
            vegetation[ri, ci] = row0[schema.col_vegetation]
            moisture[ri, ci] = row0[schema.col_moisture]
        else:
            conflicts_resolved += 1
            conflict_flag[ri, ci] = 1
            w = pd.to_numeric(grp[rel_col], errors="coerce").fillna(0.5).to_numpy(dtype=np.float64)
            e_arr = grp[schema.col_elevation].to_numpy(dtype=np.float64)
            v_arr = grp[schema.col_vegetation].to_numpy(dtype=np.float64)
            m_arr = grp[schema.col_moisture].to_numpy(dtype=np.float64)
            elevation[ri, ci] = _weighted_median(e_arr, w)
            vegetation[ri, ci] = _weighted_median(v_arr, w)
            moisture[ri, ci] = _weighted_median(m_arr, w)
            var_m = float(np.nanvar(m_arr)) if np.sum(np.isfinite(m_arr)) > 1 else 0.0
            var_v = float(np.nanvar(v_arr)) if np.sum(np.isfinite(v_arr)) > 1 else 0.0
            conflict_variance[ri, ci] = var_m + var_v

        if schema.col_is_water in grp.columns:
            water_mask[ri, ci] = int(np.nanmax(grp[schema.col_is_water].to_numpy()) > 0)
        if schema.col_is_road in grp.columns:
            road_mask[ri, ci] = int(np.nanmax(grp[schema.col_is_road].to_numpy()) > 0)
        if schema.col_fuel_type in grp.columns:
            ft_mode = str(grp[schema.col_fuel_type].mode().iloc[0])
            fuel_type_grid[ri, ci] = fuel_type_map.get(ft_mode, 1)

    # Record spatial missing mask before imputation (Blackout-ready)
    spatial_missing_mask = (
        ~np.isfinite(elevation) | ~np.isfinite(vegetation) | ~np.isfinite(moisture)
    ).astype(np.uint8)

    elevation, n_miss_elev = _spatial_impute(elevation, np.isfinite(elevation))
    vegetation, n_miss_veg = _spatial_impute(vegetation, np.isfinite(vegetation))
    moisture, n_miss_moist = _spatial_impute(moisture, np.isfinite(moisture))

    vegetation = np.clip(vegetation, 0.0, 1.0).astype(np.float32)
    moisture = np.clip(moisture, 0.0, 1.0).astype(np.float32)
    elevation = elevation.astype(np.float32)

    # Enforce non-burnable water consistency
    vegetation[water_mask > 0] = 0.0
    moisture[water_mask > 0] = 1.0

    report["terrain"] = {
        "rows_ingested": rows_ingested,
        "out_of_bounds_dropped": out_of_bounds,
        "duplicates_removed": duplicates_removed,
        "conflicts_resolved": conflicts_resolved,
        "outliers_clamped": outliers,
        "outliers_total": int(sum(outliers.values())),
        "missing_imputed": {
            "elevation": n_miss_elev,
            "vegetation": n_miss_veg,
            "moisture": n_miss_moist,
            "unique_cells_with_any_missing": int(spatial_missing_mask.sum()),
        },
        "non_burnable_cells": int(water_mask.sum()),
        "road_cells": int(road_mask.sum()),
    }

    # --- 2) Load & Clean Weather Time Series ---
    weather_path = raw_dir / schema.weather_file
    wdf = pd.read_csv(weather_path)
    w_rows_in = int(len(wdf))

    if schema.col_step in wdf.columns:
        wdf["_step"] = pd.to_numeric(wdf[schema.col_step], errors="coerce").astype("Int64")
    elif schema.col_timestamp in wdf.columns:
        ts = pd.to_datetime(wdf[schema.col_timestamp], errors="coerce")
        wdf["_step"] = ((ts - ts.min()).dt.total_seconds() / 600.0).round().astype("Int64")
    else:
        wdf["_step"] = np.arange(len(wdf), dtype=int)

    wdf = wdf.dropna(subset=["_step"]).sort_values("_step").drop_duplicates(subset=["_step"], keep="last").reset_index(drop=True)

    # Unit conversion: km/h -> m/s if configured
    ws = pd.to_numeric(wdf[schema.col_wind_speed], errors="coerce")
    if schema.wind_speed_unit.lower() in ("km/h", "kmh", "kph"):
        ws = ws / 3.6
    neg_ws = ws < 0
    ws = ws.mask(neg_ws, np.nan)

    # Wind direction normalization to [0, 360)
    wd_raw = pd.to_numeric(wdf[schema.col_wind_dir], errors="coerce")
    wd_oor = (wd_raw < 0.0) | (wd_raw >= 360.0)
    n_wd_wrapped = int(wd_oor.sum())
    wd_clean = wd_raw.copy()
    wd_clean = wd_clean.where(~wd_oor, np.mod(wd_raw, 360.0))

    temp_c = pd.to_numeric(wdf[schema.col_temp_c], errors="coerce")
    hum_pct = pd.to_numeric(wdf[schema.col_humidity], errors="coerce").clip(0.0, 100.0)

    # Track weather missing mask BEFORE interpolation
    weather_missing_mask = (
        ws.isna() | wd_clean.isna() | temp_c.isna() | hum_pct.isna()
    ).to_numpy(dtype=np.uint8)
    n_w_miss_fields = int(ws.isna().sum() + wd_clean.isna().sum() + temp_c.isna().sum() + hum_pct.isna().sum())

    # Interpolate linearly then ffill/bfill edges
    ws_clean = ws.interpolate(method="linear").ffill().bfill().fillna(5.0).to_numpy(dtype=np.float32)
    # Circular interpolation for wind angle
    wd_rad = np.deg2rad(wd_clean.interpolate(method="nearest").ffill().bfill().fillna(45.0).to_numpy())
    sin_s = pd.Series(np.sin(wd_rad)).where(~wd_clean.isna()).interpolate(method="linear").ffill().bfill().to_numpy()
    cos_s = pd.Series(np.cos(wd_rad)).where(~wd_clean.isna()).interpolate(method="linear").ffill().bfill().to_numpy()
    wd_interp = (np.rad2deg(np.arctan2(sin_s, cos_s)) + 360.0) % 360.0

    temp_clean = temp_c.interpolate(method="linear").ffill().bfill().fillna(25.0).to_numpy(dtype=np.float32)
    hum_clean = hum_pct.interpolate(method="linear").ffill().bfill().fillna(30.0).to_numpy(dtype=np.float32)
    steps_arr = wdf["_step"].to_numpy(dtype=np.int32)

    report["weather"] = {
        "steps_ingested": w_rows_in,
        "steps_output": int(len(steps_arr)),
        "wind_angles_wrapped": n_wd_wrapped,
        "negative_wind_flagged": int(neg_ws.sum()),
        "missing_fields_imputed": n_w_miss_fields,
        "steps_with_missing_sensor": int(weather_missing_mask.sum()),
    }

    # --- 3) Engineer High-Signal Spatial Features ---
    # Elevation gradients (dz/dr, dz/dc) in rise/run
    grad_r, grad_c = np.gradient(elevation, CELL_SIZE_M)
    slope_mag = np.hypot(grad_r, grad_c).astype(np.float32)
    flammability = (vegetation * (1.0 - moisture)).astype(np.float32)

    # Value-at-Risk (VAR) layer from assets.csv (or fallback accessibility map)
    var_map = np.zeros(GRID_SHAPE, dtype=np.float32)
    assets_list: List[dict] = []
    assets_path = raw_dir / schema.assets_file
    rr, cc = np.meshgrid(np.arange(GRID_SIZE), np.arange(GRID_SIZE), indexing="ij")
    if assets_path.exists():
        adf = pd.read_csv(assets_path)
        for _, row in adf.iterrows():
            ar, ac = int(row["row"]), int(row["col"])
            prio = float(row.get("priority", 5.0))
            rad = float(row.get("radius_cells", 2.5))
            dist2 = (rr - ar) ** 2 + (cc - ac) ** 2
            var_map += prio * np.exp(-dist2 / (2.0 * max(rad, 1.0) ** 2))
            assets_list.append(
                {
                    "asset_id": str(row.get("asset_id", f"A-{ar}-{ac}")),
                    "name": str(row.get("name", f"Asset ({ar},{ac})")),
                    "asset_type": str(row.get("asset_type", "asset")),
                    "row": ar,
                    "col": ac,
                    "priority": prio,
                    "radius_cells": rad,
                }
            )
    else:
        # Fallback: derive priority from road proximity + ridge accessibility
        road_dist = distance_transform_edt(~(road_mask > 0)) if np.any(road_mask > 0) else np.ones(GRID_SHAPE) * 10.0
        var_map = (np.exp(-road_dist / 8.0) * 5.0).astype(np.float32)

    # Normalize VAR softly while preserving high contrast around assets
    if var_map.max() > 0:
        var_norm = (var_map / var_map.max()).astype(np.float32)
    else:
        var_norm = np.zeros(GRID_SHAPE, dtype=np.float32)
    # Add mild baseline ecological value on burnable forest cells
    var_norm = np.clip(var_norm + 0.08 * vegetation, 0.0, 1.0).astype(np.float32)
    var_norm[water_mask > 0] = 0.0
    report["assets"] = {"count": len(assets_list), "max_raw_var": float(var_map.max())}

    # --- 4) Historical Ignitions Density (for Predictive AI) ---
    hist_counts = np.zeros(GRID_SHAPE, dtype=np.float32)
    hist_path = raw_dir / schema.history_file
    n_hist = 0
    if hist_path.exists():
        hdf = pd.read_csv(hist_path)
        n_hist = int(len(hdf))
        for _, row in hdf.iterrows():
            hr, hc = int(row["row"]), int(row["col"])
            if 0 <= hr < GRID_SIZE and 0 <= hc < GRID_SIZE:
                hist_counts[hr, hc] += 1.0
    hist_density = gaussian_filter(hist_counts, sigma=2.2)
    if hist_density.max() > 0:
        hist_density = (hist_density / hist_density.max()).astype(np.float32)
    report["history"] = {"records_loaded": n_hist, "cells_with_events": int((hist_counts > 0).sum())}

    # --- 5) Unit Roster & Bases ---
    units_path = raw_dir / schema.units_file
    units_list: List[dict] = []
    bases_set = set()
    if units_path.exists():
        udf = pd.read_csv(units_path)
        for _, row in udf.iterrows():
            br, bc = int(row["base_row"]), int(row["base_col"])
            bases_set.add((br, bc))
            units_list.append(
                {
                    "unit_id": str(row["unit_id"]),
                    "unit_type": str(row["unit_type"]),
                    "base_row": br,
                    "base_col": bc,
                    "speed_cells_per_step": float(row["speed_cells_per_step"]),
                    "max_capacity": float(row["max_capacity"]),
                    "action_radius": int(row["action_radius"]),
                    "retardant_power": float(row["retardant_power"]),
                    "cooldown_steps": int(row["cooldown_steps"]),
                    "is_aerial": bool(int(row.get("is_aerial", 0))),
                    "safety_max_intensity": float(row.get("safety_max_intensity", 0.62)),
                }
            )
    bases_arr = np.array(sorted(bases_set) if bases_set else DEFAULT_BASE_COORDS, dtype=np.int32)
    report["units"] = {"count": len(units_list), "bases": bases_arr.tolist()}

    # --- 6) Save Snapshot Bundle & JSON Report ---
    snapshot_path = out_dir / snapshot_name
    np.savez_compressed(
        snapshot_path,
        elevation=elevation,
        vegetation=vegetation,
        moisture=moisture,
        water_mask=water_mask,
        road_mask=road_mask,
        fuel_type_grid=fuel_type_grid,
        grad_r=grad_r.astype(np.float32),
        grad_c=grad_c.astype(np.float32),
        slope_mag=slope_mag,
        flammability=flammability,
        value_at_risk=var_norm,
        value_at_risk_raw=var_map,
        hist_counts=hist_counts,
        hist_density=hist_density,
        spatial_missing_mask=spatial_missing_mask,
        conflict_flag=conflict_flag,
        conflict_variance=conflict_variance,
        weather_steps=steps_arr,
        wind_speed_ms=ws_clean,
        wind_dir_deg=wd_interp.astype(np.float32),
        temp_c=temp_clean,
        humidity_pct=hum_clean,
        weather_missing_mask=weather_missing_mask,
        bases=bases_arr,
        assets_json=np.array(json.dumps(assets_list)),
        units_json=np.array(json.dumps(units_list)),
    )

    report_path = out_dir / "data_quality_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return snapshot_path, report


def load_snapshot(snapshot_path: Path = PROCESSED_DATA_DIR / "snapshot_v1.npz") -> dict:
    """Load processed snapshot bundle into plain Python dict of NumPy arrays + metadata."""
    data = np.load(snapshot_path, allow_pickle=False)
    out = {k: data[k] for k in data.files if not k.endswith("_json")}
    out["assets"] = json.loads(str(data["assets_json"].item())) if "assets_json" in data.files else []
    out["units"] = json.loads(str(data["units_json"].item())) if "units_json" in data.files else []
    return out


if __name__ == "__main__":
    snap, rep = run_preprocessing()
    print(f"Saved snapshot: {snap}")
    print(json.dumps(rep, indent=2))

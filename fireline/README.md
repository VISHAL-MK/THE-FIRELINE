# THE FIRELINE — MISSION 01

A modular, **100% offline-first** wildfire simulation, predictive AI, multi-agent coordination, and interactive command-center engine operating strictly on `(64, 64)` NumPy arrays (`1 cell = 100 m × 100 m = 1 ha`, `1 tick = 10 min`, total landscape `6.4 km × 6.4 km = 4,096 ha`).

Zero external APIs. Zero internet map tiles. Zero CDN fonts or assets.

## Directory Layout

```text
fireline/
├── data/
│   ├── generate_sample_data.py   # Realistic messy synthetic data generator (duplicates, conflicts, outliers, missingness)
│   ├── raw/                      # Input CSVs (swap in official hackathon datasets here)
│   └── processed/                # Versioned snapshot_v1.npz + data_quality_report.json
├── core/
│   ├── config.py                 # Grid constants, states, PhysicsParams, SchemaMapping, UnitSpec
│   ├── preprocess.py             # Validation, dedup, weighted-median conflict fusion, outlier clamping, imputation, features
│   ├── physics_sim.py            # 64x64 CA + Rothermel-inspired spread, 5×2-min sub-steps, ember spotting, burnout
│   └── metrics.py                # KPIs, multi-seed aggregation, PR-AUC / IoU / Dice / Brier
├── ml/
│   ├── ignition_model.py         # Vulnerability/ignition risk (XGBoost w/ LightGBM/sklearn fallback)
│   └── spread_model.py           # Physics-residual multi-horizon (+10m/+30m/+60m) forecaster (scenario holdout)
├── agents/
│   ├── unit.py                   # Ground crew, fire engine, bulldozer, air tanker state machine
│   ├── pathfinding.py            # Terrain- & safety-weighted A* (ground) + Euclidean flight (aerial)
│   ├── baseline.py               # Naive greedy nearest-active-cell dispatcher (benchmark)
│   └── optimizer.py              # Risk-weighted Hungarian (linear_sum_assignment) + indirect containment + re-planning
├── api/
│   └── server.py                 # Offline FastAPI backend + synchronized dual-session engine
├── ui/
│   ├── index.html                # Offline dual 64x64 HTML5 Canvas command center
│   ├── styles.css                # Tactical dark UI (system fonts only)
│   └── app.js                    # 60 FPS rendering, wind vectors, unit trails, telemetry, live injectors
├── artifacts/
│   ├── models/                   # Saved joblib models + validation metric JSONs
│   └── benchmarks/               # benchmark_summary.json + slide-ready benchmark_comparison.png
└── run_benchmark.py              # Identical-seed multi-seed Baseline vs. Optimised runner
```

## Quick Start (100% Offline)

### 1. Run preprocessing, train AI models, and execute multi-seed benchmark
```powershell
python -m fireline.run_benchmark --seeds 12 --steps 42 --train-ai
```

### 2. Launch the Interactive Command Center
```powershell
uvicorn fireline.api.server:app --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000` in your browser.

## Plugging In the Official Hackathon Dataset

Edit `SchemaMapping` in [`fireline/core/config.py`](core/config.py) to match your exact CSV column names (`wind_speed_unit` supports `"m/s"` or `"km/h"`), place your CSVs in `fireline/data/raw/`, and re-run:
```powershell
python -m fireline.core.preprocess
python -m fireline.run_benchmark --seeds 12 --steps 42 --train-ai
```

## THE BLACKOUT Bonus-Mission Readiness

The preprocessing and ML pipelines already track and preserve:
- `spatial_missing_mask` and `weather_missing_mask`
- `conflict_flag` and `conflict_variance`
- Optional `extra_channels` dicts in both `build_ignition_features()` and `extract_spread_feature_maps()`

When transitioning to THE BLACKOUT, append `staleness_steps`, `missing_mask`, and `conflict_variance` channels directly without rewriting core physics, optimization, or UI code.

## Modeling Assumptions & Limitations

- **Uniform cell representation**: Fuel load, moisture, and elevation are homogenized per `100 m × 100 m` (1 ha) cell.
- **Simplified Rothermel spread**: Exponential wind alignment + linear uphill slope multiplier + moisture of extinction damping across 5 internal 2-min sub-steps.
- **Discrete 10-min command ticks**: Units plan and act once per 10-min interval while fire physics integrates at 2-min sub-steps.
- **Wind field**: Spatially uniform wind vector per tick (terrain-deflected local wind fields can be plugged into `compute_spread_probability_field`).

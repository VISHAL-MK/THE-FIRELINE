"""FastAPI offline backend for MISSION 01 — THE FIRELINE.

Serves:
- Dual identical-seed live simulation engine (Baseline Greedy vs. Optimised AI+Hungarian)
- Static terrain/VAR/AI-ignition layers and Data Quality report
- Multi-seed benchmark summary JSON
- Interactive offline HTML5 Canvas dashboard from `/`

Run:
    uvicorn fireline.api.server:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from fireline.agents.baseline import GreedyBaselineDispatcher
from fireline.agents.optimizer import RiskWeightedHungarianOptimizer
from fireline.agents.unit import FirefightingUnit, build_units_from_snapshot
from fireline.core.config import (
    BENCHMARK_DIR,
    GRID_SIZE,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
)
from fireline.core.physics_sim import WildfireSim
from fireline.run_benchmark import ensure_data_and_models, sample_ignition_points

UI_DIR = PROJECT_ROOT / "ui"


class DualSessionEngine:
    """Manages synchronized Baseline & Optimised runs from the exact same seed & injectors."""

    def __init__(self) -> None:
        self.snapshot, self.ign_model, self.spr_model = ensure_data_and_models(force_train=False)
        self.bases: List[Tuple[int, int]] = [tuple(b) for b in self.snapshot["bases"].tolist()]
        self.quality_report = self._load_json(PROCESSED_DATA_DIR / "data_quality_report.json")
        self.seed: int = 42
        self.ignitions: List[Tuple[int, int]] = sample_ignition_points(self.snapshot, self.seed)
        self.max_steps: int = 72
        self.history_base: List[dict] = []
        self.history_opt: List[dict] = []
        self.disabled_units: set = set()
        self.last_forecast_30m: np.ndarray = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
        self.last_forecast_60m: np.ndarray = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
        self.last_ign_risk: np.ndarray = self.ign_model.predict_map(self.snapshot)
        self.base_contained_step: Optional[int] = None
        self.opt_contained_step: Optional[int] = None
        self.last_replan: bool = False
        self.last_tick_ms_base: float = 0.0
        self.last_tick_ms_opt: float = 0.0
        self.reset(seed=self.seed)

    @staticmethod
    def _load_json(path: Path) -> dict:
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    def reset(self, seed: Optional[int] = None, ignitions: Optional[List[Tuple[int, int]]] = None) -> None:
        if seed is not None:
            self.seed = int(seed)
        if ignitions is not None and len(ignitions) > 0:
            self.ignitions = [(int(r), int(c)) for r, c in ignitions]
        else:
            self.ignitions = sample_ignition_points(self.snapshot, self.seed)

        self.disabled_units = set()
        self.sim_base = WildfireSim(self.snapshot, seed=self.seed, enable_spotting=True)
        self.sim_opt = WildfireSim(self.snapshot, seed=self.seed, enable_spotting=True)
        self.sim_base.reset(ignitions=self.ignitions, seed=self.seed)
        self.sim_opt.reset(ignitions=self.ignitions, seed=self.seed)

        self.units_base: List[FirefightingUnit] = build_units_from_snapshot(self.snapshot)
        self.units_opt: List[FirefightingUnit] = build_units_from_snapshot(self.snapshot)

        self.base_disp = GreedyBaselineDispatcher(self.bases)
        self.opt_disp = RiskWeightedHungarianOptimizer(self.bases, replan_interval=2, top_k_targets=28)

        self.base_contained_step = None
        self.opt_contained_step = None
        self.last_replan = False
        self.history_base = []
        self.history_opt = []
        self._update_forecasts()
        self._record_history()

    def _update_forecasts(self) -> None:
        preds = self.spr_model.predict_horizons(self.sim_opt)
        self.last_forecast_30m = preds[3]
        self.last_forecast_60m = preds[6]

    def _record_history(self) -> None:
        step = self.sim_opt.step_index
        self.history_base.append(
            {
                "step": step,
                "active": self.sim_base.get_active_count(),
                "burned": self.sim_base.get_burned_count(),
                "var_loss": round(self.sim_base.get_var_loss(), 2),
                "travel_km": round(sum(u.total_distance_cells for u in self.units_base) * 0.1, 2),
            }
        )
        self.history_opt.append(
            {
                "step": step,
                "active": self.sim_opt.get_active_count(),
                "burned": self.sim_opt.get_burned_count(),
                "var_loss": round(self.sim_opt.get_var_loss(), 2),
                "travel_km": round(sum(u.total_distance_cells for u in self.units_opt) * 0.1, 2),
            }
        )

    def step(self, n: int = 1) -> None:
        n = max(1, min(10, int(n)))
        for _ in range(n):
            if self.sim_opt.step_index >= self.max_steps:
                break
            # Baseline tick
            t0 = time.perf_counter()
            self.base_disp.act(self.sim_base, self.units_base)
            self.sim_base.step()
            self.last_tick_ms_base = (time.perf_counter() - t0) * 1000.0
            if self.base_contained_step is None and self.sim_base.get_active_count() == 0:
                self.base_contained_step = self.sim_base.step_index

            # Optimised tick
            t1 = time.perf_counter()
            self._update_forecasts()
            res = self.opt_disp.act(
                self.sim_opt,
                self.units_opt,
                forecast_30m=self.last_forecast_30m,
                forecast_60m=self.last_forecast_60m,
            )
            self.last_replan = bool(res.get("replanned", False))
            self.sim_opt.step()
            self.last_tick_ms_opt = (time.perf_counter() - t1) * 1000.0
            if self.opt_contained_step is None and self.sim_opt.get_active_count() == 0:
                self.opt_contained_step = self.sim_opt.step_index

            self._update_forecasts()
            self._record_history()

    def inject(
        self,
        wind_dir_deg: Optional[float] = None,
        wind_speed_ms: Optional[float] = None,
        moisture_offset: Optional[float] = None,
        clear_weather_overrides: bool = False,
        ignite_cell: Optional[List[int]] = None,
        toggle_unit_id: Optional[str] = None,
        unit_disabled: Optional[bool] = None,
    ) -> None:
        if clear_weather_overrides:
            for s in (self.sim_base, self.sim_opt):
                s.live_override_dir = None
                s.live_override_speed = None
                s.live_moisture_offset = 0.0
                s.last_weather = s.get_weather(s.step_index)
            self.last_ign_risk = self.ign_model.predict_map(self.snapshot)

        if wind_dir_deg is not None or wind_speed_ms is not None or moisture_offset is not None:
            self.sim_base.set_live_weather(wind_dir_deg, wind_speed_ms, moisture_offset)
            self.sim_opt.set_live_weather(wind_dir_deg, wind_speed_ms, moisture_offset)
            self.sim_base.last_weather = self.sim_base.get_weather(self.sim_base.step_index)
            self.sim_opt.last_weather = self.sim_opt.get_weather(self.sim_opt.step_index)
            w = self.sim_opt.last_weather
            self.last_ign_risk = self.ign_model.predict_map(
                self.snapshot,
                wind_speed_ms=w.wind_speed_ms,
                temp_c=w.temp_c,
                humidity_pct=w.humidity_pct,
                moisture_offset=w.moisture_offset,
            )

        if ignite_cell is not None and len(ignite_cell) == 2:
            r, c = int(ignite_cell[0]), int(ignite_cell[1])
            self.sim_base.ignite(r, c, initial_intensity=0.78)
            self.sim_opt.ignite(r, c, initial_intensity=0.78)
            self.base_contained_step = None
            self.opt_contained_step = None

        if toggle_unit_id is not None:
            new_state = bool(unit_disabled) if unit_disabled is not None else (toggle_unit_id not in self.disabled_units)
            if new_state:
                self.disabled_units.add(toggle_unit_id)
            else:
                self.disabled_units.discard(toggle_unit_id)
            for u in self.units_base:
                if u.unit_id == toggle_unit_id:
                    u.set_disabled(new_state)
            for u in self.units_opt:
                if u.unit_id == toggle_unit_id:
                    u.set_disabled(new_state)

        self._update_forecasts()

    def get_static_payload(self) -> dict:
        return {
            "grid_size": GRID_SIZE,
            "elevation": np.round(self.snapshot["elevation"], 1).tolist(),
            "vegetation": np.round(self.snapshot["vegetation"], 3).tolist(),
            "moisture": np.round(self.snapshot["moisture"], 3).tolist(),
            "slope_mag": np.round(self.snapshot["slope_mag"], 3).tolist(),
            "water_mask": self.snapshot["water_mask"].astype(int).tolist(),
            "road_mask": self.snapshot["road_mask"].astype(int).tolist(),
            "value_at_risk": np.round(self.snapshot["value_at_risk"], 3).tolist(),
            "ignition_risk": np.round(self.last_ign_risk, 3).tolist(),
            "assets": self.snapshot.get("assets", []),
            "bases": [list(b) for b in self.bases],
            "data_quality": self.quality_report,
            "ai_metrics": {
                "ignition": self.ign_model.metrics,
                "spread": self.spr_model.metrics,
            },
        }

    def _side_payload(self, sim: WildfireSim, units: List[FirefightingUnit], contained_step: Optional[int], tick_ms: float) -> dict:
        return {
            "state": sim.state.astype(int).tolist(),
            "intensity": np.round(sim.intensity, 2).tolist(),
            "retardant": np.round(sim.retardant, 2).tolist(),
            "units": [u.to_dict() for u in units],
            "kpis": {
                "burned_ha": sim.get_burned_count(),
                "active_cells": sim.get_active_count(),
                "suppressed_cells": int(np.sum(sim.state == 3)),
                "var_loss": round(sim.get_var_loss(), 2),
                "travel_km": round(sum(u.total_distance_cells for u in units) * 0.1, 2),
                "water_spent": round(sim.water_spent_total, 1),
                "contained": contained_step is not None,
                "containment_min": (contained_step * 10) if contained_step is not None else None,
                "ember_spots": len(sim.ember_events),
                "tick_ms": round(tick_ms, 2),
            },
        }

    def get_state_payload(self) -> dict:
        w = self.sim_opt.last_weather
        return {
            "seed": self.seed,
            "step": self.sim_opt.step_index,
            "time_min": self.sim_opt.step_index * 10,
            "max_steps": self.max_steps,
            "ignitions": [list(p) for p in self.ignitions],
            "weather": {
                "wind_speed_ms": round(w.wind_speed_ms, 2),
                "wind_dir_deg": round(w.wind_dir_deg, 1),
                "temp_c": round(w.temp_c, 1),
                "humidity_pct": round(w.humidity_pct, 1),
                "moisture_offset": round(w.moisture_offset, 3),
                "has_override": (
                    self.sim_opt.live_override_dir is not None
                    or self.sim_opt.live_override_speed is not None
                    or abs(self.sim_opt.live_moisture_offset) > 1e-4
                ),
            },
            "baseline": self._side_payload(self.sim_base, self.units_base, self.base_contained_step, self.last_tick_ms_base),
            "optimized": {
                **self._side_payload(self.sim_opt, self.units_opt, self.opt_contained_step, self.last_tick_ms_opt),
                "forecast_30m": np.round(self.last_forecast_30m, 2).tolist(),
                "forecast_60m": np.round(self.last_forecast_60m, 2).tolist(),
                "ignition_risk": np.round(self.last_ign_risk, 2).tolist(),
                "replanned_last_tick": self.last_replan,
                "replan_count": self.opt_disp.replan_count,
                "assignments": self.opt_disp.last_assignments,
            },
            "history": {
                "baseline": self.history_base[-60:],
                "optimized": self.history_opt[-60:],
            },
        }


# --- FastAPI Application ---
app = FastAPI(title="THE FIRELINE — Offline Command Engine", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

engine: Optional[DualSessionEngine] = None


def get_engine() -> DualSessionEngine:
    global engine
    if engine is None:
        engine = DualSessionEngine()
    return engine


class ResetRequest(BaseModel):
    seed: Optional[int] = None
    ignitions: Optional[List[List[int]]] = None


class StepRequest(BaseModel):
    n: int = 1


class InjectRequest(BaseModel):
    wind_dir_deg: Optional[float] = None
    wind_speed_ms: Optional[float] = None
    moisture_offset: Optional[float] = None
    clear_weather_overrides: bool = False
    ignite_cell: Optional[List[int]] = None
    toggle_unit_id: Optional[str] = None
    unit_disabled: Optional[bool] = None


@app.get("/api/health")
def health() -> dict:
    eng = get_engine()
    return {
        "status": "ok",
        "offline": True,
        "ignition_backend": eng.ign_model.backend_name,
        "spread_backend": eng.spr_model.backend_name,
        "grid_size": GRID_SIZE,
    }


@app.get("/api/static-map")
def static_map() -> dict:
    return get_engine().get_static_payload()


@app.get("/api/state")
def get_state() -> dict:
    return get_engine().get_state_payload()


@app.get("/api/benchmarks")
def get_benchmarks() -> dict:
    path = BENCHMARK_DIR / "benchmark_summary.json"
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"available": False}


@app.post("/api/reset")
def reset_sim(req: ResetRequest) -> dict:
    eng = get_engine()
    igns = [tuple(p) for p in req.ignitions] if req.ignitions else None
    eng.reset(seed=req.seed, ignitions=igns)
    return eng.get_state_payload()


@app.post("/api/step")
def step_sim(req: StepRequest) -> dict:
    eng = get_engine()
    eng.step(n=req.n)
    return eng.get_state_payload()


@app.post("/api/inject")
def inject_event(req: InjectRequest) -> dict:
    eng = get_engine()
    eng.inject(
        wind_dir_deg=req.wind_dir_deg,
        wind_speed_ms=req.wind_speed_ms,
        moisture_offset=req.moisture_offset,
        clear_weather_overrides=req.clear_weather_overrides,
        ignite_cell=req.ignite_cell,
        toggle_unit_id=req.toggle_unit_id,
        unit_disabled=req.unit_disabled,
    )
    return eng.get_state_payload()


# Serve offline static UI (zero external CDNs/fonts)
if UI_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(UI_DIR)), name="static")


@app.get("/")
def serve_index():
    return FileResponse(str(UI_DIR / "index.html"))

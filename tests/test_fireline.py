"""Automated end-to-end verification tests for THE FIRELINE."""

from __future__ import annotations

import numpy as np

from fireline.agents.baseline import GreedyBaselineDispatcher
from fireline.agents.optimizer import RiskWeightedHungarianOptimizer
from fireline.agents.unit import build_units_from_snapshot
from fireline.core.config import GRID_SHAPE, PROCESSED_DATA_DIR, STATE_BURNING
from fireline.core.physics_sim import WildfireSim
from fireline.core.preprocess import load_snapshot
from fireline.run_benchmark import sample_ignition_points


def test_snapshot_shapes_and_quality():
    snap = load_snapshot(PROCESSED_DATA_DIR / "snapshot_v1.npz")
    for key in ["elevation", "vegetation", "moisture", "slope_mag", "flammability", "value_at_risk"]:
        arr = snap[key]
        assert arr.shape == GRID_SHAPE, f"{key} wrong shape: {arr.shape}"
        assert np.all(np.isfinite(arr)), f"{key} contains NaN/Inf"
    assert np.all((snap["moisture"] >= 0.0) & (snap["moisture"] <= 1.0))
    assert np.all((snap["vegetation"] >= 0.0) & (snap["vegetation"] <= 1.0))
    assert np.sum(snap["conflict_flag"]) > 0
    assert np.sum(snap["spatial_missing_mask"]) > 0
    assert np.sum(snap["weather_missing_mask"]) > 0


def test_physics_determinism_and_wind_direction():
    snap = load_snapshot(PROCESSED_DATA_DIR / "snapshot_v1.npz")
    s1 = WildfireSim(snap, seed=77, enable_spotting=True)
    s2 = WildfireSim(snap, seed=77, enable_spotting=True)
    s1.reset([(36, 22), (37, 22)], seed=77)
    s2.reset([(36, 22), (37, 22)], seed=77)
    for _ in range(12):
        s1.step()
        s2.step()
    assert np.array_equal(s1.state, s2.state), "Same seed must produce identical fire trajectory"

    # Check wind pushes fire eastward when wind_dir_deg = 90
    sw = WildfireSim(snap, seed=99, enable_spotting=False)
    sw.reset([(30, 20)], seed=99)
    sw.set_live_weather(wind_dir_deg=90.0, wind_speed_ms=11.0, moisture_offset=-0.03)
    for _ in range(10):
        sw.step()
    rr, cc = np.nonzero((sw.state == STATE_BURNING) | (sw.state == 2))
    assert cc.mean() > 20.5, f"Expected eastward spread under 90 deg wind, got mean col={cc.mean():.2f}"


def test_optimizer_replanning_and_unit_failure_resilience():
    snap = load_snapshot(PROCESSED_DATA_DIR / "snapshot_v1.npz")
    bases = [tuple(b) for b in snap["bases"].tolist()]
    sim = WildfireSim(snap, seed=42, enable_spotting=False)
    ign = sample_ignition_points(snap, seed=59)
    sim.reset(ign, seed=42)
    assert sim.get_active_count() > 0, "Initial ignition must be on burnable cells"
    units = build_units_from_snapshot(snap)
    opt = RiskWeightedHungarianOptimizer(bases, replan_interval=4, wind_shift_trigger_deg=20.0)

    r1 = opt.act(sim, units)
    assert r1["replanned"] is True
    sim.step()
    # Force sudden 60 deg wind veer -> must trigger immediate replan!
    sim.set_live_weather(wind_dir_deg=(sim.last_weather.wind_dir_deg + 60.0) % 360.0)
    sim.last_weather = sim.get_weather(sim.step_index)
    r2 = opt.act(sim, units)
    assert r2["replanned"] is True, "Wind shift > 20 deg should trigger immediate Hungarian re-planning"

    # Disable one unit -> must stay healthy and trigger replan
    units[0].set_disabled(True)
    r3 = opt.act(sim, units)
    assert r3["replanned"] is True, "Unit disable should trigger immediate re-planning"


def test_baseline_runs_cleanly():
    snap = load_snapshot(PROCESSED_DATA_DIR / "snapshot_v1.npz")
    bases = [tuple(b) for b in snap["bases"].tolist()]
    sim = WildfireSim(snap, seed=42, enable_spotting=False)
    ign = sample_ignition_points(snap, seed=59)
    sim.reset(ign, seed=42)
    units = build_units_from_snapshot(snap)
    base = GreedyBaselineDispatcher(bases)
    for _ in range(10):
        base.act(sim, units)
        sim.step()
    assert sum(u.total_distance_cells for u in units) > 0

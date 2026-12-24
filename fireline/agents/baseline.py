"""Baseline naive greedy dispatcher (benchmark reference).

Strategy:
- No AI forecast, no wind awareness, no cross-unit deconfliction.
- Every available unit independently marches to the single closest active burning cell
  and suppresses directly until empty, then returns to base to refill.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from fireline.agents.pathfinding import advance_unit_along_path, astar_ground_path, euclidean_dist, nearest_base
from fireline.agents.unit import (
    STATUS_DISABLED,
    STATUS_IDLE,
    STATUS_MOVING,
    STATUS_REFILLING,
    STATUS_RETURNING,
    STATUS_SUPPRESSING,
    FirefightingUnit,
)
from fireline.core.config import STATE_BURNING


class GreedyBaselineDispatcher:
    """Naive nearest-active-cell greedy dispatcher."""

    name = "baseline_greedy"

    def __init__(self, bases: List[Tuple[int, int]]) -> None:
        self.bases = bases

    def act(self, sim, units: List[FirefightingUnit], forecast_30m=None, forecast_60m=None) -> dict:
        burning_rr, burning_cc = np.nonzero(sim.state == STATE_BURNING)
        active_cells = list(zip(burning_rr.tolist(), burning_cc.tolist()))
        actions = 0

        for u in units:
            if u.disabled:
                u.status = STATUS_DISABLED
                continue

            # Refilling cooldown tick
            if u.status == STATUS_REFILLING:
                u.cooldown_left -= 1
                if u.cooldown_left <= 0:
                    u.capacity_remaining = u.max_capacity
                    u.status = STATUS_IDLE
                    u.target = None
                continue

            # Return to base if empty
            if u.capacity_remaining <= 0.0:
                base = nearest_base(u.cell, self.bases)
                u.target = base
                u.status = STATUS_RETURNING
                if euclidean_dist(u.cell, base) <= 1.2:
                    u.status = STATUS_REFILLING
                    u.cooldown_left = u.cooldown_steps
                    u.path = []
                else:
                    advance_unit_along_path(u, sim, self.bases)
                    if euclidean_dist(u.cell, base) <= 1.2:
                        u.status = STATUS_REFILLING
                        u.cooldown_left = u.cooldown_steps
                        u.path = []
                continue

            if not active_cells:
                u.status = STATUS_IDLE
                u.target = None
                u.path = []
                continue

            # Pick strictly nearest active burning cell (NO deconfliction, NO forecast)
            tgt = min(active_cells, key=lambda cell: euclidean_dist(u.cell, cell))
            if u.target != tgt:
                u.target = tgt
                u.target_mode = "direct"
                u.path = [] if u.is_aerial else astar_ground_path(
                    u.cell, tgt, sim.slope_mag, sim.road_mask, sim.state, sim.intensity, u.safety_max_intensity
                )

            # Act if within reach, else move closer
            reach = max(1.15, u.action_radius + 0.9)
            if euclidean_dist(u.cell, tgt) <= reach:
                u.status = STATUS_SUPPRESSING
                affected = sim.apply_suppression(
                    tgt[0],
                    tgt[1],
                    retardant_add=u.retardant_power,
                    radius=u.action_radius,
                    is_firebreak=False,
                    water_cost=1.0,
                )
                u.capacity_remaining = max(0.0, u.capacity_remaining - 1.0)
                u.actions_taken += 1
                u.cells_suppressed += affected
                actions += 1
            else:
                u.status = STATUS_MOVING
                advance_unit_along_path(u, sim, self.bases)
                if euclidean_dist(u.cell, tgt) <= reach and u.capacity_remaining > 0.0:
                    u.status = STATUS_SUPPRESSING
                    affected = sim.apply_suppression(
                        tgt[0],
                        tgt[1],
                        retardant_add=u.retardant_power,
                        radius=u.action_radius,
                        is_firebreak=False,
                        water_cost=1.0,
                    )
                    u.capacity_remaining = max(0.0, u.capacity_remaining - 1.0)
                    u.actions_taken += 1
                    u.cells_suppressed += affected
                    actions += 1

        return {"strategy": self.name, "actions": actions, "replanned": True}

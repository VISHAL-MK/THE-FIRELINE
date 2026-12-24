"""Risk-weighted multi-agent optimizer using Hungarian algorithm + forecast-guided containment.

Key advantages over Greedy Baseline:
1. Candidate Targets = Active burning head/perimeter cells + top-K unburned cells with high
   AI/physics 30-min & 60-min spread probability (cutting off the downwind head!).
2. Containment Leverage Scoring: rewards pinching the downwind flank, defending high Value-at-Risk
   settlements/infrastructure between fire and asset, and matching unit type to task (air/engines on
   intense head fires; crews/bulldozers cutting durable indirect firebreaks ahead of the front).
3. Global Assignment via `scipy.optimize.linear_sum_assignment` (no unit pile-ups).
4. Dynamic Re-planning: re-solves every `replan_interval` steps OR immediately when wind shifts
   by > 20 deg, active fire jumps sharply, or a unit changes availability.
5. Safety-aware ground attack: ground crews respect `safety_max_intensity` and pivot to adjacent
   indirect cells when head-fire intensity exceeds their safety threshold.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from fireline.agents.pathfinding import (
    advance_unit_along_path,
    astar_ground_path,
    euclidean_dist,
    nearest_base,
)
from fireline.agents.unit import (
    STATUS_DISABLED,
    STATUS_IDLE,
    STATUS_MOVING,
    STATUS_REFILLING,
    STATUS_RETURNING,
    STATUS_SUPPRESSING,
    FirefightingUnit,
)
from fireline.core.config import GRID_SIZE, NEIGHBORS_8, STATE_BURNING, STATE_UNBURNED
from fireline.core.preprocess import wind_vector_rc


def _angular_diff_deg(a: float, b: float) -> float:
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


class RiskWeightedHungarianOptimizer:
    """Global risk-weighted Hungarian allocator with AI forecast & indirect containment."""

    name = "optimized_hungarian"

    def __init__(
        self,
        bases: List[Tuple[int, int]],
        replan_interval: int = 2,
        top_k_targets: int = 28,
        wind_shift_trigger_deg: float = 20.0,
    ) -> None:
        self.bases = bases
        self.replan_interval = replan_interval
        self.top_k_targets = top_k_targets
        self.wind_shift_trigger_deg = wind_shift_trigger_deg

        self._last_wind_dir: Optional[float] = None
        self._last_active_count: int = 0
        self._steps_since_plan: int = 999
        self._last_disabled_count: int = 0
        self.last_assignments: Dict[str, dict] = {}
        self.replan_count: int = 0

    def reset(self) -> None:
        self._last_wind_dir = None
        self._last_active_count = 0
        self._steps_since_plan = 999
        self._last_disabled_count = 0
        self.last_assignments = {}
        self.replan_count = 0

    def _build_candidates(
        self,
        sim,
        prob_30m: np.ndarray,
        prob_60m: np.ndarray,
    ) -> List[dict]:
        """Select high-value direct perimeter + indirect downwind forecast candidates."""
        w = sim.last_weather
        wr, wc = wind_vector_rc(w.wind_speed_ms, w.wind_dir_deg)
        wm = math.hypot(wr, wc)
        uwr, uwc = (wr / wm, wc / wm) if wm > 1e-4 else (0.0, 0.0)

        burning_rr, burning_cc = np.nonzero(sim.state == STATE_BURNING)
        if len(burning_rr) == 0:
            return []
        cent_r = float(burning_rr.mean())
        cent_c = float(burning_cc.mean())

        # Compute directional head-fire score field
        rr_grid, cc_grid = np.meshgrid(np.arange(GRID_SIZE), np.arange(GRID_SIZE), indexing="ij")
        dr_c = rr_grid - cent_r
        dc_c = cc_grid - cent_c
        norm_c = np.maximum(np.hypot(dr_c, dc_c), 1e-4)
        downwind_align = np.clip((dr_c * uwr + dc_c * uwc) / norm_c, -1.0, 1.0)
        head_bonus = np.clip(0.55 + 0.85 * downwind_align, 0.1, 1.4)

        # Nearby VAR boost (protect settlements/assets in path of fire)
        from scipy.ndimage import gaussian_filter

        var_threat = gaussian_filter(sim.value_at_risk, sigma=2.8)
        if var_threat.max() > 0:
            var_threat = var_threat / var_threat.max()

        candidates: List[dict] = []
        seen = set()

        # A) Active burning perimeter cells (direct attack / head suppression)
        perimeter = sim.get_active_perimeter()
        if not perimeter:
            perimeter = list(zip(burning_rr.tolist(), burning_cc.tolist()))
        scored_perim = []
        for r, c in perimeter:
            inten = float(sim.intensity[r, c])
            dw = float(head_bonus[r, c])
            vt = float(var_threat[r, c])
            # Prefer high-intensity downwind head edges threatening assets
            risk_score = (1.15 + 1.4 * dw + 1.3 * vt + 0.65 * inten) * (1.0 + 0.4 * float(sim.fuel_load[r, c]))
            # Count unburned neighbors (higher = more active expansion leverage)
            unb_n = 0
            for dr, dc, _ in NEIGHBORS_8:
                nr, nc = r + dr, c + dc
                if 0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE and sim.state[nr, nc] == STATE_UNBURNED:
                    unb_n += 1
            leverage = 0.22 * unb_n + 0.65 * dw + 0.8 * vt
            scored_perim.append((risk_score + 0.35 * leverage, r, c, inten, leverage, dw))
        scored_perim.sort(key=lambda x: x[0], reverse=True)
        for score, r, c, inten, lev, dw in scored_perim[: self.top_k_targets // 2 + 4]:
            if (r, c) not in seen:
                seen.add((r, c))
                candidates.append(
                    {
                        "cell": (r, c),
                        "mode": "direct",
                        "risk": float(score),
                        "leverage": float(lev),
                        "intensity": float(inten),
                        "downwind": float(dw),
                        "p30": 1.0,
                        "p60": 1.0,
                    }
                )

        # B) High-probability UNBURNED cells 1-3 cells ahead of fire front (indirect containment line!)
        indirect_score = (
            (1.65 * prob_30m + 0.75 * prob_60m)
            * head_bonus
            * (1.0 + 1.45 * var_threat)
            * (1.0 - 0.82 * sim.retardant)
            * np.clip(sim.fuel_load + 0.15, 0.2, 1.15)
        )
        # Only unburned cells with meaningful forecast risk
        mask = (sim.state == STATE_UNBURNED) & (sim.retardant < 0.45) & (prob_30m >= 0.18)
        indirect_score = np.where(mask, indirect_score, -1.0)
        flat_idx = np.argsort(indirect_score.ravel())[::-1]
        added_indirect = 0
        # Enforce light spatial spread so candidate firebreak cells pinch across the front instead of clustering
        chosen_indirect: List[Tuple[int, int]] = []
        for idx in flat_idx:
            val = float(indirect_score.ravel()[idx])
            if val <= 0.0 or added_indirect >= self.top_k_targets:
                break
            r, c = divmod(int(idx), GRID_SIZE)
            if any(abs(r - pr) + abs(c - pc) <= 1 for pr, pc in chosen_indirect):
                continue
            chosen_indirect.append((r, c))
            seen.add((r, c))
            p3 = float(prob_30m[r, c])
            p6 = float(prob_60m[r, c])
            vt = float(var_threat[r, c])
            dw = float(head_bonus[r, c])
            lev = 1.15 * dw + 1.25 * vt + 0.8 * p3
            candidates.append(
                {
                    "cell": (r, c),
                    "mode": "indirect",
                    "risk": float(val + 0.9 * p3),
                    "leverage": float(lev),
                    "intensity": 0.0,
                    "downwind": float(dw),
                    "p30": p3,
                    "p60": p6,
                }
            )
            added_indirect += 1

        return candidates

    def _pair_utility(self, unit: FirefightingUnit, cand: dict, sim) -> float:
        r, c = cand["cell"]
        dist = euclidean_dist(unit.cell, (r, c))
        # Travel steps penalty normalized by unit mobility
        eta_steps = dist / max(unit.speed_cells_per_step, 0.5)

        mode = cand["mode"]
        inten = cand["intensity"]

        # Safety constraint for ground crews facing extreme intensity direct targets
        if not unit.is_aerial and mode == "direct" and inten >= unit.safety_max_intensity:
            return -50.0 - 0.1 * eta_steps

        # Direct vs. Indirect specialization bonus
        spec_bonus = 0.0
        if unit.is_aerial:
            # Air tanker excels at intense head-fire edges to knock down rate of spread
            spec_bonus = 1.85 if mode == "direct" else 0.15
            spec_bonus += 0.95 * inten + 0.65 * cand["downwind"]
        elif unit.unit_type == "bulldozer":
            # Bulldozer excels at cutting durable indirect retardant firebreaks ahead of front
            spec_bonus = 2.15 if mode == "indirect" else -1.1
            spec_bonus += 0.95 * cand["leverage"]
        elif unit.unit_type == "ground_crew":
            # Crews strongly favor indirect containment ahead of front & moderate-intensity flanks
            spec_bonus = 1.25 if mode == "indirect" else 0.45
        elif unit.unit_type == "fire_engine":
            # Engines balance high-power direct suppression & road-adjacent defense
            spec_bonus = 1.05 if mode == "direct" else 0.75
            if bool(sim.road_mask[r, c]):
                spec_bonus += 0.45

        # Already-retarded cells offer diminishing returns
        ret_penalty = 2.5 * float(sim.retardant[r, c])

        utility = (
            1.45 * cand["risk"]
            + 0.95 * cand["leverage"]
            + spec_bonus
            - 0.68 * eta_steps
            - ret_penalty
        )
        return float(utility)

    def _should_replan(self, sim, units: List[FirefightingUnit]) -> bool:
        w = sim.last_weather
        disabled_count = sum(1 for u in units if u.disabled)
        active_count = sim.get_active_count()

        if self._steps_since_plan >= self.replan_interval:
            return True
        if self._last_wind_dir is None or _angular_diff_deg(w.wind_dir_deg, self._last_wind_dir) >= self.wind_shift_trigger_deg:
            return True
        if disabled_count != self._last_disabled_count:
            return True
        if active_count > self._last_active_count + 4:
            return True
        # Replan if any available unit lacks a valid target or target is already burned/suppressed
        for u in units:
            if not u.disabled and u.status not in (STATUS_REFILLING, STATUS_RETURNING):
                if u.target is None:
                    return True
                tr, tc = u.target
                if u.target_mode == "direct" and sim.state[tr, tc] != STATE_BURNING:
                    return True
                if u.target_mode == "indirect" and sim.state[tr, tc] != STATE_UNBURNED:
                    return True
        return False

    def act(
        self,
        sim,
        units: List[FirefightingUnit],
        forecast_30m: Optional[np.ndarray] = None,
        forecast_60m: Optional[np.ndarray] = None,
    ) -> dict:
        # Compute analytical physics forecast fallback if AI model arrays weren't passed
        if forecast_30m is None or forecast_60m is None:
            priors = sim.analytical_multi_horizon_prior(horizons=(1, 3, 6))
            prob_30m = forecast_30m if forecast_30m is not None else priors[3]
            prob_60m = forecast_60m if forecast_60m is not None else priors[6]
        else:
            prob_30m = forecast_30m
            prob_60m = forecast_60m

        # Step 1: Handle disabled, refilling, and empty units first
        available_units: List[FirefightingUnit] = []
        for u in units:
            if u.disabled:
                u.status = STATUS_DISABLED
                continue
            if u.status == STATUS_REFILLING:
                u.cooldown_left -= 1
                if u.cooldown_left <= 0:
                    u.capacity_remaining = u.max_capacity
                    u.status = STATUS_IDLE
                    u.target = None
                    u.path = []
                continue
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
            available_units.append(u)

        replanned = False
        active_count = sim.get_active_count()
        if active_count == 0:
            for u in available_units:
                u.status = STATUS_IDLE
                u.target = None
                u.path = []
            return {"strategy": self.name, "actions": 0, "replanned": False, "candidates": 0}

        # Step 2: Re-solve global Hungarian assignment when triggered
        candidates: List[dict] = []
        if available_units and self._should_replan(sim, units):
            candidates = self._build_candidates(sim, prob_30m, prob_60m)
            if candidates:
                n_u = len(available_units)
                n_c = len(candidates)
                profit = np.zeros((n_u, n_c), dtype=np.float64)
                for i, u in enumerate(available_units):
                    for j, cand in enumerate(candidates):
                        profit[i, j] = self._pair_utility(u, cand, sim)

                # Hungarian minimizes cost -> negate profit matrix
                row_ind, col_ind = linear_sum_assignment(-profit)
                self.last_assignments = {}
                for r_i, c_j in zip(row_ind, col_ind):
                    u = available_units[r_i]
                    cand = candidates[c_j]
                    new_target = cand["cell"]
                    if u.target != new_target or u.target_mode != cand["mode"]:
                        u.target = new_target
                        u.target_mode = cand["mode"]
                        u.path = [] if u.is_aerial else astar_ground_path(
                            u.cell,
                            new_target,
                            sim.slope_mag,
                            sim.road_mask,
                            sim.state,
                            sim.intensity,
                            u.safety_max_intensity,
                        )
                    self.last_assignments[u.unit_id] = {
                        "target": list(new_target),
                        "mode": cand["mode"],
                        "utility": round(float(profit[r_i, c_j]), 2),
                    }

                replanned = True
                self.replan_count += 1
                self._steps_since_plan = 0
                self._last_wind_dir = sim.last_weather.wind_dir_deg
                self._last_active_count = active_count
                self._last_disabled_count = sum(1 for u in units if u.disabled)
        else:
            self._steps_since_plan += 1

        # Step 3: Execute movement & suppression/firebreak actions
        actions = 0
        for u in available_units:
            if u.target is None:
                u.status = STATUS_IDLE
                continue
            tgt = u.target
            reach = max(1.15, u.action_radius + 0.95)
            is_break = u.target_mode == "indirect" or u.unit_type == "bulldozer"

            if euclidean_dist(u.cell, tgt) > reach:
                u.status = STATUS_MOVING
                advance_unit_along_path(u, sim, self.bases)

            if euclidean_dist(u.cell, tgt) <= reach and u.capacity_remaining > 0.0:
                u.status = STATUS_SUPPRESSING
                affected = sim.apply_suppression(
                    tgt[0],
                    tgt[1],
                    retardant_add=u.retardant_power,
                    radius=u.action_radius,
                    is_firebreak=is_break,
                    water_cost=1.0,
                )
                u.capacity_remaining = max(0.0, u.capacity_remaining - 1.0)
                u.actions_taken += 1
                u.cells_suppressed += affected
                actions += 1
                # If target has been secured, clear it so next tick re-allocates quickly
                if is_break and sim.retardant[tgt[0], tgt[1]] >= 0.72:
                    u.target = None
                elif not is_break and sim.state[tgt[0], tgt[1]] != STATE_BURNING:
                    u.target = None

        return {
            "strategy": self.name,
            "actions": actions,
            "replanned": replanned,
            "candidates": len(candidates),
            "replan_count": self.replan_count,
        }

"""Terrain-weighted A* pathfinding for ground units and Euclidean flight for aerial units."""

from __future__ import annotations

import heapq
import math
from typing import List, Optional, Tuple

import numpy as np

from fireline.core.config import GRID_SIZE, STATE_BURNING, STATE_NON_BURNABLE

_MOVES_8 = [
    (-1, 0, 1.0),
    (1, 0, 1.0),
    (0, -1, 1.0),
    (0, 1, 1.0),
    (-1, -1, 1.41421356),
    (-1, 1, 1.41421356),
    (1, -1, 1.41421356),
    (1, 1, 1.41421356),
]


def euclidean_dist(a: Tuple[int, int], b: Tuple[int, int]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def nearest_base(cell: Tuple[int, int], bases: List[Tuple[int, int]]) -> Tuple[int, int]:
    return min(bases, key=lambda b: euclidean_dist(cell, b))


def astar_ground_path(
    start: Tuple[int, int],
    goal: Tuple[int, int],
    slope_mag: np.ndarray,
    road_mask: np.ndarray,
    state: np.ndarray,
    intensity: np.ndarray,
    safety_max_intensity: float = 0.62,
    max_expansions: int = 1800,
) -> List[Tuple[int, int]]:
    """Compute a fast terrain- & safety-weighted A* path across the 64x64 grid.

    Returns list of waypoints excluding start and including goal (or nearest reachable).
    """
    if start == goal:
        return []

    sr, sc = start
    gr, gc = goal

    def heuristic(r: int, c: int) -> float:
        return 0.68 * math.hypot(r - gr, c - gc)

    open_heap: List[Tuple[float, float, int, int]] = [(heuristic(sr, sc), 0.0, sr, sc)]
    came_from: dict = {}
    g_score: dict = {(sr, sc): 0.0}
    expansions = 0
    best_node = (sr, sc)
    best_h = math.hypot(sr - gr, sc - gc)

    while open_heap and expansions < max_expansions:
        _, g_cur, r, c = heapq.heappop(open_heap)
        if (r, c) == (gr, gc):
            best_node = (gr, gc)
            break
        if g_cur > g_score.get((r, c), float("inf")) + 1e-6:
            continue
        expansions += 1
        d_goal = math.hypot(r - gr, c - gc)
        if d_goal < best_h:
            best_h = d_goal
            best_node = (r, c)

        for dr, dc, step_len in _MOVES_8:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE):
                continue
            cell_state = int(state[nr, nc])
            # Cannot drive through deep water/rock unless it's literally the goal
            if cell_state == STATE_NON_BURNABLE and (nr, nc) != (gr, gc):
                continue
            # Safety constraint: ground crews avoid ultra-high-intensity active fire
            fire_pen = 0.0
            if cell_state == STATE_BURNING and (nr, nc) != (gr, gc):
                if float(intensity[nr, nc]) >= safety_max_intensity:
                    fire_pen = 45.0
                else:
                    fire_pen = 3.5

            # Road speedup & slope drag
            road_factor = 0.68 if bool(road_mask[nr, nc]) else 1.0
            slope_factor = 1.0 + 1.8 * float(slope_mag[nr, nc])
            ng = g_cur + step_len * road_factor * slope_factor + fire_pen
            if ng < g_score.get((nr, nc), float("inf")):
                g_score[(nr, nc)] = ng
                came_from[(nr, nc)] = (r, c)
                heapq.heappush(open_heap, (ng + heuristic(nr, nc), ng, nr, nc))

    # Reconstruct path
    path: List[Tuple[int, int]] = []
    cur = best_node
    while cur in came_from:
        path.append(cur)
        cur = came_from[cur]
    path.reverse()
    return path


def advance_unit_along_path(
    unit,
    sim,
    bases: List[Tuple[int, int]],
) -> float:
    """Move a unit up to its speed budget for one 10-min step. Returns distance traveled in cells."""
    budget = unit.speed_cells_per_step
    if budget <= 0:
        return 0.0

    if unit.is_aerial:
        if unit.target is None:
            return 0.0
        tr, tc = unit.target
        dist = math.hypot(tr - unit.row, tc - unit.col)
        if dist <= 1e-6:
            return 0.0
        step_d = min(budget, dist)
        ratio = step_d / dist
        unit.row += (tr - unit.row) * ratio
        unit.col += (tc - unit.col) * ratio
        unit.total_distance_cells += step_d
        unit.record_trail()
        return step_d

    # Ground unit follows A* waypoints
    if not unit.path and unit.target is not None and unit.cell != unit.target:
        unit.path = astar_ground_path(
            unit.cell,
            unit.target,
            sim.slope_mag,
            sim.road_mask,
            sim.state,
            sim.intensity,
            safety_max_intensity=unit.safety_max_intensity,
        )

    traveled = 0.0
    while budget > 1e-4 and unit.path:
        nr, nc = unit.path[0]
        dist = math.hypot(nr - unit.row, nc - unit.col)
        if dist <= 1e-6:
            unit.path.pop(0)
            continue
        # Local slope penalty slightly slows ground travel (roads speed up)
        road_bonus = 1.25 if bool(sim.road_mask[nr, nc]) else 1.0
        slope_drag = 1.0 / (1.0 + 0.85 * float(sim.slope_mag[nr, nc]))
        eff_cost = dist / max(0.35, road_bonus * slope_drag)
        if eff_cost <= budget:
            unit.row = float(nr)
            unit.col = float(nc)
            budget -= eff_cost
            traveled += dist
            unit.path.pop(0)
            unit.record_trail()
        else:
            frac = budget / eff_cost
            unit.row += (nr - unit.row) * frac
            unit.col += (nc - unit.col) * frac
            traveled += dist * frac
            budget = 0.0
            unit.record_trail()
    unit.total_distance_cells += traveled
    return traveled

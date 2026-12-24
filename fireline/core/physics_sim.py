"""64x64 Cellular Automata wildfire physics engine with Rothermel-inspired spread.

Features:
- Discrete cell states: 0=Unburned, 1=Active Burning, 2=Burned Out, 3=Suppressed/Firebreak, 4=Non-burnable
- Continuous fields: fuel_load [0, 1], retardant_level [0, 1], intensity [0, 1], burn_timer (min)
- 5 physics sub-steps (delta_t = 2 min) per 10-min simulation tick to prevent head-fire speed caps
- Wind alignment + uphill slope multiplier + moisture of extinction damping
- Complement probability aggregation across 8-connected neighbors
- Deterministic seeding via np.random.default_rng(seed)
- Optional rare downwind ember spotting for extreme high-intensity fires
- Vectorized NumPy implementation: runs ticks in ~1-3 ms on CPU
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from fireline.core.config import (
    CELL_SIZE_M,
    GRID_SHAPE,
    GRID_SIZE,
    NEIGHBORS_8,
    PHYSICS_SUBSTEPS,
    STATE_BURNED,
    STATE_BURNING,
    STATE_NON_BURNABLE,
    STATE_SUPPRESSED,
    STATE_UNBURNED,
    SUBSTEP_MINUTES,
    PhysicsParams,
)
from fireline.core.preprocess import wind_vector_rc


@dataclass
class WeatherState:
    """Weather condition for a single 10-minute tick."""

    step: int
    wind_speed_ms: float
    wind_dir_deg: float
    temp_c: float = 26.0
    humidity_pct: float = 30.0
    moisture_offset: float = 0.0  # negative = drought injector


class WildfireSim:
    """Reproducible 64x64 wildfire cellular automata simulator."""

    def __init__(
        self,
        snapshot: dict,
        params: Optional[PhysicsParams] = None,
        seed: int = 42,
        enable_spotting: bool = True,
        wind_shift_override: Optional[Tuple[int, float, float]] = None,
    ) -> None:
        """
        Args:
            snapshot: Dict returned by `load_snapshot()`.
            params: PhysicsParams tuning knobs.
            seed: Deterministic seed for stochastic spread & spotting.
            enable_spotting: Toggle rare long-range downwind ember spotting.
            wind_shift_override: Optional (start_step, delta_dir_deg, speed_mult) for benchmark stress tests.
        """
        self.snapshot = snapshot
        self.params = params or PhysicsParams()
        self.seed = seed
        self.enable_spotting = enable_spotting
        self.wind_shift_override = wind_shift_override
        self.rng = np.random.default_rng(seed)

        # Static landscape grids
        self.elevation: np.ndarray = snapshot["elevation"].astype(np.float32)
        self.vegetation: np.ndarray = snapshot["vegetation"].astype(np.float32)
        self.base_moisture: np.ndarray = snapshot["moisture"].astype(np.float32)
        self.water_mask: np.ndarray = snapshot["water_mask"].astype(bool)
        self.road_mask: np.ndarray = snapshot["road_mask"].astype(bool)
        self.grad_r: np.ndarray = snapshot["grad_r"].astype(np.float32)
        self.grad_c: np.ndarray = snapshot["grad_c"].astype(np.float32)
        self.slope_mag: np.ndarray = snapshot["slope_mag"].astype(np.float32)
        self.value_at_risk: np.ndarray = snapshot["value_at_risk"].astype(np.float32)

        # Weather schedule arrays
        self.wind_speed_sched: np.ndarray = snapshot["wind_speed_ms"].astype(np.float32)
        self.wind_dir_sched: np.ndarray = snapshot["wind_dir_deg"].astype(np.float32)
        self.temp_sched: np.ndarray = snapshot["temp_c"].astype(np.float32)
        self.hum_sched: np.ndarray = snapshot["humidity_pct"].astype(np.float32)

        # Precomputed directional slope terms for fast vectorized sub-steps
        # slope_dir[k][r, c] = (elev[r, c] - elev[r - dr, c - dc]) / d_ij (positive = spreading uphill into (r, c))
        self._neighbor_meta = []
        for dr, dc, dist_m in NEIGHBORS_8:
            ur = dr / math.hypot(dr, dc)
            uc = dc / math.hypot(dr, dc)
            self._neighbor_meta.append((dr, dc, dist_m, ur, uc))

        # Live interactive overrides
        self.live_wind_dir_offset: float = 0.0
        self.live_wind_speed_mult: float = 1.0
        self.live_moisture_offset: float = 0.0
        self.live_override_dir: Optional[float] = None
        self.live_override_speed: Optional[float] = None

        # Dynamic state grids
        self.step_index: int = 0
        self.state: np.ndarray = np.zeros(GRID_SHAPE, dtype=np.uint8)
        self.fuel_load: np.ndarray = np.zeros(GRID_SHAPE, dtype=np.float32)
        self.moisture: np.ndarray = np.zeros(GRID_SHAPE, dtype=np.float32)
        self.retardant: np.ndarray = np.zeros(GRID_SHAPE, dtype=np.float32)
        self.intensity: np.ndarray = np.zeros(GRID_SHAPE, dtype=np.float32)
        self.burn_timer: np.ndarray = np.zeros(GRID_SHAPE, dtype=np.float32)
        self.ignited_at_step: np.ndarray = np.full(GRID_SHAPE, -1, dtype=np.int32)
        self.was_burned: np.ndarray = np.zeros(GRID_SHAPE, dtype=bool)
        self.ember_events: List[Tuple[int, int, int]] = []  # (step, r, c)

        # History tracking for KPIs
        self.last_weather: WeatherState = self.get_weather(0)
        self.water_spent_total: float = 0.0
        self.reset(ignitions=[], seed=seed)

    def reset(
        self,
        ignitions: Optional[List[Tuple[int, int]]] = None,
        seed: Optional[int] = None,
    ) -> None:
        if seed is not None:
            self.seed = seed
        self.rng = np.random.default_rng(self.seed)
        self.step_index = 0
        self.live_wind_dir_offset = 0.0
        self.live_wind_speed_mult = 1.0
        self.live_moisture_offset = 0.0
        self.live_override_dir = None
        self.live_override_speed = None

        self.state = np.full(GRID_SHAPE, STATE_UNBURNED, dtype=np.uint8)
        self.state[self.water_mask] = STATE_NON_BURNABLE
        self.fuel_load = self.vegetation.copy()
        self.fuel_load[self.water_mask] = 0.0
        self.moisture = self.base_moisture.copy()
        self.retardant = np.zeros(GRID_SHAPE, dtype=np.float32)
        self.intensity = np.zeros(GRID_SHAPE, dtype=np.float32)
        self.burn_timer = np.zeros(GRID_SHAPE, dtype=np.float32)
        self.ignited_at_step = np.full(GRID_SHAPE, -1, dtype=np.int32)
        self.was_burned = np.zeros(GRID_SHAPE, dtype=bool)
        self.ember_events = []
        self.water_spent_total = 0.0

        if ignitions:
            for r, c in ignitions:
                self.ignite(r, c, initial_intensity=0.72)
        self.last_weather = self.get_weather(0)

    def ignite(self, r: int, c: int, initial_intensity: float = 0.72) -> bool:
        """Ignite cell (r, c) if burnable."""
        if not (0 <= r < GRID_SIZE and 0 <= c < GRID_SIZE):
            return False
        if self.state[r, c] != STATE_UNBURNED or self.fuel_load[r, c] <= 0.02:
            return False
        self.state[r, c] = STATE_BURNING
        self.intensity[r, c] = max(float(self.intensity[r, c]), initial_intensity)
        self.ignited_at_step[r, c] = self.step_index
        self.was_burned[r, c] = True
        return True

    def apply_suppression(
        self,
        r: int,
        c: int,
        retardant_add: float,
        radius: int = 0,
        is_firebreak: bool = False,
        water_cost: float = 1.0,
    ) -> int:
        """Apply retardant / suppression around (r, c). Returns count of cells affected."""
        affected = 0
        for dr in range(-radius, radius + 1):
            for dc in range(-radius, radius + 1):
                nr, nc = r + dr, c + dc
                if not (0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE):
                    continue
                if self.state[nr, nc] in (STATE_NON_BURNABLE, STATE_BURNED):
                    continue
                prev_ret = self.retardant[nr, nc]
                self.retardant[nr, nc] = min(1.0, prev_ret + retardant_add)
                if self.state[nr, nc] == STATE_BURNING:
                    # Direct suppression knocks down active fire intensity & extinguishes if strong enough
                    self.intensity[nr, nc] = max(0.0, self.intensity[nr, nc] - 0.85 * retardant_add)
                    if self.retardant[nr, nc] >= 0.62 or self.intensity[nr, nc] <= 0.16:
                        self.state[nr, nc] = STATE_SUPPRESSED
                        self.intensity[nr, nc] = 0.0
                    affected += 1
                elif self.state[nr, nc] == STATE_UNBURNED:
                    # Indirect firebreak / pre-treatment
                    if is_firebreak or self.retardant[nr, nc] >= 0.72:
                        self.state[nr, nc] = STATE_SUPPRESSED
                    affected += 1
        self.water_spent_total += water_cost
        return affected

    def get_weather(self, step: int) -> WeatherState:
        idx = int(np.clip(step, 0, len(self.wind_speed_sched) - 1))
        ws = float(self.wind_speed_sched[idx])
        wd = float(self.wind_dir_sched[idx])
        temp = float(self.temp_sched[idx])
        hum = float(self.hum_sched[idx])

        if self.wind_shift_override is not None:
            start_step, delta_dir, speed_mult = self.wind_shift_override
            if step >= start_step:
                wd = (wd + delta_dir) % 360.0
                ws *= speed_mult

        if self.live_override_dir is not None:
            wd = self.live_override_dir % 360.0
        else:
            wd = (wd + self.live_wind_dir_offset) % 360.0

        if self.live_override_speed is not None:
            ws = max(0.0, self.live_override_speed)
        else:
            ws = max(0.0, ws * self.live_wind_speed_mult)

        return WeatherState(
            step=step,
            wind_speed_ms=ws,
            wind_dir_deg=wd,
            temp_c=temp,
            humidity_pct=hum,
            moisture_offset=self.live_moisture_offset,
        )

    def set_live_weather(
        self,
        wind_dir_deg: Optional[float] = None,
        wind_speed_ms: Optional[float] = None,
        moisture_offset: Optional[float] = None,
    ) -> None:
        if wind_dir_deg is not None:
            self.live_override_dir = float(wind_dir_deg) % 360.0
        if wind_speed_ms is not None:
            self.live_override_speed = float(max(0.0, wind_speed_ms))
        if moisture_offset is not None:
            self.live_moisture_offset = float(np.clip(moisture_offset, -0.15, 0.20))

    def _effective_moisture(self, weather: WeatherState) -> np.ndarray:
        eff = self.base_moisture + weather.moisture_offset
        # Mild humidity coupling
        hum_adj = (weather.humidity_pct - 30.0) * 0.0012
        eff = eff + hum_adj
        eff = np.clip(eff, 0.02, 0.99)
        eff[self.water_mask] = 1.0
        return eff.astype(np.float32)

    def compute_spread_probability_field(
        self,
        weather: Optional[WeatherState] = None,
        dt_minutes: float = 10.0,
        state_override: Optional[np.ndarray] = None,
        retardant_override: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Compute analytical one-horizon spread probability into unburned cells (physics prior).

        Used both inside each physics sub-step AND as the physics-residual prior channel for the AI model!
        """
        w = weather or self.last_weather
        st = state_override if state_override is not None else self.state
        ret = retardant_override if retardant_override is not None else self.retardant
        p = self.params

        burning = st == STATE_BURNING
        if not np.any(burning):
            return np.zeros(GRID_SHAPE, dtype=np.float32)

        unburned = st == STATE_UNBURNED
        moist = self._effective_moisture(w)

        # Moisture damping: (1 - M/M_ext)^2 clipped cleanly
        moist_factor = np.clip(1.0 - moist / max(p.moisture_extinction, 1e-4), 0.0, 1.0) ** 1.65
        # Retardant damping
        ret_factor = np.clip(1.0 - p.retardant_block_strength * ret, 0.02, 1.0)
        # Fuel susceptibility on target cell
        target_suscept = np.clip(self.fuel_load, 0.0, 1.0) * moist_factor * ret_factor

        wr, wc = wind_vector_rc(w.wind_speed_ms, w.wind_dir_deg)
        w_mag = math.hypot(wr, wc)
        uw_r, uw_c = (wr / w_mag, wc / w_mag) if w_mag > 1e-5 else (0.0, 0.0)

        # Aggregate complement probability: P(j ignites) = 1 - prod(1 - p_{i->j})
        no_ignite = np.ones(GRID_SHAPE, dtype=np.float64)
        src_strength = np.where(burning, np.clip(0.55 + 0.75 * self.intensity, 0.3, 1.5), 0.0)

        for dr, dc, dist_m, ur, uc in self._neighbor_meta:
            # Shift source burning mask by (+dr, +dc) so neighbor i = (r-dr, c-dc) threatens target j = (r, c)
            shifted_burn = np.zeros(GRID_SHAPE, dtype=bool)
            shifted_str = np.zeros(GRID_SHAPE, dtype=np.float32)
            shifted_elev = np.zeros(GRID_SHAPE, dtype=np.float32)

            src_r0, src_r1 = max(0, -dr), min(GRID_SIZE, GRID_SIZE - dr)
            src_c0, src_c1 = max(0, -dc), min(GRID_SIZE, GRID_SIZE - dc)
            dst_r0, dst_r1 = max(0, dr), min(GRID_SIZE, GRID_SIZE + dr)
            dst_c0, dst_c1 = max(0, dc), min(GRID_SIZE, GRID_SIZE + dc)

            shifted_burn[dst_r0:dst_r1, dst_c0:dst_c1] = burning[src_r0:src_r1, src_c0:src_c1]
            if not np.any(shifted_burn):
                continue

            shifted_str[dst_r0:dst_r1, dst_c0:dst_c1] = src_strength[src_r0:src_r1, src_c0:src_c1]
            shifted_elev[dst_r0:dst_r1, dst_c0:dst_c1] = self.elevation[src_r0:src_r1, src_c0:src_c1]

            # Directional wind factor
            cos_phi = uw_r * ur + uw_c * uc
            # Downwind boosted strongly, crosswind moderate, upwind strongly suppressed
            if w_mag > 1e-5:
                align = max(-1.0, min(1.0, cos_phi))
                wind_term = math.exp(p.wind_coeff * w_mag * (0.45 + 0.55 * align) - (0.35 * w_mag * max(0.0, -align) * 0.25))
                if align < 0:
                    wind_term = max(0.18, wind_term * (0.52 + 0.48 * (1.0 + align)))
            else:
                wind_term = 1.0

            # Uphill slope factor: (z_target - z_source) / dist_m
            slope_ij = np.clip((self.elevation - shifted_elev) / dist_m, -0.8, 0.9)
            slope_term = np.where(slope_ij >= 0.0, 1.0 + p.slope_coeff * slope_ij, np.maximum(0.45, 1.0 + 0.9 * slope_ij))

            dist_scale = CELL_SIZE_M / dist_m
            hazard = (
                p.base_spread_rate
                * dist_scale
                * wind_term
                * slope_term
                * target_suscept
                * shifted_str
                * (dt_minutes / 10.0)
            )
            # Only valid if source is burning and target is unburned
            hazard = np.where(shifted_burn & unburned, np.clip(hazard, 0.0, 20.0), 0.0)
            p_ij = 1.0 - np.exp(-hazard)
            no_ignite *= (1.0 - p_ij)

        return np.clip(1.0 - no_ignite, 0.0, 1.0).astype(np.float32)

    def step(self, weather_override: Optional[WeatherState] = None) -> WeatherState:
        """Advance simulation by one 10-minute tick using 5 internal 2-min physics sub-steps."""
        w = weather_override or self.get_weather(self.step_index)
        self.last_weather = w
        self.moisture = self._effective_moisture(w)
        p = self.params

        for _ in range(PHYSICS_SUBSTEPS):
            # 1) Compute spread probabilities over sub-step
            prob = self.compute_spread_probability_field(weather=w, dt_minutes=SUBSTEP_MINUTES)
            unburned = self.state == STATE_UNBURNED
            draws = self.rng.random(GRID_SHAPE)
            new_ign = unburned & (draws < prob)

            # 2) Optional long-range downwind ember spotting
            if self.enable_spotting and w.wind_speed_ms >= p.spot_wind_threshold_ms:
                extreme = (self.state == STATE_BURNING) & (self.intensity >= p.spot_intensity_threshold)
                er_idx, ec_idx = np.nonzero(extreme)
                if len(er_idx) > 0:
                    wr, wc = wind_vector_rc(w.wind_speed_ms, w.wind_dir_deg)
                    wm = math.hypot(wr, wc)
                    if wm > 1e-4:
                        ur, uc = wr / wm, wc / wm
                        spot_prob = p.spot_base_prob * min(2.5, w.wind_speed_ms / 7.0)
                        for r0, c0 in zip(er_idx, ec_idx):
                            if self.rng.random() < spot_prob:
                                dist = int(self.rng.integers(p.spot_min_cells, p.spot_max_cells + 1))
                                jitter_r = int(self.rng.integers(-1, 2))
                                jitter_c = int(self.rng.integers(-1, 2))
                                tr = int(np.clip(round(r0 + ur * dist) + jitter_r, 0, GRID_SIZE - 1))
                                tc = int(np.clip(round(c0 + uc * dist) + jitter_c, 0, GRID_SIZE - 1))
                                if self.state[tr, tc] == STATE_UNBURNED and self.retardant[tr, tc] < 0.5 and self.fuel_load[tr, tc] > 0.25:
                                    new_ign[tr, tc] = True
                                    self.ember_events.append((self.step_index, tr, tc))

            # 3) Update active burning cells (fuel consumption, intensity, burnout)
            burning = self.state == STATE_BURNING
            dryness = np.clip(1.0 - self.moisture / max(p.moisture_extinction, 1e-4), 0.0, 1.0)
            burn_rate = (p.burn_rate_base + p.burn_rate_wind_coeff * w.wind_speed_ms + p.burn_rate_dryness_coeff * dryness) * SUBSTEP_MINUTES

            if np.any(burning):
                self.fuel_load[burning] = np.maximum(0.0, self.fuel_load[burning] - burn_rate[burning])
                self.burn_timer[burning] += SUBSTEP_MINUTES
                # Intensity scales with dryness, wind, and remaining fuel load
                target_int = np.clip(
                    (0.32 + 0.045 * w.wind_speed_ms + 0.42 * dryness) * np.clip(self.fuel_load * 1.4, 0.2, 1.0),
                    0.12,
                    1.0,
                )
                self.intensity[burning] = 0.6 * self.intensity[burning] + 0.4 * target_int[burning]
                # Burnout when fuel exhausted
                burned_out = burning & (self.fuel_load <= 0.01)
                self.state[burned_out] = STATE_BURNED
                self.intensity[burned_out] = 0.0

            # 4) Activate newly ignited cells
            if np.any(new_ign):
                self.state[new_ign] = STATE_BURNING
                self.intensity[new_ign] = np.clip(0.45 + 0.35 * dryness[new_ign] + 0.02 * w.wind_speed_ms, 0.35, 0.95)
                self.ignited_at_step[new_ign] = self.step_index
                self.was_burned[new_ign] = True

            # 5) Mild weathering of retardant
            self.retardant = np.maximum(0.0, self.retardant - p.fuel_decay_retardant * SUBSTEP_MINUTES)

        self.step_index += 1
        return w

    def get_active_count(self) -> int:
        return int(np.sum(self.state == STATE_BURNING))

    def get_burned_count(self) -> int:
        return int(np.sum(self.was_burned | (self.state == STATE_BURNING) | (self.state == STATE_BURNED)))

    def get_var_loss(self) -> float:
        lost_mask = self.was_burned | (self.state == STATE_BURNING) | (self.state == STATE_BURNED)
        return float(np.sum(self.value_at_risk[lost_mask]))

    def get_active_perimeter(self) -> List[Tuple[int, int]]:
        """Return active burning cells that have at least one unburned 8-neighbor."""
        burning = self.state == STATE_BURNING
        if not np.any(burning):
            return []
        unburned = self.state == STATE_UNBURNED
        has_unburned = np.zeros(GRID_SHAPE, dtype=bool)
        for dr, dc, _ in NEIGHBORS_8:
            src_r0, src_r1 = max(0, -dr), min(GRID_SIZE, GRID_SIZE - dr)
            src_c0, src_c1 = max(0, -dc), min(GRID_SIZE, GRID_SIZE - dc)
            dst_r0, dst_r1 = max(0, dr), min(GRID_SIZE, GRID_SIZE + dr)
            dst_c0, dst_c1 = max(0, dc), min(GRID_SIZE, GRID_SIZE + dc)
            has_unburned[dst_r0:dst_r1, dst_c0:dst_c1] |= unburned[src_r0:src_r1, src_c0:src_c1]
        rr, cc = np.nonzero(burning & has_unburned)
        return list(zip(rr.tolist(), cc.tolist()))

    def clone_state(self) -> dict:
        """Snapshot mutable state for fast rollback / lookahead rollouts."""
        return {
            "step_index": self.step_index,
            "state": self.state.copy(),
            "fuel_load": self.fuel_load.copy(),
            "moisture": self.moisture.copy(),
            "retardant": self.retardant.copy(),
            "intensity": self.intensity.copy(),
            "burn_timer": self.burn_timer.copy(),
            "was_burned": self.was_burned.copy(),
        }

    def restore_state(self, saved: dict) -> None:
        self.step_index = saved["step_index"]
        self.state = saved["state"].copy()
        self.fuel_load = saved["fuel_load"].copy()
        self.moisture = saved["moisture"].copy()
        self.retardant = saved["retardant"].copy()
        self.intensity = saved["intensity"].copy()
        self.burn_timer = saved["burn_timer"].copy()
        self.was_burned = saved["was_burned"].copy()

    def analytical_multi_horizon_prior(self, horizons: Tuple[int, ...] = (1, 3, 6)) -> dict:
        """Fast deterministic physics rollout (expected occupancy probability) for +10m, +30m, +60m."""
        p_occ = (self.state == STATE_BURNING).astype(np.float32)
        unburned_or_burning = (self.state == STATE_UNBURNED) | (self.state == STATE_BURNING)
        # Soft probability propagation using current physics spread kernel
        results = {}
        max_h = max(horizons)
        state_proxy = self.state.copy()
        for h in range(1, max_h + 1):
            w = self.get_weather(self.step_index + h - 1)
            # One 10-min step probability from current burning probability
            step_p = self.compute_spread_probability_field(
                weather=w,
                dt_minutes=10.0,
                state_override=state_proxy,
            )
            # Soft expansion weighted by upstream occupancy
            p_occ = np.where(unburned_or_burning, np.clip(np.maximum(p_occ, step_p), 0.0, 1.0), 0.0)
            if h in horizons:
                results[h] = np.where(self.state == STATE_UNBURNED, p_occ, 0.0).astype(np.float32)
            # Promote high-probability cells to proxy burning so next horizon marches forward
            state_proxy = np.where((state_proxy == STATE_UNBURNED) & (p_occ >= 0.34), STATE_BURNING, state_proxy)
        return results

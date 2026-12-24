"""Firefighting unit state machine and roster loader."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from fireline.core.config import DEFAULT_UNIT_SPECS, UnitSpec

STATUS_IDLE = "IDLE"
STATUS_MOVING = "MOVING"
STATUS_SUPPRESSING = "SUPPRESSING"
STATUS_REFILLING = "REFILLING"
STATUS_RETURNING = "RETURNING"
STATUS_DISABLED = "DISABLED"


@dataclass
class FirefightingUnit:
    """Mutable state of an individual firefighting resource."""

    unit_id: str
    unit_type: str
    base_row: int
    base_col: int
    row: float
    col: float
    speed_cells_per_step: float
    max_capacity: float
    capacity_remaining: float
    action_radius: int
    retardant_power: float
    cooldown_steps: int
    cooldown_left: int = 0
    is_aerial: bool = False
    safety_max_intensity: float = 0.62
    status: str = STATUS_IDLE
    target: Optional[Tuple[int, int]] = None
    target_mode: str = "direct"  # "direct" | "indirect"
    path: List[Tuple[int, int]] = field(default_factory=list)
    total_distance_cells: float = 0.0
    actions_taken: int = 0
    cells_suppressed: int = 0
    trail: List[Tuple[int, int]] = field(default_factory=list)
    disabled: bool = False

    def __post_init__(self) -> None:
        if not self.trail:
            self.trail = [(int(round(self.row)), int(round(self.col)))]

    @property
    def cell(self) -> Tuple[int, int]:
        return int(round(self.row)), int(round(self.col))

    def set_disabled(self, disabled: bool) -> None:
        self.disabled = disabled
        if disabled:
            self.status = STATUS_DISABLED
            self.target = None
            self.path = []
        elif self.status == STATUS_DISABLED:
            self.status = STATUS_IDLE

    def record_trail(self, max_len: int = 36) -> None:
        pos = self.cell
        if not self.trail or self.trail[-1] != pos:
            self.trail.append(pos)
            if len(self.trail) > max_len:
                self.trail = self.trail[-max_len:]

    def to_dict(self) -> dict:
        return {
            "unit_id": self.unit_id,
            "unit_type": self.unit_type,
            "row": round(self.row, 2),
            "col": round(self.col, 2),
            "base_row": self.base_row,
            "base_col": self.base_col,
            "status": self.status,
            "capacity_remaining": round(self.capacity_remaining, 2),
            "max_capacity": round(self.max_capacity, 2),
            "cooldown_left": self.cooldown_left,
            "action_radius": self.action_radius,
            "is_aerial": self.is_aerial,
            "target": list(self.target) if self.target is not None else None,
            "target_mode": self.target_mode,
            "total_distance_km": round(self.total_distance_cells * 0.1, 2),
            "actions_taken": self.actions_taken,
            "cells_suppressed": self.cells_suppressed,
            "trail": self.trail[-24:],
            "disabled": self.disabled,
        }


def build_units_from_snapshot(snapshot: dict) -> List[FirefightingUnit]:
    """Construct fresh FirefightingUnit list from processed snapshot (or defaults)."""
    raw_units = snapshot.get("units") or []
    units: List[FirefightingUnit] = []
    if raw_units:
        for u in raw_units:
            units.append(
                FirefightingUnit(
                    unit_id=str(u["unit_id"]),
                    unit_type=str(u["unit_type"]),
                    base_row=int(u["base_row"]),
                    base_col=int(u["base_col"]),
                    row=float(u["base_row"]),
                    col=float(u["base_col"]),
                    speed_cells_per_step=float(u["speed_cells_per_step"]),
                    max_capacity=float(u["max_capacity"]),
                    capacity_remaining=float(u["max_capacity"]),
                    action_radius=int(u["action_radius"]),
                    retardant_power=float(u["retardant_power"]),
                    cooldown_steps=int(u["cooldown_steps"]),
                    is_aerial=bool(u.get("is_aerial", False)),
                    safety_max_intensity=float(u.get("safety_max_intensity", 0.62)),
                )
            )
    else:
        for spec in DEFAULT_UNIT_SPECS:
            units.append(_from_spec(spec))
    return units


def _from_spec(s: UnitSpec) -> FirefightingUnit:
    return FirefightingUnit(
        unit_id=s.unit_id,
        unit_type=s.unit_type,
        base_row=s.base_row,
        base_col=s.base_col,
        row=float(s.base_row),
        col=float(s.base_col),
        speed_cells_per_step=s.speed_cells_per_step,
        max_capacity=s.max_capacity,
        capacity_remaining=s.max_capacity,
        action_radius=s.action_radius,
        retardant_power=s.retardant_power,
        cooldown_steps=s.cooldown_steps,
        is_aerial=s.is_aerial,
        safety_max_intensity=s.safety_max_intensity,
    )

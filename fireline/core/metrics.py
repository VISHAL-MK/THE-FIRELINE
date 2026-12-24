"""KPI computation, multi-seed aggregation, and ML evaluation metrics."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss


def compute_episode_kpis(
    sim,
    units: list,
    contained_step: Optional[int],
    unmitigated_burned_ha: Optional[float] = None,
    avg_tick_ms: float = 0.0,
    total_steps: int = 0,
) -> dict:
    """Compute standardized hackathon KPIs for one completed simulation episode."""
    burned_ha = float(sim.get_burned_count())
    var_loss = float(sim.get_var_loss())
    total_dist_km = float(sum(u.total_distance_cells for u in units) * 0.1)
    water_spent = float(sim.water_spent_total)
    containment_min = float(contained_step * 10.0) if contained_step is not None else float(total_steps * 10.0)

    if unmitigated_burned_ha is not None:
        hectares_saved = max(0.0, unmitigated_burned_ha - burned_ha)
    else:
        hectares_saved = 0.0
    resource_efficiency = hectares_saved / max(water_spent, 1.0)

    return {
        "burned_area_ha": round(burned_ha, 2),
        "active_at_end": int(sim.get_active_count()),
        "contained": contained_step is not None,
        "containment_time_min": round(containment_min, 1),
        "var_loss": round(var_loss, 3),
        "total_travel_km": round(total_dist_km, 2),
        "water_spent": round(water_spent, 2),
        "hectares_saved": round(hectares_saved, 2),
        "resource_efficiency": round(resource_efficiency, 3),
        "ember_spots": len(sim.ember_events),
        "avg_tick_ms": round(avg_tick_ms, 2),
    }


def aggregate_kpis(episodes: List[dict]) -> Dict[str, dict]:
    """Return mean, std, min, max for each numeric KPI across seeds."""
    keys = [
        "burned_area_ha",
        "containment_time_min",
        "var_loss",
        "total_travel_km",
        "water_spent",
        "hectares_saved",
        "resource_efficiency",
        "avg_tick_ms",
    ]
    out: Dict[str, dict] = {}
    for k in keys:
        vals = np.array([float(ep[k]) for ep in episodes], dtype=np.float64)
        out[k] = {
            "mean": round(float(vals.mean()), 3),
            "std": round(float(vals.std(ddof=0)), 3),
            "min": round(float(vals.min()), 3),
            "max": round(float(vals.max()), 3),
        }
    out["containment_rate"] = {
        "mean": round(float(np.mean([1.0 if ep["contained"] else 0.0 for ep in episodes])), 3),
        "std": 0.0,
    }
    return out


def compute_classification_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.35) -> dict:
    """Compute PR-AUC, IoU/Dice, and Brier Score for spatial wildfire forecasts."""
    yt = np.asarray(y_true).astype(np.int32).ravel()
    yp = np.clip(np.asarray(y_prob).astype(np.float64).ravel(), 0.0, 1.0)
    if yt.size == 0:
        return {"pr_auc": 0.0, "iou": 0.0, "dice": 0.0, "brier": 0.0, "pos_rate": 0.0}

    pos_rate = float(yt.mean())
    pr_auc = float(average_precision_score(yt, yp)) if 0.0 < pos_rate < 1.0 else 0.0
    brier = float(brier_score_loss(yt, yp))

    pred = (yp >= threshold).astype(np.int32)
    inter = int(np.sum((pred == 1) & (yt == 1)))
    union = int(np.sum((pred == 1) | (yt == 1)))
    iou = float(inter / union) if union > 0 else 1.0
    dice = float((2 * inter) / (int(pred.sum()) + int(yt.sum()))) if (int(pred.sum()) + int(yt.sum())) > 0 else 1.0

    return {
        "pr_auc": round(pr_auc, 4),
        "iou": round(iou, 4),
        "dice": round(dice, 4),
        "brier": round(brier, 4),
        "pos_rate": round(pos_rate, 4),
        "threshold": threshold,
    }

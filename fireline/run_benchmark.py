"""Identical-seed multi-seed benchmark runner: Baseline (Greedy) vs. Optimised (AI + Hungarian).

Usage:
    python -m fireline.run_benchmark --seeds 12 --steps 42 --train-ai
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from fireline.agents.baseline import GreedyBaselineDispatcher
from fireline.agents.optimizer import RiskWeightedHungarianOptimizer
from fireline.agents.unit import build_units_from_snapshot
from fireline.core.config import BENCHMARK_DIR, GRID_SIZE, PROCESSED_DATA_DIR, RAW_DATA_DIR
from fireline.core.metrics import aggregate_kpis, compute_episode_kpis
from fireline.core.physics_sim import WildfireSim
from fireline.core.preprocess import load_snapshot, run_preprocessing
from fireline.data.generate_sample_data import generate_raw_datasets
from fireline.ml.ignition_model import IgnitionRiskModel
from fireline.ml.spread_model import SpreadForecastModel


def ensure_data_and_models(force_train: bool = False) -> Tuple[dict, IgnitionRiskModel, SpreadForecastModel]:
    """Ensure raw data, preprocessed snapshot, and AI models exist locally (100% offline)."""
    if not (RAW_DATA_DIR / "terrain_grid.csv").exists():
        print("[setup] Generating realistic synthetic raw dataset...")
        generate_raw_datasets(RAW_DATA_DIR)

    snap_path = PROCESSED_DATA_DIR / "snapshot_v1.npz"
    if not snap_path.exists():
        print("[setup] Running preprocessing pipeline...")
        _, report = run_preprocessing(RAW_DATA_DIR, PROCESSED_DATA_DIR)
        print(
            f"[setup] Preprocessed {report['terrain']['rows_ingested']} terrain rows "
            f"(dups={report['terrain']['duplicates_removed']}, "
            f"conflicts={report['terrain']['conflicts_resolved']}, "
            f"outliers={report['terrain']['outliers_total']})"
        )

    snapshot = load_snapshot(snap_path)

    ign_model = IgnitionRiskModel()
    if force_train or not ign_model.load():
        print("[ml] Training ignition vulnerability model (spatial quadrant holdout)...")
        m = ign_model.train(snapshot)
        print(f"[ml] Ignition ({m['backend']}): PR-AUC={m['pr_auc']}, Brier={m['brier']}")

    spr_model = SpreadForecastModel()
    if force_train or not spr_model.load():
        print("[ml] Training physics-residual spread forecast model (+10m/+30m/+60m, scenario holdout)...")
        sm = spr_model.train(snapshot, n_train_scenarios=10, n_val_scenarios=4, episode_steps=22)
        for hz, vals in sm["horizons"].items():
            p = vals["physics_prior"]
            a = vals["ai_residual"]
            print(
                f"[ml] Spread {hz}: Prior PR-AUC={p['pr_auc']} IoU={p['iou']} Brier={p['brier']} "
                f"| AI-Residual PR-AUC={a['pr_auc']} IoU={a['iou']} Brier={a['brier']}"
            )

    return snapshot, ign_model, spr_model


def sample_ignition_points(snapshot: dict, seed: int) -> List[Tuple[int, int]]:
    """Pick deterministic established initial fire front (~7-9 cells) facing high-VAR NE assets.

    Represents a realistic detected wildfire after ~30 minutes of initial growth so units
    face an active head/flank containment problem instead of extinguishing 1 cell on tick 0.
    """
    rng = np.random.default_rng(seed + 9001)
    water = snapshot["water_mask"].astype(bool)
    veg = snapshot["vegetation"]
    for _ in range(200):
        r = int(rng.integers(24, 44))
        c = int(rng.integers(14, 34))
        if not water[r, c] and veg[r, c] > 0.45:
            pts = []
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if abs(dr) + abs(dc) <= 1 or (dr == -1 and dc == 1) or (dr == 0 and dc == 2):
                        nr, nc = int(np.clip(r + dr, 1, GRID_SIZE - 2)), int(np.clip(c + dc, 1, GRID_SIZE - 2))
                        if not water[nr, nc] and veg[nr, nc] > 0.25:
                            pts.append((nr, nc))
            # Add a short downwind tongue to make head-fire interception matter immediately
            nr, nc = int(np.clip(r - 2, 1, GRID_SIZE - 2)), int(np.clip(c + 2, 1, GRID_SIZE - 2))
            if not water[nr, nc] and veg[nr, nc] > 0.25:
                pts.append((nr, nc))
            if len(pts) >= 5:
                return pts
    return [(36, 22), (35, 22), (37, 22), (36, 21), (36, 23), (35, 23), (34, 24)]


def run_single_episode(
    snapshot: dict,
    strategy: str,
    seed: int,
    ignitions: List[Tuple[int, int]],
    steps: int,
    spread_model: Optional[SpreadForecastModel] = None,
    wind_shift_override: Optional[Tuple[int, float, float]] = None,
    unmitigated_burned_ha: Optional[float] = None,
) -> dict:
    bases = [tuple(b) for b in snapshot["bases"].tolist()]
    sim = WildfireSim(snapshot, seed=seed, enable_spotting=True, wind_shift_override=wind_shift_override)
    sim.reset(ignitions=ignitions, seed=seed)
    units = build_units_from_snapshot(snapshot)

    if strategy == "none":
        dispatcher = None
    elif strategy == "baseline":
        dispatcher = GreedyBaselineDispatcher(bases)
    elif strategy == "optimized":
        dispatcher = RiskWeightedHungarianOptimizer(bases, replan_interval=2, top_k_targets=28)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    contained_step: Optional[int] = None
    tick_ms_list: List[float] = []

    for t in range(steps):
        t0 = time.perf_counter()
        if dispatcher is not None:
            if strategy == "optimized" and spread_model is not None:
                # Recompute AI forecast when replanning or every 2 ticks
                if t % 2 == 0 or dispatcher._steps_since_plan >= dispatcher.replan_interval:
                    preds = spread_model.predict_horizons(sim)
                    p30, p60 = preds[3], preds[6]
                else:
                    p30, p60 = None, None
                dispatcher.act(sim, units, forecast_30m=p30, forecast_60m=p60)
            else:
                dispatcher.act(sim, units)

        sim.step()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        tick_ms_list.append(elapsed_ms)

        if contained_step is None and sim.get_active_count() == 0:
            contained_step = t + 1
            if strategy == "none":
                break

    avg_ms = float(np.mean(tick_ms_list)) if tick_ms_list else 0.0
    return compute_episode_kpis(
        sim,
        units,
        contained_step=contained_step,
        unmitigated_burned_ha=unmitigated_burned_ha,
        avg_tick_ms=avg_ms,
        total_steps=steps,
    )


def run_benchmark(n_seeds: int = 12, steps: int = 42, force_train: bool = False) -> dict:
    snapshot, ign_model, spr_model = ensure_data_and_models(force_train=force_train)

    base_eps = []
    opt_eps = []
    shift_base_eps = []
    shift_opt_eps = []

    seeds = [42 + i * 17 for i in range(n_seeds)]
    print(f"\n[benchmark] Running {n_seeds} identical-seed scenarios ({steps} ticks = {steps*10} min each)...")
    for i, seed in enumerate(seeds):
        ignitions = sample_ignition_points(snapshot, seed)
        unmit = run_single_episode(snapshot, "none", seed, ignitions, steps)
        b = run_single_episode(snapshot, "baseline", seed, ignitions, steps, unmitigated_burned_ha=unmit["burned_area_ha"])
        o = run_single_episode(
            snapshot, "optimized", seed, ignitions, steps, spread_model=spr_model, unmitigated_burned_ha=unmit["burned_area_ha"]
        )
        base_eps.append(b)
        opt_eps.append(o)

        # Wind-shift stress test (+55 deg sudden veer & 1.25x gust at step 10)
        ws_override = (10, 55.0, 1.25)
        unmit_s = run_single_episode(snapshot, "none", seed, ignitions, steps, wind_shift_override=ws_override)
        bs = run_single_episode(
            snapshot, "baseline", seed, ignitions, steps, wind_shift_override=ws_override, unmitigated_burned_ha=unmit_s["burned_area_ha"]
        )
        os_ = run_single_episode(
            snapshot,
            "optimized",
            seed,
            ignitions,
            steps,
            spread_model=spr_model,
            wind_shift_override=ws_override,
            unmitigated_burned_ha=unmit_s["burned_area_ha"],
        )
        shift_base_eps.append(bs)
        shift_opt_eps.append(os_)

        print(
            f"  seed={seed:3d} | Burned: Base={b['burned_area_ha']:6.1f} vs Opt={o['burned_area_ha']:6.1f} ha "
            f"| VAR Loss: {b['var_loss']:5.2f} vs {o['var_loss']:5.2f} "
            f"| Shift Burned: {bs['burned_area_ha']:6.1f} vs {os_['burned_area_ha']:6.1f} ha"
        )

    base_agg = aggregate_kpis(base_eps)
    opt_agg = aggregate_kpis(opt_eps)
    shift_base_agg = aggregate_kpis(shift_base_eps)
    shift_opt_agg = aggregate_kpis(shift_opt_eps)

    def pct_change(opt_v: float, base_v: float) -> float:
        return round(((opt_v - base_v) / max(abs(base_v), 1e-6)) * 100.0, 1)

    gains = {
        "burned_area_pct": pct_change(opt_agg["burned_area_ha"]["mean"], base_agg["burned_area_ha"]["mean"]),
        "var_loss_pct": pct_change(opt_agg["var_loss"]["mean"], base_agg["var_loss"]["mean"]),
        "containment_time_pct": pct_change(opt_agg["containment_time_min"]["mean"], base_agg["containment_time_min"]["mean"]),
        "travel_km_pct": pct_change(opt_agg["total_travel_km"]["mean"], base_agg["total_travel_km"]["mean"]),
        "efficiency_pct": pct_change(opt_agg["resource_efficiency"]["mean"], base_agg["resource_efficiency"]["mean"]),
        "wind_shift_burned_pct": pct_change(shift_opt_agg["burned_area_ha"]["mean"], shift_base_agg["burned_area_ha"]["mean"]),
    }

    summary = {
        "n_seeds": n_seeds,
        "steps_per_episode": steps,
        "seeds": seeds,
        "baseline": base_agg,
        "optimized": opt_agg,
        "wind_shift_baseline": shift_base_agg,
        "wind_shift_optimized": shift_opt_agg,
        "percent_delta_opt_vs_base": gains,
        "ai_metrics": {
            "ignition": ign_model.metrics,
            "spread": spr_model.metrics,
        },
        "episodes": {
            "baseline": base_eps,
            "optimized": opt_eps,
        },
    }

    BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
    out_json = BENCHMARK_DIR / "benchmark_summary.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== BENCHMARK SUMMARY (Mean ± Std across identical seeds) ===")
    rows = [
        ("Total Burned Area (ha)", "burned_area_ha", "burned_area_pct"),
        ("Containment Time (min)", "containment_time_min", "containment_time_pct"),
        ("High-Value Asset Loss", "var_loss", "var_loss_pct"),
        ("Total Travel Distance (km)", "total_travel_km", "travel_km_pct"),
        ("Resource Efficiency (ha/drop)", "resource_efficiency", "efficiency_pct"),
        ("Offline Tick Compute (ms)", "avg_tick_ms", None),
    ]
    for label, key, gkey in rows:
        bm, bs_ = base_agg[key]["mean"], base_agg[key]["std"]
        om, os_ = opt_agg[key]["mean"], opt_agg[key]["std"]
        d = f"{gains[gkey]:+.1f}%" if gkey else "-"
        print(f"  {label:<30} | Base: {bm:7.2f} ± {bs_:5.2f} | Opt: {om:7.2f} ± {os_:5.2f} | Delta: {d}")
    print(
        f"  {'Wind-Shift Burned (ha)':<30} | Base: {shift_base_agg['burned_area_ha']['mean']:7.2f} ± {shift_base_agg['burned_area_ha']['std']:5.2f} "
        f"| Opt: {shift_opt_agg['burned_area_ha']['mean']:7.2f} ± {shift_opt_agg['burned_area_ha']['std']:5.2f} "
        f"| Delta: {gains['wind_shift_burned_pct']:+.1f}%"
    )
    print(f"\nSaved benchmark report: {out_json}")

    _try_export_chart(summary, BENCHMARK_DIR / "benchmark_comparison.png")
    return summary


def _try_export_chart(summary: dict, out_path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        b = summary["baseline"]
        o = summary["optimized"]
        sb = summary["wind_shift_baseline"]
        so = summary["wind_shift_optimized"]

        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0), facecolor="#0d131a")
        panels = [
            ("Burned Area (ha)", [b["burned_area_ha"]["mean"], o["burned_area_ha"]["mean"]], [b["burned_area_ha"]["std"], o["burned_area_ha"]["std"]]),
            ("High-Value Asset Loss", [b["var_loss"]["mean"], o["var_loss"]["mean"]], [b["var_loss"]["std"], o["var_loss"]["std"]]),
            ("Wind-Shift Burned (ha)", [sb["burned_area_ha"]["mean"], so["burned_area_ha"]["mean"]], [sb["burned_area_ha"]["std"], so["burned_area_ha"]["std"]]),
        ]
        for ax, (title, vals, errs) in zip(axes, panels):
            ax.set_facecolor("#141d28")
            # Clamp lower error bar at 0 since area/loss cannot be negative
            lower = [min(v, e) for v, e in zip(vals, errs)]
            upper = errs
            bars = ax.bar(
                ["Baseline\n(Greedy)", "Optimised\n(AI + Hungarian)"],
                vals,
                yerr=[lower, upper],
                capsize=5,
                error_kw={"ecolor": "#cbd5e1", "elinewidth": 1.4, "capthick": 1.4},
                color=["#e06c47", "#2dd4bf"],
                edgecolor="#0d131a",
                linewidth=1.2,
            )
            ax.set_title(title, color="#e6edf3", fontsize=11, fontweight="bold", pad=10)
            ax.set_ylim(bottom=0, top=max(v + u for v, u in zip(vals, upper)) * 1.18)
            ax.tick_params(colors="#a6b6c8")
            ax.grid(axis="y", color="#243242", linestyle="--", alpha=0.6)
            for spine in ax.spines.values():
                spine.set_color("#243242")
            for bar, v, u in zip(bars, vals, upper):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    v + u + (max(vals) * 0.045),
                    f"{v:.1f}",
                    ha="center",
                    va="bottom",
                    color="#ffffff",
                    fontsize=10,
                    fontweight="bold",
                )
        fig.suptitle("MISSION 01 — THE FIRELINE: Identical-Seed Multi-Run Benchmark", color="#ffffff", fontsize=13, fontweight="bold")
        plt.tight_layout()
        plt.savefig(out_path, dpi=140, facecolor="#0d131a")
        plt.close(fig)
        print(f"Saved slide-ready chart: {out_path}")
    except Exception as exc:
        print(f"[warn] Could not export Matplotlib chart: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run THE FIRELINE Baseline vs Optimised benchmark")
    parser.add_argument("--seeds", type=int, default=12, help="Number of randomized identical-seed scenarios")
    parser.add_argument("--steps", type=int, default=42, help="10-min simulation steps per episode")
    parser.add_argument("--train-ai", action="store_true", help="Force re-training of ignition and spread AI models")
    args = parser.parse_args()
    run_benchmark(n_seeds=args.seeds, steps=args.steps, force_train=args.train_ai)


if __name__ == "__main__":
    main()

"""Physics-residual multi-horizon (+10m, +30m, +60m) wildfire spread forecast model.

Architecture:
- Generates varied simulation rollout scenarios (ignitions, wind shifts, moisture regimes)
- Extracts vectorized 3x3 & 5x5 neighborhood burning/fuel/retardant patches + wind vector
  + wind-slope alignment + analytical physics spread prior
- Uses XGBoost (LightGBM / sklearn fallback) per horizon with `base_margin` / physics-prior
  residual blending so the model never predicts absurd jumps across lakes or upwind voids
- Strictly splits TRAIN and VALIDATION by SCENARIO ID (zero leakage across ticks/cells)
- Reports PR-AUC, IoU/Dice, and Brier Score comparing Physics Prior vs. AI Physics-Residual
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
from scipy.ndimage import uniform_filter

from fireline.core.config import (
    GRID_SHAPE,
    GRID_SIZE,
    MODELS_DIR,
    STATE_BURNED,
    STATE_BURNING,
    STATE_NON_BURNABLE,
    STATE_SUPPRESSED,
    STATE_UNBURNED,
)
from fireline.core.metrics import compute_classification_metrics
from fireline.core.physics_sim import WildfireSim
from fireline.core.preprocess import compute_wind_slope_alignment, wind_vector_rc

HORIZONS: Tuple[int, ...] = (1, 3, 6)  # +10m, +30m, +60m


def _make_regressor_or_clf(seed: int = 42):
    try:
        from lightgbm import LGBMClassifier  # type: ignore

        return "lightgbm", LGBMClassifier(
            n_estimators=110,
            max_depth=5,
            learning_rate=0.07,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=seed,
            verbose=-1,
        )
    except Exception:
        pass
    try:
        from xgboost import XGBClassifier  # type: ignore

        return "xgboost", XGBClassifier(
            n_estimators=110,
            max_depth=4,
            learning_rate=0.07,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="logloss",
            random_state=seed,
            n_jobs=2,
        )
    except Exception:
        pass
    from sklearn.ensemble import HistGradientBoostingClassifier

    return "sklearn_hgb", HistGradientBoostingClassifier(
        max_iter=110,
        max_depth=5,
        learning_rate=0.07,
        random_state=seed,
    )


def _upwind_burning_signal(burning_f: np.ndarray, wind_dir_deg: float, shift_dist: int = 1) -> np.ndarray:
    """Sample burning fraction directly upwind of each cell (directional awareness)."""
    wr, wc = wind_vector_rc(1.0, wind_dir_deg)
    # Upwind offset is opposite wind travel direction
    dr = int(round(-wr * shift_dist))
    dc = int(round(-wc * shift_dist))
    out = np.zeros_like(burning_f)
    src_r0, src_r1 = max(0, -dr), min(GRID_SIZE, GRID_SIZE - dr)
    src_c0, src_c1 = max(0, -dc), min(GRID_SIZE, GRID_SIZE - dc)
    dst_r0, dst_r1 = max(0, dr), min(GRID_SIZE, GRID_SIZE + dr)
    dst_c0, dst_c1 = max(0, dc), min(GRID_SIZE, GRID_SIZE + dc)
    out[dst_r0:dst_r1, dst_c0:dst_c1] = burning_f[src_r0:src_r1, src_c0:src_c1]
    return out


def extract_spread_feature_maps(
    sim: WildfireSim,
    priors: Dict[int, np.ndarray],
    horizon: int,
    extra_channels: Optional[dict] = None,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Build (4096, F) features + candidate unburned-within-reach mask for a given horizon."""
    w = sim.last_weather
    burning_f = (sim.state == STATE_BURNING).astype(np.float32)
    burned_f = (sim.state == STATE_BURNED).astype(np.float32)
    int_f = sim.intensity.astype(np.float32)
    ret_f = sim.retardant.astype(np.float32)
    fuel_f = sim.fuel_load.astype(np.float32)
    moist_f = sim.moisture.astype(np.float32)

    # Neighbor-aggregated 3x3 and 5x5 patches
    burn_3x3 = uniform_filter(burning_f, size=3, mode="constant")
    burn_5x5 = uniform_filter(burning_f, size=5, mode="constant")
    burn_7x7 = uniform_filter(burning_f, size=7, mode="constant")
    int_3x3 = uniform_filter(int_f, size=3, mode="constant")
    ret_3x3 = uniform_filter(ret_f, size=3, mode="constant")

    # Directional upwind signals (1, 2, and 3 cells upwind)
    upwind_1 = _upwind_burning_signal(burning_f, w.wind_dir_deg, shift_dist=1)
    upwind_2 = _upwind_burning_signal(burning_f, w.wind_dir_deg, shift_dist=2)
    upwind_3 = _upwind_burning_signal(burning_f, w.wind_dir_deg, shift_dist=3)

    # Wind vector & wind-slope alignment
    wr, wc = wind_vector_rc(w.wind_speed_ms, w.wind_dir_deg)
    ws_align = compute_wind_slope_alignment(sim.grad_r, sim.grad_c, w.wind_speed_ms, w.wind_dir_deg)
    physics_prior = priors[horizon].astype(np.float32)

    # Also include 1-step & 3-step physics priors as multi-scale context
    p1 = priors.get(1, physics_prior).astype(np.float32)

    names = [
        "physics_prior",
        "physics_p1",
        "burn_3x3",
        "burn_5x5",
        "burn_7x7",
        "int_3x3",
        "upwind_1",
        "upwind_2",
        "upwind_3",
        "fuel_load",
        "moisture",
        "retardant",
        "ret_3x3",
        "slope_mag",
        "wind_slope_align",
        "wr",
        "wc",
        "wind_speed_ms",
        "burned_frac_local",
    ]
    maps = [
        physics_prior,
        p1,
        burn_3x3,
        burn_5x5,
        burn_7x7,
        int_3x3,
        upwind_1,
        upwind_2,
        upwind_3,
        fuel_f,
        moist_f,
        ret_f,
        ret_3x3,
        sim.slope_mag.astype(np.float32),
        ws_align.astype(np.float32),
        np.full(GRID_SHAPE, wr, dtype=np.float32),
        np.full(GRID_SHAPE, wc, dtype=np.float32),
        np.full(GRID_SHAPE, w.wind_speed_ms, dtype=np.float32),
        uniform_filter(burned_f, size=3, mode="constant"),
    ]

    # Modular hook for THE BLACKOUT (staleness, missing_mask, conflict_variance)
    if extra_channels:
        for k, arr in extra_channels.items():
            names.append(k)
            maps.append(np.asarray(arr, dtype=np.float32))

    # Candidate unburned cells near active fire (saves huge compute & keeps class balance crisp)
    reach_size = 7 if horizon == 1 else (11 if horizon == 3 else 15)
    near_fire = uniform_filter(burning_f, size=reach_size, mode="constant") > 0.0
    cand_mask = (sim.state == STATE_UNBURNED) & (near_fire | (physics_prior > 0.01))

    X = np.stack([m.ravel() for m in maps], axis=1)
    return X, cand_mask.ravel(), names


def _logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-4, 1.0 - 1e-4)
    return np.log(pc / (1.0 - pc))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -16.0, 16.0)))


class SpreadForecastModel:
    """Multi-horizon (+10m, +30m, +60m) physics-residual spread probability forecaster."""

    def __init__(self, model_dir: Path = MODELS_DIR) -> None:
        self.model_dir = model_dir
        self.backend_name: str = "untrained"
        self.models: Dict[int, object] = {}
        self.blend_weights: Dict[int, float] = {1: 0.65, 3: 0.60, 6: 0.55}
        self.feature_names: List[str] = []
        self.metrics: dict = {}

    def train(
        self,
        snapshot: dict,
        n_train_scenarios: int = 10,
        n_val_scenarios: int = 4,
        episode_steps: int = 24,
        seed: int = 101,
    ) -> dict:
        """Roll out diverse simulation scenarios and train residual models with scenario-level split."""
        rng = np.random.default_rng(seed)
        total_scenarios = n_train_scenarios + n_val_scenarios

        # Buffers per horizon
        data_train: Dict[int, Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]] = {
            h: ([], [], []) for h in HORIZONS
        }
        data_val: Dict[int, Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]] = {
            h: ([], [], []) for h in HORIZONS
        }

        water = snapshot["water_mask"].astype(bool)
        valid_coords = np.argwhere(~water & (snapshot["vegetation"] > 0.35))

        for sc_idx in range(total_scenarios):
            is_val = sc_idx >= n_train_scenarios
            sc_seed = seed + sc_idx * 37
            pick = valid_coords[int(rng.integers(0, len(valid_coords)))]
            # Avoid edges
            ir = int(np.clip(pick[0], 10, GRID_SIZE - 11))
            ic = int(np.clip(pick[1], 10, GRID_SIZE - 11))

            wind_delta = float(rng.uniform(-120.0, 120.0))
            speed_mult = float(rng.uniform(0.65, 1.45))
            sim = WildfireSim(
                snapshot,
                seed=sc_seed,
                enable_spotting=True,
                wind_shift_override=(0, wind_delta, speed_mult),
            )
            sim.reset(ignitions=[(ir, ic), (min(GRID_SIZE - 2, ir + 1), ic)], seed=sc_seed)
            # Mild moisture regime variation
            sim.live_moisture_offset = float(rng.uniform(-0.04, 0.03))

            # Occasionally simulate partial suppression lines so model learns retardant blocking!
            if sc_idx % 3 == 0:
                sr = int(np.clip(ir + rng.integers(-6, 7), 4, GRID_SIZE - 5))
                sc = int(np.clip(ic + rng.integers(-6, 7), 4, GRID_SIZE - 5))
                sim.apply_suppression(sr, sc, retardant_add=0.85, radius=1, is_firebreak=True, water_cost=0.0)

            # Record full trajectory states & extracted features
            hist_feats = []
            hist_masks = []
            hist_priors = []
            hist_burned = []

            for t in range(episode_steps):
                priors = sim.analytical_multi_horizon_prior(horizons=HORIZONS)
                f_dict = {}
                m_dict = {}
                for h in HORIZONS:
                    X_h, mask_h, names = extract_spread_feature_maps(sim, priors, h)
                    self.feature_names = names
                    f_dict[h] = X_h
                    m_dict[h] = mask_h
                hist_feats.append(f_dict)
                hist_masks.append(m_dict)
                hist_priors.append(priors)
                hist_burned.append(((sim.state == STATE_BURNING) | (sim.state == STATE_BURNED)).astype(np.uint8).ravel())
                sim.step()
                if sim.get_active_count() == 0:
                    break

            T = len(hist_burned)
            target_store = data_val if is_val else data_train
            # Sample every 2nd tick to keep training super fast & low redundancy
            for t in range(0, T, 2):
                for h in HORIZONS:
                    if t + h >= T:
                        continue
                    mask = hist_masks[t][h]
                    if not np.any(mask):
                        continue
                    X_sub = hist_feats[t][h][mask]
                    y_sub = hist_burned[t + h][mask]
                    p_sub = hist_priors[t][h].ravel()[mask]
                    # Cap samples per tick to keep dataset compact & balanced
                    if len(y_sub) > 260:
                        sel = rng.choice(len(y_sub), size=260, replace=False)
                        X_sub = X_sub[sel]
                        y_sub = y_sub[sel]
                        p_sub = p_sub[sel]
                    target_store[h][0].append(X_sub)
                    target_store[h][1].append(y_sub)
                    target_store[h][2].append(p_sub)

        metrics_by_horizon: dict = {}
        for h in HORIZONS:
            X_tr = np.vstack(data_train[h][0])
            y_tr = np.concatenate(data_train[h][1])
            X_va = np.vstack(data_val[h][0])
            y_va = np.concatenate(data_val[h][1])
            p_va_prior = np.concatenate(data_val[h][2])

            backend, clf = _make_regressor_or_clf(seed=seed + h)
            self.backend_name = backend
            clf.fit(X_tr, y_tr)
            self.models[h] = clf

            p_va_ai = clf.predict_proba(X_va)[:, 1]
            # Calibrated logit-space blend with analytical physics prior (physics-residual guardrail)
            w_ai = self.blend_weights[h]
            p_va_blend = _sigmoid(w_ai * _logit(p_va_ai) + (1.0 - w_ai) * _logit(p_va_prior))

            metrics_by_horizon[f"+{h*10}m"] = {
                "physics_prior": compute_classification_metrics(y_va, p_va_prior, threshold=0.35),
                "ai_residual": compute_classification_metrics(y_va, p_va_blend, threshold=0.35),
                "ai_only": compute_classification_metrics(y_va, p_va_ai, threshold=0.35),
                "train_samples": int(len(y_tr)),
                "val_samples": int(len(y_va)),
            }

        self.metrics = {
            "backend": self.backend_name,
            "split": f"scenario_holdout ({n_train_scenarios} train / {n_val_scenarios} val)",
            "horizons": metrics_by_horizon,
        }
        self.save()
        return self.metrics

    def predict_horizons(
        self,
        sim: WildfireSim,
        extra_channels: Optional[dict] = None,
    ) -> Dict[int, np.ndarray]:
        """Predict (64, 64) spread probability maps for +10m, +30m, +60m horizons."""
        priors = sim.analytical_multi_horizon_prior(horizons=HORIZONS)
        if not self.models:
            return priors

        outputs: Dict[int, np.ndarray] = {}
        for h in HORIZONS:
            prior_h = priors[h]
            clf = self.models.get(h)
            if clf is None:
                outputs[h] = prior_h
                continue
            X_h, mask_h, _ = extract_spread_feature_maps(sim, priors, h, extra_channels=extra_channels)
            out = np.zeros(GRID_SIZE * GRID_SIZE, dtype=np.float32)
            if np.any(mask_h):
                p_ai = clf.predict_proba(X_h[mask_h])[:, 1].astype(np.float32)
                w_ai = self.blend_weights[h]
                out[mask_h] = _sigmoid(w_ai * _logit(p_ai) + (1.0 - w_ai) * _logit(prior_h.ravel()[mask_h])).astype(np.float32)
            # Guardrail: non-burnable cells & already suppressed high-retardant cells stay near zero
            out_grid = out.reshape(GRID_SHAPE)
            out_grid[sim.state == STATE_NON_BURNABLE] = 0.0
            out_grid[sim.state == STATE_BURNED] = 0.0
            out_grid[sim.state == STATE_BURNING] = 0.0
            out_grid[sim.state == STATE_SUPPRESSED] = np.minimum(out_grid[sim.state == STATE_SUPPRESSED], 0.05)
            outputs[h] = np.clip(out_grid, 0.0, 1.0).astype(np.float32)
        return outputs

    def save(self) -> None:
        self.model_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "backend": self.backend_name,
                "models": self.models,
                "blend_weights": self.blend_weights,
                "feature_names": self.feature_names,
                "metrics": self.metrics,
            },
            self.model_dir / "spread_model.joblib",
        )
        with open(self.model_dir / "spread_metrics.json", "w", encoding="utf-8") as f:
            json.dump(self.metrics, f, indent=2)

    def load(self) -> bool:
        path = self.model_dir / "spread_model.joblib"
        if not path.exists():
            return False
        bundle = joblib.load(path)
        self.backend_name = bundle["backend"]
        self.models = bundle["models"]
        self.blend_weights = bundle["blend_weights"]
        self.feature_names = bundle["feature_names"]
        self.metrics = bundle["metrics"]
        return True

"""Ignition / vulnerability risk model (XGBoost with LightGBM/sklearn fallback).

Predicts P(ignition | cell features) across the 64x64 grid using historical ignition
records, terrain slope, vegetation density, fuel moisture, flammability, road proximity,
and optional Blackout-ready data quality channels.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Tuple

import joblib
import numpy as np
from scipy.ndimage import distance_transform_edt

from fireline.core.config import GRID_SHAPE, GRID_SIZE, MODELS_DIR
from fireline.core.metrics import compute_classification_metrics


def _make_classifier(seed: int = 42):
    try:
        from lightgbm import LGBMClassifier  # type: ignore

        return "lightgbm", LGBMClassifier(
            n_estimators=120,
            max_depth=5,
            learning_rate=0.06,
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
            n_estimators=120,
            max_depth=4,
            learning_rate=0.06,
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
        max_iter=120,
        max_depth=5,
        learning_rate=0.06,
        random_state=seed,
    )


def build_ignition_features(
    snapshot: dict,
    wind_speed_ms: float = 6.5,
    temp_c: float = 27.0,
    humidity_pct: float = 28.0,
    moisture_offset: float = 0.0,
    extra_channels: Optional[dict] = None,
) -> Tuple[np.ndarray, list]:
    """Assemble (4096, F) feature matrix with modular Blackout channel hook."""
    elevation = snapshot["elevation"].astype(np.float32)
    slope = snapshot["slope_mag"].astype(np.float32)
    veg = snapshot["vegetation"].astype(np.float32)
    moist = np.clip(snapshot["moisture"].astype(np.float32) + moisture_offset, 0.0, 1.0)
    flam = veg * (1.0 - moist)
    road_mask = snapshot["road_mask"].astype(bool)
    road_dist = distance_transform_edt(~road_mask).astype(np.float32) if np.any(road_mask) else np.full(GRID_SHAPE, 12.0, dtype=np.float32)
    water_mask = snapshot["water_mask"].astype(bool)
    water_dist = distance_transform_edt(~water_mask).astype(np.float32) if np.any(water_mask) else np.full(GRID_SHAPE, 12.0, dtype=np.float32)
    hist_density = snapshot.get("hist_density", np.zeros(GRID_SHAPE, dtype=np.float32)).astype(np.float32)

    ws_grid = np.full(GRID_SHAPE, wind_speed_ms, dtype=np.float32)
    t_grid = np.full(GRID_SHAPE, temp_c, dtype=np.float32)
    h_grid = np.full(GRID_SHAPE, humidity_pct, dtype=np.float32)

    names = [
        "elevation",
        "slope_mag",
        "vegetation",
        "fuel_moisture",
        "flammability",
        "road_dist",
        "water_dist",
        "hist_density",
        "wind_speed_ms",
        "temp_c",
        "humidity_pct",
    ]
    feats = [elevation, slope, veg, moist, flam, road_dist, water_dist, hist_density, ws_grid, t_grid, h_grid]

    # Modular extension hook for THE BLACKOUT (staleness, missing_mask, conflict_variance)
    if extra_channels:
        for k, arr in extra_channels.items():
            names.append(k)
            feats.append(np.asarray(arr, dtype=np.float32))

    X = np.stack([f.ravel() for f in feats], axis=1)
    return X, names


class IgnitionRiskModel:
    """Predicts spatial wildfire ignition / vulnerability probabilities across 64x64 grid."""

    def __init__(self, model_dir: Path = MODELS_DIR) -> None:
        self.model_dir = model_dir
        self.backend_name: str = "untrained"
        self.model = None
        self.feature_names: list = []
        self.metrics: dict = {}

    def train(self, snapshot: dict, seed: int = 42) -> dict:
        """Train using spatial-quadrant holdout so evaluation never leaks adjacent cells."""
        hist_counts = snapshot.get("hist_counts", np.zeros(GRID_SHAPE, dtype=np.float32))
        water_mask = snapshot["water_mask"].astype(bool)
        y_grid = (hist_counts > 0).astype(np.int32)

        X, names = build_ignition_features(snapshot)
        self.feature_names = names
        valid = ~water_mask.ravel()

        # Spatial block split: bottom-right quadrant held out for validation
        rr, cc = np.meshgrid(np.arange(GRID_SIZE), np.arange(GRID_SIZE), indexing="ij")
        is_val = ((rr >= 32) & (cc >= 32)).ravel() & valid
        is_train = (~is_val) & valid

        y = y_grid.ravel()
        backend, clf = _make_classifier(seed=seed)
        self.backend_name = backend
        self.model = clf
        self.model.fit(X[is_train], y[is_train])

        val_probs = self.model.predict_proba(X[is_val])[:, 1]
        self.metrics = compute_classification_metrics(y[is_val], val_probs, threshold=0.20)
        self.metrics["backend"] = backend
        self.metrics["train_cells"] = int(is_train.sum())
        self.metrics["val_cells"] = int(is_val.sum())
        self.metrics["positive_cells"] = int(y[valid].sum())
        self.metrics["split"] = "spatial_quadrant_br_holdout"

        self.save()
        return self.metrics

    def predict_map(
        self,
        snapshot: dict,
        wind_speed_ms: float = 6.5,
        temp_c: float = 27.0,
        humidity_pct: float = 28.0,
        moisture_offset: float = 0.0,
        extra_channels: Optional[dict] = None,
    ) -> np.ndarray:
        if self.model is None:
            # Smooth physics heuristic fallback before training
            flam = snapshot["vegetation"] * (1.0 - np.clip(snapshot["moisture"] + moisture_offset, 0.0, 1.0))
            prob = np.clip(0.65 * flam + 0.35 * np.clip(snapshot["slope_mag"], 0.0, 1.0), 0.0, 1.0)
            prob[snapshot["water_mask"].astype(bool)] = 0.0
            return prob.astype(np.float32)

        X, _ = build_ignition_features(
            snapshot,
            wind_speed_ms=wind_speed_ms,
            temp_c=temp_c,
            humidity_pct=humidity_pct,
            moisture_offset=moisture_offset,
            extra_channels=extra_channels,
        )
        probs = self.model.predict_proba(X)[:, 1].reshape(GRID_SHAPE).astype(np.float32)
        probs[snapshot["water_mask"].astype(bool)] = 0.0
        return np.clip(probs, 0.0, 1.0)

    def save(self) -> None:
        self.model_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "backend": self.backend_name,
                "model": self.model,
                "feature_names": self.feature_names,
                "metrics": self.metrics,
            },
            self.model_dir / "ignition_model.joblib",
        )
        with open(self.model_dir / "ignition_metrics.json", "w", encoding="utf-8") as f:
            json.dump(self.metrics, f, indent=2)

    def load(self) -> bool:
        path = self.model_dir / "ignition_model.joblib"
        if not path.exists():
            return False
        bundle = joblib.load(path)
        self.backend_name = bundle["backend"]
        self.model = bundle["model"]
        self.feature_names = bundle["feature_names"]
        self.metrics = bundle["metrics"]
        return True

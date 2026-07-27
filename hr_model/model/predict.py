"""
HR probability prediction.

Uses a trained logistic-regression artifact (models/hr_model.json, produced by
model/train.py) when one exists. Until that training run has been done against
real historical data, falls back to a transparent heuristic: a weighted
composite z-score across the batted-ball features, squashed through a logistic
function calibrated so a league-average batter lands near the league-average
HR rate.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np
import pandas as pd

from hr_model.config import CONFIG
from hr_model.model.features import FEATURE_COLUMNS

# Approximate MLB league-wide baseline mean/std for each feature, used only by
# the heuristic fallback. These are rough seed values (roughly 2023-2024 era
# Statcast norms) -- replace with real values computed from training data
# once model/train.py has been run.
LEAGUE_BASELINE = {
    "avg_exit_velo":        {"mean": 88.5, "std": 2.5},
    "hard_hit_pct":         {"mean": 0.38, "std": 0.08},
    "fly_ball_pct":         {"mean": 0.25, "std": 0.07},
    "barrel_pct":           {"mean": 0.08, "std": 0.04},
    "xbh_rate":             {"mean": 0.08, "std": 0.03},
    "matchup_exit_velo":    {"mean": 88.5, "std": 2.5},
    "matchup_hard_hit_pct": {"mean": 0.38, "std": 0.08},
}

FEATURE_WEIGHTS = {
    "avg_exit_velo": 0.20,
    "hard_hit_pct": 0.20,
    "fly_ball_pct": 0.15,
    "barrel_pct": 0.20,
    "xbh_rate": 0.10,
    "matchup_exit_velo": 0.10,
    "matchup_hard_hit_pct": 0.05,
}

HEURISTIC_SCALE_K = 0.8  # tunable: how strongly a z-score shifts probability off baseline


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def load_trained_model(path: str | None = None) -> dict | None:
    path = path or CONFIG.model_artifact_path
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def _predict_with_trained_model(df: pd.DataFrame, model: dict) -> pd.Series:
    means = model["feature_means"]
    stds = model["feature_stds"]
    coef = model["coef"]
    intercept = model["intercept"]

    z = pd.DataFrame({
        col: (df[col].fillna(means[col]) - means[col]) / (stds[col] or 1.0)
        for col in model["feature_names"]
    })
    logit = intercept + z.mul(pd.Series(coef, index=model["feature_names"])).sum(axis=1)
    return logit.apply(_sigmoid)


def _predict_with_heuristic(df: pd.DataFrame) -> pd.Series:
    z_components = []
    for col, weight in FEATURE_WEIGHTS.items():
        baseline = LEAGUE_BASELINE[col]
        z = (df[col].fillna(baseline["mean"]) - baseline["mean"]) / baseline["std"]
        z_components.append(weight * z)
    composite_z = sum(z_components)

    baseline_logit = math.log(CONFIG.league_avg_hr_rate / (1 - CONFIG.league_avg_hr_rate))
    return (baseline_logit + HEURISTIC_SCALE_K * composite_z).apply(_sigmoid)


def predict_hr_probability(features: pd.DataFrame) -> pd.DataFrame:
    """Adds an `hr_probability` column (and `model_source`) to a copy of `features`."""
    out = features.copy()
    model = load_trained_model()
    if model is not None:
        out["hr_probability"] = _predict_with_trained_model(out, model)
        out["model_source"] = "trained_logistic_regression"
    else:
        out["hr_probability"] = _predict_with_heuristic(out)
        out["model_source"] = "heuristic_fallback"
    return out

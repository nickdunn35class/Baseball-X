"""
Trains a logistic regression that predicts P(batter hits >=1 HR in a game) from
trailing-30-day batted-ball features computed strictly *before* that game (no
leakage). Saves coefficients + standardization stats to CONFIG.model_artifact_path
so model/predict.py can use it instead of the heuristic fallback.

Not run automatically by the daily pipeline -- this is a separate, occasional
offline job. Requires network access to pull historical Statcast data.

Usage:
    python -m hr_model.model.train --start 2023-04-01 --end 2024-10-01
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging

import numpy as np
import pandas as pd

from hr_model.config import CONFIG
from hr_model.model.features import FEATURE_COLUMNS
from hr_model.stats.statcast import _is_barrel

logger = logging.getLogger(__name__)


def _daily_batter_aggregates(raw: pd.DataFrame) -> pd.DataFrame:
    """Collapse pitch-level Statcast rows to one row per (batter, game_date)."""
    raw = raw.copy()
    raw["game_date"] = pd.to_datetime(raw["game_date"])

    batted = raw[raw["launch_speed"].notna()].copy()
    batted["is_hard_hit"] = batted["launch_speed"] >= CONFIG.hard_hit_ev_threshold
    batted["is_barrel"] = [
        _is_barrel(ev, la) for ev, la in zip(batted["launch_speed"], batted["launch_angle"])
    ]
    batted["is_fly_ball"] = batted["bb_type"] == "fly_ball"

    daily = batted.groupby(["batter", "game_date"]).agg(
        batted_balls=("launch_speed", "count"),
        sum_exit_velo=("launch_speed", "sum"),
        hard_hit=("is_hard_hit", "sum"),
        fly_ball=("is_fly_ball", "sum"),
        barrel=("is_barrel", "sum"),
    ).reset_index()

    events = raw[raw["events"].notna()].copy()
    events["is_xbh"] = events["events"].isin({"double", "triple", "home_run"})
    events["is_hr"] = events["events"] == "home_run"
    daily_events = events.groupby(["batter", "game_date"]).agg(
        pa=("events", "count"),
        xbh=("is_xbh", "sum"),
        hr=("is_hr", "sum"),
    ).reset_index()

    return daily.merge(daily_events, on=["batter", "game_date"], how="outer").fillna(0)


def _trailing_features(daily: pd.DataFrame, window_days: int) -> pd.DataFrame:
    """
    For each (batter, game_date) row, compute trailing-window features using only
    strictly earlier games (closed='left' excludes the current day).
    """
    daily = daily.sort_values(["batter", "game_date"])
    out_rows = []
    for batter_id, group in daily.groupby("batter"):
        g = group.set_index("game_date")
        roll = g.rolling(f"{window_days}D", closed="left").sum()
        roll["batter"] = batter_id
        roll["game_date"] = roll.index
        roll["label_hr"] = g["hr"].values  # today's actual outcome (the label)
        out_rows.append(roll.reset_index(drop=True))
    trailing = pd.concat(out_rows, ignore_index=True)

    trailing["avg_exit_velo"] = trailing["sum_exit_velo"] / trailing["batted_balls"].replace(0, np.nan)
    trailing["hard_hit_pct"] = trailing["hard_hit"] / trailing["batted_balls"].replace(0, np.nan)
    trailing["fly_ball_pct"] = trailing["fly_ball"] / trailing["batted_balls"].replace(0, np.nan)
    trailing["barrel_pct"] = trailing["barrel"] / trailing["batted_balls"].replace(0, np.nan)
    trailing["xbh_rate"] = trailing["xbh"] / trailing["pa"].replace(0, np.nan)
    # matchup_* features require per-game opposing-pitcher pitch mix, which needs a
    # separate historical pitcher pull; left null here and mean-imputed at train time.
    trailing["matchup_exit_velo"] = np.nan
    trailing["matchup_hard_hit_pct"] = np.nan
    trailing["label"] = (trailing["label_hr"] > 0).astype(int)
    return trailing


def train(start: dt.date, end: dt.date, min_batted_balls: int = 10) -> dict:
    from pybaseball import statcast
    from sklearn.linear_model import LogisticRegression

    raw = statcast(start_dt=start.isoformat(), end_dt=end.isoformat())
    daily = _daily_batter_aggregates(raw)
    trailing = _trailing_features(daily, CONFIG.trailing_days_general)
    trailing = trailing[trailing["batted_balls"] >= min_batted_balls].dropna(subset=FEATURE_COLUMNS[:5])

    X = trailing[FEATURE_COLUMNS[:5]]  # matchup_* excluded: not available in this simplified backfill
    y = trailing["label"]

    means = X.mean()
    stds = X.std().replace(0, 1.0)
    Xz = (X - means) / stds

    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    clf.fit(Xz, y)

    artifact = {
        "feature_names": list(X.columns),
        "coef": list(clf.coef_[0]),
        "intercept": float(clf.intercept_[0]),
        "feature_means": means.to_dict(),
        "feature_stds": stds.to_dict(),
        "trained_on": f"{start.isoformat()}..{end.isoformat()}",
        "n_samples": int(len(trailing)),
    }
    with open(CONFIG.model_artifact_path, "w") as f:
        json.dump(artifact, f, indent=2)
    logger.info("Saved trained model to %s (n=%d)", CONFIG.model_artifact_path, len(trailing))
    return artifact


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=dt.date.fromisoformat, required=True)
    parser.add_argument("--end", type=dt.date.fromisoformat, required=True)
    args = parser.parse_args()
    train(args.start, args.end)

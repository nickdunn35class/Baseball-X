"""
"Against the pitch mix" matchup weighting.

For a batter facing a specific probable starter today, this computes:
  1. that pitcher's pitch-type usage distribution over a trailing window
     (e.g. 42% four-seam, 28% slider, ...)
  2. the batter's performance against each of those pitch types over the
     same trailing window
  3. a usage-weighted matchup score -- how the batter is expected to perform
     against the *specific blend* of pitches this starter throws, rather than
     a generic league-wide average.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from hr_model.config import CONFIG
from hr_model.stats.statcast import pull_raw_statcast


def pitcher_pitch_usage(raw: pd.DataFrame, pitcher_id: int) -> pd.Series:
    """Pitch-type usage % for one pitcher over the window `raw` already covers."""
    sub = raw[(raw["pitcher"] == pitcher_id) & raw["pitch_type"].notna()]
    if sub.empty:
        return pd.Series(dtype=float)
    return sub["pitch_type"].value_counts(normalize=True)


def batter_vs_pitch_type(raw: pd.DataFrame, batter_id: int) -> pd.DataFrame:
    """Per-pitch-type batted-ball performance for one batter over the window `raw` covers."""
    sub = raw[(raw["batter"] == batter_id) & raw["launch_speed"].notna() & raw["pitch_type"].notna()]
    if sub.empty:
        return pd.DataFrame(columns=["pitch_type", "avg_exit_velo", "hard_hit_pct", "n"])
    sub = sub.copy()
    sub["is_hard_hit"] = sub["launch_speed"] >= CONFIG.hard_hit_ev_threshold
    return sub.groupby("pitch_type").agg(
        avg_exit_velo=("launch_speed", "mean"),
        hard_hit_pct=("is_hard_hit", "mean"),
        n=("launch_speed", "count"),
    ).reset_index()


def matchup_score(raw: pd.DataFrame, batter_id: int, pitcher_id: int,
                   min_pitch_type_samples: int = 5) -> dict:
    """
    Usage-weighted matchup metrics for one batter facing one pitcher.

    Pitch types the batter has fewer than `min_pitch_type_samples` batted-ball
    events against are backfilled with the batter's overall average for that
    metric, so small samples on rare pitch types don't dominate the weighting.
    """
    usage = pitcher_pitch_usage(raw, pitcher_id)
    bvp = batter_vs_pitch_type(raw, batter_id)

    if usage.empty:
        return {"matchup_exit_velo": np.nan, "matchup_hard_hit_pct": np.nan, "pitch_types_covered": 0}

    overall = bvp[["avg_exit_velo", "hard_hit_pct", "n"]].mul(bvp["n"], axis=0).sum() / bvp["n"].sum() \
        if not bvp.empty else pd.Series({"avg_exit_velo": np.nan, "hard_hit_pct": np.nan})

    bvp_map = bvp.set_index("pitch_type")
    weighted_ev, weighted_hh, covered = 0.0, 0.0, 0
    for pitch_type, weight in usage.items():
        if pitch_type in bvp_map.index and bvp_map.loc[pitch_type, "n"] >= min_pitch_type_samples:
            row = bvp_map.loc[pitch_type]
            covered += 1
        else:
            row = overall
        ev = row["avg_exit_velo"] if pd.notna(row.get("avg_exit_velo", np.nan)) else 0.0
        hh = row["hard_hit_pct"] if pd.notna(row.get("hard_hit_pct", np.nan)) else 0.0
        weighted_ev += weight * ev
        weighted_hh += weight * hh

    return {
        "matchup_exit_velo": weighted_ev,
        "matchup_hard_hit_pct": weighted_hh,
        "pitch_types_covered": covered,
    }


def build_matchup_table(end_date: dt.date, batter_pitcher_pairs: list[tuple[int, int]],
                         days: int | None = None) -> pd.DataFrame:
    """Convenience wrapper: pulls one raw Statcast window and scores every (batter, pitcher) pair against it."""
    days = days or CONFIG.trailing_days_pitch_mix
    raw = pull_raw_statcast(end_date, days)
    rows = []
    for batter_id, pitcher_id in batter_pitcher_pairs:
        score = matchup_score(raw, batter_id, pitcher_id)
        rows.append({"batter": batter_id, "pitcher": pitcher_id, **score})
    return pd.DataFrame(rows)

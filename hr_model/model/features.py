"""Assembles the per-batter feature row the model consumes for a given slate."""
from __future__ import annotations

import datetime as dt

import pandas as pd

from hr_model.stats.pitch_mix import build_matchup_table
from hr_model.stats.probable_pitchers import fetch_probable_pitchers, opposing_pitcher_for_team
from hr_model.stats.statcast import batter_rolling_profile

FEATURE_COLUMNS = [
    "avg_exit_velo",
    "hard_hit_pct",
    "fly_ball_pct",
    "barrel_pct",
    "xbh_rate",
    "matchup_exit_velo",
    "matchup_hard_hit_pct",
]


def build_slate_features(date: dt.date, batter_teams: dict[int, str]) -> pd.DataFrame:
    """
    Build the feature table for every batter in `batter_teams` ({batter_id: team_name})
    for the given slate date: trailing-window batted-ball profile + matchup-weighted
    performance against each batter's actual probable opposing starter today.
    """
    profile = batter_rolling_profile(date)
    profile = profile[profile["batter"].isin(batter_teams)].copy()

    matchups = fetch_probable_pitchers(date)
    pairs = []
    pitcher_names = {}
    for batter_id, team in batter_teams.items():
        pid, pname = opposing_pitcher_for_team(matchups, team)
        if pid is not None:
            pairs.append((batter_id, pid))
            pitcher_names[batter_id] = pname

    matchup_df = build_matchup_table(date, pairs) if pairs else pd.DataFrame(
        columns=["batter", "pitcher", "matchup_exit_velo", "matchup_hard_hit_pct", "pitch_types_covered"])

    features = profile.merge(matchup_df, on="batter", how="left")
    features["opposing_pitcher"] = features["batter"].map(pitcher_names)
    features["team"] = features["batter"].map(batter_teams)
    return features

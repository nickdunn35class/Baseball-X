"""Turns (model probability, market odds) into a betting-value letter grade."""
from __future__ import annotations

import pandas as pd

from hr_model.config import CONFIG
from hr_model.odds.devig import fair_prob_from_odds


def letter_grade(edge: float) -> str:
    """
    edge = model_probability - fair_market_probability, in probability points.
    Positive edge means the model thinks the player is more likely to homer
    than the market is pricing -- i.e. the bet has positive expected value.
    """
    thresholds = CONFIG.grade_thresholds
    if edge >= thresholds["A+"]:
        return "A+"
    if edge >= thresholds["A"]:
        return "A"
    if edge >= thresholds["B"]:
        return "B"
    if edge >= thresholds["C"]:
        return "C"
    if edge >= thresholds["D"]:
        return "D"
    return "F"


def grade_slate(features_with_prob: pd.DataFrame, odds_lines: list) -> pd.DataFrame:
    """
    Joins model probabilities to odds lines (matched by player name) and computes
    fair market probability, edge, and letter grade for each batter.
    """
    odds_df = pd.DataFrame([{
        "batter_name": o.player_name,
        "book": o.book,
        "yes_odds": o.yes_odds,
        "no_odds": o.no_odds,
        "vig_removed": o.no_odds is not None,
    } for o in odds_lines])

    merged = features_with_prob.merge(
        odds_df, left_on="batter_name", right_on="batter_name", how="inner"
    )

    merged["fair_market_prob"] = merged.apply(
        lambda r: fair_prob_from_odds(r["yes_odds"], r["no_odds"]), axis=1
    )
    merged["edge"] = merged["hr_probability"] - merged["fair_market_prob"]
    merged["grade"] = merged["edge"].apply(letter_grade)

    cols = [
        "batter_name", "team", "opposing_pitcher",
        "avg_exit_velo", "hard_hit_pct", "fly_ball_pct", "barrel_pct", "xbh_rate",
        "matchup_exit_velo", "matchup_hard_hit_pct",
        "hr_probability", "model_source",
        "yes_odds", "no_odds", "vig_removed", "fair_market_prob",
        "edge", "grade", "book",
    ]
    cols = [c for c in cols if c in merged.columns]
    return merged[cols].sort_values("edge", ascending=False).reset_index(drop=True)

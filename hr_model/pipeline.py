"""Orchestrates a full daily run: stats -> matchup features -> model -> odds -> graded report."""
from __future__ import annotations

import datetime as dt
import logging

import pandas as pd

from hr_model.grading import grade_slate
from hr_model.model.features import build_slate_features
from hr_model.model.predict import predict_hr_probability
from hr_model.odds.csv_odds import load_odds_csv
from hr_model.odds.hardrock import HRPropLine, fetch_hr_odds
from hr_model.stats.probable_pitchers import fetch_probable_pitchers

logger = logging.getLogger(__name__)


def _today_batter_teams(date: dt.date) -> dict[int, str]:
    """
    Placeholder: the daily lineup/roster pull (which batter ids are starting for
    which team today) isn't wired up in this build -- MLB Stats API exposes
    confirmed lineups a few hours before first pitch via
    /schedule?hydrate=lineups, but the response shape needs to be mapped to
    batter mlbam ids here once network access is available.
    """
    raise NotImplementedError(
        "wire up today's starting lineups (batter_id -> team) via the MLB Stats API "
        "'lineups' hydration, or pass batter_teams explicitly to run_daily()."
    )


def get_odds(source: str, csv_path: str | None = None) -> list[HRPropLine]:
    if source == "hardrock":
        return fetch_hr_odds()
    if source == "csv":
        if not csv_path:
            raise ValueError("csv_path is required when source='csv'")
        return load_odds_csv(csv_path)
    raise ValueError(f"unknown odds source: {source}")


def run_daily(date: dt.date, batter_teams: dict[int, str] | None = None,
              odds_source: str = "hardrock", odds_csv_path: str | None = None) -> pd.DataFrame:
    """
    Full pipeline for one slate date.

    batter_teams: {batter_mlbam_id: team_name} for every batter you want scored
                  today (e.g. every starter in every game). Required until the
                  lineup-pull helper above is wired up.
    """
    if batter_teams is None:
        batter_teams = _today_batter_teams(date)

    logger.info("Building features for %d batters on %s", len(batter_teams), date)
    features = build_slate_features(date, batter_teams)

    logger.info("Scoring HR probability")
    scored = predict_hr_probability(features)

    logger.info("Fetching odds from %s", odds_source)
    odds_lines = get_odds(odds_source, odds_csv_path)

    logger.info("Grading slate")
    report = grade_slate(scored, odds_lines)
    return report


def write_report(report: pd.DataFrame, out_path: str) -> None:
    if out_path.endswith(".html"):
        styled = report.style.background_gradient(subset=["edge"], cmap="RdYlGn").format(precision=3)
        styled.to_html(out_path)
    else:
        report.to_csv(out_path, index=False)
    logger.info("Wrote report to %s", out_path)

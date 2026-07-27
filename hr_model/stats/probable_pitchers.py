"""Today's probable starting pitchers per game, via the free MLB Stats API (no key required)."""
from __future__ import annotations

import datetime as dt
import logging
from dataclasses import dataclass

import requests

from hr_model.config import CONFIG

logger = logging.getLogger(__name__)


@dataclass
class ProbableMatchup:
    game_pk: int
    home_team: str
    away_team: str
    home_probable_pitcher_id: int | None
    home_probable_pitcher_name: str | None
    away_probable_pitcher_id: int | None
    away_probable_pitcher_name: str | None


def fetch_probable_pitchers(date: dt.date) -> list[ProbableMatchup]:
    url = f"{CONFIG.mlb_stats_api_base}/schedule"
    params = {"sportId": 1, "date": date.isoformat(), "hydrate": "probablePitcher"}
    resp = requests.get(url, params=params, timeout=15)
    resp.raise_for_status()
    payload = resp.json()

    matchups = []
    for date_entry in payload.get("dates", []):
        for game in date_entry.get("games", []):
            teams = game["teams"]
            home, away = teams["home"], teams["away"]
            home_pp = home.get("probablePitcher") or {}
            away_pp = away.get("probablePitcher") or {}
            matchups.append(ProbableMatchup(
                game_pk=game["gamePk"],
                home_team=home["team"]["name"],
                away_team=away["team"]["name"],
                home_probable_pitcher_id=home_pp.get("id"),
                home_probable_pitcher_name=home_pp.get("fullName"),
                away_probable_pitcher_id=away_pp.get("id"),
                away_probable_pitcher_name=away_pp.get("fullName"),
            ))
    return matchups


def opposing_pitcher_for_team(matchups: list[ProbableMatchup], team_name: str) -> tuple[int | None, str | None]:
    """Given a team, return the (id, name) of the probable pitcher they face today."""
    for m in matchups:
        if m.home_team == team_name:
            return m.away_probable_pitcher_id, m.away_probable_pitcher_name
        if m.away_team == team_name:
            return m.home_probable_pitcher_id, m.home_probable_pitcher_name
    return None, None

"""
Hard Rock Bet HR-prop odds client.

Hard Rock Bet does not publish a documented public API, so this client hits
the internal JSON endpoint their web app (app.hardrock.bet) calls under the
hood. That endpoint could not be captured/verified from this build
environment (no outbound network access), so `CONFIG.hardrock_*` values are
best-effort placeholders.

To finish wiring this up:
  1. Open https://app.hardrock.bet in a browser, sign in, and navigate to
     MLB -> a game -> Player Props -> "Home Runs" (or "To Hit a Home Run").
  2. Open DevTools -> Network -> XHR/Fetch, reload the market, and find the
     request that returns the prop list as JSON.
  3. Update `hardrock_base_url` / `hardrock_mlb_hr_market_path` in config.py
     to match, and adjust `_parse_hr_market_response` below to match the
     actual JSON shape (field names will differ from the guessed schema here).

Until that's done, `fetch_hr_odds` will raise; use `hr_model.odds.csv_odds`
as a working fallback (paste odds into a CSV) or pass `raise_on_error=False`
to get an empty result instead of an exception.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import requests

from hr_model.config import CONFIG

logger = logging.getLogger(__name__)


@dataclass
class HRPropLine:
    player_name: str
    team: str | None
    yes_odds: float
    no_odds: float | None
    book: str = "hardrock"


def _parse_hr_market_response(payload: dict) -> list[HRPropLine]:
    """
    Best-effort parser for the guessed Hard Rock JSON shape:

        {"events": [{"participants": [{"name": "...", "team": "...",
            "markets": [{"name": "To Hit a Home Run",
                "selections": [{"label": "Yes", "americanOdds": 350},
                                {"label": "No", "americanOdds": -450}]}]}]}]}

    Real field names must be confirmed against the live response (see module
    docstring) and this function updated to match.
    """
    lines: list[HRPropLine] = []
    for event in payload.get("events", []):
        for participant in event.get("participants", []):
            name = participant.get("name")
            team = participant.get("team")
            for market in participant.get("markets", []):
                if "home run" not in market.get("name", "").lower():
                    continue
                yes_odds = no_odds = None
                for sel in market.get("selections", []):
                    label = sel.get("label", "").lower()
                    if label == "yes":
                        yes_odds = sel.get("americanOdds")
                    elif label == "no":
                        no_odds = sel.get("americanOdds")
                if name and yes_odds is not None:
                    lines.append(HRPropLine(name, team, float(yes_odds),
                                             float(no_odds) if no_odds is not None else None))
    return lines


def fetch_hr_odds(date: str | None = None, raise_on_error: bool = True) -> list[HRPropLine]:
    """
    Pull today's "to hit a home run" prop lines from Hard Rock Bet.

    `date` is accepted for interface symmetry with the rest of the pipeline
    but the live book only exposes the current day's board; historical odds
    aren't available this way.
    """
    url = CONFIG.hardrock_base_url + CONFIG.hardrock_mlb_hr_market_path
    try:
        resp = requests.get(url, timeout=CONFIG.hardrock_request_timeout,
                             headers={"Accept": "application/json"})
        resp.raise_for_status()
        return _parse_hr_market_response(resp.json())
    except Exception:
        logger.exception("Failed to fetch/parse Hard Rock Bet HR odds from %s", url)
        if raise_on_error:
            raise
        return []

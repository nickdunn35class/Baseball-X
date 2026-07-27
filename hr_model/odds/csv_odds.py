"""Manual/CSV fallback for HR prop odds -- useful when a live book isn't reachable."""
from __future__ import annotations

import pandas as pd

from hr_model.odds.hardrock import HRPropLine

REQUIRED_COLUMNS = {"player_name", "yes_odds"}


def load_odds_csv(path: str) -> list[HRPropLine]:
    """
    Load HR prop odds from a CSV with columns:
      player_name, team (optional), yes_odds, no_odds (optional), book (optional)

    yes_odds / no_odds are American odds (e.g. 350, -450).
    """
    df = pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"odds CSV missing required columns: {missing}")

    lines = []
    for _, row in df.iterrows():
        lines.append(HRPropLine(
            player_name=row["player_name"],
            team=row.get("team") if "team" in df.columns and pd.notna(row.get("team")) else None,
            yes_odds=float(row["yes_odds"]),
            no_odds=float(row["no_odds"]) if "no_odds" in df.columns and pd.notna(row.get("no_odds")) else None,
            book=row.get("book", "manual") if "book" in df.columns else "manual",
        ))
    return lines

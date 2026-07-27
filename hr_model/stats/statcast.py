"""
Pulls trailing-window Statcast data via pybaseball and aggregates the batted-ball
profile metrics the model uses: average exit velocity, hard-hit%, fly ball%,
barrel% (approximated), and extra-base-hit rate.
"""
from __future__ import annotations

import datetime as dt
import logging

import numpy as np
import pandas as pd

from hr_model.config import CONFIG

logger = logging.getLogger(__name__)

XBH_EVENTS = {"double", "triple", "home_run"}
BATTED_BALL_TYPES = {"fly_ball", "ground_ball", "line_drive", "popup"}


def _is_barrel(ev: float, la: float) -> bool:
    """
    Approximation of MLB's official barrel definition (a piecewise EV/launch-angle
    matrix). True barrels require EV >= 98 with a launch-angle window that widens
    as EV increases up to EV >= 116. This linear approximation is close enough
    for a daily ranking model but is NOT the exact Statcast definition.
    """
    if ev < 98 or pd.isna(la):
        return False
    if ev >= 116:
        lo, hi = 8, 50
    else:
        # window widens ~2-3 degrees per extra mph of EV above 98
        widen = (ev - 98) * 2.5
        lo, hi = max(26 - widen, 8), min(30 + widen, 50)
    return lo <= la <= hi


def pull_raw_statcast(end_date: dt.date, days: int) -> pd.DataFrame:
    """Fetch raw pitch-level Statcast rows for the trailing `days` window ending at `end_date`."""
    from pybaseball import statcast  # imported lazily: heavy optional dependency

    start_date = end_date - dt.timedelta(days=days)
    logger.info("Pulling Statcast data %s -> %s", start_date, end_date)
    df = statcast(start_dt=start_date.isoformat(), end_dt=end_date.isoformat())
    return df


def _attach_batter_names(df: pd.DataFrame, id_col: str = "batter") -> pd.DataFrame:
    from pybaseball import playerid_reverse_lookup

    ids = df[id_col].dropna().unique().astype(int).tolist()
    if not ids:
        return df.assign(batter_name=None)
    lookup = playerid_reverse_lookup(ids, key_type="mlbam")
    lookup["batter_name"] = lookup["name_first"].str.title() + " " + lookup["name_last"].str.title()
    lookup = lookup[["key_mlbam", "batter_name"]].rename(columns={"key_mlbam": id_col})
    return df.merge(lookup, on=id_col, how="left")


def batter_rolling_profile(end_date: dt.date, days: int | None = None) -> pd.DataFrame:
    """
    Returns one row per batter with trailing-window batted-ball metrics:
      batter (mlbam id), batter_name, batted_balls, avg_exit_velo,
      hard_hit_pct, fly_ball_pct, barrel_pct, xbh, pa, xbh_rate
    """
    days = days or CONFIG.trailing_days_general
    raw = pull_raw_statcast(end_date, days)

    batted = raw[raw["launch_speed"].notna()].copy()
    batted["is_hard_hit"] = batted["launch_speed"] >= CONFIG.hard_hit_ev_threshold
    batted["is_barrel"] = [
        _is_barrel(ev, la) for ev, la in zip(batted["launch_speed"], batted["launch_angle"])
    ]
    batted["is_fly_ball"] = batted["bb_type"] == "fly_ball"
    batted["is_xbh"] = batted["events"].isin(XBH_EVENTS)

    agg = batted.groupby("batter").agg(
        batted_balls=("launch_speed", "count"),
        avg_exit_velo=("launch_speed", "mean"),
        hard_hit_pct=("is_hard_hit", "mean"),
        fly_ball_pct=("is_fly_ball", "mean"),
        barrel_pct=("is_barrel", "mean"),
        xbh=("is_xbh", "sum"),
    ).reset_index()

    # plate appearances: count rows where the pitch ends the PA (a real "events" value)
    pa_counts = raw[raw["events"].notna()].groupby("batter").size().rename("pa")
    agg = agg.merge(pa_counts, on="batter", how="left")
    agg["xbh_rate"] = agg["xbh"] / agg["pa"].replace(0, np.nan)

    agg = _attach_batter_names(agg, id_col="batter")
    return agg.sort_values("avg_exit_velo", ascending=False).reset_index(drop=True)

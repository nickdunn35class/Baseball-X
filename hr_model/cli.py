"""
Daily CLI entry point.

Example:
    python -m hr_model.cli --date 2026-07-27 \\
        --lineups-csv data/todays_lineups.csv \\
        --odds-source csv --odds-csv data/fixtures/sample_hardrock_odds.csv \\
        --out report.csv
"""
from __future__ import annotations

import argparse
import datetime as dt
import logging

import pandas as pd

from hr_model.pipeline import run_daily, write_report


def _load_batter_teams(csv_path: str) -> dict[int, str]:
    df = pd.read_csv(csv_path)
    return dict(zip(df["batter_id"], df["team"]))


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Daily MLB home run value model")
    parser.add_argument("--date", type=dt.date.fromisoformat, default=dt.date.today())
    parser.add_argument("--lineups-csv", required=True,
                         help="CSV with columns batter_id,team for today's starters")
    parser.add_argument("--odds-source", choices=["hardrock", "csv"], default="hardrock")
    parser.add_argument("--odds-csv", help="required if --odds-source=csv")
    parser.add_argument("--out", default="report.csv", help="output path (.csv or .html)")
    args = parser.parse_args()

    batter_teams = _load_batter_teams(args.lineups_csv)
    report = run_daily(
        date=args.date,
        batter_teams=batter_teams,
        odds_source=args.odds_source,
        odds_csv_path=args.odds_csv,
    )
    write_report(report, args.out)
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()

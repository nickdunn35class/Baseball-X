"""
End-to-end proof that the model + grading logic works, using fixture data
(no network access required). This is the same code path `run_daily()` uses
after `build_slate_features` and `get_odds` return their DataFrames/lists --
it just sources those inputs from CSVs instead of pybaseball/Hard Rock.
"""
import os

import pandas as pd
import pytest

from hr_model.grading import grade_slate
from hr_model.model.predict import predict_hr_probability
from hr_model.odds.csv_odds import load_odds_csv

FIXTURES = os.path.join(os.path.dirname(__file__), "..", "data", "fixtures")


@pytest.fixture
def features():
    return pd.read_csv(os.path.join(FIXTURES, "sample_batter_features.csv"))


@pytest.fixture
def odds():
    return load_odds_csv(os.path.join(FIXTURES, "sample_hardrock_odds.csv"))


def test_predict_hr_probability_uses_heuristic_without_trained_artifact(features):
    scored = predict_hr_probability(features)
    assert "hr_probability" in scored.columns
    assert scored["model_source"].eq("heuristic_fallback").all()
    assert scored["hr_probability"].between(0, 1).all()

    # Judge/Ohtani (elite exit velo, hard-hit%, barrel%) should outrank Arenado
    # (weakest batted-ball profile in the fixture) in projected HR probability.
    top = scored.loc[scored["hr_probability"].idxmax(), "batter_name"]
    bottom = scored.loc[scored["hr_probability"].idxmin(), "batter_name"]
    assert top in {"Aaron Judge", "Giancarlo Stanton", "Shohei Ohtani"}
    assert bottom == "Nolan Arenado"


def test_full_report_end_to_end(features, odds):
    scored = predict_hr_probability(features)
    report = grade_slate(scored, odds)

    assert len(report) == len(features)  # every fixture batter has a matching odds line
    assert set(report["grade"]).issubset({"A+", "A", "B", "C", "D", "F"})
    assert report["edge"].is_monotonic_decreasing
    assert (report["fair_market_prob"] < report["yes_odds"].apply(
        lambda o: 100 / (o + 100) if o > 0 else -o / (-o + 100)
    )).all()  # de-vigged prob should always be below the raw "yes" implied prob

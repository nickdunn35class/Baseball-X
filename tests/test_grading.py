import pandas as pd

from hr_model.grading import grade_slate, letter_grade
from hr_model.odds.hardrock import HRPropLine


def test_letter_grade_thresholds():
    assert letter_grade(0.10) == "A+"
    assert letter_grade(0.08) == "A+"
    assert letter_grade(0.06) == "A"
    assert letter_grade(0.05) == "A"
    assert letter_grade(0.03) == "B"
    assert letter_grade(0.02) == "B"
    assert letter_grade(0.0) == "C"
    assert letter_grade(-0.02) == "C"
    assert letter_grade(-0.03) == "D"
    assert letter_grade(-0.05) == "D"
    assert letter_grade(-0.06) == "F"


def test_grade_slate_joins_and_grades():
    features = pd.DataFrame([
        {"batter_name": "Player A", "team": "Team A", "opposing_pitcher": "Pitcher X", "hr_probability": 0.15, "model_source": "heuristic_fallback"},
        {"batter_name": "Player B", "team": "Team B", "opposing_pitcher": "Pitcher Y", "hr_probability": 0.03, "model_source": "heuristic_fallback"},
    ])
    odds = [
        HRPropLine("Player A", "Team A", 900, -1300),  # implied fair ~0.097, well below 0.15 -> positive edge
        HRPropLine("Player B", "Team B", 150, -180),  # implied fair well above 0.03 -> negative edge
    ]

    report = grade_slate(features, odds)

    assert len(report) == 2
    assert list(report["batter_name"]) == ["Player A", "Player B"]  # sorted by edge desc
    assert report.iloc[0]["edge"] > report.iloc[1]["edge"]
    assert report.iloc[0]["grade"] in {"A+", "A", "B"}
    assert report.iloc[1]["grade"] in {"D", "F"}


def test_grade_slate_drops_unmatched_players():
    features = pd.DataFrame([
        {"batter_name": "No Odds Guy", "team": "Team A", "opposing_pitcher": "Pitcher X", "hr_probability": 0.10, "model_source": "heuristic_fallback"},
    ])
    odds = [HRPropLine("Someone Else", "Team B", 300, -400)]
    report = grade_slate(features, odds)
    assert len(report) == 0

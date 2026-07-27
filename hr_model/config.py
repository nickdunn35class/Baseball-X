"""Central configuration for the daily HR model pipeline."""
from dataclasses import dataclass, field


@dataclass
class Config:
    # --- rolling stat windows ---
    trailing_days_general: int = 30   # exit velo / hard-hit% / fly ball% / xBH window
    trailing_days_pitch_mix: int = 60  # batter-vs-pitch-type splits need a bigger sample

    # --- barrel definition (approximation of MLB's official piecewise EV/LA matrix) ---
    hard_hit_ev_threshold: float = 95.0

    # --- Hard Rock Bet odds source ---
    # The exact internal API path could not be captured from this build environment
    # (no outbound network access). Fill these in from a browser's Network tab:
    # open a "Home Runs" player-prop market on hardrock.bet, filter XHR/fetch
    # requests, and find the JSON endpoint that returns the prop list.
    hardrock_base_url: str = "https://api.hardrock.bet"
    hardrock_mlb_hr_market_path: str = "/sportsbook/v1/events/mlb/player-props/home-runs"
    hardrock_request_timeout: float = 15.0

    # --- MLB Stats API (free, no key) for probable pitchers/matchups ---
    mlb_stats_api_base: str = "https://statsapi.mlb.com/api/v1"

    # --- grading thresholds, in probability points (model_prob - fair_market_prob) ---
    grade_thresholds: dict = field(default_factory=lambda: {
        "A+": 0.08,
        "A": 0.05,
        "B": 0.02,
        "C": -0.02,
        "D": -0.05,
        # anything below D's floor -> F
    })

    # league-average HR-per-PA rate, used to calibrate the heuristic fallback model
    league_avg_hr_rate: float = 0.035

    model_artifact_path: str = "models/hr_model.json"


CONFIG = Config()

"""American-odds <-> probability conversion and two-way de-vigging."""
from __future__ import annotations


def american_to_prob(odds: float) -> float:
    """Convert American odds to raw (vig-included) implied probability."""
    if odds > 0:
        return 100.0 / (odds + 100.0)
    return -odds / (-odds + 100.0)


def prob_to_american(prob: float) -> float:
    """Convert a probability back to American odds (inverse of american_to_prob)."""
    if not 0.0 < prob < 1.0:
        raise ValueError("prob must be strictly between 0 and 1")
    if prob >= 0.5:
        return -(prob / (1.0 - prob)) * 100.0
    return ((1.0 - prob) / prob) * 100.0


def devig_two_way(yes_odds: float, no_odds: float) -> float:
    """
    Remove the sportsbook's vig from a two-way "to hit a HR" market and return
    the fair (de-vigged) probability that the player hits a home run.

    Sportsbooks price both sides of a prop so their implied probabilities sum
    to more than 100% (the overround / vig). Normalizing the "yes" side by the
    sum of both sides' implied probabilities removes that overround.
    """
    p_yes = american_to_prob(yes_odds)
    p_no = american_to_prob(no_odds)
    overround = p_yes + p_no
    if overround <= 0:
        raise ValueError("invalid odds: implied probabilities sum to <= 0")
    return p_yes / overround


def fair_prob_from_odds(yes_odds: float, no_odds: float | None = None) -> float:
    """
    Best-effort fair probability for a HR prop. If both sides of the market are
    available, de-vig properly. If only the "yes" price is available, fall back
    to the raw implied probability (still vig-included, so it understates true
    value slightly -- flagged via the `vig_removed` metadata in grading.py).
    """
    if no_odds is not None:
        return devig_two_way(yes_odds, no_odds)
    return american_to_prob(yes_odds)

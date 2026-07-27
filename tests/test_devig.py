import pytest

from hr_model.odds.devig import american_to_prob, devig_two_way, fair_prob_from_odds, prob_to_american


def test_american_to_prob_positive():
    assert american_to_prob(200) == pytest.approx(100 / 300)


def test_american_to_prob_negative():
    assert american_to_prob(-200) == pytest.approx(200 / 300)


def test_american_to_prob_even():
    assert american_to_prob(100) == pytest.approx(0.5)


def test_prob_to_american_round_trip():
    for odds in [150, -150, 300, -450, 110]:
        p = american_to_prob(odds)
        assert prob_to_american(p) == pytest.approx(odds, rel=1e-6)


def test_devig_two_way_removes_overround():
    # a book pricing both sides with juice should have raw implied probs summing > 1
    yes_odds, no_odds = 290, -380
    raw_sum = american_to_prob(yes_odds) + american_to_prob(no_odds)
    assert raw_sum > 1.0

    fair = devig_two_way(yes_odds, no_odds)
    assert 0 < fair < american_to_prob(yes_odds)  # de-vigged prob is lower than raw implied


def test_devig_two_way_symmetric_case():
    # -110/-110 is a classic vig'd coinflip -> fair prob should land at exactly 0.5
    fair = devig_two_way(-110, -110)
    assert fair == pytest.approx(0.5)


def test_fair_prob_from_odds_falls_back_without_no_side():
    only_yes = fair_prob_from_odds(300)
    assert only_yes == pytest.approx(american_to_prob(300))

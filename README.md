# Baseball-X: Daily MLB Home Run Value Model

Ranks each day's MLB hitters by home run probability using real Statcast batted-ball
data (weighted against the specific pitch mix each hitter actually faces that day),
compares that probability to Hard Rock Bet's HR prop odds, and grades each player
A+ through F on betting value.

> **Status**: this build environment had no outbound network access, so nothing here
> has been run against live data. Every module is real, working code, verified with
> unit/integration tests against realistic fixture data (see [Testing](#testing)).
> Two things need to be finished on a machine with internet access before this is
> live-data-ready — see [What's left](#whats-left-before-going-live).

## How it works

```
probable pitchers (MLB Stats API)
        │
        ▼
today's batter ──▶ trailing 30-day Statcast profile (exit velo, hard-hit%, fly
                    ball%, barrel%, xBH rate)
        │
        ▼
        + usage-weighted matchup score: the batter's performance against each
          pitch type the opposing starter actually throws, weighted by that
          starter's own pitch-type usage over the last 60 days
        │
        ▼
   HR probability model (trained logistic regression, or a documented
   heuristic composite z-score until training data is pulled)
        │
        ▼
   Hard Rock Bet "to hit a HR" odds, de-vigged using the two-way (Yes/No)
   market to get a fair market probability
        │
        ▼
   edge = model probability − fair market probability  →  letter grade
```

### Stats: `hr_model/stats/`
- `statcast.py` — pulls trailing-window (`config.trailing_days_general`, default 30 days)
  pitch-level Statcast data via `pybaseball.statcast()` and aggregates per batter:
  average exit velocity, hard-hit% (EV ≥ 95mph), fly ball%, barrel% (approximation
  of MLB's official EV/launch-angle matrix), and extra-base-hit rate.
- `pitch_mix.py` — the "against the pitch mix" piece: pulls the opposing starter's
  pitch-type usage distribution and the batter's own performance against each of
  those pitch types, then computes a usage-weighted matchup exit velo / hard-hit%
  — i.e. how this batter is expected to do against *this specific pitcher's blend
  of pitches*, not a generic average.
- `probable_pitchers.py` — today's probable starters per game via the free MLB
  Stats API, used to know which pitcher each batter faces.

### Odds: `hr_model/odds/`
- `devig.py` — American odds ↔ probability conversion, and two-way de-vigging
  (normalizes Yes/No implied probabilities so they sum to 100%, removing the
  book's overround) to get the *fair* probability the market thinks a player homers.
- `hardrock.py` — Hard Rock Bet client. **Hard Rock has no documented public API**;
  this hits their internal JSON endpoint the web app calls, with a best-effort
  guessed schema (see the module docstring for how to confirm/fix the real
  endpoint and field names from a browser's Network tab — this could not be
  captured from this build environment).
- `csv_odds.py` — manual/CSV fallback: paste a day's odds into a CSV
  (`player_name, team, yes_odds, no_odds, book`) if the live client isn't wired
  up yet or the book is unreachable.

### Model: `hr_model/model/`
- `features.py` — assembles one feature row per batter: rolling batted-ball
  profile + today's matchup score.
- `predict.py` — if a trained model artifact exists (`models/hr_model.json`),
  uses it; otherwise falls back to a transparent heuristic (weighted z-score
  composite across the features, squashed through a logistic curve calibrated
  so a league-average hitter lands near the league-average HR rate). The
  heuristic's league-average baselines are documented approximations, not
  computed from real data.
- `train.py` — offline job (`python -m hr_model.model.train --start ... --end ...`)
  that pulls historical Statcast data, builds *leakage-free* trailing-30-day
  features (only using games strictly before the game being predicted), and
  fits a `scikit-learn` logistic regression on actual HR/no-HR outcomes. Saves
  coefficients to `models/hr_model.json` so `predict.py` uses the real model
  instead of the heuristic.

### Grading: `hr_model/grading.py`
```
edge = model_hr_probability − fair_market_probability

A+  edge ≥ +8pp      the model likes this bet a lot more than the market does
A   edge ≥ +5pp
B   edge ≥ +2pp
C   -2pp ≤ edge < 2pp   roughly fairly priced
D   edge ≥ -5pp
F   edge < -5pp      the market is pricing this far more generously than the model agrees with
```
Thresholds are configurable in `hr_model/config.py`.

## Setup

```bash
pip install -r requirements.txt
```

## Running it

```bash
python -m hr_model.cli \
  --date 2026-07-27 \
  --lineups-csv data/todays_lineups.csv \
  --odds-source hardrock \
  --out report.html
```

`--lineups-csv` needs `batter_id,team` for every starter you want scored (MLB
Advanced Media / mlbam player IDs). Use `--odds-source csv --odds-csv <path>`
to grade against manually-pasted odds instead of the live Hard Rock client.

## What's left before going live

1. **Confirm the Hard Rock Bet endpoint.** `hr_model/odds/hardrock.py`'s
   `CONFIG.hardrock_base_url` / `hardrock_mlb_hr_market_path` and its JSON
   parser are best-effort guesses — verify against the real response (browser
   DevTools → Network → XHR while viewing an MLB "Home Runs" prop market) and
   adjust `_parse_hr_market_response`.
2. **Wire up today's starting lineups.** `pipeline._today_batter_teams()` is a
   stub — MLB Stats API exposes confirmed lineups via
   `/schedule?hydrate=lineups` a few hours before first pitch; map that
   response to `{batter_id: team}` there, or keep passing `--lineups-csv`
   manually.
3. **(Optional but recommended) Train the real model.** Until
   `python -m hr_model.model.train` has been run against historical data,
   predictions use the documented heuristic fallback, not a fitted model.

## Testing

Everything except live network calls is covered and passes without internet
access, using realistic fixture data in `data/fixtures/`:

```bash
python -m pytest tests/ -v
```

`tests/test_pipeline_fixture.py` runs the full feature → model → grading path
end-to-end against sample batter stats and sample odds, proving the math and
the wiring are correct. It does not prove the live Hard Rock endpoint or the
live Statcast pull work — those need a networked run (see above).

## Disclaimer

This is a statistical model, not a guarantee. Sports betting involves
financial risk; only bet what you can afford to lose. If you or someone you
know has a gambling problem, call or text the National Problem Gambling
Helpline at 1-800-522-4700.

# ⚽ World Cup 2026 Predictor — Hybrid Elo + Poisson

A self-adjusting machine-learning model that predicts 2026 FIFA World Cup match
outcomes, **explains the reasoning behind every pick**, and **re-tunes itself
automatically after each completed game**. Ships with a CLI, a daily automation
task, and a live local web dashboard.

---

## How it works

The engine couples two classic football-forecasting techniques:

1. **Elo ratings** measure each team's overall strength. They are seeded from the
   June 2026 World Football Elo snapshot and updated after every result — winners
   gain points, losers lose them, scaled by margin of victory and how surprising
   the result was.
2. **A Poisson scoreline model** converts the Elo gap into expected goals (xG) for
   each side, then into a full scoreline probability matrix. From that matrix it
   derives win / draw / loss probabilities and the single likeliest scoreline.

### Self-adjustment

After each finished game the model:

- moves both teams' Elo ratings toward the actual result, and
- nudges its global weights (`goal_scale`, `draw_inflation`, `base_goals`, …) with
  an online step that reduces its prediction error (Brier score).

The longer the tournament runs, the better-calibrated it becomes. All state lives
in `data/model_state.json` and persists between runs.

### Reasoning behind each pick

Every prediction comes with a plain-English explanation built from the same
numbers that drive it: the Elo strength gap, host-nation advantage, the expected-
goals split, each team's tournament form so far, and a confidence/upset-risk read.
You'll see it in the CLI report (a "Why each pick" section) and as an expandable
**"Why this pick"** panel on each match card in the web dashboard.

---

## Repository structure

```
ProjectWorldCup/
├── model.py              # Core engine: Elo + Poisson, self-adjustment, reasoning
├── run.py                # CLI / daily driver (predict, score, report)
├── app.py                # Flask web server + JSON API
├── templates/
│   └── index.html        # Single-page dashboard (no build step)
├── data/
│   ├── elo_seed.json     # Pre-tournament seed ratings (48 teams)
│   ├── fixtures.json     # All 72 group-stage fixtures with dates
│   ├── results.json      # Completed match scores (grows as games finish)
│   └── model_state.json  # Live Elo + weights + history (auto-created, git-ignored)
├── reports/              # Generated daily markdown reports (git-ignored)
├── requirements.txt
├── start_website.bat     # One-click dashboard launcher (Windows)
└── README.md
```

The model engine (`model.py` / `run.py`) depends only on the Python standard
library. Flask is needed only for the web dashboard.

---

## Quick start

```bash
# 1. (optional) install Flask for the web dashboard
pip install -r requirements.txt

# 2. run a prediction cycle from the command line
python run.py                 # score new results, then predict today's games

# 3. or launch the web dashboard
python app.py                 # then open http://127.0.0.1:5000
```

On Windows you can simply double-click **`start_website.bat`**.

### CLI usage

```bash
python run.py                 # daily cycle: fold in new results, predict today
python run.py --date 2026-06-18
python run.py --upcoming 5    # predict the next 5 days of fixtures
python run.py --report        # also write reports/report_<date>.md
```

Every run first folds any newly-completed results into the model (the
self-adjustment step), prints whether each past prediction was correct, then
predicts the target day's fixtures with reasoning.

---

## Web dashboard

`python app.py` serves an interactive dashboard backed by the live model state.
Four tabs:

- **Predictions** — pick a match day; each match shows win/draw/loss probability
  bars, the pick, likeliest score, xG, both teams' Elo, and an expandable
  **"Why this pick"** explanation. A *Sync results & re-tune* button folds in new
  scores on demand.
- **Results vs Model** — every completed game with prediction vs actual outcome,
  a ✔/✗ hit marker, the model's probabilities, and Brier score.
- **Elo Ratings** — ranked table plus a top-15 chart, with each team's change
  since the pre-tournament seed.
- **About** — how the engine works.

### JSON API

| Endpoint | Returns |
|---|---|
| `GET /api/summary` | accuracy, current weights, metadata |
| `GET /api/predictions?date=YYYY-MM-DD` | predictions (with reasoning) for a day |
| `GET /api/completed` | completed games: prediction vs actual |
| `GET /api/elo` | current Elo ratings, ranked, with change since seed |
| `GET /api/fixtures` | all fixtures with played/upcoming status |
| `POST /api/refresh` | fold any new results into the model and report changes |

---

## Daily automation

A scheduled task, **`world-cup-daily-predictor`**, runs every morning and:

1. searches the web for scores of games that just finished,
2. appends them to `data/results.json`,
3. runs `run.py` — which self-adjusts the model and predicts the day's games, and
4. summarises results vs predictions and shares the daily report.

(The scheduler is part of the desktop app this project was built in; on a plain
checkout you can reproduce it with `cron` / Task Scheduler calling `python run.py`.)

---

## Validation so far

On the first four completed games the model went **3 / 4 (75%)**, correctly
calling the Mexico, Korea Republic, and USA wins and missing only the
Canada–Bosnia draw — which it had ranked as the second-most-likely outcome.
Accuracy and calibration improve automatically as more games are played.

---

## Notes & limitations

- Seed ratings for lower-ranked teams are estimated from FIFA-ranking tiers; the
  model corrects these toward reality as it observes results.
- Host advantage (USA / Mexico / Canada) is applied when a host plays at "home".
- Penalty-shootout games are scored on the 90/120-minute result (a draw); the
  daily task notes the shootout winner separately.
- This is a statistical model for analysis and entertainment — **not betting
  advice**.

## License

MIT — do whatever you like; no warranty.

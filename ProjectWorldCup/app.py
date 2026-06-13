"""
Local web app for the 2026 World Cup predictor.

Serves a single-page dashboard plus a small JSON API backed by the live model
state (data/model_state.json). No database, no build step.

Run:
    pip install flask          # one time
    python3 app.py             # then open http://127.0.0.1:5000

Endpoints:
    GET /                      -> the dashboard (templates/index.html)
    GET /api/summary           -> accuracy + params + meta
    GET /api/predictions?date= -> predictions for a date (default: today, else next match day)
    GET /api/completed         -> completed games: prediction vs actual
    GET /api/elo               -> current Elo ratings, ranked
    GET /api/fixtures          -> all fixtures with status (played / upcoming)
    POST /api/refresh          -> re-sync results into the model (self-adjust)
"""

import os
from datetime import datetime, timedelta

from flask import Flask, jsonify, request, send_from_directory

import model as M

BASE = os.path.dirname(os.path.abspath(__file__))
NEUTRAL = False  # host advantage applies (matches in USA/Mexico/Canada)

app = Flask(__name__, static_folder=os.path.join(BASE, "static"))


def _state():
    """Always load fresh so the page reflects the latest scheduled-task run."""
    return M.load_state()


def _fixtures():
    return M._load_json(M.FIXTURES_FILE)["fixtures"]


def _completed_keys(state):
    return set(state["processed"])


# ----------------------------------------------------------------------------
# Pages
# ----------------------------------------------------------------------------
@app.route("/")
def index():
    return send_from_directory(os.path.join(BASE, "templates"), "index.html")


# ----------------------------------------------------------------------------
# API
# ----------------------------------------------------------------------------
@app.route("/api/summary")
def api_summary():
    state = _state()
    acc = M.accuracy(state)
    return jsonify({
        "accuracy": acc,
        "params": state["params"],
        "teams": len(state["elo"]),
        "updated": state.get("updated"),
        "today": datetime.utcnow().date().isoformat(),
    })


@app.route("/api/predictions")
def api_predictions():
    state = _state()
    fixtures = _fixtures()
    done = _completed_keys(state)

    date = request.args.get("date")
    if not date:
        # default: today if it has fixtures, else the next day that does.
        today = datetime.utcnow().date()
        date = today.isoformat()
        have = {f["date"] for f in fixtures}
        if date not in have:
            for d in range(1, 40):
                cand = (today + timedelta(days=d)).isoformat()
                if cand in have:
                    date = cand
                    break

    out = []
    for f in fixtures:
        if f["date"] != date:
            continue
        key = f"{f['date']}|{f['home']}|{f['away']}"
        p = M.predict(state, f["home"], f["away"], neutral=NEUTRAL)
        p["group"] = f["group"]
        p["date"] = f["date"]
        p["played"] = key in done
        out.append(p)

    # list of all dates that have fixtures, for the date selector
    all_dates = sorted({f["date"] for f in fixtures})
    return jsonify({"date": date, "predictions": out, "all_dates": all_dates})


@app.route("/api/completed")
def api_completed():
    state = _state()
    return jsonify({"games": list(reversed(state["history"]))})


@app.route("/api/elo")
def api_elo():
    state = _state()
    seed = M._load_json(M.SEED_FILE)["ratings"]
    ranked = sorted(state["elo"].items(), key=lambda kv: -kv[1])
    rows = []
    for i, (team, elo) in enumerate(ranked, 1):
        s = seed.get(team)
        rows.append({
            "rank": i,
            "team": team,
            "elo": round(elo, 1),
            "seed": round(s, 1) if s is not None else None,
            "change": round(elo - s, 1) if s is not None else None,
        })
    return jsonify({"ratings": rows})


@app.route("/api/fixtures")
def api_fixtures():
    state = _state()
    done = _completed_keys(state)
    res = {f"{r['date']}|{r['home']}|{r['away']}": r
           for r in M._load_json(M.RESULTS_FILE)["results"]}
    out = []
    for f in _fixtures():
        key = f"{f['date']}|{f['home']}|{f['away']}"
        item = dict(f)
        item["played"] = key in done
        if key in res:
            r = res[key]
            item["score"] = f"{r['home_goals']}-{r['away_goals']}"
        out.append(item)
    return jsonify({"fixtures": out})


@app.route("/api/refresh", methods=["POST"])
def api_refresh():
    """Fold any new results into the model (self-adjust) and report what changed."""
    state = M.load_state()
    newly = M.sync_results(state, neutral=NEUTRAL)
    return jsonify({"scored": newly, "accuracy": M.accuracy(state)})


if __name__ == "__main__":
    print("World Cup 2026 dashboard -> http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)

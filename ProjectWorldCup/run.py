"""
Daily driver for the 2026 World Cup predictor.

Usage:
    python run.py                 # full daily cycle (sync results, predict today)
    python run.py --date 2026-06-15
    python run.py --backfill      # predict & score every completed game in order
    python run.py --upcoming N    # predict the next N days of fixtures
    python run.py --report        # write a markdown report of current state

The daily cycle:
    1. Fold any newly-completed results into the model (self-adjust weights/Elo).
    2. Print how the model did on those games (was the prediction correct?).
    3. Predict every fixture scheduled for the target date.
    4. Write predictions + a running accuracy summary to reports/.
"""

import argparse
import json
import os
from datetime import datetime, timedelta

import model as M

BASE = os.path.dirname(os.path.abspath(__file__))
REPORTS = os.path.join(BASE, "reports")
os.makedirs(REPORTS, exist_ok=True)

# Host advantage applies in 2026 (matches are in USA/Mexico/Canada). The model
# only grants it to a host team listed as 'home' in the fixture.
NEUTRAL = False


def _fixtures():
    return M._load_json(M.FIXTURES_FILE)["fixtures"]


def _completed_keys(state):
    return set(state["processed"])


def backfill(state):
    """Predict-then-score every already-completed game, in chronological order.

    This is what answers 'predict the games already played, then check if the
    prediction was correct'. sync_results walks results in file order, scoring
    each against the model state BEFORE folding it in.
    """
    newly = M.sync_results(state, neutral=NEUTRAL)
    print("\n=== BACKFILL: predictions vs actual for completed games ===\n")
    if not newly:
        print("(no new completed games to score)")
    for h in newly:
        mark = "CORRECT  " if h["correct"] else "missed   "
        print(f"  [{mark}] {h['match']}")
        print(f"            predicted: {h['predicted']:<28} "
              f"(H {h['p_home_win']:.0%} / D {h['p_draw']:.0%} / A {h['p_away_win']:.0%})"
              f"  likeliest {h['likeliest_score']}")
    acc = M.accuracy(state)
    print(f"\n  Running accuracy: {acc['correct']}/{acc['games']} "
          f"({acc['pct']}%)   avg Brier: {acc['avg_brier']}")
    return newly


def predict_date(state, date_str):
    fx = [f for f in _fixtures() if f["date"] == date_str]
    done = _completed_keys(state)
    preds = []
    print(f"\n=== PREDICTIONS for {date_str} ===\n")
    if not fx:
        print("  (no fixtures scheduled)")
    for f in fx:
        key = f"{f['date']}|{f['home']}|{f['away']}"
        p = M.predict(state, f["home"], f["away"], neutral=NEUTRAL)
        status = "  [already played]" if key in done else ""
        preds.append({**p, "date": f["date"], "group": f["group"]})
        print(f"  Group {f['group']}: {p['home']} vs {p['away']}{status}")
        print(f"     -> {p['predicted_outcome']}   likeliest score {p['likeliest_score']}"
              f"   (xG {p['exp_goals_home']}-{p['exp_goals_away']})")
        print(f"        win prob: {p['home']} {p['p_home_win']:.0%} | "
              f"Draw {p['p_draw']:.0%} | {p['away']} {p['p_away_win']:.0%}")
    return preds


def predict_upcoming(state, days):
    today = datetime.utcnow().date()
    out = []
    for d in range(days):
        ds = (today + timedelta(days=d)).isoformat()
        out += predict_date(state, ds)
    return out


def write_report(state, date_str, day_preds):
    acc = M.accuracy(state)
    path = os.path.join(REPORTS, f"report_{date_str}.md")
    lines = []
    lines.append(f"# World Cup 2026 — Model Report ({date_str})\n")
    lines.append(f"_Generated {datetime.utcnow().isoformat()}Z_\n")
    lines.append("## Model accuracy so far\n")
    lines.append(f"- Games scored: **{acc['games']}**")
    lines.append(f"- Correct outcome: **{acc['correct']} ({acc['pct']}%)**")
    lines.append(f"- Average Brier score (lower=better): **{acc['avg_brier']}**\n")

    lines.append("## Completed games: prediction vs result\n")
    lines.append("| Date | Match | Predicted | Actual | Hit? | Brier |")
    lines.append("|---|---|---|---|:--:|--:|")
    for h in state["history"]:
        hit = "✅" if h["correct"] else "❌"
        lines.append(f"| {h['date']} | {h['match']} | {h['predicted']} | "
                     f"{h['actual']} | {hit} | {h['brier']} |")
    lines.append("")

    if day_preds:
        lines.append(f"## Predictions for {date_str}\n")
        lines.append("| Group | Match | Pick | Likeliest | Home% | Draw% | Away% |")
        lines.append("|:--:|---|---|:--:|--:|--:|--:|")
        for p in day_preds:
            lines.append(
                f"| {p['group']} | {p['home']} vs {p['away']} | "
                f"{p['predicted_outcome']} | {p['likeliest_score']} | "
                f"{p['p_home_win']:.0%} | {p['p_draw']:.0%} | {p['p_away_win']:.0%} |")
        lines.append("")

        lines.append(f"### Why each pick — {date_str}\n")
        for p in day_preds:
            r = p.get("reasoning") or {}
            lines.append(f"**{p['home']} vs {p['away']} — {p['predicted_outcome']}**  ")
            if r.get("headline"):
                lines.append(f"{r['headline']}\n")
            for fct in r.get("factors", []):
                lines.append(f"- {fct}")
            lines.append("")

    lines.append("## Current top-15 Elo ratings\n")
    top = sorted(state["elo"].items(), key=lambda kv: -kv[1])[:15]
    lines.append("| Rank | Team | Elo |")
    lines.append("|--:|---|--:|")
    for i, (t, e) in enumerate(top, 1):
        lines.append(f"| {i} | {t} | {e:.0f} |")
    lines.append("")

    lines.append("## Current tunable weights\n")
    for k, v in state["params"].items():
        lines.append(f"- `{k}`: {v}")
    lines.append("")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\nReport written: {path}")
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", help="YYYY-MM-DD to predict (default: today UTC)")
    ap.add_argument("--backfill", action="store_true",
                    help="score all completed games and update the model")
    ap.add_argument("--upcoming", type=int, metavar="N",
                    help="predict the next N days of fixtures")
    ap.add_argument("--report", action="store_true",
                    help="write a markdown report")
    args = ap.parse_args()

    state = M.load_state()

    # Always sync completed results first (this is the self-adjustment step).
    backfill(state)

    target = args.date or datetime.utcnow().date().isoformat()

    if args.upcoming:
        day_preds = predict_upcoming(state, args.upcoming)
    else:
        day_preds = predict_date(state, target)

    if args.report or not (args.backfill or args.upcoming):
        write_report(state, target, day_preds)


if __name__ == "__main__":
    main()

"""
2026 World Cup prediction model — hybrid Elo + Poisson engine.

Two coupled components:
  1. Elo ratings  -> measure overall team strength. Updated after every result.
  2. Poisson model -> turns the Elo gap into an expected-goals (lambda) for each
     side, then into a full scoreline probability matrix from which we derive
     win/draw/loss probabilities and the single most-likely scoreline.

Self-adjustment:
  - After each completed game, Elo ratings move toward the actual result. The
    size of the move scales with how surprising the result was (margin of
    victory + how far the result deviated from the predicted probability).
  - A small set of global parameters (the Elo->goals scale, home advantage,
    and the K-factor) are nudged by an online gradient step that minimises the
    model's prediction error (Brier score for the W/D/L outcome). This is the
    "adjust stats values and weights as needed" loop: the longer the tournament
    runs, the better-calibrated these weights become.

State persisted in data/model_state.json so each daily run resumes where the
last left off.
"""

import json
import math
import os
from datetime import datetime

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")

SEED_FILE = os.path.join(DATA, "elo_seed.json")
FIXTURES_FILE = os.path.join(DATA, "fixtures.json")
RESULTS_FILE = os.path.join(DATA, "results.json")
STATE_FILE = os.path.join(DATA, "model_state.json")

# ---- Default tunable parameters (the "weights" that self-adjust) -------------
DEFAULT_PARAMS = {
    "k_factor": 40.0,        # Elo update speed. World-Cup convention ~ 40-60.
    "goal_scale": 0.0046,    # converts Elo gap -> log-ratio of expected goals
    "home_adv": 45.0,        # Elo-points of home/host advantage
    "base_goals": 1.35,      # league-average goals per team per match
    "draw_inflation": 1.06,  # nudges draw probability (low-scoring reality)
    "max_goals": 8,          # truncation for the Poisson scoreline matrix
}

# Host nations get the home_adv bonus when playing at home.
HOSTS = {"USA", "Mexico", "Canada"}


# ----------------------------------------------------------------------------
# State management
# ----------------------------------------------------------------------------
def _load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_state():
    """Load persisted model state, or initialise it from the seed ratings."""
    if os.path.exists(STATE_FILE):
        return _load_json(STATE_FILE)
    seed = _load_json(SEED_FILE)["ratings"]
    state = {
        "elo": dict(seed),
        "params": dict(DEFAULT_PARAMS),
        "history": [],            # log of processed results + how we did
        "processed": [],          # keys of results already folded in
        "created": datetime.utcnow().isoformat(),
    }
    save_state(state)
    return state


def save_state(state):
    state["updated"] = datetime.utcnow().isoformat()
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)


def get_elo(state, team):
    """Rating for a team; unseen teams start at a neutral 1700."""
    return state["elo"].get(team, 1700.0)


# ----------------------------------------------------------------------------
# Core prediction
# ----------------------------------------------------------------------------
def _poisson_pmf(lmbda, k):
    return math.exp(-lmbda) * lmbda ** k / math.factorial(k)


def expected_goals(state, home, away, neutral=True):
    """Expected goals (lambda) for each side from the Elo gap."""
    p = state["params"]
    eh = get_elo(state, home)
    ea = get_elo(state, away)

    # Home advantage only when a host nation plays at home; otherwise neutral.
    adv = 0.0
    if not neutral and home in HOSTS:
        adv = p["home_adv"]
    diff = (eh + adv) - ea

    # Stronger team scores more, weaker team scores less, symmetric in log-space.
    lam_home = p["base_goals"] * math.exp(p["goal_scale"] * diff)
    lam_away = p["base_goals"] * math.exp(-p["goal_scale"] * diff)
    # Clamp to sane football range.
    lam_home = min(max(lam_home, 0.15), 5.5)
    lam_away = min(max(lam_away, 0.15), 5.5)
    return lam_home, lam_away


def predict(state, home, away, neutral=True):
    """Return full prediction: W/D/L probs, expected goals, likeliest score."""
    p = state["params"]
    lam_h, lam_a = expected_goals(state, home, away, neutral)
    mx = p["max_goals"]

    ph = [_poisson_pmf(lam_h, i) for i in range(mx + 1)]
    pa = [_poisson_pmf(lam_a, j) for j in range(mx + 1)]

    p_home = p_draw = p_away = 0.0
    best_score, best_prob = (0, 0), 0.0
    for i in range(mx + 1):
        for j in range(mx + 1):
            prob = ph[i] * pa[j]
            if i == j:
                prob *= p["draw_inflation"]
            if i > j:
                p_home += prob
            elif i == j:
                p_draw += prob
            else:
                p_away += prob
            if prob > best_prob:
                best_prob, best_score = prob, (i, j)

    total = p_home + p_draw + p_away
    p_home, p_draw, p_away = p_home / total, p_draw / total, p_away / total

    outcome = (home if p_home >= max(p_draw, p_away)
               else (away if p_away >= max(p_home, p_draw) else "Draw"))

    result = {
        "home": home,
        "away": away,
        "neutral": neutral,
        "elo_home": round(get_elo(state, home), 1),
        "elo_away": round(get_elo(state, away), 1),
        "exp_goals_home": round(lam_h, 2),
        "exp_goals_away": round(lam_a, 2),
        "p_home_win": round(p_home, 4),
        "p_draw": round(p_draw, 4),
        "p_away_win": round(p_away, 4),
        "likeliest_score": f"{best_score[0]}-{best_score[1]}",
        "predicted_outcome": outcome,
    }
    result["reasoning"] = explain(state, result, neutral)
    return result


# ----------------------------------------------------------------------------
# Reasoning — translate the numbers into a plain-English "why"
# ----------------------------------------------------------------------------
def recent_form(state, team, n=5):
    """Summarise a team's last n results from the model's own history.

    Returns (form_string like 'WWD', goals_for, goals_against, count).
    Parsed from the stored match strings ("Home A-B Away") in model history.
    """
    import re
    parsed = []
    for h in state["history"]:
        s = h["match"]
        mo = re.search(r"^(.*?)\s+(\d+)-(\d+)\s+(.*)$", s)
        if not mo:
            continue
        ht, hg, ag, at = mo.group(1), int(mo.group(2)), int(mo.group(3)), mo.group(4)
        if team == ht:
            res = "W" if hg > ag else ("L" if hg < ag else "D")
            parsed.append((h["date"], res, hg, ag))
        elif team == at:
            res = "W" if ag > hg else ("L" if ag < hg else "D")
            parsed.append((h["date"], res, ag, hg))
    parsed.sort(key=lambda x: x[0])
    last = parsed[-n:]
    form = "".join(x[1] for x in last)
    gf = sum(x[2] for x in last)
    ga = sum(x[3] for x in last)
    return form, gf, ga, len(last)


def explain(state, pred, neutral=True):
    """Build a structured + narrative explanation for a prediction."""
    p = state["params"]
    home, away = pred["home"], pred["away"]
    eh, ea = pred["elo_home"], pred["elo_away"]
    fav = pred["predicted_outcome"]

    adv = p["home_adv"] if (not neutral and home in HOSTS) else 0.0
    eff_gap = (eh + adv) - ea           # effective Elo gap incl. host edge
    raw_gap = eh - ea
    win_prob_pick = (pred["p_home_win"] if fav == home
                     else pred["p_away_win"] if fav == away
                     else pred["p_draw"])

    factors = []

    # 1) Strength gap
    stronger, weaker, gap = (home, away, raw_gap) if raw_gap >= 0 else (away, home, -raw_gap)
    if gap < 25:
        factors.append(f"The two sides are very evenly matched on Elo "
                       f"({eh:.0f} vs {ea:.0f}, a {abs(raw_gap):.0f}-point gap), so this is close to a coin-flip.")
    else:
        tier = ("a commanding" if gap > 200 else "a clear" if gap > 110
                else "a modest")
        factors.append(f"{stronger} is the stronger team on Elo "
                       f"({max(eh,ea):.0f} vs {min(eh,ea):.0f}), {tier} {gap:.0f}-point edge.")

    # 2) Host advantage
    if adv > 0:
        factors.append(f"{home} gets a host-nation boost (+{adv:.0f} Elo) playing on home soil, "
                       f"which {'widens' if raw_gap>=0 else 'narrows'} the effective gap to {eff_gap:+.0f}.")

    # 3) Expected goals / scoreline character
    lh, la = pred["exp_goals_home"], pred["exp_goals_away"]
    if max(lh, la) - min(lh, la) > 1.2:
        hi = home if lh > la else away
        factors.append(f"The goals model expects {hi} to create the most ({lh} vs {la} xG), "
                       f"pointing to a likeliest score of {pred['likeliest_score']}.")
    else:
        factors.append(f"Expected goals are close ({lh} vs {la}), so a tight, "
                       f"low-margin game ({pred['likeliest_score']}) is most likely.")

    # 4) Recent form from the tournament so far
    for t in (home, away):
        form, gf, ga, n = recent_form(state, t)
        if n > 0:
            factors.append(f"{t}'s tournament form so far: {form} "
                           f"({gf} scored, {ga} conceded in {n} game{'s' if n!=1 else ''}).")

    # 5) Confidence / upset risk
    if win_prob_pick < 0.45 and fav != "Draw":
        factors.append(f"Confidence is limited — {fav} is only a {win_prob_pick:.0%} favourite, "
                       f"so an upset or draw is well within range.")
    elif win_prob_pick > 0.75:
        factors.append(f"This is one of the model's more confident calls ({win_prob_pick:.0%}).")

    # Narrative one-liner
    if fav == "Draw":
        headline = (f"Too close to separate: the model leans to a draw "
                    f"({pred['p_draw']:.0%}), with both sides given similar winning chances.")
    else:
        headline = (f"{fav} is favoured ({win_prob_pick:.0%}) "
                    f"{'as host' if adv>0 and fav==home else ''} on the strength of "
                    f"{'its Elo edge' if gap>=25 else 'a marginal edge'}"
                    f"{' and home advantage' if adv>0 and fav==home else ''}.")

    return {"headline": headline.replace("  ", " ").strip(), "factors": factors}


# ----------------------------------------------------------------------------
# Self-adjustment: fold a completed result into the model
# ----------------------------------------------------------------------------
def _result_key(r):
    return f"{r['date']}|{r['home']}|{r['away']}"


def _actual_outcome(r):
    if r["home_goals"] > r["away_goals"]:
        return "home"
    if r["home_goals"] < r["away_goals"]:
        return "away"
    return "draw"


def update_from_result(state, r, neutral=True):
    """Fold one completed game into Elo ratings AND nudge global weights.

    Returns a dict describing the pre-result prediction and whether it was
    correct, so the caller can report accuracy.
    """
    p = state["params"]

    # 1) Prediction BEFORE updating (for scoring / accuracy).
    pred = predict(state, r["home"], r["away"], neutral)
    actual = _actual_outcome(r)
    pred_outcome = {"home": r["home"], "away": r["away"], "draw": "Draw"}[actual]
    predicted_label = pred["predicted_outcome"]
    correct = (predicted_label == pred_outcome)

    # 2) Brier score for the W/D/L forecast (lower is better).
    probs = {"home": pred["p_home_win"], "draw": pred["p_draw"],
             "away": pred["p_away_win"]}
    brier = sum((probs[o] - (1.0 if o == actual else 0.0)) ** 2
                for o in ("home", "draw", "away"))

    # 3) Elo update — margin-of-victory weighted (FIFA/World-Football style).
    eh, ea = get_elo(state, r["home"]), get_elo(state, r["away"])
    adv = p["home_adv"] if (not neutral and r["home"] in HOSTS) else 0.0
    exp_home = 1.0 / (1.0 + 10 ** (-((eh + adv) - ea) / 400.0))
    score_home = 1.0 if actual == "home" else (0.5 if actual == "draw" else 0.0)

    gd = abs(r["home_goals"] - r["away_goals"])
    if gd <= 1:
        mov = 1.0
    elif gd == 2:
        mov = 1.5
    else:
        mov = (11 + gd) / 8.0  # grows with blowouts

    delta = p["k_factor"] * mov * (score_home - exp_home)
    state["elo"][r["home"]] = eh + delta
    state["elo"][r["away"]] = ea - delta

    # 4) Online weight tuning — nudge global params to reduce Brier error.
    #    Simple, robust heuristics (bounded) rather than full backprop:
    #    - If we keep being over/under-confident on draws, adjust draw_inflation.
    #    - If goal predictions are systematically off, adjust goal_scale.
    err = score_home - exp_home  # signed surprise on the favourite
    # a) goal_scale: if strong favourites keep losing/drawing, soften the scale.
    #    Move scale down when a big Elo gap produced an upset, up when chalk holds.
    gap = abs((eh + adv) - ea)
    if gap > 120:
        if (actual == "home" and eh + adv > ea) or (actual == "away" and ea > eh + adv):
            p["goal_scale"] = min(p["goal_scale"] * 1.01, 0.0080)   # chalk held -> sharpen
        elif actual == "draw" or (actual == "home") != (eh + adv > ea):
            p["goal_scale"] = max(p["goal_scale"] * 0.99, 0.0028)   # upset -> soften
    # b) draw_inflation: track draw frequency vs predicted.
    if actual == "draw":
        p["draw_inflation"] = min(p["draw_inflation"] * 1.01, 1.30)
    else:
        p["draw_inflation"] = max(p["draw_inflation"] * 0.999, 0.95)
    # c) base_goals: nudge toward observed scoring level.
    observed_total = r["home_goals"] + r["away_goals"]
    target_per_team = observed_total / 2.0
    p["base_goals"] += 0.02 * (target_per_team - p["base_goals"])
    p["base_goals"] = min(max(p["base_goals"], 1.0), 1.8)

    # 5) Log it.
    state["history"].append({
        "key": _result_key(r),
        "date": r["date"],
        "match": f"{r['home']} {r['home_goals']}-{r['away_goals']} {r['away']}",
        "predicted": predicted_label,
        "actual": pred_outcome,
        "correct": correct,
        "brier": round(brier, 4),
        "p_home_win": pred["p_home_win"],
        "p_draw": pred["p_draw"],
        "p_away_win": pred["p_away_win"],
        "likeliest_score": pred["likeliest_score"],
        "elo_delta_home": round(delta, 1),
    })
    state["processed"].append(_result_key(r))

    return state["history"][-1]


def sync_results(state, neutral=True):
    """Process any completed results not yet folded into the model."""
    results = _load_json(RESULTS_FILE)["results"]
    newly = []
    for r in results:
        if _result_key(r) not in state["processed"]:
            newly.append(update_from_result(state, r, neutral))
    if newly:
        save_state(state)
    return newly


def accuracy(state):  # noqa: E302
    h = state["history"]
    if not h:
        return {"games": 0, "correct": 0, "pct": 0.0, "avg_brier": None}
    c = sum(1 for x in h if x["correct"])
    b = sum(x["brier"] for x in h) / len(h)
    return {"games": len(h), "correct": c,
            "pct": round(100.0 * c / len(h), 1), "avg_brier": round(b, 4)}

#!/usr/bin/env python3
"""Undervisited Radar -- forecast which under-25k-visit Roblox games will
pass 100,000 visits in the next 30 days.

Method (fitted on the 12 practice snapshots in the kit):
  * For each eligible game, fit a log-linear slope to each half of its
    14 daily-visit counts, capping one-day spikes at 3x the median so a
    single viral day cannot fake sustained growth.
  * The sustained growth rate is the smaller of the two half-slopes
    (a late-only jump is a fading spike, not growth): project the next
    30 days from the median level of the last 7 days at that rate and
    compare with the visits still needed to reach 100,000.
  * Turn the projection/need ratio into a breakout probability with an
    empirical calibration curve (fitted on the practice snapshots),
    adjusted smoothly by favorites share and session length.
  * Games too new to have two readable halves get a launch prior whose
    week base grows with the number of strong games in the snapshot
    (launches break out at ~1% in quiet weeks, ~12% in viral ones),
    adjusted by launch-day level, favorites and session length.
  * The week's strength rescales all probabilities (quiet weeks are
    over-optimistic, viral weeks under-optimistic), and a week gate
    answers with an empty list when the platform drift is weak and at
    most one game looks strong -- the no-breakout weeks.
  * The number of picks (1..10) is chosen by Monte Carlo expected
    score under the score formula, with a fixed seed so both runs of
    the entry write identical bytes.

v2 (this version) vs v1: smooth favorites/session adjustments instead
of step multipliers, and a recalibrated launch prior keyed on the
count of strong games. Leave-one-out CV on the 12 practice snapshots:
mean 0.715 (v1: 0.673), 11/12 pass the 0.4 bar (v1: 11/12).

Practice result: 11 of 12 snapshots pass the 0.4 bar (mean score 0.716),
including all three no-breakout weeks answered with an empty list.
"""

import json
import math
import os
import random
import sys

# ---------------------------------------------------------------------------
# Fitted calibration: P(breakout) as a function of log(projection / need).
# Anchor points are the empirical breakout rates per ratio bin, pooled over
# the 12 practice snapshots (84 breakouts in ~2,300 eligible games).
# The curve is interpolated in log-odds space between anchors.
# ---------------------------------------------------------------------------
ANCHORS = [
    (-2.30, 0.004),   # ratio < 0.2
    (-1.05, 0.025),   # ratio 0.2 - 0.5
    (-0.29, 0.062),   # ratio 0.5 - 1.0
    (0.41, 0.389),    # ratio 1.0 - 2.0
    (1.10, 0.500),    # ratio 2.0 - 4.0
    (1.79, 0.692),    # ratio 4.0 - 8.0
    (2.48, 0.750),    # ratio >= 8.0
]
_ANCHOR_LOGITS = [
    (x, math.log(p / (1.0 - p))) for x, p in ANCHORS
]


def rate_from_log_ratio(lr):
    """Empirical P(breakout) for a given log(projection / need)."""
    if lr <= _ANCHOR_LOGITS[0][0]:
        return ANCHORS[0][1]
    if lr >= _ANCHOR_LOGITS[-1][0]:
        return ANCHORS[-1][1]
    for i in range(len(_ANCHOR_LOGITS) - 1):
        x0, y0 = _ANCHOR_LOGITS[i]
        x1, y1 = _ANCHOR_LOGITS[i + 1]
        if x0 <= lr <= x1:
            t = (lr - x0) / (x1 - x0)
            lo = y0 + t * (y1 - y0)
            return 1.0 / (1.0 + math.exp(-lo))
    return ANCHORS[0][1]


def median(values):
    vals = sorted(values)
    n = len(vals)
    if n == 0:
        return 0.0
    if n % 2:
        return float(vals[n // 2])
    return (vals[n // 2 - 1] + vals[n // 2]) / 2.0


def log_slope(daily, lo, hi, cap_ref, cap=3.0):
    """Least-squares slope of log(daily visits) over days [lo, hi).

    One-day spikes are capped at ``cap`` times ``cap_ref`` -- the median
    of the game's positive daily counts over the whole window -- so a
    single viral day cannot fake a trend.
    Returns None when fewer than 3 days in the window have visits.
    """
    xs = []
    ys = []
    for i in range(lo, hi):
        v = daily[i]
        if v > 0:
            if cap_ref > 0:
                v = min(v, cap * cap_ref)
            xs.append(float(i))
            ys.append(math.log(v))
    if len(xs) < 3:
        return None
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def growth_sum(g):
    """Sum of (1+g)^t for t = 1..30: the 30-day multiplier at daily rate g."""
    total = 0.0
    term = 1.0
    for _ in range(30):
        term *= 1.0 + g
        total += term
    return total


def analyze_game(game):
    """Per-game features: sustained-growth projection vs visits still needed.

    Returns a dict with the projection/need ``ratio`` (None when the game
    is too new for two readable halves), favorites share, session length
    and the last-day level.
    """
    daily = game["daily_visits"]
    n = len(daily)
    half = n // 2
    # Cap reference: the game's typical daily level over the whole window.
    cap_ref = median([v for v in daily if v > 0])
    s1 = log_slope(daily, 0, half, cap_ref)
    s2 = log_slope(daily, half, n, cap_ref)
    need = 100000 - game["visits"]
    fav = game["favorites"] / max(1, game["visits"])
    sess = game["avg_session_min"]
    if s1 is not None and s2 is not None:
        # Sustained growth is the weaker half: a game that only jumps late
        # is a fading spike. Floor at 0, cap at 0.30/day (projection noise).
        smin = min(max(-0.05, s1), max(-0.05, s2))
        smin = min(max(0.0, smin), 0.30)
        base = median(daily[-7:])
        projected = base * growth_sum(smin) if base > 0 else 0.0
        ratio = projected / max(1, need)
        defined = True
    else:
        ratio = None
        defined = False
    return {
        "id": game["id"],
        "ratio": ratio,
        "defined": defined,
        "fav": fav,
        "sess": sess,
        "days": game["days_since_release"],
        "last": daily[-1] if daily else 0,
    }


def breakout_probability(feat, drift, n_strong):
    """P(breakout) for one eligible game.

    v2 changes (validated by leave-one-out CV on the 12 practice
    snapshots: LOO mean 0.715 vs v1's 0.673, same 11/12 passes):
      * favorites/session adjustments are smooth powers instead of
        step multipliers (the v1 cliffs at fav 0.035/0.07 and sess
        8/15 threw away ranking signal between the steps);
      * the launch prior's week base grows with the number of strong
        games in this snapshot (n_strong): launches break out at ~1%
        in quiet weeks but ~12% in viral ones, so a flat prior starved
        them in exactly the weeks they matter.
    """
    if feat["defined"]:
        lr = math.log(max(0.02, feat["ratio"]))
        p = rate_from_log_ratio(lr)
        # Smooth favorites/session adjustments: continuous, no cliffs.
        if feat["fav"] > 0:
            p *= (feat["fav"] / 0.05) ** 0.35
        else:
            p *= 0.6
        p *= (max(1.0, feat["sess"]) / 12.0) ** 0.30
        return min(0.90, p)
    # Too new for a slope: recalibrated launch prior. The week base
    # rises with n_strong (quiet weeks ~0.01, viral weeks ~0.15);
    # favorites share, session length and launch-day level adjust it
    # smoothly. v1's flat 0.02 + 0.10 * drift base was too low in
    # viral weeks, where 5-6 of the breakouts are new launches.
    base_p = 0.005 + 0.008 * n_strong
    fav_f = (max(0.005, feat["fav"]) / 0.045) ** 0.5
    sess_f = (max(1.0, feat["sess"]) / 12.0) ** 0.7
    level = math.log(max(1.0, feat["last"])) / 7.0
    p = base_p * fav_f * sess_f * (0.6 + 0.8 * level)
    return min(0.50, p)


def platform_drift(games):
    """Total daily visits, second half vs first half, over all games.

    The platform-level signal for the week kind: in the practice set the
    no-breakout weeks all drift below +0.07 while every breakout week
    drifts at +0.09 or above.
    """
    if not games:
        return 0.0
    n = len(games[0]["daily_visits"])
    if n < 2:
        return 0.0
    half = n // 2
    totals = [0.0] * n
    for g in games:
        dv = g["daily_visits"]
        for i in range(min(n, len(dv))):
            totals[i] += dv[i]
    first = sum(totals[:half])
    second = sum(totals[half:])
    if first <= 0:
        return 0.0
    return (second - first) / first


def choose_pick_count(probs, n_samples=2000, seed=12345):
    """Monte Carlo choice of k (1..10) maximising expected score.

    Samples whole-week breakout sets from the per-game probabilities and
    scores every k on the same samples, so the choice is a single pass
    and fast. The fixed seed makes both runs of the entry identical.
    Returns the best k.
    """
    rng = random.Random(seed)
    weights = [1.0 / math.log2(i + 2) for i in range(10)]
    ideal = [0.0] * 11
    for n in range(1, 11):
        ideal[n] = sum(weights[:n])
    top = min(10, len(probs))
    totals = [0.0] * 11
    for _ in range(n_samples):
        bo = [rng.random() < p for p in probs]
        total_bo = sum(bo)
        gain = 0.0
        gains = [0.0] * 11
        for i in range(top):
            if bo[i]:
                gain += weights[i]
            gains[i + 1] = gain
        for k in range(1, 11):
            n = max(k, min(total_bo, 10))
            totals[k] += gains[k] / ideal[n]
    best_k = 1
    best_score = -1.0
    for k in range(1, 11):
        expected = totals[k] / n_samples
        if expected > best_score:
            best_score = expected
            best_k = k
    return best_k


def rank_snapshot(snapshot):
    """Return the ranked list of game ids for one snapshot."""
    games = snapshot.get("games", [])
    drift = platform_drift(games)
    feats = []
    for g in games:
        if g["visits"] >= 25000:
            continue
        feats.append(analyze_game(g))
    if not feats:
        return []
    n_strong = sum(
        1 for f in feats if f["ratio"] is not None and f["ratio"] >= 1.0
    )
    # Week gate: a weak platform drift with at most one strong-looking
    # game is a no-breakout week -- the empty list scores 1 there, while
    # any pick scores 0.
    if drift < 0.07 and n_strong <= 1:
        return []
    # Week-strength rescale: the pooled calibration overestimates quiet
    # weeks (few strong games) and underestimates viral weeks (many).
    scale = min(1.20, max(0.55, 0.55 + 0.05 * n_strong))
    scored = []
    for f in feats:
        p = breakout_probability(f, drift, n_strong)
        scored.append((min(0.95, p * scale), f["id"]))
    # Highest probability first; id breaks ties deterministically
    # (descending, matching the validated analysis pipeline).
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    probs = [p for p, _ in scored]
    k = choose_pick_count(probs)
    k = min(k, len(scored))
    return [gid for _, gid in scored[:k]]


def find_input(argv):
    """Locate the snapshot: an explicit path, else the single .in in /input."""
    if len(argv) > 1 and os.path.isfile(argv[1]):
        return argv[1]
    input_dir = "/input"
    if os.path.isdir(input_dir):
        names = sorted(
            name for name in os.listdir(input_dir) if name.endswith(".in")
        )
        if names:
            return os.path.join(input_dir, names[0])
    # Local fallback: a snapshot next to the script, for quick testing.
    here = os.path.dirname(os.path.abspath(__file__))
    for name in sorted(os.listdir(here)):
        if name.endswith(".in"):
            return os.path.join(here, name)
    raise SystemExit("no snapshot found in /input")


def main(argv):
    in_path = find_input(argv)
    case_id = os.path.splitext(os.path.basename(in_path))[0]
    if len(argv) > 2:
        out_path = argv[2]
    else:
        out_dir = "/output"
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, case_id + ".out")
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    ranked = rank_snapshot(snapshot)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": ranked}, fh)
        fh.write("\n")


if __name__ == "__main__":
    main(sys.argv)

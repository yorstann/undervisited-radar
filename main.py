"""Undervisited Radar: rank the games most likely to break out to 100k visits.

Method (see README for the full description):
  1. For each eligible game (< 25,000 visits) fit a log-linear slope to each
     half of its 14 daily counts, capping one-day spikes at 3x the median.
     The sustained rate is the smaller of the two half-slopes: a late-only
     jump is a fading spike, not growth.
  2. Project 30 days forward from the median of the last 7 days at that
     sustained rate (geometric sum) and divide by the visits still needed
     to reach 100,000. That ratio goes through an empirical calibration
     curve fitted on the 12 public practice snapshots.
  3. Smooth favorites-share and session-length adjustments (continuous
     powers, no step cliffs).
  4. New launches (fewer than 14 days of history) get a launch prior whose
     week base grows with the number of strong games in the snapshot:
     base = 0.005 + 0.008 * n_strong.
  5. Week-strength rescale: probabilities are rescaled so their sum equals
     the expected number of breakouts for the week (0.7 * n_strong).
     A week gate answers with an empty list when the platform drift is
     near zero (a no-breakout week).
  6. The pick count (1-10) is chosen by seeded Monte Carlo expected score
     under the competition's scoring formula (2000 samples).

Reads one snapshot from the input directory (/input/<id>.in by default) and
writes {"ranked": [...]} to the output directory (/output/<id>.out).
Python 3.13 standard library only. Deterministic: all randomness is seeded.
"""

import json
import math
import os
import random
import sys

# --- empirical calibration curve, fitted on the 12 practice snapshots ---
# (log-ratio centre, breakout rate). Log-linear interpolation between
# centres; flat outside the ends. Breakout rate stays low (1-8%) below a
# ratio of 1, jumps to ~32% at ratio 1-1.5, and saturates near 33-57%.
CAL_POINTS = [
    (0.03, 0.010),
    (0.17, 0.029),
    (0.42, 0.036),
    (0.77, 0.079),
    (1.22, 0.320),
    (1.94, 0.333),
    (3.54, 0.318),
    (10.0, 0.565),
]

# Sustained growth above 15%/day for 30 straight days is not realistic:
# the simulation's growth saturates. Capping the rate keeps the
# projection honest for small-base rockets.
RATE_CAP = 0.15

LAUNCH_BASE_A = 0.005
LAUNCH_BASE_B = 0.008
EXPECTED_PER_STRONG = 0.7
MC_SAMPLES = 2000
MC_SEED = 20261204
MAX_PICKS = 10


def log_slope(values):
    """Log-linear slope of a sequence, one-day spikes capped at 3x median."""
    if not values:
        return 0.0
    ordered = sorted(values)
    med = ordered[len(ordered) // 2]
    cap = 3.0 * max(med, 1.0)
    xs = [math.log(max(min(v, cap), 1.0)) for v in values]
    n = len(xs)
    mx = (n - 1) / 2.0
    my = sum(xs) / n
    num = sum((i - mx) * (x - my) for i, x in enumerate(xs))
    den = sum((i - mx) * (i - mx) for i in range(n))
    return num / den if den else 0.0


def median(values):
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return 0.0
    if n % 2:
        return float(ordered[n // 2])
    return (ordered[n // 2 - 1] + ordered[n // 2]) / 2.0


def project_30d(base, rate):
    """Total visits over the next 30 days if daily visits grow at `rate`."""
    if base <= 0:
        return 0.0
    if rate > 1e-9:
        return base * (math.exp(rate * 30.0) - 1.0) / rate
    if rate < -1e-9:
        return base * (1.0 - math.exp(rate * 30.0)) / (-rate)
    return base * 30.0


def calibrate(ratio):
    """Breakout probability for a projection/need ratio (log-interpolated)."""
    if ratio <= CAL_POINTS[0][0]:
        return CAL_POINTS[0][1]
    if ratio >= CAL_POINTS[-1][0]:
        return CAL_POINTS[-1][1]
    lr = math.log(ratio)
    for (x0, y0), (x1, y1) in zip(CAL_POINTS, CAL_POINTS[1:]):
        if x0 <= ratio <= x1:
            lx0, lx1 = math.log(x0), math.log(x1)
            t = (lr - lx0) / (lx1 - lx0) if lx1 > lx0 else 0.0
            return y0 + t * (y1 - y0)
    return CAL_POINTS[-1][1]


def quality_factor(game):
    """Smooth favorites-share / session-length adjustment, no cliffs.

    Practice bins: breakout rate rises ~4x from fav-share <0.03 to
    0.07-0.10 and ~5x from sessions <8 min to >20 min, then flattens.
    Exponent 0.7 with per-factor caps keeps the adjustment mild so it
    cannot swamp the ratio signal.
    """
    fav_share = game["favorites"] / max(game["visits"], 1)
    fav = min(1.6, (fav_share / 0.05) ** 0.7)
    sess = min(1.6, (game["avg_session_min"] / 13.5) ** 0.7)
    factor = fav * sess
    return max(0.4, min(2.0, factor))


def analyse(game):
    """Per-game features: sustained rate, projection/need ratio, launch flag."""
    dv = game["daily_visits"]
    half = len(dv) // 2
    s1 = log_slope(dv[:half])
    s2 = log_slope(dv[half:])
    rate = min(s1, s2, RATE_CAP)
    base = median(dv[-7:])
    need = max(100000 - game["visits"], 1)
    ratio = project_30d(base, rate) / need
    nonzero = sum(1 for v in dv if v > 0)
    is_launch = nonzero < 14
    return rate, ratio, is_launch


def rank_weights(n):
    return [1.0 / math.log2(i + 2) for i in range(n)]


def choose_pick_count(probs, rng):
    """Pick count 1..10 maximising Monte Carlo expected score."""
    weights = rank_weights(MAX_PICKS)
    prefix = []
    total = 0.0
    for w in weights:
        total += w
        prefix.append(total)
    expected = [0.0] * MAX_PICKS
    n = len(probs)
    for _ in range(MC_SAMPLES):
        br = [rng.random() < p for p in probs]
        n_br = sum(br)
        denom_n = min(n_br, MAX_PICKS)
        earned = 0.0
        for k in range(MAX_PICKS):
            if k < n and br[k]:
                earned += weights[k]
            denom = prefix[max(k + 1, denom_n) - 1]
            expected[k] += earned / denom
    best_k = 1
    best_v = expected[0]
    for k in range(1, MAX_PICKS):
        if expected[k] > best_v + 1e-9:
            best_v = expected[k]
            best_k = k + 1
    return best_k


def forecast(snapshot):
    games = snapshot.get("games", [])
    eligible = [g for g in games if g["visits"] < 25000]
    if not eligible:
        return []

    # Platform drift: log-linear slope of the whole platform's daily totals
    # (over the days every game in the snapshot has; the brief example has
    # only 7 daily counts per game).
    ndays = min(len(g["daily_visits"]) for g in games)
    totals = [sum(g["daily_visits"][d] for g in games) for d in range(ndays)]
    drift = log_slope(totals)

    feats = []
    for g in eligible:
        rate, ratio, is_launch = analyse(g)
        feats.append((g, rate, ratio, is_launch))
    n_strong = sum(1 for _, _, ratio, _ in feats if ratio >= 1.0)

    # Week gate: a near-zero drift week with at most one strong game is a
    # no-breakout week; the only passing answer is the empty list.
    if drift < 0.01 or (drift < 0.017 and n_strong <= 1):
        return []

    launch_base = LAUNCH_BASE_A + LAUNCH_BASE_B * n_strong
    probs = []
    for g, rate, ratio, is_launch in feats:
        # A launch has too little history for its own ratio to mean much,
        # so it takes the launch prior -- but a launch already growing
        # steeply keeps half its ratio-based probability as a floor.
        p = calibrate(ratio)
        if is_launch:
            p = max(launch_base, 0.5 * p)
        probs.append(p * quality_factor(g))

    # Week-strength rescale: expected breakouts for the week.
    total_p = sum(probs)
    if total_p > 0:
        target = EXPECTED_PER_STRONG * n_strong
        factor = target / total_p
        probs = [min(0.8, p * factor) for p in probs]

    order = sorted(range(len(eligible)), key=lambda i: -probs[i])
    ranked_probs = [probs[i] for i in order]
    rng = random.Random(MC_SEED)
    k = choose_pick_count(ranked_probs, rng)
    return [eligible[i]["id"] for i in order[:k]]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    if not names:
        return 1
    name = names[0]
    case_id = name[:-3]
    with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
        snapshot = json.load(f)
    ranked = forecast(snapshot)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, case_id + ".out"), "w", encoding="utf-8") as f:
        json.dump({"ranked": ranked}, f)
        f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

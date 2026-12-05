#!/usr/bin/env python3
"""Undervisited Radar v4: rank the Roblox games most likely to pass 100,000
visits within 30 days after a snapshot.

Reads one snapshot from /input/<id>.in, writes {"ranked": [...]} (at most 10
eligible game ids, likeliest first) to /output/<id>.out. Python 3.13 standard
library only, deterministic, no network.

Method
------
1.  Sustained growth from non-zero days only.  For each eligible game
    (<25,000 visits) take the days with visits > 0 -- a game released fewer
    than 14 days ago has zeros before its release, and those zeros say
    nothing about its growth.  Fit a log-linear slope to each half of the
    non-zero days (one-day spikes capped at 3x the median); the sustained
    rate is the smaller of the two half-slopes, capped at 15%/day.  With
    fewer than 4 non-zero days there is no second half, so the slope is fit
    over all of them.
2.  Projection vs need.  Project 30 days forward from the median of the
    last up-to-3 non-zero daily counts at the sustained rate (geometric
    sum) and divide by the visits still needed to reach 100,000.  That
    ratio is the game's "nz-ratio".
3.  Separate calibration for launches and older games.  The same nz-ratio
    means something different for a 2-day-old launch than for a 14-day
    grower, so each group has its own empirical ratio -> probability curve,
    fitted on the 12 public practice snapshots (Laplace-smoothed binned
    breakout rates):
      launches:    low until a ratio of ~1, ~15% at 1-2, ~17% at 2-5
      older games: ~2% below 0.5, ~6% at 0.5-1, ~37% at 1-2, ~47% at 2-5
    A launch's probability is also capped by how many non-zero days it
    has (1 day: 0.08, 2 days: 0.10, 3 days: 0.12, 4+: 0.20, and 0.24 after
    the quality adjustment): two days of data cannot support a 40%
    breakout claim, however steep they look.
4.  Staying power.  Favorites share and session length adjust the
    probability (square-root powers around the typical 0.05 share and
    13.5 minutes, clamped to [0.33, 3]).
5.  Week sense.  Probabilities are rescaled so their sum equals the
    expected number of breakouts for the week (0.7 x the number of strong
    games), where a strong game is one with nz-ratio >= 1 on at least 4
    non-zero days -- counting 2-day launches as strong inflates the week
    and makes the program over-pick.  Platform drift (the log-linear slope
    of the whole platform's summed daily visits) gates no-breakout weeks:
    when drift is near zero the answer is the empty list, the only passing
    answer there.
6.  How many to pick.  The pick count (1-10) maximises the expected score
    under the competition's scoring formula, by seeded Monte Carlo
    (1000 samples, fixed seed) over the ranked probabilities.
"""

import json
import math
import os
import random
import sys

# Empirical nz-ratio -> breakout-probability curves, fitted on the 12 public
# practice snapshots (binned rates, Laplace-smoothed toward the base rate).
LAUNCH_KNOTS = [
    (0.0, 0.014818), (0.1, 0.021169), (0.35, 0.065871), (0.75, 0.009321),
    (1.5, 0.152445), (3.5, 0.171232), (10.0, 0.023969),
]
OLDER_KNOTS = [
    (0.0, 0.003270), (0.1, 0.004672), (0.35, 0.021349), (0.75, 0.063979),
    (1.5, 0.370706), (3.5, 0.474967), (10.0, 0.119896),
]

# Launch probability caps by number of non-zero days (1, 2, 3, 4+).
LAUNCH_CAPS = (0.08, 0.10, 0.12, 0.20)
LAUNCH_CAP_AFTER_QUALITY = 0.24

SLOPE_CAP = 0.15
SLOPE_FLOOR = -0.5
TARGET_VISITS = 100000
ELIGIBLE_BELOW = 25000
FORECAST_DAYS = 30
RESCALE_FACTOR = 0.7
MC_SAMPLES = 1000
MC_SEED = 20261205


def loglin_slope(xs, ys):
    """Least-squares slope of log(y) on x."""
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def game_features(game):
    """nz-ratio and friends for one eligible game, or None if it has no
    non-zero day at all."""
    daily = game["daily_visits"]
    nz = [(i, v) for i, v in enumerate(daily) if v > 0]
    if not nz:
        return None
    values = [v for _, v in nz]
    ordered = sorted(values)
    median = ordered[len(ordered) // 2]
    cap = 3.0 * median if median > 0 else float("inf")
    capped = [(i, min(v, cap)) for i, v in nz]
    n = len(capped)
    logvals = [math.log(v) for _, v in capped]
    if n >= 4:
        half = n // 2
        s1 = loglin_slope([i for i, _ in capped[:half]], logvals[:half])
        s2 = loglin_slope([i for i, _ in capped[half:]], logvals[half:])
        slope = min(s1, s2)
    else:
        slope = loglin_slope([i for i, _ in capped], logvals)
    slope = max(SLOPE_FLOOR, min(SLOPE_CAP, slope))
    last = sorted(v for _, v in capped[-3:])
    base = last[len(last) // 2]
    if slope != 0:
        proj = base * (((1.0 + slope) ** FORECAST_DAYS - 1.0) / slope)
    else:
        proj = base * float(FORECAST_DAYS)
    need = TARGET_VISITS - game["visits"]
    ratio = proj / need if need > 0 else 0.0
    visits = game["visits"]
    fav = game["favorites"] / visits if visits else 0.0
    return {
        "ratio": ratio,
        "fav": fav,
        "sess": game["avg_session_min"],
        "launch": game["days_since_release"] < 14,
        "nz": n,
    }


def calibrate(ratio, knots):
    """Piecewise-linear interpolation over the (ratio, probability) knots."""
    if ratio <= knots[0][0]:
        return knots[0][1]
    for (x0, y0), (x1, y1) in zip(knots, knots[1:]):
        if ratio <= x1:
            t = (ratio - x0) / (x1 - x0)
            return y0 + t * (y1 - y0)
    return knots[-1][1]


def platform_drift(games):
    """Log-linear slope of the platform's summed daily visits."""
    length = max((len(g["daily_visits"]) for g in games), default=0)
    if length < 2:
        return 0.0
    totals = [0] * length
    for g in games:
        for i, v in enumerate(g["daily_visits"]):
            totals[i] += v
    return loglin_slope(list(range(length)), [math.log(max(t, 1)) for t in totals])


def pick_count(probs, samples=MC_SAMPLES, seed=MC_SEED):
    """Pick count 1..10 maximising expected score under the competition's
    formula, by seeded Monte Carlo with common random numbers."""
    n = len(probs)
    kmax = min(10, n)
    if kmax <= 1:
        return kmax
    rng = random.Random(seed)
    weights = [1.0 / math.log2(i + 2) for i in range(10)]
    den = [0.0] * 11
    for m in range(1, 11):
        den[m] = den[m - 1] + weights[m - 1]
    draws = []
    for _ in range(samples):
        hits = 0
        run = 0.0
        cnum = [0.0] * 10
        for j, p in enumerate(probs):
            hit = rng.random() < p
            if hit:
                hits += 1
                if j < 10:
                    run += weights[j]
            if j < 10:
                cnum[j] = run
        draws.append((hits, cnum))
    best_k, best_e = 1, -1.0
    for k in range(1, kmax + 1):
        total = 0.0
        for hits, cnum in draws:
            if hits == 0:
                continue
            m = k if k > hits else hits
            if m > 10:
                m = 10
            total += cnum[k - 1] / den[m]
        expected = total / samples
        if expected > best_e + 1e-12:
            best_e, best_k = expected, k
    return best_k


def rank(snapshot):
    games = snapshot["games"]
    scored = []
    for game in games:
        if game["visits"] >= ELIGIBLE_BELOW:
            continue
        feat = game_features(game)
        if feat is None:
            continue
        if feat["launch"]:
            p = calibrate(feat["ratio"], LAUNCH_KNOTS)
            bucket = 0 if feat["nz"] <= 1 else 1 if feat["nz"] == 2 else \
                2 if feat["nz"] == 3 else 3
            p = min(p, LAUNCH_CAPS[bucket])
        else:
            p = calibrate(feat["ratio"], OLDER_KNOTS)
        quality = ((feat["fav"] / 0.05) ** 0.5 *
                   (feat["sess"] / 13.5) ** 0.5)
        quality = max(0.33, min(3.0, quality))
        p = max(0.001, min(0.95, p * quality))
        if feat["launch"]:
            p = min(p, LAUNCH_CAP_AFTER_QUALITY)
        scored.append((game["id"], p, feat["ratio"], feat["nz"]))
    if not scored:
        return []
    n_strong = sum(1 for _, _, r, nz in scored if r >= 1.0 and nz >= 4)
    drift = platform_drift(games)
    if drift < 0.01 or (drift < 0.017 and n_strong <= 1):
        return []
    total = sum(p for _, p, _, _ in scored)
    if n_strong > 0 and total > 0:
        target = RESCALE_FACTOR * n_strong
        scored = [(i, p * target / total, r, nz) for i, p, r, nz in scored]
    scored.sort(key=lambda t: (-t[1], t[0]))
    probs = [p for _, p, _, _ in scored]
    k = pick_count(probs)
    return [gid for gid, _, _, _ in scored[:k]]


def main(argv):
    if len(argv) >= 3:
        in_path, out_path = argv[1], argv[2]
    else:
        in_dir = "/input"
        names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
        if not names:
            return 1
        in_path = os.path.join(in_dir, names[0])
        case_id = names[0][:-3]
        out_path = os.path.join("/output", case_id + ".out")
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    picks = rank(snapshot)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": picks}, fh)
        fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

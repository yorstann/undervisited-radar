#!/usr/bin/env python3
"""Undervisited Radar v7 — breakout forecaster, written from scratch.

Reads one simulated Roblox snapshot from /input/<id>.in and writes a ranked
shortlist of at most 10 eligible game ids (visits < 25,000) to
/output/<id>.out: the games most likely to pass 100,000 visits within the
30 days after the snapshot, likeliest first.

Method (fitted on the 12 public practice snapshots, 2,325 eligible games,
68 breakouts; leave-one-week-out mean 0.744):
  * Adequacy ratio: project 30 days forward geometrically from the median
    of the last 3 non-zero daily counts, at the daily growth rate, divided
    by the visits still needed to reach 100,000.  The rate is the full
    log-linear slope for young games (4 or fewer non-zero days, where a
    split-half slope is noise) and the smaller of the two half-slopes for
    older games (a game is only as strong as its weaker half).  Rates are
    capped at 0.15/day.
  * Empirical cell table: the ratio band, the share of day-to-day rises,
    and the young/old split map to a breakout rate, smoothed toward the
    global rate.  First-day launches get their own table (first-day
    visits x favorites share); one-day wonders that already faded get a
    flat near-zero rate.
  * Held-surge lift: a game whose daily peak is at least twice its median
    and whose recent level still holds most of that peak gets its
    probability lifted toward the held-surge cell rate.
  * Quality: favorites share and session length nudge the probability up
    or down, with tight caps so quality never swamps the growth signal.
  * Week gate: when the whole platform's daily visits drift is below
    0.01 the week is a no-breakout week and the answer is empty.
  * Week rescale: probabilities are rescaled so their sum matches the
    breakout count predicted from the probability sum and the drift.
  * Pick count: 1..10 picks are compared by exact expected score under a
    Poisson model of the breakouts left outside the list, and the best
    count wins.

Deterministic: no randomness, no clock, no network, stdlib only.
"""

import json
import math
import os

# --- fitted constants (12 public practice snapshots) -----------------------
GLOBAL_RATE = 0.0292
SLOPE_CAP = 0.15
GATE_DRIFT = 0.01
SURGE_WEIGHT = 0.3
SMOOTH_K = 0.75

# Grower table: (ratio band, up band, young band) -> breakout probability.
# Ratio bands: 0:<0.5, 1:[0.5,1), 2:[1,2), 3:[2,5), 4:>=5.
# Up bands: 0:<0.5, 1:[0.5,0.65), 2:>=0.65.  Young band: 0:<=4 non-zero
# days, 1:more.  Smoothed toward GLOBAL_RATE with k=0.75.
GROWER = {
    (0, 0, 0): 0.0131, (0, 0, 1): 0.0027, (0, 1, 0): 0.0223,
    (0, 1, 1): 0.0159, (0, 2, 0): 0.0006, (0, 2, 1): 0.0095,
    (1, 0, 0): 0.0038, (1, 0, 1): 0.0009, (1, 1, 0): 0.0020,
    (1, 1, 1): 0.0637, (1, 2, 0): 0.0545, (1, 2, 1): 0.0413,
    (2, 0, 0): 0.0080, (2, 0, 1): 0.0032, (2, 1, 0): 0.0046,
    (2, 1, 1): 0.5151, (2, 2, 0): 0.1371, (2, 2, 1): 0.3910,
    (3, 0, 0): 0.0292, (3, 0, 1): 0.0292, (3, 1, 0): 0.0058,
    (3, 1, 1): 0.3154, (3, 2, 0): 0.2769, (3, 2, 1): 0.5581,
    (4, 0, 0): 0.0125, (4, 0, 1): 0.0292, (4, 1, 0): 0.0292,
    (4, 1, 1): 0.0292, (4, 2, 0): 0.0032, (4, 2, 1): 0.5256,
}

# First-day table: (first-day visits band, favorites band) -> probability.
# Visits bands: 0:<300, 1:[300,800), 2:>=800.  Favorites bands: 0:<0.05,
# 1:>=0.05.  Smoothed toward GLOBAL_RATE with k=0.75.
FIRSTDAY = {
    (0, 0): 0.0015, (0, 1): 0.0693, (1, 0): 0.0046,
    (1, 1): 0.1319, (2, 0): 0.0951, (2, 1): 0.8058,
}

# Held-surge table: (peak band, hold band) -> probability.  Peak bands:
# 1:[2,3), 2:>=3 times the median day.  Hold bands: 2:[0.7,0.9),
# 3:>=0.9 of the peak.  Smoothed toward GLOBAL_RATE with k=0.75.
SURGE = {
    (1, 2): 0.1697, (1, 3): 0.2543, (2, 2): 0.2459, (2, 3): 0.6995,
}

# Week rescale: expected breakouts = a + b * sum(prob) + c * drift.
REG_A = -4.2175
REG_B = 1.5745
REG_C = 15.0193

FADED_PROB = 0.01


def median(values):
    ordered = sorted(values)
    return ordered[len(ordered) // 2] if ordered else 0.0


def ols_slope(xs, ys):
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def project(base, rate):
    """30-day geometric sum of daily visits growing at `rate` from `base`."""
    r = min(max(rate, 0.0), SLOPE_CAP)
    if r <= 1e-9:
        return base * 30.0
    return base * ((1.0 + r) ** 30 - 1.0) / r


def game_features(game):
    """Per-game signals, computed from the 14 daily counts only."""
    daily = game["daily_visits"]
    nz = [v for v in daily if v > 0]
    n = len(nz)
    base = median(nz[-3:]) if nz else 0.0
    if n >= 2:
        slope = ols_slope(list(range(n)), [math.log(v) for v in nz])
    else:
        slope = 0.0
    half = n // 2
    if half >= 2:
        s1 = ols_slope(list(range(half)), [math.log(v) for v in nz[:half]])
    else:
        s1 = slope
    if n - half >= 2:
        s2 = ols_slope(list(range(n - half)), [math.log(v) for v in nz[half:]])
    else:
        s2 = slope
    smin = min(s1, s2)
    need = max(1, 100000 - game["visits"])
    ratio = project(base, slope) / need
    ratio_min = project(base, smin) / need
    ups = sum(1 for a, b in zip(nz, nz[1:]) if b > a)
    upfrac = ups / max(1, n - 1) if n >= 2 else 0.0
    peak = max(nz) if nz else 0.0
    last_mean = sum(nz[-3:]) / len(nz[-3:]) if nz else 0.0
    ordered = sorted(nz)
    spike2 = ordered[-1] / max(ordered[-2], 1) if len(ordered) >= 2 else 1.0
    fade2 = last_mean / max(peak, 1.0) if nz else 0.0
    spike = peak / max(median(nz), 1.0) if nz else 0.0
    fade = last_mean / max(peak, 1.0) if nz else 0.0
    fav = game["favorites"] / max(game["visits"], 1)
    return {
        "id": game["id"],
        "nz": n,
        "x1": nz[0] if nz else 0,
        "ratio": ratio,
        "ratio_min": ratio_min,
        "up": upfrac,
        "spike2": spike2,
        "fade2": fade2,
        "spike": spike,
        "fade": fade,
        "fav": fav,
        "sess": game["avg_session_min"],
    }


def ratio_band(r):
    if r < 0.5:
        return 0
    if r < 1.0:
        return 1
    if r < 2.0:
        return 2
    if r < 5.0:
        return 3
    return 4


def up_band(u):
    if u < 0.5:
        return 0
    if u < 0.65:
        return 1
    return 2


def adequacy(feat):
    """Growth adequacy: full slope for young games, weaker half for old."""
    if feat["nz"] <= 4:
        return feat["ratio"]
    return feat["ratio_min"]


def quality(feat):
    """Favorites/session nudge, tightly capped so it never swamps growth."""
    qf = (max(feat["fav"], 0.005) / 0.05) ** 0.3
    qs = (max(feat["sess"], 1.0) / 13.5) ** 0.5
    qf = min(1.4, max(0.7, qf))
    qs = min(1.3, max(0.8, qs))
    return qf * qs


def probability(feat):
    """Breakout probability for one eligible game."""
    if feat["nz"] == 1:
        xb = 0 if feat["x1"] < 300 else (1 if feat["x1"] < 800 else 2)
        fb = 0 if feat["fav"] < 0.05 else 1
        return min(0.9, max(0.001, FIRSTDAY[(xb, fb)]))
    if feat["spike2"] >= 1.8 and feat["fade2"] < 0.7:
        return FADED_PROB
    r = adequacy(feat)
    key = (ratio_band(r), up_band(feat["up"]), 0 if feat["nz"] <= 4 else 1)
    p = GROWER.get(key, GLOBAL_RATE)
    if feat["spike"] >= 2.0 and feat["fade"] >= 0.7:
        sb = 1 if feat["spike"] < 3.0 else 2
        fb = 2 if feat["fade"] < 0.9 else 3
        p = max(p, SURGE[(sb, fb)] * SURGE_WEIGHT)
    return min(0.9, max(0.001, p * quality(feat)))


def platform_drift(games):
    """Log-linear slope of the platform's total daily visits.

    Uses however many days the snapshot actually carries (14 on real
    snapshots, 7 on the brief's example); missing trailing days are not
    treated as zeros.
    """
    ndays = max((len(game["daily_visits"]) for game in games), default=0)
    totals = [0] * ndays
    for game in games:
        daily = game["daily_visits"]
        for i, v in enumerate(daily):
            totals[i] += v
    return ols_slope(list(range(ndays)), [math.log(max(t, 1)) for t in totals])


def expected_scores(probs, lam_out):
    """Expected score for keeping k=1..len(probs) picks, best first.

    Breakouts outside the list are modelled as Poisson(lam_out); the
    expectation is exact by enumerating which of the kept picks break out.
    """
    n = len(probs)
    weights = [1.0 / math.log2(i + 1) for i in range(1, 61)]
    cum = [0.0]
    for w in weights:
        cum.append(cum[-1] + w)
    pois = []
    for b in range(41):
        if lam_out > 0:
            p = math.exp(-lam_out) * lam_out ** b / math.factorial(b)
        else:
            p = 1.0 if b == 0 else 0.0
        pois.append(p)
    total = sum(pois)
    pois = [p / total for p in pois]
    denom = {}
    for k in range(1, n + 1):
        for cnt in range(0, k + 1):
            denom[(k, cnt)] = sum(
                pb / cum[min(max(k, cnt + b), 10)] for b, pb in enumerate(pois)
            )
    out = []
    for k in range(1, n + 1):
        tot = 0.0
        for mask in range(1 << k):
            pr = 1.0
            num = 0.0
            cnt = 0
            for i in range(k):
                if mask >> i & 1:
                    pr *= probs[i]
                    num += weights[i]
                    cnt += 1
                else:
                    pr *= 1.0 - probs[i]
            if pr == 0.0 or num == 0.0:
                continue
            tot += pr * num * denom[(k, cnt)]
        out.append(tot)
    return out


def solve(snapshot):
    """Rank the eligible games of one snapshot, likeliest breakout first."""
    games = snapshot["games"]
    ndays = max((len(g["daily_visits"]) for g in games), default=0)
    drift = platform_drift(games)
    # The gate was fitted on full 14-day platform drift; a shorter
    # snapshot (the brief's 7-day example) carries no week-kind signal,
    # so the gate only applies to full-length snapshots.
    if ndays >= 14 and drift < GATE_DRIFT:
        return []
    feats = []
    for game in games:
        if game["visits"] >= 25000:
            continue
        feats.append(game_features(game))
    if not feats:
        return []
    probs = [probability(f) for f in feats]
    total = sum(probs)
    if total > 0:
        est = max(0.5, REG_A + REG_B * total + REG_C * drift)
        factor = min(3.0, max(0.3, est / total))
        probs = [min(0.95, p * factor) for p in probs]
    order = sorted(range(len(probs)), key=lambda i: -probs[i])
    top = [feats[i] for i in order[:10]]
    top_probs = [probs[i] for i in order[:10]]
    best_k = 1
    best_score = -1.0
    for k in range(1, len(top) + 1):
        lam_out = max(0.0, sum(probs[i] for i in order[k:]))
        scores = expected_scores(top_probs, lam_out)
        if scores[k - 1] > best_score:
            best_score = scores[k - 1]
            best_k = k
    return [g["id"] for g in top[:best_k]]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return 0
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        if not name.endswith(".in"):
            continue
        case_id = name[:-3]
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        ranked = solve(snapshot)
        with open(
            os.path.join(out_dir, case_id + ".out"), "w", encoding="utf-8"
        ) as fh:
            fh.write(json.dumps({"ranked": ranked}) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

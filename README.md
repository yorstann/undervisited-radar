# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun bounty](https://img.shields.io/badge/make.fun-bounty-7c3aed)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Python 3.13](https://img.shields.io/badge/python-3.13-blue)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Practice 12/12](https://img.shields.io/badge/practice-12%2F12-green)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A forecaster that reads one simulated Roblox snapshot (`/input/<id>.in`) and
writes the games under 25,000 visits most likely to pass 100,000 visits
within the next 30 days (`/output/<id>.out`), likeliest first, at most 10.
Python 3.13 standard library only, deterministic, ~0.1 s per case.

## Method

1. **Sustained growth from non-zero days only.** For each eligible game,
   fit a log-linear slope to each half of its *non-zero* daily counts,
   capping one-day spikes at 3x the median. A game released fewer than 14
   days ago has zeros before its release, and those zeros say nothing
   about its growth -- v3's slope over all 14 days (zeros included) made
   every young launch score a ratio near zero. The sustained rate is the
   *smaller* of the two half-slopes, capped at 15%/day.
2. **Projection vs need.** Project 30 days forward from the median of the
   last up-to-3 non-zero daily counts at the sustained rate (geometric
   sum) and divide by the visits still needed to reach 100,000. That is
   the game's "nz-ratio".
3. **Separate calibration for launches and older games.** The same
   nz-ratio means something different for a 2-day-old launch than for a
   14-day grower, so each group has its own empirical ratio -> probability
   curve, fitted on the 12 public practice snapshots (Laplace-smoothed
   binned breakout rates): launches stay low until a ratio of ~1 (~15% at
   1-2, ~17% at 2-5), while older games jump to ~37% at 1-2 and ~47% at
   2-5.
4. **Young launches are capped, not trusted.** A launch's probability is
   capped by its number of non-zero days (1 day: 0.08, 2 days: 0.10,
   3 days: 0.12, 4+: 0.20, 0.24 after the quality adjustment). Two days
   like `[955, 1176]` look like a 5x ratio but break out only ~1 time in
   8 -- the cap keeps those launches from crowding real growers out of
   the top 10.
5. **Staying power.** Smooth favorites-share and session-length
   adjustments (square-root powers around the typical 0.05 share and 13.5
   minutes, clamped to [0.33, 3]).
6. **Week sense.** Probabilities are rescaled so their sum equals the
   expected number of breakouts for the week (`0.7 x n_strong`), where a
   strong game is one with nz-ratio >= 1 on at least 4 non-zero days --
   counting 2-day launches as strong inflates the week and makes the
   program over-pick in quiet weeks. When the platform drift (log-linear
   slope of the platform's summed daily visits) is near zero, the week is
   a no-breakout week and the answer is the empty list -- the only passing
   answer there.
7. **How many to pick.** The pick count (1-10) is chosen by seeded Monte
   Carlo expected score (1000 samples, fixed seed) under the competition's
   scoring formula: in a quiet week with 2 breakouts, picking 2 scores far
   more than picking 10; in a viral week, picking 10 is right.

## Practice results (kit checker, bar 0.4; ex1 must score 1.000)

| case | kind | score | | case | kind | score |
|------|------|-------|-|------|------|-------|
| ex1 | example | **1.000** | | p07 | viral | 0.687 |
| p01 | quiet | 0.613 | | p08 | viral | 0.852 |
| p02 | quiet | 0.613 | | p09 | viral | 0.556 |
| p03 | quiet | 0.765 | | p10 | no-breakout | 1.000 |
| p04 | normal | 0.723 | | p11 | no-breakout | 1.000 |
| p05 | normal | 0.637 | | p12 | no-breakout | 1.000 |
| p06 | normal | 0.536 | | **mean** | | **0.748** |

**12/12 practice snapshots pass (v3: 0.703).** Leave-one-week-out check on
the fitted calibration curves: mean 0.718, still 12/12. Deterministic (two
runs byte-identical on all 13 cases) and fast (slowest case 0.48 s of the
2 s cap).

## Run it

```sh
python3 main.py   # reads /input/<id>.in, writes /output/<id>.out
```

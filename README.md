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
   capping one-day spikes at 3x the median -- the cap applies to the
   projection base too, so a spike in the last 3 days cannot set the
   level. A game released fewer than 14 days ago has zeros before its
   release, and those zeros say nothing about its growth. The sustained
   rate is the *smaller* of the two half-slopes, capped at 15%/day --
   except for games with fewer than 6 non-zero days, where the two halves
   are 1-3 points each and pure noise: there the whole-series slope is
   used instead. That one change is worth +0.04 of practice mean: young
   launches with strong early growth were being scored on a meaningless
   half-slope.
2. **Projection vs need.** Project 30 days forward from the median of the
   last up-to-3 capped non-zero daily counts at the sustained rate
   (geometric sum) and divide by the visits still needed to reach
   100,000. That is the game's "ratio".
3. **Separate calibration per age group.** The same ratio means something
   different for a 1-day launch than for a 14-day grower, so each group
   (non-launch, and launches with 1, 2, 3-5, or 6+ non-zero days) has its
   own empirical ratio -> probability curve: Laplace-smoothed binned
   breakout rates, non-decreasing in ratio -- except that a young launch
   with ratio >= 5 is a two-day wonder whose slope cannot sustain itself
   (0/7 broke out), so its top bin keeps its own low smoothed rate
   instead of being forced up.
4. **Young launches are capped, not trusted.** A launch's probability is
   capped by its number of non-zero days (1 day: 0.08, 2 days: 0.10,
   3 days: 0.12, 4+: 0.24). Two days like `[955, 1176]` look like a 5x
   ratio but break out only ~1 time in 8 -- the cap keeps those launches
   from crowding real growers out of the top 10 in quiet weeks.
5. **Staying power.** Smooth favorites-share and session-length
   adjustment: sqrt((fav share / 0.05) * (session / 13.5 min)), clamped
   to [0.33, 3]. Quality separates breakouts at every ratio in every
   kind of week, but never overrides the ratio signal on its own.
6. **Viral weeks are different.** When at least 12 games are strong
   (ratio >= 1 on 4+ non-zero days) the week is viral: 11-18 games break
   out and 10 slots are fought over by the top ~20 candidates, so ranking
   *inside* a ratio bin matters. There the binned curve is replaced by
   log-linear interpolation between bin centres, and the young-launch
   caps are relaxed 4x. In quiet/normal weeks the binned curve and the
   strict caps stay, because one wrong young launch costs far more when
   only 2-4 games break out.
7. **Week sense.** Probabilities are rescaled so their sum equals the
   expected number of breakouts for the week (`0.7 x n_strong`), where a
   strong game is one with ratio >= 1 on at least 4 non-zero days.
   When the platform drift (log-linear slope of the platform's summed
   daily visits) is near zero, the week is a no-breakout week and the
   answer is the empty list -- the only passing answer there.
8. **How many to pick.** The pick count (1-10) is chosen by exact
   expected score under the competition's scoring formula: every outcome
   of the top 10 picks is enumerated and the breakouts outside them are
   modelled as Poisson. In a quiet week with 2 breakouts, picking 2
   scores far more than picking 10; in a viral week, picking 10 is right.

## Practice results (kit checker, bar 0.4; ex1 must score 1.000)

| case | kind | score | | case | kind | score |
|------|------|-------|-|------|------|-------|
| ex1 | example | **1.000** | | p07 | viral | 0.629 |
| p01 | quiet | 0.613 | | p08 | viral | 0.792 |
| p02 | quiet | 1.000 | | p09 | viral | 0.568 |
| p03 | quiet | 0.765 | | p10 | no-breakout | 1.000 |
| p04 | normal | 0.723 | | p11 | no-breakout | 1.000 |
| p05 | normal | 0.637 | | p12 | no-breakout | 1.000 |
| p06 | normal | 0.527 | | **mean** | | **0.771** |

**12/12 practice snapshots pass (v6: 0.770, v4: 0.748).** Leave-one-week-out check on
the fitted calibration curves: mean 0.770 (v4: 0.718) -- the gain is real,
not in-sample fitting: every design choice above was kept only if it also
beat v4 on held-out weeks. What did NOT make it in, though the pooled
numbers looked tempting: a first-day launch table (broke quiet weeks),
a held-surge boost (no effect), dead-zone / up-fraction down-weighting
(no effect once the age-group curves were in), and a fully interpolated
curve (helped viral weeks, broke quiet ones -- hence interpolation only
in viral weeks). Deterministic (two runs byte-identical on all 13 cases)
and fast (all 13 cases in 0.43 s of the 2 s cap each).

## Run it

```sh
python3 main.py   # reads /input/<id>.in, writes /output/<id>.out
```

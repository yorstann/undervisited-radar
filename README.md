# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun bounty](https://img.shields.io/badge/make.fun-bounty-7c3aed)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Python 3.13](https://img.shields.io/badge/python-3.13-blue)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Practice 12/12](https://img.shields.io/badge/practice-12%2F12-green)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A forecaster that reads one simulated Roblox snapshot (`/input/<id>.in`) and
writes the games under 25,000 visits most likely to pass 100,000 visits
within the next 30 days (`/output/<id>.out`), likeliest first, at most 10.
Python 3.13 standard library only, deterministic, ~0.1 s per case.

## Method

1. **Sustained growth, not spikes.** For each eligible game, fit a
   log-linear slope to each half of its 14 daily counts, capping one-day
   spikes at 3x the median. The sustained rate is the *smaller* of the two
   half-slopes: a late-only jump is a fading spike. The rate is capped at
   15%/day — 30 straight days of faster exponential growth is not realistic.
2. **Projection vs need.** Project 30 days forward from the median of the
   last 7 days at the sustained rate (geometric sum) and divide by the
   visits still needed to reach 100,000.
3. **Empirical calibration.** The projection/need ratio goes through a
   calibration curve fitted on the 12 public practice snapshots: breakout
   rate stays at 1–8% below a ratio of 1, jumps to ~32% at ratio 1–1.5, and
   saturates near 33–57%.
4. **Staying power.** Smooth favorites-share and session-length adjustments
   (continuous powers, capped) — breakout games average a higher favorites
   share (~0.07 vs ~0.05) and longer sessions (~17 vs ~13.5 min).
5. **Launches.** A game with fewer than 14 days of history takes a launch
   prior whose week base grows with the number of strong games in the
   snapshot: `0.005 + 0.008 × n_strong` (launches break out ~1% in quiet
   weeks but ~12% in viral ones) — or half its ratio-based probability,
   whichever is higher.
6. **Week sense.** Probabilities are rescaled so their sum equals the
   expected number of breakouts for the week (`0.7 × n_strong`). When the
   platform drift is near zero with at most one strong game, the week is a
   no-breakout week and the answer is the empty list — the only passing
   answer there.
7. **How many to pick.** The pick count (1–10) is chosen by seeded Monte
   Carlo expected score (2000 samples) under the competition's scoring
   formula: in a quiet week with 2 breakouts, picking 2 scores far more
   than picking 10; in a viral week, picking 10 is right.

## Practice results (kit checker, bar 0.4; ex1 must score 1.000)

| case | kind | score | | case | kind | score |
|------|------|-------|-|------|------|-------|
| ex1 | example | **1.000** | | p07 | viral | 0.442 |
| p01 | quiet | 0.613 | | p08 | viral | 0.702 |
| p02 | quiet | 0.613 | | p09 | viral | 0.511 |
| p03 | quiet | 0.704 | | p10 | no-breakout | 1.000 |
| p04 | normal | 0.684 | | p11 | no-breakout | 1.000 |
| p05 | normal | 0.637 | | p12 | no-breakout | 1.000 |
| p06 | normal | 0.531 | | **mean** | | **0.703** |

**12/12 practice snapshots pass. Deterministic** (two runs byte-identical on
all 13 cases) and fast (slowest case 0.13 s of the 2 s cap).

## Run it

```sh
python3 main.py   # reads /input/<id>.in, writes /output/<id>.out
```

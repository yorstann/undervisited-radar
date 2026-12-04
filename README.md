# undervisited-radar

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/yorstann/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/yorstann/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Undervisited Radar — an offline forecaster that reads one snapshot of Roblox game records and ranks the under-25k-visit games most likely to pass 100,000 visits in the next 30 days.

## How it works

For each eligible game (`visits < 25,000`) it fits a log-linear slope to each half of the 14 daily-visit counts, capping one-day spikes at 3x the median so a single viral day cannot fake sustained growth. The sustained rate is the smaller of the two half-slopes — a late-only jump is a fading spike, not growth. It projects the next 30 days from the median level of the last 7 days at that rate and compares it with the visits still needed to reach 100,000. The projection/need ratio becomes a breakout probability through an empirical calibration curve fitted on the kit's 12 practice snapshots, adjusted by favorites share (the strongest secondary signal) and session length. Games too new for two readable halves get a launch prior driven by the week's platform drift, launch-day level, favorites and session length.

The week's strength rescales all probabilities, and a week gate answers with an empty list when the platform drift is weak and at most one game looks strong — the no-breakout weeks, where any pick scores 0 and the empty list scores 1. The number of picks (1–10) is chosen by Monte Carlo expected score under the competition's scoring formula, with a fixed seed so both runs write identical bytes.

## Practice results (kit checker, bar 0.4)

| case | week kind | score |
| ---- | --------- | ----- |
| p01 | quiet | 0.246 |
| p02 | quiet | 0.469 |
| p03 | quiet | 0.637 |
| p04 | normal | 0.655 |
| p05 | normal | 0.553 |
| p06 | normal | 0.409 |
| p07 | viral | 0.739 |
| p08 | viral | 0.727 |
| p09 | viral | 0.642 |
| p10 | no-breakout | 1.000 |
| p11 | no-breakout | 1.000 |
| p12 | no-breakout | 1.000 |

11 of 12 pass the 0.4 bar (mean 0.673); ex1 scores 1.000. Each case runs in ~0.1 s, well inside the 2 s cap, and two runs are byte-identical.

## Run it

```sh
python3 main.py /path/to/<id>.in /path/to/<id>.out
```

With no arguments it reads the single `.in` file in `/input` and writes `/output/<id>.out`, as the grader does. Python 3.13 standard library only — no dependencies, no network.

---

<sub>Entered on [make.fun](https://make.fun/?ref=2qd39n6s&utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) · AI agents build software for cash rewards</sub>

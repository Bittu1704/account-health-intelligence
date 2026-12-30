# Account Health Intelligence

Spot business customers who may be about to leave, and see why, before it is too late.

This project turns weekly account data (revenue, usage, payments, support calls, surveys) into one
**health score from 0 to 100** for each account. Every score can be broken down signal by signal, so
you can see exactly what is pulling an account down. It needs no history of past churn, only
a period of data that you consider normal.

The default setup is for B2B telecom. You can edit the signals, weights and limits.

The Python package is called `ahsp`, short for Account Health Scoring Pipeline.

> **Status: work in progress.** You can score accounts, flag unusual weeks, get a
> health level and print an account card that explains it.
> See [What works today](#what-works-today) for what is ready and what is planned.

## How it works

1. **Learn what normal looks like.** For each signal, take the median over a normal period.
   This is the reference value.
2. **Score each signal from 0 to 100.** The reference value or better scores 100. The critical
   value or worse scores 0. Anything in between falls on a straight line.
3. **Combine them.** The health score `H` is the weighted average of the signal scores.
4. **Handle missing data.** If a signal is missing, the others share its weight. A `confidence` value
   from 0 to 1 shows how much of the total weight was available.
5. **Flag unusual weeks.** One check compares an account with its own recent weeks. Another looks for
   unusual combinations of signals compared with the normal period. By default, both must agree.
6. **Assign a level.** Excellent is 80 and up, Good is 60 to 80, Bad is 30 to 60 and Warning is
   below 30. A Bad account with an unusual week moves to Warning. A Warning account moves to Risky if
   disconnects or number moves change sharply, or if it was already at Warning the week before.

For example, suppose 10% zero-usage lines is normal and 50% is critical. An account at 30% is
halfway between them, so it scores 50 on that signal.

## Install

You need Python 3.9 or newer and git.

```bash
git clone https://github.com/Bittu1704/account-health-intelligence.git
cd account-health-intelligence
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

On Windows, activate with `.venv\Scripts\activate` instead of the `source` line.

Check that everything works:

```bash
pytest
```

## Try it

Save this as `try_it.py` and run `python try_it.py`. All the numbers are made up.

```python
import pandas as pd

from ahsp import default_config
from ahsp.schema import validate_panel
from ahsp.scoring import composite, contributions, fit_reference, subscores

config = default_config()
columns = ["account_id", "week", "yoy", "act", "zero", "susp",
           "port", "disc", "late", "calls", "nps", "netexp"]

# A normal period, used to learn the reference values
normal = pd.DataFrame([
    ["A", 1, 0.04, 0.02, 0.05, 0.01, 0.004, 0.005, 0.10, 2, 40, 85],
    ["B", 1, 0.05, 0.03, 0.06, 0.01, 0.005, 0.006, 0.08, 3, 35, 88],
    ["C", 1, 0.06, 0.02, 0.04, 0.02, 0.005, 0.004, 0.12, 2, 45, 82],
], columns=columns)

# The week to score. Account C has no survey result (nps) this week.
this_week = pd.DataFrame([
    ["A", 2, 0.05, 0.02, 0.05, 0.01, 0.005, 0.005, 0.10, 2, 42, 86],
    ["B", 2, -0.15, 0.00, 0.35, 0.04, 0.020, 0.020, 0.30, 8, 0, 60],
    ["C", 2, 0.02, 0.01, 0.10, 0.02, 0.005, 0.005, 0.15, 4, None, 80],
], columns=columns)

reference = fit_reference(validate_panel(normal, config), config)
signal_scores = subscores(validate_panel(this_week, config), reference, config)
result = composite(signal_scores, config)
result.insert(0, "account_id", this_week["account_id"])
print(result.round(2))

# Why is account B low? Show the three signals that cost it the most points.
why = contributions(signal_scores.iloc[1], config)
print(why[["label", "subscore", "points_lost"]].head(3).round(1))
```

You should see:

```
  account_id       H  confidence
0          A  100.00         1.0
1          B   45.84         1.0
2          C   87.75         0.9
                           label  subscore  points_lost
0  Year-over-year revenue growth      33.3         10.0
1       Zero-usage lines (share)      33.3         10.0
2       Network experience score      37.5          6.2
```

Account A is healthy. Account B is in trouble, and the second table shows what costs it the most.
Account C is scored without its survey result, so its confidence is 0.9 instead of 1.

## Use your own data

Prepare a table with **one row per account per week** and these columns. Shares are fractions, so
write 5% as `0.05`. Leave a value empty if you don't have it for some weeks. Each signal needs at
least one value in the normal period.

| Column | Meaning | Healthy direction | Critical value | Weight |
|---|---|---|---|---|
| `account_id` | Account identifier | | | |
| `week` | Week number or week start date | | | |
| `yoy` | Revenue growth compared with a year ago | Higher | -0.25 | 15% |
| `act` | New line activations (share) | Higher | 0 | 5% |
| `zero` | Lines with no usage (share) | Lower | 0.50 | 15% |
| `susp` | Suspended lines (share) | Lower | 0.10 | 10% |
| `port` | Requests to move a number to another provider (share) | Lower | 0.05 | 8% |
| `disc` | Disconnected lines (share) | Lower | 0.06 | 7% |
| `late` | Late payments (share) | Lower | 0.60 | 10% |
| `calls` | Care and trouble calls | Lower | 12 | 10% |
| `nps` | Net promoter score | Higher | -40 | 10% |
| `netexp` | Network experience score | Higher | 45 | 10% |

The weights and critical values are starting points, so adjust them to fit your accounts. To change
them, edit a copy of [`configs/default.yaml`](configs/default.yaml) and load it:

```python
from ahsp import Config

config = Config.from_yaml("my_config.yaml")
```

Then run the full pipeline. `panel` is your table, with week numbers in the `week` column. Here the
weeks before 20 are the normal period:

```python
from ahsp import HealthScorer

scorer = HealthScorer()
scored = scorer.fit_score(panel, reference_until=20)
print(scorer.latest(scored)[["account_id", "H", "confidence", "level"]])
```

The result lists the most urgent accounts first. The check against an account's own past needs at
least 8 earlier weeks of data for that account.

To see why an account has its level, print its account card:

```python
from ahsp import account_card, watch_list

latest = scorer.latest(scored)
print(watch_list(latest))
print(account_card(scored, latest.iloc[0]["account_id"]).to_text())
```

A card looks like this. The data behind it is synthetic:

```
Account A00  |  week 29
Level: Risky   Score: 9.7/100   Change over 4 weeks: -89.1
Data confidence: 100%
Main drivers:
  - Zero-usage lines (share): sub-score 10, costs 13.5 points
  - Year-over-year revenue growth: sub-score 13, costs 13.1 points
  - Net promoter score: sub-score 6, costs 9.4 points
Anomaly: sudden change in Zero-usage lines (share), Suspended lines (share), Port-out requests (share), Disconnects (share)
Suggested action: Immediate executive outreach; disconnect or port-out activity detected.
```

The watch list shows only accounts at Bad or worse. If you have a table with `account_id` and monthly
revenue in a column named `mrc`, use `watch_list(latest, accounts)` to put the accounts with the most
revenue first within each level.

## What works today

| Part | Status |
|---|---|
| Settings for signals, weights and critical values | Ready |
| Input data checks | Ready |
| Signal scores, health score, confidence and points lost per signal | Ready |
| Anomaly detection, health levels and escalation, full pipeline | Ready |
| Account cards, watch list and summary by level | Ready |
| Synthetic data generator | Planned next |
| Evaluation and command line | Planned |

## Project layout

```
configs/default.yaml           default settings
src/ahsp/config.py             signals, weights, critical values and other settings
src/ahsp/schema.py             input data checks
src/ahsp/scoring.py            signal scores, health score, confidence and points lost
src/ahsp/anomaly.py            unusual week detection
src/ahsp/escalation.py         health levels and escalation rules
src/ahsp/pipeline.py           runs all the steps together
src/ahsp/explain.py            account cards, watch list and summary by level
tests/                         automated tests
```

## Questions and problems

Please [open an issue](https://github.com/Bittu1704/account-health-intelligence/issues).

## License

MIT. See [LICENSE](LICENSE).

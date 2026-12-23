# BOB-I: the information-theory system (2026-12-21)

BOB-I asks every question in **bits**. It competes with BOB and BOB-B on the
**BOB vs B vs I** page, on identical games.

## What it is

| Step | Information-theory idea | Code |
|---|---|---|
| Which inputs | **Mutual information** with the result, minus what's already known (mRMR) | `info.mrmr_order` |
| How many | **Shortest description**: fewest top-ranked features within 0.0005 bits/game of the best on the last training season | `model_i.fit` |
| The model | **Maximum entropy**: logistic regression, the distribution that matches the chosen features' averages and assumes nothing else | `model_i.build_pipeline` |
| Locks | **Entropy**: H(p) ≤ 0.469 bits (≥ 90%) | `policy.tier` |
| Bets | **KL divergence** from the market's vig-free price ≥ a threshold tuned on earlier seasons | `policy.bets` |
| Grading | **Log loss in bits**, information gain over a coin flip and over the market | `info.scorecard` |

Same inputs as BOB (34 Barttorvik rating diffs + home court), same point-in-time
ratings, same walk-forward rule. The live model keeps 12 of the 35 columns:
barthag, adjt, home court, Qual Games, FUN, Opp Proj DE, adjoe, adjde, Proj.
Noncon SOS, Qual Barthag, ConSOSRemain and Pro Con W.

## Backtest, 2018–2026 (46,964 games, all walk-forward)

| | Accuracy | Brier | Bits/game | vs market (bits/game) |
|---|---|---|---|---|
| BOB | 72.3% | 0.1804 | 0.7697 | −0.0154 |
| BOB-B (on its 46,674 covered games) | 72.6% | 0.1799 | 0.7682 | −0.0138 |
| **BOB-I** | **72.7%** | **0.1783** | **0.7619** | −0.0092 |
| Market (37,540 games with a clean line) | 73.0% | 0.1770 | 0.7591 | 0 |

With all three on the page, every arena uses the 46,674 games all three
predicted; BOB-I has the best Brier score of the three in all nine seasons.

- BOB-I beats BOB on Brier and on bits in **all nine seasons**, by a little
  every time (smallest gap: 2023, 0.1846 vs 0.1849). A replay of BOB's walk-forward on the rebuilt point-in-time file matches
  its committed backtest (Brier 0.1803 vs 0.1804), so the difference is the model,
  not the data.
- When they pick different winners (2,727 games), BOB-I is right 1,444 times to
  BOB's 1,283.
- **Neither beats the market.** The betting market has the better Brier score in
  every season except 2018.
- **Bets:** +9.2% ROI on 2,146 bets overall, but nearly all of it came in
  2018–2021 (aggregator "consensus" lines; 2018 also used the default threshold
  because there were no earlier seasons to tune on). On 2022–2026 it's −6.3% on
  159 bets (BOB: −4.1% on 967); on 2024–2026, single-sportsbook lines, both are
  about −9%. **Treat the betting edge as unproven.** The page shows ROI by season
  and has a season filter for exactly this reason.

## Market lines (and the bug they come with)

`bob_i/lines_history.py` pulls CBBD moneylines month by month (CBBD caps a
response at 3,000 games). On games where CBBD and Barttorvik disagree about the
venue, CBBD sometimes hangs the prices on the wrong team (Syracuse +650 at home
to Drexel, 2025-11-15; they won by 30). Betting BOB's disagreements on those
games "returned" +43% to +56%, against +0.7% where the sources agree. So the
backtest only uses lines both sources agree on (home team and neutral flag), and
live lines more than 60 points from Barttorvik's own log5 are dropped. Neither
filter looks at any competitor's forecast.

## Live

`python -m bob_i.shadow` runs in `bob-daily.yml` right after `bob_daily.py`
(only once `data/bob_i/game_model_i.joblib` exists). It reads BOB's freshly
frozen games and the lines BOB froze with them, and writes
`data/season/predictions_i_<season>.csv`: P(home), entropy, market price, KL,
and the call (EDGE / LOCK / PASS). No API calls. First freeze wins; the KL
threshold comes from `data/bob_i/policy.json` (0.12 bits) and is re-tuned only
between seasons.

### Line value (CLV)

BOB's daily file also stores the opening spread and the closing line (see
`research/UPSET_SIGNALS.md`, section 3). `bob_i/line_value.py` turns spreads
into P(home) with a logistic curve fitted on 2025-26 results
(`data/bob_i/spread_curve.json`, rebuild with `python -m bob_i.line_value`) and
grades each system on whether the line moves toward its side: average CLV in
probability points, share of moves its way, and ATS at the reference spread.
The page's **Line value** tab shows it against the opening line (backtest and
live) or the 8 a.m. freeze line (live).

## Experiment: BOB-I + missing players (2026-12-23, not live)

`bob_i/avail.py` gives BOB-I the four missing-player columns that define BOB-B.
Each season's correction is fitted only on BOB-I's walk-forward forecasts from
earlier seasons: `logit(p) = a + b·logit(P_BOB_I) + c·availability`. A control
gets the same refit without the player columns, so a gain over it comes from the
players, not from recalibration.

36,179 games, 2020-2026:

| | Accuracy | Brier | Brier when a rotation player was out (10,983 games) |
|---|---|---|---|
| BOB-I | 72.09% | 0.18083 | 0.18596 |
| Control (refit, no players) | 72.08% | 0.18085 | 0.18586 |
| **BOB-I + missing players** | **72.26%** | **0.18046** | **0.18467** |
| BOB-B | 72.22% | 0.18178 | 0.18580 |

The Brier gain over BOB-I is +0.00037 (95% CI 0.00017 to 0.00059), and +0.00129
(0.00061 to 0.00191) when someone was out. Real, but small: about one extra
correct pick per 600 games. It was tied or better in all seven seasons.

Two limits. This is a correction on top of BOB-I's forecasts, not a refit with
the player columns in its feature pool (that needs `games_pit.csv`, rebuilt on a
machine Barttorvik doesn't block). And BOB-I's live picks don't use it: switching
mid-season would mix two models in one record.

Rerun: `python -m bob_i.avail` (about 30 seconds, no API calls).

## Rebuild

```
# data/games.csv first, if you don't have it. Careful: `python fetch_data.py
# 2015 2026` also REWRITES data/ratings.csv with only those seasons (dropping
# 2008-2014 and the live 2027 rows), so back it up and restore it afterwards.
python fetch_data.py --pit 2015 2026    # games_pit.csv, from the season bundles
python -m bob_i.lines_history 2018 2026 # ~54 CBBD calls
python -m bob_i.model_i backtest
python -m bob_i.model_i train
python -m bob_i.compare                 # the page's backtest file + policy.json
```

## Changes outside bob_i/

- **`fetch_data.py --pit` was broken.** Barttorvik no longer serves the per-day
  time-machine files (HTTP 410); it now ships one zip per season
  (`timemachine/bundles/<YEAR>_team_results_daily.zip`). The fetcher reads those
  now. Rebuilt for 2015–2026, it gives exactly the 62,638 games BOB was trained on.
- **`ratings.csv` note (not changed):** for 2008–2021 the `adjt` column holds a
  rank (1–353), not tempo, because of the mis-quoted "Fun Rk, adjt" header; from
  2022 it's real tempo. The bundles carry real tempo for every season, so the
  rebuilt point-in-time file does too. Worth fixing before BOB is retrained.
- `bob_b/model_b.py backtest` now also writes `data/bob_b/backtest_games.csv`
  (per-game P(home)) so BOB-B joins the comparison as soon as it has run.

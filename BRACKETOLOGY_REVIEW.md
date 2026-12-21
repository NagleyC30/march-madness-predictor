# Bracketology experiment: review, data sources, BOB v2 plan (2026-12-13)

Covers `Bracketology/Bracketology.xlsx`, the old project notes and `BOB_PLAN.md`.

## 1. What the experiment was

The workbook compares three ways of filling out the **2026** bracket, scored
10/20/40/80/160/320 per round (ESPN style):

| Sheet | Method |
|---|---|
| `Chalk` | Higher seed always wins |
| `CIS 335` | Hand-built upset algorithm (`Algorithm` sheet) |
| `AI 201` | Bracket filled out by an AI assistant |

(335 and 201 are class codes, nothing more.)

The **CIS algorithm** (from the `Algorithm` sheet):

1. **Immunity:** a team with a KenPom top-10 "strength rating" of 10 or more
   (out of 30, from being top 10 in KenPom overall, offense and defense) can't be
   upset.
2. **Key matchups:** any other game where the higher seed is under 95% to win.
3. **Upset score ("Chance"):** each team's record against teams in the
   *opponent's* quad. +1 for each low-seed win, +1 for each high-seed loss, +0.5
   for each high-seed win by 5 or less, +0.5 for each low-seed loss by 5 or less.
4. **How many upsets:** rank the games by Chance, then pick about the
   historical average number of upsets for that round (`Overall Upset Data`,
   1985–2025: 7.45 in R64, 2.88 in R32, 0.68 in S16, 0.35 in E8, with 8/9 and
   7/10 games counted).

Supporting sheets: NET quad definitions, the KenPom top 10s, the field of 64 with
NET and KenPom ranks, conference champions, and the actual 2023–2025 brackets.

## 2. Results, with BOB added

I pulled the actual 2026 results from CBBD (`/games?season=2026&tournament=NCAA`)
and scored BOB's frozen 2026 brackets (`data/bracket_prediction_2026.csv`,
`data/bracket_all_windows.csv`) the same way as the workbook.

| Bracket | R64 | R32 | S16 | E8 | F4 | Champ | **Total** | Through E8 |
|---|---|---|---|---|---|---|---|---|
| AI | 24 | 9 | 5 | 3 | 1 | 1 | **1340** | 860 |
| CIS algorithm | 24 | 11 | 5 | 2 | 1 | 1 | **1300** | 820 |
| BOB, `last_3` window | 26 | 11 | 6 | 3 | 1 | 0 | **1120** | 960 |
| BOB, `last_1` window | 26 | 11 | 5 | 2 | 1 | 0 | 1000 | 840 |
| BOB, `last_5` window | 25 | 11 | 5 | 2 | 1 | 0 | 990 | 830 |
| **BOB production (RF, `all_prior`)** | 25 | 10 | 5 | 2 | 1 | 0 | **970** | 810 |
| BOB, `last_10` window | 25 | 12 | 5 | 1 | 1 | 0 | 930 | 770 |
| Chalk | 25 | 11 | 5 | 2 | 0 | 0 | **830** | 830 |

What actually happened: Michigan (1) beat UConn (2) 69–63 for the title. The
Final Four was Michigan, UConn, Arizona and Illinois. Duke lost to UConn 73–72 in
the Elite Eight.

**Takeaways**

- **Through the Elite Eight, all the methods are about even (770–960).** The
  ~400-point gap between CIS/AI and BOB comes down to one pick: CIS and AI took
  **Michigan** to win it all, while BOB took **Duke** (62% over Michigan in the
  title game). That's one coin-flip game in one tournament, so it doesn't show
  the algorithm is better yet.
- **The upset counts held up well.** 2026 had 8 R64 upsets (vs 7.45 expected) and
  4 in R32 (vs 2.88), but **3 in the Sweet 16 vs 0.68 expected**. Choosing a fixed
  number of upsets per round is a decent rule. BOB never does this: it picks
  every game on its own, so it almost never picks an upset.
- **CIS uses information BOB doesn't have:** record against good teams by
  quad, close-game results, and an "elite on both ends" flag. BOB only sees
  season-average ratings. That's exactly the "new signal" lever the July notes
  pointed to.
- **BOB beat chalk by 140 points.** The 3-season window did best (1120) in
  2026, but over all years the windows are within ~2% of each other.
- **BOB's 2026 bracket had a bug** (found in Phase 0): its Final Four paired the
  wrong regions (Arizona vs Duke instead of Arizona vs Michigan). The scores
  above are for the bracket BOB actually froze.
- **Corrected 2026 bracket** (`corrected_bracket.py 2026` →
  `data/bracket_prediction_2026_corrected.csv`, kept separate from the frozen
  one). Same model setup (all prior seasons, Random Forest), trained only on
  2008–2025, with 2026's results blanked so the play-ins are predicted. It
  pairs the real semifinals (Michigan vs Arizona) and picks different play-in
  winners (SMU, UMBC), but still takes Duke as champion and scores the **same
  970**. The bug made the bracket impossible as drawn but didn't cost it points.

**Workbook cleanup to do**

- The `2026 Bracket` sheet is a copy of `2025 Bracket` (Auburn, Duke, Florida
  and Houston as the 1 seeds), not the 2026 field.
- The `Algorithm`, `NET`, `KenpomT-10`, `Field of 64` and `Conference Champions`
  sheets still hold **2025** inputs. The `KenpomT-10` header says "2025 Bracket
  Challenge (Selection Sunday: 3/17/2024)". Save the 2026 inputs CIS actually
  used, or the result can't be reproduced.
- Point totals are typed in by hand (column L). They agree with the CBBD results
  above, but they could be filled in automatically.
- The 2026 rows in `KenPom Barttorvik.csv` still have `ROUND = 0`, so the 2026
  tournament isn't in the training or backtest data yet.

## 3. Data we can use

### Already connected: CollegeBasketballData (CBBD) API

Tested from this session. Everything below returned real data:

| Endpoint | What it gives | Use |
|---|---|---|
| `/games` (`tournament=NCAA`) | Every tournament game with seeds, scores, round notes and Elo before/after | Fill in the 2026 `ROUND` results; drive bracket scoring automatically |
| `/lines` (by date range) | **Tournament lines 2013–2026**: spread, total and moneyline (Draft Kings, ESPN BET, consensus). **Opening lines from 2025 on** | **Closes the old item 12 (2022–2026 odds gap).** (On 2013–21 these agree with the old SBR spreads to a median 0.5 pts, so the SBR spreads weren't the "noisy proxy" the notes assumed.) Also enables a totals model and closing-line value (CLV) checks |
| `/stats/player/season` | Per-player minutes, usage, ORtg/DRtg, PORPAG | Star dependence, depth, "how much of the team is one player" |
| `/games/players` | Box score for each player in each game | Who actually played: injury and absence proxy, minutes continuity |
| `/lineups/team` | Lineup net ratings | Strength of the top lineup vs the bench |
| `/recruiting/players`, `/draft/picks` | Recruit stars and ratings; NBA draft picks | Talent and future-pro count (tournament ceiling) |
| `/rankings` | AP and Coaches polls by week | Public perception vs ratings (the "overrated by the public" angle) |
| `/ratings/adjusted`, `/ratings/srs` | CBBD's own efficiency ratings and SRS | A second, independent rating system to ensemble with Barttorvik |
| `/stats/team/season` | Season team stats | Cross-check of the Barttorvik features |

Note: `/lines?season=` ignores `seasonType` and stops at 3000 rows, so query by
date range (mid-March to early April).

### Outside sources worth adding

- **Kaggle "March Machine Learning Mania" (2026 edition):** compact and detailed
  results back to 2003 plus the **Massey Ordinals** file (dozens of ranking
  systems by day). It reportedly includes **NET**, but check the file's system
  list. With NET by day we can rebuild **quad records the way the NCAA does**
  for every past season, which the CIS algorithm needs before it can be
  backtested.
- **Warren Nolan team sheets:** NET and RPI team sheets by season, with quad
  records split by location. Good for checking our rebuilt quads. Note that the
  quad cutoffs change by season (Q1 home was 1–30 in 2020, 1–25 in 2026).
- **hoopR / sportsdataverse:** ESPN play-by-play through 2026. Useful for
  late-game and close-game performance and lineup strength if the box scores
  aren't detailed enough.
- **Barttorvik player stats and team sheets:** same source as our ratings
  (download on the PC, since GitHub's runners get blocked).

## 4. Plan: BOB v2, by phase

The bake-off settled that **the algorithm isn't the bottleneck; the inputs are**
(every model landed at 66–72%). So BOB v2 adds the signals the bracketology
experiment used, and judges them with walk-forward, point-in-time backtests.
Everything is aimed at freezing brackets before the 2027 first round
(Selection Sunday is mid-March 2027).

### Phase 0 — Fix the foundation (done, 2026-12-13; details in section 5)
- Fix the Final Four pairing bug, and fill in the 2026 results from CBBD.
- Real tournament lines 2013–2026 from CBBD; backtests extended to 2022–2026.
- Re-run every analysis script that runs without Barttorvik game logs.
- **Still needs your PC:** `margin_model.py`, `backtest.py`, `backtest_pit.py`
  (they read Barttorvik game logs, which are blocked from the cloud).

### Phase 1 — The CIS algorithm as data (December–January)
Build point-in-time team features from `games.csv` (and later the Massey NET
ranks):
- Record vs Q1 / Q2 / Q3+ opponents, using Barttorvik rank in place of NET until
  NET history is loaded, with the season's location-adjusted cutoffs.
- **Cross-quad matchup stats:** the high seed's losses against the low seed's
  quad level and the low seed's wins against the high seed's quad level (CIS
  steps 3–4 as numbers).
- Close-game (≤5 pts) record. Close-game luck mostly doesn't carry over, so let
  the backtest decide.
- Top-10 offense + defense + overall flag (the immunity rule) and a
  conference-tournament champion flag.

**Upset quotas: done** (section 7). They now come from rating gaps, not seed history.

Then test **(a)** the CIS rule exactly as written, back-scored on 2008–2026, and
**(b)** the same signals as model features. Compare on Brier score, bracket
points (ESPN scoring) and betting results against real lines.

### Phase 2 — Roster and player features (January–February)
- Share of minutes and of PORPAG from the top player (single-star risk).
- Returning minutes, recruit talent, NBA draft prospects.
- **Availability:** minutes in a team's last few box scores vs its season
  average, to flag missing key players. This is the best free stand-in for
  injury reports.

### Phase 3 — Bracket strategy (February)
- Simulate the bracket thousands of times on BOB's probabilities instead of
  picking the favorite in every game.
- Choose picks for pool value: a target number of upsets per round (the CIS
  rule) and a champion who is likely but not over-picked.
- Add ESPN-style scoring (a pick counts when that team wins the round) next to
  the current cascade scorer, which almost never credits the final.

### Phase 4 — March 2027 (the first 76-team tournament)
- **Selection Sunday:** add the 76 field rows to `KenPom Barttorvik.csv`, with
  each Opening Round pair under the seed and region of the slot its winner
  fills. Number the regions so 1st plays 2nd and 3rd plays 4th in the Final
  Four. `predict_all_windows.py` runs `check_field()` first and stops if the
  field doesn't fit.
- Run `predict_all_windows.py` (and `precompute.py`): they predict the 12
  Opening Round games first (`bracket_all_windows_play_in.csv`), then the
  64-team bracket.
- **Freeze before the round of 64** (decided 2026-12-13): after the Opening
  Round ends on March 17 and before the first R64 tip on March 18, run
  `python freeze_bracket.py`. It pulls the 12 Opening Round results from CBBD and
  refuses to run if any of them isn't final or if any later game has started.
  It writes `data/bracket_frozen_2027.csv` and
  `data/bracket_frozen_play_in_2027.csv` with a UTC timestamp and refuses to
  overwrite an existing freeze. **Commit and push both files right away**: the
  commit time is the proof the freeze came first. The Opening Round picks are
  scored separately, from the preview forecast made before those games.
  Freeze **four brackets**: Chalk, CIS, AI and BOB v2.
- The app's **Predict → March bracket** tab shows the Opening Round and the
  bracket (the preview before the freeze, then the frozen one) with results.
- After the final: `fetch_tourney_results.py --fill 2027` (handles 75 games).

## 6. The 76-team tournament (2027)

**What changes** (NCAA, announced May 7, 2026): the field goes from 68 to **76
teams** (32 automatic, 44 at-large). A **12-game Opening Round** on March 16–17
replaces the 4-game First Four. It's played by the 12 lowest-seeded automatic
qualifiers (they fill the four 16 lines and two of the 15s) and the 12
lowest-seeded at-large teams (mostly the 10–12 lines), with no crossover between
the two groups. The round of 64 onward is unchanged.

**What I changed in the model (2026-12-13)**
- **Play-in games are now predicted.** Before, an unplayed play-in slot just took
  whichever team was listed first in the data file. That touched 4 slots a year;
  in 2027 it would touch 12 of the 64. `mm_model.resolve_play_in()` predicts each
  unplayed play-in (`pair_win_prob`, symmetric in the two teams) and uses the
  real winner once it's played, so past brackets are unchanged.
- `check_field()` validates a field (4 regions × seeds 1–16, at most two teams per
  slot, 64 + play-in teams) before any forecast.
- `fetch_tourney_results.py` finds play-ins as "the first (games − 63) games"
  instead of "same seed", so a 15-vs-16 automatic-qualifier game also works.
- `test_expanded_field.py` runs a synthetic 76-team field through simulation and
  results.

**What doesn't need to change**
- BOB's model features are ratings, not seeds (SEED isn't a feature), so a
  weaker 11 or 12 line shows up through the ratings automatically.
- **No fatigue or momentum adjustment for play-in winners.** Since 2013, First
  Four winners lost their next game by 14.5 points on average and were 14.5-point
  underdogs: they covered 24 of 49. The market prices them correctly.
- The daily job already predicts every scheduled CBBD game, so the 12 Opening
  Round games get frozen and scored like any other.

**What it means for the bracket strategy (Phases 1 and 3)**
- **Seed-based history goes stale.** The CIS upset quotas (e.g. 7.45 first-round
  upsets) come from 1985–2025 seed lines. In 2027 the 10–12 lines hold eight more
  bubble at-large teams, and every 16 and two 15s will have already played.
  Re-derive the quotas from rating gaps (model probabilities), not seed numbers.
- The Opening Round is 12 new games to pick and bet. The First Four history is
  small (about 60 games since 2011, 50 with lines), so treat early results as
  noise.

**What to measure:** BOB v2 vs v1 on the 2008–2026 walk-forward (Brier score,
bracket points) and closing-line value on real lines. Accuracy alone won't
show a difference, and Phase 0 showed that slices picked after looking at the
data don't survive new years, so every new idea gets one pre-registered test.

## 5. Phase 0 results (2026-12-13)

**1. Final Four bug (fixed).** `mm_model` paired the regions 1st-vs-3rd and
2nd-vs-4th in the Final Four. Checked against CBBD, the real pairing is
1st-vs-2nd and 3rd-vs-4th **in every year 2008–2026**. So every rebuilt Final
Four and title game in training, the backtests, bracket scoring and BOB's 2026
bracket was made up or dropped (some years only rebuilt 61 of 63 games). Fixed
in `final_four_pairs()`. Region names now come from CBBD too (most years had two
swapped). `test_bracket_integrity.py` now checks that every rebuilt game is a
real game, every year.

**2. 2026 results are in.** `fetch_tourney_results.py` pulls tournament games
from CBBD and works out `ROUND` itself. Its values match all the hand-entered
2008–2025 values exactly, and it filled 2026. Seasons are now included
automatically once played (no more hard-coded "skip 2026").
`precompute.py` no longer re-forecasts a played year, so BOB's frozen 2026
bracket stays as the record.

**3. Real lines 2013–2026.** `fetch_cbb_lines.py --tourney` →
`data/lines_cbbd_tourney.csv` (864 games). Backtests use CBBD's sportsbook lines
from 2013 and the SBR archive for 2008–2012, where CBBD has none (switched from
"SBR through 2021" on your call). On the 2013–21 overlap the two sources agree (median
0.5-pt spread difference, same 0.52–0.53 correlation with margins), so the SBR
spreads were **not** the noisy proxy the notes assumed. Eight CBBD games where the
spread and moneyline disagree on the favorite are flagged and skipped.

**4. Re-run results (all 17 tournaments, 1,071 games instead of 988)**

| | Before | After |
|---|---|---|
| Walk-forward accuracy (all windows) | 69–71% | 68–71% (`last_10` now ranks first, narrowly) |
| Best-calibrated model | Random Forest, Brier 0.192 | Random Forest, Brier 0.191 |
| Bracket points, Random Forest vs chalk | 8740 vs 8170 (title column 0 for all) | **9900 vs 9370**, title picks now get credit |
| Flat moneyline @ −200 (all_prior) | about −2% to −7% | −3.7% (2009–2026) |

**5. The +EV "edge" did not survive new data.** 2022–2026 are tournaments the
July analysis never saw:

| Value strategy, flat | 2009–2021 | 2022–2026 |
|---|---|---|
| All +EV bets | +2.3% | **−14.2%** |
| First round only | +10.0% | **−14.4%** |
| Backed seed 9+ | +15.5% | **−19.1%** |

The pockets were found by slicing the same data they were measured on, and they
reverse out of sample. Lesson for Phase 1: decide each test before running it.

**Still to run on your PC** (they need Barttorvik game logs, which are blocked
from the cloud): `python margin_model.py` (now on CBBD sportsbook lines from 2013, the
proper re-test of its "+17% ATS"), `python backtest.py`, `python backtest_pit.py`.

Sources: [Kaggle MMLM 2026 guide](https://qrytics.github.io/cmuMarchMadness-ML/kaggle-submit.html),
[Massey ordinals overview](https://ncaa-predictions.pages.dev/data),
[Warren Nolan NET team sheets](https://www.warrennolan.com/basketball/2020/net-nitty-team2),
[hoopR docs](https://www.rdocumentation.org/packages/hoopR/versions/3.1.0),
[NCAA: how the 2027 expanded tournament will work](https://www.ncaa.com/news/basketball-men/article/2026-05-07/how-2027-expanded-ncaa-tournament-and-march-madness-brackets-will-work),
[Yahoo Sports: how the 76-team tournament will work](https://sports.yahoo.com/mens-college-basketball/article/march-madness-heres-how-the-new-76-team-ncaa-tournament-will-work-195212025.html),
[Yardbarker: expansion to 76 teams](https://www.yardbarker.com/college_basketball/articles/ncaa_mens_basketball_tournament_expands_to_76_teams_for_2027/s1_17668_44510335)

## 7. Phase 1: upset quotas recalculated (2026-12-13)

`upset_quotas.py` replaces the fixed CIS quotas with a quota computed from each
year's field. An upset is the worse seed winning, as in the CIS sheet (8/9 and
7/10 games count).

**How it works**
1. P(better seed wins) = logistic(rating gap), fit only on earlier
   tournaments. Barttorvik's BADJ EM edged KenPom's KADJ EM (walk-forward log
   loss 0.540 vs 0.545).
2. The year's 64-team bracket (after the play-ins) is simulated 20,000 times.
   The average number of upsets per round is the quota. The 10th–90th
   percentile range shows how much a year can swing.

**What our 2008–2026 data shows:** 8.9 upsets a year in the round of 64, 4.1
in the round of 32, 2.7 in the Sweet 16 and 1.7 in the Elite Eight. The CIS
numbers are 7.45 / 2.88 / 0.68 / 0.35. The round-of-64 gap is plausible as
history, but **0.68 and 0.35 are far below what we count** (2026 alone had 3
and 1). The CIS sheet probably counts later-round upsets differently, for
example only by seed-line gaps or only certain matchups. Worth checking
`Overall Upset Data` before using those two numbers again.

**Backtest, 2011–2026** (mean absolute error in upsets per round; lower is
better):

| Round | Actual avg | Rating quota avg | MAE rating quota | MAE CIS fixed | MAE seed avg (2008 on, walk-forward) | Actual inside 10–90% band |
|---|---|---|---|---|---|---|
| R64 | 8.9 | 7.9 | 2.01 | 2.12 | 2.00 | 87% |
| R32 | 4.2 | 4.8 | 1.17 | 1.69 | 1.26 | 93% |
| S16 | 2.8 | 2.6 | 1.31 | 2.30 | 1.43 | 73% |
| E8 | 1.8 | 1.4 | 1.01 | 1.54 | 1.09 | 87% |

- The rating quota **beats the fixed CIS numbers in every round**. It ties
  a plain seed average from our own data in the round of 64 and is slightly
  better in later rounds.
- Most of the year-to-year swing is luck. The rating quota correlates only
  0.2–0.4 with the real count, so a quota is a central guess, not a forecast
  of the exact number.
- **Check against betting lines (round of 64, 2013–2026):** the market expected
  106 upsets, the rating model 100, and there were 114. The rating model tracks
  the market year by year (correlation 0.94) but is a little too confident in
  favorites. Field ratings are end-of-season numbers that may include the
  tournament, but the market comparison shows that doesn't make the model look
  better than it is.

**2026 example:** quotas 6.1 / 4.6 / 2.5 / 1.3 vs the real 8 / 4 / 3 / 1.

**Why use it for 2027:** with 76 teams, every 16 seed, two 15s and most 10–12s
come through the Opening Round, so the seed lines change meaning and a seed
average goes stale. The rating quota reads the actual teams.

After the Opening Round (before the freeze), run:

    python upset_quotas.py --year 2027

It writes `data/upset_quotas_2027.csv`. Pass `--play-in-winners` if the field
file doesn't mark the Opening Round losers yet. The backtest outputs are in
`data/upset_quotas_{backtest,summary,market}.csv`.

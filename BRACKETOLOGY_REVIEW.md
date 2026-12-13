# Bracketology experiment: review, data sources, next model (2026-12-13)

Covers `Bracketology/Bracketology.xlsx`, the old project notes and `BOB_PLAN.md`.

## 1. What the experiment was

The workbook compares three ways of filling out the **2026** bracket, scored
10/20/40/80/160/320 per round (ESPN style):

| Sheet | Method |
|---|---|
| `Chalk` | Higher seed always wins |
| `CIS 335` | Hand-built upset algorithm (`Algorithm` sheet) |
| `AI 201` | Bracket filled out by an AI assistant |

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
- **BOB beat chalk by 140 points.** The 3-season window did best (1120),
  matching how the window study came out.

**Workbook cleanup to do**

- The `2026 Bracket` sheet is a copy of `2025 Bracket` (Auburn, Duke, Florida
  and Houston as the 1 seeds), not the 2026 field.
- The `Algorithm`, `NET`, `KenpomT-10`, `Field of 64` and `Conference Champions`
  sheets still hold **2025** inputs. The `KenpomT-10` header says "2025 Bracket
  Challenge (Selection Sunday: 3/17/2024)". Save the 2026 inputs CIS actually
  used, or the result can't be reproduced.
- What do "335" and "201" in the sheet names mean? (Pool rank? Percentile?)
  Write it down in the workbook.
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
| `/lines` (by date range) | **Tournament lines 2013–2026**: spread, total and moneyline (Draft Kings, ESPN BET, consensus). **Opening lines from 2025 on** | **Closes the old item 12 (2022–2026 odds gap)** and replaces the noisy SBR spreads (0.53 correlation with results). Also enables a totals model and closing-line value (CLV) checks |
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

## 4. Suggested updated model

The bake-off settled that **the algorithm isn't the bottleneck; the inputs are**
(every model landed at 66–72%). So the next model should add the signals the
bracketology experiment used, and judge them with BOB's walk-forward,
point-in-time backtest.

**Step 0 — Housekeeping (small)**
- Fill in the 2026 results (`ROUND`) from CBBD and add 2026 to the backtests and
  `bracket_pool.py`.
- Write `fetch_cbb_lines.py` output for tournaments 2013–2026, then re-run
  `backtest_odds.py` and `margin_model.py` on real book lines. This is the clean
  test the margin model's "+17% ATS" has been waiting for.

**Step 1 — Turn the CIS algorithm into features (the core of this)**

Build these for every team, point-in-time, from `games.csv` (and later the
Massey NET ranks):
- Record vs Q1 / Q2 / Q3+ opponents. Use Barttorvik rank as a stand-in for NET
  until the real NET history is loaded, with location-adjusted cutoffs.
- **Cross-quad stats for a matchup:** the high seed's losses against the low
  seed's quad level, the low seed's wins against the high seed's quad level
  (CIS steps 3–4 as numbers).
- Close-game (≤5 pts) record and margin. Watch out: close-game luck mostly
  doesn't carry over, so check it in the backtest instead of assuming it helps.
- Top-10 offense + defense + overall flag (the "immunity" rule).
- Conference-tournament champion flag.

Then test **(a)** the CIS rule exactly as written, back-scored on 2013–2026
brackets, and **(b)** the same signals as features in `game_model.py`. Compare
on Brier score, bracket-pool points, and ATS against real lines.

**Step 2 — Roster and player features (new information)**
- Share of minutes and of PORPAG from the top player (single-star risk).
- Returning-minutes / continuity, recruit talent, NBA draft prospects.
- **Availability:** compare the minutes in a team's last few box scores with
  its season average to flag missing key players. This is the closest free
  stand-in for injury reports and is likely the biggest edge over season
  ratings.

**Step 3 — Build the bracket with upset quotas**
- Simulate the bracket (Monte Carlo on BOB probabilities) instead of picking
  the favorite in every game, then choose picks for pool expected value: a
  target number of upsets per round (the CIS rule) and a champion who is likely
  but not over-picked.
- Score with the ESPN rule used in the workbook (picked team wins that round),
  alongside the current cascade scorer, which never gives credit in the final.

**Step 4 — Combine the methods and track them in 2027**
- Average BOB with the CIS score (and optionally the AI bracket), weighted by
  backtest results.
- For March 2027, freeze **four brackets** before the first round: Chalk, CIS,
  AI and BOB-v2. Score them automatically from CBBD finals. That gives a second
  real data point to go with 2026.

**What to measure:** whether BOB-v2 beats BOB-v1 on the 2013–2026 walk-forward
(Brier score and bracket points), and whether it shows **positive closing-line
value** on real CBBD lines. Accuracy alone won't show the difference.

Sources: [Kaggle MMLM 2026 guide](https://qrytics.github.io/cmuMarchMadness-ML/kaggle-submit.html),
[Massey ordinals overview](https://ncaa-predictions.pages.dev/data),
[Warren Nolan NET team sheets](https://www.warrennolan.com/basketball/2020/net-nitty-team2),
[hoopR docs](https://www.rdocumentation.org/packages/hoopR/versions/3.1.0)

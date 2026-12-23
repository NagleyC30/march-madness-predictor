# BOB-B: BOB + player availability (live in shadow since 2026-12-21)

## Does BOB use injury data today?

**No.** BOB's only inputs are Barttorvik team-season rating differences plus a
home-court flag (`game_model.py`). Nothing at the player level reaches the model.
The Me vs The BOBs page even says so: *"Anything newer (an injury, last night's
game) is yours to bring."* The project notes have flagged injuries as an untested
signal since the bake-off showed the ceiling comes from the information, not the
algorithm.

## Where injury data could come from

| Source | History to backtest on? | Verdict |
|---|---|---|
| **CBBD `/games/players`** (box scores, already connected) | Yes, 2015 onward (checked 2015, 2019 and 2023) | **Use it.** Infer availability from who did and didn't play. |
| CBBD `/injuries` | | Doesn't exist (404). |
| Official NCAA availability reports | No (no mandated history) | Can't backtest. |
| Paid feeds (injury APIs, news services) | Some, at a price | Revisit only if the free signal proves out. |
| Hand-entered news | No | Live-only override, flagged and scored separately. |

The deciding rule is BOB's own: **if it can't be backtested point-in-time, it
can't go into the model.** Box-score inference can be backtested, so that's the
core. Hand-entered news is a live-only override on top.

## How BOB-B works

```
CBBD /games/players  (1 call per day, every D1 box score)
  └─ bob_b/box_scores.py   → data/bob_b/box/box_<season>.csv.gz
       └─ bob_b/availability.py
            A rotation player (≥3 GP, ≥10 mpg) who missed his team's last
            game(s) is "absent". Per team, going into each game:
              MISS_MIN    share of team minutes that's missing
              MISS_PROD   share of team production (gameScore) that's missing
              FRESH_PROD  same, absences of ≤2 games only (ratings haven't adjusted)
              N_MISS      how many rotation players are missing
            Absences longer than 8 games are dropped (the ratings have absorbed them).
            Only uses games BEFORE the one being predicted.
  └─ bob_b/model_b.py
       BOB's exact features + home−away availability diffs, same algorithm,
       monotone: missing players can only hurt a side.
       `backtest`: BOB vs BOB-B walk-forward, on identical games
       `train`:    data/bob_b/game_model_b.joblib
  └─ bob_b/shadow.py
       Live, after bob_daily.py: BOB-B's P(home) for the games BOB froze, into
       data/season/predictions_b_<season>.csv. BOB's record is untouched.
       Optional news overrides: data/bob_b/injury_overrides.csv
       (date, team [CBBD name], name, athlete_id, status out|available, source, note)
```

## Ship rule

BOB-B replaces BOB **only if**, walk-forward on the same games, it has a lower
Brier score **and** no lower accuracy (`model_b.verdict`). The subset where
availability really differs (|MISS_PROD diff| ≥ 0.10) is reported separately,
since that's where any edge has to come from. If BOB-B doesn't clear the bar,
BOB stays and we've learned the market/ratings already price it.

## Known blind spots

- A player out **for the first time today** is invisible until he misses a game.
- A player **returning today** still looks absent for one more game.
- Rest, suspensions and blowout DNPs look like injuries.
- The overrides file fixes the first two for live picks, but never feeds the
  backtest.

## Sanity check (2026-12-21)

Box scores for 2026-11-25 → 12-20 (26,899 player-game rows): 14% of team-games
carry at least one flagged absence. The flagged names going into each team's next
game are real rotation players (e.g. Louisville: Seth Trimble, 3 games). Whether
each is truly injured wasn't verified.

## Backtest (2026-12-21, full history)

All box scores 2015-2026 + 2027 to date are committed (gzipped, 2,000 CBBD
calls in all). Walk-forward 2018-2026 on 46,682 games with box coverage:

| | Accuracy | Brier | Log loss |
|---|---|---|---|
| BOB | 72.44% | 0.1803 | 0.5333 |
| **BOB-B** | **72.61%** | **0.1800** | **0.5325** |
| BOB, games with \|MISS_PROD diff\| >= 0.10 (13,697) | 71.55% | 0.1856 | |
| BOB-B, same games | 71.80% | 0.1844 | |

**SHIP by the rule above** (lower Brier, no lost accuracy). Brier is better in
8 of 9 seasons (2025 the exception). Where they pick different winners (2,108
games), BOB-B is right 1,113 times to BOB's 995. On the BOB vs B vs I page it is the only system with
positive bet ROI in both eras (2018-2021 +4.2%, 2022-2026 +2.2% on 979 bets);
small, so treat it as a lead, not an edge.

Model: data/bob_b/game_model_b.joblib (62,190 games). The shadow step in
bob-daily.yml now runs every morning (+1 CBBD call/day).

## To do (in order)

1. [x] **Pull history** (on your PC, needs `.cbbd_key`):
       `python -m bob_b.box_scores 2015 2026` (~1,800 CBBD calls, so check the
       quota on your CBBD tier first; it stops cleanly on a 429 and resumes where it
       left off).
2. [x] **This season:** `python -m bob_b.box_scores 2027` and commit
       `data/bob_b/box/box_2027.csv.gz`.
3. [x] **Backtest:** `python -m bob_b.model_b backtest` (needs `data/games_pit.csv`).
       It also writes `data/bob_b/backtest_games.csv`; commit it, then run
       `python -m bob_i.compare` and BOB-B joins the BOB vs B vs I page.
       Read the verdict line. If HOLD, try the knobs at the top of
       `availability.py` once, then stop (don't tune to the test).
4. [x] **Train:** `python -m bob_b.model_b train` and commit the `.joblib`.
5. [x] **Shadow live:** `python -m bob_b.shadow` runs after `bob_daily.py` in
       `bob-daily.yml` once `data/bob_b/game_model_b.joblib` is committed (+1 CBBD call/day).
6. [x] **Site:** the BOB vs B vs I page joins `predictions_b_<season>.csv` on
       `game_id` automatically (the shadow step is already in bob-daily.yml,
       guarded on the model file existing).
7. [ ] **Decide** after a few hundred live games and the backtest: promote BOB-B
       or keep BOB.

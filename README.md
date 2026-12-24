# 🏀 B.O.B. — Betting on Basketball

**B.O.B.** predicts NCAA men's basketball games, regular season and tournament,
from Barttorvik team-efficiency ratings, and measures itself honestly. Two kinds
of evidence back every number:

- **Backtest:** walk-forward, point-in-time. Each season is predicted by a
  model trained only on earlier seasons, using each team's ratings *as of the
  morning of the game*. 2018–2026: **72.3%** over 46,964 games (Brier 0.181),
  vs 63.4% for "pick the home team".
- **Live season:** a daily GitHub Action freezes a prediction for every D1 game
  before tip-off and scores it the next morning. The 2026–27 record builds
  up on the home page, side by side with BOB-B and BOB-I (live since Dec 21) and
  the baselines (home team, better-rated team, betting favorite).

And once a week you get to play against all three: **Me vs The BOBs**.

See **[BOB_PLAN.md](BOB_PLAN.md)** for the direction, the design decisions and
the setup checklist, **[BOB_B.md](BOB_B.md)** for BOB-B (BOB + player
availability inferred from box scores) and
**[BOB_I.md](BOB_I.md)** for BOB-I (the information-theory system: mutual
information, maximum entropy, entropy and KL selection).

## ✨ The site (8 pages)

| Page | What it does |
|---|---|
| **This Season** | BOB, BOB-B and BOB-I side by side on the live season: records, today's picks, who's missing, upset alerts, week-by-week accuracy, recent results, a team lookup (this season and the previous 3 / 5 / 10 seasons), a by-conference table and calibration. One control picks which games count: the ones all three picked, or every BOB game. |
| **Live Games** | Tonight's scores, updating every minute, with how each BOB's picks (and the family's, once signed in) are doing. Needs one secret: see "Live scores" below. |
| **Predict** | Any two teams, any season, home or neutral (tournament games are neutral), plus what-if: another court, or players out. |
| **Me vs The BOBs** | Each Sunday, 10 games for the week. Pick blind before tip-off, then the three systems' picks are revealed. Scored automatically, against each one, with streaks and badges. In March, a full 63-game bracket against theirs (until Selection Sunday, practice on last year's field). Invited family members sign in with Google and play too ([LEAGUE.md](LEAGUE.md)). |
| **Teams** | Who's hot, rating trends and a sortable table of every team's stats (CBBD data). |
| **Track Record** | The backtest, the model study (6 algorithms, 5 training windows: why one model), and how it works. |
| **Betting Lab** | Can the picks beat real closing lines? (Tournament study; secondary.) Also this season's records against the spread. |
| **BOB vs B vs I** | BOB, BOB-B and BOB-I on identical games: every game (accuracy, Brier, bits), locks, bets, head to head and calibration by entropy. Backtest 2018–2026 and the live season. |

## ⚙️ How the live data flows

```
Your PC (scheduled task, 7 a.m.)
  └─ scripts/refresh_ratings.ps1 → update_current_season.py
       └─ pushes data/ratings.csv + data/ratings_as_of.json
          (Barttorvik blocks GitHub's servers, so the ratings come from here)

GitHub Action (bob-daily.yml: started by that push, or a backup timer; see STARTUP.md)
  └─ bob_daily.py
       ├─ ratings from data/ratings.csv → refuses to freeze if > 3 days old
       ├─ CBBD API /games, /lines      → schedule, finals, betting lines
       ├─ settle yesterday, freeze today  → data/season/predictions_2027.csv
       └─ Sundays: pick next week's 10 games → data/slates/
  └─ bob_i/shadow.py (once its model exists) → data/season/predictions_i_2027.csv
  └─ bob_b/shadow.py (once its model exists) → data/season/predictions_b_2027.csv
  └─ slate_bobs.py → BOB-B's and BOB-I's slate picks → data/slates/bobs/
  └─ site_data.py → logos, TV, polls, team stats, contest cards → data/live/, data/slates/cards/
                  → pregame-feature archive for next summer → data/pregame/
  └─ bracket_contest.py (mid-March to mid-April) → data/brackets/
  └─ commits data/ → Streamlit Cloud redeploys
```

The site never calls an API; it reads the committed files. Your contest picks
are the only thing written at runtime (Postgres, below).

## 🗂️ Project layout

| File | Purpose |
|------|---------|
| `app.py` | Streamlit router (7 pages). |
| `bob_pages/` | One module per page (+ the study tabs and shared loaders). |
| `bob_daily.py` | The daily job: ratings → settle → freeze → weekly slate. |
| `cbbd.py` | CollegeBasketballData.com client + CBBD→Barttorvik team-name matcher. |
| `site_data.py` / `site_stats.py` | The site's extras: daily data files, and upset alerts, status line, badges. Never touch a pick. |
| `season_stats.py` | Scores the three systems' live predictions vs baselines (pure pandas). |
| `team_stats.py` | Each system's record by team and by conference, live season + point-in-time backtest (pure pandas). |
| `game_model.py` | **The** BOB model: gradient boosting on rating differences + home court. |
| `bob_i/` | BOB-I (information theory) + the three-way comparison behind the BOB vs B vs I page. See BOB_I.md. |
| `bob_b/` | BOB-B (player availability). See BOB_B.md. |
| `slate.py` / `slate_bobs.py` / `slate_contest.py` / `contest.py` | Slate selection, BOB-B's and BOB-I's slate picks, contest rules, pick storage. |
| `live.py` | Joins tonight's frozen picks to CBBD's live scoreboard. For watching only; nothing is saved. |
| `league.py` | The invite-only family league: who a visitor is, and the standings (straight up and confidence points). |
| `recap.py` | Draws the league's weekly recap picture. |
| `bracket_contest.py` | The March bracket battle: field, the BOBs' brackets (frozen once), results and scoring in `data/brackets/`. |
| `fetch_data.py`, `backtest_pit.py` | Historical games + the point-in-time backtest. `backtest_pit.py` also writes `data/game_backtest_pit_games.csv` (every scored game), which feeds the past-season team and conference records. Run it on your PC (`python fetch_data.py --pit 2015 2026`, then `python backtest_pit.py`) and commit that file. |
| `mm_model.py`, `model_bakeoff.py`, `backtest_odds.py`, `betting_strategies.py`, … | The finished tournament/betting studies behind the Track Record and Betting Lab pages. |
| `update_current_season.py` | Pulls this season's Barttorvik ratings into `data/ratings.csv` and date-stamps them. |
| `scripts/refresh_ratings.ps1`, `scripts/install_ratings_task.ps1` | The PC side: daily ratings refresh as a Windows scheduled task. |
| `weekly_slate.py` | Old Barttorvik-scraping slate builder; only its ratings/stat helpers are still used. |

## 🚀 Run locally

```bash
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py

# the daily job, by hand (needs a CBBD key: echo <key> > .cbbd_key)
python bob_daily.py --dry-run
```

Tests: `python -m pytest -q`,
`python test_slate_contest.py`, `python test_app.py`.

## ☁️ Deploy to Streamlit Community Cloud

Main file `app.py`, Python 3.12 or 3.13 (3.14 wheels crash on boot). The app
reads the committed `data/` files, so no keys are needed in the cloud except the
optional database URL below.

## 🗄️ Durable pick storage (Postgres)

The **Me vs The BOBs** contest writes to a local CSV by default, which a cloud host
wipes on restart. To make picks permanent, point the app at any Postgres
database. [Neon](https://neon.tech)'s free tier is the recommended host: its
database sleeps when idle and wakes on the next connection, so it never needs
restoring by hand. (Supabase's free tier also works, but pauses after a week
without use.)

1. Create a project at [neon.tech](https://neon.tech) and copy its connection
   string (Dashboard → **Connect**). It looks like
   `postgresql://<user>:<password>@ep-....neon.tech/neondb?sslmode=require`.
2. Give the app the URL:
   - **Streamlit Cloud:** app **Settings → Secrets**, add
     ```toml
     [database]
     db_url = "postgresql://<user>:<password>@ep-....neon.tech/neondb?sslmode=require"
     ```
   - **Locally:** put the same block in `.streamlit/secrets.toml` (git-ignored), or
     `export DATABASE_URL=...`.
3. Reload the app. The first run creates the `contest_picks` table and its guard
   trigger automatically.

The older `[supabase] db_url` secret and `SUPABASE_DB_URL` env var still work;
`[database]` / `DATABASE_URL` win if both are set.

**Moving existing picks** (e.g. Supabase → Neon): restore the old project if it's
paused, then copy both tables with ids and lock/settle timestamps unchanged. The
script only reads the source, and refuses to write into a target that already
has picks:

```bash
FROM_DB="postgresql://...old..." TO_DB="postgresql://...neon..." python scripts/copy_contest_db.py
```

Then swap the secret to the new URL.

The database enforces the contest's integrity: lock timestamps are set by Postgres,
locked fields (teams, both picks, lines) can't be edited, a pending game can be
settled exactly once, and settled games are read-only. Run `python
test_contest_store.py` for the CSV path; set `TEST_DB` to a scratch Postgres URL to
test the database path too (it drops the `contest_picks` table).

## 🔴 Live scores

**Live Games** needs a CollegeBasketballData key on Tier 1 or higher (the $5 plan is Tier 2). In
Streamlit Cloud, open the app's **Settings → Secrets** and add this at the bottom:

```toml
[cbbd]
api_key = "your CBBD key"
```

Everyone watching shares one request a minute, and only while games are on. When tested
(December 2026) those requests didn't count against the monthly limit. If they ever do,
the page pauses itself at 3,000 calls left so the daily job keeps working. Without the
key, the page still lists tonight's games and picks.

## 🔬 The tournament-model study (historical)

Before BOB settled on one game model, the project built a tournament-only model
(`mm_model.py`). Its results live on the Track Record and Betting Lab pages.

1. **Reconstruct history** — every tournament game in the dataset is rebuilt into
   a matchup (higher seed vs. lower seed) with the actual winner.
2. **Feature differences** — each game becomes the *difference* between the two
   teams across 96 metrics (adjusted offense/defense, tempo, shooting,
   rebounding, experience, strength of schedule, …).
3. **Walk-forward training** — a `GridSearchCV` over `RandomForestClassifier` and
   `BaggingClassifier` selects the best model using only prior seasons.
4. **Bracket simulation** — the model advances winners round by round and reports
   each pick's confidence as an implied American moneyline.

## 💸 Real-odds betting backtest

Did the model's picks actually make money at real sportsbook prices? To find
out honestly:

```bash
python fetch_odds.py        # data/odds.csv — real closing moneylines
python backtest_odds.py     # data/betting_simulation_real.csv — P&L
```

- **Odds source** — the free [Sportsbook Reviews Online](https://www.sportsbookreviewsonline.com)
  NCAA basketball archive, one row per game with the closing moneyline. It
  covers tournaments **2008–2019 and 2021** (2020 had no tournament; later
  seasons aren't published there). Team names are reconciled to Barttorvik's
  with a normalizer + verified alias map (**100%** of tournament teams matched).
- **Method** — walk-forward with no leakage (same training as `precompute.py`):
  for every game a tournament actually played, the model picks a winner and a
  confidence; at each threshold (−200/−250/−300/−350) it stakes $100 on picks it
  is at least that confident about, **settled at the real closing line and the
  real result**. Games with no matchable line are excluded and reported.
- **Result** — every training-window × threshold combination loses money
  (roughly −2% to −7% ROI). The model's "confident" picks are heavy favorites
  (the average −200 bet is priced near −2800): they pay pennies when they win
  and cost a full unit when they don't, and the model has no edge over the
  closing line. This is the Kelly intuition made concrete — on a huge favorite
  there is essentially nothing worth betting.
- **Flip to spreads?** (`betting_simulation_spreadflip.csv`) — the natural next
  idea is to *take the points* on those heavy favorites: when a pick's real
  moneyline is shorter than the threshold, bet the real closing spread instead
  (at its real price when `odds.csv` carries one, otherwise standard −110). It
  doesn't help — it's **worse** at 19 of 20 window × threshold
  combinations (−5% to −11% ROI). The closing spread is efficient, so a
  near-certain moneyline win becomes a ~coin-flip cover (1165–1170 against the
  spread at −200) and you pay the −110 vig on every one. The market has already
  priced the favorite fairly on both markets.
- **Value / +EV betting** (`betting_strategies.py` over `bet_games.csv`) — the
  real edge test: bet only where the model's probability beats the price (on
  either side), varying the staking. Flat +EV turns a *profit* on the longer
  training windows (up to +12% ROI, concentrated in underdogs and higher-edge
  spots) — the opposite of the chalk result — **but it doesn't hold up**: it's
  negative on the short windows, only ~half the individual tournaments win, the
  model is measurably overconfident on favorites, and fractional-Kelly staking
  (which trusts the edge sizes) loses on every window and craters the bankroll.
  Read as a *lead to validate with a better-calibrated model*, not a proven edge.

## ⚠️ Disclaimer

This is an educational project. The betting figures — both the real-odds
backtest and the implied-odds calibration view — are historical analysis and
are **not** a betting recommendation.

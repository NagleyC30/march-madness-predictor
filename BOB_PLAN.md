# BOB — the plan (set 2026-11-28)

This replaces the "phases / reordered plan / next session" sprawl in
`March Madness Project Notes.md`, which stays as the history of how we got here.

## What BOB is

**BOB (Betting on Basketball) is a game-prediction tool first.** It predicts
NCAA men's basketball games, regular season and tournament, and proves how good
it is with data-mining methodology:

1. **Backtest:** walk-forward (train only on the past) with point-in-time
   ratings (each game sees only the ratings that existed that morning). 2018–26:
   72.3% on 46,964 games.
2. **Live season:** every D1 game in 2026–27 is predicted the morning of and
   frozen before tip-off, then scored automatically. Shown next to baselines.
3. **Me vs The BOBs:** a weekly 10-game blind contest, me against all three systems.

Betting is a secondary lens ("can the picks beat the closing line?"), not the
headline.

## Decisions (and why)

| Question | Decision | Why |
|---|---|---|
| Data source | **CBBD API** for schedule, finals and lines; **Barttorvik `team_results.csv`** for ratings | The old slate scraped Barttorvik's HTML schedule pages and broke. CBBD is a real JSON API (free key). Barttorvik's ratings CSV is a published file, not a page scrape, and the model was trained on its columns, so no retraining. |
| How many models | **One production model** (`game_model.py`, point-in-time gradient boosting) + baselines | The bake-off (6 algorithms) and window study (5 windows) all landed at 66–72%. The ceiling is the information in the ratings, not the algorithm. The study is "done" and shown on Track Record. |
| Baselines | Home team · better-rated team · betting favorite | A model only matters if it beats the obvious picks. The betting favorite is the toughest. |
| Site | **5 pages** (was 13) | This Season · Predict · Me vs BOB · Track Record · Betting Lab. Custom Metric and Data Explorer were cut (still in git history). |
| Me vs BOB slate | **Weekly, 10 games**, competitiveness + quality + salience mix (`slate.py`) | One sitting a week; a mix of coin flips and good matchups beats 5 pure toss-ups for a real test. |
| Results | **Automatic** from CBBD finals | No more typing in winners. |
| Honesty rules | First freeze wins (never rewritten); predictions only for games not yet tipped; postponed games voided for everyone; BOB's picks for open slate games hidden on the home page | Git history (one commit a day) is the audit trail. |

## Setup checklist (one time)

- [ ] **Get a CBBD key**: https://collegebasketballdata.com/key (free).
- [ ] **Add it as a repo secret**: GitHub → Settings → Secrets and variables →
      Actions → New repository secret → name `CBBD_API_KEY`.
- [ ] **Merge to `main`** (scheduled workflows only run from the default branch).
- [ ] **First run by hand**: Actions → *BOB daily* → Run workflow with
      *Dry run* ticked. Check the log:
  - `/games` returned games and the predictions count looks like a full day
    (~50–150 D1 games on a weekday in December).
  - The **unmatched CBBD names** line: non-D1 opponents belong there. Any **D1**
    team listed needs a row in `data/team_aliases.csv` (`cbbd,torvik`).
  - If CBBD's JSON field names differ from the SDK docs, `python cbbd.py --probe`
    (locally, with `.cbbd_key`) prints the real shape.
- [ ] **Install the ratings refresh on your PC** (Barttorvik blocks GitHub's
      servers, so your PC pulls the ratings each morning and pushes them):
      `powershell -ExecutionPolicy Bypass -File scripts\install_ratings_task.ps1`,
      then test it with `Start-ScheduledTask -TaskName "BOB Ratings Refresh"` and
      check `logs\ratings_refresh.log`.
- [ ] Run it again without dry run, and with *Also build next week's slate* ticked
      to get a Me-vs-BOB slate before Sunday.
- [ ] (Optional) Postgres URL (Neon) in Streamlit secrets so Me-vs-BOB picks survive
      redeploys (README → Durable pick storage).

## Known risks

- **Barttorvik blocks GitHub's runners** (confirmed 2026-11-28: HTTP 403). So
  the ratings come from your PC: the "BOB Ratings Refresh" scheduled task runs
  `update_current_season.py` at 7 a.m. and pushes `data/ratings.csv` plus
  `data/ratings_as_of.json` (the date stamp). **Guard:** if the ratings the job
  sees are more than 3 days old (or undated), it freezes nothing, builds no
  slate, and the run fails (red X in Actions), while finished games are still
  settled and committed. A frozen prediction is permanent, so it's better to
  skip a day than to lock in stale picks. `--allow-stale` (or the workflow's
  *allow_stale* box) overrides it. CBBD's `/ratings/adjusted` is not a drop-in
  replacement: 3 numbers instead of 34, and no day-by-day history to train
  point-in-time on.
- **CBBD free-tier quota** isn't documented. The job makes ~2 calls a day (~4 on
  Sundays), roughly 70/month.
- The CBBD field names come from its SDK docs, not a live response (the API was
  unreachable from the build environment). `cbbd.py` accepts camelCase and
  snake_case, but confirm on the first run.

## Roadmap (in order)

> **2026-12-13:** the tournament side has its own phased plan, BOB v2, in
> [BRACKETOLOGY_REVIEW.md](BRACKETOLOGY_REVIEW.md) (section 4). Phase 0 is done:
> a Final Four pairing bug was fixed, 2026 results were filled in from CBBD, and
> tournament backtests now run on real lines through 2026.

1. **Go live** (the checklist above). Let the record build for a few weeks.
2. **Live betting view:** lines are already frozen with every prediction. Once
   a few hundred games settle, add "BOB vs the closing line" for 2026–27 to the
   Betting Lab (this is the clean-lines validation the margin model was waiting
   for).
3. **March:** the 2027 field is **76 teams** (12-game Opening Round, March
   16–17). When it's set, run the bracket with BOB (neutral-site games), which
   predicts the Opening Round first. After the Opening Round, freeze it with
   `python freeze_bracket.py` before the first round-of-64 tip (March 18) and
   push the frozen files at once. The Predict page's March bracket tab shows it. See
   BRACKETOLOGY_REVIEW.md section 6. Every tournament game is already
   tracked by the daily job.
4. **Season review (April):** live accuracy vs the 72.3% backtest. Did BOB hold
   up out of sample? That's the project's real conclusion.
5. Maybe later: margin/totals model on CBBD lines; new features the market might
   underweight (rest, travel), tested the same honest way.

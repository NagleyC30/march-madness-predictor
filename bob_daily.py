# bob_daily.py — BOB's daily job: freeze today's predictions, score yesterday's.
#
# This is what makes the live-season numbers honest. Every morning (GitHub
# Actions, ~8 a.m. ET):
#
#   1. RATINGS  Pull Barttorvik's current team_results.csv: the ratings as they
#               stand this morning (point-in-time, exactly what the model was
#               trained on). Barttorvik blocks GitHub's runners, so in practice
#               the job uses data/ratings.csv, which your PC refreshes each
#               morning (scripts/refresh_ratings.ps1), dated by
#               data/ratings_as_of.json. GUARD: if the ratings are more than
#               MAX_RATINGS_AGE_DAYS old (or undated), nothing is frozen and the
#               run exits non-zero; finished games are still settled.
#   2. SETTLE   Ask CBBD for recent games. Every pending prediction whose game
#               is final gets its score and winner. Postponed/cancelled games
#               are voided.
#   3. FREEZE   Ask CBBD for today's games and predict every D1-vs-D1 game that
#               hasn't tipped yet. A frozen prediction is NEVER rewritten: the
#               first freeze wins, so BOB can't learn from a result before it's
#               scored. Git history (one commit a day) is the audit trail.
#   4. SLATE    On Sundays, pick next week's 10-game Me-vs-BOB slate (slate.py's
#               competitiveness + quality + salience composite) and freeze BOB's
#               picks for it.
#
# Every prediction row also carries two baselines, so the record is always
# shown in context: HOME (pick the home team) and RATED (pick the team with the
# better Barttorvik BARTHAG), plus MARKET (the betting favorite) when CBBD has a
# line.
#
# Output (committed by the workflow):
#   data/season/predictions_<season>.csv   one row per game
#   data/season/unmatched_teams.csv        CBBD names not mapped to Barttorvik
#   data/slates/<season>_<monday>.csv      the weekly slate (+ stats/ snapshot)
#
# Usage:
#   python bob_daily.py                     # settle + freeze today (+ slate on Sun)
#   python bob_daily.py --date 2026-12-05   # pretend today is this date
#   python bob_daily.py --slate             # also build next week's slate today
#   python bob_daily.py --dry-run           # fetch + print, write nothing
#
# Needs CBBD_API_KEY (env var / GitHub secret) and network access to
# api.collegebasketballdata.com and barttorvik.com.

import argparse
import os
from datetime import date, datetime, time, timedelta, timezone

import numpy as np
import pandas as pd

import cbbd
import game_model as gm
import slate as sl
import update_current_season as ucs

SEASON_DIR = os.path.join(gm.DATA_DIR, "season")
SLATE_DIR = os.path.join(gm.DATA_DIR, "slates")
UNMATCHED_FILE = os.path.join(SEASON_DIR, "unmatched_teams.csv")
SETTLE_LOOKBACK_DAYS = 10        # how far back to look for late finals
# Before this time (ET), a run that only has an older day's ratings waits for the
# PC's morning refresh instead of freezing, unless a game tips within HOLD_TIP_HOURS.
HOLD_UNTIL_ET = time(10, 30)
HOLD_TIP_HOURS = 2
VOID_AFTER_DAYS = 3              # a game still unplayed this long after its date is void
# Ratings older than this are too stale to predict from: the job still settles
# finished games but freezes nothing (and the run fails, so it's noticed). A
# frozen prediction is permanent, so a bad freeze can't be fixed later.
MAX_RATINGS_AGE_DAYS = 3

PRED_COLUMNS = [
    "game_id", "season", "date", "tip_et", "start_utc", "home", "away", "neutral",
    "game_type", "tournament",
    "p_home", "bob_pick", "bob_prob", "home_rank", "away_rank", "rated_pick",
    "spread_home", "total", "ml_home", "ml_away", "market_pick",
    "frozen_utc", "ratings_as_of",
    "status", "home_points", "away_points", "winner", "settled_utc",
    # line movement: spread_home/ml_* above are the line at freeze time (~8 a.m.
    # ET); these are the book's opening spread and the closing line (recorded
    # when the game settles). Market data only, never a model input.
    "spread_open", "spread_close", "ml_home_close", "ml_away_close",
]
CLOSE_COLUMNS = {"spread_close": "spread_home", "ml_home_close": "ml_home",
                 "ml_away_close": "ml_away"}


TEXT_COLUMNS = ["game_id", "date", "tip_et", "start_utc", "home", "away", "game_type",
                "tournament", "bob_pick", "rated_pick", "market_pick", "frozen_utc",
                "ratings_as_of", "status", "winner", "settled_utc"]


def season_for(d):
    """2026-27 is season 2027 (Barttorvik/CBBD convention)."""
    return d.year + 1 if d.month >= 7 else d.year


def pred_path(season):
    return os.path.join(SEASON_DIR, f"predictions_{season}.csv")


def load_predictions(season, path=None):
    p = path or pred_path(season)
    if not os.path.exists(p):
        return pd.DataFrame(columns=PRED_COLUMNS)
    df = pd.read_csv(p, keep_default_na=False, na_values=[""])
    for c in PRED_COLUMNS:
        if c not in df.columns:
            df[c] = None
    df["neutral"] = df["neutral"].astype(str).str.lower().isin(["true", "1"])
    # An all-empty text column (e.g. `winner` before anything settles) reads as
    # float64, and pandas then refuses to store a team name in it. Pin them.
    for c in TEXT_COLUMNS:
        df[c] = df[c].astype(object).where(df[c].notna(), None)
    return df[PRED_COLUMNS]


def save_predictions(df, season, path=None):
    p = path or pred_path(season)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    df.sort_values(["date", "start_utc", "game_id"])[PRED_COLUMNS].to_csv(p, index=False)


# ──────────────────────────────────────────────────────────────
# RATINGS
# ──────────────────────────────────────────────────────────────

def live_ratings(season, today):
    """(ratings, raw, ratings_as_of, live). Live Barttorvik first; else the
    rows in data/ratings.csv, dated by data/ratings_as_of.json (refreshed by
    update_current_season.py, e.g. from your PC). ratings_as_of is an ISO date,
    or "unknown" if the cached rows carry no stamp for this season."""
    import weekly_slate as ws        # team_tables: the team_results.csv parser
    try:
        ratings, raw = ws.team_tables(season)
        return ratings, raw, today.isoformat(), True
    except Exception as e:  # noqa: BLE001 — fall back, but loudly
        print(f"  [warning] live Barttorvik ratings failed ({e}); using cached "
              "data/ratings.csv rows", flush=True)
    cached = gm.load_ratings()
    cached = cached[cached["YEAR"] == season]
    if cached.empty:
        raise SystemExit(f"No ratings for {season}, live or cached.")
    stamp = ucs.read_stamp()
    as_of = stamp["as_of"] if stamp and int(stamp.get("season", 0)) == season else "unknown"
    return cached, cached.copy(), as_of, False


def ratings_age_days(as_of, today):
    """Days between the ratings date and today; None if the date is unknown."""
    try:
        return (today - date.fromisoformat(str(as_of))).days
    except ValueError:
        return None


def waiting_for_ratings(age, now):
    """True while it's still worth waiting for this morning's ratings: the ones
    on hand are from an earlier day and it isn't HOLD_UNTIL_ET yet. Runs can
    start at any hour (GitHub's timer is often hours late), and a pick frozen
    on old ratings can't be improved when the new ones land."""
    return bool(age) and age > 0 and now.astimezone(cbbd.ET).time() < HOLD_UNTIL_ET


def tips_soon(start_utc, now):
    return datetime.fromisoformat(start_utc) - now <= timedelta(hours=HOLD_TIP_HOURS)


def missed_games(store, games, today, now):
    """Today's D1 games that tipped without a frozen pick."""
    g = games[(games["date"] == today.isoformat()) & games["home"].notna()
              & games["away"].notna() & ~games["game_id"].isin(set(store["game_id"]))]
    return [f"{r['away']} @ {r['home']}" for r in g.to_dict("records")
            if datetime.fromisoformat(r["start_utc"]) <= now and not cbbd.is_void(r)]


def report_missed(missed):
    """Tell the log, and the workflow (its last step fails the run, so GitHub
    emails the owner)."""
    if missed:
        print(f"  MISSED: {len(missed)} games tipped before any run froze them: "
              + ", ".join(missed), flush=True)
    path = os.environ.get("GITHUB_OUTPUT")
    if path:
        with open(path, "a") as f:
            f.write(f"missed={len(missed)}\n")


def refresh_ratings_file(ratings, season, features):
    """Replace this season's rows in data/ratings.csv with today's numbers."""
    cur = gm.load_ratings()
    missing = [c for c in features if c not in ratings.columns]
    if missing:
        print(f"  [warning] live ratings missing {missing}; ratings.csv not refreshed")
        return
    cols = [c for c in cur.columns if c in ratings.columns]
    new = ratings.assign(YEAR=season)[cols]
    out = pd.concat([cur[cur["YEAR"] != season], new], ignore_index=True)
    out.sort_values(["YEAR", "TEAM"]).to_csv(gm.RATINGS_FILE, index=False)
    ucs.write_stamp(season, source="barttorvik (daily job)")


def rank_map(ratings):
    r = ratings.set_index("TEAM")["barthag"]
    return r.rank(ascending=False, method="min").astype(int).to_dict()


def predict_p_home(games, ratings, model, features):
    """P(home wins) per row of games (home/away/neutral). NaN if unrated."""
    r = ratings.set_index("TEAM")
    out = np.full(len(games), np.nan)
    ok = games["home"].isin(r.index) & games["away"].isin(r.index)
    if ok.any():
        g = games[ok]
        H = r.loc[g["home"], features].to_numpy(float)
        A = r.loc[g["away"], features].to_numpy(float)
        hc = np.where(g["neutral"].astype(bool).to_numpy(), 0.0, 1.0)[:, None]
        pos = list(model.classes_).index(1)
        out[ok.to_numpy()] = model.predict_proba(np.hstack([H - A, hc]))[:, pos]
    return out


# ──────────────────────────────────────────────────────────────
# PURE STEPS  (no network — tested in test_bob_daily.py)
# ──────────────────────────────────────────────────────────────

def game_type(row):
    t = str(row.get("tournament") or "")
    if t.upper() == "NCAA":
        return "ncaa"
    if str(row.get("season_type", "")) == "postseason" or t:
        return "postseason"
    return "conf" if row.get("conf_game") else "nonconf"


def market_pick(home, away, spread_home, ml_home, ml_away):
    """The betting favorite: by spread, else by moneyline. None on a pick'em."""
    if pd.notna(spread_home) and spread_home != 0:
        return home if spread_home < 0 else away
    if pd.notna(ml_home) and pd.notna(ml_away) and ml_home != ml_away:
        return home if ml_home < ml_away else away
    return None


def freeze(store, games, lines, ratings, model, features, now, ratings_as_of):
    """Append a frozen prediction for every mapped, not-yet-tipped game that
    isn't already in the store. Returns (store, n_new)."""
    have = set(store["game_id"])
    g = games[games["home"].notna() & games["away"].notna()
              & ~games["game_id"].isin(have)].copy()
    g = g[[datetime.fromisoformat(s) > now for s in g["start_utc"]]]
    g = g[[not cbbd.is_void(r) for r in g.to_dict("records")]]
    if g.empty:
        return store, 0
    g["p_home"] = predict_p_home(g, ratings, model, features)
    g = g[g["p_home"].notna()]
    if lines is not None and not lines.empty:
        g = g.merge(lines.drop(columns=["provider"]), on="game_id", how="left")
    for c in ("spread_home", "spread_open", "total", "ml_home", "ml_away"):
        if c not in g.columns:
            g[c] = np.nan
    ranks = rank_map(ratings)
    stamp = now.astimezone(timezone.utc).isoformat(timespec="seconds")
    rows = []
    for r in g.to_dict("records"):
        p = float(r["p_home"])
        hr, ar = ranks.get(r["home"]), ranks.get(r["away"])
        rows.append({
            "game_id": r["game_id"], "season": r["season"], "date": r["date"],
            "tip_et": r["tip_et"], "start_utc": r["start_utc"],
            "home": r["home"], "away": r["away"], "neutral": bool(r["neutral"]),
            "game_type": game_type(r), "tournament": r.get("tournament", ""),
            "p_home": round(p, 4),
            "bob_pick": r["home"] if p >= 0.5 else r["away"],
            "bob_prob": round(max(p, 1 - p), 4),
            "home_rank": hr, "away_rank": ar,
            "rated_pick": r["home"] if (hr or 999) <= (ar or 999) else r["away"],
            "spread_home": r["spread_home"], "total": r["total"],
            "ml_home": r["ml_home"], "ml_away": r["ml_away"],
            "market_pick": market_pick(r["home"], r["away"], r["spread_home"],
                                       r["ml_home"], r["ml_away"]),
            "frozen_utc": stamp, "ratings_as_of": ratings_as_of,
            "status": "pending", "home_points": None, "away_points": None,
            "winner": None, "settled_utc": None,
            "spread_open": r["spread_open"], "spread_close": None,
            "ml_home_close": None, "ml_away_close": None,
        })
    new = pd.DataFrame(rows, columns=PRED_COLUMNS)
    out = new if store.empty else pd.concat([store, new], ignore_index=True)
    return out, len(new)


def settle(store, games, lines, today, now):
    """Fill in finals for pending rows; void long-unplayed ones. Also backfill
    a missing market line (lines aren't model inputs, so no leakage). Returns
    (store, n_settled, n_void)."""
    if store.empty:
        return store, 0, 0
    s = store.copy()
    by_id = {r["game_id"]: r for r in games.to_dict("records")} if not games.empty else {}
    ln = lines.set_index("game_id") if lines is not None and not lines.empty else None
    stamp = now.astimezone(timezone.utc).isoformat(timespec="seconds")
    n_set = n_void = 0
    for i in s.index[s["status"] == "pending"]:
        gid = s.at[i, "game_id"]
        if ln is not None and gid in ln.index and pd.isna(s.at[i, "spread_home"]):
            for c in ("spread_home", "total", "ml_home", "ml_away"):
                s.at[i, c] = ln.at[gid, c]
            s.at[i, "market_pick"] = market_pick(s.at[i, "home"], s.at[i, "away"],
                                                 s.at[i, "spread_home"],
                                                 s.at[i, "ml_home"], s.at[i, "ml_away"])
        g = by_id.get(gid)
        if g is not None and cbbd.is_final(g):
            hp, ap = int(g["home_points"]), int(g["away_points"])
            s.at[i, "home_points"], s.at[i, "away_points"] = hp, ap
            s.at[i, "winner"] = s.at[i, "home"] if hp > ap else s.at[i, "away"]
            s.at[i, "status"], s.at[i, "settled_utc"] = "final", stamp
            n_set += 1
        elif (g is not None and cbbd.is_void(g)) or \
                date.fromisoformat(s.at[i, "date"]) < today - timedelta(days=VOID_AFTER_DAYS):
            s.at[i, "status"], s.at[i, "settled_utc"] = "void", stamp
            n_void += 1
    if ln is not None:
        # closing line: the book's last number for a finished game. Any final
        # row still missing it (within the fetched window) gets it.
        for i in s.index[(s["status"] == "final") & s["spread_close"].isna()]:
            gid = s.at[i, "game_id"]
            if gid in ln.index:
                for c, src in CLOSE_COLUMNS.items():
                    s.at[i, c] = ln.at[gid, src]
                if pd.isna(s.at[i, "spread_open"]) and "spread_open" in ln.columns:
                    s.at[i, "spread_open"] = ln.at[gid, "spread_open"]
    return s, n_set, n_void


def write_unmatched(names, today, path=UNMATCHED_FILE):
    """Keep a running list of CBBD names we couldn't map (most are non-D1
    opponents; any D1 team here needs an alias in data/team_aliases.csv)."""
    old = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(
        columns=["cbbd_name", "first_seen", "last_seen"])
    old = old.set_index("cbbd_name")
    for n in names:
        if n in old.index:
            old.at[n, "last_seen"] = today.isoformat()
        else:
            old.loc[n] = [today.isoformat(), today.isoformat()]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    old.reset_index().sort_values("cbbd_name").to_csv(path, index=False)


# ──────────────────────────────────────────────────────────────
# WEEKLY SLATE  (Me vs BOB)
# ──────────────────────────────────────────────────────────────

SLATE_COLUMNS = ["slate_id", "season", "week_start", "week_end", "game_id", "date",
                 "home", "away", "neutral", "game_type", "model_p_home", "model_pick",
                 "model_prob_pick", "entropy_bits", "home_barthag_rank",
                 "away_barthag_rank", "tip_et", "generated_utc",
                 "model_training_data", "ratings_as_of"]


def _implied_home(ml_home, ml_away):
    """Vig-free P(home) from two American moneylines, or NaN."""
    def imp(ml):
        return 100 / (ml + 100) if ml > 0 else -ml / (-ml + 100)
    if pd.isna(ml_home) or pd.isna(ml_away):
        return np.nan
    h, a = imp(ml_home), imp(ml_away)
    return h / (h + a)


def pick_slate(games, lines, ratings, model, features, size=sl.SLATE_SIZE):
    """Choose the week's games with slate.py's composite. Returns the chosen
    games (one row each) with P(home)."""
    g = games[games["home"].notna() & games["away"].notna()].copy()
    if lines is not None and not lines.empty:
        g = g.merge(lines, on="game_id", how="left")
    else:
        g["ml_home"] = g["ml_away"] = np.nan
    cand = pd.DataFrame({
        "team_a": g["away"].values, "team_b": g["home"].values,
        "location": np.where(g["neutral"].astype(bool), "N", "B"),
        "date": g["date"].values,
        # market_p_a = P(away/team_a) — feeds the model-vs-market salience bonus
        "market_p_a": [1 - _implied_home(h, a) for h, a in zip(g["ml_home"], g["ml_away"])],
        "game_id": g["game_id"].values,
    })
    scored = sl.score_games(cand, ratings, model, features)
    if scored.empty:
        return g.iloc[0:0]
    # score_games drops game_id; re-attach on (team_a, team_b, date)
    scored = scored.merge(cand[["team_a", "team_b", "date", "game_id"]],
                          on=["team_a", "team_b", "date"], how="left")
    chosen = sl.build_slate(scored, size=size)
    out = g[g["game_id"].isin(chosen["game_id"])].copy()
    out["p_home"] = predict_p_home(out, ratings, model, features)
    return out


def slate_rows(chosen, ratings, season, week_start, now, ratings_as_of, training):
    import weekly_slate as ws
    ranks = rank_map(ratings)
    slate_id = f"{season}_{week_start.isoformat()}"
    rows = []
    for r in chosen.sort_values(["date", "start_utc"]).to_dict("records"):
        p = float(r["p_home"])
        rows.append({
            "slate_id": slate_id, "season": season,
            "week_start": week_start.isoformat(),
            "week_end": (week_start + timedelta(days=6)).isoformat(),
            "game_id": r["game_id"], "date": r["date"],
            "home": r["home"], "away": r["away"], "neutral": bool(r["neutral"]),
            "game_type": game_type(r), "model_p_home": round(p, 4),
            "model_pick": r["home"] if p >= 0.5 else r["away"],
            "model_prob_pick": round(max(p, 1 - p), 4),
            "entropy_bits": round(float(ws.entropy_bits(p)), 4),
            "home_barthag_rank": ranks.get(r["home"]),
            "away_barthag_rank": ranks.get(r["away"]),
            "tip_et": r["tip_et"],
            "generated_utc": now.astimezone(timezone.utc).isoformat(timespec="seconds"),
            "model_training_data": training, "ratings_as_of": ratings_as_of,
        })
    return pd.DataFrame(rows, columns=SLATE_COLUMNS)


def build_weekly_slate(key, today, ratings, raw, matcher, model, meta,
                       ratings_as_of, now, dry_run=False):
    import weekly_slate as ws
    week_start = today + timedelta(days=(7 - today.weekday()) % 7 or 7)   # next Monday
    season = season_for(week_start)
    path = os.path.join(SLATE_DIR, f"{season}_{week_start.isoformat()}.csv")
    if os.path.exists(path):
        print(f"  slate {path} already frozen; leaving it", flush=True)
        return None
    week_end = week_start + timedelta(days=6)
    games = matcher.map_games(cbbd.fetch_games(week_start - timedelta(days=7),
                                               week_end, key))
    try:
        lines = cbbd.fetch_lines(week_start, week_end, key)
    except cbbd.CBBDError as e:
        print(f"  [warning] no lines for the slate ({e})")
        lines = None
    week = games[(games["date"] >= week_start.isoformat())
                 & (games["date"] <= week_end.isoformat())]
    chosen = pick_slate(week, lines, ratings, model, meta["features"])
    if chosen.empty:
        print("  no games passed the slate gate; nothing frozen", flush=True)
        return None
    rows = slate_rows(chosen, ratings, season, week_start, now, ratings_as_of,
                      meta.get("training_data", ""))
    print(f"  slate for week of {week_start}: {len(rows)} games")
    if dry_run:
        print(rows[["date", "tip_et", "away", "home"]].to_string(index=False))
        return rows
    os.makedirs(os.path.join(SLATE_DIR, "stats"), exist_ok=True)
    rows.to_csv(path, index=False)
    # card stats frozen with the slate; rest days from every game in the window
    sched = pd.DataFrame({
        "DATE": games["date"],
        "HOME": games["home"].fillna(games["home_cbbd"]),
        "AWAY": games["away"].fillna(games["away_cbbd"]),
    })
    stats = ws.team_stats(raw, rows, sched, as_of=today.isoformat(), window_ok=True)
    stats.to_csv(os.path.join(SLATE_DIR, "stats", os.path.basename(path)), index=False)
    print(f"  wrote {path}")
    return rows


# ──────────────────────────────────────────────────────────────
# DRIVER
# ──────────────────────────────────────────────────────────────

def run(today=None, slate=None, dry_run=False, allow_stale=False):
    """One daily pass. Returns (store, ok): ok is False when the ratings were
    too stale to freeze anything (finished games are still settled)."""
    now = datetime.now(timezone.utc)
    today = today or now.astimezone(cbbd.ET).date()
    backdated = today != now.astimezone(cbbd.ET).date()
    if backdated:
        # back-dated run: treat "now" as 6 a.m. ET that day
        now = datetime.combine(today, datetime.min.time(), tzinfo=cbbd.ET) \
            .replace(hour=6).astimezone(timezone.utc)
    season = season_for(today)
    key = cbbd.get_key()

    art = gm.load_model()
    if art is None:
        raise SystemExit("No data/game_model.joblib — run `python game_model.py` first.")
    model, meta = art["model"], art["meta"]
    features = meta["features"]

    print(f"BOB daily — {today} (season {season})", flush=True)
    ratings, raw, as_of, live = live_ratings(season, today)
    age = ratings_age_days(as_of, today)
    stale = age is None or age > MAX_RATINGS_AGE_DAYS
    print(f"  ratings: {len(ratings)} teams, as of {as_of}"
          + ("" if age is None else f" ({age} day{'s' if age != 1 else ''} old)")
          + ("" if live else " [cached]"), flush=True)
    if stale and allow_stale:
        print("  [warning] ratings are stale, freezing anyway (--allow-stale)", flush=True)
        stale = False
    matcher = cbbd.TeamMatcher(ratings["TEAM"], cbbd.load_alias_file())

    store = load_predictions(season)
    pending = store[store["status"] == "pending"]
    lo = today - timedelta(days=SETTLE_LOOKBACK_DAYS)
    if not pending.empty:
        lo = max(lo, date.fromisoformat(pending["date"].min()))
    else:
        lo = today - timedelta(days=1)
    games = matcher.map_games(cbbd.fetch_games(lo, today, key))
    try:
        lines = cbbd.fetch_lines(lo, today, key)
    except cbbd.CBBDError as e:
        print(f"  [warning] lines unavailable ({e}); market baseline skipped today")
        lines = None

    store, n_set, n_void = settle(store, games, lines, today, now)
    n_new = 0
    hold = not (stale or backdated or allow_stale) and waiting_for_ratings(age, now)
    todays = games[games["date"] == today.isoformat()]
    if hold:
        # a bool array, not a list: on a day with no games, df[[]] drops every column
        todays = todays[np.array([tips_soon(s, now) for s in todays["start_utc"]], dtype=bool)]
        print(f"  waiting for today's ratings: until {HOLD_UNTIL_ET:%H:%M} ET, only "
              f"games within {HOLD_TIP_HOURS} hours of tip-off are frozen", flush=True)
    if not stale:
        store, n_new = freeze(store, todays, lines, ratings, model, features, now, as_of)
    if not backdated:
        report_missed(missed_games(store, games, today, now))
    print(f"  settled {n_set}, voided {n_void}, froze {n_new} new predictions "
          f"({len(store)} this season)", flush=True)
    if matcher.unmatched:
        print(f"  {len(matcher.unmatched)} unmatched CBBD names (non-D1 or need an "
              f"alias): {', '.join(sorted(matcher.unmatched)[:12])}", flush=True)

    if slate is None:
        slate = today.weekday() == 6          # Sundays
    if not dry_run:
        save_predictions(store, season)
        write_unmatched(sorted(matcher.unmatched), today)
        if live:
            refresh_ratings_file(ratings, season, features)
    if stale:
        print(f"\nERROR: ratings are {'of unknown date' if age is None else f'{age} days old'}"
              f" (limit {MAX_RATINGS_AGE_DAYS}). Froze nothing"
              + (" and built no slate" if slate else "") + ". Refresh them with "
              "`python update_current_season.py` (scripts/refresh_ratings.ps1 on "
              "the PC) and push, then re-run. Settled games were still saved.",
              flush=True)
        return store, False
    if slate and not hold:
        build_weekly_slate(key, today, ratings, raw, matcher, model, meta, as_of,
                           now, dry_run=dry_run)
    return store, True


def main(argv=None):
    ap = argparse.ArgumentParser(description="BOB daily: settle, freeze, weekly slate")
    ap.add_argument("--date", type=date.fromisoformat, help="run as if today were this date")
    ap.add_argument("--slate", action="store_true", help="also build next week's slate")
    ap.add_argument("--no-slate", action="store_true", help="skip the slate even on Sunday")
    ap.add_argument("--dry-run", action="store_true", help="fetch and print, write nothing")
    ap.add_argument("--allow-stale", action="store_true",
                    help=f"freeze even if ratings are over {MAX_RATINGS_AGE_DAYS} days old")
    a = ap.parse_args(argv)
    _, ok = run(today=a.date, slate=True if a.slate else (False if a.no_slate else None),
                dry_run=a.dry_run, allow_stale=a.allow_stale)
    raise SystemExit(0 if ok else 2)


if __name__ == "__main__":
    main()

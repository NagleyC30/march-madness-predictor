# fetch_cbb_lines.py — Fetch REAL sportsbook lines from CollegeBasketballData.com
# (CBBD). Replaces the noisy SBR-parsed spreads (fetch_odds.py) with actual book
# numbers and extends coverage past 2021, with totals and (from 2025) opening
# lines too.
#
# Why: the margin model showed our archived SBR spreads correlate with actual
# margins at only ~0.53 (a real close is ~0.65), i.e. a noisy proxy.
#
# What CBBD has (checked 2026-12-13): NCAA tournament lines 2013-2026 with
# spread, total and moneyline (consensus / teamrankings / numberfire through
# 2022, then ESPN BET, Draft Kings, Bovada); opening spread and total from 2025.
# Nothing before 2013.
#
# Gotchas this file handles:
#   * /lines?season=YEAR silently stops at 3000 games (a season has ~6000), so
#     we always query by date range, a week at a time.
#   * Provider names are "Draft Kings" and "ESPN BET" (not "DraftKings"/"ESPN Bet").
#   * A provider can have a spread but no moneyline, so each field (spread,
#     moneyline, total) is taken from the most-preferred provider that has it.
#
# Auth: a free API key (Bearer token), from the CBBD_API_KEY env var or a
# gitignored `.cbbd_key` file (see cbbd.get_key). Runs locally; the CSV is
# committed so the app never needs the key.
#
# Output (one row per game, a SUPERSET of odds.csv's schema so it drops into
# backtest_odds.py):
#   YEAR, DATE, CBBD_ID, AWAY, HOME, NEUTRAL, ML_AWAY, ML_HOME,
#   SPREAD_AWAY, SPREAD_HOME, SPREAD_PRICE_AWAY, SPREAD_PRICE_HOME,
#   SPREAD_OPEN_HOME, TOTAL, TOTAL_OPEN, TOTAL_PRICE_OVER, TOTAL_PRICE_UNDER,
#   AWAY_SCORE, HOME_SCORE, SPREAD_PROVIDER, ML_PROVIDER, AWAY_KEY, HOME_KEY,
#   LINE_CONFLICT (spread and moneyline disagree on the favorite; skip these)
#   SPREAD_* are from each team's side (negative = favored). *_KEY use
#   fetch_odds.team_key, the join key backtest_odds.py uses.
#
#   --tourney  -> data/lines_cbbd_tourney.csv: NCAA tournament games only
#                 (joined by CBBD game id to data/tourney_games_cbbd.csv, so
#                 AWAY/HOME are already Barttorvik names). Small; committed.
#   (default)  -> data/lines_cbbd.csv: every game in the seasons asked for.
#
# Usage:
#   python fetch_cbb_lines.py --tourney 2013 2026   # tournament lines
#   python fetch_cbb_lines.py 2025 2026             # full seasons
#   python fetch_cbb_lines.py --probe 2026          # raw JSON of one game

import json
import os
import sys
import time
from datetime import date, timedelta

import pandas as pd

import cbbd
from fetch_odds import team_key            # the join key backtest_odds uses

DATA_DIR = "data"
OUT_PATH = os.path.join(DATA_DIR, "lines_cbbd.csv")
OUT_TOURNEY = os.path.join(DATA_DIR, "lines_cbbd_tourney.csv")
TOURNEY_GAMES = os.path.join(DATA_DIR, "tourney_games_cbbd.csv")
FIRST_LINES_SEASON = 2013                   # CBBD has no lines before this
CURRENT_SEASON = 2027
NO_TOURNEY = {2020}
CHUNK_DAYS = 7

# Most-preferred first: real books, then the aggregators CBBD has for old years.
PROVIDER_PREF = ["Draft Kings", "ESPN BET", "Bovada", "consensus",
                 "teamrankings", "numberfire"]


# ──────────────────────────────────────────────────────────────
# FETCH
# ──────────────────────────────────────────────────────────────

def fetch_range(start, end, key):
    """All /lines games with start <= date < end, a week per request so no
    request gets near CBBD's 3000-row cap."""
    out, d = [], start
    while d < end:
        e = min(d + timedelta(days=CHUNK_DAYS), end)
        chunk = cbbd.api_get("/lines", {
            "startDateRange": f"{d.isoformat()}T00:00:00Z",
            "endDateRange": f"{e.isoformat()}T00:00:00Z"}, key)
        if len(chunk) >= 3000:
            raise RuntimeError(f"/lines {d}..{e} hit the 3000-row cap; "
                               f"lower CHUNK_DAYS")
        out.extend(chunk)
        d = e
        time.sleep(0.3)                       # be polite to the free API
    seen, uniq = set(), []                    # chunks share no days, but be safe
    for g in out:
        if g["gameId"] not in seen:
            seen.add(g["gameId"])
            uniq.append(g)
    return uniq


def season_window(year):
    """A season's dates: Nov 1 of the year before to Apr 15."""
    return date(year - 1, 11, 1), date(year, 4, 15)


# ──────────────────────────────────────────────────────────────
# PARSE
# ──────────────────────────────────────────────────────────────

def _pref(lines, has):
    """The most-preferred provider's line that satisfies `has`, else None."""
    ok = [ln for ln in lines if has(ln)]
    if not ok:
        return None
    rank = {p: i for i, p in enumerate(PROVIDER_PREF)}
    return min(ok, key=lambda ln: rank.get(ln.get("provider"), len(rank)))


def _num(v, cast=float):
    return None if v is None else cast(v)


def to_row(game, away_name=None, home_name=None):
    """One CBBD /lines game -> an odds.csv-superset row, or None if it has no
    usable line. away_name/home_name override CBBD's names (tournament mode
    passes Barttorvik names)."""
    lines = game.get("lines") or []
    sp = _pref(lines, lambda ln: ln.get("spread") is not None)
    ml = _pref(lines, lambda ln: ln.get("homeMoneyline") is not None
               and ln.get("awayMoneyline") is not None)
    tot = sp if sp and sp.get("overUnder") is not None else \
        _pref(lines, lambda ln: ln.get("overUnder") is not None)
    if sp is None and ml is None and tot is None:
        return None
    home = home_name or game["homeTeam"]
    away = away_name or game["awayTeam"]
    sp_home = _num(sp and sp.get("spread"))   # CBBD spread is the home side's
    row = {
        "YEAR": int(game["season"]),
        "DATE": str(game.get("startDate", ""))[:10],
        "CBBD_ID": game["gameId"],
        "AWAY": away, "HOME": home,
        "NEUTRAL": game.get("neutralSite"),
        "ML_AWAY": _num(ml and ml.get("awayMoneyline"), int),
        "ML_HOME": _num(ml and ml.get("homeMoneyline"), int),
        "SPREAD_AWAY": None if sp_home is None else -sp_home,
        "SPREAD_HOME": sp_home,
        "SPREAD_PRICE_AWAY": None,            # CBBD doesn't publish spread juice
        "SPREAD_PRICE_HOME": None,
        "SPREAD_OPEN_HOME": _num(sp and sp.get("spreadOpen")),
        "TOTAL": _num(tot and tot.get("overUnder")),
        "TOTAL_OPEN": _num(tot and tot.get("overUnderOpen")),
        "TOTAL_PRICE_OVER": None,
        "TOTAL_PRICE_UNDER": None,
        "AWAY_SCORE": _num(game.get("awayScore"), int),
        "HOME_SCORE": _num(game.get("homeScore"), int),
        "SPREAD_PROVIDER": sp.get("provider") if sp else None,
        "ML_PROVIDER": ml.get("provider") if ml else None,
        "AWAY_KEY": team_key(away), "HOME_KEY": team_key(home),
    }
    row["LINE_CONFLICT"] = line_conflict(row)
    return row


def line_conflict(row):
    """True when the spread and the moneyline name different favorites (by more
    than a near-pick'em). A few CBBD games have one of the two flipped at the
    source (e.g. 2026 SMU -7.5 vs Miami OH with the moneylines swapped), and we
    can't tell which, so backtests skip them."""
    sp, ml = row["SPREAD_HOME"], row["ML_HOME"]
    if sp is None or ml is None:
        return False
    return bool((sp < -1.5 and ml > 0) or (sp > 1.5 and ml < 0))


# ──────────────────────────────────────────────────────────────
# BUILD
# ──────────────────────────────────────────────────────────────

def _summary(df, path):
    print(f"\nWrote {path}: {len(df):,} games")
    if len(df):
        by = df.groupby("YEAR").agg(games=("CBBD_ID", "size"),
                                    spread=("SPREAD_HOME", "count"),
                                    ml=("ML_HOME", "count"),
                                    total=("TOTAL", "count"),
                                    opening=("SPREAD_OPEN_HOME", "count"))
        print(by.to_string())


def build_seasons(years, key):
    rows = []
    for y in years:
        games = fetch_range(*season_window(y), key)
        n0 = len(rows)
        rows.extend(r for r in (to_row(g) for g in games) if r)
        print(f"[{y}] {len(games):,} games, {len(rows) - n0:,} with a line", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT_PATH, index=False)
    _summary(df, OUT_PATH)
    return df


def build_tourney(years, key):
    """Lines for NCAA tournament games, joined by CBBD game id to
    tourney_games_cbbd.csv (run fetch_tourney_results.py first)."""
    tg = pd.read_csv(TOURNEY_GAMES)
    rows = []
    for y in years:
        t = tg[tg["YEAR"] == y]
        if t.empty:
            print(f"[{y}] no games in {TOURNEY_GAMES}; run fetch_tourney_results.py {y}")
            continue
        start = date.fromisoformat(t["DATE"].min()) - timedelta(days=1)
        end = date.fromisoformat(t["DATE"].max()) + timedelta(days=2)
        by_id = {r.CBBD_ID: r for r in t.itertuples(index=False)}
        n0 = len(rows)
        for g in fetch_range(start, end, key):
            tr = by_id.get(g["gameId"])
            if tr is None:
                continue
            # CBBD home/away -> Barttorvik names via the tourney file's scores.
            if (g.get("homeScore"), g.get("awayScore")) == (tr.PTS_A, tr.PTS_B):
                home, away = tr.TEAM_A, tr.TEAM_B
            else:
                home, away = tr.TEAM_B, tr.TEAM_A
            r = to_row(g, away_name=away, home_name=home)
            if r:
                r["ROUND"] = tr.ROUND
                rows.append(r)
        print(f"[{y}] {len(rows) - n0}/{len(t)} tournament games have a line", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT_TOURNEY, index=False)
    _summary(df, OUT_TOURNEY)
    return df


def probe(year, key):
    games = fetch_range(date(year, 3, 20), date(year, 3, 22), key)
    print(f"{len(games)} games returned.")
    if games:
        print(json.dumps(games[0], indent=2, default=str)[:1600])


def parse_years(argv):
    nums = [int(a) for a in argv]
    if len(nums) == 2 and nums[0] < nums[1]:
        nums = list(range(nums[0], nums[1] + 1))
    return [y for y in nums if y >= FIRST_LINES_SEASON]


def main(argv):
    key = cbbd.get_key()
    if argv and argv[0] == "--probe":
        probe(int(argv[1]) if len(argv) > 1 else CURRENT_SEASON - 1, key)
    elif argv and argv[0] == "--tourney":
        years = parse_years(argv[1:] or [FIRST_LINES_SEASON, CURRENT_SEASON - 1])
        build_tourney([y for y in years if y not in NO_TOURNEY], key)
    else:
        build_seasons(parse_years(argv or [CURRENT_SEASON - 1, CURRENT_SEASON]), key)


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:                         # noqa: BLE001
        pass
    main(sys.argv[1:])

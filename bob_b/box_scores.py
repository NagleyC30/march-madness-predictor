# bob_b/box_scores.py — player box scores from CBBD, one CSV per season.
#
# This is BOB-B's raw material. CBBD's /games/players returns, for every game in
# a date range, both teams' box scores: who played, minutes, starter flag and a
# per-game "gameScore" (a box-score production number). One call covers a whole
# day of D1 games (~1.5 MB), so a season is ~150 calls and 2015-2026 is ~1,800.
#
# There is no injury feed in CBBD (/injuries is a 404), and no free source with
# history. So BOB-B infers availability from these box scores instead: a
# rotation player who didn't play in his team's last game is probably out (see
# availability.py). That inference only uses games already played, so it can be
# backtested point-in-time exactly like BOB.
#
# Store: data/bob_b/box/box_<season>.csv.gz (gzipped, committed so the history
# never has to be re-fetched), one row per player per game:
#   game_id, season, date (ET), team (CBBD name), opponent, athlete_id, name,
#   starter, minutes, game_score
#
# Usage:
#   python -m bob_b.box_scores 2027                 # this season, incremental
#   python -m bob_b.box_scores 2015 2026            # history (~1,800 calls!)
#   python -m bob_b.box_scores 2027 --through 2026-12-20

import argparse
import os
import sys
import time
from datetime import date, timedelta

import pandas as pd

import cbbd

BOX_DIR = os.path.join("data", "bob_b", "box")
BOX_COLUMNS = ["game_id", "season", "date", "team", "opponent", "athlete_id",
               "name", "starter", "minutes", "game_score"]
# Season window (ET dates). Early November tip-off through the title game.
SEASON_START = (11, 1)
SEASON_END = (4, 10)
PAUSE_S = 0.5            # be polite to the API between day calls


def box_path(season):
    return os.path.join(BOX_DIR, f"box_{season}.csv.gz")


def _legacy_path(season):
    """Uncompressed store from before the switch to .csv.gz (still read)."""
    return os.path.join(BOX_DIR, f"box_{season}.csv")


def normalize_box(raw):
    """CBBD /games/players JSON -> tidy player-game rows (CBBD team names). Pure.

    Players listed with 0 or missing minutes are kept with minutes=0: for the
    availability logic, "dressed but DNP" and "not listed" both mean he didn't
    play in that game."""
    g_ = cbbd._g
    rows = []
    for t in raw or []:
        gid = g_(t, "gameId", "game_id")
        team = g_(t, "team")
        start = cbbd._parse_start(g_(t, "startDate", "start_date"))
        if gid is None or not team or start is None:
            continue
        d = start.astimezone(cbbd.ET).date().isoformat()
        for p in g_(t, "players", default=[]) or []:
            aid = g_(p, "athleteId", "athlete_id")
            if aid is None:
                continue
            rows.append({
                "game_id": f"cbbd:{gid}",
                "season": g_(t, "season"),
                "date": d,
                "team": str(team).strip(),
                "opponent": str(g_(t, "opponent", default="")).strip(),
                "athlete_id": int(aid),
                "name": g_(p, "name", default=""),
                "starter": bool(g_(p, "starter", default=False)),
                "minutes": float(g_(p, "minutes", default=0) or 0),
                "game_score": float(g_(p, "gameScore", "game_score", default=0) or 0),
            })
    return pd.DataFrame(rows, columns=BOX_COLUMNS)


def fetch_box_day(d, key):
    return normalize_box(cbbd.api_get("/games/players", cbbd._range_params(d, d), key))


def load_box(season, path=None):
    p = path or box_path(season)
    if path is None and not os.path.exists(p) and os.path.exists(_legacy_path(season)):
        p = _legacy_path(season)
    if not os.path.exists(p):
        return pd.DataFrame(columns=BOX_COLUMNS)
    return pd.read_csv(p)


def season_days(season, through=None):
    lo = date(season - 1, *SEASON_START)
    hi = date(season, *SEASON_END)
    if through is not None:
        hi = min(hi, through)
    d = lo
    while d <= hi:
        yield d
        d += timedelta(days=1)


def update_season(season, key, through=None, refetch_last=2, verbose=True):
    """Fetch every day of ``season`` not yet in the store (plus the last
    ``refetch_last`` stored days, in case late finals were missing). Returns the
    number of API calls made."""
    store = load_box(season)
    have = set(store["date"].astype(str))
    last = sorted(have)[-refetch_last:] if have else []
    todo = [d for d in season_days(season, through)
            if d.isoformat() not in have or d.isoformat() in last]
    if verbose:
        print(f"  {season}: {len(have)} days stored, {len(todo)} to fetch", flush=True)
    parts, calls = [store[~store["date"].astype(str).isin(last)]], 0
    for d in todo:
        try:
            parts.append(fetch_box_day(d, key))
        except cbbd.CBBDError as e:
            print(f"  [stop] {d}: {e}", flush=True)
            break
        calls += 1
        time.sleep(PAUSE_S)
    out = pd.concat([p for p in parts if not p.empty], ignore_index=True) \
        if any(not p.empty for p in parts) else store
    out = out.drop_duplicates(["game_id", "team", "athlete_id"], keep="last")
    os.makedirs(BOX_DIR, exist_ok=True)
    out.sort_values(["date", "game_id", "team", "athlete_id"]) \
        .to_csv(box_path(season), index=False)
    if os.path.exists(_legacy_path(season)):
        os.remove(_legacy_path(season))
    if verbose:
        print(f"  {season}: {len(out):,} player-game rows, {calls} calls", flush=True)
    return calls


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("first", type=int)
    ap.add_argument("last", type=int, nargs="?")
    ap.add_argument("--through", type=date.fromisoformat, default=None,
                    help="last ET date to fetch (default: yesterday)")
    a = ap.parse_args(argv)
    key = cbbd.get_key()
    through = a.through or (date.today() - timedelta(days=1))
    total = 0
    for s in range(a.first, (a.last or a.first) + 1):
        total += update_season(s, key, through=through)
    print(f"Done: {total} CBBD calls.")


if __name__ == "__main__":
    sys.exit(main())

# bob_i/lines_history.py — historical moneylines for the three-way backtest.
#
# The comparison needs the betting market's price for every backtest game: it's
# the baseline every model is scored against in bits, and the price every bet
# is settled at. CBBD's /lines caps a response at 3,000 games, so this asks one
# calendar month at a time (~6 calls a season) and keeps one line per game: the
# first book in cbbd.PROVIDER_PREF that posted BOTH moneylines.
#
# Output: data/bob_i/lines_history.csv
#   game_id, YEAR, DATE (ET), HOME, AWAY (Barttorvik names), NEUTRAL,
#   ML_HOME, ML_AWAY, SPREAD_HOME, PROVIDER, P_MKT_HOME (vig-free)
#
# Usage (needs CBBD_API_KEY or .cbbd_key; ~54 calls for 2018-2026):
#   python -m bob_i.lines_history 2018 2026
#   python -m bob_i.lines_history 2027        # this season so far (re-fetched)

import os
import sys
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd

import cbbd
import game_model as gm
from bob_i import info

OUT_FILE = os.path.join("data", "bob_i", "lines_history.csv")
COLUMNS = ["game_id", "YEAR", "DATE", "HOME", "AWAY", "NEUTRAL", "ML_HOME", "ML_AWAY",
           "SPREAD_HOME", "PROVIDER", "P_MKT_HOME"]


def season_months(season, today=None):
    """(start, end) ET date pairs, one per calendar month, Nov 1 .. Apr 15."""
    today = today or date.today()
    spans, d = [], date(season - 1, 11, 1)
    last = min(date(season, 4, 15), today)
    while d <= last:
        nxt = (d.replace(day=28) + timedelta(days=4)).replace(day=1)
        spans.append((d, min(nxt - timedelta(days=1), last)))
        d = nxt
    return spans


def _pick(lines):
    """First preferred book with both moneylines, else None."""
    by = {}
    for ln in lines or []:
        if ln.get("homeMoneyline") is not None and ln.get("awayMoneyline") is not None:
            by.setdefault(ln.get("provider", "?"), ln)
    for p in cbbd.PROVIDER_PREF + list(by):
        if p in by:
            return by[p]
    return None


def parse(raw, matcher):
    """CBBD /lines JSON -> tidy rows (pure). Games with no two-way moneyline
    or a team that doesn't map to Barttorvik are dropped."""
    rows = []
    for g in raw or []:
        ln = _pick(g.get("lines"))
        start = cbbd._parse_start(g.get("startDate"))
        if ln is None or start is None:
            continue
        h, a = matcher.match(g.get("homeTeam")), matcher.match(g.get("awayTeam"))
        if not h or not a:
            continue
        rows.append({
            "game_id": f"cbbd:{g.get('gameId')}",
            "YEAR": int(g.get("season")),
            "DATE": start.astimezone(cbbd.ET).date().isoformat(),
            "HOME": h, "AWAY": a,
            "NEUTRAL": bool(g.get("neutralSite", False)),
            "ML_HOME": float(ln["homeMoneyline"]), "ML_AWAY": float(ln["awayMoneyline"]),
            "SPREAD_HOME": None if ln.get("spread") is None else float(ln["spread"]),
            "PROVIDER": ln.get("provider", ""),
        })
    df = pd.DataFrame(rows, columns=COLUMNS[:-1])
    df["P_MKT_HOME"] = info.devig_home(df["ML_HOME"], df["ML_AWAY"])
    return df[df["P_MKT_HOME"].notna()].reset_index(drop=True)


def fetch(seasons, key=None, path=OUT_FILE):
    key = key or cbbd.get_key()
    matcher = cbbd.TeamMatcher(gm.load_ratings()["TEAM"].unique(), cbbd.load_alias_file())
    old = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=COLUMNS)
    old = old[~old["YEAR"].isin(seasons)]
    parts = [old]
    for s in seasons:
        n = 0
        for lo, hi in season_months(s):
            raw = cbbd.api_get("/lines", cbbd._range_params(lo, hi), key)
            if len(raw) >= 3000:
                print(f"  [warn] {lo:%Y-%m} hit CBBD's 3,000-game cap", flush=True)
            df = parse(raw, matcher)
            parts.append(df)
            n += len(df)
        print(f"  {s}: {n:,} games with a two-way moneyline", flush=True)
    out = pd.concat(parts, ignore_index=True).drop_duplicates("game_id", keep="last")
    out = out.sort_values(["YEAR", "DATE", "HOME"]).reset_index(drop=True)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out.to_csv(path, index=False)
    if matcher.unmatched:
        print(f"  {len(matcher.unmatched)} CBBD names not mapped (non-D1 opponents, mostly)")
    print(f"Wrote {path}: {len(out):,} games")
    return out


def load(path=OUT_FILE):
    return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=COLUMNS)


if __name__ == "__main__":
    nums = [int(a) for a in sys.argv[1:]]
    if not nums:
        print("Usage: python -m bob_i.lines_history FIRST [LAST]")
        sys.exit(1)
    fetch(list(range(nums[0], (nums[-1] if len(nums) > 1 else nums[0]) + 1)))

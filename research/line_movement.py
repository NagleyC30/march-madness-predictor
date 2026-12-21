# research/line_movement.py — does the line's move from open to close carry
# information the closing price misses, and can BOB see the move coming?
#
# CBBD posts an opening spread (spreadOpen) next to the closing spread, but no
# opening moneyline, so movement is measured in spread points from the home
# side: MOVE = open - close (> 0 = the line moved toward the home team).
#
# Test 1, UPSET SIGNAL: walk-forward logistic model on the closing market's
#   log-odds (re-fitted, as in upset_signals.py) + MOVE. Does MOVE add bits?
#   (Overreaction to steam would show as a negative coefficient.)
# Test 2, BEATING THE OPEN: convert both spreads to P(home) with a curve fitted
#   on earlier seasons, then ask whether BOB's disagreement with the OPENING
#   price predicts where the line goes (closing-line value). If it does, BOB's
#   edge is real for early bettors even though the closing price beats it.
#
# Usage:
#   python -m research.line_movement fetch 2022 2027   # ~6 CBBD calls a season
#   python -m research.line_movement test

import os
import sys
from datetime import date, timedelta

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import cbbd
import game_model as gm
from bob_i import compare as cmp
from bob_i import info

DIR = os.path.join("data", "upset")
LINES = os.path.join(DIR, "cbbd_lines_open_close.csv.gz")
KEY = cmp.KEY


def _spans(season):
    d, end = date(season - 1, 11, 1), min(date(season, 4, 15), date.today())
    while d <= end:
        e = min((d.replace(day=28) + timedelta(days=4)).replace(day=1) - timedelta(days=1), end)
        yield d, e
        d = e + timedelta(days=1)


def fetch(seasons, key=None):
    key = key or cbbd.get_key()
    m = cbbd.TeamMatcher(gm.load_ratings()["TEAM"].unique(), cbbd.load_alias_file())
    rows = []
    for s in seasons:
        n0 = len(rows)
        for lo, hi in _spans(s):
            for g in cbbd.api_get("/lines", cbbd._range_params(lo, hi), key):
                start = cbbd._parse_start(g.get("startDate"))
                if start is None:
                    continue
                # one book per game: the first preferred provider with both spreads
                books = {ln.get("provider"): ln for ln in g.get("lines") or []
                         if ln.get("spread") is not None and ln.get("spreadOpen") is not None}
                pick = next((books[p] for p in cbbd.PROVIDER_PREF + list(books) if p in books), None)
                if pick is None:
                    continue
                rows.append({
                    "game_id": f"cbbd:{g.get('gameId')}", "YEAR": g.get("season"),
                    "DATE": start.astimezone(cbbd.ET).date().isoformat(),
                    "HOME": m.match(g.get("homeTeam")), "AWAY": m.match(g.get("awayTeam")),
                    "NEUTRAL_MKT": bool(g.get("neutralSite")),
                    "SPREAD_OPEN": float(pick["spreadOpen"]), "SPREAD_CLOSE": float(pick["spread"]),
                    "ML_HOME_C": pick.get("homeMoneyline"), "ML_AWAY_C": pick.get("awayMoneyline"),
                    "PROVIDER": pick.get("provider"),
                    "HOME_PTS": g.get("homeScore"), "AWAY_PTS": g.get("awayScore"),
                })
        print(f"  {s}: {len(rows) - n0:,} games with an opening and closing spread", flush=True)
    os.makedirs(DIR, exist_ok=True)
    out = pd.DataFrame(rows)
    out = out[out["HOME"].notna() & out["AWAY"].notna()].drop_duplicates("game_id")
    out.to_csv(LINES, index=False)
    print(f"Wrote {LINES}: {len(out):,} games")


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def build_rows():
    ln = pd.read_csv(LINES)
    ln["MOVE"] = ln["SPREAD_OPEN"] - ln["SPREAD_CLOSE"]       # + = toward home
    bt = cmp.load_backtest()
    d = bt.merge(ln.drop(columns=["YEAR"]), on=["DATE", "HOME", "AWAY"], how="inner")
    d = d[d["NEUTRAL_MKT"] == d["NEUTRAL"]]                  # same venue rule as compare.py
    return d


def spread_curve(train):
    """P(home wins) from a home spread: logistic fit on earlier seasons."""
    m = LogisticRegression(C=1e6, max_iter=1000).fit(-train[["SPREAD_CLOSE"]].to_numpy(),
                                                    train[gm.TARGET])
    return lambda s: m.predict_proba(-np.asarray(s, float).reshape(-1, 1))[:, 1]


def test():
    d = build_rows()
    print(f"{len(d):,} backtest games with opening + closing spreads "
          f"({', '.join(f'{y}: {n:,}' for y, n in d.groupby('YEAR').size().items())})")
    print(f"Line moved at all in {(d['MOVE'] != 0).mean():.0%} of games; "
          f"|move| >= 2 pts in {(d['MOVE'].abs() >= 2).mean():.0%}\n")
    yrs = sorted(d["YEAR"].unique())
    if len(yrs) < 2:
        print("Need at least two seasons with opening lines.")
        return

    # Each test season uses curves/models fitted on earlier seasons only.
    parts = []
    for y in yrs[1:]:
        tr, te = d[d["YEAR"] < y].copy(), d[d["YEAR"] == y].copy()
        f = spread_curve(tr)
        for df_ in (tr, te):
            df_["P_OPEN"] = f(df_["SPREAD_OPEN"])
            df_["P_CLOSE"] = f(df_["SPREAD_CLOSE"])
        mk = tr["P_MKT"].notna()
        tr_m, te_m = tr[mk], te[te["P_MKT"].notna()]
        res = {}
        for name, cols in (("close", ["L"]), ("close + move", ["L", "MOVE"])):
            X = lambda z: np.column_stack([_logit(z["P_MKT"])] + (  # noqa: E731
                [z["MOVE"]] if "MOVE" in cols else []))
            m = LogisticRegression(C=1.0, max_iter=1000).fit(X(tr_m), tr_m[gm.TARGET])
            res[name] = m.predict_proba(X(te_m))[:, 1]
        te_m = te_m.assign(P_C=res["close"], P_CM=res["close + move"])
        parts.append(te.merge(te_m[KEY + ["P_C", "P_CM"]], on=KEY, how="left"))
    t = pd.concat(parts, ignore_index=True)

    # ── Test 1: does the move add information beyond the closing price?
    m = t[t["P_C"].notna()]
    y = m[gm.TARGET]
    b_c = info.log_loss_bits(m["P_C"], y).mean()
    b_cm = info.log_loss_bits(m["P_CM"], y).mean()
    print("TEST 1: upset signal from the move (closing moneyline + MOVE)")
    print(f"  {len(m):,} games: close {b_c:.4f} bits, close + move {b_cm:.4f} bits "
          f"-> gain {b_c - b_cm:+.4f} bits/game")
    big = m["MOVE"].abs() >= 2
    for lab, sub in (("line moved >= 2 pts toward the favorite", m[big & (np.sign(m["MOVE"]) == np.sign(m["P_MKT"] - .5))]),
                     ("line moved >= 2 pts toward the underdog", m[big & (np.sign(m["MOVE"]) != np.sign(m["P_MKT"] - .5))])):
        fav = np.maximum(sub["P_MKT"], 1 - sub["P_MKT"])
        upset = ((sub["P_MKT"] >= .5) != (sub[gm.TARGET] == 1))
        print(f"  {lab}: {len(sub):,} games, upsets {upset.mean():.1%} vs priced {1 - fav.mean():.1%}")

    # ── Test 2: can BOB see the move coming?
    print("\nTEST 2: does disagreement with the OPENING line predict the move?")
    rows = []
    for s, col in (("BOB", "P_BOB"), ("BOB-B", "P_BOB_B"), ("BOB-I", "P_BOB_I")):
        z = t[t[col].notna()]
        gap = z[col] - z["P_OPEN"]                          # + = system likes home more than the open
        move_p = z["P_CLOSE"] - z["P_OPEN"]                 # + = line moved toward home
        corr = np.corrcoef(gap, move_p)[0, 1]
        for thr in (0.05, 0.10):
            sel = gap.abs() >= thr
            right_way = (np.sign(move_p[sel]) == np.sign(gap[sel]))
            moved = move_p[sel] != 0
            clv = (np.sign(gap[sel]) * move_p[sel]).mean()  # avg prob points gained by closing
            # ATS at the OPEN: bet the side the system likes at the opening spread
            margin = z.loc[sel, "HOME_PTS"] - z.loc[sel, "AWAY_PTS"]
            cover_home = margin + z.loc[sel, "SPREAD_OPEN"]
            pushed = cover_home == 0
            won = np.where(gap[sel] > 0, cover_home > 0, cover_home < 0)
            ats = won[~pushed.to_numpy()].mean()
            rows.append({"system": s, "gap >=": thr, "games": int(sel.sum()),
                         "line moved": f"{moved.mean():.0%}",
                         "moved system's way": f"{right_way[moved].mean():.1%}",
                         "avg CLV (prob pts)": f"{100 * clv:+.2f}",
                         "ATS at open": f"{ats:.1%}"})
        print(f"  {s}: corr(disagreement with open, move) = {corr:+.3f}")
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nATS break-even at -110 is 52.4%. Moved-system's-way is among games where the line moved.")
    return t


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "fetch":
        nums = [int(a) for a in sys.argv[2:]] or [2022, 2027]
        fetch(list(range(nums[0], nums[-1] + 1)))
    elif cmd == "test":
        test()
    else:
        print("Usage: python -m research.line_movement fetch 2022 2027 | test")

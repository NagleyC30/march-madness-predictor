# bob_i/compare.py — BOB vs BOB-B vs BOB-I, on identical games.
#
# Four arenas, the same for the backtest and the live season:
#   1. EVERY GAME   accuracy, Brier, and log loss in bits/game; information gain
#                   over a coin flip and over the betting market.
#   2. LOCKS        picks at <= 0.469 bits of uncertainty (>= 90%): how many,
#                   and how often they hold.
#   3. BETS         flat 1u moneyline bets by each system's own selection rule
#                   (policy.py), thresholds tuned walk-forward.
#   4. HEAD TO HEAD games where two systems pick different winners.
#
# A system that has no predictions yet (BOB-B before its box-score history is
# pulled) simply sits out; every comparison uses only games ALL competing
# systems predicted, so nobody is graded on an easier set.
#
# Inputs (backtest):
#   data/game_backtest_pit_games.csv   BOB      (backtest_pit.py)
#   data/bob_b/backtest_games.csv      BOB-B    (python -m bob_b.model_b backtest)
#   data/bob_i/backtest_games.csv      BOB-I    (python -m bob_i.model_i backtest)
#   data/bob_i/lines_history.csv       market   (python -m bob_i.lines_history 2018 2026)
# Inputs (live): data/season/predictions_<season>.csv (BOB + frozen lines),
#   predictions_b_<season>.csv (BOB-B shadow), predictions_i_<season>.csv (BOB-I).
#
# Usage:
#   python -m bob_i.compare          # -> data/bob_i/compare_backtest.csv,
#                                    #    compare_thresholds.csv, policy.json

import os
import sys

import numpy as np
import pandas as pd

from bob_i import info
from bob_i import policy as pol

DATA_DIR = "data"
OUT_DIR = os.path.join(DATA_DIR, "bob_i")
SEASON_DIR = os.path.join(DATA_DIR, "season")
BACKTEST_OUT = os.path.join(OUT_DIR, "compare_backtest.csv")
THRESH_OUT = os.path.join(OUT_DIR, "compare_thresholds.csv")
KEY = ["YEAR", "DATE", "HOME", "AWAY"]
SYSTEMS = ["BOB", "BOB-B", "BOB-I"]
PCOL = {"BOB": "P_BOB", "BOB-B": "P_BOB_B", "BOB-I": "P_BOB_I"}
Y = "HOME_WIN"


# ──────────────────────────────────────────────────────────────
# ASSEMBLY
# ──────────────────────────────────────────────────────────────

def attach_market(games, lines):
    """Add P_MKT, ML_HOME, ML_AWAY to KEY-ed games, using only lines whose
    venue BOTH sources agree on: the same home team and the same neutral-site
    flag in CBBD and Barttorvik.

    Why: on games where the two disagree, CBBD sometimes hangs the moneylines
    on the wrong team (Syracuse +650 at home to Drexel, 2025-11-15; they won
    by 30). Backtested, betting BOB's disagreements there "returned" +43% to
    +56%, against +0.7% where the sources agree: an artifact, not an edge. The
    filter uses no model, so it can't favour any of the three systems."""
    cols = KEY + ["P_MKT_HOME", "ML_HOME", "ML_AWAY"]
    ln = lines[cols + (["NEUTRAL"] if "NEUTRAL" in lines.columns else [])]
    ln = ln.drop_duplicates(KEY).rename(columns={"NEUTRAL": "NEUTRAL_MKT"})
    out = games.merge(ln, on=KEY, how="left")
    if "NEUTRAL_MKT" in out.columns:
        venue_ok = out["NEUTRAL_MKT"].astype("boolean") == out["NEUTRAL"].astype("boolean")
        out.loc[~venue_ok.fillna(False).to_numpy(bool), ["P_MKT_HOME", "ML_HOME", "ML_AWAY"]] = np.nan
        out = out.drop(columns="NEUTRAL_MKT")
    return out.rename(columns={"P_MKT_HOME": "P_MKT"})


def drop_suspect_live_lines(df, ratings, max_gap=0.6):
    """Live lines can't be venue-checked against Barttorvik before tip, so a
    line is dropped when it contradicts the pre-game ratings grossly: the
    market's P(home) is more than max_gap from Barttorvik's own log5
    (barthag). Again no competitor's forecast is involved."""
    r = ratings.set_index("TEAM")["barthag"]
    bh, ba = df["HOME"].map(r), df["AWAY"].map(r)
    l5 = bh * (1 - ba) / (bh * (1 - ba) + ba * (1 - bh))
    bad = (l5 - df["P_MKT"]).abs() > max_gap
    df = df.copy()
    df.loc[bad.fillna(False).to_numpy(bool), ["P_MKT", "ML_HOME", "ML_AWAY"]] = np.nan
    return df


def _read(path, cols):
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    return df[[c for c in cols if c in df.columns]]


def build_backtest(data_dir=DATA_DIR):
    """One row per backtest game with every available system's P(home), the
    market and the result."""
    bob = pd.read_csv(os.path.join(data_dir, "game_backtest_pit_games.csv"))
    df = bob.rename(columns={"P_HOME": "P_BOB"})[KEY + ["GAME_TYPE", "NEUTRAL", Y, "P_BOB"]]
    bi = _read(os.path.join(data_dir, "bob_i", "backtest_games.csv"), KEY + ["P_BOB_I"])
    bb = _read(os.path.join(data_dir, "bob_b", "backtest_games.csv"), KEY + ["P_BOB_B"])
    # One row per game on the right (BOB-B's availability join can repeat a key
    # when a team has two box-score rows on a date), assigned by position so a
    # stray duplicate can never shift later rows onto the wrong game.
    for col, other in (("P_BOB_I", bi), ("P_BOB_B", bb)):
        if other is None:
            df[col] = np.nan
        else:
            other = other.drop_duplicates(KEY, keep="first")
            df[col] = df[KEY].merge(other, on=KEY, how="left")[col].to_numpy()
    lines = _read(os.path.join(data_dir, "bob_i", "lines_history.csv"),
                  KEY + ["NEUTRAL", "P_MKT_HOME", "ML_HOME", "ML_AWAY"])
    if lines is None:
        df[["P_MKT", "ML_HOME", "ML_AWAY"]] = np.nan
    else:
        df = attach_market(df, lines)
    return df


def build_live(season, season_dir=SEASON_DIR, ratings_file=os.path.join(DATA_DIR, "ratings.csv")):
    """Live rows on BOB's frozen games: P_BOB, P_BOB_B, P_BOB_I, the market
    as frozen with BOB's pick, and HOME_WIN once final."""
    path = os.path.join(season_dir, f"predictions_{season}.csv")
    if not os.path.exists(path):
        return None
    b = pd.read_csv(path)
    df = pd.DataFrame({
        "game_id": b["game_id"], "YEAR": b["season"], "DATE": b["date"],
        "HOME": b["home"], "AWAY": b["away"], "NEUTRAL": b["neutral"],
        "GAME_TYPE": b["game_type"], "P_BOB": b["p_home"],
        "ML_HOME": b["ml_home"], "ML_AWAY": b["ml_away"],
        # line movement (bob_i/line_value.py): opening spread, the 8 a.m. line
        # BOB froze with, the closing spread, and the final margin
        "SPREAD_OPEN": b.get("spread_open", np.nan), "SPREAD_FREEZE": b["spread_home"],
        "SPREAD_CLOSE": b.get("spread_close", np.nan),
        "MARGIN": pd.to_numeric(b["home_points"], errors="coerce")
                  - pd.to_numeric(b["away_points"], errors="coerce"),
    })
    df["P_MKT"] = info.devig_home(df["ML_HOME"], df["ML_AWAY"])
    if os.path.exists(ratings_file):
        r = pd.read_csv(ratings_file)
        df = drop_suspect_live_lines(df, r[r["YEAR"] == season])
    final = (b["status"] == "final") & b["winner"].notna()
    df[Y] = np.where(final, (b["winner"] == b["home"]).astype(float), np.nan)
    for sys_, fname, col in (("BOB-B", f"predictions_b_{season}.csv", "p_home_b"),
                             ("BOB-I", f"predictions_i_{season}.csv", "p_home_i")):
        p = os.path.join(season_dir, fname)
        if os.path.exists(p):
            s = pd.read_csv(p)[["game_id", col]].drop_duplicates("game_id")
            df[PCOL[sys_]] = df[["game_id"]].merge(s, on="game_id", how="left")[col].to_numpy()
        else:
            df[PCOL[sys_]] = np.nan
    return df


# ──────────────────────────────────────────────────────────────
# ARENAS (pure; the page calls these)
# ──────────────────────────────────────────────────────────────

def present(df, min_games=1):
    """Systems with at least min_games settled predictions."""
    if df is None:
        return []
    done = df[Y].notna()
    return [s for s in SYSTEMS if (df.loc[done, PCOL[s]].notna()).sum() >= min_games]


def common(df, systems):
    """Settled games that every listed system predicted."""
    m = df[Y].notna()
    for s in systems:
        m &= df[PCOL[s]].notna()
    return df[m]


def scoreboard(df, systems):
    """Arena 1 on common games. Gain vs the market uses only games with a line."""
    c = common(df, systems)
    has_mkt = c["P_MKT"].notna()
    rows = []
    for s in systems:
        sc = info.scorecard(c[PCOL[s]], c[Y], np.full(len(c), 0.5))
        mk = c[has_mkt]
        rows.append({"system": s, **sc,
                     "gain_vs_market_bits": float(info.info_gain_bits(
                         mk[PCOL[s]], mk["P_MKT"], mk[Y]).mean()) if len(mk) else np.nan,
                     "market_games": int(has_mkt.sum())})
    if has_mkt.any():
        mk = c[has_mkt]
        sc = info.scorecard(mk["P_MKT"], mk[Y], np.full(len(mk), 0.5))
        rows.append({"system": "Market (reference)", **sc, "gain_vs_market_bits": 0.0,
                     "market_games": int(has_mkt.sum())})
    return pd.DataFrame(rows)


def by_season(df, systems):
    c = common(df, systems)
    rows = []
    for yr, g in c.groupby("YEAR"):
        for s in systems:
            rows.append({"season": int(yr), "system": s,
                         **info.scorecard(g[PCOL[s]], g[Y], np.full(len(g), 0.5))})
    return pd.DataFrame(rows)


def locks(df, systems):
    """Arena 2: each system's picks at or under LOCK_BITS."""
    c = common(df, systems)
    rows = []
    for s in systems:
        p = c[PCOL[s]].to_numpy(float)
        m = info.entropy_bits(p) <= info.LOCK_BITS
        y = c[Y].to_numpy(float)[m]
        ok = ((p[m] >= 0.5) == (y == 1))
        rows.append({"system": s, "locks": int(m.sum()),
                     "share": float(m.mean()) if len(m) else np.nan,
                     "held": int(ok.sum()), "hold_rate": float(ok.mean()) if m.any() else np.nan,
                     "promised": float(np.maximum(p[m], 1 - p[m]).mean()) if m.any() else np.nan})
    return pd.DataFrame(rows)


def entropy_table(df, systems, edges=(0, .2, .4, .6, .8, .9, 1.0001)):
    """Accuracy by uncertainty band, per system: does each system's stated
    confidence mean what it says?"""
    c = common(df, systems)
    rows = []
    for s in systems:
        p = c[PCOL[s]].to_numpy(float)
        h = info.entropy_bits(p)
        band = pd.cut(h, list(edges), right=False)
        ok = ((p >= 0.5) == (c[Y].to_numpy() == 1))
        conf = np.maximum(p, 1 - p)
        g = pd.DataFrame({"band": band, "ok": ok, "conf": conf}).groupby("band", observed=True)
        for b, x in g:
            rows.append({"system": s, "bits": f"{b.left:.1f}–{min(b.right, 1):.1f}",
                         "games": len(x), "accuracy": x["ok"].mean(), "stated": x["conf"].mean()})
    return pd.DataFrame(rows)


def tune(df, systems):
    """Walk-forward thresholds per system: ({system: {season: t}}, {system: live t})."""
    per, live = {}, {}
    for s in systems:
        per[s], live[s] = pol.tune_walk_forward(df, PCOL[s], pol.SYSTEM_RULE[s])
    return per, live


def betting(df, systems, thresholds):
    """Arena 3 on common games with a line. thresholds[s] is a float or
    {season: float}. Returns (summary, per-season, cumulative units)."""
    c = common(df, systems)
    c = c[c["P_MKT"].notna() & c["ML_HOME"].notna() & c["ML_AWAY"].notna()].sort_values("DATE")
    summ, seas, curves = [], [], []
    for s in systems:
        t = thresholds[s]
        parts = []
        for yr, g in c.groupby("YEAR"):
            th = t.get(int(yr), t.get(str(int(yr)))) if isinstance(t, dict) else t
            b = pol.bets(g[PCOL[s]], g["P_MKT"], g["ML_HOME"], g["ML_AWAY"], g[Y],
                         pol.SYSTEM_RULE[s], th)
            b.index = g.index
            parts.append(b.assign(YEAR=int(yr), DATE=g["DATE"].to_numpy(), threshold=th))
            seas.append({"season": int(yr), "system": s, "threshold": th, **pol.roi(b)})
        allb = pd.concat(parts) if parts else pd.DataFrame(columns=["BET", "WON", "PROFIT"])
        summ.append({"system": s, "rule": pol.SYSTEM_RULE[s], **pol.roi(allb)})
        placed = allb[allb["BET"]].sort_values("DATE")
        curves.append(pd.DataFrame({"system": s, "bet_no": np.arange(1, len(placed) + 1),
                                    "DATE": placed["DATE"].to_numpy(),
                                    "units": placed["PROFIT"].cumsum().to_numpy()}))
    return pd.DataFrame(summ), pd.DataFrame(seas), pd.concat(curves, ignore_index=True)


def head_to_head(df, a, b):
    c = common(df, [a, b])
    pa, pb = c[PCOL[a]] >= 0.5, c[PCOL[b]] >= 0.5
    d = c[pa != pb]
    a_right = ((d[PCOL[a]] >= 0.5) == (d[Y] == 1)).sum()
    return {"pair": f"{a} vs {b}", "games": len(c), "disagree": len(d),
            f"{a} right": int(a_right), f"{b} right": int(len(d) - a_right)}


def standings(df, systems):
    """One line per system for the headline: record, bits/game and bets ROI."""
    sb = scoreboard(df, systems).set_index("system")
    out = []
    for s in systems:
        out.append({"system": s, "games": int(sb.at[s, "n"]), "acc": sb.at[s, "acc"],
                    "bits": sb.at[s, "bits"], "gain_vs_market_bits": sb.at[s, "gain_vs_market_bits"]})
    return pd.DataFrame(out)


# ──────────────────────────────────────────────────────────────
# BUILD
# ──────────────────────────────────────────────────────────────

def build():
    df = build_backtest()
    systems = [s for s in SYSTEMS if df[PCOL[s]].notna().any()]
    os.makedirs(OUT_DIR, exist_ok=True)
    out = df.copy()
    for c in ["P_BOB", "P_BOB_B", "P_BOB_I", "P_MKT"]:
        out[c] = out[c].round(4)
    out.to_csv(BACKTEST_OUT, index=False)

    per, live = tune(df, systems)
    rows = [{"system": s, "season": yr, "threshold": t} for s in per for yr, t in per[s].items()]
    rows += [{"system": s, "season": "live", "threshold": live[s]} for s in live]
    pd.DataFrame(rows).to_csv(THRESH_OUT, index=False)
    full_live = {s: live.get(s, pol.RULES[pol.SYSTEM_RULE[s]][1]) for s in SYSTEMS}
    pol.save_policy(full_live, extra={
        "tuned_on": sorted(int(y) for y in df["YEAR"].unique()),
        "tuned_for": systems,
        "note": "Frozen thresholds for live bets. Re-run python -m bob_i.compare "
                "between seasons only."})

    print(f"Wrote {BACKTEST_OUT}: {len(df):,} games; systems with predictions: {systems}")
    print(scoreboard(df, systems).round(4).to_string(index=False))
    print(locks(df, systems).round(4).to_string(index=False))
    summ, _, _ = betting(df, systems, per)
    print(summ.round(4).to_string(index=False))
    print(f"Live thresholds: {full_live}")
    return df


def load_backtest(path=BACKTEST_OUT):
    return pd.read_csv(path) if os.path.exists(path) else None


if __name__ == "__main__":
    build()

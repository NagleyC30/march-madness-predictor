# bob_i/line_value.py — closing-line value (CLV): does each system see where the
# line is going?
#
# The closing price beats every BOB on accuracy, but a bettor who gets in early
# doesn't bet the close: they bet the opening number, or the 8 a.m. number BOB
# freezes with. If a system's disagreement with that earlier line predicts the
# move to the close, its edge is real for an early bettor even though the close
# is sharper. Research write-up: research/UPSET_SIGNALS.md (line movement).
#
# CBBD posts an opening and closing SPREAD (no opening moneyline), so lines are
# turned into P(home) with a logistic curve of results on the closing spread,
# fitted on the backtest seasons with opening lines (data/bob_i/spread_curve.json).
#
#   gap   = p_system - p(reference line)       (+ = system likes home more)
#   move  = p(close) - p(reference line)       (+ = line moved toward home)
#   CLV   = sign(gap) * move                   probability points gained by
#                                              betting the system's side early
#   ATS   = the system's side against the reference spread, graded on the score
#
# Usage:
#   python -m bob_i.line_value        # fit + save the curve, print the table

import json
import os

import numpy as np
import pandas as pd

from bob_i import compare as cmp

LINES_OC = os.path.join(cmp.DATA_DIR, "upset", "cbbd_lines_open_close.csv.gz")
CURVE_FILE = os.path.join(cmp.OUT_DIR, "spread_curve.json")
REFS = {"open": ("SPREAD_OPEN", "the opening line"),
        "freeze": ("SPREAD_FREEZE", "the 8 a.m. line")}
THRESHOLDS = (0.05, 0.10)
ATS_BREAK_EVEN = 110 / 210                       # 52.4% at -110
GAP_BINS = [0, .025, .05, .10, 1.01]
GAP_LABELS = ["< 2.5 pp", "2.5–5 pp", "5–10 pp", "≥ 10 pp"]   # win-probability points


# ──────────────────────────────────────────────────────────────
# SPREAD -> PROBABILITY
# ──────────────────────────────────────────────────────────────

def fit_curve(spread, y):
    """Logistic P(home wins) = 1 / (1 + exp(-(a + b * -spread)))."""
    from sklearn.linear_model import LogisticRegression
    m = LogisticRegression(C=1e6, max_iter=1000).fit(-np.asarray(spread, float).reshape(-1, 1),
                                                    np.asarray(y, int))
    return {"a": float(m.intercept_[0]), "b": float(m.coef_[0, 0])}


def spread_prob(spread, curve):
    s = np.asarray(spread, float)
    return 1.0 / (1.0 + np.exp(-(curve["a"] + curve["b"] * -s)))


def load_curve(path=CURVE_FILE):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


# ──────────────────────────────────────────────────────────────
# DATA
# ──────────────────────────────────────────────────────────────

def attach_backtest_lines(bt, path=LINES_OC):
    """Backtest rows (2025 on) with SPREAD_OPEN/SPREAD_CLOSE/MARGIN, same venue
    rule as the moneylines. Rows without lines are dropped."""
    if bt is None or not os.path.exists(path):
        return None
    ln = pd.read_csv(path)
    d = bt.merge(ln.drop(columns=["YEAR", "game_id"], errors="ignore"),
                 on=["DATE", "HOME", "AWAY"], how="inner")
    d = d[d["NEUTRAL_MKT"].astype(bool) == d["NEUTRAL"].astype(bool)].copy()
    d["MARGIN"] = d["HOME_PTS"] - d["AWAY_PTS"]
    d["SPREAD_FREEZE"] = np.nan
    return d.drop_duplicates(cmp.KEY)


def build_curve(path=LINES_OC, out=CURVE_FILE):
    d = attach_backtest_lines(cmp.load_backtest(), path)
    d = d[d["SPREAD_CLOSE"].notna() & d[cmp.Y].notna()]
    c = fit_curve(d["SPREAD_CLOSE"], d[cmp.Y])
    c.update({"fitted_on": sorted(int(y) for y in d["YEAR"].unique()), "games": int(len(d)),
              "note": "P(home wins) = 1/(1+exp(-(a + b * -spread_home)))"})
    with open(out, "w") as f:
        json.dump(c, f, indent=2)
    return c


# ──────────────────────────────────────────────────────────────
# ARENA (pure)
# ──────────────────────────────────────────────────────────────

def _frame(df, system, curve, ref):
    col = REFS[ref][0]
    p = cmp.PCOL[system]
    if df is None or col not in df.columns:
        return pd.DataFrame()
    z = df[df[p].notna() & df[col].notna() & df["SPREAD_CLOSE"].notna()].copy()
    if z.empty:
        return z
    z["P_REF"] = spread_prob(z[col], curve)
    z["GAP"] = z[p] - z["P_REF"]
    z["MOVE"] = spread_prob(z["SPREAD_CLOSE"], curve) - z["P_REF"]
    z["CLV"] = np.sign(z["GAP"]) * z["MOVE"]
    cover = z["MARGIN"] + z[col]                 # > 0: home covered the reference spread
    z["ATS"] = np.where(z["MARGIN"].isna() | (cover == 0), np.nan,
                        np.where(z["GAP"] > 0, cover > 0, cover < 0).astype(float))
    return z


def line_value(df, systems, curve, ref="open", thresholds=THRESHOLDS):
    """One row per system x threshold: games, how often the line moved and moved
    the system's way, average CLV (prob pts), ATS at the reference spread."""
    rows = []
    for s in systems:
        z = _frame(df, s, curve, ref)
        if len(z) < 2:
            continue
        corr = float(np.corrcoef(z["GAP"], z["MOVE"])[0, 1]) if z["MOVE"].std() > 0 else np.nan
        for t in thresholds:
            sel = z[z["GAP"].abs() >= t]
            moved = sel[sel["MOVE"] != 0]
            ats = sel["ATS"].dropna()
            w, l = int(ats.sum()), int(len(ats) - ats.sum())
            rows.append({
                "system": s, "threshold": t, "games": len(sel), "corr": corr,
                "moved": len(moved) / len(sel) if len(sel) else np.nan,
                "right_way": (np.sign(moved["MOVE"]) == np.sign(moved["GAP"])).mean()
                             if len(moved) else np.nan,
                "clv_pts": 100 * sel["CLV"].mean() if len(sel) else np.nan,
                "ats_w": w, "ats_l": l, "ats": w / (w + l) if w + l else np.nan,
                "ats_units": w * 100 / 110 - l,
            })
    return pd.DataFrame(rows)


def clv_by_gap(df, systems, curve, ref="open"):
    """Average CLV by size of the disagreement with the reference line."""
    out = []
    for s in systems:
        z = _frame(df, s, curve, ref)
        if z.empty:
            continue
        z["BIN"] = pd.cut(z["GAP"].abs(), GAP_BINS, labels=GAP_LABELS, right=False)
        g = z.groupby("BIN", observed=True).agg(games=("CLV", "size"), clv=("CLV", "mean"),
                                                 right_way=("MOVE", lambda m: np.nan))
        g["right_way"] = z.groupby("BIN", observed=True).apply(
            lambda q: (np.sign(q.loc[q["MOVE"] != 0, "MOVE"])
                       == np.sign(q.loc[q["MOVE"] != 0, "GAP"])).mean(), include_groups=False)
        g = g.reset_index().assign(system=s, clv_pts=lambda q: 100 * q["clv"])
        out.append(g[["system", "BIN", "games", "clv_pts", "right_way"]])
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def watch_list(df, systems, curve, min_gap=THRESHOLDS[0]):
    """Unsettled games where a system disagrees with the 8 a.m. line by min_gap
    or more: the ones to watch move."""
    if df is None or "SPREAD_FREEZE" not in df.columns:
        return pd.DataFrame()
    z = df[df[cmp.Y].isna() & df["SPREAD_FREEZE"].notna()].copy()
    if z.empty:
        return z
    z["P_LINE"] = spread_prob(z["SPREAD_FREEZE"], curve)
    keep = np.zeros(len(z), bool)
    for s in systems:
        g = z[cmp.PCOL[s]] - z["P_LINE"]
        z[f"GAP_{s}"] = g
        keep |= (g.abs() >= min_gap).fillna(False).to_numpy()
    return z[keep]


if __name__ == "__main__":
    c = build_curve()
    print(f"Wrote {CURVE_FILE}: {c}")
    bt = attach_backtest_lines(cmp.load_backtest())
    systems = [s for s in cmp.SYSTEMS if bt[cmp.PCOL[s]].notna().any()]
    print("Backtest, vs the opening line:")
    print(line_value(bt, systems, c).round(4).to_string(index=False))
    live = cmp.build_live(2027)
    if live is not None:
        for ref in REFS:
            print(f"Live, vs {REFS[ref][1]}:")
            print(line_value(live, cmp.present(live), c, ref).round(4).to_string(index=False))

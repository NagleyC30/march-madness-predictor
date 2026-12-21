# research/night_freeze.py — would BOB do better freezing the NIGHT BEFORE?
#
# BOB freezes at ~8 a.m. ET with ratings that include yesterday's games, by
# which time most of the line move it anticipates has already happened (see
# UPSET_SIGNALS.md, section 3). Freezing the night before would let it bet
# near the opening number, but with ratings one day staler: last night's games
# aren't in them yet.
#
# Backtest (2025 and 2026, the seasons with opening lines):
#   FRESH  BOB's usual point-in-time features (snapshot D-1 = 8 a.m. on game day)
#   NIGHT  the same model on snapshot D-2 (the night before; conservative: it
#          also misses the previous day's afternoon games)
# Each season's model is trained on earlier seasons only (fresh features, as
# live). Both are graded on accuracy/Brier and on line value against the
# opening spread.
#
# Usage:
#   python -m research.night_freeze build    # lagged PIT file (local bundles)
#   python -m research.night_freeze test

import os
import sys

import numpy as np
import pandas as pd

import fetch_data as fd
import game_model as gm
from bob_i import compare as cmp
from bob_i import info
from bob_i import line_value as lv

SEASONS = [2025, 2026]
LAG_FILE = os.path.join("data", "upset", "games_pit_night_2025_2026.csv.gz")
OUT = os.path.join("data", "upset", "night_freeze_games.csv.gz")


def build():
    fd.build_point_in_time_games(SEASONS, out_path=LAG_FILE, lag_days=2)


def predictions():
    fresh = pd.read_csv(gm.PIT_FILE)
    night = pd.read_csv(LAG_FILE)
    features = gm.get_features(gm.load_ratings())
    cols = gm.feature_columns(features)
    parts = []
    for y in SEASONS:
        m, _ = gm.train_model(fresh[fresh["YEAR"] < y], features, do_cv=False)
        i = list(m.classes_).index(1)
        f = fresh[fresh["YEAR"] == y].copy()
        f["P_FRESH"] = m.predict_proba(f[cols].values)[:, i]
        n = night[night["YEAR"] == y].copy()
        n["P_NIGHT"] = m.predict_proba(n[cols].values)[:, i]
        parts.append(f[cmp.KEY + ["NEUTRAL", gm.TARGET, "P_FRESH"]].merge(
            n[cmp.KEY + ["P_NIGHT"]], on=cmp.KEY, how="inner"))
        print(f"[{y}] {len(parts[-1]):,} games", flush=True)
    return pd.concat(parts, ignore_index=True)


def _grade(d, col):
    p, y = d[col], d[gm.TARGET]
    return {"acc": ((p >= .5) == (y == 1)).mean(), "brier": ((p - y) ** 2).mean(),
            "bits": info.log_loss_bits(p, y).mean()}


def test():
    d = predictions()
    d.round(4).to_csv(OUT, index=False)
    print("\nPrediction quality on every game (same games, same model):")
    for col, lab in (("P_FRESH", "8 a.m. ratings"), ("P_NIGHT", "night-before ratings")):
        g = _grade(d, col)
        print(f"  {lab:22s} acc {g['acc']:.2%}  Brier {g['brier']:.4f}  {g['bits']:.4f} bits")
    print(f"  mean |difference| between the two: "
          f"{100 * (d['P_FRESH'] - d['P_NIGHT']).abs().mean():.2f} pp")

    curve = lv.load_curve()
    bt = d.assign(P_BOB=d["P_FRESH"])
    x = lv.attach_backtest_lines(bt.rename(columns={gm.TARGET: cmp.Y}) if gm.TARGET != cmp.Y else bt)
    print(f"\nLine value vs the OPENING spread ({len(x):,} games with open + close):")
    rows = []
    for col, lab in (("P_FRESH", "8 a.m. ratings (not bettable at the open)"),
                     ("P_NIGHT", "night-before ratings (bettable at the open)")):
        t = lv.line_value(x.assign(P_BOB=x[col]), ["BOB"], curve, "open")
        t.insert(0, "ratings", lab)
        rows.append(t)
    t = pd.concat(rows, ignore_index=True).drop(columns=["system"])
    print(t.round(4).to_string(index=False))
    print("\nBy season (gap >= 5 pp, night-before):")
    for y in SEASONS:
        s = x[x["YEAR"] == y]
        r = lv.line_value(s.assign(P_BOB=s["P_NIGHT"]), ["BOB"], curve, "open")
        print(r.assign(season=y)[["season", "threshold", "games", "right_way", "clv_pts",
                                  "ats", "ats_units"]].round(4).to_string(index=False))
    return d, x


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"build": build, "test": test}.get(cmd, lambda: print(__doc__))()

# bob_i/avail.py — BOB-I + missing players: does BOB-B's availability data make
# BOB-I better?
#
# BOB-I already turns the ratings into a probability. This adds BOB-B's four
# home-minus-away availability numbers (bob_b/availability.py) ON TOP of it:
#
#     logit(p) = a + b * logit(P_BOB_I) + c · (availability diffs)
#
# which is still a maximum-entropy (logistic) model. Stacking on BOB-I's own
# walk-forward forecasts, instead of refitting on the raw ratings, means it needs
# no data/games_pit.csv: every input is committed to the repo. P_BOB_I for a game
# came from a model that never saw that season, so nothing leaks.
#
# Walk-forward: season Y uses coefficients fitted on earlier seasons only. BOB-I's
# out-of-sample forecasts start in 2018, so the first scored season is
# 2018 + MIN_TRAIN_SEASONS.
#
# A CONTROL is scored next to it: the same stack WITHOUT the availability columns
# (recalibration only). The players' contribution is stack minus control; without
# it, a plain recalibration gain could pass for player information.
#
# This is an experiment. It doesn't change BOB-I's live picks.
#
# Usage:
#   python -m bob_i.avail        # -> data/bob_i/avail_backtest_summary.csv,
#                                #    avail_backtest_ci.csv

import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import game_model as gm
from bob_b import model_b as mb
from bob_i import info
from bob_i import model_i as mi

SUMMARY_FILE = os.path.join(mi.OUT_DIR, "avail_backtest_summary.csv")
CI_FILE = os.path.join(mi.OUT_DIR, "avail_backtest_ci.csv")
MIN_TRAIN_SEASONS = 2
N_BOOT = 1000
BASE = "LOGIT_I"
MODELS = {"BOB-I": "P_BOB_I", "BOB-I recalibrated (control)": "P_CONTROL",
          "BOB-I + missing players": "P_BOB_IB", "BOB-B": "P_BOB_B"}


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def load_dataset():
    """BOB-I's and BOB-B's walk-forward forecasts + availability diffs, one row
    per game that has all of them."""
    games = pd.read_csv(mi.BACKTEST_FILE)
    avail = mb.build_availability(sorted(games["YEAR"].unique()))
    # a team can have two box-score rows on one date; keep one row per game
    avail = avail.drop_duplicates(["season", "team", "date"])
    ds = mb.attach_availability(games, avail).drop_duplicates(mi.KEY)
    bob_b = pd.read_csv(mb.GAMES_FILE).drop_duplicates(mi.KEY)
    ds = ds.merge(bob_b[mi.KEY + ["P_BOB_B"]], on=mi.KEY, how="inner")
    ds[BASE] = logit(ds["P_BOB_I"])
    return ds.reset_index(drop=True)


def fit_stack(train, cols):
    m = Pipeline([("scaler", StandardScaler()),
                  ("clf", LogisticRegression(C=1.0, max_iter=2000))])
    return m.fit(train[cols].to_numpy(float), train[gm.TARGET].to_numpy(int))


def walk_forward(ds):
    """Adds P_CONTROL and P_BOB_IB; only the scored seasons are returned."""
    full = [BASE] + mb.AVAIL_COLS
    parts = []
    for year in sorted(ds["YEAR"].unique())[MIN_TRAIN_SEASONS:]:
        train, test = ds[ds["YEAR"] < year], ds[ds["YEAR"] == year].copy()
        for col, cols in (("P_CONTROL", [BASE]), ("P_BOB_IB", full)):
            model = fit_stack(train, cols)
            test[col] = model.predict_proba(test[cols].to_numpy(float))[:, 1]
        parts.append(test)
    return pd.concat(parts, ignore_index=True)


def summarize(pred):
    big = pred["MISS_PROD_DIFF"].abs() >= mb.BIG_GAP
    rows = []
    for subset, g in (("all", pred), ("players missing", pred[big])):
        for season, s in [("ALL", g)] + list(g.groupby("YEAR")):
            for name, col in MODELS.items():
                rows.append({"subset": subset, "season": season, "model": name,
                             **info.scorecard(s[col], s[gm.TARGET])})
    return pd.DataFrame(rows).drop(columns="gain_bits")


def gain_ci(pred, a, b, n_boot=N_BOOT, seed=0):
    """Brier improvement of column a over column b with a 95% interval,
    resampling whole days (games on one day share ratings and news)."""
    y = pred[gm.TARGET].to_numpy(float)
    gain = (pred[b].to_numpy(float) - y) ** 2 - (pred[a].to_numpy(float) - y) ** 2
    day = pd.DataFrame({"d": pred["DATE"], "g": gain}).groupby("d")["g"].agg(["sum", "size"])
    total, size = day["sum"].to_numpy(), day["size"].to_numpy()
    pick = np.random.default_rng(seed).integers(0, len(day), (n_boot, len(day)))
    boot = total[pick].sum(1) / size[pick].sum(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"brier_gain": float(gain.mean()), "lo": float(lo), "hi": float(hi)}


def verdict(ci_vs_control, ci_vs_i, acc_new, acc_i):
    """Same spirit as BOB-B's ship rule, plus: the players themselves (stack
    minus control) must be a gain that isn't noise."""
    return bool(ci_vs_control["lo"] > 0 and ci_vs_i["brier_gain"] > 0 and acc_new >= acc_i)


def backtest():
    pred = walk_forward(load_dataset())
    summary = summarize(pred)
    big = pred[pred["MISS_PROD_DIFF"].abs() >= mb.BIG_GAP]
    cis = pd.DataFrame([
        {"subset": subset, "new": "BOB-I + missing players", "against": against,
         **gain_ci(g, "P_BOB_IB", MODELS[against])}
        for subset, g in (("all", pred), ("players missing", big))
        for against in ("BOB-I recalibrated (control)", "BOB-I", "BOB-B")])
    summary.to_csv(SUMMARY_FILE, index=False, float_format="%.6f")
    cis.to_csv(CI_FILE, index=False, float_format="%.7f")
    return pred, summary, cis


def main():
    pred, summary, cis = backtest()
    print(summary[summary["season"] == "ALL"].round(5).to_string(index=False))
    print(cis.round(6).to_string(index=False))
    acc = summary[(summary["subset"] == "all") & (summary["season"] == "ALL")] \
        .set_index("model")["acc"]
    c = cis[cis["subset"] == "all"].set_index("against")
    ok = verdict(c.loc["BOB-I recalibrated (control)"], c.loc["BOB-I"],
                 acc["BOB-I + missing players"], acc["BOB-I"])
    print("SHIP: the missing-player data improves BOB-I." if ok
          else "HOLD: not enough evidence that it improves BOB-I.")


if __name__ == "__main__":
    main()

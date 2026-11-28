# season_stats.py — Score BOB's frozen live-season predictions (pure pandas).
#
# Input: data/season/predictions_<season>.csv from bob_daily.py. Every number
# here comes from predictions frozen BEFORE tip-off, so it's an honest
# out-of-sample record, the live counterpart of the walk-forward backtest.
#
# BOB is always shown next to three baselines (a model is only interesting if it
# beats the obvious):
#   Home    pick the home team (the listed home team on a neutral court)
#   Rated   pick the team with the better Barttorvik BARTHAG rank
#   Market  pick the betting favorite (only games CBBD had a line for)

import numpy as np
import pandas as pd

import bob_daily as bd

METHODS = {"BOB": "bob_pick", "Better-rated team": "rated_pick",
           "Home team": "home", "Betting favorite": "market_pick"}
CONF_BINS = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0001]
CONF_LABELS = ["50–60%", "60–70%", "70–80%", "80–90%", "90%+"]
TYPE_LABELS = {"nonconf": "Non-conference", "conf": "Conference",
               "postseason": "Postseason", "ncaa": "NCAA tournament"}


def load(season):
    return bd.load_predictions(season)


def finals(df):
    return df[df["status"] == "final"].copy()


def record(df):
    """Per method: games, wins, accuracy. Market counts only games with a line."""
    f = finals(df)
    rows = []
    for name, col in METHODS.items():
        sub = f[f[col].notna() & (f[col].astype(str) != "")]
        n = len(sub)
        w = int((sub[col] == sub["winner"]).sum())
        rows.append({"method": name, "n": n, "wins": w,
                     "accuracy": w / n if n else np.nan})
    return pd.DataFrame(rows)


def head_to_head(df, other="Betting favorite"):
    """BOB vs one baseline on the games both picked, and how BOB does when they
    disagree (the only games where the model adds or costs anything)."""
    f = finals(df)
    col = METHODS[other]
    f = f[f[col].notna() & (f[col].astype(str) != "")]
    dis = f[f["bob_pick"] != f[col]]
    return {"n": len(f), "disagree": len(dis),
            "bob_right": int((dis["bob_pick"] == dis["winner"]).sum()),
            "other_right": int((dis[col] == dis["winner"]).sum())}


def prob_scores(df):
    """Brier score and log loss of BOB's P(home)."""
    f = finals(df)
    if f.empty:
        return {"brier": np.nan, "log_loss": np.nan}
    p = f["p_home"].astype(float).clip(1e-6, 1 - 1e-6)
    y = (f["winner"] == f["home"]).astype(float)
    return {"brier": float(((p - y) ** 2).mean()),
            "log_loss": float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())}


def by_week(df):
    """Accuracy per Monday-start week, per method (long format)."""
    f = finals(df)
    if f.empty:
        return pd.DataFrame(columns=["week", "method", "n", "accuracy"])
    d = pd.to_datetime(f["date"])
    f["week"] = (d - pd.to_timedelta(d.dt.weekday, unit="D")).dt.date.astype(str)
    rows = []
    for wk, g in f.groupby("week"):
        for name, col in METHODS.items():
            sub = g[g[col].notna() & (g[col].astype(str) != "")]
            if len(sub):
                rows.append({"week": wk, "method": name, "n": len(sub),
                             "accuracy": float((sub[col] == sub["winner"]).mean())})
    return pd.DataFrame(rows)


def calibration(df):
    """BOB's stated confidence vs how often its pick actually won."""
    f = finals(df)
    if f.empty:
        return pd.DataFrame(columns=["bucket", "n", "predicted", "actual"])
    f["bucket"] = pd.cut(f["bob_prob"].astype(float), CONF_BINS, labels=CONF_LABELS,
                         right=False)
    f["hit"] = (f["bob_pick"] == f["winner"]).astype(float)
    g = f.groupby("bucket", observed=True).agg(
        n=("hit", "size"), predicted=("bob_prob", "mean"), actual=("hit", "mean"))
    return g.reset_index()


def by_type(df):
    f = finals(df)
    if f.empty:
        return pd.DataFrame(columns=["type", "n", "accuracy"])
    f["hit"] = f["bob_pick"] == f["winner"]
    g = f.groupby("game_type").agg(n=("hit", "size"), accuracy=("hit", "mean")).reset_index()
    g["type"] = g["game_type"].map(TYPE_LABELS).fillna(g["game_type"])
    return g[["type", "n", "accuracy"]]

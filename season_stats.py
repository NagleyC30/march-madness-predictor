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

import os

import numpy as np
import pandas as pd

import bob_daily as bd

METHODS = {"BOB": "bob_pick", "Better-rated team": "rated_pick",
           "Home team": "home", "Betting favorite": "market_pick"}
# The three systems: (P(home) column, pick column) after load(). BOB-B and BOB-I
# started on 2026-12-21, so their columns are empty before that.
SYSTEMS = {"BOB": ("p_home", "bob_pick"), "BOB-B": ("p_home_b", "bob_b_pick"),
           "BOB-I": ("p_home_i", "bob_i_pick")}
SHADOW_FILES = {"BOB-B": ("b", ["p_home_b", "bob_b_pick"]),
                "BOB-I": ("i", ["p_home_i", "bob_i_pick", "tier", "bet_team", "bet_price"])}
ALL_METHODS = {**{s: cols[1] for s, cols in SYSTEMS.items()},
               **{m: c for m, c in METHODS.items() if m != "BOB"}}
CONF_BINS = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0001]
CONF_LABELS = ["50–60%", "60–70%", "70–80%", "80–90%", "90%+"]
TYPE_LABELS = {"nonconf": "Non-conference", "conf": "Conference",
               "postseason": "Postseason", "ncaa": "NCAA tournament"}


def load(season):
    """BOB's frozen predictions with BOB-B's and BOB-I's joined on by game_id.
    A system with no file yet gets empty columns."""
    return attach_systems(bd.load_predictions(season), season)


def shadow_file(system, season):
    return os.path.join(bd.SEASON_DIR, f"predictions_{SHADOW_FILES[system][0]}_{season}.csv")


def attach_systems(df, season):
    out = df.copy()
    for system, (_, cols) in SHADOW_FILES.items():
        path = shadow_file(system, season)
        if os.path.exists(path):
            s = pd.read_csv(path).drop_duplicates("game_id").set_index("game_id")
            for c in cols:
                out[c] = out["game_id"].map(s[c])
        else:
            for c in cols:
                out[c] = np.nan
    return out


def common_games(df):
    """Only the games all three systems predicted, so nobody is graded on an
    easier set."""
    m = pd.Series(True, index=df.index)
    for p_col, _ in SYSTEMS.values():
        m &= df[p_col].notna() if p_col in df else False
    return df[m]


def finals(df):
    return df[df["status"] == "final"].copy()


def record(df, methods=METHODS):
    """Per method: games, wins, accuracy. Market counts only games with a line."""
    f = finals(df)
    rows = []
    for name, col in methods.items():
        sub = f[f[col].notna() & (f[col].astype(str) != "")]
        n = len(sub)
        w = int((sub[col] == sub["winner"]).sum())
        rows.append({"method": name, "n": n, "wins": w,
                     "accuracy": w / n if n else np.nan})
    return pd.DataFrame(rows)


def head_to_head(df, other="Betting favorite", system="BOB"):
    """One system vs one baseline on the games both picked, and how it does when they
    disagree (the only games where the model adds or costs anything)."""
    f = finals(df)
    col, pick = METHODS[other], SYSTEMS[system][1]
    f = f[f[col].notna() & (f[col].astype(str) != "") & f[pick].notna()]
    dis = f[f[pick] != f[col]]
    return {"n": len(f), "disagree": len(dis),
            "bob_right": int((dis[pick] == dis["winner"]).sum()),
            "other_right": int((dis[col] == dis["winner"]).sum())}


def prob_scores(df, system="BOB"):
    """Brier score and log loss of one system's P(home)."""
    f = finals(df)
    p_col = SYSTEMS[system][0]
    f = f[f[p_col].notna()]
    if f.empty:
        return {"brier": np.nan, "log_loss": np.nan}
    p = f[p_col].astype(float).clip(1e-6, 1 - 1e-6)
    y = (f["winner"] == f["home"]).astype(float)
    return {"brier": float(((p - y) ** 2).mean()),
            "log_loss": float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())}


def by_week(df, methods=METHODS):
    """Accuracy per Monday-start week, per method (long format)."""
    f = finals(df)
    if f.empty:
        return pd.DataFrame(columns=["week", "method", "n", "accuracy"])
    d = pd.to_datetime(f["date"])
    f["week"] = (d - pd.to_timedelta(d.dt.weekday, unit="D")).dt.date.astype(str)
    rows = []
    for wk, g in f.groupby("week"):
        for name, col in methods.items():
            sub = g[g[col].notna() & (g[col].astype(str) != "")]
            if len(sub):
                rows.append({"week": wk, "method": name, "n": len(sub),
                             "accuracy": float((sub[col] == sub["winner"]).mean())})
    return pd.DataFrame(rows)


def calibration(df, system="BOB"):
    """A system's stated confidence vs how often its pick actually won."""
    p_col, pick = SYSTEMS[system]
    f = finals(df)
    f = f[f[p_col].notna()].copy()
    if f.empty:
        return pd.DataFrame(columns=["bucket", "n", "predicted", "actual"])
    p = f[p_col].astype(float)
    f["conf"] = np.maximum(p, 1 - p)
    f["bucket"] = pd.cut(f["conf"], CONF_BINS, labels=CONF_LABELS,
                         right=False)
    f["hit"] = (f[pick] == f["winner"]).astype(float)
    g = f.groupby("bucket", observed=True).agg(
        n=("hit", "size"), predicted=("conf", "mean"), actual=("hit", "mean"))
    return g.reset_index()


def by_type(df):
    """Games and each system's accuracy per game type (empty if it has none)."""
    f = finals(df)
    rows = []
    for t, g in f.groupby("game_type"):
        rows.append({"type": TYPE_LABELS.get(t, t), "n": len(g),
                     **{s: _hit_rate(g, pick) for s, (_, pick) in SYSTEMS.items()}})
    return pd.DataFrame(rows, columns=["type", "n", *SYSTEMS])


def _hit_rate(g, pick):
    g = g[g[pick].notna()] if pick in g else g.iloc[0:0]
    return float((g[pick] == g["winner"]).mean()) if len(g) else np.nan


def side_by_side(df):
    """The headline table: each system's record, accuracy and Brier score on
    the finished games in df that it predicted."""
    f = finals(df)
    rows = []
    for s, (p_col, pick) in SYSTEMS.items():
        g = f[f[p_col].notna()]
        w = int((g[pick] == g["winner"]).sum())
        rows.append({"system": s, "n": len(g), "wins": w,
                     "accuracy": w / len(g) if len(g) else np.nan,
                     **prob_scores(g, s)})
    return pd.DataFrame(rows)

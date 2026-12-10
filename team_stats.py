# team_stats.py — BOB's record by team and by conference (pure pandas).
#
# Two sources, put into one shape so every function works on either:
#   live      data/season/predictions_<season>.csv (bob_daily.py): this season,
#             frozen before tip-off
#   history   data/game_backtest_pit_games.csv (backtest_pit.py): past seasons,
#             walk-forward with point-in-time ratings, the same honest method as
#             the 2018–26 headline number
#
# Common shape: season, date, home, away, p_home, bob_pick, winner, market_pick
# (market_pick is empty for history: there are no lines for past regular seasons).
#
# A team's record is how often BOB's pick was right in that team's games. A
# conference has two records: "all games" (any game with a member, counted once
# per conference) and "conference games" (both teams in it). Membership is by
# season, from ratings.csv, so realignment is handled.

import os

import numpy as np
import pandas as pd

HISTORY_FILE = os.path.join("data", "game_backtest_pit_games.csv")
WINDOWS = (3, 5, 10)
COLS = ["season", "date", "home", "away", "p_home", "bob_pick", "winner", "market_pick"]


def from_live(df):
    """Settled live predictions in the common shape."""
    if df is None or df.empty:
        return pd.DataFrame(columns=COLS)
    f = df[df["status"] == "final"].copy()
    f["season"] = f["season"].astype(int)
    f["p_home"] = f["p_home"].astype(float)
    f["market_pick"] = f["market_pick"].fillna("").astype(str)
    return f[COLS].reset_index(drop=True)


def load_history(path=None):
    """Past seasons' point-in-time backtest in the common shape (empty frame if
    backtest_pit.py hasn't written the file yet)."""
    path = path or HISTORY_FILE
    if not os.path.exists(path):
        return pd.DataFrame(columns=COLS)
    return from_history(pd.read_csv(path))


def from_history(h):
    p = h["P_HOME"].astype(float)
    home_win = h["HOME_WIN"].astype(int) == 1
    return pd.DataFrame({
        "season": h["YEAR"].astype(int),
        "date": h["DATE"].astype(str),
        "home": h["HOME"], "away": h["AWAY"],
        "p_home": p,
        "bob_pick": np.where(p >= 0.5, h["HOME"], h["AWAY"]),
        "winner": np.where(home_win, h["HOME"], h["AWAY"]),
        "market_pick": "",
    })[COLS]


def add_conferences(games, ratings):
    """Attach home_conf / away_conf for each game's season ('' if unknown)."""
    conf = ratings[["YEAR", "TEAM", "CONF"]].rename(columns={"YEAR": "season"})
    g = games.merge(conf.rename(columns={"TEAM": "home", "CONF": "home_conf"}),
                    on=["season", "home"], how="left")
    g = g.merge(conf.rename(columns={"TEAM": "away", "CONF": "away_conf"}),
                on=["season", "away"], how="left")
    g[["home_conf", "away_conf"]] = g[["home_conf", "away_conf"]].fillna("")
    return g


def _summary(g, team=None):
    n = len(g)
    right = int((g["bob_pick"] == g["winner"]).sum())
    out = {"n": n, "right": right, "wrong": n - right,
           "accuracy": right / n if n else np.nan}
    if team is not None:
        # BOB's projected W–L for the team (its picks) next to the real one.
        out["picked_w"] = int((g["bob_pick"] == team).sum())
        out["actual_w"] = int((g["winner"] == team).sum())
    mk = g[g["market_pick"].astype(str) != ""]
    out["market_n"] = len(mk)
    out["market_accuracy"] = (float((mk["market_pick"] == mk["winner"]).mean())
                              if len(mk) else np.nan)
    return out


def team_games(games, team):
    return games[(games["home"] == team) | (games["away"] == team)]


def prior_seasons(current, k):
    """The k seasons before `current`, e.g. prior_seasons(2027, 3) -> [2024, 2025, 2026]."""
    return list(range(current - k, current))


def periods(live, history, current):
    """Ordered (label, games frame or None) for this season and each window.
    A window is None when the backtest doesn't cover all of its seasons."""
    have = set(history["season"].unique())
    out = [("This season", live[live["season"] == current])]
    for k in WINDOWS:
        yrs = prior_seasons(current, k)
        ok = set(yrs) <= have
        out.append((f"Previous {k} seasons ({_span(yrs)})",
                    history[history["season"].isin(yrs)] if ok else None))
    return out


def _span(yrs):
    def lab(y):
        return f"{y - 1}–{str(y)[-2:]}"
    return lab(yrs[0]) if len(yrs) == 1 else f"{lab(yrs[0])} to {lab(yrs[-1])}"


def team_record(live, history, team, current):
    """One row per period: BOB's record in `team`'s games. Unavailable windows
    have available=False and empty numbers."""
    rows = []
    for label, g in periods(live, history, current):
        if g is None:
            rows.append({"period": label, "available": False})
            continue
        rows.append({"period": label, "available": True,
                     **_summary(team_games(g, team), team)})
    return pd.DataFrame(rows)


def conference_table(games):
    """Per conference: BOB's record on every game with a member (counted once)
    and on conference games only (both teams members). `games` must carry
    home_conf / away_conf (add_conferences)."""
    confs = sorted((set(games["home_conf"]) | set(games["away_conf"])) - {""})
    rows = []
    for c in confs:
        hc, ac = games["home_conf"] == c, games["away_conf"] == c
        a = _summary(games[hc | ac])
        cg = _summary(games[hc & ac])
        rows.append({"conference": c,
                     "all_n": a["n"], "all_right": a["right"], "all_acc": a["accuracy"],
                     "all_market_acc": a["market_accuracy"],
                     "conf_n": cg["n"], "conf_right": cg["right"],
                     "conf_acc": cg["accuracy"]})
    cols = ["conference", "all_n", "all_right", "all_acc", "all_market_acc",
            "conf_n", "conf_right", "conf_acc"]
    return pd.DataFrame(rows, columns=cols).sort_values(
        "all_acc", ascending=False, na_position="last").reset_index(drop=True)

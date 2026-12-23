# site_stats.py — small pure calculations for the site's extras: upset alerts,
# the status line, contest streaks and badges, and the missing-player list.

from datetime import datetime

import numpy as np
import pandas as pd

import bob_daily as bd
import cbbd
import season_stats as ss

# An alert: an underdog that the systems, on average, give at least this much
# better a chance than the betting line does.
ALERT_GAP = 0.08


# ──────────────────────────────────────────────────────────────
# UPSET ALERTS
# ──────────────────────────────────────────────────────────────

def market_prob_home(df):
    """The betting line's P(home) with the bookmaker's cut removed (NaN without
    both moneylines)."""
    return pd.Series([bd._implied_home(h, a) for h, a in
                      zip(pd.to_numeric(df["ml_home"], errors="coerce"),
                          pd.to_numeric(df["ml_away"], errors="coerce"))],
                     index=df.index, dtype=float)


def upset_alerts(df, gap=ALERT_GAP):
    """Games where the systems like the underdog more than the market does,
    biggest disagreement first. `won` is None until the game is final."""
    cols = ["game_id", "date", "underdog", "favorite", "market_prob", "system_prob",
            "gap", "pickers", "won"]
    if df.empty:
        return pd.DataFrame(columns=cols)
    mkt = market_prob_home(df)
    probs = pd.DataFrame({s: pd.to_numeric(df[c], errors="coerce")
                          for s, (c, _) in ss.SYSTEMS.items()})
    rows = []
    for i, r in df.iterrows():
        m, p = mkt[i], probs.loc[i].dropna()
        if pd.isna(m) or m == 0.5 or p.empty:
            continue
        home_dog = m < 0.5
        dog, fav = (r["home"], r["away"]) if home_dog else (r["away"], r["home"])
        dog_m = m if home_dog else 1 - m
        dog_p = p if home_dog else 1 - p
        if dog_p.mean() - dog_m < gap:
            continue
        rows.append([r["game_id"], r["date"], dog, fav, dog_m, dog_p.mean(),
                     dog_p.mean() - dog_m, [s for s in dog_p.index if dog_p[s] > 0.5],
                     r["winner"] == dog if r["status"] == "final" else None])
    return pd.DataFrame(rows, columns=cols).sort_values("gap", ascending=False,
                                                        ignore_index=True)


def alert_record(alerts):
    """How past alerts did: won, and what the market and the systems expected."""
    f = alerts[alerts["won"].notna()]
    return {"n": len(f), "won": int(f["won"].astype(bool).sum()),
            "market": float(f["market_prob"].sum()), "systems": float(f["system_prob"].sum())}


# ──────────────────────────────────────────────────────────────
# STATUS LINE
# ──────────────────────────────────────────────────────────────

def _clock(iso, today):
    t = datetime.fromisoformat(iso).astimezone(cbbd.ET)
    s = f"{t:%I:%M %p}".lstrip("0").replace("AM", "a.m.").replace("PM", "p.m.")
    return s if t.date() == today else f"{s} on {t:%b} {t.day}"


def status_line(df, today, stamp=None, last_run=None):
    """(level, text) for the top of the home page: 'ok', 'wait' or 'warn'."""
    t = df[df["date"] == today.isoformat()] if not df.empty else df
    age = bd.ratings_age_days((stamp or {}).get("as_of"), today)
    if age is None:
        rated = "ratings of unknown date"
    else:
        rated = {0: "today's ratings", 1: "yesterday's ratings"}.get(
            age, f"ratings from {age} days ago")
    ran = f" Last check: {_clock(last_run, today)} ET." if last_run else ""
    if not t.empty:
        first = min(t["frozen_utc"].astype(str))
        used = {bd.ratings_age_days(x, today) for x in t["ratings_as_of"]}
        fresh = used == {0}
        text = (f"Today's {len(t)} pick{'s' if len(t) != 1 else ''} "
                f"{'were' if len(t) != 1 else 'was'} made from {_clock(first, today)} ET with "
                + ("today's ratings." if fresh else "ratings from an earlier day."))
        return ("ok" if fresh else "warn"), text
    if age is None or age > bd.MAX_RATINGS_AGE_DAYS:
        return "warn", (f"No picks today: the job only has {rated}, too old to use. "
                        "The PC's morning refresh hasn't arrived." + ran)
    return "wait", f"No picks for today yet, or no games today. The site has {rated}." + ran


# ──────────────────────────────────────────────────────────────
# MISSING PLAYERS
# ──────────────────────────────────────────────────────────────

def missing_players(games, players):
    """One row per player BOB-B counted as out in these games. The names are the
    ones frozen with the pick; minutes and share come from players.csv."""
    cols = ["game_id", "team", "opponent", "player", "missed", "mpg", "share",
            "p_bob", "p_bob_b"]
    worth = {(p["team"], p["name"]): p for p in players.to_dict("records")}
    rows = []
    for g in games.to_dict("records"):
        for side, other in (("home", "away"), ("away", "home")):
            names = g.get(f"{side}_missing")
            if not isinstance(names, str):
                continue
            for item in filter(None, names.split("; ")):
                name, _, streak = item.rpartition(" (")
                w = worth.get((g[side], name), {})
                flip = (lambda p: p) if side == "home" else (lambda p: 1 - p)
                rows.append([g["game_id"], g[side], g[other], name, int(streak.rstrip(")")),
                             w.get("mpg", np.nan), w.get("prod_share", np.nan),
                             flip(g["p_home"]), flip(g["p_home_b"])])
    return pd.DataFrame(rows, columns=cols).sort_values("share", ascending=False,
                                                        ignore_index=True)


# ──────────────────────────────────────────────────────────────
# CONTEST STREAKS + BADGES
# ──────────────────────────────────────────────────────────────

BOB_PICKS = ["model_pick", "bob_b_pick", "bob_i_pick"]


def streaks(board):
    """(current, best) run of correct picks, in tip-off order."""
    f = board[board["state"] == "final"].sort_values(["lock_at", "game_id"])
    now = best = 0
    for ok in f["user_correct"]:
        now = now + 1 if ok else 0
        best = max(best, now)
    return now, best


def badges(board, market=None):
    """Every badge as {icon, name, how, times}. `market` maps game_id to the
    betting favorite."""
    f = board[board["state"] == "final"]
    right = f[f["user_correct"].astype(bool)]
    all_three = right[BOB_PICKS].notna().all(axis=1) & \
        right[BOB_PICKS].ne(right["winner"], axis=0).all(axis=1)
    fav = right["game_id"].map(market or {})
    perfect = beat = 0
    for _, wk in board[board["state"] != "void"].groupby("slate_id"):
        if not (wk["state"] == "final").all():
            continue                       # missed or unfinished games: no weekly badge
        w = int(wk["user_correct"].sum())
        perfect += w == len(wk) and len(wk) >= 5
        full = [c for c in BOB_PICKS if wk[c].notna().all()]
        beat += len(full) == 3 and all(w > (wk[c] == wk["winner"]).sum() for c in full)
    best = streaks(board)[1]
    return [
        {"icon": "🐶", "name": "Upset caller", "how": "Pick an underdog that wins",
         "times": int((fav.notna() & (fav != right["winner"])).sum())},
        {"icon": "🧠", "name": "Beat all three BOBs",
         "how": "Be right on a game all three BOBs got wrong", "times": int(all_three.sum())},
        {"icon": "🔥", "name": "Heat check", "how": "Get 5 in a row right",
         "times": int(best >= 5)},
        {"icon": "👑", "name": "Week winner",
         "how": "Pick every game in a week and beat all three BOBs", "times": int(beat)},
        {"icon": "💯", "name": "Perfect week", "how": "Get every game in a week right",
         "times": int(perfect)},
    ]

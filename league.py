# league.py — the family league: who a visitor is, and the standings.
#
# Invite-only. People sign in with Google (Streamlit's st.login; setup in
# LEAGUE.md) and can play only if the owner put their address on the guest list
# (contest.load_members). The owner is whoever signs in with the secret
# [league] owner_email, or with the older owner password. Everyone plays the same
# weekly slate and March bracket, each against their own hidden picks.
#
# Fairness: standings count every slate game finished since the league began (the
# first invite), and a game you didn't pick is a miss, so everyone and all three
# BOBs are measured on the same games.

from datetime import datetime
from typing import NamedTuple, Optional

import pandas as pd

import contest as ct
import slate_contest as sc


class Player(NamedTuple):
    id: str
    name: str
    owner: bool = False


def identify(email, verified, owner_email, members) -> Optional[Player]:
    """Who a signed-in Google account is, or None if it isn't invited. An address
    Google hasn't verified is nobody."""
    email = str(email or "").strip().lower()
    if not email or verified is not True:
        return None
    if owner_email and email == str(owner_email).strip().lower():
        return Player(ct.OWNER, "Owner", True)
    m = members[members["active"] & (members["email"] == email)]
    return None if m.empty else Player(m.iloc[0]["player"], m.iloc[0]["name"])


def names(members, owner_name="Owner"):
    """player id -> display name, current members only."""
    m = members[members["active"]]
    return {ct.OWNER: owner_name, **dict(zip(m["player"], m["name"]))}


def valid_picks(slates, picks):
    """Everyone's slate picks that beat the tip-off: player, game_id, user_pick, points."""
    lock = {g: sc.lock_time(d, t) for g, d, t in
            zip(slates["game_id"], slates["date"], slates["tip_et"])}
    ok = [g in lock and bool(c) and datetime.fromisoformat(c) < lock[g]
          for g, c in zip(picks["slate_game_id"], picks["created_utc"])]
    p = picks[pd.Series(ok, index=picks.index, dtype=bool)]
    return p[["player", "slate_game_id", "user_pick", "points"]].rename(columns={"slate_game_id": "game_id"})


def weeks_over(slates, results):
    """Slates in which every game is decided (final or called off)."""
    over = slates["game_id"].isin(results["game_id"])
    return set(over.groupby(slates["slate_id"]).all().loc[lambda s: s].index)


def finished_games(slates, results, bobs, since):
    """Slate games with a winner, from the day the league began."""
    f = slates.merge(results[results["result_status"] == "final"], on="game_id")
    f = f[f["date"] >= since]
    return f.merge(bobs, on="game_id", how="left") if len(f) else f


def standings(finished, picks, who, over=(), bob_points=None):
    """One row per player and BOB, best first: right, games, picked, accuracy and
    weeks won (most right in a week in ``over``; a tie counts for everyone tied).
    With ``bob_points`` (slate_contest.bob_points) it's the confidence game: the
    same table led by points, which also decide the weeks. A pick with no points
    scores none."""
    won = dict(zip(finished["game_id"], finished["result_winner"]))
    week = dict(zip(finished["game_id"], finished["slate_id"]))
    calls = {name: dict(zip(p["game_id"], p["user_pick"]))
             for pid, name in who.items() for p in [picks[picks["player"] == pid]]}
    calls.update({s: dict(zip(finished["game_id"], finished[c]))
                  for s, (c, _) in sc.SYSTEMS.items() if c in finished})
    worth = {}
    if bob_points is not None:
        worth = {name: dict(zip(p["game_id"], p["points"].fillna(0).astype(int)))
                 for pid, name in who.items() for p in [picks[picks["player"] == pid]]}
        worth.update({s: dict(zip(bob_points["game_id"], bob_points[s].fillna(0).astype(int)))
                      for s in sc.SYSTEMS})
    rows, by_week = [], {}
    for name, c in calls.items():
        mine = {g: t for g, t in c.items() if g in won and isinstance(t, str)}
        right = [g for g, t in mine.items() if t == won[g]]
        for g in right:
            by_week.setdefault(week[g], {}).setdefault(name, 0)
            by_week[week[g]][name] += worth[name].get(g, 0) if worth else 1
        points = {"Points": sum(worth[name].get(g, 0) for g in right)} if worth else {}
        rows.append({"Player": name, **points, "Right": len(right), "Games": len(won), "Picked": len(mine),
                     "Accuracy": 100 * len(right) / len(mine) if mine else None})
    top = [n for s, w in by_week.items() if s in over for n, k in w.items() if k and k == max(w.values())]
    t = pd.DataFrame(rows)
    t["Weeks won"] = t["Player"].map(top.count)
    return t.sort_values(["Points", "Right", "Accuracy"] if worth else ["Right", "Accuracy"], ascending=False, na_position="last",
                         kind="stable").reset_index(drop=True)

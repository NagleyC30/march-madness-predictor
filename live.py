# live.py — tonight's games: BOB's frozen picks joined to CBBD's live scoreboard.
#
# One GET /scoreboard returns every game's score. It's for watching only: nothing
# here is saved, and records still come from the daily job's official finals.
# Pure functions; the page (bob_pages/live_page.py) does the fetching.

from datetime import datetime, timedelta

import pandas as pd

import cbbd
import season_stats as ss

NIGHT_ENDS = 5                    # a "night" runs until 5 a.m. ET, for late West Coast games
EARLY = timedelta(minutes=10)     # start asking for scores this long before the first tip
LONGEST = timedelta(hours=4)      # a game still "live" after this is a stuck feed


def night(now):
    """The date whose games to show."""
    return (now.astimezone(cbbd.ET) - timedelta(hours=NIGHT_ENDS)).date()


def clock(period, left):
    """'1st 12:04', 'Halftime', '2nd 0:31', 'OT 2:10'."""
    if not period:
        return "Live"
    period, left = int(period), str(left or "").strip()
    over = left.replace("0", "").strip(":.") == ""        # '', '0:00' or '00:00'
    name = {1: "1st", 2: "2nd", 3: "OT"}.get(period, f"{period - 2}OT")
    if over and left:
        return "Halftime" if period == 1 else f"End of {name}"
    return f"{name} {left}".strip()


def board(games, scores):
    """``games`` (season_stats rows for one night) with each one's live state:
    state (live | soon | final | off), home_now, away_now, clock and leader (None
    while tied or unstarted). A game the scoreboard lacks stays 'soon'."""
    by_id = {f"cbbd:{s.get('id')}": s for s in scores or []}
    rows = []
    for gid, home, away in zip(games["game_id"], games["home"], games["away"]):
        s = by_id.get(gid) or {}
        h, a = ((s.get(k) or {}).get("points") for k in ("homeTeam", "awayTeam"))
        state = {"in_progress": "live", "final": "final", "postponed": "off",
                 "cancelled": "off", "canceled": "off"}.get(s.get("status"), "soon")
        if state in ("live", "final") and (h is None or a is None):
            state = "soon"
        on = state in ("live", "final")
        rows.append({
            "state": state, "home_now": int(h) if on else None, "away_now": int(a) if on else None,
            "clock": {"live": clock(s.get("period"), s.get("clock")), "final": "Final",
                      "off": "Postponed"}.get(state, ""),
            "leader": None if not on or h == a else home if h > a else away})
    return games.reset_index(drop=True).join(
        pd.DataFrame(rows, columns=["state", "home_now", "away_now", "clock", "leader"],
                     dtype=object))              # object: a missing score stays None, never NaN


def _start(g):
    try:
        return datetime.fromisoformat(g.start_utc) if g.tip_et else None
    except (TypeError, ValueError):
        return None


def on_now(games, now):
    """Whether any game could be under way, by the schedule. A game with no listed
    time counts as possible from noon ET."""
    for g in games.itertuples():
        start = _start(g) or datetime.combine(
            datetime.fromisoformat(g.date), datetime.min.time(), cbbd.ET) + timedelta(hours=12)
        length = LONGEST if _start(g) else timedelta(hours=17)
        if start - EARLY <= now <= start + length:
            return True
    return False


def has_started(games, now):
    """Whether there could be any score to ask for yet."""
    starts = [_start(g) for g in games.itertuples()]
    return any(s is None or now >= s - EARLY for s in starts)


def mark(team, g):
    """How a pick is doing: '🟢' ahead, '🔴' behind, '🟡' tied, '✅'/'❌' once final."""
    if g.state == "final":
        return "✅" if team == g.leader else "❌"
    if g.state != "live":
        return ""
    return "🟡" if not g.leader else "🟢" if team == g.leader else "🔴"


def tally(calls, b):
    """calls = {game_id: team} -> counts of right, wrong, ahead, behind, tied."""
    names = {"✅": "right", "❌": "wrong", "🟢": "ahead", "🔴": "behind", "🟡": "tied"}
    out = dict.fromkeys(names.values(), 0)
    for g in b.itertuples():
        team = calls.get(g.game_id)
        m = mark(team, g) if isinstance(team, str) else ""
        if m:
            out[names[m]] += 1
    return out


def bob_calls(b, hidden):
    """system -> {game_id: pick}, leaving out picks that must stay hidden."""
    seen = b[~b["game_id"].isin(hidden)]
    return {s: dict(zip(seen["game_id"], seen[pick])) for s, (_, pick) in ss.SYSTEMS.items()}

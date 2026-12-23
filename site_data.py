# site_data.py — everything the site shows around the picks (nothing here feeds a
# model or touches a frozen pick).
#
# Runs last in the daily job. Each section is independent: if one CBBD call
# fails, the others still refresh and the site keeps yesterday's file.
#
#   data/live/teams.csv        logo + colours per team (written when they change)
#   data/live/tv.csv           TV channel / stream for today and the next 8 days
#   data/live/polls.csv        this week's AP Top 25
#   data/live/explorer.csv     one row per team: record, efficiency, style, 7- and
#                              30-day movement, record against the spread
#   data/live/net_history.csv  every team's CBBD net rating by day (append-only)
#   data/live/players.csv      rotation players and what each is worth (from the
#                              box scores BOB-B already uses)
#   data/live/status.json      when the job last ran
#   data/slates/cards/<slate>.json   extra facts for untipped contest games
#   data/pregame/<YYYY-MM>.csv  CBBD's pregame features, one row per team per game:
#                              an archive for testing new model inputs next summer
#
# The archive keeps CBBD's `origin`: "captured" rows were recorded before tip-off
# (from Dec 13, 2026); "replay" rows were rebuilt later, so
# treat them with more suspicion in a backtest.
#
# About 10 CBBD calls a run, plus one per untipped contest game.
#
# Usage:  python site_data.py [--date YYYY-MM-DD]

import argparse
import json
import os
import time
from datetime import date, datetime, timedelta, timezone

import pandas as pd

import bob_daily as bd
import cbbd
import game_model as gm
import slate_contest as sc

LIVE_DIR = os.path.join("data", "live")
PREGAME_DIR = os.path.join("data", "pregame")
CARDS_SUBDIR = "cards"
TV_DAYS_AHEAD = 8
REFETCH_DAYS = 2                 # recent days can gain rows after we first ask
MAX_BACKFILL_DAYS = 200
PAUSE_S = 0.5                    # between calls in a loop: CBBD refuses bursts (429)


def _dig(d, *path):
    """d[path[0]][path[1]]..., or None as soon as anything is missing."""
    for k in path:
        d = d.get(k) if isinstance(d, dict) else None
    return d


def _round(x, n=1):
    return None if x is None else round(float(x), n)


def _write(df, name):
    os.makedirs(LIVE_DIR, exist_ok=True)
    df.to_csv(os.path.join(LIVE_DIR, name), index=False)


def _season_start(season):
    return date(season - 1, 11, 1)


# ──────────────────────────────────────────────────────────────
# PURE: CBBD JSON -> tables  (tested in test_site_data.py)
# ──────────────────────────────────────────────────────────────

def _hex(c):
    c = str(c or "").strip().lstrip("#")
    ok = len(c) == 6 and all(x in "0123456789abcdefABCDEF" for x in c)
    return f"#{c.lower()}" if ok else ""


def teams_table(raw, match):
    rows = []
    for t in raw or []:
        name = match(t.get("school"))
        if name is None:
            continue
        logo = next((u for u in t.get("logos") or []
                     if "/cbb-logos/64/" in u and u.startswith("https://")), "")
        rows.append({"team": name, "cbbd_id": t.get("id"), "logo": logo,
                     "color": _hex(t.get("primaryColor")),
                     "color2": _hex(t.get("secondaryColor"))})
    cols = ["team", "cbbd_id", "logo", "color", "color2"]
    return pd.DataFrame(rows, columns=cols).drop_duplicates("team").sort_values("team")


def tv_table(raw):
    rows = [{"game_id": f"cbbd:{g['gameId']}",
             "tv": " / ".join(dict.fromkeys(
                 b["broadcastName"] for b in g.get("broadcasts") or [] if b.get("broadcastName")))}
            for g in raw or []]
    t = pd.DataFrame(rows, columns=["game_id", "tv"])
    return t[t["tv"] != ""].drop_duplicates("game_id").sort_values("game_id")


def polls_table(raw, match):
    ap = [r for r in raw or [] if r.get("pollType") == "AP Top 25" and r.get("ranking")]
    cols = ["poll_date", "rank", "team"]
    if not ap:
        return pd.DataFrame(columns=cols)
    last = max(r["pollDate"] for r in ap)
    rows = [{"poll_date": last[:10], "rank": int(r["ranking"]), "team": match(r["team"])}
            for r in ap if r["pollDate"] == last]
    return pd.DataFrame(rows, columns=cols).dropna(subset=["team"]).sort_values("rank")


def net_rows(raw, match):
    rows = [{"date": r["date"], "team": match(r["team"]), "net": _round(r["netRating"])}
            for r in raw or [] if r.get("netRating") is not None]
    return pd.DataFrame(rows, columns=["date", "team", "net"]).dropna().sort_values("team")


def explorer_table(board, ratings, ats, match, confs):
    """Leaderboard + today's ratings + record against the spread, by team."""
    move = {r["teamId"]: r for r in ratings or []}
    cover = {r["teamId"]: r for r in ats or []}
    rows = []
    for r in board or []:
        name = match(r.get("team"))
        games = _dig(r, "record", "games") or 0
        if name is None or not games:
            continue
        m, a = move.get(r["teamId"], {}), cover.get(r["teamId"], {})
        off, opp = r.get("teamStats") or {}, r.get("opponentStats") or {}

        def per_game(k):
            v = _dig(off, "points", k)
            return None if v is None else round(v / games, 1)
        rows.append({
            "team": name, "conf": confs.get(name, ""), "games": games,
            "wins": _dig(r, "record", "wins"), "losses": _dig(r, "record", "losses"),
            "net": _round(_dig(r, "adjustedEfficiency", "netRating")),
            "net_rank": _dig(r, "adjustedEfficiency", "rankings", "net"),
            "offense": _round(_dig(r, "adjustedEfficiency", "offensiveRating")),
            "defense": _round(_dig(r, "adjustedEfficiency", "defensiveRating")),
            "change_7": _round(_dig(m, "netRatingChange", "sevenDays")),
            "change_30": _round(_dig(m, "netRatingChange", "thirtyDays")),
            "pace": _round(_dig(r, "summary", "pace")),
            "efg": _round(off.get("effectiveFieldGoalPct")),
            "opp_efg": _round(opp.get("effectiveFieldGoalPct")),
            "three_rate": _round(_dig(r, "shotProfile", "distribution", "threeRate")),
            "three_pct": _round(_dig(r, "shotProfile", "threePointJumper", "pct")),
            "off_reb": _round(off.get("offensiveReboundPct")),
            "points": per_game("total"), "paint": per_game("inPaint"),
            "fast_break": per_game("fastBreak"),
            "ats_w": a.get("atsWins"), "ats_l": a.get("atsLosses"),
            "ats_p": a.get("atsPushes"), "cover_margin": _round(a.get("avgCoverMargin")),
        })
    return pd.DataFrame(rows).sort_values("team") if rows else pd.DataFrame()


def _side_card(p, side):
    a = _dig(p, "analysis", side) or {}
    shots = {b.get("key"): b for b in _dig(a, "shooting", "buckets") or []}

    def wl(k):
        r = a.get(k) or {}
        return f"{r['wins']}–{r['losses']}" if r.get("games") else ""
    top = (_dig(a, "leaders", "scorers") or [None])[0]
    return {
        "poll_rank": _dig(p, "game", side, "rank"),
        "record": wl("overall"), "conf_record": wl("conference"),
        "at_rim_pct": _round(_dig(shots, "at_rim", "fieldGoalPct")),
        "three_pct": _round(_dig(shots, "three_point_jumper", "fieldGoalPct")),
        "three_share": _round(_dig(shots, "three_point_jumper", "attemptPct")),
        "top_scorer": "" if not top else f"{top['name']} ({top['pointsPerGame']:.1f})",
    }


def matchup_card(p, home, away):
    """One /games/{id}/preview -> the few facts a contest card shows. The betting
    line is left out on purpose: the contest is about your own read."""
    h_id = _dig(p, "game", "home", "teamId")
    names = {h_id: home, _dig(p, "game", "away", "teamId"): away}
    s = _dig(p, "analysis", "series") or {}
    meetings = [{"date": m["basketballDate"], "winner": names.get(m.get("winnerId")),
                 "score": "–".join(str(x) for x in sorted(
                     (m["team1Score"], m["team2Score"]), reverse=True))}
                for m in s.get("meetings") or []
                if m.get("team1Score") is not None and m.get("team2Score") is not None
                and names.get(m.get("winnerId"))]
    # team1 / team2 aren't named in the series block, only in its meetings
    first = (s.get("meetings") or [{}])[0].get("team1Id")
    series = None
    if s and not s.get("meetings"):
        series = {"home": 0, "away": 0}                  # they've never met
    elif first is not None and first in names:
        w1, w2 = s.get("team1Wins") or 0, s.get("team2Wins") or 0
        series = {"home": w1 if first == h_id else w2, "away": w2 if first == h_id else w1}
    v = _dig(p, "game", "venue") or {}
    return {"tv": " / ".join(b["name"] for b in _dig(p, "analysis", "broadcasts") or []
                             if b.get("name")),
            "venue": ", ".join(x for x in (v.get("name"), v.get("city"), v.get("state")) if x),
            "home": _side_card(p, "home"), "away": _side_card(p, "away"),
            "series": series, "meetings": meetings[:3]}


def pregame_table(raw, match):
    """/games/pregame/features rows, flattened. Column names keep CBBD's paths."""
    rows = []
    for r in raw or []:
        flat = {
            "game_id": f"cbbd:{r['gameId']}", "date": r.get("basketballDate"),
            "team": match(_dig(r, "team", "name")) or "",
            "opponent": match(_dig(r, "opponent", "name")) or "",
            "team_cbbd": _dig(r, "team", "name"), "is_home": r.get("isHome"),
            "neutral": r.get("neutralSite"), "conf_game": r.get("conferenceGame"),
            "origin": r.get("origin"), "cutoff_utc": r.get("cutoffAt"),
            "tipoff_utc": r.get("tipoff"),
            "rest_days": _dig(r, "rest", "days"), "back_to_back": _dig(r, "rest", "backToBack"),
            "recent_games": _dig(r, "recent", "games"), "recent_wins": _dig(r, "recent", "wins"),
            "recent_margin": _round(_dig(r, "recent", "meanMargin"), 2),
            "games": _dig(r, "record", "games"), "wins": _dig(r, "record", "wins"),
            "elo": r.get("startElo"),
            "off": _dig(r, "ratings", "offense"), "def": _dig(r, "ratings", "defense"),
            "net": _dig(r, "ratings", "net"), "srs": _dig(r, "ratings", "srs"),
            "rating_before_cutoff": _dig(r, "ratings", "createdBeforeCutoff"),
            "pace": _round(_dig(r, "efficiency", "pace"), 2),
            "spread": _dig(r, "market", "spread"), "total": _dig(r, "market", "total"),
            "market_timing": _dig(r, "market", "timing"),
        }
        for side in ("offense", "defense"):
            for k, short in (("effectiveFieldGoalPct", "efg"), ("turnoverPct", "tov"),
                             ("offensiveReboundPct", "orb"), ("freeThrowRate", "ftr")):
                flat[f"{side[:3]}_{short}"] = _round(_dig(r, "efficiency", side, k), 2)
        rows.append(flat)
    return pd.DataFrame(rows)


def days_to_fetch(have, start, end, refetch=REFETCH_DAYS):
    """Days in start..end we don't have, plus the last few (they can still grow)."""
    out, d = [], start
    while d <= end:
        if d.isoformat() not in have or (end - d).days < refetch:
            out.append(d)
        d += timedelta(days=1)
    return out[-MAX_BACKFILL_DAYS:]


# ──────────────────────────────────────────────────────────────
# SECTIONS  (network + files)
# ──────────────────────────────────────────────────────────────

def _teams(c):
    t = teams_table(cbbd.fetch_teams(c.season, c.key), c.match)
    if len(t) < 300:
        raise ValueError(f"only {len(t)} teams matched")
    _write(t, "teams.csv")
    return f"{len(t)} teams"


def _tv(c):
    span = cbbd._range_params(c.today, c.today + timedelta(days=TV_DAYS_AHEAD))
    t = tv_table(cbbd.api_get("/games/media", {"season": c.season, **span}, c.key))
    _write(t, "tv.csv")
    return f"{len(t)} games"


def _polls(c):
    t = polls_table(cbbd.api_get("/rankings", {"season": c.season}, c.key), c.match)
    if not t.empty:
        _write(t, "polls.csv")
    return f"{len(t)} ranked teams"


def _explorer(c):
    today = cbbd.api_get("/ratings/history",
                         {"season": c.season, "date": c.today.isoformat()}, c.key)
    if not today:                     # not published yet this morning
        today = cbbd.api_get("/ratings/history", {
            "season": c.season, "date": (c.today - timedelta(days=1)).isoformat()}, c.key)
    t = explorer_table(cbbd.api_get("/stats/team/leaderboard", {"season": c.season}, c.key),
                       today, cbbd.api_get("/teams/ats", {"season": c.season}, c.key),
                       c.match, c.confs)
    if t.empty:
        return "no games yet"
    _write(t, "explorer.csv")
    return f"{len(t)} teams"


def _net_history(c):
    path = os.path.join(LIVE_DIR, "net_history.csv")
    old = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(
        columns=["date", "team", "net"])
    old = old[old["date"] >= _season_start(c.season).isoformat()]      # this season only
    todo = days_to_fetch(set(old["date"]), date(c.season - 1, 11, 3), c.today, refetch=1)
    try:
        for d in todo:
            rows = net_rows(cbbd.api_get("/ratings/history", {
                "season": c.season, "date": d.isoformat()}, c.key), c.match)
            if not rows.empty:
                old = pd.concat([old[old["date"] != d.isoformat()], rows])
            time.sleep(PAUSE_S)
    finally:                          # keep the days we did get
        _write(old.sort_values(["date", "team"]), "net_history.csv")
    return f"{len(todo)} days asked, {old['date'].nunique()} stored"


def _players(c):
    from bob_b import availability as av
    from bob_b import box_scores as bx
    box = bx.load_box(c.season)
    if box.empty:
        return "no box scores yet"
    t = av.rotation(box)
    t["team"] = [c.match(x) for x in t["team"]]
    t = t[t["team"].notna()].drop_duplicates(["team", "athlete_id"])
    _write(t.sort_values(["team", "prod_share"], ascending=[True, False]), "players.csv")
    return f"{len(t)} players"


def _cards(c):
    slates = sc.load_slates()
    n = 0
    if slates.empty:
        return "no slates"
    is_open = [not sc.is_locked(d, t, c.now) for d, t in zip(slates["date"], slates["tip_et"])]
    for sid, games in slates[is_open].groupby("slate_id"):
        path = os.path.join(sc.SLATE_DIR, CARDS_SUBDIR, f"{sid}.json")
        cards = sc.load_cards(sid)
        for g in games.to_dict("records"):
            p = cbbd.api_get(f"/games/{g['game_id'].split(':')[1]}/preview", {}, c.key)
            cards[g["game_id"]] = {"as_of": c.today.isoformat(),
                                   **matchup_card(p, g["home"], g["away"])}
            n += 1
            time.sleep(PAUSE_S)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(cards, f, indent=1, sort_keys=True)
    return f"{n} contest games"


def _pregame(c):
    """Through yesterday: CBBD records each game's row just before it tips."""
    os.makedirs(PREGAME_DIR, exist_ok=True)
    start, end = _season_start(c.season), c.today - timedelta(days=1)
    log = os.path.join(PREGAME_DIR, f"days_{c.season}.txt")      # incl. days with no games
    have = set(open(log).read().split()) if os.path.exists(log) else set()
    todo, rows = days_to_fetch(have, start, end), 0
    for d in todo:
        raw, cursor = [], None
        while True:
            page = cbbd.api_get("/games/pregame/features", {
                "season": c.season, "date": d.isoformat(), "cursor": cursor}, c.key)
            raw += page.get("rows") or []
            cursor = page.get("nextCursor")
            time.sleep(PAUSE_S)
            if not cursor:
                break
        new = pregame_table(raw, c.match)
        if not new.empty:
            path = os.path.join(PREGAME_DIR, f"{d:%Y-%m}.csv")
            if os.path.exists(path):
                old = pd.read_csv(path)
                new = pd.concat([old[old["date"] != d.isoformat()], new], ignore_index=True)
            new.sort_values(["date", "game_id", "is_home"]).to_csv(path, index=False)
            rows += len(raw)
        have.add(d.isoformat())
        with open(log, "w") as f:
            f.write("\n".join(sorted(have)) + "\n")
    return f"{len(todo)} days, {rows} rows"


SECTIONS = {"teams": _teams, "tv": _tv, "polls": _polls, "explorer": _explorer,
            "net history": _net_history, "players": _players, "contest cards": _cards,
            "pregame archive": _pregame}


class Context:
    def __init__(self, today=None):
        self.now = datetime.now(timezone.utc)
        self.today = today or self.now.astimezone(cbbd.ET).date()
        self.season = bd.season_for(self.today)
        self.key = cbbd.get_key()
        r = gm.load_ratings()
        r = r[r["YEAR"] == self.season]
        self.confs = dict(zip(r["TEAM"], r["CONF"]))
        self.match = cbbd.TeamMatcher(r["TEAM"], cbbd.load_alias_file()).match


def run(today=None):
    """Refresh every section. Returns the names of the ones that failed."""
    c = Context(today)
    failed = []
    print(f"Site data for {c.today}", flush=True)
    for name, section in SECTIONS.items():
        try:
            print(f"  {name}: {section(c)}", flush=True)
        except Exception as e:  # noqa: BLE001 — one bad section must not stop the rest
            failed.append(name)
            print(f"  [warning] {name} not refreshed ({type(e).__name__}: {e})", flush=True)
    os.makedirs(LIVE_DIR, exist_ok=True)
    with open(os.path.join(LIVE_DIR, "status.json"), "w") as f:
        json.dump({"last_run_utc": c.now.isoformat(timespec="seconds"), "failed": failed}, f)
    return failed


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Refresh the site's supporting data")
    ap.add_argument("--date", type=date.fromisoformat, default=None)
    run(ap.parse_args().date)

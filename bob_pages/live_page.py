# bob_pages/live_page.py — Live Games: tonight's scores, updating themselves every
# minute, with how each BOB's (and, for members, the family's) picks are doing.
#
# This is the only page that calls an API. Everyone watching shares one request a
# minute (st.cache_data), nothing is asked for before the first tip or after the
# last final, and it stops if the month's CBBD calls run low, because the daily
# job needs them. The key is the Streamlit secret [cbbd] api_key (README).

import html
from datetime import datetime

import pandas as pd
import streamlit as st

import bob_daily as bd
import branding as brand
import cbbd
import contest as ct
import league as lg
import live
import season_stats as ss
import slate_contest as sc
from bob_pages import extras, me_vs_bob

EVERY = 60                 # seconds between score requests, for the whole site
KEEP_FOR_JOB = 3000        # monthly calls the live page never touches
PICK_FIRST = "🔒 Hidden until tip"


def _key():
    try:
        key = (st.secrets.get("cbbd") or {}).get("api_key")
    except Exception:            # no secrets file
        key = None
    return str(key).strip() if key else cbbd.get_key(required=False)


@st.cache_resource
def _last():
    return {}                    # the last good scoreboard: {"at": datetime, "games": [...]}


@st.cache_data(ttl=1800, show_spinner=False)
def _calls_left():
    """This month's remaining CBBD calls (asking is free), or None if unknown."""
    try:
        return cbbd.api_get("/info", {}, _key(), retries=1, timeout=10).get("remainingCalls")
    except Exception:  # noqa: BLE001 — unknown is fine; the scoreboard call will tell
        return None


@st.cache_data(ttl=EVERY - 5, show_spinner=False)
def _fetch():
    """Ask for the scores, at most once a minute for the whole site. A failure is
    remembered for that minute too. Returns a problem in plain words, or None."""
    left = _calls_left()
    if left is not None and left < KEEP_FOR_JOB:
        return ("Live scores are paused: this month's CBBD calls are nearly used up, and the "
                "daily predictions need the rest.")
    try:
        games = cbbd.api_get("/scoreboard", {}, _key(), retries=1, timeout=10)
        if not isinstance(games, list):
            raise ValueError("not a list")
        _last().update(at=datetime.now(cbbd.ET), games=games)
        return None
    except Exception as e:  # noqa: BLE001 — a bad minute must never break the page
        print(f"[live] scoreboard: {type(e).__name__}", flush=True)
        return "Can't reach the live scores right now. Trying again every minute."


def _scores(tonight, now):
    """(scoreboard games, problem)."""
    if not live.has_started(tonight, now):
        return [], None
    if not _key():
        return [], "Live scores aren't set up yet. The steps are in README.md."
    problem = _fetch()
    return _last().get("games", []), problem


@st.cache_data(ttl=300, show_spinner=False)
def _all_picks():
    return ct.load_picks(None)


def _family(viewer, names):
    """name -> {game_id: (team, points)} of locked weekly picks; signed-in only."""
    if not viewer:
        return {}
    out = {n: {} for n in names.values()}
    for p in lg.valid_picks(sc.load_slates(), _all_picks()).itertuples(index=False):
        if p.player in names:
            out[names[p.player]][p.game_id] = (p.user_pick, p.points)
    return out


def _score(g):
    if g.state not in ("live", "final"):
        return f"{g.away} {'vs' if g.neutral else '@'} {g.home}"
    return f"{g.away} {g.away_now}, {g.home} {g.home_now}"


def _when(g):
    return g.clock or g.tip_et.lstrip("0") or "Time TBA"


def _tallies(b, hidden):
    for col, (s, calls) in zip(st.columns(3), live.bob_calls(b, hidden).items()):
        t = live.tally(calls, b)
        with col.container(border=True):
            st.markdown(f"<span style='color:{brand.SYSTEM_COLORS[s]}'>●</span> **{s}** tonight",
                        unsafe_allow_html=True)
            on = t["ahead"] + t["behind"] + t["tied"]
            st.markdown(f"**{t['right']}–{t['wrong']}** final"
                        + (f" · leading **{t['ahead']} of {on}** live" if on else ""))


def _contest(b, hidden, family):
    """This week's Me vs The BOBs games, one card each."""
    st.subheader("⭐ Weekly 10 games tonight")
    cols = st.columns(2)
    for i, g in enumerate(b.itertuples()):
        with cols[i % 2].container(border=True):
            def side(team, pts):
                lead = "**" if team == g.leader else ""
                return (f"{extras.logo_img(team)}{lead}{html.escape(team)}{lead}"
                        + (f" &nbsp;{lead}{pts}{lead}" if pts is not None else ""))
            st.markdown(f"{side(g.away, g.away_now)}  \n{side(g.home, g.home_now)}  \n"
                        f"<small>{'🔴 ' if g.state == 'live' else ''}{html.escape(_when(g))}</small>",
                        unsafe_allow_html=True)
            locked = {n: p[g.game_id] for n, p in family.items() if g.game_id in p}
            if g.game_id in hidden:
                st.caption("Picks are hidden until tip-off."
                           + (f" 👪 {len(locked)} locked." if locked else ""))
                continue
            st.markdown("  \n".join(
                f"{live.mark(getattr(g, pick), g)} {me_vs_bob._dot(s)} {s}: {getattr(g, pick)}"
                for s, (_, pick) in ss.SYSTEMS.items() if isinstance(getattr(g, pick), str)),
                unsafe_allow_html=True)
            if locked:
                st.markdown("  \n".join(
                    f"{live.mark(t, g)} {me_vs_bob.x_md(n)}: {t}{me_vs_bob._pts(k)}"
                    for n, (t, k) in locked.items()))


def _table(title, b, hidden):
    if b.empty:
        return
    st.subheader(f"{title} ({len(b)})")
    tv = extras.tv()
    view = {"When": [_when(g) for g in b.itertuples()],
            "Game": [_score(g) for g in b.itertuples()]}
    for s, (p_col, pick) in ss.SYSTEMS.items():
        view[s] = [PICK_FIRST if g.game_id in hidden else
                   f"{live.mark(getattr(g, pick), g)} {getattr(g, pick)} "
                   f"{max(getattr(g, p_col), 1 - getattr(g, p_col)):.0%}".strip()
                   if isinstance(getattr(g, pick), str) else "—" for g in b.itertuples()]
    if (b["state"] != "final").any():
        view["Watch"] = b["game_id"].map(tv).fillna("")
    st.dataframe(pd.DataFrame(view), hide_index=True, width="stretch",
                 height=min(38 + 35 * len(b), 600))
    brand.swipe_hint()


def _board(tonight, viewer, names, ticking):
    now = sc.now_utc()
    scores, problem = _scores(tonight, now)
    b = live.board(tonight, scores)
    if ticking and not _more(tonight, b, now):
        st.rerun()                     # everything's final: stop the minute timer
    hidden = sc.hidden_game_ids(now)
    n = b["state"].value_counts()
    bits = [f"**{n[s]}** {word}" for s, word in
            (("live", "live"), ("soon", "to come"), ("final", "final"), ("off", "postponed"))
            if n.get(s)]
    at = _last().get("at") if scores else None
    st.markdown(" · ".join(bits) + (f" · scores as of {at:%I:%M %p} ET".replace("of 0", "of ")
                                    if at else ""))
    if problem:
        st.warning(problem)
    if n.get("live") or n.get("final"):
        _tallies(b, hidden)

    slates = sc.load_slates()
    ours = b["game_id"].isin(slates["game_id"]) if not slates.empty else pd.Series(False, b.index)
    order = b["state"].map({"live": 0, "soon": 1, "final": 2, "off": 3})
    b = b.assign(order=order).sort_values(["order", "start_utc"], kind="stable")
    ours = ours.reindex(b.index)
    if ours.any():
        _contest(b[ours], hidden, _family(viewer, names))
    rest = b[~ours]
    _table("🔴 Live now", rest[rest["state"] == "live"], hidden)
    _table("Coming up", rest[rest["state"].isin(["soon", "off"])], hidden)
    _table("Final", rest[rest["state"] == "final"], hidden)
    st.caption("🟢 ahead · 🔴 behind · 🟡 tied · ✅ right · ❌ wrong. Scores can run a few "
               "minutes behind TV. Records on the other pages use the official results, scored "
               "overnight." + (" This page updates itself every minute." if ticking else ""))


def _more(tonight, b, now):
    """Whether scores could still change tonight."""
    left = tonight[~b["state"].isin(["final", "off"]).to_numpy()]
    return not left.empty and (live.on_now(left, now) or not live.has_started(left, now)
                               or any(live.on_now(left, now + pd.Timedelta(hours=h))
                                      for h in range(1, 13)))


def render():
    st.title("🔴 Live Games")
    now = sc.now_utc()
    day = live.night(now)
    df = ss.load(bd.season_for(day))
    tonight = df[df["date"] == day.isoformat()] if not df.empty else df
    if tonight.empty:
        st.info("No games for today yet. BOB's picks for the day are in by about 8 a.m. ET; "
                "on days with no D1 games, this page stays empty.")
        return
    tonight = tonight.assign(tip_et=tonight["tip_et"].fillna(""))
    viewer, names = None, {}
    if ct.check_storage()[0]:
        members = ct.load_members()
        viewer = me_vs_bob._viewer(members)
        if viewer:
            names = {**lg.names(members, me_vs_bob.owner_name()), viewer.id: "You"}
            names = {viewer.id: "You", **names}          # you first
    st.caption(f"{day:%A, %B} {day.day}. How the three BOBs' picks are doing, as it happens.")
    scores, _ = _scores(tonight, now)
    ticking = _more(tonight, live.board(tonight, scores), now)
    st.fragment(_board, run_every=EVERY if ticking else None)(tonight, viewer, names, ticking)

# bob_pages/teams.py — Teams: who's hot, and every team's numbers side by side.
#
# From data/live/explorer.csv and net_history.csv (site_data.py, daily). These are
# CBBD's ratings, not the Barttorvik ones the systems predict from.

import altair as alt
import pandas as pd
import streamlit as st

import branding as brand
import team_stats as ts
from bob_pages import extras

PERIODS = {"Last 7 days": "change_7", "Last 30 days": "change_30"}
VIEWS = {
    "Overall": {"net": "Net rating", "offense": "Offense", "defense": "Defense",
                "pace": "Pace", "change_7": "7-day change", "change_30": "30-day change"},
    "Scoring": {"points": "Points a game", "paint": "In the paint",
                "fast_break": "Fast break", "efg": "Effective FG %",
                "opp_efg": "Opponents' eFG %"},
    "Shooting style": {"three_rate": "Shots from three %", "three_pct": "Three-point %",
                       "off_reb": "Offensive rebound %", "pace": "Pace"},
    "Against the spread": {"ats": "Record vs spread", "cover": "Covered %",
                           "cover_margin": "Points vs spread"},
}


def ats_columns(t):
    """Adds ats ('7–4') and cover (% of decided games) to explorer rows."""
    w, l, p = (pd.to_numeric(t[c], errors="coerce").fillna(0).astype(int)
               for c in ("ats_w", "ats_l", "ats_p"))
    rec = [f"{a}–{b}" + (f"–{c}" if c else "") if a + b + c else "—"
           for a, b, c in zip(w, l, p)]
    return t.assign(ats=rec, cover=(100 * w / (w + l).where(w + l > 0)), ats_games=w + l + p)


def _movers(t):
    st.subheader("🔥 Who's hot, who's not")
    period = st.segmented_control("Period", list(PERIODS), default="Last 7 days",
                                  key="hot_period", label_visibility="collapsed") \
        or "Last 7 days"
    col = PERIODS[period]
    m = t[t[col].notna()]
    if m.empty:
        st.caption("Not enough games yet.")
        return
    for box, title, d in zip(st.columns(2), ("Biggest risers", "Biggest fallers"),
                             (m.nlargest(8, col), m.nsmallest(8, col))):
        with box:
            st.markdown(f"**{title}**")
            st.dataframe(pd.DataFrame({
                "": d["team"].map(extras.logos()), "Team": d["team"],
                "Record": d["wins"].astype(str) + "–" + d["losses"].astype(str),
                "Change": d[col], "Rank": d["net_rank"]}),
                hide_index=True, width="stretch", column_config={
                    "": st.column_config.ImageColumn(width=44),
                    "Change": st.column_config.NumberColumn(format="%+.1f")})
    st.caption("Change in net rating: points per 100 possessions better than opponents, "
               "adjusted for schedule.")


def _trend(t):
    h = extras.table("net_history")
    if h.empty:
        return
    st.subheader("Season so far")
    start = t.nsmallest(3, "net_rank")["team"].tolist()
    pick = st.multiselect("Teams", t["team"].tolist(), default=start, max_selections=6,
                          key="trend_teams")
    if not pick:
        return
    d = h[h["team"].isin(pick)].assign(date=lambda f: pd.to_datetime(f["date"]))
    st.altair_chart(alt.Chart(d).mark_line().encode(
        x=alt.X("date:T", title=None),
        y=alt.Y("net:Q", title="Net rating", scale=alt.Scale(zero=False)),
        color=alt.Color("team:N", title=None, sort=pick, legend=brand.legend()),
        tooltip=[alt.Tooltip("date:T", format="%b %d"), "team",
                 alt.Tooltip("net:Q", title="net rating")],
    ).properties(height=320), width="stretch")
    st.caption("The first weeks swing a lot because each team has only played a few games.")


def _explorer(t):
    st.subheader("Team explorer")
    c1, c2 = st.columns([3, 2])
    view = c1.segmented_control("Show", list(VIEWS), default="Overall", key="explorer_view",
                                label_visibility="collapsed") or "Overall"
    confs = sorted(t["conf"].dropna().unique(), key=ts.conf_name)
    conf = c2.selectbox("Conference", ["All conferences"] + confs, key="explorer_conf",
                        format_func=lambda c: c if c.startswith("All ") else ts.conf_name(c),
                        label_visibility="collapsed")
    if conf != "All conferences":
        t = t[t["conf"] == conf]
    cols = VIEWS[view]
    t = t.sort_values("cover" if view == "Against the spread" else "net_rank",
                      ascending=view != "Against the spread")
    out = pd.DataFrame({"": t["team"].map(extras.logos()), "Rank": t["net_rank"],
                        "Team": t["team"], "Conference": t["conf"].map(ts.conf_name),
                        "Record": t["wins"].astype(str) + "–" + t["losses"].astype(str),
                        **{label: t[c] for c, label in cols.items()}})
    cfg = {label: st.column_config.NumberColumn(
        format="%+.1f" if "change" in c or c == "cover_margin" else "%.1f")
        for c, label in cols.items() if c != "ats"}
    cfg[""] = st.column_config.ImageColumn(width=44)
    st.dataframe(out, hide_index=True, width="stretch", height=560, column_config=cfg)
    brand.swipe_hint()
    st.caption("Click a column to sort. For defense and opponents' eFG %, lower is better.")


def render():
    st.title("Teams")
    st.markdown("How every D1 team is playing, updated each morning. These are "
                "CollegeBasketballData's numbers; the three BOBs predict from "
                "Barttorvik's, so ranks can differ from the rest of the site.")
    t = extras.table("explorer")
    if t.empty:
        st.info("No team numbers yet. The daily job fills this page in.")
        return
    t = ats_columns(t)
    _movers(t)
    _trend(t)
    _explorer(t)

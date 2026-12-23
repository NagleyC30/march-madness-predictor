# bob_pages/season.py — This Season (home page): BOB, BOB-B and BOB-I side by
# side on the live season.
#
# Everything here is read from data/season/predictions[_b|_i]_<season>.csv,
# written by the daily GitHub Action (bob_daily.py, then the bob_b and bob_i
# shadow steps). Every pick is frozen the morning of the game, before tip-off,
# so this is an honest out-of-sample record.
#
# One control at the top sets which games count, and every section below it
# (standings, weekly chart, team lookup, conferences, calibration) follows it.

import os
from datetime import datetime, timedelta

import altair as alt
import pandas as pd
import streamlit as st

import bob_daily as bd
import branding as brand
import cbbd
import season_stats as ss
import slate_contest as sc
import team_stats as ts
from bob_pages.shared import fmt_pct, load_ratings

SYSTEMS = list(ss.SYSTEMS)
SAME_GAMES = "Games all three picked"
ALL_GAMES = "Every game BOB picked"
PICK_FIRST = "🔒 Pick it first"
PCT = st.column_config.NumberColumn(format="%.1f%%")


@st.cache_data
def _load_history(path, mtime):         # mtime: reload when the file changes
    return ts.load_history(path)


def _history():
    path = ts.HISTORY_FILE
    return _load_history(path, os.path.getmtime(path) if os.path.exists(path) else 0)


def _system_scale(names):
    """Fixed colours for the systems; greys for the baselines."""
    greys = iter(["#8c8c8c", "#b5a68f", "#5f6b76"])
    return alt.Scale(domain=names,
                     range=[brand.SYSTEM_COLORS.get(n) or next(greys) for n in names])


def _matchup(r):
    return f"{r.away} {'vs' if r.neutral else '@'} {r.home}"


# ──────────────────────────────────────────────────────────────
# SECTIONS
# ──────────────────────────────────────────────────────────────

def _standings(df, scope):
    """Three cards: record, accuracy and Brier score per system."""
    sb = ss.side_by_side(df).set_index("system")
    top = sb["brier"].min()
    for col, s in zip(st.columns(3), SYSTEMS):
        r = sb.loc[s]
        with col.container(border=True):
            crown = " 🏆" if r["n"] and r["brier"] == top and scope == SAME_GAMES else ""
            st.markdown(f"<span style='color:{brand.SYSTEM_COLORS[s]}'>●</span> "
                        f"**{s}**{crown}", unsafe_allow_html=True)
            n, w = int(r["n"]), int(r["wins"])
            a, b = st.columns(2)
            a.metric("Record", f"{w}–{n - w}")
            b.metric("Accuracy", fmt_pct(r["accuracy"]))
            st.caption(f"Brier score {r['brier']:.3f} · " * bool(n) + brand.SYSTEM_BLURBS[s])
    rec = ss.record(df, ss.ALL_METHODS).set_index("method")
    base = " · ".join(f"{m.lower()} **{fmt_pct(rec.at[m, 'accuracy'])}**"
                      for m in ("Betting favorite", "Better-rated team", "Home team")
                      if rec.at[m, "n"])
    st.markdown(f"To beat: {base}")
    if scope == SAME_GAMES:
        st.caption("🏆 = lowest Brier score (best probabilities; 0.25 is a coin flip). "
                   "Same games for all three, so the comparison is fair.")
    else:
        st.caption("Not a like-for-like comparison: BOB has been live since Nov 29, "
                   "BOB-B and BOB-I since Dec 21.")


def _call(r):
    """BOB-I's selection label: a bet, a lock, or nothing."""
    if r.tier == "EDGE":
        price = "" if pd.isna(r.bet_price) else f" {r.bet_price:+.0f}"
        return f"Bet {r.bet_team}{price}"
    return "Lock" if r.tier == "LOCK" else ""


def _pick(team, p_home):
    if pd.isna(p_home) or pd.isna(team):
        return "—"
    return f"{team} {max(p_home, 1 - p_home):.0%}"


def _today(df, today, hidden):
    st.subheader("Today's games")
    t = df[df["date"] == today.isoformat()].sort_values("start_utc")
    if t.empty:
        st.caption("No games frozen for today (yet). The job runs around 8 a.m. ET.")
        return
    secret = t["game_id"].isin(hidden).to_numpy()
    view = {"Tip (ET)": t["tip_et"].fillna("TBA").replace("", "TBA"),
            "Game": [_matchup(r) for r in t.itertuples()]}
    for s, (p_col, pick) in ss.SYSTEMS.items():
        view[s] = [PICK_FIRST if h else _pick(team, p)
                   for h, team, p in zip(secret, t[pick], t[p_col])]
    picks = t[[pick for _, pick in ss.SYSTEMS.values()]]
    split = (picks.nunique(axis=1) > 1).to_numpy()
    view["Split?"] = ["⚡ Split" if x and not h else "" for x, h in zip(split, secret)]
    view["BOB-I call"] = ["" if h else _call(r) for h, r in zip(secret, t.itertuples())]
    view["Line (home)"] = pd.to_numeric(t["spread_home"], errors="coerce")
    st.dataframe(pd.DataFrame(view), hide_index=True, width="stretch",
                 column_config={"Line (home)": st.column_config.NumberColumn(format="%+.1f")})
    notes = ["⚡ = the three don't all pick the same team.",
             "*Lock* = BOB-I is at least 90% sure; *Bet* = its disagreement with the "
             "market clears its betting threshold."]
    if secret.any():
        notes.append("🔒 = on this week's Me vs The BOBs slate, hidden until tip-off.")
    as_of = sorted(set(t["ratings_as_of"].dropna().astype(str)))
    if as_of:
        notes.append(f"Ratings as of {', '.join(as_of)}.")
    st.caption(" ".join(notes))


def _weekly(df):
    st.subheader("Week by week")
    methods = {m: c for m, c in ss.ALL_METHODS.items()
               if m in SYSTEMS or m == "Betting favorite"}
    wk = ss.by_week(df, methods)
    names = [m for m in methods if m in set(wk["method"])]
    chart = alt.Chart(wk).mark_line(point=True).encode(
        x=alt.X("week:O", title="Week of", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("accuracy:Q", title="Accuracy", axis=alt.Axis(format="%"),
                scale=alt.Scale(zero=False)),
        color=alt.Color("method:N", title=None, scale=_system_scale(names),
                        legend=alt.Legend(orient="top")),
        strokeDash=alt.condition(alt.datum.method == "Betting favorite",
                                 alt.value([4, 3]), alt.value([1, 0])),
        tooltip=["week", "method", alt.Tooltip("accuracy:Q", format=".1%"),
                 alt.Tooltip("n:Q", title="games")],
    ).properties(height=300)
    if wk["week"].nunique() > 1:
        st.altair_chart(chart, width="stretch")
    else:
        st.caption("The chart starts once there are two weeks of games to compare.")

    rows = []
    for s in SYSTEMS:
        h = ss.head_to_head(df, system=s)
        if h["disagree"]:
            rows.append(f"- **{s}**: right **{h['bob_right']}**, favorite right "
                        f"**{h['other_right']}** ({h['disagree']} of {h['n']} games)")
    if rows:
        st.markdown("**When a system disagrees with the betting favorite**, who wins? "
                    "These are the only games where a model adds anything over following "
                    "the line.\n" + "\n".join(rows))


def _recent(df, today):
    st.subheader("Recent results")
    r = df[(df["status"] == "final")
           & (df["date"] >= (today - timedelta(days=3)).isoformat())] \
        .sort_values(["date", "start_utc"], ascending=False)
    if r.empty:
        st.caption("Nothing finished in the last three days.")
        return
    view = {"Date": pd.to_datetime(r["date"]).dt.strftime("%b %d"),
            "Game": [_matchup(x) for x in r.itertuples()],
            "Winner": [f"{w} {max(h, a)}–{min(h, a)}" for w, h, a in
                       zip(r["winner"], r["home_points"].astype(int),
                           r["away_points"].astype(int))]}
    for s, (p_col, pick) in ss.SYSTEMS.items():
        view[s] = ["—" if pd.isna(p) else
                   f"{'✅' if team == w else '❌'} {max(p, 1 - p):.0%}"
                   for team, p, w in zip(r[pick], r[p_col], r["winner"])]
    st.dataframe(pd.DataFrame(view), hide_index=True, width="stretch")
    st.caption("✅ picked the winner, ❌ picked the loser, with how sure it was.")


def _team_lookup(live, history, ratings, season):
    """Each system's record in one team's games: this season and the previous
    3 / 5 / 10 seasons when the backtest covers them."""
    st.subheader("Team lookup")
    teams = sorted(ratings.loc[ratings["YEAR"] == season, "TEAM"].unique())
    if not teams:
        st.caption("No teams rated for this season yet.")
        return
    team = st.selectbox("How well do they call one team's games?", teams, index=None,
                        placeholder="Type a team name…", key="team_lookup")
    if not team:
        return
    rec = ts.team_record(live, history, team, season)
    conf = ratings.loc[(ratings["YEAR"] == season) & (ratings["TEAM"] == team), "CONF"]
    st.markdown(f"#### {team}" + (f" · {ts.conf_name(conf.iloc[0])}" if len(conf) else ""))

    def cell(r, s):
        n, right = r[f"{s}_n"], r[f"{s}_right"]
        return f"{int(right)}–{int(n - right)} ({r[f'{s}_acc']:.0%})" if n else "—"

    rows = []
    for r in rec.to_dict("records"):
        n = int(r["n"]) if r["available"] else 0
        rows.append({
            "Period": r["period"],
            "Games": str(n) if r["available"] else "Not available",
            "Team's W–L": f"{int(r['actual_w'])}–{n - int(r['actual_w'])}" if n else "—",
            **{s: cell(r, s) if n else "—" for s in SYSTEMS},
            "Betting favorite": fmt_pct(r["market_accuracy"]) if n else "—",
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Each system's column is how often its pick was right in this team's "
               "games. Past seasons come from the point-in-time backtest (2017–18 on), "
               "which has no betting favorite.")


def _conference_breakdown(live, history, ratings, season):
    """Every conference: all games with a member, and conference games."""
    st.subheader("By conference")
    frames = {label: g for label, g in ts.periods(live, history, season) if g is not None}
    period = st.radio("Period", list(frames), horizontal=True, key="conf_period")
    tbl = ts.conference_table(ts.add_conferences(frames[period], ratings))
    if tbl.empty:
        st.caption("No finished games in this period yet.")
        return
    team = st.session_state.get("team_lookup")
    mine = ratings.loc[(ratings["YEAR"] == season) & (ratings["TEAM"] == team), "CONF"]
    mine = mine.iloc[0] if len(mine) else None
    kind = st.segmented_control("Games", ["All games", "Conference games only"],
                                default="All games", key="conf_kind",
                                label_visibility="collapsed") or "All games"
    k = "all" if kind == "All games" else "conf"
    tbl = tbl[tbl[f"{k}_n"] > 0]
    if tbl.empty:
        st.caption("No conference games finished in this period yet.")
        return
    view = pd.DataFrame({
        "Conference": [("▶ " if c == mine else "") + ts.conf_name(c)
                       for c in tbl["conference"]],
        "Games": tbl[f"{k}_n"],
        **{s: tbl[f"{k}_{s}"] * 100 for s in SYSTEMS}})
    cfg = {s: PCT for s in SYSTEMS}
    if k == "all" and tbl["all_market_acc"].notna().any():
        view["Betting favorite"] = tbl["all_market_acc"] * 100
        cfg["Betting favorite"] = PCT
    st.dataframe(view, hide_index=True, width="stretch", column_config=cfg)
    st.caption("How often each system's pick was right. A game between two conferences "
               "counts once for each. Membership is by season."
               + (f" ▶ marks {team}'s conference." if mine else ""))


def _calibration(df):
    with st.expander("Is their confidence honest? (calibration and game type)"):
        cal = pd.concat([ss.calibration(df, s).assign(system=s) for s in SYSTEMS],
                        ignore_index=True)
        st.markdown("When a system says 70%, does its pick win about 70% of the time? "
                    "Dots are how often picks won; the ticks are what was promised.")
        base = alt.Chart(cal).encode(
            x=alt.X("bucket:N", title="Stated confidence", sort=ss.CONF_LABELS,
                    axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("system:N", sort=SYSTEMS),
            color=alt.Color("system:N", title=None, scale=_system_scale(SYSTEMS),
                            legend=alt.Legend(orient="top")),
            tooltip=["system", "bucket", alt.Tooltip("n:Q", title="games"),
                     alt.Tooltip("predicted:Q", format=".1%", title="promised"),
                     alt.Tooltip("actual:Q", format=".1%", title="won")])
        dots = base.mark_point(filled=True, size=80).encode(
            y=alt.Y("actual:Q", title="Picks that won", axis=alt.Axis(format="%"),
                    scale=alt.Scale(domain=[0, 1])))
        ticks = base.mark_tick(thickness=2, size=16).encode(y="predicted:Q")
        st.altair_chart((ticks + dots).properties(height=260), width="stretch")
        bt = ss.by_type(df).rename(columns={"type": "Game type", "n": "Games"})
        bt[SYSTEMS] = bt[SYSTEMS] * 100
        st.dataframe(bt, hide_index=True, width="stretch",
                     column_config={s: PCT for s in SYSTEMS})
        st.caption("Postponed or cancelled games are voided and count for nobody.")


# ──────────────────────────────────────────────────────────────
# PAGE
# ──────────────────────────────────────────────────────────────

def render():
    today = datetime.now(cbbd.ET).date()
    season = bd.season_for(today)
    brand.render_brand_header()
    st.title(f"This Season · {season - 1}–{str(season)[-2:]}")
    st.markdown(
        "Three systems call every D1 game the morning it's played. Picks are frozen "
        "before tip-off and scored the next morning, so this is a live record, not a "
        "backtest.")

    df = ss.load(season)
    if df.empty:
        st.info(
            "**No live predictions yet.** They start the first morning the daily "
            "job runs. It needs the `CBBD_API_KEY` repository secret and the "
            "`bob-daily` workflow installed (see `BOB_PLAN.md`).")
        return

    finals = ss.finals(df)
    shared = ss.common_games(finals)
    scope = st.segmented_control(
        "Which games count?", [SAME_GAMES, ALL_GAMES], key="season_scope",
        default=SAME_GAMES if len(shared) else ALL_GAMES,
        help="Applies to everything on this page except today's games and recent "
             "results.") or SAME_GAMES
    graded = shared if scope == SAME_GAMES else finals

    if graded.empty:
        st.caption("No finished games to grade here yet.")
    else:
        _standings(graded, scope)
        if scope == SAME_GAMES and len(finals) > len(shared):
            w = int((finals["bob_pick"] == finals["winner"]).sum())
            st.caption(f"BOB's full season, including games before the others joined: "
                       f"**{w}–{len(finals) - w}** ({w / len(finals):.1%}).")

    hidden = sc.hidden_game_ids()
    _today(df, today, hidden)
    if not graded.empty:
        _weekly(graded)
    if not finals.empty:
        _recent(df, today)

    ratings, history = load_ratings(), _history()
    live = ts.from_live(graded)
    _team_lookup(live, history, ratings, season)
    _conference_breakdown(live, history, ratings, season)
    if not graded.empty:
        _calibration(graded)

    public = df[~df["game_id"].isin(hidden)]      # never leak a blind-contest pick
    st.download_button("Download every prediction (CSV)", public.to_csv(index=False),
                       file_name=f"bob_predictions_{season}.csv", mime="text/csv")

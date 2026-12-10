# bob_pages/season.py — This Season (home page): BOB's live 2026-27 record.
#
# Everything here is read from data/season/predictions_<season>.csv, written by
# the daily GitHub Action (bob_daily.py). Predictions are frozen the morning of
# each game, before tip-off, so this is an honest out-of-sample record.

import os
from datetime import datetime, timedelta

import altair as alt
import pandas as pd
import streamlit as st

import bob_daily as bd
import branding as brand
import cbbd
import game_model as gm
import season_stats as ss
import slate_contest as sc
import team_stats as ts


def _pct(x):
    return "—" if pd.isna(x) else f"{x:.1%}"


def _hidden_slate_games(today):
    """Game ids on a Me-vs-BOB slate that haven't tipped: their picks stay
    hidden here so this page can't spoil the blind contest."""
    slates = sc.load_slates()
    if slates.empty:
        return set()
    locked = [sc.is_locked(d, t) for d, t in zip(slates["date"], slates["tip_et"])]
    return set(slates.loc[[not x for x in locked], "game_id"])


@st.cache_data
def _ratings():
    return gm.load_ratings()


@st.cache_data
def _load_history(path, mtime):         # mtime: reload when the file changes
    return ts.load_history(path)


def _history():
    path = ts.HISTORY_FILE
    return _load_history(path, os.path.getmtime(path) if os.path.exists(path) else 0)


def _team_lookup(live, history, ratings, season):
    """Search a team, then show BOB's record in its games: this season and the
    previous 3 / 5 / 10 seasons when the backtest covers them."""
    st.subheader("Team lookup")
    st.markdown("How good is BOB at calling one team's games? Pick a team and "
                "search. Past seasons come from the point-in-time backtest (each "
                "game predicted with only the ratings that existed that morning).")
    teams = sorted(ratings.loc[ratings["YEAR"] == season, "TEAM"].unique())
    if not teams:
        st.caption("No teams rated for this season yet.")
        return
    c1, c2 = st.columns([4, 1], vertical_alignment="bottom")
    pick = c1.selectbox("Team", teams, index=None, placeholder="Type a team name…",
                        key="team_lookup_choice")
    if c2.button("🔍 Search", width="stretch", disabled=pick is None,
                 key="team_lookup_search"):
        st.session_state["team_lookup"] = pick
    team = st.session_state.get("team_lookup")
    if not team:
        return

    rec = ts.team_record(live, history, team, season)
    conf = ratings.loc[(ratings["YEAR"] == season) & (ratings["TEAM"] == team), "CONF"]
    st.markdown(f"#### {team}" + (f" · {conf.iloc[0]}" if len(conf) else ""))
    rows = []
    for r in rec.itertuples():
        if not r.available:
            rows.append({"Period": r.period, "Games": "—", "BOB record": "Not available",
                         "Accuracy": "—", "BOB's projected W–L": "—",
                         "Actual W–L": "—", "Betting favorite": "—"})
            continue
        n = int(r.n)
        rows.append({
            "Period": r.period, "Games": str(n),
            "BOB record": f"{int(r.right)}–{int(r.wrong)}" if n else "No games",
            "Accuracy": _pct(r.accuracy),
            "BOB's projected W–L": f"{int(r.picked_w)}–{n - int(r.picked_w)}" if n else "—",
            "Actual W–L": f"{int(r.actual_w)}–{n - int(r.actual_w)}" if n else "—",
            "Betting favorite": _pct(r.market_accuracy) if r.market_n else "—",
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={"Betting favorite": st.column_config.TextColumn(
                     help="How often the betting favorite won the same games "
                          "(live season only: no lines for past regular seasons).")})
    notes = ["*Projected W–L* counts the games BOB picked this team to win. "
             "Only D1-vs-D1 games are scored."]
    if history.empty:
        notes.append("Past seasons aren't loaded yet: run `python backtest_pit.py` "
                     "(needs `data/games_pit.csv`) and commit "
                     f"`{ts.HISTORY_FILE}`.")
    elif not rec["available"].all():
        yrs = sorted(history["season"].unique())
        notes.append(f"The backtest covers {yrs[0] - 1}–{str(yrs[-1])[-2:]} only, so "
                     "longer windows show *Not available*.")
    st.caption(" ".join(notes))


def _conference_breakdown(live, history, ratings, season):
    """Every conference's record: all games with a member, and conference games."""
    st.subheader("By conference")
    options = [label for label, g in ts.periods(live, history, season) if g is not None]
    frames = dict((label, g) for label, g in ts.periods(live, history, season))
    period = st.radio("Period", options, horizontal=True, key="conf_period")
    games = ts.add_conferences(frames[period], ratings)
    tbl = ts.conference_table(games)
    if tbl.empty:
        st.caption("No finished games in this period yet.")
        return
    highlight = st.session_state.get("team_lookup")
    hconf = ratings.loc[(ratings["YEAR"] == season) & (ratings["TEAM"] == highlight), "CONF"]
    hconf = hconf.iloc[0] if len(hconf) else None
    view = pd.DataFrame({
        "Conference": [f"▶ {c}" if c == hconf else c for c in tbl["conference"]],
        "All games": tbl["all_n"],
        "BOB right (all)": tbl["all_right"],
        "BOB accuracy (all)": tbl["all_acc"] * 100,
        "Conf games": tbl["conf_n"],
        "BOB right (conf)": tbl["conf_right"],
        "BOB accuracy (conf)": tbl["conf_acc"] * 100,
    })
    cfg = {c: st.column_config.NumberColumn(format="%.1f%%")
           for c in ("BOB accuracy (all)", "BOB accuracy (conf)", "Betting favorite (all)")}
    if period == "This season":
        view.insert(4, "Betting favorite (all)", tbl["all_market_acc"] * 100)
    st.dataframe(view, hide_index=True, width="stretch", column_config=cfg)
    st.caption("*All games*: any game with a member, counted once even when both "
               "teams are in the conference. *Conf games*: both teams in the "
               "conference. Membership is by season, so realignment is handled."
               + (f" ▶ marks {highlight}'s conference." if hconf else ""))


def _team_and_conference(df, season):
    ratings = _ratings()
    live = ts.from_live(df)
    history = _history()
    _team_lookup(live, history, ratings, season)
    _conference_breakdown(live, history, ratings, season)


def _matchup(r):
    sep = "vs" if r.neutral else "@"
    return f"{r.away} {sep} {r.home}"


def render():
    today = datetime.now(cbbd.ET).date()
    season = bd.season_for(today)
    brand.render_brand_header()
    st.title(f"This Season · {season - 1}–{str(season)[-2:]}")
    st.markdown(
        "BOB predicts **every D1 game** the morning it's played and freezes the "
        "pick before tip-off. Nothing here is a backtest: it's the live record, "
        "scored automatically the next morning against the real final.")

    df = ss.load(season)
    if df.empty:
        st.info(
            "**No live predictions yet.** They start the first morning the daily "
            "job runs. It needs the `CBBD_API_KEY` repository secret and the "
            "`bob-daily` workflow installed (see `BOB_PLAN.md`). To try it by "
            "hand: `python bob_daily.py`.")
        return

    rec = ss.record(df).set_index("method")
    bob = rec.loc["BOB"]
    probs = ss.prob_scores(df)
    n_final = int(bob["n"])

    c1, c2, c3, c4 = st.columns(4)
    if n_final:
        c1.metric("🏀 BOB", f"{int(bob['wins'])}–{n_final - int(bob['wins'])}",
                  _pct(bob["accuracy"]), delta_color="off")
        for col, name in ((c2, "Better-rated team"), (c3, "Betting favorite")):
            r = rec.loc[name]
            if r["n"]:
                col.metric(f"vs {name.lower()}", _pct(r["accuracy"]),
                           f"BOB {bob['accuracy'] - r['accuracy']:+.1%}",
                           help=f"Baseline accuracy on {int(r['n']):,} games. The "
                                "delta is BOB's edge over it.")
            else:
                col.metric(f"vs {name.lower()}", "—", help="No games with this baseline yet.")
        c4.metric("Brier score", f"{probs['brier']:.3f}",
                  help="Mean squared error of BOB's probabilities. 0.25 is a coin "
                       "flip; the 2018–26 backtest scored 0.181.")
    else:
        c1.metric("🏀 BOB", "0–0")
        st.caption("No games have finished since BOB started tracking.")

    # ── Today ────────────────────────────────────────────────────────────
    st.subheader("Today's games")
    hidden = _hidden_slate_games(today)
    t = df[df["date"] == today.isoformat()].sort_values("start_utc")
    if t.empty:
        st.caption("No games frozen for today (yet). The job runs around 8 a.m. ET.")
    else:
        view = pd.DataFrame({
            "Tip (ET)": t["tip_et"].fillna("TBA").replace("", "TBA"),
            "Game": [_matchup(r) for r in t.itertuples()],
            "BOB's pick": ["🔒 Me-vs-BOB game: pick it first" if g in hidden else p
                           for g, p in zip(t["game_id"], t["bob_pick"])],
            "Confidence": [None if g in hidden else round(100 * float(c))
                           for g, c in zip(t["game_id"], t["bob_prob"])],
            "Line (home)": pd.to_numeric(t["spread_home"], errors="coerce"),
            "Result": [f"{w} ({int(h)}–{int(a)})" if s == "final" else ""
                       for s, w, h, a in zip(t["status"], t["winner"],
                                             t["home_points"].fillna(0),
                                             t["away_points"].fillna(0))],
        })
        st.dataframe(view, hide_index=True, width="stretch",
                     column_config={
                         "Confidence": st.column_config.ProgressColumn(
                             format="%d%%", min_value=50, max_value=100),
                         "Line (home)": st.column_config.NumberColumn(format="%+.1f")})

        as_of = sorted(set(t["ratings_as_of"].dropna().astype(str)))
        if as_of:
            st.caption(f"Today's picks use Barttorvik ratings as of {', '.join(as_of)}.")

    if not n_final:
        _team_and_conference(df, season)
        return

    # ── Accuracy by week ─────────────────────────────────────────────────
    st.subheader("Week by week")
    wk = ss.by_week(df)
    chart = alt.Chart(wk).mark_line(point=True).encode(
        x=alt.X("week:O", title="Week of"),
        y=alt.Y("accuracy:Q", title="Accuracy", axis=alt.Axis(format="%"),
                scale=alt.Scale(zero=False)),
        color=alt.Color("method:N", title=None,
                        sort=list(ss.METHODS)),
        strokeDash=alt.condition(alt.datum.method == "BOB", alt.value([1, 0]),
                                 alt.value([4, 3])),
        tooltip=["week", "method", alt.Tooltip("accuracy:Q", format=".1%"), "n"],
    ).properties(height=320)
    st.altair_chart(chart, width="stretch")

    h2h = ss.head_to_head(df)
    if h2h["disagree"]:
        st.markdown(
            f"**When BOB disagrees with the betting favorite** ({h2h['disagree']} of "
            f"{h2h['n']} games), BOB has been right **{h2h['bob_right']}** times and "
            f"the market **{h2h['other_right']}**. Those are the only games where the "
            "model adds (or costs) anything over just following the line.")

    # ── Recent results ───────────────────────────────────────────────────
    st.subheader("Recent results")
    recent = df[(df["status"] == "final")
                & (df["date"] >= (today - timedelta(days=3)).isoformat())] \
        .sort_values(["date", "start_utc"], ascending=False)
    if recent.empty:
        st.caption("Nothing finished in the last three days.")
    else:
        st.dataframe(pd.DataFrame({
            "Date": recent["date"],
            "Game": [_matchup(r) for r in recent.itertuples()],
            "BOB": recent["bob_pick"] + " (" + (recent["bob_prob"] * 100).round().astype(int).astype(str) + "%)",
            "Winner": recent["winner"],
            "Score": [f"{max(h, a)}–{min(h, a)}" for h, a in
                      zip(recent["home_points"].astype(int), recent["away_points"].astype(int))],
            "": ["✅" if p == w else "❌" for p, w in zip(recent["bob_pick"], recent["winner"])],
        }), hide_index=True, width="stretch")

    _team_and_conference(df, season)

    with st.expander("Is BOB's confidence honest? (calibration and game type)"):
        cal = ss.calibration(df)
        st.markdown("When BOB says 70%, does its pick win about 70% of the time? "
                    "Bars near the dashed predicted mark mean yes.")
        base = alt.Chart(cal).encode(x=alt.X("bucket:N", title="BOB's confidence",
                                             sort=ss.CONF_LABELS))
        bars = base.mark_bar(opacity=0.8).encode(
            y=alt.Y("actual:Q", title="Pick actually won", axis=alt.Axis(format="%"),
                    scale=alt.Scale(domain=[0, 1])),
            tooltip=["bucket", "n", alt.Tooltip("predicted:Q", format=".1%"),
                     alt.Tooltip("actual:Q", format=".1%")])
        ticks = base.mark_tick(color="gray", thickness=2, size=40).encode(y="predicted:Q")
        st.altair_chart((bars + ticks).properties(height=260), width="stretch")
        st.dataframe(ss.by_type(df).rename(columns={"type": "Game type", "n": "Games",
                                                   "accuracy": "BOB accuracy"}),
                     hide_index=True,
                     column_config={"BOB accuracy": st.column_config.NumberColumn(format="percent")})
        st.caption(f"Log loss {probs['log_loss']:.3f}. Postponed or cancelled games "
                   "are voided and count for nobody.")

    st.download_button("Download every prediction (CSV)", df.to_csv(index=False),
                       file_name=f"bob_predictions_{season}.csv", mime="text/csv")

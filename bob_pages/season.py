# bob_pages/season.py — This Season (home page): BOB's live 2026-27 record.
#
# Everything here is read from data/season/predictions_<season>.csv, written by
# the daily GitHub Action (bob_daily.py). Predictions are frozen the morning of
# each game, before tip-off, so this is an honest out-of-sample record.

from datetime import datetime, timedelta

import altair as alt
import pandas as pd
import streamlit as st

import bob_daily as bd
import branding as brand
import cbbd
import season_stats as ss
import slate_contest as sc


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

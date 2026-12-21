# bob_pages/predict.py — Predict any matchup (replaces Head-to-Head + Game Predictor).
#
# One model for every game: the point-in-time game model (game_model.py).
# Tournament games are simply neutral-court games.

import altair as alt
import pandas as pd
import streamlit as st

import game_model as gm
import mm_model as mm
from bob_pages.shared import fmt_pct, load_game_predictor


def render():
    st.title("Predict a game")
    tab_game, tab_bracket = st.tabs(["Any matchup", "March bracket"])
    with tab_game:
        _render_matchup()
    with tab_bracket:
        from bob_pages import bracket
        bracket.render()


def _render_matchup():
    st.markdown(
        "Pick any two D1 teams and where they're playing. BOB gives each side's win "
        "probability. **Tournament game?** Choose *Neutral court*: that's exactly "
        "how BOB scores March games.")

    artifact, ratings = load_game_predictor()
    if artifact is None:
        st.warning("No trained model found. Run `python game_model.py` locally and "
                   "commit `data/game_model.joblib`.")
        return
    model, meta = artifact["model"], artifact["meta"]
    features = meta["features"]
    seasons = sorted(ratings["YEAR"].unique(), reverse=True)
    current = seasons[0] if seasons and seasons[0] > meta["year_max"] else None

    c1, c2, c3 = st.columns([1, 2, 2])
    season = c1.selectbox("Season", seasons, index=0,
                          format_func=lambda y: f"{y - 1}–{str(y)[-2:]}"
                          + (" (now)" if y == current else ""))
    ryear = ratings[ratings["YEAR"] == season]
    teams = sorted(ryear["TEAM"].unique())
    top2 = ryear.nlargest(2, "barthag")["TEAM"].tolist()    # default: the two best
    team_a = c2.selectbox("Team A", teams, index=teams.index(top2[0]))
    team_b = c3.selectbox("Team B", teams, index=teams.index(top2[-1]))
    loc_label = st.radio("Where is it played?",
                         [f"🏠 {team_a} home", "⚖️ Neutral court", f"🏠 {team_b} home"],
                         index=1, horizontal=True)
    location = ("A" if loc_label.endswith(f"{team_a} home")
                else "B" if loc_label.endswith(f"{team_b} home") else "N")

    if season == current:
        st.caption("Using this morning's Barttorvik ratings (refreshed daily by the "
                   "BOB job). Early in the season they still lean on preseason "
                   "projections.")

    if team_a == team_b:
        st.info("Pick two different teams.")
        return
    probs = gm.win_probabilities(team_a, team_b, location, ryear, model, features)
    if probs is None:
        st.warning("One of these teams has no ratings for this season.")
        return
    p_a, p_b = probs
    winner = team_a if p_a >= p_b else team_b

    st.divider()
    st.subheader(f"BOB picks **{winner}**")
    m1, m2 = st.columns(2)
    m1.metric(team_a, fmt_pct(p_a))
    m2.metric(team_b, fmt_pct(p_b))
    chart = pd.DataFrame({"Team": [team_a, team_b], "Win probability": [p_a, p_b]})
    st.altair_chart(alt.Chart(chart).mark_bar().encode(
        x=alt.X("Win probability:Q", scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format="%")),
        y=alt.Y("Team:N", sort="-x", title=None),
        color=alt.Color("Team:N", legend=None),
        tooltip=["Team", alt.Tooltip("Win probability:Q", format=".1%")],
    ).properties(height=120), width="stretch")
    venue = ("neutral court" if location == "N"
             else f"{team_a if location == 'A' else team_b} at home")
    st.caption(
        f"Fair moneyline on {winner}: `{mm.prob_to_american_odds(max(p_a, p_b)):+d}` · "
        f"{venue} · trained on {meta['n_games']:,} games ({meta['year_min']}–"
        f"{meta['year_max']}) using the ratings each team had the morning of each game.")

    with st.expander("Side-by-side ratings"):
        cols = ["barthag", "adjoe", "adjde", "adjt", "sos", "WAB"]
        names = {"barthag": "BARTHAG (win % vs avg team)", "adjoe": "Adj. offense",
                 "adjde": "Adj. defense (lower = better)", "adjt": "Tempo",
                 "sos": "Strength of schedule", "WAB": "Wins above bubble"}
        r = ryear.set_index("TEAM")
        rank = r["barthag"].rank(ascending=False, method="min").astype(int)
        tbl = pd.DataFrame({team_a: r.loc[team_a, cols], team_b: r.loc[team_b, cols]})
        tbl.index = [names[c] for c in cols]
        st.markdown(f"Barttorvik rank: **{team_a} #{rank[team_a]}**, "
                    f"**{team_b} #{rank[team_b]}**")
        st.dataframe(tbl.round(3), width="stretch")

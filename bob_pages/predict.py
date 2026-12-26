# bob_pages/predict.py — Predict any matchup (replaces Head-to-Head + Game Predictor).
#
# One model for every game: the point-in-time game model (game_model.py).
# Tournament games are simply neutral-court games.

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import branding as brand
import game_model as gm
import mm_model as mm
from bob_pages import extras
from bob_pages.shared import fmt_pct, load_game_predictor, mtime


def render():
    st.title("Predict a game")
    tab_game, tab_bracket = st.tabs(["Any matchup", "March bracket"])
    with tab_game:
        _render_matchup()
    with tab_bracket:
        from bob_pages import bracket
        bracket.render()


@st.cache_resource(max_entries=1)
def _model_b(stamp):
    from bob_b import model_b as mb
    return mb.load_model_b()


def absence_features(players, out):
    """BOB-B's four "who's missing" numbers for one team if exactly these players
    sit out (each one treated as a fresh absence)."""
    p = players[players["name"].isin(out)]
    return [p["min_share"].sum(), p["prod_share"].sum(), p["prod_share"].sum(), len(p)]


def what_if_prob(art, ryear, team_a, team_b, location, out_a, out_b):
    """BOB-B's P(team_a wins). `out_*` are absence_features(). Oriented
    the same way as gm.win_probabilities: on a neutral court team_a is listed first."""
    r, feats = ryear.set_index("TEAM"), art["meta"]["features"]
    pos = list(art["model"].classes_).index(1)

    def p_home(h, a, oh, oa, court):
        row = np.r_[r.loc[h, feats].to_numpy(float) - r.loc[a, feats].to_numpy(float),
                    court, np.subtract(oh, oa)]
        return float(art["model"].predict_proba(row[None, :])[0, pos])
    if location == "B":
        return 1 - p_home(team_b, team_a, out_b, out_a, 1.0)
    return p_home(team_a, team_b, out_a, out_b, 0.0 if location == "N" else 1.0)


def _what_if(team_a, team_b, location, ryear, model, features):
    st.subheader("🔮 What if…")
    st.markdown("**…it were played somewhere else?**")
    spots = {f"At {team_a}": "A", "Neutral court": "N", f"At {team_b}": "B"}
    for col, (label, loc) in zip(st.columns(3), spots.items()):
        p = gm.win_probabilities(team_a, team_b, loc, ryear, model, features)[0]
        col.metric(label + (" (chosen)" if loc == location else ""), f"{team_a} {p:.0%}")

    from bob_b import model_b as mb
    players, art = extras.table("players"), _model_b(mtime(mb.MODEL_B_FILE))
    if players.empty or art is None or len(ryear[ryear["TEAM"].isin([team_a, team_b])]) < 2:
        return
    st.markdown("**…someone couldn't play?**")
    out = {}
    for col, team in zip(st.columns(2), (team_a, team_b)):
        p = players[players["team"] == team].sort_values("prod_share", ascending=False)
        worth = {r["name"]: f"{r['name']} ({r['mpg']:.0f} min, {r['prod_share']:.0%} of production)"
                 for r in p.to_dict("records")}
        # start from who BOB-B already counts as out
        gone = p.loc[p["counted"].astype(str).str.lower() == "true", "name"].tolist()
        chosen = col.multiselect(f"Out for {team}", list(worth), default=gone,
                                 format_func=worth.get, key=f"out_{team}")
        out[team] = absence_features(p, chosen)
    full = what_if_prob(art, ryear, team_a, team_b, location, [0] * 4, [0] * 4)
    now = what_if_prob(art, ryear, team_a, team_b, location, out[team_a], out[team_b])
    c1, c2 = st.columns(2)
    c1.metric(f"{team_a}, everyone healthy", f"{full:.0%}")
    c2.metric(f"{team_a}, with those players out", f"{now:.0%}",
              f"{(now - full) * 100:+.0f} points" if out[team_a] != out[team_b] else None,
              delta_color="off")
    st.caption("From BOB-B, the system that accounts for missing players, so it can differ a "
               "little from BOB's number above. Players already chosen are regulars who "
               "missed their team's latest game. BOB-B weighs how much a player does, "
               "not who replaces him.")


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
    st.markdown(f"### {extras.logo_img(winner, 40)}BOB picks {winner}", unsafe_allow_html=True)
    m1, m2 = st.columns(2)
    m1.metric(team_a, fmt_pct(p_a))
    m2.metric(team_b, fmt_pct(p_b))
    chart = pd.DataFrame({"Team": [team_a, team_b], "Win probability": [p_a, p_b]})
    st.altair_chart(alt.Chart(chart).mark_bar().encode(
        x=alt.X("Win probability:Q", scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format="%")),
        y=alt.Y("Team:N", sort="-x", title=None),
        color=alt.Color("Team:N", legend=None, scale=alt.Scale(
            domain=[team_a, team_b], range=extras.pair_colors(team_a, team_b))),
        tooltip=["Team", alt.Tooltip("Win probability:Q", format=".1%")],
    ).properties(height=120), width="stretch")
    venue = ("neutral court" if location == "N"
             else f"{team_a if location == 'A' else team_b} at home")
    st.caption(
        f"Fair moneyline on {winner}: `{mm.prob_to_american_odds(max(p_a, p_b)):+d}` · "
        f"{venue} · trained on {meta['n_games']:,} games ({meta['year_min']}–"
        f"{meta['year_max']}) using the ratings each team had the morning of each game.")

    if season == current:
        _what_if(team_a, team_b, location, ryear, model, features)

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
        brand.swipe_hint()

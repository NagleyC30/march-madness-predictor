# app.py — B.O.B. (Betting on Basketball): the Streamlit site.
#
# BOB is a game-prediction tool first. Seven pages, each in bob_pages/:
#   This Season   the three systems live, today's picks   (season.py)
#   Predict       any matchup + the March bracket          (predict.py, bracket.py)
#   Me vs The BOBs  the weekly 10-game blind contest       (me_vs_bob.py)
#   Teams         who's hot, team explorer               (teams.py)
#   Track Record  backtest, model study, how it works      (track_record.py)
#   Betting Lab   can it beat the closing line? (secondary)(betting.py)
#   BOB vs B vs I three systems on identical games         (compare.py)
#
# Live data is written by the daily GitHub Action (bob_daily.py) into data/,
# so the site itself never calls an API and loads instantly.

import streamlit as st

import branding as brand

st.set_page_config(
    page_title=f"{brand.APP_NAME} — {brand.APP_TAGLINE}",
    page_icon=brand.APP_ICON,
    layout="wide",
    initial_sidebar_state="auto",
)
brand.render_logo()

from bob_pages import betting, compare, me_vs_bob, predict, privacy, season, teams, track_record  # noqa: E402

if st.query_params.get("page") == "privacy":      # its own address, for Google
    privacy.render()
    st.stop()

PAGES = {
    "This Season": (season.render, "All three, live"),
    "Predict": (predict.render, "Any matchup"),
    "Me vs The BOBs": (me_vs_bob.render, "This week's 10 games"),
    "Teams": (teams.render, "Who's hot + every stat"),
    "Track Record": (track_record.render, "Backtest + model study"),
    "Betting Lab": (betting.render, "Can it beat the line?"),
    "BOB vs B vs I": (compare.render, "Deep dive + backtest"),
}

st.sidebar.caption(f"**{brand.APP_TAGLINE}** · NCAA men's basketball game "
                   "predictions, measured honestly.")
page = st.sidebar.radio("Navigate", list(PAGES),
                        captions=[c for _, c in PAGES.values()])
st.sidebar.divider()
brand.theme_selector()
st.sidebar.caption("⚠️ Educational project. Nothing here is betting advice. "
                   "[Privacy](/?page=privacy)")

PAGES[page][0]()

# app.py — B.O.B. (Betting on Basketball): the Streamlit site.
#
# BOB is a game-prediction tool first. Six pages, each in bob_pages/:
#   This Season   live 2026-27 record, today's picks       (season.py)
#   Predict       any matchup + the March bracket          (predict.py, bracket.py)
#   Me vs BOB     the weekly 10-game blind contest         (me_vs_bob.py)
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
    initial_sidebar_state="expanded",
)
brand.render_logo()

from bob_pages import betting, compare, me_vs_bob, predict, season, track_record  # noqa: E402

PAGES = {
    "This Season": (season.render, "BOB's live record"),
    "Predict": (predict.render, "Any matchup"),
    "Me vs BOB": (me_vs_bob.render, "This week's 10 games"),
    "Track Record": (track_record.render, "Backtest + model study"),
    "Betting Lab": (betting.render, "Can it beat the line?"),
    "BOB vs B vs I": (compare.render, "Three systems, same games"),
}

st.sidebar.title(f"{brand.APP_ICON} {brand.APP_NAME}")
st.sidebar.caption(f"**{brand.APP_TAGLINE}** · NCAA men's basketball game "
                   "predictions, measured honestly.")
page = st.sidebar.radio("Navigate", list(PAGES),
                        captions=[c for _, c in PAGES.values()])
st.sidebar.divider()
brand.theme_selector()
st.sidebar.caption("⚠️ Educational project. Nothing here is betting advice.")

PAGES[page][0]()

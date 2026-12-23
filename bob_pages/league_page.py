# bob_pages/league_page.py — the Family league tab on Me vs The BOBs: standings
# for members, plus the guest list for the owner. Rules live in league.py.

from datetime import datetime

import pandas as pd
import streamlit as st

import bob_daily as bd
import cbbd
import contest as ct
import league as lg
import slate_contest as sc


def _invites(members):
    st.subheader("✉️ Guest list")
    st.markdown("Add someone's **Google** address and the name everyone will see. The site doesn't "
                "send email: send them the link yourself and tell them to press "
                "**Sign in with Google** on this page.")
    with st.form("invite", clear_on_submit=True):
        c1, c2, c3 = st.columns([3, 2, 1], vertical_alignment="bottom")
        email = c1.text_input("Google email")
        name = c2.text_input("Name", max_chars=24)
        if c3.form_submit_button("Invite", type="primary", width="stretch"):
            try:
                ct.invite(email, name)
            except ValueError as e:
                st.error(str(e))
            else:
                st.rerun()
    for m in members[members["active"]].itertuples():
        c1, c2, c3 = st.columns([2, 3, 1], vertical_alignment="center")
        c1.text(m.name)
        c2.text(m.email)
        c3.button("Remove", key=f"remove_{m.player}", width="stretch",
                  on_click=ct.remove_member, args=(m.player,))
    st.caption("Only you see the addresses. To change a name, invite the same address again. "
               "Removing someone keeps their picks; inviting them again brings their record back.")


def _standings(viewer, members, owner_name):
    slates = sc.load_slates()
    if slates.empty:
        return
    results = sc.results_from_predictions(bd.load_predictions(int(slates["season"].max())))
    began = pd.to_datetime(members["added_utc"], utc=True).min().tz_convert(cbbd.ET)
    who = lg.names(members, owner_name)
    who[viewer.id] = "You"
    picks = lg.valid_picks(slates, ct.load_picks(None))
    done = lg.finished_games(slates, results, sc.load_bobs(slates), began.date().isoformat())
    today = datetime.now(cbbd.ET).date().isoformat()
    span = st.segmented_control("Standings for", ["Season", "This week"], default="Season",
                                required=True, key="league_span", label_visibility="collapsed")
    if span == "This week":
        done = done[(done["week_start"] <= today) & (done["week_end"] >= today)]
    if done.empty:
        st.info("No finished games yet. The standings start with the first game played after "
                "the first invite.")
        return
    t = lg.standings(done, picks, who, lg.weeks_over(slates, results))
    if span == "This week":
        t = t.drop(columns="Weeks won")
    st.dataframe(t, hide_index=True, width="stretch", column_config={
        "Accuracy": st.column_config.NumberColumn(format="%.0f%%", help="Of the games they picked")})
    st.caption(f"Every contest game since {began:%b} {began.day}, when the league began. The most "
               "right picks leads. A game you don't pick isn't right, so it pays to pick all 10. "
               "Winning a week means the most right that week; ties count for everyone.")


def render(viewer, members, owner_name, google_ready):
    st.subheader("👪 Family league")
    if members["active"].any():
        _standings(viewer, members, owner_name)
    else:
        st.info("Nobody has been invited yet. Add the first person below.")
    if viewer.owner:
        if not google_ready:
            st.warning("Google sign-in isn't set up yet, so invited people can't sign in. "
                       "The steps are in LEAGUE.md.")
        _invites(members)

# bob_pages/league_page.py — the Family league tab on Me vs The BOBs: standings
# and the weekly recap picture for members, plus the guest list for the owner. Rules live in league.py.

from datetime import date, datetime

import pandas as pd
import streamlit as st

import branding as brand
import bob_daily as bd
import cbbd
import contest as ct
import league as lg
import recap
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
    bobs = sc.load_bobs(slates)
    since = began.date().isoformat()
    done = lg.finished_games(slates, results, bobs, since)
    today = datetime.now(cbbd.ET).date().isoformat()
    c1, c2 = st.columns(2)
    span = c1.segmented_control("Standings for", ["Season", "This week"], default="Season",
                                required=True, key="league_span", label_visibility="collapsed")
    # the confidence game appears with the first week that has it
    game = "Straight up"
    if slates["week_start"].map(sc.has_points).any():
        game = c2.segmented_control("Game", ["Straight up", "Confidence"], default="Straight up",
                                    required=True, key="league_game", label_visibility="collapsed")
    points = game == "Confidence"
    whole = done
    if points:
        done = done[done["week_start"].map(sc.has_points)]
    if span == "This week":
        done = done[(done["week_start"] <= today) & (done["week_end"] >= today)]
    if done.empty:
        st.info("No finished games here yet. " + (
            f"Confidence points begin the week of {_day(sc.CONFIDENCE_START)}." if points else
            "The standings start with the first game played after the first invite."))
        _recap(whole, slates, results, bobs, picks, lg.names(members, owner_name), since)
        return
    t = lg.standings(done, picks, who, lg.weeks_over(slates, results),
                     sc.bob_points(slates, bobs) if points else None)
    if span == "This week":
        t = t.drop(columns="Weeks won")
    st.dataframe(t, hide_index=True, width="stretch", column_config={
        "Accuracy": st.column_config.NumberColumn(format="%.0f%%", help="Of the games they picked")})
    brand.swipe_hint()
    if points:
        st.caption(f"Every contest game since the week of {_day(sc.CONFIDENCE_START)}. A right pick "
                   "earns its confidence points: 10 for your surest game of the week, down to 1. "
                   "Each BOB ranks its own picks the same way, by its own percentages. The most "
                   "points that week wins it; ties count for everyone.")
    else:
        _straight_note(began)
    _recap(whole, slates, results, bobs, picks, lg.names(members, owner_name), since)


def _day(iso):
    d = date.fromisoformat(iso)
    return f"{d:%b} {d.day}"


def _recap(done, slates, results, bobs, picks, who, since):
    """The week as a picture to download. Names, not "You": it's for everyone."""
    ids = recap.weeks(done)
    if not ids:
        return
    st.subheader("📸 Weekly recap")
    starts = done.drop_duplicates("slate_id").set_index("slate_id")["week_start"]
    sid = st.selectbox("Week", ids, format_func=lambda s: f"Week of {_day(starts[s])}",
                       key="recap_week")
    png = recap.draw(recap.build(sid, slates, results, bobs, picks, who, since))
    st.image(png, width=540)
    st.download_button("Download picture", png, f"bob-recap-{starts[sid]}.png", "image/png",
                       type="primary")
    st.caption("Ready to share by Monday morning, once Sunday's games are scored. On a phone "
               "you can also press and hold the picture to save or share it.")


def _straight_note(began):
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

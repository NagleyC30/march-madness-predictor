# bob_pages/privacy.py — the privacy policy, at <site>/?page=privacy. Google asks
# for its address when you publish the family league's sign-in (LEAGUE.md). Keep it
# true: change it whenever contest.py stores something new about a person.

import streamlit as st

POLICY = """
B.O.B. (Betting on Basketball) is a personal, non-commercial college basketball
project. You can read the whole site without signing in. Signing in with Google is
only for people invited to the family league.

**What the site gets from Google.** When you sign in, Google shares your name, email
address and basic profile details (such as your profile picture). The site uses only
your email address, to check whether you're on the guest list. It never sees your
Google password and can't read your email, contacts or files.

**What the site saves.** The guest list holds your email address, the name the owner
gave you, and the date you were invited. Your game picks and March brackets are saved
with the time you made them.

**Who can see it.** Only the site's owner sees your email address. Other league
members see your name, picks and results.

**Cookies.** Signing in puts a cookie in your browser that keeps you signed in for up
to 30 days. Signing out removes it.

**Who handles the data.** The site runs on Streamlit Community Cloud, and its picks
are kept in a hosted database. Your information is never sold and never used for ads.
Team logos load from collegefootballdata.com, which sees your visit like any site you
load a picture from.

**Removing your data.** Ask the owner, the person who invited you, to take you off the
list or delete your information. You can also disconnect the site in your Google
Account under third-party connections.

Last updated December 23, 2026.
"""


def render():
    st.title("Privacy policy")
    st.markdown(POLICY)
    st.link_button("Go to B.O.B.", "/", type="primary")

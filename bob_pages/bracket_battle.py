# bob_pages/bracket_battle.py — the March bracket tab on Me vs The BOBs.
#
# Fill in all 63 games before the first round-of-64 tip. The BOBs' brackets stay
# hidden until you lock yours (or the games start), then everyone is scored the
# ESPN way. Until this year's field is out, it's a practice run on last March's
# field, against the bracket BOB really made. Logic lives in bracket_contest.py;
# brackets are stored by contest.py.

import html

import pandas as pd
import streamlit as st

import branding as brand
import bob_daily as bd
import bracket_contest as bc
import cbbd
import contest as ct
import mm_model as mm
from bob_pages import extras


def _clock(d):
    d = d.astimezone(cbbd.ET)
    return f"{d:%A, %b} {d.day}, {d.strftime('%I:%M %p').lstrip('0')} ET"


def _names(field):
    """slot -> 'Texas', or 'N.C. State / Texas' until that play-in is decided."""
    return {r.slot: f"{r.team} / {r.alt}" if r.alt else r.team
            for r in field.itertuples(index=False)}


def _pick(key, game, slot):
    st.session_state[key] = bc.set_pick(st.session_state[key], game, slot)


def _fill(key, field):
    st.session_state[key] = bc.fill_by_seed(st.session_state[key], field)


def _clear(key):
    st.session_state[key] = {}


def _finish(key, done):
    """Score the practice bracket, or start a new one."""
    st.session_state[f"{key}_done"] = done
    if not done:
        _clear(key)


def _read_only(game, picks, seeds, names, results):
    """A finished or someone else's game: the pick in bold, marked once it's played."""
    lines = []
    for s in bc.contestants(game, picks):
        text = "—" if s is None else f"{extras.logo_img(names[s], 18)}{seeds[s]} {html.escape(names[s])}"
        if s is not None and picks.get(game) == s:
            mark = "" if game not in results else " ✅" if results[game] == s else " ❌"
            text = f"<b>{text}{mark}</b>"
        else:
            text = f"<span style='opacity:.65'>{text}</span>"
        lines.append(text)
    with st.container(border=True):
        st.markdown("<br>".join(lines), unsafe_allow_html=True)


def _game(game, picks, field, names, key, editable, results):
    seeds = dict(zip(field["slot"], field["seed"]))
    if not editable:
        return _read_only(game, picks, seeds, names, results)
    logos = extras.logos()
    with st.container(border=True, gap="xxsmall"):
        for i, s in enumerate(bc.contestants(game, picks)):
            if s is None:
                st.button("—", key=f"{key}_{game}_{i}", disabled=True, width="stretch")
                continue
            chosen = picks.get(game) == s
            team = names[s].split(" / ")[0]
            logo = f"![]({logos[team]}) " if team in logos and "/" not in names[s] else ""
            st.button(f"{logo}{seeds[s]} {names[s]}", key=f"{key}_{game}_{i}",
                      type="primary" if chosen else "secondary", width="stretch",
                      on_click=_pick, args=(key, game, s))


def _columns(rounds, picks, field, names, key, editable, results):
    for col, (label, games) in zip(st.columns(len(rounds)), rounds):
        with col:
            st.markdown(f"**{label}**")
            for g in games:
                _game(g, picks, field, names, key, editable, results)


def _sheet(picks, field, key, editable, results):
    """The bracket itself, one region at a time."""
    names = _names(field)
    regions = field.drop_duplicates("region")["region"].tolist()
    left = {r: sum(g not in picks for g in _region_games(i)) for i, r in enumerate(regions)}
    left["Final Four"] = sum(g not in picks for g in (60, 61, 62))
    view = st.segmented_control(
        "Part of the bracket", list(left), default=regions[0], key=f"{key}_view", required=True,
        format_func=lambda r: f"{r} ({left[r]} left)" if editable and left[r] else r,
        label_visibility="collapsed")
    if view == "Final Four":
        _columns([(f"{regions[0]} v {regions[1]}", [60]), (f"{regions[2]} v {regions[3]}", [61]),
                  ("Championship", [62])], picks, field, names, key, editable, results)
        return
    i = regions.index(view)
    _columns([(mm.ROUND_LABELS[r], range(bc.STARTS[r] + i * n, bc.STARTS[r] + (i + 1) * n))
              for r, n in (("R64", 8), ("R32", 4), ("S16", 2), ("E8", 1))],
             picks, field, names, key, editable, results)


def _region_games(i):
    return [bc.STARTS[r] + i * n + k
            for r, n in (("R64", 8), ("R32", 4), ("S16", 2), ("E8", 1)) for k in range(n)]


def standings(brackets, results, names):
    """One row per bracket, best first. ``brackets`` is {name: {game: slot}}."""
    rows = []
    for name, picks in brackets.items():
        s = bc.score(picks, results)
        rows.append({"Bracket": name, "Points": s["total"], "Can still reach": s["possible"],
                     **{r: s[r] for r in bc.ROUNDS}, "Champion": names.get(picks.get(62), "—")})
    return pd.DataFrame(rows).sort_values(["Points", "Can still reach"], ascending=False)


def _table(brackets, results, field):
    names = _names(field)
    t = standings(brackets, results, names)
    if len(results) == bc.N_GAMES:
        t = t.drop(columns="Can still reach")
    size = {r: sum(bc.round_of(g) == r for g in results) for r in bc.ROUNDS}
    st.dataframe(t, hide_index=True, width="stretch", column_config={
        r: st.column_config.NumberColumn(label, help=f"Right picks, of {size[r]} played",
                                         format=f"%d/{size[r]}")
        for r, label in zip(bc.ROUNDS, ("R64", "R32", "Sweet 16", "Elite 8", "Final 4", "Title"))})
    brand.swipe_hint()
    st.caption("A pick scores when that team wins that round: 10, 20, 40, 80, 160 and 320 "
               f"points. A perfect bracket is {bc.MAX_POINTS:,}.")


def _differences(brackets, results, field):
    """Every game where the brackets don't all agree."""
    names = _names(field)
    rows = []
    for g in range(bc.N_GAMES):
        picks = {n: p.get(g) for n, p in brackets.items()}
        if len(set(picks.values())) > 1:
            rows.append({"Round": mm.ROUND_LABELS[bc.round_of(g)],
                         **{n: names.get(s, "—") for n, s in picks.items()},
                         "Winner": names.get(results.get(g), "")})
    if rows and len(brackets) > 1:
        with st.expander(f"Where the brackets differ ({len(rows)} games)"):
            st.dataframe(pd.DataFrame(rows[::-1]), hide_index=True, width="stretch")


def _bobs(year):
    return {bc.SYSTEMS[s]: picks for s, (picks, _) in bc.load_bobs(year).items()}


@st.fragment
def _practice(field):
    year = int(field.attrs["year"])
    key = f"bracket_practice_{year}"
    picks = st.session_state.setdefault(key, {})
    done = st.session_state.get(f"{key}_done", False)
    st.info(f"This year's field comes out on Selection Sunday. Until then, practice on "
            f"**{year}'s** field: no peeking at who won! Nothing here is saved, and it "
            "never counts. You're up against the bracket BOB really made that year.")
    results = bc.load_results(year) if done else {}
    if done:
        brackets = {"You": picks, **_bobs(year)}
        _table(brackets, results, field)
        _differences(brackets, results, field)
        st.button("Try again", key=f"{key}_again", on_click=_finish, args=(key, False))
    else:
        _tools(key, picks, field)
        st.button("Score my practice bracket", type="primary", disabled=len(picks) < bc.N_GAMES,
                  key=f"{key}_score", on_click=_finish, args=(key, True))
    _sheet(picks, field, key, not done, results)


def _tools(key, picks, field):
    c1, c2, c3 = st.columns([2, 2, 1], vertical_alignment="center")
    c1.progress(len(picks) / bc.N_GAMES, f"{len(picks)} of {bc.N_GAMES} games picked")
    c2.button("Fill the empty games with the better seed", key=f"{key}_fill", width="stretch",
              disabled=len(picks) == bc.N_GAMES, on_click=_fill, args=(key, field))
    c3.button("Clear", key=f"{key}_clear", width="stretch", disabled=not picks,
              on_click=_clear, args=(key,))


def _family(year, viewer, names, shut):
    """The other players' brackets: locked ones, or every saved one once closed."""
    if not viewer or len(names) < 2:
        return {}
    return {names[p]: bc.clean(e["picks"]) for p, e in ct.load_brackets(year).items()
            if p != viewer.id and p in names and (shut or e["locked"])}


@st.fragment
def _live(field, viewer, names):
    year = int(field.attrs["year"])
    closes, shut = bc.deadline(field), bc.closed(field)
    # a visitor sees the owner's bracket, and only once everyone's is closed
    entry = ct.load_bracket(year, viewer.id if viewer else ct.OWNER) if viewer or shut else None
    you = "You" if viewer else "Owner"
    saved = bc.clean(entry["picks"]) if entry else {}
    results = bc.load_results(year)
    if shut or (entry and entry["locked"]):
        brackets = {**({you: saved} if saved else {}), **_family(year, viewer, names, shut),
                    **_bobs(year)}
        if not shut:
            st.success(f"🔒 Your bracket is locked. Games start {_clock(closes)}.")
        elif not saved:
            st.caption(f"{you} didn't save a bracket before the first tip.")
        if len(brackets) > bool(saved):
            _table(brackets, results, field)
            _differences(brackets, results, field)
        if not _bobs(year):
            st.caption("The BOBs fill in theirs once the Opening Round is over, just before "
                       "the round of 64.")
        if brackets:
            who = st.selectbox("Show bracket", list(brackets))
            _sheet(brackets[who], field, f"bracket_view_{year}_{who}", False, results)
        return

    st.markdown(f"Brackets close **{_clock(closes)}**, when the first game tips. Your last "
                "saved bracket is the one that counts, even if you never press lock. The BOBs' "
                "brackets appear once you lock yours.")
    if not viewer:
        st.caption("👀 View-only. Sign in above to fill in your own bracket.")
        return
    key = f"bracket_{year}"
    if key not in st.session_state:
        st.session_state[key] = saved
    picks = st.session_state[key]
    _tools(key, picks, field)
    c1, c2, c3 = st.columns([1, 1, 2], vertical_alignment="center")
    save = c1.button("💾 Save", key=f"{key}_save", width="stretch", disabled=picks == saved)
    lock = c2.button("🔒 Lock my bracket", key=f"{key}_lock", type="primary", width="stretch",
                     disabled=len(picks) < bc.N_GAMES,
                     help="Final: a locked bracket can't be changed. Pick all 63 games first.")
    if save or lock:
        try:
            ct.save_bracket(year, picks, closes, lock=lock, player=viewer.id)
        except ValueError as e:
            st.error(str(e))
        except Exception:  # noqa: BLE001 — the database refused or is unreachable
            st.error("That didn't save. Reload the page and try again.")
        else:
            st.rerun()
    if picks != saved:
        c3.markdown("⚠️ **Not saved yet**")
    elif entry:
        c3.caption("✅ Saved")
    if (field["alt"] != "").any():
        st.caption("Two names on one line: they play each other in the Opening Round, and "
                   "your pick goes to whichever team wins.")
    _sheet(picks, field, key, True, {})


def current_year():
    """This season's year once its field is out, else None."""
    year = bd.season_for(pd.Timestamp.now(tz=cbbd.ET).date())
    return year if year in bc.years() else None


def render(viewer, names):
    """``viewer`` is a league.Player or None; ``names`` maps player ids to names."""
    year = current_year()
    practice = year is None
    years = bc.years()
    if practice and not years:
        st.info("The bracket opens on Selection Sunday.")
        return
    field = bc.load_field(years[0] if practice else year)
    field.attrs["year"] = years[0] if practice else year
    st.subheader(f"🏆 March bracket {field.attrs['year']}" + (" · practice" if practice else ""))
    if practice:
        _practice(field)
    else:
        _live(field, viewer, names)

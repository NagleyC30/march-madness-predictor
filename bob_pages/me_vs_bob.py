# bob_pages/me_vs_bob.py — Me vs BOB: the weekly 10-game blind contest.
#
# Every Sunday the daily job (bob_daily.py) picks next week's 10 games and
# freezes BOB's picks. Here you lock yours before each tip-off; BOB's pick is
# revealed only after you lock (or the game tips). Results are filled in
# automatically from the next morning's CBBD finals, so there's nothing to
# enter by hand. Logic lives in slate_contest.py; picks are stored by
# contest.py (Postgres in the cloud, a CSV locally).

import hmac
import os
from datetime import date

import streamlit as st

import bob_daily as bd
import contest as ct
import slate_contest as sc

STATE_BADGE = {
    "open": "🟢 Open",
    "picked": "🔒 Locked in",
    "missed": "⏭️ Missed — dropped",
    "final": "🏁 Final",
    "void": "🚫 Postponed — dropped",
}


# ── Owner gate ──────────────────────────────────────────────────
# Anyone with the link can browse this page, but only the owner can save drafts
# or lock picks (the picks store has no per-person identity). Set an owner
# password as the Streamlit secret `owner_password` (or env OWNER_PASSWORD).
# Fails closed: with Postgres storage and no password set, nobody can pick.
# Local CSV dev with no password set stays open so tests and dev keep working.

def _owner_password():
    pw = os.environ.get("OWNER_PASSWORD")
    if not pw:
        try:
            pw = st.secrets.get("owner_password")
        except Exception:        # no secrets file
            pw = None
    return str(pw) if pw else None


def _is_owner():
    pw = _owner_password()
    if pw is None:
        return ct.storage_backend() == "csv"
    return bool(st.session_state.get("bob_owner"))


def _owner_signin():
    """Sidebar-free sign-in box; sets session_state['bob_owner']."""
    pw = _owner_password()
    if pw is None:
        if ct.storage_backend() != "csv":
            st.caption("👀 View-only. Picking is turned off because no owner "
                       "password is configured.")
        return
    if st.session_state.get("bob_owner"):
        c1, c2 = st.columns([4, 1])
        c1.caption("🔓 Signed in as owner. You can lock picks.")
        if c2.button("Sign out", key="owner_out"):
            st.session_state["bob_owner"] = False
            st.rerun()
        return
    with st.expander("🔑 Owner sign-in (picking is view-only for everyone else)"):
        with st.form("owner_form", clear_on_submit=True):
            entered = st.text_input("Owner password", type="password")
            if st.form_submit_button("Sign in"):
                if hmac.compare_digest(entered.encode(), pw.encode()):
                    st.session_state["bob_owner"] = True
                    st.rerun()
                else:
                    st.error("Wrong password.")


def _day(d):
    d = date.fromisoformat(str(d))       # no %-d: it crashes strftime on Windows
    return f"{d:%a %b} {d.day}"


def _week_label(week_start):
    d = date.fromisoformat(week_start)
    return f"Week of {d:%b} {d.day}, {d.year}"


def _when(g):
    tip = g.tip_et.lstrip("0") if g.tip_et else ""
    return f"{_day(g.date)}, {tip} ET" if tip else f"{_day(g.date)} (time TBA)"


def _matchup(g):
    if g.neutral:
        return f"**{g.away}** vs **{g.home}** (neutral)"
    return f"**{g.away}** @ **{g.home}**"


def _fmt_rank(value, rank, fmt="{:.1f}"):
    """'118.2 (#20)'; a stat with no rank yet (nobody has played) shows a dash."""
    if rank in ("", None) or value in ("", None):
        return "— (no games yet)"
    return f"{fmt.format(float(value))} (#{int(rank)})"


def _stats_block(g, stats):
    """Away/home stat table for one game, from the frozen snapshot."""
    a = stats.get((g.game_id, "away"))
    h = stats.get((g.game_id, "home"))
    if a is None or h is None:
        return
    def rec(t):
        return f"{t['record']} ({t['conf_record']} conf)" if t["conf_record"] else t["record"]
    def rest(t):
        return t["rest"] or "—"
    basic = (
        f"| | {g.away} | {g.home} |\n|---|---|---|\n"
        f"| Record | {rec(a)} | {rec(h)} |\n"
        f"| T-Rank | #{a['trank'] or '—'} | #{h['trank'] or '—'} |\n"
        f"| Adj. offense | {_fmt_rank(a['adjoe'], a['adjoe_rank'])} | {_fmt_rank(h['adjoe'], h['adjoe_rank'])} |\n"
        f"| Adj. defense | {_fmt_rank(a['adjde'], a['adjde_rank'])} | {_fmt_rank(h['adjde'], h['adjde_rank'])} |\n"
        f"| Rest before game | {rest(a)} | {rest(h)} |"
    )
    st.markdown(basic)
    with st.expander("Scouting stats"):
        st.markdown(
            f"| | {g.away} | {g.home} |\n|---|---|---|\n"
            f"| Tempo (poss/40 min) | {_fmt_rank(a['adjt'], a['adjt_rank'])} | {_fmt_rank(h['adjt'], h['adjt_rank'])} |\n"
            f"| Strength of schedule | {_fmt_rank(a['sos'], a['sos_rank'], '{:.3f}')} | {_fmt_rank(h['sos'], h['sos_rank'], '{:.3f}')} |\n"
            f"| Wins above bubble | {_fmt_rank(a['wab'], a['wab_rank'], '{:+.1f}')} | {_fmt_rank(h['wab'], h['wab_rank'], '{:+.1f}')} |"
        )
        st.caption("Adjusted offense and defense are points per 100 possessions against "
                   "an average D1 team (lower defense is better). Tempo: #1 = fastest. "
                   "Early in the season these are mostly Barttorvik's preseason projections.")


def _game_card(g, stats):
    with st.container(border=True):
        top, badge = st.columns([4, 2])
        lock_note = ("picks close at tip-off" if g.tip_et
                     else "picks close at 12:00 a.m. ET that day")
        top.markdown(f"{_matchup(g)}  \n<small>{_when(g)} · {lock_note}</small>",
                     unsafe_allow_html=True)
        badge.markdown(f"**{STATE_BADGE[g.state]}**")
        _stats_block(g, stats)

        if g.state == "open" and not _is_owner():
            st.caption("👀 View-only. Only the owner can pick. BOB's pick stays "
                       "hidden until the owner locks in.")
            return
        if g.state == "open":
            teams = [g.away, g.home]
            draft = g.draft_pick if g.draft_pick in teams else None
            choice = st.radio("Your pick", teams, horizontal=True,
                              key=f"pick_{g.game_id}",
                              index=teams.index(draft) if draft else None)
            c1, c2, _ = st.columns([1, 1, 2])
            if c1.button("💾 Save draft", key=f"draft_{g.game_id}",
                         disabled=choice is None or choice == draft):
                try:
                    sc.save_draft(g._asdict(), choice)
                    st.rerun()
                except ValueError as e:
                    st.error(str(e))
            if c2.button("🔒 Lock my pick", key=f"lock_{g.game_id}",
                         disabled=choice is None, type="primary"):
                try:
                    sc.lock_pick(g._asdict(), choice)
                    st.rerun()
                except ValueError as e:          # incl. contest.AlreadyPicked
                    st.error(str(e))
            if draft:
                st.caption(f"💾 Draft saved: **{draft}**. It's not locked and won't count "
                           "unless you lock it before tip-off.")
            st.caption("🏀 BOB's pick stays hidden until you lock yours.")
            return

        model_line = f"🏀 BOB: **{g.model_pick}** ({g.model_prob_pick:.1%})"
        if g.state in ("picked", "final"):
            you = f"🧑 You: **{g.user_pick}**"
            if g.state == "final":
                you += " ✅" if g.user_correct else " ❌"
                model_line += " ✅" if g.model_correct else " ❌"
            st.markdown(f"{you} &nbsp;·&nbsp; {model_line}")
        else:
            st.markdown(model_line)
            if g.state == "missed" and g.draft_pick:
                st.caption(f"You saved a draft ({g.draft_pick}) but didn't lock it, "
                           "so this game doesn't count.")

        if g.state == "picked" and g.locked:
            st.caption("⏳ Scored automatically the morning after the game.")
        elif g.state == "final":
            st.caption(f"Winner: {g.winner}")


def _scoreboard(board):
    sb = sc.scoreboard(board)
    st.subheader("🏆 Slate scoreboard")
    if sb["n"] == 0:
        st.info("No results yet. Lock your picks; each game is scored "
                "automatically the morning after it's played.")
        return
    c1, c2, c3 = st.columns(3)
    c1.metric("🧑 You", f"{sb['user_w']}–{sb['n'] - sb['user_w']}",
              f"{sb['user_w'] / sb['n']:.0%} correct")
    c2.metric("🏀 BOB", f"{sb['model_w']}–{sb['n'] - sb['model_w']}",
              f"{sb['model_w'] / sb['n']:.0%} correct")
    lead = sb["user_w"] - sb["model_w"]
    c3.metric("Lead", "Even" if lead == 0 else (f"You +{lead}" if lead > 0
                                                 else f"BOB +{-lead}"))
    if sb["disagree"]:
        st.markdown(f"**When you disagreed** ({sb['disagree']} games): you were right "
                    f"**{sb['dis_user']}**, BOB **{sb['dis_model']}**. "
                    f"You agreed on {sb['agree']}.")
    st.caption(f"Missed picks ({sb['missed']}) and postponed games "
               f"({sb.get('void', 0)}) don't count for either side.")


def render():
    st.title("🧑 Me vs 🏀 BOB")
    st.markdown(
        "Every Sunday BOB picks **10 games for the coming week**: a mix of "
        "coin flips and quality matchups (both teams good, no team twice) and "
        "freezes its picks. You pick the same games blind. Each game locks at "
        "**tip-off**; a game you don't pick is dropped from both records. Results "
        "are scored automatically.")

    _owner_signin()

    ok, hint = ct.check_storage()
    if not ok:
        st.error("**Can't reach the picks database, so the slate is paused.**  \n" + hint)
        return

    slates = sc.load_slates()
    if slates.empty:
        st.info("No slate yet. The daily job builds one every Sunday (or run "
                "`python bob_daily.py --slate`).")
        return

    results = sc.results_from_predictions(
        bd.load_predictions(int(slates["season"].max())))
    board = sc.game_board(slates, sc.slate_picks(), drafts_df=sc.drafts(),
                          results=results)
    try:
        if sc.sync_results(board):          # keep the picks store in step
            board = sc.game_board(slates, sc.slate_picks(), drafts_df=sc.drafts(),
                                  results=results)
    except Exception:  # noqa: BLE001 — the board is right either way
        pass
    weeks = (board.drop_duplicates("slate_id")[["slate_id", "week_start"]]
             .sort_values("week_start", ascending=False))
    current = sc.current_slate_id(slates)
    today = date.today().isoformat()
    this_week = set(slates[(slates.week_start <= today)
                           & (slates.week_end >= today)].slate_id)
    ids = weeks.slate_id.tolist()
    starts = weeks.set_index("slate_id").week_start
    sel = st.selectbox("Week", ids, index=ids.index(current) if current in ids else 0,
                       format_func=lambda s: _week_label(starts[s])
                       + ("  (this week)" if s in this_week else ""))

    week = board[board.slate_id == sel].sort_values(["lock_at", "game_id"])
    snap = sc.load_stats(sel)
    stats = {(r["game_id"], r["side"]): r for r in snap.to_dict("records")}
    n_open = int((week.state == "open").sum())
    if n_open:
        nxt = week[week.state == "open"].iloc[0]
        st.markdown(f"**{n_open} game{'s' if n_open != 1 else ''} still open.** "
                    f"Next lock: {_when(nxt)}.")
        drafted = week[(week.state == "open") & week.draft_pick.notna()]
        if len(drafted) and _is_owner():
            if st.button(f"🔒 Lock all saved drafts ({len(drafted)})", key="lock_drafts"):
                n, errors = sc.lock_saved_drafts(week)
                for e in errors:
                    st.error(e)
                if n and not errors:
                    st.rerun()
            st.caption("Locks each open game exactly as drafted. BOB's picks for "
                       "those games are revealed right after.")
    if not snap.empty:
        as_of = date.fromisoformat(str(snap["as_of"].iloc[0]))
        st.caption(f"Team stats are frozen as of {as_of:%a %b} {as_of.day}, the numbers "
                   "BOB used for its picks. Anything newer (injuries, last night's "
                   "game) is yours to bring.")
    for g in week.itertuples(index=False):
        _game_card(g, stats)

    st.divider()
    _scoreboard(board)

    past = board[board.state.isin(["final", "missed", "void"])]
    if not past.empty:
        with st.expander(f"All past slate games ({len(past)})"):
            t = past.assign(
                Game=past.away + " at " + past.home,
                You=past.user_pick.fillna("—"),
                Result=past.winner.fillna("—"),
                Status=past.state.map(STATE_BADGE),
            )[["date", "Game", "You", "model_pick", "Result", "Status"]].rename(
                columns={"date": "Date", "model_pick": "BOB"})
            st.dataframe(t[::-1], hide_index=True, width="stretch")

# bob_pages/compare.py — BOB vs BOB-B vs BOB-I: three systems, identical games.
#
#   BOB    gradient boosting on Barttorvik rating diffs (game_model.py)
#   BOB-B  BOB + player availability from box scores (bob_b/)
#   BOB-I  information theory: features by mutual information, a maximum-entropy
#          model, and selection by entropy and KL divergence (bob_i/)
#
# Backtest numbers come from data/bob_i/compare_backtest.csv (python -m
# bob_i.compare); the live season joins BOB's frozen file with the BOB-B and
# BOB-I shadow files by game_id. All arenas use only games every competing
# system predicted.

import os
from datetime import date

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import bob_daily as bd
from bob_i import compare as cmp
from bob_i import info
from bob_i import line_value as lv
from bob_i import policy as pol

# Categorical slots 1-3 of the validated default palette, fixed per system so a
# system keeps its colour whichever others are on screen. The market is a
# neutral reference, never a competitor colour.
COLORS = {"BOB": "#257de0", "BOB-B": "#f47230", "BOB-I": "#00b894",
          "Market (reference)": "#8c8c8c"}
BLURB = {
    "BOB": "Gradient-boosted trees on 34 Barttorvik rating differences + home court.",
    "BOB-B": "BOB + who's missing: rotation players absent from recent box scores.",
    "BOB-I": "Information theory: mutual-information features, a maximum-entropy "
             "model, locks by entropy and bets by KL divergence from the market.",
}


def _pct(x):
    return "—" if pd.isna(x) else f"{x:.1%}"


def _bits(x, sign=False):
    return "—" if pd.isna(x) else (f"{x:+.4f}" if sign else f"{x:.4f}")


def _color(systems):
    dom = [s for s in COLORS if s in systems]
    return alt.Scale(domain=dom, range=[COLORS[s] for s in dom])


@st.cache_data
def _backtest(mtime):
    return cmp.load_backtest()


@st.cache_data
def _live(season, mtimes):
    return cmp.build_live(season)


@st.cache_data
def _thresholds(mtime):
    p = cmp.THRESH_OUT
    return pd.read_csv(p) if os.path.exists(p) else None


@st.cache_data
def _ranking(mtime):
    p = os.path.join(cmp.OUT_DIR, "feature_ranking.csv")
    return pd.read_csv(p) if os.path.exists(p) else None


@st.cache_data
def _backtest_lines(mtime, lines_mtime):
    return lv.attach_backtest_lines(cmp.load_backtest())


def _mtime(p):
    return os.path.getmtime(p) if os.path.exists(p) else 0


def _per_season_thresholds(systems, tab):
    """{system: {season: threshold}} from the walk-forward file, else defaults."""
    out = {}
    for s in systems:
        default = pol.RULES[pol.SYSTEM_RULE[s]][1]
        if tab is None:
            out[s] = default
            continue
        t = tab[(tab["system"] == s) & (tab["season"] != "live")]
        out[s] = {int(r.season): float(r.threshold) for r in t.itertuples()} or default
    return out


# ──────────────────────────────────────────────────────────────
# SECTIONS
# ──────────────────────────────────────────────────────────────

def _roster(available, waiting):
    cols = st.columns(3)
    for col, s in zip(cols, cmp.SYSTEMS):
        with col.container(border=True):
            st.markdown(f"<span style='color:{COLORS[s]};font-size:1.3rem'>●</span> "
                        f"**{s}**", unsafe_allow_html=True)
            st.caption(BLURB[s])
            if s in available:
                st.markdown("✅ Competing")
            else:
                st.markdown("⏳ Not competing yet")
                st.caption(waiting.get(s, ""))


def _standings(df, systems, thresholds):
    sb = cmp.scoreboard(df, systems).set_index("system")
    bets, _, _ = cmp.betting(df, systems, thresholds)
    bets = bets.set_index("system")
    best_bits = sb.loc[systems, "bits"].min()
    cols = st.columns(len(systems))
    for col, s in zip(cols, systems):
        with col.container(border=True):
            crown = " 🏆" if len(systems) > 1 and sb.at[s, "bits"] == best_bits else ""
            st.markdown(f"<span style='color:{COLORS[s]}'>●</span> **{s}**{crown}",
                        unsafe_allow_html=True)
            a, b = st.columns(2)
            a.metric("Accuracy", _pct(sb.at[s, "acc"]))
            b.metric("Bits / game", _bits(sb.at[s, "bits"]), help="Log loss in bits: the "
                     "average surprise at the real result. Lower is better; 1.0 = coin flip.")
            a.metric("vs market", _bits(sb.at[s, "gain_vs_market_bits"], True),
                     help="Bits per game saved versus the betting market's vig-free price "
                          "(games with a line). Positive = knew more than the market.")
            b.metric("Bet ROI", _pct(bets.at[s, "roi"]),
                     help=f"Flat 1u moneyline bets by {s}'s own rule "
                          f"({bets.at[s, 'bets']:,} bets).")
    n = int(sb.loc[systems[0], "n"])
    st.caption(f"{n:,} games every competing system predicted. 🏆 = fewest bits per "
               "game (best probabilities).")


def _arena_games(df, systems):
    st.markdown("Every game, scored three ways. **Bits per game** (log loss) is the "
                "information-theory score: how surprised the forecast was by what "
                "actually happened. Confident and right costs almost nothing; confident "
                "and wrong costs a lot.")
    sb = cmp.scoreboard(df, systems)
    show = pd.DataFrame({
        "System": sb["system"], "Games": sb["n"].map("{:,}".format),
        "Accuracy": sb["acc"].map(_pct), "Brier": sb["brier"].map("{:.4f}".format),
        "Bits / game": sb["bits"].map(_bits),
        "Gain vs coin flip": sb["gain_bits"].map(lambda x: _bits(x, True)),
        "Gain vs market": sb["gain_vs_market_bits"].map(lambda x: _bits(x, True)),
    })
    st.dataframe(show, hide_index=True, width="stretch")
    mk = sb.loc[sb["system"] == "Market (reference)", "market_games"]
    if len(mk):
        st.caption(f"Market row and 'gain vs market' use the {int(mk.iloc[0]):,} games with "
                   "a usable moneyline (lines CBBD and Barttorvik agree on the venue for).")

    seas = cmp.by_season(df, systems)
    if seas["season"].nunique() > 1:
        chart = alt.Chart(seas).mark_line(point=alt.OverlayMarkDef(size=64), strokeWidth=2) \
            .encode(
                x=alt.X("season:O", title="Season"),
                y=alt.Y("bits:Q", title="Bits per game (lower is better)",
                        scale=alt.Scale(zero=False)),
                color=alt.Color("system:N", scale=_color(systems), title=None,
                                legend=alt.Legend(orient="top")),
                tooltip=["season", "system", alt.Tooltip("n:Q", format=","),
                         alt.Tooltip("acc:Q", format=".1%", title="accuracy"),
                         alt.Tooltip("bits:Q", format=".4f", title="bits/game")])
        st.altair_chart(chart, width="stretch")
        with st.expander("By season (table)"):
            st.dataframe(seas.pivot(index="season", columns="system", values="bits").round(4),
                         width="stretch")


def _arena_locks(df, systems):
    st.markdown(f"A **lock** is a pick with at most **{info.LOCK_BITS:.3f} bits** of "
                f"uncertainty, i.e. at least {info.LOCK_P:.0%} confident. Same entropy "
                "line for every system. More locks is only good if they hold at the rate "
                "promised.")
    lk = cmp.locks(df, systems)
    st.dataframe(pd.DataFrame({
        "System": lk["system"], "Locks": lk["locks"].map("{:,}".format),
        "Share of games": lk["share"].map(_pct),
        "Held": lk["held"].map("{:,}".format), "Hold rate": lk["hold_rate"].map(_pct),
        "Promised": lk["promised"].map(_pct),
    }), hide_index=True, width="stretch")
    st.caption("Promised = the average confidence on those locks. A hold rate below it "
               "means the system is overconfident at the top end.")


def _arena_bets(df, systems, thresholds, live):
    st.markdown("Flat **1 unit** on the moneyline, on the side each system rates above the "
                "market's vig-free price, when the disagreement clears its threshold:\n"
                "- **BOB, BOB-B:** probability gap |p − market| ≥ threshold\n"
                "- **BOB-I:** KL divergence from the market ≥ threshold (bits)\n\n"
                + ("Thresholds are the frozen live values from `data/bob_i/policy.json`."
                   if live else "Thresholds are tuned walk-forward: each season uses the "
                   "value that did best on earlier seasons only."))
    summ, seas, curve = cmp.betting(df, systems, thresholds)
    if summ["bets"].sum() == 0:
        st.info("No bets yet: no game has cleared a threshold with a market line.")
        return
    st.dataframe(pd.DataFrame({
        "System": summ["system"], "Rule": summ["rule"].map({"gap": "probability gap",
                                                             "kl": "KL (bits)"}),
        "Bets": summ["bets"].map("{:,}".format),
        "Won": [f"{w:,} ({w / b:.1%})" if b else "—" for w, b in zip(summ["won"], summ["bets"])],
        "Units": summ["units"].map("{:+.1f}".format), "ROI": summ["roi"].map(_pct),
    }), hide_index=True, width="stretch")
    if len(curve):
        zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="#8c8c8c",
                                                            strokeDash=[4, 3]).encode(y="y:Q")
        line = alt.Chart(curve).mark_line(strokeWidth=2).encode(
            x=alt.X("bet_no:Q", title="Bets placed"),
            y=alt.Y("units:Q", title="Cumulative units"),
            color=alt.Color("system:N", scale=_color(systems), title=None,
                            legend=alt.Legend(orient="top")),
            tooltip=["system", alt.Tooltip("bet_no:Q", format=",", title="bet #"),
                     "DATE", alt.Tooltip("units:Q", format="+.1f")])
        st.altair_chart(zero + line, width="stretch")
    if seas["season"].nunique() > 1:
        st.markdown("**By season**: ROI (bets). Read this before the total: a betting "
                    "edge that's real shows up in most seasons, not one or two.")
        t = seas.assign(cell=[f"{r:+.1%} ({n})" if n else "—"
                              for r, n in zip(seas["roi"], seas["bets"])])
        st.dataframe(t.pivot(index="season", columns="system", values="cell"),
                     width="stretch")
        with st.expander("Threshold each season used"):
            st.dataframe(seas.pivot(index="season", columns="system", values="threshold"),
                         width="stretch")
        st.caption("Line sources: 2018–2023 are mostly aggregator 'consensus' lines; "
                   "2024 on are single sportsbooks (ESPN BET, Bovada, DraftKings), the "
                   "prices you could actually have bet. The first season has no earlier "
                   "seasons to tune on, so it uses each rule's default threshold.")
    st.caption("The book's margin costs about 4–5% per bet, so 0% ROI is already beating "
               "a random bettor. Educational only: nothing here is betting advice.")


def _arena_h2h(df, systems):
    if len(systems) < 2:
        st.info("Head to head needs at least two competing systems.")
        return
    st.markdown("Games where two systems pick **different winners**. Everything else "
                "is a tie on that game.")
    rows = []
    for i, a in enumerate(systems):
        for b in systems[i + 1:]:
            h = cmp.head_to_head(df, a, b)
            rows.append({"Matchup": h["pair"], "Games": f"{h['games']:,}",
                         "Disagreed": f"{h['disagree']:,}",
                         f"First right": f"{a}: {h[f'{a} right']:,}",
                         f"Second right": f"{b}: {h[f'{b} right']:,}"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def _arena_honesty(df, systems):
    st.markdown("Does a system's confidence mean what it says? Games are grouped by "
                "the forecast's **entropy** (0 bits = certain, 1 bit = coin flip). Each "
                "dot is how often its picks won; the dashed marks show what it promised.")
    et = cmp.entropy_table(df, systems)
    if et.empty:
        return
    base = alt.Chart(et).encode(
        x=alt.X("bits:N", title="Uncertainty band (bits)", sort=None),
        xOffset=alt.XOffset("system:N"),
        color=alt.Color("system:N", scale=_color(systems), title=None,
                        legend=alt.Legend(orient="top")))
    tip = ["system", "bits", alt.Tooltip("games:Q", format=","),
           alt.Tooltip("accuracy:Q", format=".1%", title="won"),
           alt.Tooltip("stated:Q", format=".1%", title="promised")]
    dots = base.mark_point(filled=True, size=90).encode(
        y=alt.Y("accuracy:Q", title="Picks that won", axis=alt.Axis(format="%"),
                scale=alt.Scale(domain=[0.45, 1])), tooltip=tip)
    promised = base.mark_tick(thickness=2, size=14, strokeDash=[3, 2]).encode(
        y="stated:Q", tooltip=tip)
    st.altair_chart(promised + dots, width="stretch")
    with st.expander("Table"):
        st.dataframe(et.assign(accuracy=et["accuracy"].map(_pct),
                               stated=et["stated"].map(_pct)),
                     hide_index=True, width="stretch")


def _today(live, systems_live):
    """BOB-I's frozen calls for today, with BOB's and BOB-B's next to them."""
    today = date.today().isoformat()
    path = os.path.join(bd.SEASON_DIR, f"predictions_i_{bd.season_for(date.today())}.csv")
    if not os.path.exists(path):
        return
    bi = pd.read_csv(path)
    t = bi[bi["date"] == today]
    if t.empty:
        return
    st.subheader("Today's BOB-I calls")
    j = t.merge(live[["game_id", "P_BOB", "P_BOB_B"]], on="game_id", how="left")
    order = {"EDGE": 0, "LOCK": 1, "PASS": 2}
    j = j.sort_values(by=["tier", "entropy_bits"], key=lambda s: s.map(order) if s.name == "tier"
                      else s)
    st.dataframe(pd.DataFrame({
        "Game": j["away"] + (np.where(j["neutral"], " vs ", " at ")) + j["home"],
        "Call": j["tier"],
        "BOB-I pick": j["bob_i_pick"] + " " + j["bob_i_prob"].map(_pct),
        "Bits": j["entropy_bits"].map("{:.2f}".format),
        "Bet": np.where(j["tier"] == "EDGE",
                        j["bet_team"].astype(str) + " " + j["bet_price"].map(
                            lambda x: "" if pd.isna(x) else f"{x:+.0f}"), ""),
        "KL vs market": j["kl_bits"].map(lambda x: "—" if pd.isna(x) else f"{x:.3f}"),
        "BOB P(home)": j["P_BOB"].map(_pct),
        "BOB-B P(home)": j["P_BOB_B"].map(_pct),
    }), hide_index=True, width="stretch")
    st.caption("EDGE = BOB-I bets 1u (KL from the market above its frozen threshold). "
               "LOCK = at most 0.469 bits of uncertainty. Frozen before tip-off.")


def _arena_lines(df, systems, live, bt_lines):
    curve = lv.load_curve()
    if curve is None:
        st.info("No spread curve yet: run `python -m bob_i.line_value`.")
        return
    st.markdown(
        "The closing line beats every BOB, but nobody has to bet the close. This asks "
        "whether each system **sees where the line is going**: when it disagrees with an "
        "earlier line, does the line move its way by tip-off? Moving your way = "
        "**closing-line value (CLV)**, the standard test of whether a bettor is sharp.\n\n"
        "Spreads become win probabilities with a curve fitted on 2025–26 results "
        f"(1 point ≈ {100 * curve['b'] / 4:.1f} probability points near a pick'em).")
    if live:
        ref_label = st.radio("Compare against", ["Opening line", "8 a.m. line (when BOB freezes)"],
                             horizontal=True)
        ref = "open" if ref_label.startswith("Opening") else "freeze"
        data = df
    else:
        ref = "open"
        data = bt_lines
        if data is not None:
            data = data[data["YEAR"].isin(df["YEAR"].unique())]
        st.caption("Backtest: CBBD has opening lines from the 2024–25 season on.")
    if data is None or data.empty:
        st.info("No games with opening and closing lines in this view.")
        return
    t = lv.line_value(data, systems, curve, ref)
    if t.empty:
        st.info("No settled games with both lines yet.")
        return
    st.dataframe(pd.DataFrame({
        "System": t["system"],
        "Disagreement ≥": t["threshold"].map(lambda x: f"{100 * x:.0f} pp"),
        "Games": t["games"].map("{:,}".format),
        "Line moved": t["moved"].map(lambda x: "—" if pd.isna(x) else f"{x:.0%}"),
        "Moved system's way": t["right_way"].map(_pct),
        "Avg CLV (prob pts)": t["clv_pts"].map(lambda x: "—" if pd.isna(x) else f"{x:+.2f}"),
        "ATS at that line": [f"{a:.1%} ({w}-{l})" if w + l else "—"
                             for a, w, l in zip(t["ats"], t["ats_w"], t["ats_l"])],
        "Units at −110": t["ats_units"].map("{:+.1f}".format),
    }), hide_index=True, width="stretch")
    corr = t.drop_duplicates("system")
    st.caption("Correlation between disagreement and the move: "
               + ", ".join(f"{s} {c:+.3f}" for s, c in zip(corr["system"], corr["corr"]))
               + f". Moved-the-system's-way counts only games where the line moved. "
               f"ATS break-even at −110 is {lv.ATS_BREAK_EVEN:.1%}.")
    g = lv.clv_by_gap(data, systems, curve, ref)
    if not g.empty:
        zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(
            color="#8c8c8c", strokeDash=[4, 3]).encode(y="y:Q")
        base = alt.Chart(g).encode(
            x=alt.X("BIN:N", sort=lv.GAP_LABELS, title="Disagreement with the line (win-probability points)",
                    axis=alt.Axis(labelAngle=0)),
            y=alt.Y("clv_pts:Q", title="Avg CLV (probability points)"),
            color=alt.Color("system:N", scale=_color(systems), title=None,
                            legend=alt.Legend(orient="top")),
            tooltip=["system", alt.Tooltip("BIN:N", title="disagreement"),
                     alt.Tooltip("games:Q", format=","),
                     alt.Tooltip("clv_pts:Q", format="+.2f", title="avg CLV"),
                     alt.Tooltip("right_way:Q", format=".1%", title="moved its way")])
        st.altair_chart(zero + base.mark_line(strokeWidth=2) + base.mark_point(filled=True, size=60),
                        width="stretch")
    if live:
        w = lv.watch_list(df, systems, curve)
        if not w.empty:
            w = w[w["DATE"] >= date.today().isoformat()]
        if not w.empty:
            st.markdown("**Line watch**: upcoming games where a system disagrees with the "
                        "8 a.m. line by 5+ win-probability points. Check back after they tip.")
            cols = {"Game": w["AWAY"] + np.where(w["NEUTRAL"], " vs ", " at ") + w["HOME"],
                    "Date": w["DATE"],
                    "Open": w["SPREAD_OPEN"].map(lambda x: "—" if pd.isna(x) else f"{x:+g}"),
                    "8 a.m.": w["SPREAD_FREEZE"].map(lambda x: f"{x:+g}"),
                    "Line P(home)": w["P_LINE"].map(_pct)}
            for s_ in systems:
                cols[f"{s_} P(home)"] = w[cmp.PCOL[s_]].map(_pct)
            st.dataframe(pd.DataFrame(cols), hide_index=True, width="stretch")
            st.caption("Spreads are from the home side (negative = home favored).")
    st.caption("A system can be right about the move and still lose against the spread: "
               "CLV is evidence of an edge, not profit. Educational only.")


def _how_it_works(thr, ranking):
    st.markdown(f"""
**Same games, same rules.** Every arena scores only games all competing systems
predicted, from ratings as they stood that morning. Past seasons are walk-forward:
each season is predicted by models trained on earlier seasons only.

**BOB-I, the information-theory system**
1. **Features by mutual information.** BOB's 34 rating differences + home court are
   ranked by mRMR: the bits each tells you about the result, minus the bits it
   shares with features already picked. Most of the 34 overlap heavily.
2. **Shortest description.** It keeps the fewest top-ranked features whose log
   loss on the last training season is within 0.0005 bits/game of the best.
3. **Maximum entropy.** Logistic regression is the maximum-entropy model: it
   matches what the chosen features show and assumes nothing else.
4. **Selection in bits.** LOCK when H(p) ≤ {info.LOCK_BITS:.3f} bits; EDGE (bet)
   when KL(BOB-I ‖ market) clears a threshold tuned on earlier seasons.

**Market lines** are CBBD moneylines, vig removed. Backtest lines are only used when
CBBD and Barttorvik agree on the venue: elsewhere CBBD sometimes hangs the prices on
the wrong team, which would hand any model fake profits. Live lines that contradict
Barttorvik's own ratings by more than 60 points are dropped the same way.
""")
    if thr is not None:
        live = thr[thr["season"] == "live"]
        if len(live):
            st.caption("Frozen live thresholds: " + ", ".join(
                f"{r.system} {r.threshold:g} "
                f"{pol.RULES[pol.SYSTEM_RULE[r.system]][2]}" for r in live.itertuples()))
    if ranking is not None and len(ranking):
        last = ranking[ranking["season"] == ranking["season"].max()]
        st.markdown(f"**BOB-I's feature ranking** (window ending before "
                    f"{int(last['season'].iloc[0])}):")
        st.dataframe(pd.DataFrame({
            "Rank": last["rank"], "Feature": last["feature"].str.replace("_DIFF", ""),
            "Tells you (bits)": last["relevance_bits"].map("{:.4f}".format),
            "Already known (bits)": last["redundancy_bits"].map("{:.4f}".format),
            "New information (bits)": last["mrmr_bits"].map("{:+.4f}".format),
            "Used": np.where(last["chosen"], "✓", ""),
        }).head(15), hide_index=True, width="stretch")


# ──────────────────────────────────────────────────────────────
# PAGE
# ──────────────────────────────────────────────────────────────

def render():
    st.title("BOB vs BOB-B vs BOB-I")
    st.markdown("Three ways to call a college basketball game, graded on the same games. "
                "Who picks more winners, whose probabilities carry more information, and "
                "whose bets survive the market?")

    season = bd.season_for(date.today())
    bt = _backtest(_mtime(cmp.BACKTEST_OUT))
    files = [os.path.join(bd.SEASON_DIR, f"predictions{x}_{season}.csv") for x in ("", "_b", "_i")]
    live = _live(season, tuple(_mtime(f) for f in files))
    thr = _thresholds(_mtime(cmp.THRESH_OUT))

    mode = st.segmented_control("View", ["Live season", "Backtest 2018–2026"],
                                default="Live season", label_visibility="collapsed")
    if mode is None:
        mode = "Live season"

    if mode.startswith("Live"):
        df = live
        systems = cmp.present(df) if df is not None else []
        thresholds = {s: float(pol.load_policy()["rules"][s]["threshold"]) for s in cmp.SYSTEMS}
        waiting = {
            "BOB-B": "Needs its box-score history and trained model, then its daily "
                     "shadow run (see BOB_B.md).",
            "BOB-I": ("Model trained: its record starts with the next daily run "
                      "(the BOB-I step in bob-daily.yml, on main)."
                      if os.path.exists(os.path.join(cmp.OUT_DIR, "game_model_i.joblib"))
                      else "Starts with the first daily run after its model is trained "
                           "(python -m bob_i.model_i train)."),
        }
    else:
        df = bt
        if df is not None and df["YEAR"].nunique() > 1:
            yrs = sorted(int(y) for y in df["YEAR"].unique())
            lo, hi = st.select_slider("Seasons", options=yrs, value=(yrs[0], yrs[-1]),
                                      help="Season = the year it ends (2026 = 2025-26).")
            df = df[df["YEAR"].between(lo, hi)]
        systems = cmp.present(df) if df is not None else []
        thresholds = _per_season_thresholds(systems, thr)
        waiting = {
            "BOB-B": "Needs `python -m bob_b.box_scores 2015 2026`, then "
                     "`python -m bob_b.model_b backtest`.",
            "BOB-I": "Needs `data/games_pit.csv`, then `python -m bob_i.model_i backtest`.",
        }

    _roster(systems, waiting)
    if df is None or not systems:
        st.info("No graded games yet for this view.")
        return

    if mode.startswith("Live") and live is not None:
        _today(live, systems)

    if df[cmp.Y].notna().sum() == 0 or cmp.common(df, systems).empty:
        st.info("No settled games that every competing system predicted yet.")
        return
    if len(systems) == 1:
        st.caption(f"Only {systems[0]} has graded predictions in this view so far, so this "
                   "shows its numbers alone until the others join.")

    st.subheader("Standings")
    _standings(df, systems, thresholds)

    tabs = st.tabs(["Every game", "Locks", "Bets", "Head to head",
                    "Line value", "Is the confidence honest?", "How it works"])
    with tabs[0]:
        _arena_games(df, systems)
    with tabs[1]:
        _arena_locks(df, systems)
    with tabs[2]:
        _arena_bets(df, systems, thresholds, live=mode.startswith("Live"))
    with tabs[3]:
        _arena_h2h(df, systems)
    with tabs[4]:
        _arena_lines(df, systems, mode.startswith("Live"),
                     None if mode.startswith("Live")
                     else _backtest_lines(_mtime(cmp.BACKTEST_OUT), _mtime(lv.LINES_OC)))
    with tabs[5]:
        _arena_honesty(df, systems)
    with tabs[6]:
        _how_it_works(thr, _ranking(_mtime(os.path.join(cmp.OUT_DIR, "feature_ranking.csv"))))

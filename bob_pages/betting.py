# bob_pages/betting.py — Betting Lab: can BOB beat the market? (secondary page)
#
# Ported from the old single-file app.py.

import numpy as np
import pandas as pd
import streamlit as st
import altair as alt

import betting_strategies as bs
import mm_model as mm

from bob_pages.shared import *  # noqa: F401,F403 — loaders + helpers


def render():
    results = load_results()
    meta = results["meta"].iloc[0] if results["meta"] is not None else None
    st.title("🎰 Betting Lab")
    st.markdown(
        "BOB is a good *predictor*, but a prediction only makes money if it beats "
        "the **price** the sportsbook sets. This lab settles BOB's tournament "
        "picks (2009–2026, the tournament-model study) against **real closing "
        "lines** and asks, honestly, whether any strategy turns a profit. Live "
        "2026–27 lines from CBBD are recorded with every daily prediction, so a "
        "live-season version can be added once enough games settle."
    )

    _meta = results["bet_real_meta"]
    if _meta is not None:
        _m = _meta.iloc[0]
        h1, h2, h3 = st.columns(3)
        h1.metric("Real bets staked", f"${_m['stake']:,.0f} flat",
                  help="Each moneyline / spread bet in the sweep below risks this "
                       "much. ROI % is stake-independent; only the dollar P&L scales.")
        h2.metric("Tournaments backtested", f"{int(_m['n_years'])}",
                  help=f"Seasons with published closing odds: {_m['odds_years']}.")
        h3.metric("Verdict", "No edge on chalk",
                  help="Flat-betting the model's confident favorites loses at every "
                       "threshold — on the moneyline and on the spread. The +EV "
                       "strategy lab below is the one place a (fragile) edge appears.")
    st.divider()

    def _render_bet_table(summ, window, extra_cols=()):
        """Threshold P&L table for one training window."""
        wsub = summ[summ["window"] == window].sort_values("threshold")
        base = ["threshold", "placed", "won", "lost"]
        if "push" in extra_cols:
            base.append("push")
        cols = base + ["net_pnl", "roi_pct", *(c for c in extra_cols if c != "push")]
        names = {"threshold": "Confidence line", "placed": "Bets", "won": "Won",
                 "lost": "Lost", "push": "Push", "net_pnl": "Net P&L ($)",
                 "roi_pct": "ROI %", "avg_ml": "Avg real line", "no_odds": "No line",
                 "spread_bets": "Spread bets", "ml_bets": "ML bets"}
        disp = wsub[cols].rename(columns=names)
        st.dataframe(
            disp.style.format({"Net P&L ($)": "{:+.2f}", "ROI %": "{:+.1f}",
                               "Avg real line": "{:+.0f}"}, na_rep="—")
            .map(lambda v: "color: #2F9E44" if isinstance(v, (int, float)) and v > 0
                 else ("color: #D6336C" if isinstance(v, (int, float)) and v < 0 else ""),
                 subset=["Net P&L ($)", "ROI %"]),
            hide_index=True, width="stretch",
        )

    def _render_cum_chart(bet, window):
        """Cumulative P&L by threshold across tournament years."""
        cum = bet[bet["window"] == window].sort_values("test_year").copy()
        cum["cum_pnl"] = cum.groupby("threshold")["net_pnl"].cumsum()
        cum["threshold"] = cum["threshold"].astype(str)
        line = alt.Chart(cum).mark_line(point=True).encode(
            x=alt.X("test_year:O", title="Tournament year"),
            y=alt.Y("cum_pnl:Q", title="Cumulative net P&L ($)"),
            color=alt.Color("threshold:N", title="Confidence line"),
            tooltip=["test_year", "threshold",
                     alt.Tooltip("cum_pnl:Q", format="+.2f")],
        )
        zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(
            strokeDash=[4, 4], color="gray").encode(y="y:Q")
        st.altair_chart((line + zero).properties(height=350), width="stretch")

    bet_real, bet_flip, bet_impl = (
        results["bet_real"], results["bet_flip"], results["bet"])
    sources = []
    if bet_real is not None:
        sources.append("Real odds — moneyline")
    if bet_flip is not None:
        sources.append("Real odds — flip chalk to spread")
    if bet_impl is not None:
        sources.append("Model-implied odds (calibration)")

    if not sources:
        st.warning("No precomputed betting data. Run `python backtest_odds.py` "
                   "(and `python precompute.py`) first.")
    else:
        source = st.radio("Strategy", sources, horizontal=True)
        _stake = results["bet_real_meta"].iloc[0]["stake"] \
            if results["bet_real_meta"] is not None else 100
        st.markdown(
            f"At each **confidence threshold** the model bets **${_stake:,.0f}** on "
            "its pick only when it is at least that confident (e.g. `-300` = only "
            "very strong favorites). Higher thresholds → fewer, chalkier bets."
        )
        meta = results["bet_real_meta"]
        yrs = meta.iloc[0]["odds_years"] if meta is not None else "2009–2019, 2021–2026"

        if source == "Real odds — moneyline":
            st.info(
                "Every bet is settled at the game's **real closing moneyline** "
                "(CBBD's sportsbook lines from 2013, the SBR archive before that) "
                "and against the real result — this is "
                "actual profit/loss, not a calibration proxy. Tournaments "
                f"backtested: **{yrs}** (the seasons with published odds and a prior "
                "season to train on). Bets on games with no matchable line are "
                "excluded and counted under **No line**."
            )
            summ = (bet_real.groupby(["window", "threshold"]).agg(
                placed=("placed", "sum"), won=("won", "sum"), lost=("lost", "sum"),
                net_pnl=("net_pnl", "sum"), wagered=("total_wagered", "sum"),
                no_odds=("no_odds", "sum"),
                avg_ml=("avg_ml", "mean"),
            ).reset_index())
            summ["roi_pct"] = (summ["net_pnl"] / summ["wagered"] * 100).round(1)
            summ["avg_ml"] = summ["avg_ml"].round()

            window = st.selectbox("Training window",
                                  sorted(summ["window"].unique()), index=0)
            _render_bet_table(summ, window, extra_cols=("avg_ml", "no_odds"))
            st.subheader("Cumulative P&L over time")
            _render_cum_chart(bet_real, window)
            st.caption(
                "Flat-staking the model's confident picks at real prices is a "
                "losing game: heavy favorites pay pennies when they win but cost a "
                "full unit when they don't, and the model has no true edge over the "
                "closing line. This is exactly the Kelly intuition — on a huge "
                "favorite there is almost nothing worth betting."
            )
        elif source == "Real odds — flip chalk to spread":
            _spm = results["bet_real_meta"]
            _real_sp = int(_spm.iloc[0]["spread_bets_real_price"]) \
                if _spm is not None and "spread_bets_real_price" in _spm.columns else 0
            _price_note = (
                "settled at each spread's **real closing price**"
                if _real_sp else
                "settled at standard **−110** juice (the archive carries the spread "
                "*number* but not its price; drop real spread prices into `odds.csv` "
                "and they're used automatically)")
            st.info(
                "Same picks and thresholds, but when the pick's **real moneyline is "
                "shorter than the threshold** (heavy chalk that pays pennies), the "
                f"bet is placed on the **real point spread**, {_price_note} — the "
                "'take the points on a huge favorite' idea. The spread *line* is the "
                "actual closing number the pick laid; softer lines still bet the "
                "moneyline. **Spread bets** / **ML bets** show the split; **Push** = "
                "the favorite landed exactly on the number."
            )
            summ = (bet_flip.groupby(["window", "threshold"]).agg(
                placed=("placed", "sum"), won=("won", "sum"), lost=("lost", "sum"),
                push=("push", "sum"), net_pnl=("net_pnl", "sum"),
                wagered=("total_wagered", "sum"),
                spread_bets=("spread_bets", "sum"), ml_bets=("ml_bets", "sum"),
            ).reset_index())
            summ["roi_pct"] = (summ["net_pnl"] / summ["wagered"] * 100).round(1)

            window = st.selectbox("Training window",
                                  sorted(summ["window"].unique()), index=0)
            _render_bet_table(summ, window,
                              extra_cols=("push", "spread_bets", "ml_bets"))
            st.subheader("Cumulative P&L over time")
            _render_cum_chart(bet_flip, window)
            st.caption(
                "Flipping to the spread doesn't rescue it — arguably makes it "
                "worse. The closing spread is efficient, so a near-certain "
                "moneyline win becomes a ~coin-flip cover, and you pay −110 vig on "
                "each one. The market has already priced the favorite fairly on "
                "both the moneyline and the spread."
            )
        else:
            st.warning(
                "This uses the **model's own implied odds** as a proxy for "
                "sportsbook lines, so it measures calibration — not real profit."
            )
            summ = (bet_impl.groupby(["window", "threshold"]).agg(
                placed=("placed", "sum"), won=("won", "sum"), lost=("lost", "sum"),
                net_pnl=("net_pnl", "sum"), wagered=("total_wagered", "sum"),
            ).reset_index())
            summ["roi_pct"] = (summ["net_pnl"] / summ["wagered"] * 100).round(1)

            window = st.selectbox("Training window",
                                  sorted(summ["window"].unique()), index=0)
            _render_bet_table(summ, window)
            st.subheader("Cumulative P&L over time")
            _render_cum_chart(bet_impl, window)
            st.caption(
                "Negative ROI across thresholds is expected: betting at fair "
                "implied odds with no sportsbook edge tends to lose to variance."
            )

    # ── Strategy lab ─────────────────────────────────────────────
    lab = load_strategy_lab()
    if lab is not None:
        st.divider()
        st.header("🧪 Strategy lab")
        st.markdown(
            "The sweep above bets the model's pick and just varies *how confident* "
            "it must be. The strategy lab asks the sharper question: decide **per "
            "game** whether the model's probability beats the **real price** "
            "(+EV) — on *either* side — and vary **how you stake**. "
            f"Bankroll **${bs.START_BANKROLL:,.0f}**, flat unit **${bs.FLAT_UNIT:,.0f}**, "
            f"Kelly runs at **¼ / ⅛ / 1⁄10** of full Kelly."
        )
        with st.expander("What the strategies are"):
            st.markdown(
                "- **Model chalk** — the item-3 baseline: flat-bet the pick's "
                "moneyline when the model is ≥ -200 confident.\n"
                "- **Value (+EV, flat / ¼- / ⅛- / 1⁄10-Kelly)** — bet whichever "
                "side is positive-EV against the real price; the Kelly variants "
                "size by the claimed edge (smaller fractions are gentler — watch "
                "the drawdown fall as the fraction shrinks).\n"
                "- **Value — underdogs only / first round / dog seeds ≥9** — the "
                "same +EV rule restricted to the pockets the slices flagged, now "
                "as stakeable strategies so you can see whether the pocket holds up "
                "with its own equity curve and drawdown.\n"
                "- **Value — edge ≥ 3%** — +EV bets whose de-vigged edge clears 3% "
                "(see the *edge frontier* below for the full sweep).\n"
                "- **Fade chalk (dog ML, 80–98%)** — contrarian: when the model "
                "rates its favorite in its measured *overconfident* band, back the "
                "**dog's** moneyline instead. A direct test of whether the "
                "overconfidence is big enough to bet against."
            )
        lab_windows = sorted(lab["summary"]["window"].unique())
        lab_window = st.selectbox(
            "Model / training window", lab_windows,
            index=lab_windows.index("all_prior") if "all_prior" in lab_windows else 0,
            key="lab_window")
        s = lab["summary"][lab["summary"]["window"] == lab_window]

        disp = s[["strategy", "bets", "win_rate", "roi_pct", "avg_edge_pct",
                  "final_bankroll", "max_drawdown_pct"]].rename(columns={
            "strategy": "Strategy", "bets": "Bets", "win_rate": "Win %",
            "roi_pct": "ROI %", "avg_edge_pct": "Avg edge %",
            "final_bankroll": "End bankroll ($)", "max_drawdown_pct": "Max drawdown %"})
        st.dataframe(
            disp.style.format({"Win %": "{:.1f}", "ROI %": "{:+.1f}",
                               "Avg edge %": "{:+.1f}", "End bankroll ($)": "{:,.0f}",
                               "Max drawdown %": "{:.1f}"})
            .map(lambda v: "color: #2F9E44" if isinstance(v, (int, float)) and v > 0
                 else ("color: #D6336C" if isinstance(v, (int, float)) and v < 0 else ""),
                 subset=["ROI %"]),
            hide_index=True, width="stretch",
        )

        st.subheader("Bankroll over time")
        eq = lab["equity"][lab["equity"]["window"] == lab_window].copy()
        base = alt.Chart(eq).mark_line().encode(
            x=alt.X("bet:Q", title="Bet number (chronological)"),
            y=alt.Y("bankroll:Q", title="Bankroll ($)",
                    scale=alt.Scale(zero=False)),
            color=alt.Color("strategy:N", title="Strategy"),
            tooltip=["strategy", "bet", "year",
                     alt.Tooltip("bankroll:Q", format="$,.0f")],
        )
        start_rule = alt.Chart(pd.DataFrame({"y": [bs.START_BANKROLL]})).mark_rule(
            strokeDash=[4, 4], color="gray").encode(y="y:Q")
        st.altair_chart((base + start_rule).properties(height=380),
                        width="stretch")
        st.caption(
            "**Avg edge %** is how much the model's probability exceeds the "
            "de-vigged market price on the bets it places — its *claimed* edge."
        )
        st.warning(
            "**Read this skeptically.** Flat +EV betting turns a profit on the "
            "longer-training windows — but not the shorter ones, and even there "
            "only about half the individual tournaments win (a couple of outlier "
            "years carry it). The model is also measurably **overconfident** on "
            "favorites, so some of its 'edge' is illusory. The tell: **Kelly** "
            "staking, which sizes by the claimed edge, loses on every window — "
            "gentler fractions (⅛, 1⁄10) bleed slower than ¼-Kelly but still don't "
            "profit, and if the edges were real Kelly would compound them. And "
            "**fading the overconfident chalk loses too** (~−16%): the favorites "
            "win ~83% where the model says ~90% — overconfident, yes, but 83% "
            "still clears the dog's break-even, so the miscalibration isn't big "
            "enough to bet against. Treat the +EV pockets as a **lead to validate "
            "with a better-calibrated model**, not a proven way to beat the market."
        )

        # ── Edge-threshold frontier ─────────────────────────────────
        sweep = lab.get("edge_sweep")
        if sweep is not None and not sweep.empty:
            st.subheader("Edge-threshold frontier")
            st.markdown(
                "The **Value — edge ≥ 3%** strategy picks one arbitrary cutoff. "
                "This sweeps the **minimum +EV edge** a bet must clear: tighten it "
                "and each bet is higher-conviction, but the sample shrinks. Where "
                "ROI peaks and then falls is the line between *signal* and merely "
                "*cutting sample*."
            )
            sw = sweep[sweep["window"] == lab_window].sort_values("edge_min_pct")
            line = alt.Chart(sw).mark_line(point=True, color="#E8590C").encode(
                x=alt.X("edge_min_pct:Q", title="Minimum required edge (%)"),
                y=alt.Y("roi_pct:Q", title="ROI %"),
                tooltip=[alt.Tooltip("edge_min_pct:Q", title="Edge ≥", format=".0f"),
                         "bets", alt.Tooltip("roi_pct:Q", format="+.1f")],
            )
            zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(
                strokeDash=[4, 4], color="gray").encode(y="y:Q")
            st.altair_chart((line + zero).properties(height=300), width="stretch")
            sw_disp = sw[["edge_min_pct", "bets", "win_rate", "roi_pct"]].rename(
                columns={"edge_min_pct": "Edge ≥ (%)", "bets": "Bets",
                         "win_rate": "Win %", "roi_pct": "ROI %"})
            st.dataframe(
                sw_disp.style.format({"Edge ≥ (%)": "{:.0f}", "Win %": "{:.1f}",
                                      "ROI %": "{:+.1f}"})
                .map(lambda v: "color: #2F9E44" if isinstance(v, (int, float)) and v > 0
                     else ("color: #D6336C" if isinstance(v, (int, float)) and v < 0 else ""),
                     subset=["ROI %"]),
                hide_index=True, width="stretch",
            )
            st.caption(
                "On the longest window the ROI peaks around a **3–5% required "
                "edge** and falls off by 7% as the bet count thins — a modest sweet "
                "spot, still resting on the same fragile, uncalibrated edge."
            )

        # ── Where does the edge live? (by round / by seed) ──────────
        sl_all = lab.get("slices")
        if sl_all is not None and not sl_all.empty:
            st.subheader("Where does the edge live?")
            st.markdown(
                "The Value (+EV, flat) strategy, broken down by the **round** of "
                "the game and the **seed of the team it backs** — to see whether "
                "any slice actually beats the closing line, or whether the overall "
                "profit hides pockets that don't."
            )

            def _slice_table(dim, dim_label):
                d = sl_all[(sl_all["window"] == lab_window) &
                           (sl_all["slice_by"] == dim)]
                d = d[["slice", "bets", "win_rate", "roi_pct", "avg_edge_pct"]].rename(
                    columns={"slice": dim_label, "bets": "Bets", "win_rate": "Win %",
                             "roi_pct": "ROI %", "avg_edge_pct": "Avg edge %"})
                st.dataframe(
                    d.style.format({"Win %": "{:.1f}", "ROI %": "{:+.1f}",
                                    "Avg edge %": "{:+.1f}"})
                    .map(lambda v: "color: #2F9E44" if isinstance(v, (int, float)) and v > 0
                         else ("color: #D6336C" if isinstance(v, (int, float)) and v < 0 else ""),
                         subset=["ROI %"]),
                    hide_index=True, width="stretch")

            c1, c2 = st.columns(2)
            with c1:
                st.caption("**By round**")
                _slice_table("round", "Round")
            with c2:
                st.caption("**By seed of the backed team**")
                _slice_table("seed", "Seed")
            st.caption(
                "Read the deep-round rows skeptically — the Final Four and "
                "Championship slices are only a handful of bets each, so their "
                "eye-popping ROI is mostly noise. The steadier signal: the edge "
                "concentrates in the **first round** and on **double-digit-seed "
                "underdogs**, and evaporates on the favorites — consistent with "
                "the model being overconfident on chalk."
            )

        # ── Does the edge survive calibration? (raw vs calibrated probs) ──
        cal_summary = lab.get("cal_summary")
        if cal_summary is not None:
            st.subheader("Does the edge survive calibration?")
            st.markdown(
                "The Bake-off showed the model is **overconfident** — so some of "
                "the +EV \"edge\" above may just be the model overstating its win "
                "probabilities, not a real market inefficiency. Here the **same "
                "bets at the same closing lines** are re-settled with the model's "
                "probabilities **isotonic-calibrated** (fit on the training "
                "seasons only). If the profit shrinks toward zero, the edge was "
                "mostly overconfidence."
            )
            raw_w = lab["summary"][lab["summary"]["window"] == lab_window]
            cal_w = cal_summary[cal_summary["window"] == lab_window]
            comp = raw_w[["strategy", "roi_pct", "avg_edge_pct"]].merge(
                cal_w[["strategy", "roi_pct", "avg_edge_pct"]],
                on="strategy", suffixes=(" raw", " calib"))
            comp["ROI Δ"] = (comp["roi_pct calib"] - comp["roi_pct raw"]).round(1)
            comp = comp.rename(columns={
                "strategy": "Strategy", "roi_pct raw": "ROI % (raw)",
                "roi_pct calib": "ROI % (calib)", "avg_edge_pct raw": "Edge % (raw)",
                "avg_edge_pct calib": "Edge % (calib)"})
            comp = comp[["Strategy", "ROI % (raw)", "ROI % (calib)", "ROI Δ",
                         "Edge % (raw)", "Edge % (calib)"]]
            st.dataframe(
                comp.style.format({"ROI % (raw)": "{:+.1f}", "ROI % (calib)": "{:+.1f}",
                                   "ROI Δ": "{:+.1f}", "Edge % (raw)": "{:+.1f}",
                                   "Edge % (calib)": "{:+.1f}"})
                .map(lambda v: "color: #2F9E44" if isinstance(v, (int, float)) and v > 0
                     else ("color: #D6336C" if isinstance(v, (int, float)) and v < 0 else ""),
                     subset=["ROI % (raw)", "ROI % (calib)"]),
                hide_index=True, width="stretch",
            )
            st.caption(
                "**Avg edge %** is how much the model's probability exceeds the "
                "de-vigged market price — calibration should shrink the *claimed* "
                "edge toward what's real. Watch whether the +EV strategies' ROI "
                "collapses once that happens."
            )

    # ── Spread model — predict the margin, bet the number (Tier 2) ──────
    mm_ats = load_margin_model()
    if mm_ats is not None:
        st.divider()
        st.header("🎯 Spread model — predict the margin, bet the number")
        meta = mm_ats["meta"].set_index("method")

        def _roi0(method):
            """ROI at the 0-point edge threshold (bet every game) for a method."""
            r = mm_ats["ats"]
            row = r[(r["method"] == method) & (r["edge_pts"] == 0.0)]
            return float(row["roi_pct"].iloc[0]) if not row.empty else 0.0

        st.markdown(
            "Everything above bets **who wins** (the moneyline) or flips heavy "
            "chalk to the spread. This is a different animal: a **regression** "
            "that predicts the **point margin** and bets it **against the real "
            "closing spread on every tournament game**. It's the honest, full "
            "version of \"beat the spread\" — and the only model here that turns a "
            "profit against real lines. Read on for *why that's not the victory it "
            "looks like.*"
        )
        pit = meta.loc["pit"] if "pit" in meta.index else None
        agg = meta.loc["agg"] if "agg" in meta.index else None
        if pit is not None:
            c1, c2, c3 = st.columns(3)
            c1.metric("ATS cover (point-in-time)", f"{pit['ats_cover_pct_all']:.1f}%",
                      f"{pit['ats_cover_pct_all'] - pit['breakeven_pct']:+.1f} pts vs break-even",
                      help=f"{int(pit['n_bettable'])} tournament games, "
                           f"{pit['odds_years']}. Break-even at −110 is ~52.4%.")
            c2.metric("ROI at $100 flat", f"{_roi0('pit'):+.1f}%",
                      help="Point-in-time ratings (as-of game morning), no "
                           "season-aggregate leakage — the honest number.")
            c3.metric("Model vs. line (margin error)",
                      f"{pit['margin_mae']:.1f} vs {pit['spread_mae']:.1f} MAE",
                      help="Mean absolute error of the model's margin vs the "
                           "spread's own implied margin. Lower = closer to reality.")

        st.warning(
            "**Why to distrust this.** The model beats the spread, but the line it "
            f"beats correlates with actual margins at only **{pit['spread_corr']:.2f}** "
            f"(the model manages {pit['model_corr']:.2f}). That used to be blamed on "
            "the SBR-parsed spreads being a soft proxy, but real sportsbook lines "
            "from CBBD agree with them to a median 0.5 points and score the same "
            "(~0.55: tournament games are just close). So the line isn't the "
            "explanation. The likelier suspects are residual same-day leakage in "
            "the point-in-time snapshots and the modest sample "
            f"({int(pit['n_bettable'])} games, {int(pit['n_years'])} tournaments). "
            "Treat it as a **lead to re-test on real sportsbook lines**, not a proven "
            "way to beat the spread."
        )

        # Points-edge sweep — pit (honest) vs agg (leakage foil)
        ats = mm_ats["ats"]
        show = ats[ats["method"].isin(["pit", "agg"])].copy()
        show["Ratings"] = show["method"].map(
            {"pit": "Point-in-time (honest)", "agg": "Season-aggregate (leakage foil)"})
        st.subheader("Points-edge sweep")
        st.markdown(
            "Only bet when the model disagrees with the number by at least *K* "
            "points — the spread analogue of the moneyline lab's +EV threshold. "
            "The **season-aggregate** line sits above the honest one purely because "
            "end-of-season ratings already know the result (the same leakage the "
            "Backtest & Calibration page measures)."
        )
        line = alt.Chart(show).mark_line(point=True).encode(
            x=alt.X("edge_pts:Q", title="Minimum edge vs the number (points)"),
            y=alt.Y("roi_pct:Q", title="ROI %"),
            color=alt.Color("Ratings:N", title=None,
                            scale=alt.Scale(
                                domain=["Point-in-time (honest)",
                                        "Season-aggregate (leakage foil)"],
                                range=["#1C6DD0", "#E8590C"])),
            tooltip=["Ratings", alt.Tooltip("edge_pts:Q", title="Edge ≥"),
                     "placed", alt.Tooltip("cover_pct:Q", format=".1f"),
                     alt.Tooltip("roi_pct:Q", format="+.1f")],
        )
        zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(
            strokeDash=[4, 4], color="gray").encode(y="y:Q")
        st.altair_chart((line + zero).properties(height=320), width="stretch")
        disp = show[["Ratings", "edge_pts", "placed", "push", "cover_pct", "roi_pct"]].rename(
            columns={"edge_pts": "Edge ≥ (pts)", "placed": "Bets", "push": "Push",
                     "cover_pct": "Cover %", "roi_pct": "ROI %"})
        st.dataframe(
            disp.style.format({"Edge ≥ (pts)": "{:.0f}", "Cover %": "{:.1f}",
                               "ROI %": "{:+.1f}"})
            .map(lambda v: "color: #2F9E44" if isinstance(v, (int, float)) and v > 0
                 else ("color: #D6336C" if isinstance(v, (int, float)) and v < 0 else ""),
                 subset=["ROI %"]),
            hide_index=True, width="stretch",
        )
        st.caption(
            "Generated by `python margin_model.py`. The point-in-time model trains "
            "only on games from earlier seasons and predicts each tournament game "
            "from ratings as they stood that morning; the season-aggregate twin is "
            "shown only to expose how much leakage flatters the numbers."
        )


# ──────────────────────────────────────────────────────────────
# PAGE: CUSTOM METRIC
# ──────────────────────────────────────────────────────────────

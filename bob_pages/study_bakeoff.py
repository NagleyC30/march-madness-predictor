# bob_pages/study_bakeoff.py — Track Record tab: the model bake-off study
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
    st.subheader("Model Bake-off")
    bake = load_bakeoff()
    if bake is None:
        st.info(
            "The model bake-off hasn't been generated yet. Run "
            "`python model_bakeoff.py` to build it."
        )
    else:
        win = bake["meta"]["window"] if bake["meta"] is not None else "all_prior"
        st.markdown(
            "The tournament model picks between Random Forest and Bagging on "
            "cross-validated **accuracy**. But the betting work showed the model "
            "is **overconfident** — its *picks* can be fine while its "
            "*probabilities* are wrong, and accuracy can't see that. This bakes a "
            "wider roster of classifiers (all scikit-learn, no new dependency) "
            "against each other on **probability quality** — Brier score, "
            "log-loss and calibration error — and tests whether post-hoc "
            "**isotonic calibration** fixes the overconfidence.\n\n"
            f"Walk-forward from 2009, training window **{win}**. Metrics pooled "
            "over every actual tournament game."
        )

        summ = bake["summary"].copy()
        best = summ.sort_values("brier").iloc[0]

        c1, c2, c3 = st.columns(3)
        c1.metric("Best Brier score", f"{best['brier']:.4f}",
                  f"{best['model']} ({best['calibrated']})")
        raw_ll = summ[summ["calibrated"] == "raw"]["log_loss"].mean()
        cal_ll = summ[summ["calibrated"] == "isotonic"]["log_loss"].mean()
        c2.metric("Avg log-loss, raw → calibrated",
                  f"{raw_ll:.3f} → {cal_ll:.3f}",
                  f"{(cal_ll - raw_ll):+.3f}", delta_color="inverse")
        c3.metric("Accuracy spread (all variants)",
                  f"{summ['accuracy'].min():.3f}–{summ['accuracy'].max():.3f}",
                  "picks barely differ")

        st.subheader("Every model, ranked by Brier score")
        st.caption("Lower Brier / log-loss / ECE = better-calibrated probabilities. "
                   "**ECE** is the average gap between confidence and reality.")
        disp = summ.rename(columns={
            "model": "Model", "calibrated": "Calibration", "games": "Games",
            "accuracy": "Accuracy", "brier": "Brier", "log_loss": "Log-loss",
            "ece": "ECE"})

        def _shade_low_good(col):
            """Green (best/low) → red (worst/high) shading, no matplotlib."""
            lo, hi = float(col.min()), float(col.max())
            rng = (hi - lo) or 1.0
            out = []
            for v in col:
                t = (float(v) - lo) / rng
                r = int(46 + (214 - 46) * t)
                g = int(160 + (39 - 160) * t)
                b = int(44 + (40 - 44) * t)
                out.append(f"background-color: rgba({r},{g},{b},0.25)")
            return out

        st.dataframe(
            disp.style.format({"Accuracy": "{:.3f}", "Brier": "{:.4f}",
                               "Log-loss": "{:.4f}", "ECE": "{:.4f}"})
            .apply(_shade_low_good, subset=["Brier", "Log-loss", "ECE"]),
            hide_index=True, width="stretch",
        )

        st.subheader("Reliability — is a stated 70% really a 70%?")
        rel = bake["reliability"]
        model_pick = st.selectbox("Model", sorted(rel["model"].unique()),
                                  index=sorted(rel["model"].unique()).index(best["model"])
                                  if best["model"] in set(rel["model"]) else 0)
        rsub = rel[rel["model"] == model_pick].copy()
        rsub["Calibration"] = rsub["calibrated"]
        diag = pd.DataFrame({"x": [0, 1], "y": [0, 1]})
        line = alt.Chart(rsub).mark_line(point=True).encode(
            x=alt.X("mean_pred:Q", title="Model's predicted probability",
                    scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("obs_freq:Q", title="Actual win frequency",
                    scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("Calibration:N"),
            tooltip=["Calibration", alt.Tooltip("mean_pred:Q", format=".2f"),
                     alt.Tooltip("obs_freq:Q", format=".2f"), "count"],
        )
        perfect = alt.Chart(diag).mark_line(strokeDash=[4, 4], color="gray").encode(
            x="x:Q", y="y:Q")
        st.altair_chart((perfect + line).properties(height=400), width="stretch")
        st.caption(
            "The dashed line is perfect calibration. Points **below** it mean the "
            "model is overconfident (it says 80% but wins less often); calibration "
            "should pull the curve toward the diagonal."
        )
        st.info(
            "**Takeaway.** The models barely differ on *accuracy*, but a lot on "
            "*calibration*: raw boosting and the MLP (a small neural net) are badly "
            "overconfident on this small, tabular dataset — the MLP is the worst raw "
            "model — while Random Forest is already well-calibrated because bagging "
            "averages its trees' votes. **Isotonic calibration** sharply improves the "
            "overconfident models. Next: feed these calibrated probabilities back "
            "into the betting backtest and see whether the +EV edges survive."
        )

        # ── Which model fills the best bracket? ─────────────────────
        pool = bake.get("pool")
        if pool is not None and not pool.empty:
            st.subheader("Which model fills the best bracket?")
            st.markdown(
                "Accuracy and Brier weight every game equally, but a bracket "
                "**pool** doesn't: calling the champion is worth **320** points, a "
                "first-round game only **10**. Each model's full walk-forward "
                "bracket, scored 10/20/40/80/160/320 by round and summed over "
                "2009–2026 — against a **chalk** baseline that always picks the "
                "higher seed."
            )
            chalk_total = float(pool.loc[pool["model"].str.startswith("Chalk"),
                                         "total"].iloc[0]) if pool["model"].str.startswith("Chalk").any() else None
            pool_disp = pool.copy()
            pool_disp["beats_chalk"] = pool_disp["total"] >= (chalk_total or 0)
            bar = alt.Chart(pool_disp).mark_bar().encode(
                x=alt.X("total:Q", title="Total pool points (2009–2026)"),
                y=alt.Y("model:N", sort="-x", title=None),
                color=alt.Color("beats_chalk:N", title="Beats chalk?",
                                scale=alt.Scale(domain=[True, False],
                                                range=["#2F9E44", "#D6336C"])),
                tooltip=["model", "total", "avg_per_year", "pct_of_max"],
            )
            rule = None
            if chalk_total is not None:
                rule = alt.Chart(pd.DataFrame({"x": [chalk_total]})).mark_rule(
                    strokeDash=[4, 4], color="gray").encode(x="x:Q")
            st.altair_chart((bar + rule) if rule is not None else bar,
                            width="stretch")

            round_cols = ["R64", "R32", "S16", "E8", "F4", "Championship"]
            pd_disp = pool[["model", "total", "avg_per_year", "pct_of_max"] + round_cols].rename(
                columns={"model": "Model", "total": "Total", "avg_per_year": "Avg/yr",
                         "pct_of_max": "% of max"})
            st.dataframe(
                pd_disp.style.format({"Total": "{:.0f}", "Avg/yr": "{:.1f}",
                                      "% of max": "{:.1f}",
                                      **{c: "{:.0f}" for c in round_cols}}),
                hide_index=True, width="stretch",
            )
            st.info(
                "**Takeaway.** **Random Forest** fills the best bracket and beats "
                "chalk by about 30 points a year; **SVM** edges chalk too. The "
                "**MLP is the worst by far**: the same overfitting that wrecked its "
                "calibration also busts its brackets. Under the app's cascade "
                "scoring a game only counts if *both* teams in your predicted "
                "matchup actually reached it, so deep-round credit is rare, but the "
                "comparison is apples-to-apples across models. (Before 2026-12-13 "
                "the Final Four paired the wrong regions, which is why the "
                "Championship column used to be 0 for everyone.)"
            )

        # ── Does more training data help? ───────────────────────────
        rs = bake.get("regseason")
        if rs is not None and not rs.empty:
            st.subheader("Does more training data help? (the ~90k-game test)")
            st.markdown(
                "The overconfidence above comes partly from training on only ~1,000 "
                "tournament games — so the obvious fix is *more data*. We tested that "
                "directly: same feature space, same model (HistGradientBoosting), same "
                "test games — only the **training set** changes, from ~1,000 "
                "tournament games to the **~90,000-game regular-season log**."
            )
            rd = rs.rename(columns={
                "model": "Training set", "calibrated": "Calibration",
                "games": "Test games", "accuracy": "Accuracy", "brier": "Brier",
                "log_loss": "Log-loss", "ece": "ECE"})
            st.dataframe(
                rd.style.format({"Accuracy": "{:.3f}", "Brier": "{:.4f}",
                                 "Log-loss": "{:.4f}", "ECE": "{:.4f}"})
                .apply(_shade_low_good, subset=["Brier", "Log-loss"]),
                hide_index=True, width="stretch")
            st.warning(
                "**Surprise: more data made it *worse*.** Training on the full "
                "regular-season log **lowered** accuracy (0.80 vs 0.86) and worsened "
                "Brier and log-loss. Regular-season games are a **different "
                "distribution** — blowouts, home courts, mismatched teams — so the "
                "extra volume dilutes the tournament-specific signal instead of "
                "reducing variance. **More data only helps when it's on-distribution.** "
                "(Both regimes share the season-aggregate ratings leakage, so the "
                "*absolute* numbers are optimistic — but the *relative* comparison, "
                "which is the point, holds.)"
            )


# ──────────────────────────────────────────────────────────────
# PAGE: HOW THE MODELS WORK
# ──────────────────────────────────────────────────────────────

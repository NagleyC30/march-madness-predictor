# bob_pages/study_windows.py — Track Record tab: tournament training-window study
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
    st.subheader("Walk-Forward Model Accuracy")
    wf = results["wf"]
    summary = results["summary"]
    if wf is None or summary is None:
        st.warning("No precomputed accuracy data. Run `python precompute.py` first.")
    else:
        st.markdown(
            "**Independent accuracy** asks the model about every game that actually "
            "happened. **Cascade accuracy** only counts games where the simulated "
            "bracket sent the same two teams as reality (so it compounds earlier "
            "mistakes). Both are shown."
        )

        st.subheader("Accuracy by training window")
        s = summary.copy().sort_values("indep_acc", ascending=False)
        s_disp = s[["window", "indep_acc", "indep_correct", "indep_total",
                    "cascade_acc"]].rename(columns={
            "window": "Training window", "indep_acc": "Independent acc",
            "indep_correct": "Correct", "indep_total": "Games",
            "cascade_acc": "Cascade acc"})
        st.dataframe(
            s_disp.style.format({"Independent acc": "{:.1%}", "Cascade acc": "{:.1%}"}),
            hide_index=True, width="stretch",
        )

        st.altair_chart(
            alt.Chart(s).mark_bar().encode(
                x=alt.X("indep_acc:Q", title="Independent accuracy",
                        scale=alt.Scale(domain=[0.5, 0.8]), axis=alt.Axis(format="%")),
                y=alt.Y("window:N", title="Training window", sort="-x"),
                tooltip=[alt.Tooltip("indep_acc:Q", format=".1%")],
                color=alt.value("#E8590C"),
            ).properties(height=200),
            width="stretch",
        )

        st.subheader("Accuracy over time")
        by_year = (wf.groupby(["window", "test_year"])
                   .apply(lambda g: g["indep_correct"].sum() / g["indep_total"].sum()
                          if g["indep_total"].sum() > 0 else np.nan)
                   .reset_index(name="accuracy"))
        sel = st.multiselect("Windows", list(mm.TRAINING_WINDOWS.keys()),
                             default=["all_prior", "last_5_years"])
        plot_df = by_year[by_year["window"].isin(sel)] if sel else by_year
        line = alt.Chart(plot_df).mark_line(point=True).encode(
            x=alt.X("test_year:O", title="Tournament year"),
            y=alt.Y("accuracy:Q", title="Independent accuracy",
                    scale=alt.Scale(domain=[0.4, 0.95]), axis=alt.Axis(format="%")),
            color=alt.Color("window:N", title="Window"),
            tooltip=["window", "test_year", alt.Tooltip("accuracy:Q", format=".1%")],
        )
        baseline = alt.Chart(pd.DataFrame({"y": [0.5]})).mark_rule(
            strokeDash=[4, 4], color="gray").encode(y="y:Q")
        st.altair_chart((line + baseline).properties(height=350),
                        width="stretch")

        st.subheader("Accuracy by tournament round")
        by_round = (wf.groupby("round").apply(lambda g: pd.Series({
            "accuracy": g["indep_correct"].sum() / g["indep_total"].sum()
                        if g["indep_total"].sum() > 0 else np.nan,
            "games": int(g["indep_total"].sum()),
        })).reindex(mm.ALL_ROUND_NAMES).reset_index())
        by_round["round_label"] = by_round["round"].map(mm.ROUND_LABELS)
        st.altair_chart(
            alt.Chart(by_round.dropna()).mark_bar().encode(
                x=alt.X("round_label:N", title="Round",
                        sort=[mm.ROUND_LABELS[r] for r in mm.ALL_ROUND_NAMES]),
                y=alt.Y("accuracy:Q", title="Independent accuracy",
                        axis=alt.Axis(format="%")),
                tooltip=["round_label",
                         alt.Tooltip("accuracy:Q", format=".1%"), "games"],
                color=alt.value("#1C6DD0"),
            ).properties(height=300),
            width="stretch",
        )
        st.caption(
            "Early rounds (more games, bigger seed gaps) are easiest; later "
            "rounds have few samples so accuracy is noisier."
        )


# ──────────────────────────────────────────────────────────────
# PAGE: MODEL BAKE-OFF
# ──────────────────────────────────────────────────────────────

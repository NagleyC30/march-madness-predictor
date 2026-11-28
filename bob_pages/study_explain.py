# bob_pages/study_explain.py — Track Record tab: how the model works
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
    _, FEATURES = load_raw()
    st.subheader("How the Models Work")
    st.markdown(
        "A plain-English tour of the classifiers behind the predictions — what "
        "each one actually *does*, why we use several, and whether a neural "
        "network would help. The numbers that rank these models live on the "
        "**Model Bake-off** page; this page explains the machinery."
    )

    st.header("How the model sees a game")
    st.markdown(
        "Every game is reduced to one row of **differences**. For each of the "
        f"**{len(FEATURES)}** KenPom/Barttorvik ratings we subtract the lower seed's value from the "
        "higher seed's, and the model learns to predict **`HIGH_SEED_WINS`** (1 if "
        "the better seed wins). So a *positive* number always means \"the "
        "favorite has more of this stat.\" The model never sees team names — only "
        "these rating gaps, which is what lets it generalize to matchups it has "
        "never seen."
    )

    expl = load_explainers()

    st.header("What the model actually looks at")
    st.markdown(
        "Impurity-based feature importance from a Random Forest trained on every "
        "historical tournament game — how often each rating gap is the thing that "
        "decides a split. The efficiency margins dominate; team names, seeds and "
        "conference never enter."
    )
    imp = expl["importance"].copy()
    chart = alt.Chart(imp).mark_bar(color="#1C6DD0").encode(
        x=alt.X("importance:Q", title="Importance"),
        y=alt.Y("feature:N", sort="-x", title=None),
        tooltip=["feature", alt.Tooltip("importance:Q", format=".3f")],
    )
    st.altair_chart(chart.properties(height=420), width="stretch")
    st.caption(
        "**BADJ EM / KADJ EM** are Barttorvik's and KenPom's adjusted efficiency "
        "margins (points per 100 possessions vs. an average team); **WAB** is "
        "\"wins above bubble\"; **BARTHAG** is a power rating. In short: the model "
        "leans on how much better one team is at scoring and preventing scoring."
    )

    st.header("A single decision tree")
    st.markdown(
        "The simplest building block. A tree asks yes/no questions about the "
        "rating gaps, funneling each game down to a prediction. Here's a **real** "
        "depth-3 tree trained on the data (shortened for readability) — read "
        "`BADJ EM <= 11.50` as \"is the favorite's efficiency-margin edge 11.5 or "
        "less?\":"
    )
    st.code(expl["tree"], language="text")
    st.markdown(
        "One tree is easy to read but **brittle** — nudge the data and the splits "
        "jump around (high variance). Every model below is a strategy for taming "
        "that brittleness."
    )

    st.header("The roster, in plain English")
    with st.expander("🌲 Bagging & Random Forest — averaging many trees", expanded=True):
        st.markdown(
            "**Bagging** trains many trees, each on a random resample of the games, "
            "and averages their votes. Averaging cancels the individual trees' "
            "random errors, so the ensemble is far steadier than any one tree. "
            "**Random Forest** adds one twist: at each split a tree may only "
            "consider a random subset of the features, which *decorrelates* the "
            "trees so the averaging helps even more.\n\n"
            "Because the prediction is a **vote share** across hundreds of trees, "
            "Random Forest's probabilities come out naturally well-behaved — which "
            "is exactly why it was the best-**calibrated** and best **bracket-pool** "
            "model in the bake-off."
        )
    with st.expander("🚀 Boosting — HistGradientBoosting / XGBoost"):
        st.markdown(
            "Boosting builds trees **in sequence**, each one focused on the games "
            "the previous trees got wrong. This chases accuracy aggressively and "
            "often ranks games very well — but it also tends to become "
            "**overconfident**, pushing probabilities toward 0 or 1. In the "
            "bake-off, raw HistGradientBoosting was badly miscalibrated until "
            "isotonic calibration reined it in. **XGBoost/LightGBM** are faster, "
            "regularized cousins of the same idea; we've left them out for now to "
            "avoid an extra deploy dependency, since HistGradientBoosting already "
            "represents the family."
        )
    with st.expander("📈 Logistic Regression — the calibrated baseline"):
        st.markdown(
            "A straight-line model: it weights each rating gap and squashes the sum "
            "into a probability. It can't capture interactions the way trees do, so "
            "its accuracy is a touch lower — but its probabilities are honest by "
            "construction, which makes it a valuable sanity-check baseline."
        )
    with st.expander("🧭 SVM — drawing the widest boundary"):
        st.markdown(
            "A Support Vector Machine finds the boundary that separates "
            "favorite-wins from upset games with the **widest possible margin**, "
            "and (with an RBF kernel) can bend that boundary into curves. Solid "
            "accuracy, but its raw scores aren't true probabilities without extra "
            "calibration."
        )
    with st.expander("🧠 MLP — a (small) neural network"):
        st.markdown(
            "A multi-layer perceptron stacks layers of weighted sums and "
            "non-linearities, learning its own feature combinations instead of "
            "being handed them. In principle the most flexible model here — in "
            "practice, on the bake-off it was the **worst**: badly overconfident "
            "and the weakest bracket-filler. See the next section for why, and "
            "whether it's worth pursuing."
        )

    st.header("Could this be a neural network?")
    st.markdown(
        "Yes — and it already partly is (the **MLP** above is a small neural net, "
        "and it needs no extra dependency). The real question is whether a "
        "*bigger, deeper* net would help. On this data, probably not yet:"
    )
    st.markdown(
        "- **The blocker is data size, not tooling.** The tournament model trains "
        f"on only ~1,000 games (with {len(FEATURES)} rating features). Deep nets are hungry; on "
        "small, tabular data they **overfit** — exactly what we saw (the MLP's "
        "log-loss blew up to 1.69). Gradient-boosted trees usually *beat* neural "
        "nets in this regime.\n"
        "- **But \"just add more data\" isn't a free lunch.** We tested it: training "
        "the same model on the **~90,000-game regular-season log** instead of ~1,000 "
        "tournament games made tournament predictions **worse**, not better "
        "(accuracy 0.80 vs 0.86; higher Brier and log-loss). Regular-season games "
        "are a *different distribution* — blowouts, home courts, mismatches — so the "
        "extra volume dilutes the tournament signal. More data only helps if it's "
        "**on-distribution**; see the Bake-off's *\"more data\"* section.\n"
        "- **Calibration still applies.** Neural nets are miscalibrated out of the "
        "box too, so they'd need the same isotonic/Platt step the trees got.\n"
        "- **Deploy cost.** A real deep net means PyTorch/Keras — heavy for this "
        "Streamlit app — whereas the MLP rides along inside scikit-learn for free."
    )
    st.info(
        "**Bottom line.** More flexible ≠ better on a small dataset, and — as we "
        "found — more *data* isn't automatically better either when it comes from a "
        "different distribution. Random Forest quietly wins here because averaging "
        "keeps it honest. A genuine deep net would need *on-distribution* data at "
        "scale (e.g. many seasons of neutral-site games between tournament-quality "
        "teams), which we don't have — so it stays a labelled experiment, not the "
        "default."
    )


# ──────────────────────────────────────────────────────────────
# PAGE: BETTING SIMULATION
# ──────────────────────────────────────────────────────────────

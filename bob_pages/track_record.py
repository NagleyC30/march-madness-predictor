# bob_pages/track_record.py — How good is BOB, and how do we know?
#
# Replaces Model Accuracy + Backtest & Calibration + Model Bake-off + How the
# Models Work. Three tabs:
#   Backtest      the honest walk-forward record of the production model
#                 (point-in-time ratings, 2018-2026), with baselines
#   Model study   the finished experiments that chose it (6 algorithms, 5
#                 training windows, more-data test)
#   How it works  feature importance, a real decision tree, plain-English guide

import altair as alt
import pandas as pd
import streamlit as st

from bob_pages import study_bakeoff, study_explain, study_windows
from bob_pages.shared import fmt_pct, load_game_backtest, load_game_backtest_pit

TYPE_LABELS = {"nonconf": "Non-conference", "conf": "Conference",
               "conf_tourney": "Conf. tournament", "postseason": "Postseason"}


def _backtest():
    pit = load_game_backtest_pit()
    if pit["meta"] is None:
        st.warning("No backtest found. Run `python backtest_pit.py` locally.")
        return
    pm = pit["meta"].iloc[0]
    st.markdown(
        "**Walk-forward:** to predict a season, BOB trains only on the seasons "
        "before it. **Point-in-time:** every game uses the ratings as they stood "
        "the morning of that game (Barttorvik's daily time machine), never the "
        "end-of-season numbers that already know the result. That's the same "
        "setup BOB runs live this season.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", fmt_pct(pm["acc_pit"]),
              f"{pm['acc_pit'] - pm['base_home_acc']:+.1%} vs home team")
    c2.metric("Brier score", f"{pm['brier_pit']:.3f}",
              help="Mean squared error of the probabilities; 0.25 = coin flip.")
    c3.metric("Log loss", f"{pm['logloss_pit']:.3f}")
    c4.metric("Games", f"{int(pm['n_games']):,}",
              help=f"{int(pm['season_min'])}–{int(pm['season_max'])}")

    summ = pit["summary"]
    by_year = summ.groupby("YEAR")[["correct_pit", "correct_agg", "n"]].sum()
    by_year["Point-in-time (honest)"] = by_year["correct_pit"] / by_year["n"]
    by_year["Season-aggregate (leaky)"] = by_year["correct_agg"] / by_year["n"]
    long = by_year.reset_index().melt(
        id_vars="YEAR", value_vars=["Point-in-time (honest)", "Season-aggregate (leaky)"],
        var_name="Ratings", value_name="accuracy")
    st.subheader("Accuracy by season")
    st.altair_chart(alt.Chart(long).mark_line(point=True).encode(
        x=alt.X("YEAR:O", title="Season"),
        y=alt.Y("accuracy:Q", title="Accuracy", scale=alt.Scale(domain=[0.6, 0.85]),
                axis=alt.Axis(format="%")),
        color=alt.Color("Ratings:N", title=None),
        tooltip=["YEAR", "Ratings", alt.Tooltip("accuracy:Q", format=".1%")],
    ).properties(height=300), width="stretch")
    st.caption(
        f"The gap between the lines is leakage: with end-of-season ratings the same "
        f"model looks {pm['acc_agg'] - pm['acc_pit']:+.1%} better than it really is. "
        "BOB only reports the honest line. 2021 is the empty-arena COVID season.")

    st.subheader("By game type")
    bt = summ.groupby("GAME_TYPE")[["correct_pit", "n"]].sum()
    bt["Accuracy"] = bt["correct_pit"] / bt["n"]
    bt = bt.reset_index()
    bt["Game type"] = bt["GAME_TYPE"].map(TYPE_LABELS).fillna(bt["GAME_TYPE"])
    st.dataframe(bt[["Game type", "n", "Accuracy"]].rename(columns={"n": "Games"}),
                 hide_index=True,
                 column_config={"Accuracy": st.column_config.NumberColumn(format="percent")})
    st.caption("Postseason games are the hardest: by March the teams left are evenly "
               "matched.")

    agg = load_game_backtest()
    if agg["calib"] is not None:
        with st.expander("Calibration (season-aggregate backtest, 2011–2026)"):
            calib = agg["calib"]
            cg = calib[calib["group"] == "all"].copy()
            cg["Predicted"] = cg["sum_pred"] / cg["n"]
            cg["Actual"] = cg["sum_actual"] / cg["n"]
            diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(
                strokeDash=[5, 5], color="gray").encode(x="x:Q", y="y:Q")
            pts = alt.Chart(cg).mark_circle(opacity=0.85).encode(
                x=alt.X("Predicted:Q", title="Predicted P(home win)",
                        axis=alt.Axis(format="%")),
                y=alt.Y("Actual:Q", title="Observed home win rate",
                        axis=alt.Axis(format="%")),
                size=alt.Size("n:Q", title="Games"),
                tooltip=[alt.Tooltip("Predicted:Q", format=".1%"),
                         alt.Tooltip("Actual:Q", format=".1%"), "n"])
            st.altair_chart((diag + pts).properties(height=340), width="stretch")
            st.caption("Points on the diagonal mean the probabilities can be taken "
                       "at face value. The live-season version is on the home page.")


def _study():
    st.info(
        "**What the experiments concluded.** We tested six algorithms (logistic "
        "regression, random forest, bagging, gradient boosting, SVM, a neural net), "
        "five training windows, and adding ~90k regular-season games to the "
        "tournament model. **Accuracy landed in a narrow 66–72% band no matter "
        "what**, so the ceiling is the information in the ratings, not the "
        "algorithm. BOB ships one model, gradient boosting trained point-in-time, "
        "and puts the effort into honest measurement instead of model shopping. "
        "The details are below.")
    study_bakeoff.render()
    st.divider()
    study_windows.render()


def render():
    st.title("Track Record")
    tabs = st.tabs(["📈 Backtest", "🧪 Model study", "🌳 How it works"])
    with tabs[0]:
        _backtest()
    with tabs[1]:
        _study()
    with tabs[2]:
        study_explain.render()

# bob_pages/bracket.py — the March bracket tab on the Predict page.
#
# Shows BOB's tournament bracket: the Opening Round (play-in) games first, then
# the 64-team bracket by round, marking picks right or wrong once games are
# played. Which bracket files exist depends on the time of year:
#   * bracket_frozen_<year>.csv (+ _play_in_)  locked before the round of 64
#     (freeze_bracket.py) — the official BOB bracket from 2027;
#   * bracket_all_windows.csv (+ _play_in)     a preview forecast of an unplayed
#     field (predict_all_windows.py), before the freeze;
#   * bracket_prediction_<year>.csv            older frozen pre-tournament
#     brackets, and _corrected re-makes (corrected_bracket.py).

import glob
import os
import re

import pandas as pd
import streamlit as st

import bracket_contest as bc
import branding as brand
import mm_model as mm

DATA_DIR = "data"
ROUND_ORDER = ["R64", "R32", "S16", "E8", "F4", "Championship"]


def _read(path):
    return pd.read_csv(path) if path and os.path.exists(path) else None


def available_brackets(data_dir=DATA_DIR):
    """Every bracket we can show, newest year first. Each item is a dict with
    label, year, bracket (DataFrame) and play_in (DataFrame or None)."""
    out = []
    for path in glob.glob(os.path.join(data_dir, "bracket_frozen_*.csv")):
        m = re.fullmatch(r"bracket_frozen_(\d{4})\.csv", os.path.basename(path))
        if m:
            y = int(m.group(1))
            out.append({"year": y, "order": 0,
                        "label": f"{y} — BOB's bracket, frozen before the round of 64",
                        "bracket": _read(path),
                        "play_in": _read(os.path.join(data_dir, f"bracket_frozen_play_in_{y}.csv"))})
    frozen_years = {b["year"] for b in out}

    meta = _read(os.path.join(data_dir, "bracket_all_windows_meta.csv"))
    allw = _read(os.path.join(data_dir, "bracket_all_windows.csv"))
    played = set(_read(os.path.join(data_dir, "tourney_games_cbbd.csv"))["YEAR"]) \
        if os.path.exists(os.path.join(data_dir, "tourney_games_cbbd.csv")) else set()
    if meta is not None and allw is not None:
        y, w = int(meta["target_year"].iloc[0]), meta["best_window"].iloc[0]
        if y not in frozen_years and y not in played:
            pi = _read(os.path.join(data_dir, "bracket_all_windows_play_in.csv"))
            out.append({"year": y, "order": 1,
                        "label": f"{y} — preview forecast (not frozen yet)",
                        "bracket": allw[allw["WINDOW"] == w],
                        "play_in": pi[pi["WINDOW"] == w] if pi is not None and len(pi) else None})

    for path in glob.glob(os.path.join(data_dir, "bracket_prediction_*.csv")):
        m = re.fullmatch(r"bracket_prediction_(\d{4})(_corrected)?\.csv",
                         os.path.basename(path))
        if not m:
            continue
        y, corrected = int(m.group(1)), bool(m.group(2))
        label = (f"{y} — corrected re-make (today's code)" if corrected
                 else f"{y} — BOB's frozen pre-tournament bracket")
        pi = os.path.join(data_dir, f"bracket_play_in_{y}{'_corrected' if corrected else ''}.csv")
        out.append({"year": y, "order": 3 if corrected else 2, "label": label,
                    "bracket": _read(path), "play_in": _read(pi)})
    return sorted(out, key=lambda b: (-b["year"], b["order"]))


def round_winners(year, data_dir=DATA_DIR):
    """{round: winners} and the set of play-in winners, from CBBD results."""
    g = _read(os.path.join(data_dir, "tourney_games_cbbd.csv"))
    if g is None or year not in set(g["YEAR"]):
        return {}, set()
    g = g[g["YEAR"] == year]
    rounds = {}
    for r in g[~g["FIRST_FOUR"]].itertuples(index=False):
        rounds.setdefault(r.ROUND, set()).add(r.WINNER)
    return rounds, set(g.loc[g["FIRST_FOUR"], "WINNER"])


def bracket_table(bracket, winners):
    """Display rows: game, BOB's pick, its probability, and ✅/❌ once played."""
    b = bracket.copy()
    b["ROUND"] = pd.Categorical(b["ROUND"], ROUND_ORDER, ordered=True)
    b = b.sort_values(["ROUND", "REGION"])
    p_pick = [p if w == h else 1 - p for p, w, h in
              zip(b["PROB_HIGH_WINS"], b["PRED_WINNER"], b["TEAM_HIGH"])]
    t = pd.DataFrame({
        "Round": b["ROUND"].map(lambda r: mm.ROUND_LABELS.get(r, r)).astype(str),
        "Region": b["REGION"].astype(str),
        "Game": [f"({int(sh)}) {th} vs ({int(sl)}) {tl}" for th, sh, tl, sl in
                 zip(b["TEAM_HIGH"], b["SEED_HIGH"], b["TEAM_LOW"], b["SEED_LOW"])],
        "BOB pick": b["PRED_WINNER"].values,
        "Win prob": p_pick,
    })
    if winners:
        t["Result"] = ["✅" if w in winners.get(str(r), set()) else "❌"
                       for w, r in zip(b["PRED_WINNER"], b["ROUND"])]
    return t.reset_index(drop=True)


def play_in_table(play_in, pi_winners):
    p = play_in
    t = pd.DataFrame({
        "Region": p["REGION"].astype(str),
        "Seed slot": p["SEED"].astype(int),
        "Game": [f"{a} vs {b}" for a, b in zip(p["TEAM_A"], p["TEAM_B"])],
        "BOB pick": p["PRED_WINNER"],
        "Win prob": [pa if w == a else 1 - pa for pa, w, a in
                     zip(p["PROB_A_WINS"], p["PRED_WINNER"], p["TEAM_A"])],
        "Status": ["Real result" if x else "Predicted" for x in p["PLAYED"]],
    })
    if pi_winners:
        t["Result"] = ["✅" if w in pi_winners else "❌" for w in p["PRED_WINNER"]]
    return t


def _still_blind(year):
    """The year's bracket battle is open, so BOB's bracket stays hidden here too."""
    field = bc.load_field(year)
    return not field.empty and not bc.closed(field)


def render():
    brackets = [b for b in available_brackets() if not _still_blind(b["year"])]
    if not brackets:
        st.info("No bracket yet. After Selection Sunday, add the field and run "
                "`python predict_all_windows.py` for a preview; after the Opening "
                "Round, `python freeze_bracket.py` locks BOB's bracket.")
        return
    choice = st.selectbox("Bracket", [b["label"] for b in brackets])
    b = next(x for x in brackets if x["label"] == choice)
    year, bracket = b["year"], b["bracket"]
    winners, pi_winners = round_winners(year)

    champ = bracket.loc[bracket["ROUND"] == "Championship", "PRED_WINNER"]
    f4 = bracket[bracket["ROUND"] == "F4"]
    c1, c2 = st.columns([1, 2])
    c1.metric("BOB's champion", champ.iloc[0] if len(champ) else "—")
    c2.metric("Final Four", " · ".join(sorted(set(f4["TEAM_HIGH"]) | set(f4["TEAM_LOW"]))))
    if "FROZEN_UTC" in bracket:
        st.caption(f"Frozen {bracket['FROZEN_UTC'].iloc[0]} UTC, after the Opening "
                   "Round and before the round of 64. Never rewritten.")
    if winners:
        pts = {"R64": 10, "R32": 20, "S16": 40, "E8": 80, "F4": 160, "Championship": 320}
        score = sum(pts[r] * int(bracket.loc[bracket["ROUND"] == r, "PRED_WINNER"]
                                 .isin(winners.get(r, set())).sum()) for r in pts)
        st.caption(f"Score so far: **{score}** of 1920 (ESPN scoring: 10/20/40/80/"
                   "160/320 when a pick wins that round).")

    st.subheader("Opening Round")
    if b["play_in"] is not None and len(b["play_in"]):
        st.markdown(
            "From 2027 the field is 76 teams: **12 Opening Round games** (the 12 "
            "lowest-seeded automatic qualifiers and the 12 lowest-seeded at-large "
            "teams) decide the last spots in the 64-team bracket. Through 2026 it "
            "was the 4-game First Four.")
        st.dataframe(play_in_table(b["play_in"], pi_winners).style.format(
            {"Win prob": "{:.0%}"}), hide_index=True, width="stretch")
    else:
        st.caption("No play-in predictions saved for this bracket (older brackets "
                   "filled play-in slots without predicting them).")

    st.subheader("The bracket")
    t = bracket_table(bracket, winners)
    rounds = list(dict.fromkeys(t["Round"]))
    pick = st.radio("Round", ["All"] + rounds, horizontal=True)
    shown = t if pick == "All" else t[t["Round"] == pick]
    st.dataframe(shown.style.format({"Win prob": "{:.0%}"}), hide_index=True,
                 width="stretch")
    brand.swipe_hint()

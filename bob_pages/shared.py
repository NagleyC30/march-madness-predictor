# bob_pages/shared.py — cached data loaders + small helpers shared by the pages.
# (Moved out of the old single-file app.py.)

import os

import pandas as pd
import streamlit as st

import betting_strategies as bs
import game_model as gm
import mm_model as mm
import model_explain as me

DATA_DIR = "data"

@st.cache_data
def load_raw():
    df = mm.load_data()
    return df, mm.get_features(df)


@st.cache_data
def load_results():
    """Load precomputed result CSVs (may be missing before precompute runs)."""
    out = {}
    for key, fname in {
        "wf": "walk_forward_accuracy.csv",
        "bet": "betting_simulation.csv",
        "bet_real": "betting_simulation_real.csv",
        "bet_flip": "betting_simulation_spreadflip.csv",
        "bet_real_meta": "betting_real_meta.csv",
        "summary": "window_summary.csv",
        "bracket2026": "bracket_prediction_2026.csv",
        "bracket_windows": "bracket_all_windows.csv",
        "bracket_windows_meta": "bracket_all_windows_meta.csv",
        "meta": "meta.csv",
    }.items():
        path = os.path.join(DATA_DIR, fname)
        out[key] = pd.read_csv(path) if os.path.exists(path) else None
    return out


@st.cache_data
def load_strategy_lab():
    """Load the per-game predictions table and compute every betting strategy
    live (cheap post-processing). Returns None if the table isn't built yet."""
    path = os.path.join(DATA_DIR, "bet_games.csv")
    if not os.path.exists(path):
        return None
    games = bs.load_games(path)
    summary, equity = bs.run_all(games)
    slices = pd.concat([bs.run_slices(games, "round"),
                        bs.run_slices(games, "seed")], ignore_index=True)
    sweep = bs.run_edge_sweep(games)
    out = {"games": games, "summary": summary, "equity": equity,
           "slices": slices, "edge_sweep": sweep}

    # Calibrated twin (backtest_calibrated.py): same bets, isotonic-calibrated
    # probabilities. Lets the lab put raw vs calibrated ROI side by side.
    cal_path = os.path.join(DATA_DIR, "bet_games_calibrated.csv")
    if os.path.exists(cal_path):
        cal_summary, _ = bs.run_all(bs.load_games(cal_path))
        out["cal_summary"] = cal_summary
    return out


@st.cache_data
def load_margin_model():
    """Load the Tier-2 margin/ATS backtest (margin_model.py). It retrains 20
    regressors, so unlike the strategy lab it's precomputed to disk, not live.
    Returns None until it's been generated."""
    ats = os.path.join(DATA_DIR, "margin_model_ats.csv")
    meta = os.path.join(DATA_DIR, "margin_model_meta.csv")
    if not (os.path.exists(ats) and os.path.exists(meta)):
        return None
    return {"ats": pd.read_csv(ats), "meta": pd.read_csv(meta)}


@st.cache_data
def load_explainers():
    """Teaching artifacts for the 'How the Models Work' page — precomputed to disk
    by `python model_explain.py` (instant), or computed live as a fallback."""
    return me.load_artifacts()


@st.cache_data
def load_bakeoff():
    """Load the precomputed model bake-off (model_bakeoff.py). Returns None if it
    hasn't been generated yet."""
    s_path = os.path.join(DATA_DIR, "model_bakeoff_summary.csv")
    r_path = os.path.join(DATA_DIR, "model_bakeoff_reliability.csv")
    if not (os.path.exists(s_path) and os.path.exists(r_path)):
        return None
    out = {"summary": pd.read_csv(s_path), "reliability": pd.read_csv(r_path)}
    m_path = os.path.join(DATA_DIR, "model_bakeoff_meta.csv")
    out["meta"] = pd.read_csv(m_path).iloc[0] if os.path.exists(m_path) else None
    p_path = os.path.join(DATA_DIR, "bracket_pool_summary.csv")
    out["pool"] = pd.read_csv(p_path) if os.path.exists(p_path) else None
    rs_path = os.path.join(DATA_DIR, "regseason_compare_summary.csv")
    out["regseason"] = pd.read_csv(rs_path) if os.path.exists(rs_path) else None
    return out




@st.cache_data
def load_game_backtest():
    """Load the precomputed general-model backtest CSVs (from backtest.py)."""
    out = {}
    for key, fname in {
        "summary": "game_backtest_summary.csv",
        "calib": "game_calibration.csv",
        "meta": "game_backtest_meta.csv",
    }.items():
        path = os.path.join(DATA_DIR, fname)
        out[key] = pd.read_csv(path) if os.path.exists(path) else None
    return out


@st.cache_data
def load_game_backtest_pit():
    """Load the point-in-time vs. season-aggregate comparison (backtest_pit.py)."""
    out = {}
    for key, fname in {
        "summary": "game_backtest_pit_summary.csv",
        "calib": "game_calibration_pit.csv",
        "meta": "game_backtest_pit_meta.csv",
    }.items():
        path = os.path.join(DATA_DIR, fname)
        out[key] = pd.read_csv(path) if os.path.exists(path) else None
    return out


@st.cache_resource(show_spinner="Loading game model…")
def load_game_predictor():
    """Load the pre-trained general game model + its ratings table (both built by
    fetch_data.py / game_model.py). Returns (artifact, ratings) or (None, None)."""
    artifact = gm.load_model()
    if artifact is None or not os.path.exists(gm.RATINGS_FILE):
        return None, None
    return artifact, gm.load_ratings()


# ──────────────────────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────────────────────

def fmt_pct(x):
    return "—" if pd.isna(x) else f"{x:.1%}"


def round_label(code):
    return mm.ROUND_LABELS.get(code, code)

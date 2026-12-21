# test_bob_i.py — offline checks for BOB-I and the three-way comparison.
#   python -m pytest test_bob_i.py -q

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

import game_model as gm
from bob_i import compare as cmp
from bob_i import info
from bob_i import model_i as mi
from bob_i import policy as pol
from bob_i import shadow as sh


# ── info ──────────────────────────────────────────────────────

def test_entropy_and_lock_line():
    assert info.entropy_bits(0.5) == pytest.approx(1.0)
    assert info.entropy_bits(1.0) == pytest.approx(0.0, abs=1e-9)
    assert info.entropy_bits(0.3) == pytest.approx(info.entropy_bits(0.7))
    assert info.LOCK_BITS == pytest.approx(0.469, abs=1e-3)


def test_log_loss_and_gain_in_bits():
    assert info.log_loss_bits(0.5, 1) == pytest.approx(1.0)
    assert info.log_loss_bits(0.5, 0) == pytest.approx(1.0)
    assert info.log_loss_bits(0.75, 1) == pytest.approx(np.log2(4 / 3))
    # p saved bits over the coin flip when it leaned the right way
    assert info.info_gain_bits(0.8, 0.5, 1) > 0 > info.info_gain_bits(0.8, 0.5, 0)


def test_kl():
    assert info.kl_bits(0.6, 0.6) == pytest.approx(0.0, abs=1e-12)
    assert info.kl_bits(0.55, 0.5) == pytest.approx(0.00722, abs=1e-4)
    # the same 5-point gap is more bits near the extremes
    assert info.kl_bits(0.95, 0.90) > info.kl_bits(0.55, 0.50)


def test_devig_and_payout():
    assert info.devig_home(-110, -110) == pytest.approx(0.5)
    p = float(info.devig_home(-200, 170))
    assert 0.64 < p < 0.66
    assert np.isnan(info.devig_home(np.nan, 150))
    assert np.isnan(info.devig_home(-110, 500))          # not a two-way market
    assert info.american_payout(150) == pytest.approx(1.5)
    assert info.american_payout(-200) == pytest.approx(0.5)


def test_mutual_info_and_mrmr_prefers_new_information():
    rng = np.random.default_rng(0)
    n = 20000
    a = rng.normal(size=n)
    b = rng.normal(size=n)
    y = ((a + 0.7 * b + rng.normal(scale=0.8, size=n)) > 0).astype(int)
    a_copy = a + rng.normal(scale=0.05, size=n)            # redundant with a
    noise = rng.normal(size=n)
    hc = rng.integers(0, 2, size=n)
    X = np.column_stack([a, a_copy, b, noise, hc])
    names = ["a", "a_copy", "b", "noise", "hc"]
    assert info.mutual_info_bits(a, y) > info.mutual_info_bits(b, y) > info.mutual_info_bits(noise, y)
    order = info.mrmr_order(X, y, names)["feature"].tolist()
    assert order[0] in ("a", "a_copy")
    assert order[1] == "b"              # new information beats the near-copy


def test_scorecard():
    sc = info.scorecard([0.9, 0.2, 0.6], [1, 0, 0], np.full(3, 0.5))
    assert sc["n"] == 3 and sc["acc"] == pytest.approx(2 / 3)
    assert sc["gain_bits"] == pytest.approx(1 - sc["bits"])


# ── policy ────────────────────────────────────────────────────

def test_bets_take_the_side_above_the_market_and_settle():
    p = [0.70, 0.30, 0.52]
    q = [0.50, 0.50, 0.50]
    b = pol.bets(p, q, [-110, -110, -110], [100, 120, -110], y=[1, 1, 0], rule="gap",
                 threshold=0.05)
    assert b["BET"].tolist() == [True, True, False]
    assert b["SIDE"].tolist()[:2] == [1, -1]
    assert b["PROFIT"].tolist()[0] == pytest.approx(100 / 110)     # home won
    assert b["PROFIT"].tolist()[1] == -1.0                          # bet away, home won
    assert b["PROFIT"].tolist()[2] == 0.0


def test_no_line_no_bet():
    b = pol.bets([0.9], [np.nan], [np.nan], [np.nan], y=[1], rule="kl", threshold=0.0)
    assert not b["BET"].any()


def test_tier():
    t = pol.tier(np.array([0.95, 0.60, 0.55, 0.97]), np.array([0.94, 0.30, 0.54, np.nan]), 0.05)
    assert t.tolist() == ["LOCK", "EDGE", "PASS", "LOCK"]


def test_tune_walk_forward_uses_only_prior_seasons():
    rows = []
    rng = np.random.default_rng(1)
    for yr in (2020, 2021, 2022):
        for _ in range(400):
            q = rng.uniform(0.3, 0.7)
            rows.append({"YEAR": yr, "P_X": q + 0.08, "P_MKT": q, "ML_HOME": 100,
                         "ML_AWAY": -120, "HOME_WIN": int(rng.random() < q + 0.08)})
    df = pd.DataFrame(rows)
    per, live = pol.tune_walk_forward(df, "P_X", "gap")
    assert per[2020] == pol.RULES["gap"][1]          # no history: the default
    assert set(per) == {2020, 2021, 2022}
    assert live in pol.RULES["gap"][0]


# ── compare ───────────────────────────────────────────────────

def test_attach_market_requires_venue_agreement():
    games = pd.DataFrame({"YEAR": [2026] * 3, "DATE": ["2025-11-15"] * 3,
                          "HOME": ["A", "C", "E"], "AWAY": ["B", "D", "F"],
                          "NEUTRAL": [False, True, False]})
    lines = pd.DataFrame({"YEAR": [2026] * 3, "DATE": ["2025-11-15"] * 3,
                          "HOME": ["A", "C", "F"], "AWAY": ["B", "D", "E"],
                          "NEUTRAL": [False, False, False], "P_MKT_HOME": [0.6, 0.2, 0.7],
                          "ML_HOME": [-150, 300, -200], "ML_AWAY": [130, -400, 170]})
    out = cmp.attach_market(games, lines)
    assert out["P_MKT"].tolist()[0] == 0.6
    assert np.isnan(out["P_MKT"].tolist()[1])          # venue disagrees
    assert np.isnan(out["P_MKT"].tolist()[2])          # home/away the other way round


def test_drop_suspect_live_lines():
    ratings = pd.DataFrame({"TEAM": ["Good", "Bad"], "barthag": [0.95, 0.10]})
    df = pd.DataFrame({"HOME": ["Good", "Good"], "AWAY": ["Bad", "Bad"],
                       "P_MKT": [0.97, 0.03], "ML_HOME": [-3000, 3000],
                       "ML_AWAY": [1500, -9000]})
    out = cmp.drop_suspect_live_lines(df, ratings)
    assert out["P_MKT"].notna().tolist() == [True, False]


def _toy():
    return pd.DataFrame({
        "YEAR": [2026] * 4, "DATE": ["2026-01-01"] * 4, "HOME": list("ABCD"),
        "AWAY": list("EFGH"), "HOME_WIN": [1, 0, 1, np.nan],
        "P_BOB": [0.8, 0.6, 0.55, 0.5], "P_BOB_B": [np.nan] * 4,
        "P_BOB_I": [0.9, 0.3, 0.4, 0.5], "P_MKT": [0.7, 0.5, np.nan, 0.5],
        "ML_HOME": [-230, -110, np.nan, -110], "ML_AWAY": [190, -110, np.nan, -110]})


def test_present_and_common_skip_missing_systems():
    df = _toy()
    assert cmp.present(df) == ["BOB", "BOB-I"]
    assert len(cmp.common(df, ["BOB", "BOB-I"])) == 3     # unsettled game dropped


def test_scoreboard_and_h2h():
    df = _toy()
    sb = cmp.scoreboard(df, ["BOB", "BOB-I"]).set_index("system")
    assert sb.at["BOB-I", "acc"] == pytest.approx(2 / 3)
    assert sb.at["BOB", "acc"] == pytest.approx(2 / 3)
    assert sb.at["Market (reference)", "market_games"] == 2
    h = cmp.head_to_head(df, "BOB", "BOB-I")
    assert h["disagree"] == 2 and h["BOB-I right"] == 1 and h["BOB right"] == 1


def test_betting_and_locks_run():
    df = _toy()
    summ, seas, curve = cmp.betting(df, ["BOB", "BOB-I"], {"BOB": 0.05, "BOB-I": 0.01})
    assert set(summ["system"]) == {"BOB", "BOB-I"}
    lk = cmp.locks(df, ["BOB", "BOB-I"]).set_index("system")
    assert lk.at["BOB-I", "locks"] == 1 and lk.at["BOB-I", "held"] == 1


# ── model + shadow ────────────────────────────────────────────

FEATS = ["adjoe", "adjde", "barthag"]


def _pit(n_per=600, seasons=(2015, 2016, 2017, 2018)):
    rng = np.random.default_rng(2)
    rows = []
    for yr in seasons:
        for i in range(n_per):
            d = rng.normal(size=3) * [8, 8, 0.2]
            hc = int(rng.random() < 0.85)
            z = 0.12 * d[0] - 0.12 * d[1] + 0.4 * hc
            rows.append({"YEAR": yr, "DATE": f"{yr - 1}-12-{i % 28 + 1:02d}",
                         "HOME": f"T{i}", "AWAY": f"U{i}", "GAME_TYPE": "nonconf",
                         "NEUTRAL": not hc, "adjoe_DIFF": d[0], "adjde_DIFF": d[1],
                         "barthag_DIFF": d[2], "HOME_COURT": hc,
                         gm.TARGET: int(rng.random() < 1 / (1 + np.exp(-z)))})
    return pd.DataFrame(rows)


def test_model_fit_and_walk_forward():
    ds = _pit()
    model, use, ranking, k_tab = mi.fit(ds, FEATS)
    assert 1 <= len(use) <= 4 and set(use) <= set(gm.feature_columns(FEATS))
    assert len(ranking) == 4
    pred, ranks = mi.walk_forward(ds, FEATS)
    assert set(pred["YEAR"]) == {2018}                 # 3 training seasons first
    assert pred["P_BOB_I"].between(0, 1).all()
    sc = info.scorecard(pred["P_BOB_I"], pred[gm.TARGET])
    assert sc["bits"] < 1.0                             # better than a coin flip


def test_shadow_rows_freeze_tiers():
    ds = _pit()
    model, use, _, _ = mi.fit(ds, FEATS)
    art = {"model": model, "meta": {"features": FEATS, "columns": use, "k": len(use)}}
    ratings = pd.DataFrame({"TEAM": ["Good", "Bad", "Mid"],
                            "adjoe": [125, 95, 110], "adjde": [90, 115, 102],
                            "barthag": [0.95, 0.15, 0.6]})
    todays = pd.DataFrame({
        "game_id": ["g1", "g2", "g3"], "date": ["2026-12-21"] * 3,
        "home": ["Good", "Mid", "Nobody"], "away": ["Bad", "Good", "Bad"],
        "neutral": [False, True, False], "ml_home": [-5000, 150, -110],
        "ml_away": [2000, -170, -110]})
    out = sh.shadow_rows(todays, ratings, art, 0.02,
                         datetime(2026, 12, 21, 12, tzinfo=timezone.utc), "2026-12-21")
    assert list(out.columns) == sh.SHADOW_COLUMNS
    assert out["game_id"].tolist() == ["g1", "g2"]     # unrated team skipped
    g1 = out.iloc[0]
    assert g1["bob_i_pick"] == "Good" and g1["entropy_bits"] < info.LOCK_BITS
    assert set(out["tier"]) <= {"EDGE", "LOCK", "PASS"}
    assert ((out["tier"] == "EDGE") == (out["bet_team"] != "")).all()


def test_build_backtest_ignores_duplicate_keys(tmp_path):
    """A repeated game key in one system's file must not shift other rows."""
    d = tmp_path
    (d / "bob_b").mkdir()
    (d / "bob_i").mkdir()
    key = {"YEAR": [2026] * 3, "DATE": ["2026-01-01", "2026-01-02", "2026-01-03"],
           "HOME": ["A", "B", "C"], "AWAY": ["X", "Y", "Z"]}
    pd.DataFrame({**key, "GAME_TYPE": "conf", "NEUTRAL": False, "HOME_WIN": [1, 0, 1],
                  "P_HOME": [0.7, 0.4, 0.6]}).to_csv(d / "game_backtest_pit_games.csv", index=False)
    b = pd.DataFrame({**key, "P_BOB_B": [0.71, 0.41, 0.61]})
    pd.concat([b.iloc[[0]], b]).to_csv(d / "bob_b" / "backtest_games.csv", index=False)
    out = cmp.build_backtest(str(d))
    assert len(out) == 3
    assert out["P_BOB_B"].tolist() == [0.71, 0.41, 0.61]


def test_line_value_clv_and_ats():
    from bob_i import line_value as lv
    curve = {"a": 0.0, "b": 0.16}
    assert abs(lv.spread_prob([0.0], curve)[0] - 0.5) < 1e-9
    assert lv.spread_prob([-5.0], curve)[0] > 0.5          # home favored
    df = pd.DataFrame({
        "YEAR": 2027, "DATE": "2026-12-01", "HOME": ["A", "B", "C"], "AWAY": ["X", "Y", "Z"],
        "P_BOB": [0.80, 0.30, 0.52], "HOME_WIN": [1.0, 0.0, 1.0],
        "SPREAD_OPEN": [-2.0, 1.0, 0.0], "SPREAD_FREEZE": [-3.0, 1.0, 0.0],
        "SPREAD_CLOSE": [-6.0, 4.0, 0.0], "MARGIN": [10, -5, 3]})
    t = lv.line_value(df, ["BOB"], curve, "open", thresholds=(0.05,)).iloc[0]
    assert t["games"] == 2 and t["right_way"] == 1.0 and t["clv_pts"] > 0
    # A: home -2 open, won by 10 -> covers. B: system likes away (+1 home), home lost by 5 -> away covers
    assert (t["ats_w"], t["ats_l"]) == (2, 0)
    w = lv.watch_list(df.assign(HOME_WIN=np.nan), ["BOB"], curve)
    assert set(w["HOME"]) == {"A", "B"}

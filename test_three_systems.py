# test_three_systems.py — BOB, BOB-B and BOB-I side by side: the live-season
# numbers, the home page, the slate picks for Me vs The BOBs, and BOB-I +
# missing players (bob_i/avail.py).
#
#   python -m pytest test_three_systems.py -q

from datetime import date, datetime, timezone
from unittest import mock

import numpy as np
import pandas as pd
import pytest

import bob_daily as bd
import season_stats as ss
import slate_bobs as sb
import slate_contest as sc
import team_stats as ts
from bob_i import avail as ia
from bob_pages import me_vs_bob
from test_season import synthetic_season

UTC = timezone.utc
TODAY = date(2026, 11, 23)


class FakeDT(datetime):
    @classmethod
    def now(cls, tz=None):
        return datetime(2026, 11, 23, 15, 0, tzinfo=UTC).astimezone(tz)


def _write_season(folder, since="2026-11-16"):
    """A synthetic season on disk; BOB-B and BOB-I join on `since`."""
    df = synthetic_season(today=TODAY)
    bd.save_predictions(df, 2027, path=str(folder / "predictions_2027.csv"))
    late = df[df["date"] >= since]
    for x, shift in (("b", 0.03), ("i", -0.03)):
        p = (late["p_home"].astype(float) + shift).clip(0.01, 0.99).round(4)
        out = pd.DataFrame({"game_id": late["game_id"], f"p_home_{x}": p,
                            f"bob_{x}_pick": np.where(p >= 0.5, late["home"], late["away"])})
        if x == "i":
            out = out.assign(tier="PASS", bet_team=None, bet_price=np.nan)
        out.to_csv(folder / f"predictions_{x}_2027.csv", index=False)
    return df


@pytest.fixture
def season(tmp_path):
    df = _write_season(tmp_path)
    with mock.patch.object(bd, "SEASON_DIR", str(tmp_path)):
        yield tmp_path, df


# ── Season stats ────────────────────────────────────────────────────────────

def test_load_joins_all_three_and_common_games_are_shared(season):
    df = ss.load(2027)
    assert len(df) == len(season[1])                       # the join adds no rows
    common = ss.common_games(df)
    assert 0 < len(common) < len(df) and common["date"].min() == "2026-11-16"
    t = ss.side_by_side(common).set_index("system")
    assert t["n"].nunique() == 1                           # identical games
    full = ss.side_by_side(df).set_index("system")
    assert full.at["BOB", "n"] == 400 > full.at["BOB-B", "n"] == full.at["BOB-I", "n"]


def test_missing_shadow_files_leave_empty_columns(tmp_path):
    with mock.patch.object(bd, "SEASON_DIR", str(tmp_path)):
        df = ss.attach_systems(synthetic_season(days=3, today=date(2026, 11, 5)), 2027)
    assert df["p_home_b"].isna().all() and ss.common_games(df).empty
    assert ss.side_by_side(df).set_index("system").at["BOB-I", "n"] == 0


def test_numbers_by_hand():
    df = pd.DataFrame({
        "status": "final", "home": ["A", "C"], "away": ["B", "D"], "winner": ["A", "D"],
        "p_home": [0.8, 0.6], "bob_pick": ["A", "C"],
        "p_home_b": [0.7, 0.4], "bob_b_pick": ["A", "D"],
        "p_home_i": [0.4, np.nan], "bob_i_pick": ["B", None], "market_pick": ["A", "C"]})
    t = ss.side_by_side(df).set_index("system")
    assert t["wins"].to_dict() == {"BOB": 1, "BOB-B": 2, "BOB-I": 0}
    assert t["n"].to_dict() == {"BOB": 2, "BOB-B": 2, "BOB-I": 1}
    assert t.at["BOB-B", "brier"] == pytest.approx((0.3 ** 2 + 0.4 ** 2) / 2)
    h = ss.head_to_head(df, system="BOB-B")
    assert (h["disagree"], h["bob_right"], h["other_right"]) == (1, 1, 0)


# ── Conferences follow the live record ──────────────────────────────────────

def test_conference_table_updates_when_a_game_settles():
    ratings = pd.DataFrame({"YEAR": 2027, "TEAM": ["A", "B", "C"],
                            "CONF": ["ACC", "ACC", "SEC"]})
    df = pd.DataFrame({
        "season": 2027, "date": "2026-12-22", "home": ["A", "A"], "away": ["B", "C"],
        "p_home": [0.7, 0.6], "bob_pick": ["A", "A"], "bob_b_pick": ["A", "C"],
        "bob_i_pick": ["B", None], "market_pick": None,
        "status": ["final", "pending"], "winner": ["A", None]})

    def table():
        return ts.conference_table(ts.add_conferences(ts.from_live(df), ratings)) \
            .set_index("conference")

    before = table()
    assert before.at["ACC", "all_n"] == 1 and "SEC" not in before.index
    df.loc[1, ["status", "winner"]] = ["final", "C"]       # the next morning's settle
    after = table()
    assert after.at["ACC", "all_n"] == 2 and after.at["SEC", "all_n"] == 1
    assert after.at["ACC", "all_BOB"] == 0.5 and after.at["ACC", "all_BOB-B"] == 1.0
    assert after.at["ACC", "all_BOB-I"] == 0.0             # its one graded game
    assert np.isnan(after.at["SEC", "all_BOB-I"])          # it never picked A–C


def test_ratings_reload_when_the_file_changes(tmp_path):
    """The daily commit replaces ratings.csv under a running app."""
    import os

    import game_model as gm
    from bob_pages import shared
    f = tmp_path / "ratings.csv"
    f.write_text("YEAR,TEAM\n2027,Old\n")
    with mock.patch.object(gm, "RATINGS_FILE", str(f)), \
            mock.patch.object(gm, "load_ratings", lambda: pd.read_csv(f)):
        assert shared.load_ratings()["TEAM"].tolist() == ["Old"]
        f.write_text("YEAR,TEAM\n2027,New\n")
        os.utime(f, (2e9, 2e9))
        assert shared.load_ratings()["TEAM"].tolist() == ["New"]


# ── Home page ───────────────────────────────────────────────────────────────

def _page():
    from bob_pages import season
    season.render()


def test_home_page_scope_and_blind_games(season):
    from streamlit.testing.v1 import AppTest
    folder, df = season
    today = df[df["date"] == TODAY.isoformat()]
    secret = today.iloc[0]
    slate = pd.DataFrame([{"game_id": secret["game_id"], "date": secret["date"],
                           "tip_et": "11:59 PM"}])
    with mock.patch("bob_pages.season.datetime", FakeDT), \
            mock.patch.object(sc, "now_utc", lambda: FakeDT.now(UTC)), \
            mock.patch.object(sc, "load_slates", lambda *a, **k: slate):
        app = AppTest.from_function(_page).run(timeout=120)
        assert not app.exception, app.exception
        shared = [m.value for m in app.metric if m.label == "Record"]
        tbl = next(d.value for d in app.dataframe if "Split?" in d.value.columns)
        row = tbl[tbl["Game"].str.contains(secret["home"], regex=False)].iloc[0]
        assert {row[s] for s in ss.SYSTEMS} == {"🔒 Pick it first"}
        assert not row["Split?"] and not row["BOB-I call"]
        assert (tbl["BOB"] == "🔒 Pick it first").sum() == 1

        app.segmented_control(key="season_scope").set_value("Every game BOB picked").run()
        assert not app.exception, app.exception
        every = [m.value for m in app.metric if m.label == "Record"]
        assert every[0] != shared[0] and every[1:] == shared[1:]


# ── Slate picks ─────────────────────────────────────────────────────────────

def _slate():
    return pd.DataFrame([
        {"slate_id": "2027_x", "season": 2027, "game_id": g, "date": d, "tip_et": "07:00 PM",
         "home": h, "away": a, "neutral": False, "model_pick": h, "model_prob_pick": 0.6}
        for g, d, h, a in (("g1", "2026-12-28", "A", "B"), ("g2", "2026-12-29", "C", "D"),
                           ("g3", "2026-12-30", "E", "F"))])


NOW = datetime(2026, 12, 29, 12, 0, tzinfo=UTC)            # g1 has tipped
EMPTY = pd.DataFrame(columns=sc.BOBS_COLUMNS)


def test_freeze_skips_tipped_games_and_never_rewrites():
    s, n = sb.freeze(_slate(), EMPTY, {"b": {"g1": .9, "g2": .3}, "i": {"g2": .7}}, NOW)
    assert n == 2 and s["game_id"].tolist() == ["g2"]      # g1 tipped, g3 no forecast
    r = s.iloc[0]
    assert (r["bob_b_pick"], r["bob_b_prob"], r["bob_i_pick"]) == ("D", 0.7, "C")
    again, n = sb.freeze(_slate(), s, {"b": {"g2": .99, "g3": .8}, "i": {"g2": .01}}, NOW)
    r = again.set_index("game_id").loc["g2"]
    assert n == 1 and r["bob_b_pick"] == "D" and r["bob_i_pick"] == "C"


def test_load_bobs_prefers_the_slate_freeze_then_the_daily_one(tmp_path):
    (tmp_path / "bobs").mkdir()
    s, _ = sb.freeze(_slate(), EMPTY, {"b": {"g2": .3}, "i": {}}, NOW)
    s.to_csv(tmp_path / "bobs" / "2027_x.csv", index=False)
    pd.DataFrame({"game_id": ["g2", "g3"], "p_home_b": [.9, .2], "bob_b_pick": ["C", "F"],
                  "frozen_utc": "2026-12-29T13:00:00+00:00"}) \
        .to_csv(tmp_path / "predictions_b_2027.csv", index=False)
    b = sc.load_bobs(_slate(), str(tmp_path), str(tmp_path)).set_index("game_id")
    assert b.at["g2", "bob_b_pick"] == "D"                 # slate freeze wins
    assert b.at["g3", "bob_b_pick"] == "F" and b.at["g3", "bob_b_prob"] == .8
    assert pd.isna(b.at["g1", "bob_b_pick"]) and pd.isna(b.at["g3", "bob_i_pick"])


def test_board_scores_each_system_on_its_own_games():
    picks = pd.DataFrame({"game_id": ["g1", "g2", "g3"], "pick_id": [1, 2, 3],
                          "user_pick": ["A", "D", "E"], "picked_utc": "2026-12-27T12:00:00+00:00",
                          "status": "pending", "actual_winner": ""})
    results = pd.DataFrame({"game_id": ["g1", "g2", "g3"], "result_status": "final",
                            "result_winner": ["A", "D", "F"]})
    bobs = pd.DataFrame({
        "game_id": ["g1", "g2", "g3"], "bob_b_pick": ["B", "D", "F"], "bob_b_prob": .6,
        # g1's pick was stamped after tip-off: it must not count
        "bob_b_utc": ["2026-12-29T02:00:00+00:00"] + ["2026-12-27T12:00:00+00:00"] * 2,
        "bob_i_pick": None, "bob_i_prob": None, "bob_i_utc": None})
    board = sc.game_board(_slate(), picks, datetime(2027, 1, 5, tzinfo=UTC),
                          results=results, bobs=bobs)
    s = sc.scoreboard(board)
    assert s["n"] == 3 and s["user_w"] == 2 and s["model_w"] == 1
    b = s["systems"]["BOB-B"]
    assert (b["n"], b["w"], b["user_w"], b["disagree"], b["dis_system"]) == (2, 2, 1, 1, 1)
    assert s["systems"]["BOB-I"]["n"] == 0
    assert s["systems"]["BOB"]["w"] == s["model_w"]


def test_hidden_game_ids_only_untipped():
    with mock.patch.object(sc, "load_slates", _slate):
        assert sc.hidden_game_ids(NOW) == {"g2", "g3"}


# ── Owner sign-in ───────────────────────────────────────────────────────────

def test_wrong_passwords_are_throttled():
    fails = []
    for i in range(me_vs_bob.MAX_FAILS):
        assert me_vs_bob.wait_seconds(fails, 1000 + i) == 0
        fails.append(1000 + i)
    assert me_vs_bob.wait_seconds(fails, 1010) > 0
    assert me_vs_bob.wait_seconds(fails, 1010 + me_vs_bob.FAIL_WINDOW) == 0


def test_team_names_survive_the_card_title():
    assert me_vs_bob.x_md("St. John's") == "St. John's"      # not "St. John&#x27;s"
    assert me_vs_bob.x_md("Texas A&M") == "Texas A&amp;M"
    assert "<" not in me_vs_bob.x_md("<b>*x*</b>") and "\\*x" in me_vs_bob.x_md("*x*")


# ── BOB-I + missing players ─────────────────────────────────────────────────

def _avail_games(effect, n=4000, seed=1):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"YEAR": np.repeat([2018, 2019, 2020, 2021], n // 4),
                      "DATE": [f"d{i // 20}" for i in range(n)]})
    x = rng.normal(0, 1, n)
    d["P_BOB_I"] = 1 / (1 + np.exp(-x))
    for c in ia.mb.AVAIL_COLS:
        d[c] = rng.normal(0, 0.15, n)
    p = 1 / (1 + np.exp(-(x - effect * d["MISS_PROD_DIFF"])))
    d["HOME_WIN"] = (rng.random(n) < p).astype(int)
    d["P_BOB_B"], d[ia.BASE] = d["P_BOB_I"], ia.logit(d["P_BOB_I"])
    return d


def test_avail_finds_a_real_effect_and_not_a_fake_one():
    real = ia.walk_forward(_avail_games(effect=6))
    assert real["YEAR"].min() == 2018 + ia.MIN_TRAIN_SEASONS
    assert ia.gain_ci(real, "P_BOB_IB", "P_CONTROL", 200)["lo"] > 0
    none = ia.walk_forward(_avail_games(effect=0))
    assert ia.gain_ci(none, "P_BOB_IB", "P_CONTROL", 200)["lo"] <= 0


def test_avail_never_trains_on_the_season_it_scores():
    d = _avail_games(effect=3)
    a = ia.walk_forward(d)
    d.loc[d["YEAR"] == 2021, "HOME_WIN"] = 1 - d.loc[d["YEAR"] == 2021, "HOME_WIN"]
    b = ia.walk_forward(d)
    pd.testing.assert_series_equal(a["P_BOB_IB"], b["P_BOB_IB"])

# test_team_stats.py — team and conference records (team_stats.py) and the
# Team lookup / By conference sections of the This Season page.
#
#   python -m pytest test_team_stats.py -q

from datetime import date, datetime, timezone
from unittest import mock

import numpy as np
import pandas as pd

import bob_daily as bd
import team_stats as ts
from test_season import synthetic_season

UTC = timezone.utc

RATINGS = pd.DataFrame([
    # 2025 and 2026: A and B in ACC, C in SEC. A moves to SEC in 2027.
    *[{"YEAR": y, "TEAM": t, "CONF": c}
      for y in (2025, 2026) for t, c in (("A", "ACC"), ("B", "ACC"), ("C", "SEC"))],
    {"YEAR": 2027, "TEAM": "A", "CONF": "SEC"},
    {"YEAR": 2027, "TEAM": "B", "CONF": "ACC"},
    {"YEAR": 2027, "TEAM": "C", "CONF": "SEC"},
])


def _hist(rows):
    return ts.from_history(pd.DataFrame(rows, columns=[
        "YEAR", "DATE", "HOME", "AWAY", "GAME_TYPE", "NEUTRAL", "P_HOME", "HOME_WIN"]))


def _live(rows):
    """rows: (home, away, p_home, winner, market_pick)"""
    return ts.from_live(pd.DataFrame([{
        "season": 2027, "date": "2026-12-01", "home": h, "away": a, "p_home": p,
        "bob_pick": h if p >= 0.5 else a, "winner": w, "market_pick": m,
        "status": "final"} for h, a, p, w, m in rows]))


HIST = _hist([
    (2025, "2025-01-05", "A", "B", "conf", False, 0.70, 1),   # BOB A, A won  ✔
    (2025, "2025-01-09", "C", "A", "nonconf", False, 0.40, 1),  # BOB A, C won  ✘
    (2026, "2026-01-05", "B", "A", "conf", False, 0.55, 0),   # BOB B, A won  ✘
    (2026, "2026-01-07", "B", "C", "nonconf", False, 0.80, 1),  # BOB B, B won ✔
])
LIVE = _live([("A", "C", 0.6, "A", "A"),     # ✔ market ✔
              ("B", "A", 0.3, "B", "B")])    # BOB A ✘, market ✔


def test_from_history_picks_and_winners():
    assert HIST["bob_pick"].tolist() == ["A", "A", "B", "B"]
    assert HIST["winner"].tolist() == ["A", "C", "A", "B"]
    assert (HIST["market_pick"] == "").all()


def test_from_live_keeps_only_finals():
    df = pd.DataFrame([{"season": 2027, "date": "d", "home": "A", "away": "B",
                        "p_home": 0.6, "bob_pick": "A", "winner": w,
                        "market_pick": None, "status": s}
                       for s, w in (("final", "A"), ("pending", None))])
    out = ts.from_live(df)
    assert len(out) == 1 and out["market_pick"].iloc[0] == ""


def test_prior_seasons():
    assert ts.prior_seasons(2027, 3) == [2024, 2025, 2026]


def test_team_record_windows_and_availability():
    # History covers 2025–26 only: the 3/5/10-season windows are unavailable.
    rec = ts.team_record(LIVE, HIST, "A", 2027).set_index("period")
    this = rec.loc["This season"]
    assert this["available"] and this["n"] == 2 and this["right"] == 1
    assert this["picked_w"] == 2 and this["actual_w"] == 1      # picked A twice, A won once
    assert this["market_accuracy"] == 1.0
    assert not rec.iloc[1:]["available"].any()

    # With 2024 added, the 3-season window works; 5 and 10 still don't.
    h = pd.concat([HIST, _hist([(2024, "2024-01-01", "A", "C", "conf", False, 0.9, 1)])])
    rec = ts.team_record(LIVE, h, "A", 2027)
    assert rec["available"].tolist() == [True, True, False, False]
    three = rec.iloc[1]
    assert three["n"] == 4 and three["right"] == 2               # 2024 ✔, 2025 ✔✘, 2026 ✘
    assert np.isnan(three["market_accuracy"])


def test_team_with_no_games():
    rec = ts.team_record(LIVE, HIST, "Z", 2027)
    assert rec.iloc[0]["n"] == 0 and np.isnan(rec.iloc[0]["accuracy"])


def test_conference_table_all_vs_conf_games_and_realignment():
    t = ts.conference_table(ts.add_conferences(HIST, RATINGS)).set_index("conference")
    # ACC: all four games involve A or B; only the two A-vs-B games are conf games.
    assert t.loc["ACC", "all_n"] == 4 and t.loc["ACC", "all_right"] == 2
    assert t.loc["ACC", "conf_n"] == 2 and t.loc["ACC", "conf_right"] == 1
    assert t.loc["SEC", "all_n"] == 2 and t.loc["SEC", "conf_n"] == 0
    # 2027: A is in the SEC, so A-vs-C is an SEC conference game.
    t = ts.conference_table(ts.add_conferences(LIVE, RATINGS)).set_index("conference")
    assert t.loc["SEC", "conf_n"] == 1 and t.loc["SEC", "conf_right"] == 1
    assert t.loc["ACC", "all_n"] == 1 and t.loc["ACC", "conf_n"] == 0
    assert t.loc["SEC", "all_market_acc"] == 1.0


def test_unknown_team_gets_no_conference():
    g = ts.add_conferences(_live([("A", "Nowhere", 0.6, "A", "")]), RATINGS)
    assert g["away_conf"].iloc[0] == ""
    assert set(ts.conference_table(g)["conference"]) == {"SEC"}


def test_load_history_missing_file():
    assert ts.load_history("/nonexistent.csv").empty


# ── Page ────────────────────────────────────────────────────────────────────

def _page():
    from bob_pages import season
    season.render()


def _fake_history(path, teams):
    """A point-in-time backtest file for 2017–2026 (so every window is on)."""
    rng = np.random.default_rng(3)
    rows = []
    for y in range(2017, 2027):
        for i in range(40):
            h, a = rng.choice(teams, 2, replace=False)
            p = float(rng.random())
            rows.append((y, f"{y}-01-{i % 28 + 1:02d}", h, a, "conf", False,
                         round(p, 4), int(rng.random() < p)))
    pd.DataFrame(rows, columns=["YEAR", "DATE", "HOME", "AWAY", "GAME_TYPE",
                                "NEUTRAL", "P_HOME", "HOME_WIN"]).to_csv(path, index=False)


def test_page_team_search_and_conference_table(tmp_path):
    from streamlit.testing.v1 import AppTest
    import game_model as gm

    df = synthetic_season(today=date(2026, 11, 23))
    bd.save_predictions(df, 2027, path=str(tmp_path / "predictions_2027.csv"))
    team = df["home"].iloc[0]
    hist = tmp_path / "hist.csv"
    teams = sorted(gm.load_ratings().query("YEAR == 2026")["TEAM"])
    _fake_history(hist, teams[:40] + [team])

    class FakeDT(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 11, 23, 15, 0, tzinfo=UTC).astimezone(tz)

    with mock.patch.object(bd, "SEASON_DIR", str(tmp_path)), \
            mock.patch.object(ts, "HISTORY_FILE", str(hist)), \
            mock.patch("bob_pages.season.datetime", FakeDT), \
            mock.patch("slate_contest.load_slates", lambda *a, **k: pd.DataFrame()):
        app = AppTest.from_function(_page)
        app.run(timeout=120)
        assert not app.exception, app.exception
        subs = [s.value for s in app.subheader]
        assert "Team lookup" in subs and "By conference" in subs

        # Every period is available, and the conference table lists conferences.
        radio = app.radio(key="conf_period")
        assert len(radio.options) == 4
        n_tables = len(app.dataframe)

        app.selectbox(key="team_lookup_choice").select(team)
        app.button(key="team_lookup_search").click()
        app.run(timeout=120)
        assert not app.exception, app.exception
        assert any(team in m.value for m in app.markdown)
        assert len(app.dataframe) == n_tables + 1
        tbl = next(d.value for d in app.dataframe if "Period" in d.value.columns)
        assert tbl["Period"].tolist()[0] == "This season"
        assert len(tbl) == 4 and "Not available" not in tbl["BOB record"].tolist()

        radio.set_value(radio.options[-1]).run(timeout=120)
        assert not app.exception, app.exception

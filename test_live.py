# test_live.py — Live Games: scores, clocks and tallies, blind picks, and when the
# page asks CBBD for anything.
from datetime import timedelta
from unittest import mock

import pandas as pd
import pytest

import live
import season_stats as ss
import slate_contest as sc
from test_slate_contest import at

NOW = at("2026-12-23T20:00:00-05:00")


def _games():
    rows = [("cbbd:1", "Duke", "Kansas", "07:00 PM", "2026-12-24T00:00+00:00"),
            ("cbbd:2", "Iowa", "Texas", "07:00 PM", "2026-12-24T00:00+00:00"),
            ("cbbd:3", "UCLA", "Utah", "10:00 PM", "2026-12-24T03:00+00:00"),
            ("cbbd:4", "Navy", "Army", "02:00 PM", "2026-12-23T19:00+00:00")]
    g = pd.DataFrame(rows, columns=["game_id", "home", "away", "tip_et", "start_utc"])
    g["date"], g["neutral"] = "2026-12-23", False
    for p, pick in ss.SYSTEMS.values():
        g[p], g[pick] = .7, g["home"]
    g.loc[0, "bob_b_pick"] = None                          # BOB-B sat this one out
    return g


def _score(i, status, h=0, a=0, period=None, left=None):
    return {"id": i, "status": status, "period": period, "clock": left,
            "homeTeam": {"points": h}, "awayTeam": {"points": a}}


SCORES = [_score(1, "in_progress", 40, 35, 2, "11:05"), _score(2, "in_progress", 0, 0, 1, "19:50"),
          _score(3, "scheduled"), _score(4, "final", 60, 71), _score(99, "final", 1, 2)]


@pytest.mark.parametrize("period,left,text", [
    (1, "12:04", "1st 12:04"), (2, "0:31", "2nd 0:31"), (1, "0:00", "Halftime"), (1, "00:00", "Halftime"),
    (2, "0:00", "End of 2nd"), (3, "2:10", "OT 2:10"), (4, "0:05", "2OT 0:05"), (None, None, "Live"),
    (2, None, "2nd"), (1, "10:00", "1st 10:00")])
def test_clock(period, left, text):
    assert live.clock(period, left) == text


def test_board_and_tally():
    b = live.board(_games(), SCORES).set_index("game_id", drop=False)
    assert b.state.tolist() == ["live", "live", "soon", "final"]
    assert b.leader.tolist() == ["Duke", None, None, "Army"]
    assert str(b.home_now["cbbd:1"]) == "40" and b.home_now["cbbd:3"] is None     # no 40.0, no nan
    t = {s: live.tally(c, b) for s, c in live.bob_calls(b, set()).items()}
    assert t["BOB"] == {"right": 0, "wrong": 1, "ahead": 1, "behind": 0, "tied": 1}
    assert t["BOB-B"]["ahead"] == 0
    assert "cbbd:1" not in live.bob_calls(b, {"cbbd:1"})["BOB"]


def test_board_survives_a_bad_feed():
    odd = [{"id": 1, "status": "in_progress"}, {"id": 2, "status": "???", "homeTeam": None}, {},
           _score(4, "postponed")]
    assert live.board(_games(), odd).state.tolist() == ["soon", "soon", "soon", "off"]
    assert live.board(_games(), None).state.eq("soon").all()


def test_the_night_and_when_to_ask():
    assert str(live.night(at("2026-12-24T01:30:00-05:00"))) == "2026-12-23"     # late games
    assert str(live.night(at("2026-12-24T09:00:00-05:00"))) == "2026-12-24"
    late = _games().iloc[[2]]                                                     # tips at 10 p.m.
    assert not live.has_started(late, NOW) and not live.on_now(late, NOW)
    assert live.on_now(late, NOW + timedelta(hours=2))
    assert not live.on_now(late, NOW + timedelta(hours=7))
    tba = late.assign(tip_et="")
    assert live.has_started(tba, NOW) and live.on_now(tba, NOW)


# ── The page ────────────────────────────────────────────────────

def _page():
    from bob_pages import live_page
    live_page.render()


@pytest.fixture
def page(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    import cbbd
    import contest as ct
    from bob_pages import live_page, me_vs_bob
    for v in ("DATABASE_URL", "SUPABASE_DB_URL", "OWNER_PASSWORD"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setattr(ct, "DATA_DIR", str(tmp_path))
    monkeypatch.setattr(ct, "PICKS_FILE", str(tmp_path / "picks.csv"))
    monkeypatch.setattr(ss, "load", lambda season: _games())
    monkeypatch.setattr(sc, "now_utc", lambda: NOW)
    monkeypatch.setattr(sc, "hidden_game_ids", lambda now=None: {"cbbd:3"})
    monkeypatch.setattr(sc, "load_slates", lambda: pd.DataFrame(
        {"game_id": ["cbbd:1", "cbbd:3"], "date": "2026-12-23", "tip_et": ["07:00 PM", "10:00 PM"]}))
    monkeypatch.setattr(me_vs_bob, "_viewer", lambda members: None)
    monkeypatch.setattr(live_page, "_key", lambda: "k")
    calls = []

    def run(answer=SCORES, left=25000):
        for f in (live_page._fetch, live_page._calls_left, live_page._all_picks, live_page._last):
            f.clear()

        def api(path, params, key, **kw):
            calls.append(path)
            if path == "/info":
                return {"remainingCalls": left}
            if isinstance(answer, Exception):
                raise answer
            return answer
        with mock.patch.object(cbbd, "api_get", api):
            app = AppTest.from_function(_page).run(timeout=60)
            assert not app.exception, app.exception
            app.run()
        text = " ".join(e.value for k in (app.markdown, app.caption, app.warning, app.info) for e in k)
        tables = " ".join(d.value.to_string() for d in app.dataframe)
        return text, tables, calls
    return run


def test_page_shows_scores_once_a_minute(page):
    text, tables, calls = page()
    assert "**2** live" in text and "**1** final" in text and "Duke" in text and "40" in text
    assert "🟡 Iowa 70%" in tables and "❌ Navy 70%" in tables
    assert calls.count("/scoreboard") == 1                 # two page runs, one request


def test_page_never_spoils_the_contest(page):
    text, _, _ = page()
    assert "hidden until tip-off" in text and "BOB: UCLA" not in text and "BOB: Duke" in text


def test_family_picks_need_a_sign_in(page, monkeypatch):
    import contest as ct
    import league as lg
    from bob_pages import me_vs_bob
    ct.invite("ann@example.com", "Ann")
    ct.invite("ben@example.com", "Ben")
    monkeypatch.setattr(ct, "_now", lambda: "2026-12-23T12:00:00+00:00")
    for g, t in (("cbbd:1", "Kansas"), ("cbbd:3", "Utah")):
        ct.add_pick(2027, "x", "y", "N", t, "Duke", .7, slate_game_id=g, player="m1")
    assert "Ann" not in page()[0]
    monkeypatch.setattr(me_vs_bob, "_viewer", lambda members: lg.Player("m2", "Ben"))
    text = page()[0]
    assert "🔴 Ann: Kansas" in text
    assert "Ann: Utah" not in text and "1 locked" in text


def test_page_copes_without_scores(page, monkeypatch):
    from bob_pages import live_page
    text, tables, _ = page(OSError("down: key=k"))
    assert "Can't reach the live scores" in text and "key=" not in text and "Iowa" in tables
    text, _, calls = page(left=100)
    assert "paused" in text and calls.count("/scoreboard") == 1      # only the failed one above
    monkeypatch.setattr(live_page, "_key", lambda: None)
    assert "aren't set up yet" in page()[0]


def test_nothing_is_asked_before_the_first_tip(page, monkeypatch):
    monkeypatch.setattr(sc, "now_utc", lambda: at("2026-12-23T09:00:00-05:00"))
    assert page()[2] == []

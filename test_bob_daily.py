# test_bob_daily.py — offline checks for the CBBD client + BOB's daily pipeline.
# No network: CBBD responses are synthetic, ratings are the committed 2027 rows,
# the model is the committed game_model.joblib.
#
#   python -m pytest test_bob_daily.py -q

from datetime import date, datetime, timezone

import pandas as pd
import pytest

import bob_daily as bd
import cbbd
import game_model as gm

UTC = timezone.utc
ART = gm.load_model()
MODEL, FEATURES = ART["model"], ART["meta"]["features"]
RATINGS = gm.load_ratings().query("YEAR == 2027").reset_index(drop=True)
MATCHER = cbbd.TeamMatcher(RATINGS["TEAM"])


def raw_game(gid, start, home, away, status="scheduled", hp=None, ap=None,
             neutral=False, conf=False, tournament=None):
    return {"id": gid, "season": 2027, "seasonType": "regular", "startDate": start,
            "startTimeTbd": False, "neutralSite": neutral, "conferenceGame": conf,
            "tournament": tournament, "status": status, "homeTeam": home,
            "awayTeam": away, "homePoints": hp, "awayPoints": ap}


DAY = [
    raw_game(1, "2026-12-05T17:00:00.000Z", "Kansas", "Duke"),             # noon ET
    raw_game(2, "2026-12-06T00:30:00.000Z", "UConn", "Ole Miss"),          # 7:30 PM ET Dec 5
    raw_game(3, "2026-12-05T19:00:00.000Z", "Michigan State", "Hartford"),  # non-D1
    raw_game(4, "2026-12-05T21:00:00.000Z", "Gonzaga", "Saint Mary's", neutral=True),
]
LINES = [{"gameId": 1, "lines": [{"provider": "DraftKings", "spread": -2.5,
                                  "overUnder": 151.5, "homeMoneyline": -140,
                                  "awayMoneyline": 120}]},
         {"gameId": 2, "lines": [{"provider": "consensus", "spread": 4.0,
                                  "homeMoneyline": 150, "awayMoneyline": -180}]}]


def games_df(raw=DAY):
    return MATCHER.map_games(cbbd.normalize_games(raw))


def test_normalize_games_times_and_ids():
    g = cbbd.normalize_games(DAY)
    assert list(g.game_id) == ["cbbd:1", "cbbd:2", "cbbd:3", "cbbd:4"]
    # 00:30 UTC Dec 6 is 7:30 PM ET Dec 5 — the ET date is what counts
    r = g.set_index("game_id").loc["cbbd:2"]
    assert r.date == "2026-12-05" and r.tip_et == "07:30 PM"


def test_normalize_accepts_snake_case():
    snake = [{"id": 9, "season": 2027, "start_date": "2026-12-05T17:00:00Z",
              "home_team": "Kansas", "away_team": "Duke", "neutral_site": True}]
    g = cbbd.normalize_games(snake)
    assert len(g) == 1 and bool(g.neutral.iloc[0])


def test_lines_pick_preferred_provider():
    l = cbbd.normalize_lines(LINES).set_index("game_id")
    assert l.at["cbbd:1", "spread_home"] == -2.5
    assert l.at["cbbd:2", "provider"] == "consensus"


def test_matcher_maps_espn_names_and_reports_unknowns():
    g = games_df()
    assert g.set_index("game_id").at["cbbd:2", "home"] == "Connecticut"
    assert g.set_index("game_id").at["cbbd:2", "away"] == "Mississippi"
    assert "Hartford" in MATCHER.unmatched


def _freeze(store, now, raw=DAY):
    return bd.freeze(store, games_df(raw), cbbd.normalize_lines(LINES), RATINGS,
                     MODEL, FEATURES, now, "2026-12-05")


def test_freeze_skips_started_and_unmatched_games():
    empty = bd.load_predictions(2027, path="/nonexistent.csv")
    now = datetime(2026, 12, 5, 18, 0, tzinfo=UTC)      # 1 PM ET: game 1 has tipped
    store, n = _freeze(empty, now)
    assert set(store.game_id) == {"cbbd:2", "cbbd:4"} and n == 2
    r = store.set_index("game_id").loc["cbbd:2"]
    assert r.bob_pick in ("Connecticut", "Mississippi")
    assert 0.5 <= r.bob_prob <= 1 and r.status == "pending"
    assert r.market_pick == "Mississippi"          # home +4 -> away favored
    assert r.rated_pick in ("Connecticut", "Mississippi")


def test_freeze_never_overwrites():
    now = datetime(2026, 12, 5, 13, 0, tzinfo=UTC)
    store, _ = _freeze(bd.load_predictions(2027, path="/x.csv"), now)
    first = store.set_index("game_id")["frozen_utc"].to_dict()
    store2, n = _freeze(store, datetime(2026, 12, 5, 14, 0, tzinfo=UTC))
    assert n == 0 and store2.set_index("game_id")["frozen_utc"].to_dict() == first


def test_settle_fills_finals_and_voids():
    now = datetime(2026, 12, 5, 13, 0, tzinfo=UTC)
    store, _ = _freeze(bd.load_predictions(2027, path="/x.csv"), now)
    done = [raw_game(1, "2026-12-05T17:00:00Z", "Kansas", "Duke", "final", 70, 75),
            raw_game(2, "2026-12-06T00:30:00Z", "UConn", "Ole Miss", "final", 80, 66),
            raw_game(4, "2026-12-05T21:00:00Z", "Gonzaga", "Saint Mary's", "postponed")]
    s, n_set, n_void = bd.settle(store, games_df(done), None, date(2026, 12, 6),
                                 datetime(2026, 12, 6, 13, tzinfo=UTC))
    s = s.set_index("game_id")
    assert n_set == 2 and n_void == 1
    assert s.at["cbbd:1", "winner"] == "Duke" and s.at["cbbd:2", "winner"] == "Connecticut"
    assert s.at["cbbd:4", "status"] == "void"


def test_opening_and_closing_lines():
    """Freeze keeps the 8 a.m. line + the opening spread; settle adds the close."""
    now = datetime(2026, 12, 5, 13, 0, tzinfo=UTC)
    morning = [{"gameId": 1, "lines": [{"provider": "DraftKings", "spread": -2.5,
                                        "spreadOpen": -1.0, "homeMoneyline": -140,
                                        "awayMoneyline": 120}]}]
    store, _ = bd.freeze(bd.load_predictions(2027, path="/x.csv"), games_df(),
                         cbbd.normalize_lines(morning), RATINGS, MODEL, FEATURES,
                         now, "2026-12-05")
    r = store.set_index("game_id").loc["cbbd:1"]
    assert r.spread_home == -2.5 and r.spread_open == -1.0 and pd.isna(r.spread_close)
    closing = [{"gameId": 1, "lines": [{"provider": "DraftKings", "spread": -4.0,
                                        "spreadOpen": -1.0, "homeMoneyline": -190,
                                        "awayMoneyline": 160}]}]
    done = [raw_game(1, "2026-12-05T17:00:00Z", "Kansas", "Duke", "final", 70, 75)]
    s, _, _ = bd.settle(store, games_df(done), cbbd.normalize_lines(closing),
                        date(2026, 12, 6), datetime(2026, 12, 6, 13, tzinfo=UTC))
    r = s.set_index("game_id").loc["cbbd:1"]
    assert r.spread_home == -2.5                      # the frozen line never moves
    assert r.spread_close == -4.0 and r.ml_home_close == -190 and r.ml_away_close == 160


def test_settle_voids_stale_pending():
    now = datetime(2026, 12, 5, 13, 0, tzinfo=UTC)
    store, _ = _freeze(bd.load_predictions(2027, path="/x.csv"), now)
    s, _, n_void = bd.settle(store, cbbd.normalize_games([]), None,
                             date(2026, 12, 12), now)
    assert n_void == len(store)


def test_round_trip_csv(tmp_path):
    store, _ = _freeze(bd.load_predictions(2027, path="/x.csv"),
                       datetime(2026, 12, 5, 13, 0, tzinfo=UTC))
    p = tmp_path / "p.csv"
    bd.save_predictions(store, 2027, path=str(p))
    back = bd.load_predictions(2027, path=str(p))
    assert len(back) == len(store) and back["neutral"].dtype == bool


def test_pick_slate_no_team_twice():
    teams = RATINGS.sort_values("barthag", ascending=False).TEAM.tolist()[:40]
    raw = [raw_game(100 + i, f"2026-12-{8 + i % 6:02d}T23:00:00Z", teams[2 * i],
                    teams[2 * i + 1]) for i in range(20)]
    chosen = bd.pick_slate(games_df(raw), None, RATINGS, MODEL, FEATURES)
    assert 0 < len(chosen) <= 10
    used = list(chosen.home) + list(chosen.away)
    assert len(used) == len(set(used))
    rows = bd.slate_rows(chosen, RATINGS, 2027, date(2026, 12, 7),
                         datetime(2026, 12, 6, 13, tzinfo=UTC), "2026-12-06", "pit")
    assert set(bd.SLATE_COLUMNS) == set(rows.columns)
    assert (rows.model_prob_pick >= 0.5).all()


def test_implied_prob_vig_free():
    p = bd._implied_home(-110, -110)
    assert abs(p - 0.5) < 1e-9


TOP = RATINGS.sort_values("barthag", ascending=False).TEAM.tolist()
TODAY_GAMES = [raw_game(1, "2026-12-06T23:00:00Z", TOP[0], TOP[1]),
               raw_game(2, "2026-12-06T23:30:00Z", "Michigan State", "Hartford")]
WEEK = [raw_game(200 + i, f"2026-12-{7 + i % 7:02d}T23:00:00Z",
                 TOP[2 + 2 * i], TOP[3 + 2 * i]) for i in range(16)]


@pytest.fixture
def offline(tmp_path, monkeypatch):
    """Point bob_daily at temp files and a fake CBBD. Barttorvik is live by
    default; call offline.block_barttorvik() to force the cached path."""
    import shutil
    import update_current_season as ucs
    import weekly_slate as ws

    def fake_api(path, params, key, retries=3):
        if path != "/games":
            return []
        # the slate asks for a window reaching into next week; the daily run doesn't
        return WEEK if params["endDateRange"][:10] > "2026-12-08" else TODAY_GAMES

    def blocked(season):
        raise OSError("HTTP Error 403: Forbidden")

    ratings_csv = tmp_path / "ratings.csv"
    shutil.copy(gm.RATINGS_FILE, ratings_csv)
    unmatched = str(tmp_path / "season" / "unmatched.csv")
    monkeypatch.setenv("CBBD_API_KEY", "test")
    monkeypatch.setattr(cbbd, "api_get", fake_api)
    monkeypatch.setattr(ws, "team_tables", lambda season: (RATINGS.copy(), RATINGS.copy()))
    monkeypatch.setattr(gm, "RATINGS_FILE", str(ratings_csv))
    monkeypatch.setattr(ucs, "STAMP_FILE", str(tmp_path / "ratings_as_of.json"))
    monkeypatch.setattr(bd, "SEASON_DIR", str(tmp_path / "season"))
    monkeypatch.setattr(bd, "SLATE_DIR", str(tmp_path / "slates"))
    monkeypatch.setattr(bd, "UNMATCHED_FILE", unmatched)
    monkeypatch.setattr(bd.write_unmatched, "__defaults__", (unmatched,))

    class Env:
        path = tmp_path
        stamp = ucs
        def block_barttorvik(self):
            monkeypatch.setattr(ws, "team_tables", blocked)
    return Env()


def test_run_end_to_end_sunday(offline):
    """bob_daily.run() with the network mocked: freezes today, writes the
    predictions/unmatched files, refreshes ratings.csv + its stamp, builds
    Monday's slate."""
    import os
    tmp = offline.path
    store, ok = bd.run(today=date(2026, 12, 6))        # a Sunday
    assert ok and list(store.game_id) == ["cbbd:1"]
    assert os.path.exists(tmp / "season" / "predictions_2027.csv")
    assert "Hartford" in open(tmp / "season" / "unmatched.csv").read()
    assert offline.stamp.read_stamp()["season"] == 2027      # live pull stamped it
    slate = pd.read_csv(tmp / "slates" / "2027_2026-12-07.csv")
    assert 0 < len(slate) <= 10 and slate.game_id.str.startswith("cbbd:").all()
    assert os.path.exists(tmp / "slates" / "stats" / "2027_2026-12-07.csv")
    # a second run the same day changes nothing and keeps the slate frozen
    again, ok = bd.run(today=date(2026, 12, 6))
    assert ok and len(again) == 1


def test_guard_fresh_cached_ratings_freeze(offline):
    """Barttorvik blocked, but the PC refreshed ratings yesterday: fine."""
    offline.block_barttorvik()
    offline.stamp.write_stamp(2027, as_of=date(2026, 12, 5))
    store, ok = bd.run(today=date(2026, 12, 6), slate=False)
    assert ok and list(store.game_id) == ["cbbd:1"]
    assert store.iloc[0]["ratings_as_of"] == "2026-12-05"


def test_guard_stale_ratings_freeze_nothing(offline, capsys):
    offline.block_barttorvik()
    offline.stamp.write_stamp(2027, as_of=date(2026, 11, 1))
    store, ok = bd.run(today=date(2026, 12, 6))        # Sunday: slate skipped too
    assert not ok and store.empty
    assert not (offline.path / "slates").exists()
    assert "35 days old" in capsys.readouterr().out
    # settling still happens: the (empty) predictions file was written
    assert (offline.path / "season" / "predictions_2027.csv").exists()


def test_guard_settles_even_when_stale(offline):
    """A pending game from yesterday still gets its final on a stale day."""
    offline.stamp.write_stamp(2027, as_of=date(2026, 12, 5))
    store, ok = bd.run(today=date(2026, 12, 6), slate=False)
    assert ok
    import weekly_slate as ws
    offline.block_barttorvik()
    offline.stamp.write_stamp(2027, as_of=date(2026, 11, 1))
    TODAY_GAMES[0].update(status="final", homePoints=80, awayPoints=70)
    try:
        s, ok = bd.run(today=date(2026, 12, 7), slate=False)
    finally:
        TODAY_GAMES[0].update(status="scheduled", homePoints=None, awayPoints=None)
    assert not ok and s.set_index("game_id").at["cbbd:1", "status"] == "final"


def test_guard_undated_ratings_are_stale(offline):
    offline.block_barttorvik()                         # and no stamp file at all
    _, ok = bd.run(today=date(2026, 12, 6), slate=False)
    assert not ok


def test_guard_allow_stale_overrides(offline):
    offline.block_barttorvik()
    store, ok = bd.run(today=date(2026, 12, 6), slate=False, allow_stale=True)
    assert ok and len(store) == 1 and store.iloc[0]["ratings_as_of"] == "unknown"


def test_no_games_today_while_waiting_for_ratings(offline, monkeypatch):
    """The overnight run on a day with no games (Dec 24, 2026) used to crash
    with KeyError: 'home' while holding for the morning's ratings."""
    class Overnight(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 12, 24, 6, 30, tzinfo=timezone.utc)      # 1:30 a.m. ET

    offline.block_barttorvik()
    offline.stamp.write_stamp(2027, as_of=date(2026, 12, 23))
    monkeypatch.setattr(bd, "datetime", Overnight)
    monkeypatch.setattr(cbbd, "api_get", lambda *a, **k: [])
    store, ok = bd.run(slate=False)
    assert ok and store.empty


def test_cli_exit_code_on_stale(offline):
    offline.block_barttorvik()
    with pytest.raises(SystemExit) as e:
        bd.main(["--date", "2026-12-06", "--no-slate"])
    assert e.value.code == 2


def test_matcher_live_name_quirks():
    """Spellings seen in the live CBBD feed (2026-11-28)."""
    assert MATCHER.match("San José State") == "San Jose St."
    assert MATCHER.match("South Carolina Upstate") == "USC Upstate"
    assert MATCHER.match("TBD") is None


def test_lines_live_provider_spelling():
    raw = [{"gameId": 5, "lines": [{"provider": "Bovada", "spread": -7.5},
                                   {"provider": "Draft Kings", "spread": -6.5}]}]
    assert cbbd.normalize_lines(raw).iloc[0]["provider"] == "Draft Kings"

# test_startup.py — the daily job started at the wrong time, twice, or late.
#
#   python -m pytest test_startup.py -q

from datetime import date, datetime, timezone

import pytest

import bob_daily as bd
import cbbd
from test_bob_daily import offline  # noqa: F401 — fixture

UTC = timezone.utc
SUNDAY = date(2026, 12, 6)         # the fixture's one D1 game tips at 6 p.m. ET


def at(monkeypatch, hour, minute=0):
    """Make bob_daily think it's this time (ET) on SUNDAY."""
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 12, 6, hour, minute, tzinfo=cbbd.ET).astimezone(tz or UTC)
    monkeypatch.setattr(bd, "datetime", Clock)


def test_early_run_waits_for_todays_ratings(offline, monkeypatch):
    """1 a.m. with yesterday's ratings: freeze nothing, build no slate, don't
    fail. After the PC pushes, the next run freezes on the new ratings."""
    offline.block_barttorvik()
    offline.stamp.write_stamp(2027, as_of=date(2026, 12, 5))
    at(monkeypatch, 1)
    store, ok = bd.run()
    assert ok and store.empty and not (offline.path / "slates").exists()
    offline.stamp.write_stamp(2027, as_of=SUNDAY)
    at(monkeypatch, 7, 1)
    store, ok = bd.run()
    assert ok and store.iloc[0]["ratings_as_of"] == "2026-12-06"
    assert (offline.path / "slates" / "2027_2026-12-07.csv").exists()


def test_pc_off_all_day_still_freezes(offline, monkeypatch):
    offline.block_barttorvik()
    offline.stamp.write_stamp(2027, as_of=date(2026, 12, 5))
    at(monkeypatch, 10, 35)
    store, ok = bd.run()
    assert ok and store.iloc[0]["ratings_as_of"] == "2026-12-05"
    assert (offline.path / "slates" / "2027_2026-12-07.csv").exists()


def test_an_early_tip_is_not_held():
    now = datetime(2026, 12, 6, 14, 15, tzinfo=UTC)
    assert bd.tips_soon("2026-12-06T16:00+00:00", now)
    assert not bd.tips_soon("2026-12-06T17:00+00:00", now)


@pytest.mark.parametrize("age,hour,wait", [(0, 7, False), (1, 7, True), (3, 2, True),
                                           (1, 11, False), (None, 7, False)])
def test_waiting_rule(age, hour, wait):
    now = datetime(2026, 12, 6, hour, 0, tzinfo=cbbd.ET)
    assert bd.waiting_for_ratings(age, now) is wait


def test_late_run_reports_missed_games(offline, monkeypatch, tmp_path):
    out = tmp_path / "gh_output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    at(monkeypatch, 19)                                  # an hour after tip-off
    store, ok = bd.run(slate=False)
    assert ok and store.empty and out.read_text() == "missed=1\n"


def test_on_time_run_reports_none_missed(offline, monkeypatch, tmp_path):
    out = tmp_path / "gh_output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    at(monkeypatch, 8)
    bd.run(slate=False)
    at(monkeypatch, 20)                                  # frozen earlier: not missed
    bd.run(slate=False)
    assert out.read_text() == "missed=0\nmissed=0\n"

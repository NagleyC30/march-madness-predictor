# test_freeze_bracket.py — freezing the bracket after the Opening Round and
# before the round of 64. No network: CBBD games are faked.
#
#   python -m pytest test_freeze_bracket.py -q

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

import freeze_bracket as fb
import mm_model as mm
from test_expanded_field import field_76

NOW = datetime(2030, 3, 18, 12, 0, tzinfo=timezone.utc)


def _game(a, b, start, status="final", pa=70, pb=60):
    return {"tournament": "NCAA", "homeTeam": a, "awayTeam": b, "status": status,
            "startDate": start.isoformat().replace("+00:00", "Z"),
            "homePoints": pa if status == "final" else None,
            "awayPoints": pb if status == "final" else None}


def _season(field, r64_start=NOW + timedelta(hours=4), r64_status="scheduled"):
    """12 final play-ins (the 'b' partner wins) plus one upcoming R64 game."""
    games = [_game(b, a, NOW - timedelta(days=1)) for a, b in fb.play_in_pairs(field)]
    games.append(_game("R1S1", "R2S1", r64_start, status=r64_status))
    return games


def test_all_play_ins_final_and_r64_not_started_is_ok():
    field = field_76()
    winners, problems = fb.play_in_results(_season(field), field, NOW)
    assert problems == []
    assert len(winners) == 12 and all(w.endswith("b") for w in winners)


def test_unfinished_play_in_blocks_the_freeze():
    field = field_76()
    games = _season(field)
    games[0]["status"] = "in_progress"
    _, problems = fb.play_in_results(games, field, NOW)
    assert any("isn't final" in p for p in problems)


def test_started_round_of_64_blocks_the_freeze():
    field = field_76()
    games = _season(field, r64_start=NOW - timedelta(minutes=5))
    _, problems = fb.play_in_results(games, field, NOW)
    assert any("round of 64 has started" in p for p in problems)


def test_missing_play_in_game_blocks_the_freeze():
    field = field_76()
    _, problems = fb.play_in_results(_season(field)[1:], field, NOW)
    assert any("no CBBD game found" in p for p in problems)


def test_freeze_uses_real_play_in_winners_and_never_overwrites(tmp_path, monkeypatch):
    monkeypatch.setattr(fb, "DATA_DIR", str(tmp_path))
    df = mm.load_data()
    fake = df[df["YEAR"] == 2026].assign(YEAR=2030, ROUND=0)   # an unplayed field
    df = pd.concat([df, fake], ignore_index=True)
    pairs = fb.play_in_pairs(fake)
    winners = {b for a, b in pairs}              # the second-listed team won each
    pred = fb.freeze(2030, winners, df=df, now=NOW)
    r64 = set(pred.loc[pred["ROUND"] == "R64", ["TEAM_HIGH", "TEAM_LOW"]].values.ravel())
    assert winners <= r64 and not ({a for a, b in pairs} & r64)
    pi = pd.read_csv(tmp_path / "bracket_frozen_play_in_2030.csv")
    assert pi["PLAYED"].all() and len(pi) == 4
    with pytest.raises(SystemExit, match="never overwritten"):
        fb.freeze(2030, winners, df=df, now=NOW)

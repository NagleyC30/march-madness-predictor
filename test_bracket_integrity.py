# test_bracket_integrity.py — the brackets the models learn from must be the
# brackets that were actually played.
#
# mm_model rebuilds every tournament game from the ROUND column of
# `KenPom Barttorvik.csv`. These tests compare that rebuild with the real games
# in data/tourney_games_cbbd.csv (fetch_tourney_results.py), offline.
#
#   python -m pytest test_bracket_integrity.py -q

import pandas as pd
import pytest

import fetch_tourney_results as ftr
import mm_model as mm

DF = mm.load_data()
GAMES = pd.read_csv("data/tourney_games_cbbd.csv")
ROWS, YEARS = mm.build_all_matchups(DF)


def test_every_completed_year_has_cbbd_games():
    assert set(YEARS) <= set(GAMES["YEAR"])


@pytest.mark.parametrize("year", YEARS)
def test_rebuilt_games_match_real_games(year):
    real = GAMES[(GAMES["YEAR"] == year) & ~GAMES["FIRST_FOUR"]]
    real_pairs = {frozenset(p) for p in zip(real["TEAM_A"], real["TEAM_B"])}
    real_winner = {frozenset(p): w for p, w in
                   zip(zip(real["TEAM_A"], real["TEAM_B"]), real["WINNER"])}
    rebuilt = [r for r in ROWS if r["YEAR"] == year]
    assert len(rebuilt) == 63
    for r in rebuilt:
        pair = frozenset((r["TEAM_HIGH"], r["TEAM_LOW"]))
        assert pair in real_pairs, f"{year} {r['ROUND']}: {r['TEAM_HIGH']} vs {r['TEAM_LOW']} never happened"
        assert r["WINNER"] == real_winner[pair]


@pytest.mark.parametrize("year", YEARS)
def test_round_column_matches_cbbd(year):
    teams = DF[DF["YEAR"] == year]
    games = GAMES[GAMES["YEAR"] == year]
    derived = ftr.derive_round_values(games, teams)
    for t, have in zip(teams["TEAM"], teams["ROUND"]):
        if derived[t] is not None:   # CBBD is missing two 2017 First Four games
            assert int(have) == derived[t], f"{year} {t}"


def test_final_four_pairs_regions_1v2_and_3v4():
    assert mm.final_four_pairs([72, 69, 71, 70]) == [(69, 70), (71, 72)]
    assert mm.final_four_pairs([1, 2, 3]) == []


def test_unplayed_field_is_not_a_completed_year():
    fake = pd.DataFrame({"YEAR": [2030, 2030, 2031], "ROUND": [0, 0, 64]})
    assert mm.completed_years(fake) == [2031]

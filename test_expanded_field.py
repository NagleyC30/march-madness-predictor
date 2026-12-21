# test_expanded_field.py — the 76-team field (2027 on): 12 Opening Round games
# feed the 64-team bracket. Synthetic data, no network.
#
#   python -m pytest test_expanded_field.py -q

import numpy as np
import pandas as pd
import pytest

import fetch_tourney_results as ftr
import mm_model as mm

FEATURES = ["RATING"]

# Opening Round slots, per the NCAA's 2027 format: the 12 lowest automatic
# qualifiers fill the four 16 lines and two 15 lines; the 12 lowest at-large
# teams fill six slots on the 10-12 lines.
PLAY_IN = [(q, 16) for q in (1, 2, 3, 4)] + [(1, 15), (3, 15)] + \
          [(1, 11), (2, 11), (4, 11), (2, 10), (3, 12), (4, 12)]


def field_76(year=2030):
    rows = []
    for q in (1, 2, 3, 4):
        for seed in range(1, 17):
            rows.append({"YEAR": year, "QUAD NO": q, "SEED": seed, "ROUND": 0,
                         "TEAM": f"R{q}S{seed}", "RATING": 100 - 5 * seed + q})
    for i, (q, seed) in enumerate(PLAY_IN):
        # The play-in partner is a touch stronger, so a sane model picks it.
        rows.append({"YEAR": year, "QUAD NO": q, "SEED": seed, "ROUND": 0,
                     "TEAM": f"R{q}S{seed}b", "RATING": 100 - 5 * seed + q + 1})
    return pd.DataFrame(rows)


class RatingModel:
    """predict_proba from the rating difference (high seed minus low seed)."""
    classes_ = [0, 1]

    def predict_proba(self, X):
        p = 1 / (1 + np.exp(-np.asarray(X)[:, 0] / 4))
        return np.column_stack([1 - p, p])


def test_field_76_passes_check():
    df = field_76()
    assert len(df) == 76
    assert mm.check_field(df) == []


def test_check_field_flags_three_teams_on_a_seed():
    df = field_76()
    extra = df.iloc[[0]].assign(TEAM="Extra", SEED=16)
    assert any("3 teams on seed 16" in p for p in mm.check_field(pd.concat([df, extra])))


def test_simulation_decides_all_12_opening_round_games_first():
    df = field_76()
    play_in = []
    rows = mm.simulate_full_bracket(df, RatingModel(), 2030, FEATURES,
                                    play_in_rows=play_in)
    assert len(rows) == 63
    assert len(play_in) == 12
    assert all(r["ROUND"] == mm.PLAY_IN_ROUND and not r["PLAYED"] for r in play_in)
    r64 = {t for r in rows if r["ROUND"] == "R64" for t in (r["TEAM_HIGH"], r["TEAM_LOW"])}
    assert len(r64) == 64
    for p in play_in:
        loser = p["TEAM_B"] if p["PRED_WINNER"] == p["TEAM_A"] else p["TEAM_A"]
        assert p["PRED_WINNER"] in r64 and loser not in r64
        assert p["PRED_WINNER"].endswith("b")       # the stronger partner


def test_played_opening_round_uses_the_real_winner():
    df = field_76()
    # The weaker team won one game: R1S16 (ROUND 64) beat R1S16b (ROUND 68).
    df.loc[df["TEAM"] == "R1S16", "ROUND"] = 64
    df.loc[df["TEAM"] == "R1S16b", "ROUND"] = 68
    play_in = []
    mm.simulate_full_bracket(df, RatingModel(), 2030, FEATURES, play_in_rows=play_in)
    g = next(p for p in play_in if p["SEED"] == 16 and "R1" in p["TEAM_A"])
    assert g["PLAYED"] and g["PRED_WINNER"] == "R1S16"


def test_pair_win_prob_is_symmetric():
    df = field_76()
    p_ab = mm.pair_win_prob("R1S16", "R1S16b", df, RatingModel(), FEATURES)
    p_ba = mm.pair_win_prob("R1S16b", "R1S16", df, RatingModel(), FEATURES)
    assert p_ab + p_ba == pytest.approx(1.0)
    assert p_ab < 0.5


def _games_for(df, start="2030-03-16"):
    """CBBD-style raw games for a 76-team tournament where the better rating
    always wins: 12 Opening Round games, then the 63-game bracket."""
    rating = dict(zip(df["TEAM"], df["RATING"]))
    day = pd.Timestamp(start)
    games, gid = [], [0]

    def play(a, b, d):
        gid[0] += 1
        wa = rating[a] >= rating[b]
        games.append({"id": gid[0], "startDate": f"{d.date()}T20:00:00.000Z",
                      "homeTeam": a, "awayTeam": b, "homePoints": 70 if wa else 60,
                      "awayPoints": 60 if wa else 70, "gameNotes": ""})
        return a if wa else b

    slot = {}
    for (q, seed), grp in df.groupby(["QUAD NO", "SEED"]):
        teams = list(grp["TEAM"])
        slot[(q, seed)] = play(*teams, day) if len(teams) == 2 else teams[0]
    day += pd.Timedelta(days=2)
    champs = []
    for q in (1, 2, 3, 4):
        cur = [slot[(q, s)] for s in mm.BRACKET_SEED_ORDER]
        while len(cur) > 1:
            cur = [play(cur[i], cur[i + 1], day) for i in range(0, len(cur), 2)]
            day += pd.Timedelta(days=2)
        champs.append(cur[0])
    f1, f2 = play(champs[0], champs[1], day), play(champs[2], champs[3], day)
    play(f1, f2, day + pd.Timedelta(days=2))
    return games


def test_results_fetcher_handles_a_76_team_tournament():
    df = field_76()
    raw = _games_for(df)
    assert len(raw) == 75
    games = ftr.label_rounds(ftr.tidy_games(2030, raw, df))
    assert int(games["FIRST_FOUR"].sum()) == 12
    assert (games.loc[~games["FIRST_FOUR"], "ROUND"].value_counts().to_dict()
            == {"R64": 32, "R32": 16, "S16": 8, "E8": 4, "F4": 2, "Championship": 1})
    rounds = ftr.derive_round_values(games, df)
    counts = pd.Series(rounds).value_counts().to_dict()
    assert counts == {68: 12, 64: 32, 32: 16, 16: 8, 8: 4, 4: 2, 2: 1, 1: 1}

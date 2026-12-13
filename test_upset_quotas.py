# test_upset_quotas.py — upset_quotas.py (Phase 1 quota recalculation).
import numpy as np

import upset_quotas as uq


class Fixed:
    """Stub model: the better seed wins with probability p."""
    def __init__(self, p):
        self.p = p

    def p_wins(self, r1, s1, r2, s2):
        return 0.5 if s1 == s2 else (self.p if s1 < s2 else 1 - self.p)


def test_2026_actual_upsets_match_review():
    a = uq.actual_upsets(uq.load_games()).loc[2026]
    assert list(a) == [8, 4, 3, 1]


def test_2021_field_complete_despite_no_contest():
    field = uq.r64_field(uq.load_games(), 2021)
    assert sum(len(v) for v in field.values()) == 64


def test_simulation_extremes():
    games = uq.load_games()
    field = uq.r64_field(games, 2026)
    ratings = uq.ratings_for(2026, "BADJ EM")
    chalk = uq.simulate_upsets(field, ratings, Fixed(1.0), n_sims=5)
    assert chalk.sum() == 0
    flips = uq.simulate_upsets(field, ratings, Fixed(0.0), n_sims=5)
    assert (flips[:, 0] == 32).all()          # every R64 game an upset


def test_field_from_file_matches_real_r64():
    games = uq.load_games()
    real = uq.r64_field(games, 2026)
    from_file = uq.field_from_file(2026)
    assert sorted(t for v in real.values() for t in v) == \
        sorted(t for v in from_file.values() for t in v)


def test_gap_model_favours_bigger_gap():
    m = uq.GapModel("BADJ EM").fit(uq.load_games())
    assert m.p_high(20) > m.p_high(5) > 0.5
    assert np.isclose(m.p_wins(10, 3, 0, 3) + m.p_wins(0, 3, 10, 3), 1)

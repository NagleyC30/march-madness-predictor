# test_bob_b.py — offline checks for BOB-B's availability inference.
#   python -m pytest test_bob_b.py -q

import numpy as np
import pandas as pd

from bob_b import availability as av
from bob_b import box_scores as bx


def _box(team="Alpha", n_games=6, star_misses=(), season=2027):
    """5 players; 'Star' plays 35 min / gameScore 20 except in star_misses."""
    rows = []
    for k in range(n_games):
        gid, d = f"cbbd:{k}", f"2026-12-{k + 1:02d}"
        for i, (name, mins, gs) in enumerate([("Star", 35, 20), ("B", 30, 8),
                                               ("C", 30, 6), ("D", 30, 6),
                                               ("E", 25, 4), ("Bench", 5, 0)]):
            if name == "Star" and k in star_misses:
                continue
            rows.append({"game_id": gid, "season": season, "date": d, "team": team,
                         "opponent": "X", "athlete_id": i, "name": name,
                         "starter": i < 5, "minutes": mins, "game_score": gs})
    return pd.DataFrame(rows, columns=bx.BOX_COLUMNS)


def test_no_absence_means_zero():
    t = av.availability_table(_box())
    assert (t[av.FEATURES].to_numpy() == 0).all()
    assert t["date"].isna().sum() == 1          # one next-game row


def test_missed_last_game_is_flagged_point_in_time():
    t = av.availability_table(_box(star_misses={4}))
    by = t.set_index("team_game")
    # game 4 is predicted from games 0-3: Star played all of them
    assert by.at[4, "N_MISS"] == 0
    # game 5 sees the miss in game 4
    assert by.at[5, "N_MISS"] == 1
    assert abs(by.at[5, "MISS_MIN"] - 35 / 200) < 1e-3
    assert by.at[5, "MISS_PROD"] > 0.4          # 20 of ~44 gameScore a game
    assert by.at[5, "FRESH_PROD"] == by.at[5, "MISS_PROD"]
    assert "Star (1)" in by.at[5, "missing"]


def test_bench_player_never_counts():
    b = _box()
    b = b[~((b["name"] == "Bench") & (b["game_id"] == "cbbd:5"))]
    nxt = av.next_game_state(av.availability_table(b))
    assert nxt.iloc[0]["N_MISS"] == 0


def test_long_absence_ages_out():
    t = av.availability_table(_box(n_games=14, star_misses=set(range(3, 14))))
    nxt = av.next_game_state(t).iloc[0]
    assert nxt["N_MISS"] == 0                    # streak 11 > MAX_STREAK
    by = t.set_index("team_game")
    assert by.at[5, "FRESH_PROD"] > 0 and by.at[8, "FRESH_PROD"] == 0 < by.at[8, "MISS_PROD"]


def test_early_season_needs_min_games():
    t = av.availability_table(_box(star_misses={2}))
    assert t.set_index("team_game").at[3, "N_MISS"] == 0   # Star had only 2 GP


def test_overrides_force_out_and_back():
    b = _box(star_misses={5})
    st = av.next_game_state(av.availability_table(b))
    assert st.iloc[0]["N_MISS"] == 1
    o = pd.DataFrame([{"team": "Alpha", "name": "Star", "athlete_id": "", "status": "available"}])
    st2, notes = av.apply_overrides(st, o, b)
    assert st2.iloc[0]["N_MISS"] == 0 and st2.iloc[0]["MISS_PROD"] == 0
    st3, _ = av.apply_overrides(av.next_game_state(av.availability_table(_box())),
                                o.assign(status="out"), _box())
    assert st3.iloc[0]["N_MISS"] == 1 and st3.iloc[0]["MISS_PROD"] > 0.4


def test_normalize_box_shape():
    raw = [{"gameId": 9, "season": 2027, "startDate": "2026-12-19T01:00:00.000Z",
            "team": "Duke", "opponent": "UNC",
            "players": [{"athleteId": 1, "name": "A", "starter": True, "minutes": 30,
                         "gameScore": 12.5},
                        {"athleteId": 2, "name": "B", "minutes": None}]}]
    df = bx.normalize_box(raw)
    assert list(df.columns) == bx.BOX_COLUMNS and len(df) == 2
    assert df.iloc[0]["date"] == "2026-12-18"   # 8 p.m. ET the night before
    assert df.iloc[1]["minutes"] == 0


def test_diff_features_order():
    h = pd.Series({"MISS_MIN": .2, "MISS_PROD": .4, "FRESH_PROD": .4, "N_MISS": 1})
    a = pd.Series({"MISS_MIN": 0, "MISS_PROD": .1, "FRESH_PROD": 0, "N_MISS": 0})
    assert np.allclose(av.diff_features(h, a), [.2, .3, .4, 1])


def test_walk_forward_and_verdict_on_synthetic_data():
    """Availability carries real signal here, so BOB-B should win the ship rule."""
    from bob_b import model_b as mb
    rng = np.random.default_rng(0)
    feats = ["adjoe", "adjde"]
    n = 4000
    pit = pd.DataFrame({"YEAR": np.repeat([2019, 2020, 2021, 2022, 2023], n // 5),
                        "DATE": "2020-01-01", "HOME": [f"H{i}" for i in range(n)],
                        "AWAY": [f"A{i}" for i in range(n)],
                        "adjoe_DIFF": rng.normal(0, 8, n), "adjde_DIFF": rng.normal(0, 8, n),
                        "HOME_COURT": 1.0})
    miss = np.where(rng.random(n) < .3, rng.uniform(0, .5, n), 0.0)
    avail = pd.concat([
        pd.DataFrame({"season": pit.YEAR, "team": pit.HOME, "date": pit.DATE,
                      "MISS_MIN": miss, "MISS_PROD": miss, "FRESH_PROD": miss, "N_MISS": (miss > 0) * 1}),
        pd.DataFrame({"season": pit.YEAR, "team": pit.AWAY, "date": pit.DATE,
                      "MISS_MIN": 0.0, "MISS_PROD": 0.0, "FRESH_PROD": 0.0, "N_MISS": 0})])
    logit = .12 * pit.adjoe_DIFF - .12 * pit.adjde_DIFF + .4 - 6 * miss
    pit["HOME_WIN"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    ds = mb.attach_availability(pit, avail)
    assert len(ds) == n and "MISS_PROD_DIFF" in ds
    pred = mb.walk_forward(ds, feats)
    assert set(pred.YEAR) == {2022, 2023}
    ship, msg = mb.verdict(mb.summarize(pred))
    assert ship, msg

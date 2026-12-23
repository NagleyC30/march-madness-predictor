# test_bracket_contest.py — the March bracket battle: bracket maths, the field and
# results built from CBBD games, the BOBs' freeze, storage and the page.
import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

import bracket_contest as bc
import contest as ct

F26, R26 = bc.load_field(2026), bc.load_results(2026)
TIP = datetime(2027, 3, 18, 16, 15, tzinfo=timezone.utc)
SEMIS = [("Midwest", "West"), ("South", "East")]


def raw_games(results=None, play_in_done=False, tbd=()):
    """CBBD-style games for a made-up 2027 field with a play-in at Midwest 16."""
    def game(i, a, b, start, note, score=None, seeds=(None, None)):
        return {"id": i, "homeTeam": a, "awayTeam": b, "homeSeed": seeds[0], "awaySeed": seeds[1],
                "startDate": start.isoformat().replace("+00:00", "Z"), "gameNotes": note,
                "status": "final" if score else "scheduled",
                "homePoints": score and score[0], "awayPoints": score and score[1]}
    out = [game(900, "Midwest 16", "Extra", TIP - timedelta(days=1), "Midwest Region - First Four",
                (70, 60) if play_in_done else None, (16, 16))]
    i = 0
    for r in ("East", "Midwest", "South", "West"):
        for s in range(1, 9):
            i += 1
            low = f"{r} {17 - s}"
            waiting = low == "Midwest 16" and not play_in_done
            out.append(game(i, f"{r} {s}", "TBD" if waiting else low, TIP + timedelta(hours=i % 5),
                            f"{r} Region - 1st Round", (results or {}).get((r, s)),
                            (s, None if waiting else 17 - s)))
    return out


def test_shape():
    assert [bc.round_of(g) for g in (0, 31, 32, 48, 56, 60, 62)] == [
        "R64", "R64", "R32", "S16", "E8", "F4", "Championship"]
    assert bc.path(0) == [0, 32, 48, 56, 60, 62] and bc.path(63) == [31, 47, 55, 59, 61, 62]
    for g in range(62):
        assert g in bc.feeders(bc.next_game(g))
    assert bc.meeting(0, 1) == 0 and bc.meeting(0, 31) == 60 and bc.meeting(0, 63) == 62


def test_changing_a_pick_drops_the_old_team_downstream():
    p = {g: 0 for g in bc.path(0)}
    p[33] = 4
    q = bc.set_pick(p, 0, 1)
    assert q == {0: 1, 33: 4}
    assert bc.set_pick(p, 48, 4) == {0: 0, 32: 0, 48: 4, 33: 4}      # earlier rounds stay
    assert bc.clean({"0": 1, "32": 0, 5: 60}) == {0: 1}              # nonsense is dropped


def test_fill_by_seed_keeps_picks_and_completes():
    p = bc.fill_by_seed({0: 1}, F26)
    assert len(p) == 63 and p[0] == 1 and bc.clean(p) == p
    seed = dict(zip(F26["slot"], F26["seed"]))
    assert all(seed[p[g]] == 1 for g in (57, 58, 59, 60, 61, 62))


def test_score_perfect_partial_and_bob_2026():
    s = bc.score(R26, R26)
    assert s["total"] == s["possible"] == bc.MAX_POINTS
    assert bc.score(bc.load_bobs(2026)["bob_t"][0], R26)["total"] == 970
    p = bc.fill_by_seed({}, F26)
    assert bc.score(p, {}) | {} == {"total": 0, "possible": 1920, **{r: 0 for r in bc.ROUNDS}}
    s = bc.score(p, {0: 1})          # the 1 seed we had as champion of its region lost
    assert s["total"] == 0
    assert s["possible"] == 1920 - sum(bc.POINTS[r] for r, g in zip(bc.ROUNDS, bc.path(0))
                                       if p[g] == 0)


def test_field_before_and_after_the_play_in():
    f, problems = bc.build_field(raw_games(), SEMIS, lambda t: t)
    assert problems == [] and len(f) == 64
    row = f[f["slot"] == 1].iloc[0]
    assert {row.team, row.alt} == {"Midwest 16", "Extra"} and row.game_id == "cbbd:9"
    assert f["region"].drop_duplicates().tolist() == ["Midwest", "West", "South", "East"]
    assert bc.deadline(f) == TIP
    done, _ = bc.build_field(raw_games(play_in_done=True), SEMIS, lambda t: t)
    assert (done["alt"] == "").all() and done.at[1, "team"] == "Midwest 16"
    assert bc.same_bracket(f, done) and not bc.same_bracket(done.assign(team="X"), done)


def test_field_problems_are_reported_not_guessed():
    assert "semis.csv" in bc.build_field(raw_games(), [], lambda t: t)[1][0]
    f, p = bc.build_field(raw_games()[:-1], SEMIS, lambda t: t)
    assert f is None and any("West 8 seed" in x for x in p)
    f, p = bc.build_field(raw_games(), SEMIS, lambda t: None if t == "East 3" else t)
    assert f is None and "unknown team East 3" in p


def test_results_follow_the_teams_and_survive_a_no_contest():
    f, _ = bc.build_field(raw_games(play_in_done=True), SEMIS, lambda t: t)
    raw = raw_games({("Midwest", 1): (80, 60), ("West", 8): (50, 61)}, play_in_done=True)
    assert bc.build_results(raw, f, lambda t: t) == {0: 0, 9: 19}
    raw.append({"homeTeam": "East 1", "awayTeam": "East 9", "status": "scheduled"})
    r = bc.build_results(raw, f, lambda t: t)     # never played, but both moved on
    assert r[24] == 48 and r[25] == 51 and 44 not in r


def test_simulate_ignores_team_order():
    rate = dict(zip(F26["team"], np.linspace(1, 0, 64)))

    def lopsided(g):                       # favours whoever is listed first
        return [min(1, .5 + rate[h] - rate[a] + .1) for h, a in zip(g["home"], g["away"])]
    sim = bc.simulate(F26, lopsided)
    assert len(sim) == 63 and all(.5 <= p <= 1 for _, p in sim.values())
    assert {s for s, _ in sim.values()} >= {0} and sim[62][0] == 0
    assert bc.simulate(F26, lambda g: [np.nan] * len(g)) is None


def test_daily_run_freezes_once_after_the_play_in(tmp_path):
    names = {f"{r} {s}" for r in ("East", "Midwest", "South", "West") for s in range(1, 17)} | {"Extra"}
    (tmp_path / "semis.csv").write_text("year,region_a,region_b\n2027,midwest,West\n2027,South,East\n")
    calls = []

    def system(favor_low):
        def make():
            calls.append(favor_low)
            sign = -1 if favor_low else 1
            return lambda g: [.5 + sign * (int(a.split()[-1] if a != "Extra" else 16)
                                           - int(h.split()[-1] if h != "Extra" else 16)) / 40
                              for h, a in zip(g["home"], g["away"])]
        return make

    def broken():
        raise RuntimeError("no box scores")
    go = dict(names=names, folder=str(tmp_path))
    day = TIP - timedelta(days=3)
    assert bc.run(day, raw=raw_games(), systems={"bob": system(False)}, **go) == []
    assert bc.load_bobs(2027, tmp_path) == {} and calls == []            # play-in still open
    assert bc.blind_game_ids(day, tmp_path) == {f"cbbd:{i}" for i in range(1, 33)}
    wed = TIP - timedelta(hours=8)
    p = bc.run(wed, raw=raw_games(play_in_done=True), systems={"bob": system(False), "bob_b": broken}, **go)
    assert p == ["BOB-B's bracket failed (RuntimeError: no box scores)"]
    first = bc.load_bobs(2027, tmp_path)
    assert set(first) == {"bob"} and len(first["bob"][0]) == 63
    bc.run(wed, raw=raw_games(play_in_done=True), systems={"bob": system(True), "bob_b": system(True)}, **go)
    again = bc.load_bobs(2027, tmp_path)
    assert again["bob"] == first["bob"] and again["bob_b"] != first["bob"]
    # too late for a system that never froze, and results still come in
    bc.run(TIP + timedelta(hours=9), raw=raw_games({("Midwest", 1): (80, 60)}, True),
           systems={"bob_i": system(False)}, **go)
    assert set(bc.load_bobs(2027, tmp_path)) == {"bob", "bob_b"}
    assert bc.load_results(2027, tmp_path) == {0: 0}
    assert bc.blind_game_ids(TIP, tmp_path) == set()


def test_the_real_models_can_fill_a_bracket():
    import game_model as gm
    r = gm.load_ratings()
    teams = r[r["YEAR"] == 2027].nlargest(64, "barthag")["TEAM"].tolist()
    f = F26.assign(team=teams)
    rows, problems = bc.freeze_bobs(f, bc.live_systems(2027, datetime.now(timezone.utc)), set(),
                                    datetime.now(timezone.utc))
    assert problems == []
    assert pd.DataFrame(rows).groupby("system").size().to_dict() == {
        "bob": 63, "bob_b": 63, "bob_i": 63}


def test_first_day_freezes_even_with_a_play_in_missing():
    f, _ = bc.build_field(raw_games(), SEMIS, lambda t: t)
    assert not bc.freeze_due(f, TIP - timedelta(days=1))
    assert bc.freeze_due(f, TIP - timedelta(hours=2)) and not bc.freeze_due(f, TIP)


def test_off_season_does_nothing(tmp_path):
    assert bc.run(datetime(2026, 12, 23, tzinfo=timezone.utc), raw=[{}] * 99, folder=str(tmp_path)) == []
    assert list(tmp_path.iterdir()) == []


@pytest.fixture
def store(tmp_path, monkeypatch):
    for v in ("DATABASE_URL", "SUPABASE_DB_URL", "OWNER_PASSWORD"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setattr(ct, "DATA_DIR", str(tmp_path))
    return tmp_path


def test_storage_locks(store):
    soon = datetime.now(timezone.utc) + timedelta(hours=1)
    assert ct.load_bracket(2027) is None
    ct.save_bracket(2027, {0: 1}, soon)
    ct.save_bracket(2027, {0: 0, 5: 11}, soon, player="someone else")
    ct.save_bracket(2027, {0: 0}, soon, lock=True)
    assert ct.load_bracket(2027)["picks"] == {0: 0} and ct.load_bracket(2027)["locked"]
    assert ct.load_bracket(2027, "someone else")["picks"] == {0: 0, 5: 11}
    with pytest.raises(ValueError):
        ct.save_bracket(2027, {0: 1}, soon)
    with pytest.raises(ValueError):
        ct.save_bracket(2028, {0: 1}, soon - timedelta(hours=2))


def _page():
    from bob_pages import bracket_battle
    from league import Player
    bracket_battle.render(Player("owner", "Owner", True), {"owner": "Owner"})


def _buttons(app):
    return {b.key: b for b in app.button}


def test_practice_page(store):
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_function(_page).run(timeout=60)
    assert not app.exception and _buttons(app)["bracket_practice_2026_score"].disabled
    app = _buttons(app)["bracket_practice_2026_0_1"].click().run()
    assert app.session_state["bracket_practice_2026"] == {0: 1}
    app = _buttons(app)["bracket_practice_2026_fill"].click().run()
    app = _buttons(app)["bracket_practice_2026_score"].click().run()
    assert not app.exception
    t = app.dataframe[0].value
    assert set(t["Bracket"]) == {"You", "BOB's March model"}
    assert t.set_index("Bracket").at["BOB's March model", "Points"] == 970


def test_live_page_hides_the_bobs_until_lock(store, tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    from bob_pages import bracket_battle as bb
    folder = tmp_path / "brackets"
    folder.mkdir()
    soon = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
    F26.assign(start_utc=soon).to_csv(folder / "field_2027.csv", index=False)
    pd.DataFrame([{"system": "bob", "game": g, "slot": s, "prob": .6, "frozen_utc": ""}
                  for g, s in bc.fill_by_seed({}, F26).items()]).to_csv(folder / "bobs_2027.csv", index=False)
    monkeypatch.setattr(bc, "BRACKET_DIR", str(folder))
    monkeypatch.setattr(bb, "current_year", lambda: 2027)
    app = AppTest.from_function(_page).run(timeout=60)
    assert not app.exception and not app.dataframe and len(bc.blind_game_ids()) == 32
    app = _buttons(app)["bracket_2027_fill"].click().run()
    app = _buttons(app)["bracket_2027_save"].click().run()
    assert len(ct.load_bracket(2027)["picks"]) == 63 and not app.dataframe
    app = _buttons(app)["bracket_2027_lock"].click().run()
    assert not app.exception and ct.load_bracket(2027)["locked"]
    assert set(app.dataframe[0].value["Bracket"]) == {"You", "BOB"}
    assert json.loads(pd.read_csv(store / "bracket_entries.csv")["picks"][0])["0"] == 0

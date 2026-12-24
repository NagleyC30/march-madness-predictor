# test_league.py — the family league: who gets in, everyone's own picks, what stays
# hidden from whom, and the standings.
import os
from datetime import datetime, timedelta, timezone
from unittest import mock

import pandas as pd
import pytest

import bracket_contest as bc
import contest as ct
import league as lg
import slate_contest as sc
from bob_pages import bracket_battle, me_vs_bob
from test_slate_contest import _slate, at

EARLY = at("2026-11-09T12:00:00-05:00")


@pytest.fixture
def store(tmp_path, monkeypatch):
    for v in ("DATABASE_URL", "SUPABASE_DB_URL", "OWNER_PASSWORD"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setattr(ct, "DATA_DIR", str(tmp_path))
    monkeypatch.setattr(ct, "PICKS_FILE", str(tmp_path / "picks.csv"))
    monkeypatch.setattr(ct, "_now", lambda: "2026-11-09T17:00:00+00:00")
    return tmp_path


@pytest.fixture(params=["csv", "postgres"])
def both(request, store, monkeypatch):
    """The same test on the CSV and, when TEST_DB is set, on Postgres (wiped)."""
    if request.param == "postgres":
        url = os.environ.get("TEST_DB")
        if not url:
            pytest.skip("set TEST_DB to a scratch Postgres")
        import sqlalchemy as sa
        monkeypatch.setenv("DATABASE_URL", url)
        monkeypatch.setattr(ct, "_engine", None)
        with sa.create_engine(url.replace("postgresql://", "postgresql+psycopg2://")).begin() as c:
            for t in ("contest_picks", "slate_drafts", "league_members", "bracket_entries"):
                c.execute(sa.text(f"DROP TABLE IF EXISTS {t}"))
    return store


def test_only_invited_verified_people_get_in(both):
    ct.invite(" Aunt@Example.com ", "Aunt  Jo")
    m = ct.load_members()
    assert lg.identify("aunt@example.COM", True, "me@example.com", m) == lg.Player("m1", "Aunt Jo")
    assert lg.identify("ME@example.com", True, "me@example.com", m).owner
    for email, ok in [("stranger@example.com", True), ("aunt@example.com", False),
                      ("aunt@example.com", None), ("aunt@example.com", "true"), (None, True), ("", True)]:
        assert lg.identify(email, ok, "me@example.com", m) is None
    assert lg.identify("", True, "", m) is None and lg.identify(None, True, None, m) is None


def test_guest_list(both):
    ct.invite("a@example.com", "Ann")
    for email, name in [("nope", "X"), ("b@example.com", ""), ("b@example.com", "y" * 25),
                        ("b@example.com", "ANN"), ("b@example.com", "BOB"), ("a@b@c.com", "X")]:
        with pytest.raises(ValueError):
            ct.invite(email, name)
    ct.invite("b@example.com", "Ben")
    ct.remove_member("m1")
    m = ct.load_members()
    assert lg.identify("a@example.com", True, None, m) is None
    assert lg.names(m, "Me") == {"owner": "Me", "m2": "Ben"}
    ct.invite("a@example.com", "Annie")                 # back, with the same id
    assert lg.names(ct.load_members())["m1"] == "Annie"


def test_everyone_has_their_own_picks_and_drafts(both):
    g = _slate(str(both)).iloc[0].to_dict()
    sc.save_draft(g, "Houston", EARLY)
    sc.save_draft(g, "VCU", EARLY, "m1")
    assert sc.drafts().draft_pick.tolist() == ["Houston"] and sc.drafts("m1").draft_pick.tolist() == ["VCU"]
    sc.lock_pick(g, "VCU", EARLY, "m1")
    assert sc.slate_picks().empty and len(sc.drafts()) == 1 and sc.drafts("m1").empty
    sc.lock_pick(g, "Houston", EARLY)
    with pytest.raises(ct.AlreadyPicked):
        sc.lock_pick(g, "Houston", EARLY, "m1")
    assert ct.settle_pick(sc.slate_picks("m1").pick_id[0], "VCU")
    assert ct.load_picks(None).set_index("player").status.to_dict() == {"m1": "settled", "owner": "pending"}


def test_picks_from_before_the_league_are_the_owners(store):
    g = _slate(str(store)).iloc[0].to_dict()
    sc.lock_pick(g, "Houston", EARLY)
    sc.save_draft(_slate(str(store)).iloc[1].to_dict(), "Kansas", EARLY)
    for f in ("picks.csv", "slate_drafts.csv"):
        pd.read_csv(store / f).drop(columns="player").to_csv(store / f, index=False)
    assert sc.slate_picks().user_pick.tolist() == ["Houston"] and len(sc.drafts()) == 1
    assert sc.slate_picks("m1").empty


def test_standings(store):
    s = _slate(str(store))
    ids = s.game_id.tolist()
    results = pd.DataFrame({"game_id": ids, "result_status": ["final"] * 4 + ["void"],
                            "result_winner": ["VCU", "Kansas", "SMU", "Louisville", None]})
    bobs = pd.DataFrame({"game_id": ids, "bob_b_pick": ["VCU"] * 5}).reindex(columns=sc.BOBS_COLUMNS)
    done = lg.finished_games(s, results, bobs, "2026-11-11")       # the league began on the 11th
    assert done.game_id.tolist() == ids[1:4]
    picks = pd.DataFrame([("owner", ids[0], "VCU"), ("owner", ids[1], "Kansas"), ("m1", ids[1], "Kansas"),
                          ("m1", ids[2], "SMU"), ("m1", ids[3], "St. John's"), ("m9", ids[1], "Kansas")],
                         columns=["player", "game_id", "user_pick"])
    who = {"owner": "You", "m1": "Ann"}
    t = lg.standings(done, picks, who, lg.weeks_over(s, results)).set_index("Player")
    assert t.loc["Ann", ["Right", "Games", "Picked", "Weeks won"]].tolist() == [2, 3, 3, 1]
    assert t.loc["You", ["Right", "Games", "Picked", "Weeks won"]].tolist() == [1, 3, 1, 0]
    assert t.loc["BOB", ["Right", "Weeks won"]].tolist() == [2, 1]          # tied with Ann
    assert set(t.index) == {"You", "Ann", "BOB", "BOB-B", "BOB-I"}
    assert (lg.standings(done, picks, who)["Weeks won"] == 0).all()          # week not over


def test_late_picks_dont_count(store):
    s = _slate(str(store))
    p = pd.DataFrame({"player": "m1", "slate_game_id": s.game_id[:2],
                      "created_utc": ["2026-11-11T00:00:00+00:00", "2026-11-11T00:00:00+00:00"],
                      "user_pick": ["VCU", "Kansas"], "points": None})
    assert lg.valid_picks(s, p).user_pick.tolist() == ["Kansas"]


def _weekly():
    from bob_pages import me_vs_bob
    me_vs_bob.render()


class _As:
    """The page as one Google account sees it, on Tue Nov 10 at 3 p.m. ET."""

    def __init__(self, folder, email):
        self.p = [mock.patch.object(sc, "SLATE_DIR", os.path.join(folder, "slates")),
                  mock.patch.object(sc, "now_utc", lambda: at("2026-11-10T15:00:00-05:00")),
                  mock.patch.object(me_vs_bob, "_is_owner", lambda: False),
                  mock.patch.object(me_vs_bob, "_google_ready", lambda: True),
                  mock.patch.object(me_vs_bob, "_google_account", lambda: (email, email is not None)),
                  mock.patch.object(bracket_battle, "current_year", lambda: None),
                  mock.patch.object(me_vs_bob, "_secret", lambda s, k=None: {
                      "owner_email": "me@example.com", "owner_name": "Chief"}.get(k))]

    def __enter__(self):
        from streamlit.testing.v1 import AppTest
        for p in self.p:
            p.start()
        return AppTest.from_function(_weekly).run(timeout=60)

    def __exit__(self, *a):
        for p in self.p:
            p.stop()


def _text(app):
    assert not app.exception, app.exception
    return " ".join(e.value for kind in (app.markdown, app.caption, app.warning, app.text) for e in kind)


def test_who_sees_what(store):
    s = _slate(str(store))
    ct.invite("ann@example.com", "Ann <b>*x*")
    ct.invite("ben@example.com", "Ben")
    g0, g1 = s.iloc[0].to_dict(), s.iloc[1].to_dict()
    sc.lock_pick(g0, "Houston", EARLY)
    sc.lock_pick(g0, "VCU", EARLY, "m1")

    with _As(str(store), None) as app:             # a visitor learns nothing before tip-off
        t = _text(app)
        assert "BOB: **" not in t and "Owner: **" not in t and "Draft saved" not in t
        assert not [b for b in app.button if b.key.startswith(("lock_", "draft_"))]
        assert "Family league" not in app.segmented_control[0].options and "example.com" not in t
    with _As(str(store), "stranger@example.com") as app:
        assert "isn't on the guest list" in _text(app)
        assert not [b for b in app.button if b.key.startswith(("lock_", "draft_"))]
    with _As(str(store), "ben@example.com") as app:   # Ben hasn't picked: only a count
        t = _text(app)
        assert "2 of the family locked this one" in t and "BOB: **" not in t and "Chief" not in t
        app.radio(key=f"pick_{g1['game_id']}").set_value("Kansas").run()
        app.button(key=f"lock_{g1['game_id']}").click().run()
        _text(app)
        assert sc.slate_picks("m2").user_pick.tolist() == ["Kansas"] and len(sc.slate_picks()) == 1
    with _As(str(store), "ann@example.com") as app:   # Ann has: she sees the others' picks
        t = _text(app)
        assert "Chief: **Houston**" in t and "BOB: **VCU**" in t and "BOB: **Kansas**" not in t
        assert "1 of the family locked this one" in t and "<b>*x*" not in t
        app = app.segmented_control[0].set_value("Family league").run()
        assert "example.com" not in _text(app) and not app.text_input      # no guest list for members
    ct.remove_member("m1")
    with _As(str(store), "ann@example.com") as app:   # taken off the list: out at once
        assert "isn't on the guest list" in _text(app)


def test_owner_runs_the_guest_list(store):
    _slate(str(store))
    with _As(str(store), "me@example.com") as app:
        app = app.segmented_control[0].set_value("Family league").run()
        assert "Nobody has been invited yet" in " ".join(i.value for i in app.info)
        app.text_input[0].set_value("ann@example.com")
        app.text_input[1].set_value("Ann")
        app = next(b for b in app.button if b.label == "Invite").click().run()
        assert "ann@example.com" in _text(app)
        app = app.button(key="remove_m1").click().run()
        assert "ann@example.com" not in _text(app) and not ct.load_members()["active"].any()


def test_family_brackets_wait_for_yours(both):
    soon = datetime.now(timezone.utc) + timedelta(hours=1)
    field = bc.load_field(2026)
    full = bc.fill_by_seed({}, field)
    ct.save_bracket(2027, full, soon, lock=True, player="m1")
    ct.save_bracket(2027, full, soon, player="m2")
    names, me = {"owner": "Me", "m1": "Ann", "m2": "Ben"}, lg.Player("owner", "Me", True)
    assert set(bracket_battle._family(2027, me, names, False)) == {"Ann"}     # Ben can still change his
    assert set(bracket_battle._family(2027, me, names, True)) == {"Ann", "Ben"}
    assert bracket_battle._family(2027, None, names, True) == {}


# ── Confidence points ───────────────────────────────────────────

@pytest.fixture
def points_on(monkeypatch):
    monkeypatch.setattr(sc, "CONFIDENCE_START", "2026-11-09")


def test_points_lock_once_a_week(both, points_on):
    a, b, c = _slate(str(both)).iloc[:3].to_dict("records")
    kw = dict(at=EARLY, size=5)
    with pytest.raises(ValueError, match="confidence points first"):
        sc.lock_pick(a, "Houston", **kw)
    for bad in (0, 6, 2.5):
        with pytest.raises(ValueError, match="1 to 5"):
            sc.lock_pick(a, "Houston", points=bad, **kw)
    sc.lock_pick(a, "Houston", points=5, **kw)
    with pytest.raises(ct.PointsUsed):
        sc.lock_pick(b, "Kansas", points=5, **kw)
    with pytest.raises(ct.PointsUsed):
        sc.save_draft(b, "Kansas", points=5, **kw)
    sc.lock_pick(b, "Kansas", points=5, player="m1", **kw)           # each player has their own
    sc.save_draft(b, "Kansas", points=3, **kw)
    sc.save_draft(c, "SMU", points=2, **kw)
    sc.save_draft(c, "SMU", points=3, **kw)                           # swaps with b
    held = lambda: sc.drafts().set_index("game_id").draft_points.to_dict()  # noqa: E731
    assert held() == {b["game_id"]: 2, c["game_id"]: 3}
    sc.lock_pick(b, "Kansas", points=3, **kw)                         # locking swaps too
    assert held() == {c["game_id"]: 2} and sc.used_points(a["slate_id"]) == {5, 3}
    assert sc.used_points(a["slate_id"], "m1") == {5}


def test_lock_all_drafts_needs_points(store, points_on):
    s = _slate(str(store))
    a, b = s.iloc[:2].to_dict("records")
    sc.save_draft(a, "Houston", EARLY, points=4, size=5)
    sc.save_draft(b, "Kansas", EARLY)                                 # no number yet: fine for a draft
    board = sc.game_board(s, sc.slate_picks(), at=EARLY, drafts_df=sc.drafts())
    with mock.patch.object(sc, "slate_size", lambda _: 5):
        n, errors = sc.lock_saved_drafts(board, EARLY)
    assert n == 1 and "confidence points first" in errors[0]
    assert sc.slate_picks().points.tolist() == [4]


def test_no_points_before_the_start(store):
    g = _slate(str(store)).iloc[0].to_dict()
    sc.lock_pick(g, "Houston", EARLY, points=7)
    assert sc.slate_picks().points.isna().all()


def test_bobs_rank_their_own_picks(store, points_on):
    s = _slate(str(store))
    s["model_prob_pick"] = [.6, .9, .55, .7, .6]
    bobs = pd.DataFrame({"game_id": s.game_id, "bob_b_pick": ["VCU", None, "SMU", None, "X"],
                         "bob_b_prob": [.8, None, .9, None, .5]}).reindex(columns=sc.BOBS_COLUMNS)
    p = sc.bob_points(s, bobs).set_index("game_id").loc[s.game_id]
    assert p["BOB"].tolist() == [3, 5, 1, 4, 2]            # the tie at 60% goes by game id
    assert p["BOB-B"].dropna().tolist() == [4, 5, 3]        # its three picks take the top numbers
    assert p["BOB-I"].isna().all()


def test_points_standings_and_recap(store, points_on):
    import recap
    s = _slate(str(store))
    ids = s.game_id.tolist()
    results = pd.DataFrame({"game_id": ids, "result_status": ["final"] * 4 + ["void"],
                            "result_winner": ["VCU", "Kansas", "SMU", "Louisville", None]})
    bobs = pd.DataFrame({"game_id": ids}).reindex(columns=sc.BOBS_COLUMNS)
    picks = pd.DataFrame([("owner", ids[0], "VCU", 1), ("owner", ids[1], "Kansas", 2),
                          ("owner", ids[2], "SMU", None), ("m1", ids[0], "VCU", 5),
                          ("m1", ids[3], "St. John's", 4)],
                         columns=["player", "game_id", "user_pick", "points"])
    who = {"owner": "Chief", "m1": "Ann 🏀"}
    r = recap.build(s.slate_id[0], s, results, bobs, picks, who, "2026-11-01")
    t = r["week"].set_index("Player")
    assert t.loc["Ann 🏀", ["Points", "Right"]].tolist() == [5, 1]
    assert t.loc["Chief", ["Points", "Right"]].tolist() == [3, 3]
    assert t.loc["Chief", "Weeks won"] == 0 and r["over"]
    straight = lg.standings(lg.finished_games(s, results, bobs, "2026-11-01"), picks, who)
    assert straight.iloc[0]["Player"] == "Chief" and "Points" not in straight
    assert r["best"]["names"] and r["worst"] == {**r["worst"], "names": ["Ann 🏀"], "pick": "St. John's"}
    assert recap.draw(r)[:8] == b"\x89PNG\r\n\x1a\n"
    assert recap.build("nope", s, results, bobs, picks, who, "2026-11-01") is None


def test_points_on_the_page(store, points_on):
    s = _slate(str(store))
    ct.invite("ann@example.com", "Ann")
    g0, g1 = s.iloc[0].to_dict(), s.iloc[1].to_dict()
    sc.lock_pick(g0, "Houston", EARLY, points=5, size=5)
    with _As(str(store), "ann@example.com") as app:
        def box(g):
            return next(b for b in app.selectbox if (b.key or "").startswith(f"points_{g['game_id']}"))
        lock = f"lock_{g0['game_id']}"
        assert "Houston** for" not in _text(app)                 # Ann hasn't locked: no peeking
        app.radio(key=f"pick_{g0['game_id']}").set_value("VCU").run()
        assert app.button(key=lock).disabled                     # a pick alone isn't enough
        box(g0).set_value(5).run()
        app.button(key=f"draft_{g0['game_id']}").click().run()
        assert "Draft saved: **VCU** for 5 points" in _text(app)
        app.radio(key=f"pick_{g1['game_id']}").set_value("Kansas").run()
        box(g1).set_value(5).run()                               # swap the 5 over to Kansas
        app.button(key=f"lock_{g1['game_id']}").click().run()
        _text(app)
    with _As(str(store), "ann@example.com") as app:
        assert box(g0).value is None and "5" not in box(g0).options      # Kansas has the 5
        app.radio(key=f"pick_{g0['game_id']}").set_value("VCU").run()
        box(g0).set_value(2).run()
        app.button(key=lock).click().run()
        t = _text(app)
        assert "You: **VCU** for 2 points" in t and "Owner" not in t and "Chief: **Houston** for 5 points" in t
        assert sc.slate_picks("m1").set_index("user_pick").points.to_dict() == {"Kansas": 5, "VCU": 2}

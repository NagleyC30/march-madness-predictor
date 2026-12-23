# test_site_data.py — the site's extras: daily data files, upset alerts, status
# line, badges and the what-if tool. No network.
#
#   python -m pytest test_site_data.py -q

import io
from datetime import date, datetime, timedelta, timezone
from urllib.error import HTTPError

import numpy as np
import pandas as pd
import pytest

import cbbd
import game_model as gm
import site_data as sd
import site_stats as x
from bob_b import availability as av
from bob_b import model_b as mb
from bob_pages import extras, predict, season

TODAY = date(2026, 12, 22)
same = lambda n: n          # noqa: E731 — a matcher that knows every name


def preview(home_id=90, away_id=286):
    side = {"overall": {"games": 14, "wins": 10, "losses": 4},
            "conference": {"games": 0, "wins": 0, "losses": 0},
            "shooting": {"buckets": [{"key": "at_rim", "fieldGoalPct": 65.06}]},
            "leaders": {"scorers": [{"name": "Al Guard", "pointsPerGame": 21.64}]}}
    return {"game": {"home": {"teamId": home_id, "rank": 5}, "away": {"teamId": away_id, "rank": None},
                     "venue": {"name": "Gym", "city": "Town", "state": "FL"}},
            "analysis": {"broadcasts": [{"name": "ACC Network"}], "home": side, "away": side,
                         "series": {"team1Wins": 8, "team2Wins": 12, "meetings": [
                             {"basketballDate": "2026-01-13", "team1Id": 90, "team2Id": 286,
                              "team1Score": 86, "team2Score": 94, "winnerId": 286}]}}}


def test_matchup_card_keeps_the_series_the_right_way_round():
    c = sd.matchup_card(preview(), "Florida St.", "Syracuse")
    assert c["series"] == {"home": 8, "away": 12}
    assert c["meetings"][0] == {"date": "2026-01-13", "winner": "Syracuse", "score": "94–86"}
    assert c["home"]["record"] == "10–4" and c["home"]["conf_record"] == ""
    assert c["home"]["poll_rank"] == 5 and c["home"]["at_rim_pct"] == 65.1
    flipped = sd.matchup_card(preview(286, 90), "Syracuse", "Florida St.")
    assert flipped["series"] == {"home": 12, "away": 8}


def test_matchup_card_survives_an_empty_preview():
    c = sd.matchup_card({}, "A", "B")
    assert c["series"] is None and c["meetings"] == [] and c["home"]["record"] == ""


def test_matchup_card_never_carries_the_betting_line():
    p = preview()
    p["analysis"]["market"] = {"spread": -7.5}
    assert "7.5" not in str(sd.matchup_card(p, "A", "B"))


def test_tables_skip_what_they_cannot_place():
    match = {"Duke": "Duke"}.get
    raw = [{"school": "Duke", "id": 1, "primaryColor": "00539B", "secondaryColor": "bad",
            "logos": ["https://x/cbb-logos-dark/64/1.png", "https://x/cbb-logos/64/1.png"]},
           {"school": "Tiny College", "id": 2}]
    t = sd.teams_table(raw, match)
    assert t.to_dict("records") == [{"team": "Duke", "cbbd_id": 1, "color": "#00539b",
                                     "logo": "https://x/cbb-logos/64/1.png", "color2": ""}]
    polls = sd.polls_table([
        {"pollType": "AP Top 25", "pollDate": "2026-12-14T0", "ranking": 1, "team": "Duke"},
        {"pollType": "AP Top 25", "pollDate": "2026-12-21T0", "ranking": 3, "team": "Duke"},
        {"pollType": "Coaches Poll", "pollDate": "2026-12-28T0", "ranking": 9, "team": "Duke"}], match)
    assert polls["rank"].tolist() == [3]                       # latest AP poll only


def test_tv_joins_channels_once():
    t = sd.tv_table([{"gameId": 1, "broadcasts": [{"broadcastName": "ESPN"}, {"broadcastName": "ESPN+"},
                                                  {"broadcastName": "ESPN"}]},
                     {"gameId": 2, "broadcasts": []}])
    assert t.to_dict("records") == [{"game_id": "cbbd:1", "tv": "ESPN / ESPN+"}]


def test_days_to_fetch_fills_gaps_and_rechecks_the_last_days():
    have = {"2026-12-01", "2026-12-03", "2026-12-04", "2026-12-05"}
    assert [d.day for d in sd.days_to_fetch(have, date(2026, 12, 1), date(2026, 12, 5))] == [2, 4, 5]


def test_one_broken_section_does_not_stop_the_rest(monkeypatch, tmp_path):
    def boom(c):
        raise cbbd.CBBDError("down")
    monkeypatch.setattr(sd, "SECTIONS", {"bad": boom, "good": lambda c: "fine"})
    monkeypatch.setattr(sd, "LIVE_DIR", str(tmp_path))
    monkeypatch.setenv("CBBD_API_KEY", "x")
    assert sd.run(TODAY) == ["bad"]
    assert "last_run_utc" in (tmp_path / "status.json").read_text()


@pytest.mark.parametrize("refusals,ok", [(1, True), (3, False)])
def test_a_burst_limit_is_waited_out(monkeypatch, refusals, ok):
    calls, waits = [], []

    def fake(req, timeout):
        calls.append(1)
        if len(calls) <= refusals:
            raise HTTPError(req.full_url, 429, "slow down", {"Retry-After": "7"}, None)
        return io.BytesIO(b"[1]")
    monkeypatch.setattr(cbbd, "urlopen", fake)
    monkeypatch.setattr(cbbd.time, "sleep", waits.append)
    if ok:
        assert cbbd.api_get("/x", {}, "k") == [1] and waits == [7]
    else:
        with pytest.raises(cbbd.CBBDError, match="429"):
            cbbd.api_get("/x", {}, "k")


# ── upset alerts ────────────────────────────────────────────────

def game(gid="g1", p=0.45, ml=(200, -240), status="pending", winner=None, **kw):
    return {"game_id": gid, "date": TODAY.isoformat(), "home": "Home", "away": "Away",
            "p_home": p, "p_home_b": p, "p_home_i": np.nan, "ml_home": ml[0], "ml_away": ml[1],
            "status": status, "winner": winner, "frozen_utc": "2026-12-22T12:01:00+00:00",
            "ratings_as_of": TODAY.isoformat(), **kw}


def test_upset_alert_needs_a_real_gap():
    a = x.upset_alerts(pd.DataFrame([game(), game("g2", p=0.35), game("g3", ml=(None, None))]))
    assert a["game_id"].tolist() == ["g1"]
    assert a.loc[0, "underdog"] == "Home" and a.loc[0, "won"] is None
    assert a.loc[0, "pickers"] == []


def test_upset_alert_away_underdog_and_record():
    a = x.upset_alerts(pd.DataFrame([
        game(p=0.4, ml=(-300, 250), status="final", winner="Away"),
        game("g2", p=0.4, ml=(-300, 250), status="final", winner="Home")]))
    assert a["underdog"].tolist() == ["Away", "Away"] and a.loc[0, "pickers"] == ["BOB", "BOB-B"]
    r = x.alert_record(a)
    assert (r["n"], r["won"]) == (2, 1) and r["market"] < r["systems"] == pytest.approx(1.2)


# ── status line ─────────────────────────────────────────────────

def test_status_line_states():
    df = pd.DataFrame([game()])
    level, text = x.status_line(df, TODAY)
    assert level == "ok" and "7:01 a.m." in text and "today's ratings" in text
    old = df.assign(ratings_as_of="2026-12-21")
    assert x.status_line(old, TODAY)[0] == "warn"
    none = df.iloc[0:0]
    assert x.status_line(none, TODAY, {"as_of": "2026-12-22"})[0] == "wait"
    assert x.status_line(none, TODAY, {"as_of": "2026-12-10"})[0] == "warn"
    assert x.status_line(none, TODAY, None)[0] == "warn"


# ── contest badges ──────────────────────────────────────────────

def board(results, state="final", sid="w1"):
    """results: (you right?, how many BOBs right) per game."""
    t0 = datetime(2026, 12, 1, tzinfo=timezone.utc)
    rows = []
    for i, (me, bobs) in enumerate(results):
        picks = ["W" if k < bobs else "L" for k in range(3)]
        rows.append({"slate_id": sid, "game_id": f"{sid}{i}", "lock_at": t0 + timedelta(hours=i),
                     "state": state, "winner": "W", "user_pick": "W" if me else "L",
                     "user_correct": me, **dict(zip(x.BOB_PICKS, picks))})
    return pd.DataFrame(rows)


def times(b, market=None):
    return {d["name"]: d["times"] for d in x.badges(b, market)}


def test_badges():
    b = board([(True, 0), (True, 3), (True, 1), (True, 2), (True, 3)])
    t = times(b, {"w10": "L", "w11": "W"})
    assert t == {"Upset caller": 1, "Beat all three BOBs": 1, "Heat check": 1,
                 "Week winner": 1, "Perfect week": 1}


def test_no_weekly_badge_for_a_week_with_a_missed_or_open_game():
    b = board([(True, 0)] * 6)
    for state in ("missed", "open", "picked"):
        b.loc[5, "state"] = state
        t = times(b)
        assert t["Perfect week"] == 0 and t["Week winner"] == 0
    b.loc[5, "state"] = "void"                     # postponed: doesn't count against you
    assert times(b)["Perfect week"] == 1


def test_streaks_and_an_empty_board():
    b = board([(True, 0), (True, 0), (False, 0), (True, 0)])
    assert x.streaks(b) == (1, 2)
    empty = b.iloc[0:0]
    assert x.streaks(empty) == (0, 0) and set(times(empty).values()) == {0}


# ── players + what-if ───────────────────────────────────────────

def box_rows():
    rows = []
    for g in range(5):
        for aid, name, mins, gs in ((1, "Star Player", 30, 20), (2, "Role Player", 20, 5),
                                    (3, "Bench Player", 4, 1)):
            if aid == 1 and g >= 3:
                continue                                     # the star misses the last two
            rows.append({"season": 2027, "date": f"2026-12-0{g + 1}", "game_id": f"g{g}", "team": "T",
                         "athlete_id": aid, "name": name, "minutes": mins, "game_score": gs})
    return pd.DataFrame(rows)


def test_rotation_agrees_with_the_model_features():
    box = box_rows()
    r = av.rotation(box).set_index("name")
    assert set(r.index) == {"Star Player", "Role Player"}          # bench: under 10 minutes
    assert r.at["Star Player", "games_missed"] == 2 and r.at["Star Player", "counted"]
    state = av.next_game_state(av.availability_table(box)).iloc[0]
    out = r[r["counted"]]
    assert out["min_share"].sum() == pytest.approx(state["MISS_MIN"], abs=1e-3)
    assert out["prod_share"].sum() == pytest.approx(state["MISS_PROD"], abs=1e-3)


def test_missing_players_flips_the_away_teams_odds():
    g = pd.DataFrame([game(p=0.7, home_missing=None, away_missing="Jo O'Neal Jr. (2)")])
    m = x.missing_players(g, pd.DataFrame([{"team": "Away", "name": "Jo O'Neal Jr.", "mpg": 30.0,
                                            "prod_share": 0.2}]))
    r = m.iloc[0]
    assert (r["player"], r["missed"], r["share"]) == ("Jo O'Neal Jr.", 2, 0.2)
    assert r["p_bob"] == pytest.approx(0.3)


def test_what_if_matches_bob_b_and_moves_the_right_way():
    art = mb.load_model_b()
    r = gm.load_ratings().query("YEAR == 2027")
    a, b = r.nlargest(2, "barthag")["TEAM"]
    none, star = [0] * 4, [0.16, 0.2, 0.2, 1]
    p = {loc: predict.what_if_prob(art, r, a, b, loc, none, none) for loc in "ANB"}
    assert p["A"] > p["N"] > p["B"]
    assert predict.what_if_prob(art, r, a, b, "B", none, none) == pytest.approx(
        1 - predict.what_if_prob(art, r, b, a, "A", none, none))
    assert predict.what_if_prob(art, r, a, b, "A", star, none) < p["A"]
    assert predict.what_if_prob(art, r, a, b, "A", none, star) >= p["A"]


# ── display ─────────────────────────────────────────────────────

def test_logo_markup_is_escaped(monkeypatch):
    monkeypatch.setattr(extras, "logos", lambda: {"T": "https://x/'onerror='alert(1)"})
    assert "'onerror=" not in extras.logo_img("T") and extras.logo_img("Nobody") == ""


def test_chart_colours_never_match_or_vanish(monkeypatch):
    t = pd.DataFrame({"team": ["A", "B", "C"], "color": ["#990000", "#990005", "#ffffff"],
                      "color2": ["#000000", "#ffffff", None]})
    monkeypatch.setattr(extras, "table", lambda n: t)
    first, second = extras.pair_colors("A", "B")
    assert first == "#990000" and second not in ("#990005", "#ffffff")
    assert extras.pair_colors("C", "A")[0] == "#E8590C"


def test_home_page_never_leaks_a_blind_contest_pick(monkeypatch):
    """Upset alerts and the missing-player list skip games still hidden."""
    shown = []
    for name in ("dataframe", "caption", "subheader"):
        monkeypatch.setattr(season.st, name, lambda *a, **k: shown.append(a))
    df = pd.DataFrame([game()])
    season._upset_alerts(df, TODAY, hidden={"g1"})
    assert not any(isinstance(a[0], pd.DataFrame) for a in shown)
    season._upset_alerts(df, TODAY, hidden=set())
    assert any(isinstance(a[0], pd.DataFrame) for a in shown)

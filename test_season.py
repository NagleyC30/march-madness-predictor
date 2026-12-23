# test_season.py — season_stats + the This Season page on a synthetic season.
# The season is built with the real freeze()/settle() code: fake schedules,
# the committed 2027 ratings and model, outcomes drawn from BOB's own
# probabilities (so the numbers look like a real season).
#
#   python -m pytest test_season.py -q

from datetime import date, datetime, timedelta, timezone
from unittest import mock

import numpy as np
import pandas as pd

import bob_daily as bd
import cbbd
import game_model as gm
import season_stats as ss

UTC = timezone.utc


def synthetic_season(start=date(2026, 11, 3), days=21, per_day=20, seed=7,
                     today=None):
    """Predictions frame for `days` days from `start`; games before `today`
    are settled, today's are pending."""
    rng = np.random.default_rng(seed)
    art = gm.load_model()
    model, feats = art["model"], art["meta"]["features"]
    ratings = gm.load_ratings().query("YEAR == 2027").reset_index(drop=True)
    teams = ratings["TEAM"].tolist()
    today = today or start + timedelta(days=days - 1)
    store = bd.load_predictions(2027, path="/nonexistent.csv")
    gid = 0
    for i in range(days):
        d = start + timedelta(days=i)
        raw, lines = [], []
        for _ in range(per_day):
            gid += 1
            h, a = rng.choice(teams, 2, replace=False)
            tip = datetime(d.year, d.month, d.day, 23, 0, tzinfo=UTC)
            raw.append({"id": gid, "season": 2027, "startDate": tip.isoformat(),
                        "homeTeam": h, "awayTeam": a, "status": "scheduled",
                        "neutralSite": bool(rng.random() < 0.1),
                        "conferenceGame": bool(rng.random() < 0.3)})
            if rng.random() < 0.7:
                sp = float(np.round(rng.normal(-3, 8) * 2) / 2)
                lines.append({"gameId": gid, "lines": [{"provider": "consensus",
                                                        "spread": sp}]})
        g = cbbd.TeamMatcher(teams).map_games(cbbd.normalize_games(raw))
        store, _ = bd.freeze(store, g, cbbd.normalize_lines(lines), ratings, model,
                             feats, datetime(d.year, d.month, d.day, 12, tzinfo=UTC), d.isoformat())
        if d < today:
            p = store.set_index("game_id").loc[g["game_id"], "p_home"].to_numpy(float)
            home_win = rng.random(len(p)) < p
            for r, hw in zip(raw, home_win):
                r["status"] = "final"
                r["homePoints"], r["awayPoints"] = (75, 68) if hw else (66, 71)
            done = cbbd.normalize_games(raw)
            store, _, _ = bd.settle(store, done, None, d + timedelta(days=1),
                                    datetime(d.year, d.month, d.day, 12, tzinfo=UTC) + timedelta(days=1))
    return store


def test_stats_on_synthetic_season():
    df = synthetic_season()
    rec = ss.record(df).set_index("method")
    assert rec.loc["BOB", "n"] == 400                       # 20 days settled
    assert 0.55 < rec.loc["BOB", "accuracy"] < 0.9
    assert 0 < rec.loc["Betting favorite", "n"] < 400
    p = ss.prob_scores(df)
    assert 0.1 < p["brier"] < 0.25
    wk = ss.by_week(df)
    assert set(wk["method"]) == set(ss.METHODS)
    cal = ss.calibration(df)
    assert cal["n"].sum() == 400
    assert len(ss.by_type(df)) >= 2


def _page():
    from bob_pages import season
    season.render()


def test_season_page_renders_with_data(tmp_path):
    from streamlit.testing.v1 import AppTest
    today = date(2026, 11, 23)
    df = synthetic_season(today=today)
    bd.save_predictions(df, 2027, path=str(tmp_path / "predictions_2027.csv"))

    class FakeDT(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 11, 23, 15, 0, tzinfo=UTC).astimezone(tz)

    with mock.patch.object(bd, "SEASON_DIR", str(tmp_path)), \
            mock.patch("bob_pages.season.datetime", FakeDT), \
            mock.patch("slate_contest.load_slates", lambda *a, **k: pd.DataFrame()):
        app = AppTest.from_function(_page)
        app.run(timeout=120)
        assert not app.exception, app.exception
        cards = " ".join(m.value for m in app.markdown)
        assert all(f"**{s}**" in cards for s in ss.SYSTEMS)
        assert [m.label for m in app.metric].count("Record") == 3
        assert any("Today's games" in s.value for s in app.subheader)
        assert len(app.dataframe) >= 2                    # today + recent results

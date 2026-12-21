# research/upset_signals.py — does anything predict MARKET upsets?
#
# The betting market already beats every BOB model, and BOB's picks against the
# market are right less than half the time. So the question here is narrower:
# given the market's own probability, does rest, travel or a team's variance
# profile tell you the favorite is more (or less) likely to lose than priced?
#
# Method (same as the brainstorm test): a small walk-forward logistic model
# starts from the market's log-odds, then adds one group of signals at a time.
# Score = out-of-sample log loss in bits/game vs the re-fitted market. A group
# has to add real bits on top of "market only (recalibrated)", which already
# captures the favorite-longshot bias, before it is worth anything.
#
# Signals (all point-in-time: only games before the one being predicted):
#   REST/TRAVEL  days since last game, back-to-backs, games in the last 7 days,
#                distance travelled to the venue, time-zone shift, road-trip
#                length. Venues geocoded offline (geonamescache), state centre
#                as fallback.
#   VARIANCE     season-to-date 3-point attempt rate, pace, turnover rate, free-
#                throw rate and the SD of the team's scoring margin, shrunk
#                toward the league average early in the season. Tested both as
#                home-minus-away diffs and as interactions with the market
#                log-odds (more variance should pull a game toward 50/50).
#
# Data: CBBD /games (by month) and /games/teams (by half month), /teams per
# season: ~250 calls for 2015-2026, cached in data/upset/.
#
# Usage:
#   python -m research.upset_signals fetch 2015 2026
#   python -m research.upset_signals test         # -> data/upset/results.csv

import os
import sys
from datetime import date, timedelta

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import cbbd
import game_model as gm
from bob_i import compare as cmp
from bob_i import info
from bob_i import policy as pol

DIR = os.path.join("data", "upset")
GAMES = os.path.join(DIR, "cbbd_games.csv.gz")
STATS = os.path.join(DIR, "cbbd_team_games.csv.gz")
TEAMS = os.path.join(DIR, "cbbd_teams.csv.gz")
RESULTS = os.path.join(DIR, "results.csv")
KEY = cmp.KEY
SHRINK_K = 5          # pseudo-games of league average in season-to-date stats


# ──────────────────────────────────────────────────────────────
# FETCH
# ──────────────────────────────────────────────────────────────

def _spans(season, days):
    d, end = date(season - 1, 11, 1), date(season, 4, 15)
    while d <= end:
        e = min(d + timedelta(days=days - 1), end)
        yield d, e
        d = e + timedelta(days=1)


def _games_rows(raw):
    out = []
    for g in raw:
        start = cbbd._parse_start(g.get("startDate"))
        if start is None or g.get("homeTeam") is None:
            continue
        out.append({"game_id": g.get("id"), "season": g.get("season"),
                    "date": start.astimezone(cbbd.ET).date().isoformat(),
                    "home": g.get("homeTeam"), "away": g.get("awayTeam"),
                    "neutral": bool(g.get("neutralSite")),
                    "city": g.get("city"), "state": g.get("state"),
                    "home_pts": g.get("homePoints"), "away_pts": g.get("awayPoints")})
    return out


def _dig(d, *keys):
    for k in keys:
        d = (d or {}).get(k)
    return d


def _stat_rows(raw):
    out = []
    for t in raw:
        s, o = t.get("teamStats") or {}, t.get("opponentStats") or {}
        start = cbbd._parse_start(t.get("startDate"))
        if start is None or not s:
            continue
        g = _dig
        out.append({
            "game_id": t.get("gameId"), "season": t.get("season"),
            "date": start.astimezone(cbbd.ET).date().isoformat(),
            "team": t.get("team"), "opponent": t.get("opponent"),
            "poss": s.get("possessions"),
            "fga": g(s, "fieldGoals", "attempted"), "fg3a": g(s, "threePointFieldGoals", "attempted"),
            "fta": g(s, "freeThrows", "attempted"), "tov": g(s, "turnovers", "total"),
            "pts": g(s, "points", "total"), "opp_pts": g(o, "points", "total"),
        })
    return out


def fetch(seasons, key=None):
    key = key or cbbd.get_key()
    os.makedirs(DIR, exist_ok=True)
    games, stats, teams = [], [], []
    for s in seasons:
        n0, n1 = len(games), len(stats)
        for lo, hi in _spans(s, 31):
            raw = cbbd.api_get("/games", cbbd._range_params(lo, hi), key)
            if len(raw) >= 3000:
                print(f"  [warn] /games {lo} hit the 3,000 cap", flush=True)
            games += _games_rows(raw)
        for lo, hi in _spans(s, 15):
            raw = cbbd.api_get("/games/teams", cbbd._range_params(lo, hi), key)
            if len(raw) >= 3000:
                print(f"  [warn] /games/teams {lo} hit the 3,000 cap", flush=True)
            stats += _stat_rows(raw)
        for t in cbbd.api_get("/teams", {"season": s}, key):
            teams.append({"season": s, "team": t.get("school"),
                          "city": t.get("currentCity"), "state": t.get("currentState")})
        print(f"  {s}: {len(games) - n0:,} games, {len(stats) - n1:,} team-games", flush=True)
    pd.DataFrame(games).drop_duplicates("game_id").to_csv(GAMES, index=False)
    pd.DataFrame(stats).drop_duplicates(["game_id", "team"]).to_csv(STATS, index=False)
    pd.DataFrame(teams).to_csv(TEAMS, index=False)


# ──────────────────────────────────────────────────────────────
# FEATURES (per team, per game date; CBBD names until the end)
# ──────────────────────────────────────────────────────────────

def _geocoder():
    import geonamescache
    us = [c for c in geonamescache.GeonamesCache().get_cities().values()
          if c["countrycode"] == "US"]
    by_city = {}
    for c in sorted(us, key=lambda c: -c["population"]):
        by_city.setdefault((c["name"].lower(), c["admin1code"]), (c["latitude"], c["longitude"]))
    st = pd.DataFrame([(c["admin1code"], c["latitude"], c["longitude"]) for c in us],
                      columns=["s", "lat", "lon"]).groupby("s").mean()
    by_state = {s: (r.lat, r.lon) for s, r in st.iterrows()}

    def geo(city, state):
        if isinstance(city, str) and isinstance(state, str):
            hit = by_city.get((city.lower(), state))
            if hit:
                return hit
        return by_state.get(state, (np.nan, np.nan)) if isinstance(state, str) else (np.nan, np.nan)
    return geo


def _km(lat1, lon1, lat2, lon2):
    p = np.pi / 180
    a = (np.sin((lat2 - lat1) * p / 2) ** 2
         + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2)
    return 12742 * np.arcsin(np.sqrt(a))


def rest_travel(games, teams):
    """One row per (team, game): rest, load, distance, time-zone shift, road streak."""
    geo = _geocoder()
    home = {(r.season, r.team): geo(r.city, r.state) for r in teams.itertuples()}
    g = games.copy()
    vc = [geo(c, s) for c, s in zip(g["city"], g["state"])]
    g["vlat"], g["vlon"] = [v[0] for v in vc], [v[1] for v in vc]
    # no venue on file: a true home game is at the home team's place
    for side in ("lat", "lon"):
        i = 0 if side == "lat" else 1
        fill = [home.get((s, h), (np.nan, np.nan))[i] for s, h in zip(g["season"], g["home"])]
        g[f"v{side}"] = g[f"v{side}"].fillna(pd.Series(fill, index=g.index).where(~g["neutral"]))
    rows = []
    for side, other in (("home", "away"), ("away", "home")):
        t = g[["game_id", "season", "date", "neutral", "vlat", "vlon", side]].rename(columns={side: "team"})
        t["at_home"] = (side == "home") & ~g["neutral"]
        rows.append(t)
    t = pd.concat(rows, ignore_index=True)
    hc = np.array([home.get((s, x), (np.nan, np.nan)) for s, x in zip(t["season"], t["team"])])
    t["dist_km"] = _km(hc[:, 0], hc[:, 1], t["vlat"].to_numpy(float), t["vlon"].to_numpy(float))
    t.loc[t["at_home"], "dist_km"] = 0.0
    t["tz_shift"] = (t["vlon"] - hc[:, 1]) / 15.0          # + = travelled east, hours
    t.loc[t["at_home"], "tz_shift"] = 0.0
    t = t.sort_values(["team", "season", "date"])
    d = pd.to_datetime(t["date"])
    grp = t.groupby(["team", "season"])
    t["rest"] = (d - d.groupby([t["team"], t["season"]]).shift(1)).dt.days.fillna(14).clip(0, 14)
    t["load7"] = grp["date"].transform(
        lambda s: pd.Series(1, index=pd.to_datetime(s)).rolling("7D").sum().shift(1).fillna(0).to_numpy())
    road = (~t["at_home"]).astype(int)
    t["road_streak"] = road.groupby([t["team"], t["season"]]).transform(
        lambda r: r.groupby((r != r.shift()).cumsum()).cumcount().where(r == 1, 0).shift(1).fillna(0)
    ).clip(0, 5)
    return t[["team", "season", "date", "rest", "load7", "dist_km", "tz_shift", "road_streak"]]


def variance_profile(stats):
    """Season-to-date style per (team, game), from games BEFORE it, shrunk
    toward the league average with SHRINK_K pseudo-games."""
    s = stats.dropna(subset=["poss", "fga", "pts", "opp_pts"]).copy()
    s = s[(s["fga"] > 0) & (s["poss"] > 0)]
    s["fg3r"] = s["fg3a"] / s["fga"]
    s["ftr"] = s["fta"] / s["fga"]
    s["tovr"] = s["tov"] / s["poss"]
    s["margin"] = s["pts"] - s["opp_pts"]
    s = s.sort_values(["team", "season", "date", "game_id"])
    out = s[["team", "season", "date"]].copy()
    grp = s.groupby(["team", "season"])
    n = grp.cumcount()                       # games before this one
    for c in ["fg3r", "ftr", "tovr", "poss"]:
        prior = grp[c].transform(lambda x: x.shift(1).expanding().mean())
        league = s.groupby("season")[c].transform("mean")
        out[c] = (prior.fillna(0) * n + league * SHRINK_K) / (n + SHRINK_K)
    msd = grp["margin"].transform(lambda x: x.shift(1).expanding().std())
    lsd = s.groupby("season")["margin"].transform("std")
    out["margin_sd"] = (msd.fillna(lsd) * n + lsd * SHRINK_K) / (n + SHRINK_K)
    return out


def team_day_table():
    games = pd.read_csv(GAMES)
    stats = pd.read_csv(STATS)
    teams = pd.read_csv(TEAMS)
    rt = rest_travel(games, teams)
    vp = variance_profile(stats)
    t = rt.merge(vp, on=["team", "season", "date"], how="outer")
    t = t.drop_duplicates(["team", "date"])
    m = cbbd.TeamMatcher(gm.load_ratings()["TEAM"].unique(), cbbd.load_alias_file())
    t["TEAM"] = [m.match(x) for x in t["team"]]
    return t[t["TEAM"].notna()].drop_duplicates(["TEAM", "date"])


# ──────────────────────────────────────────────────────────────
# TEST
# ──────────────────────────────────────────────────────────────

REST = ["REST_DIFF", "B2B_DIFF", "LOAD7_DIFF", "TRAVEL_DIFF", "TZ_DIFF", "ROAD_DIFF"]
VAR_DIFF = ["FG3R_DIFF", "PACE_DIFF", "TOVR_DIFF", "FTR_DIFF", "MSD_DIFF"]
VAR_X = ["L_x_FG3R", "L_x_PACE", "L_x_MSD", "L_x_TOVR", "L_x_DOG_FG3R", "L_x_DOG_MSD"]


def build_rows():
    df = cmp.load_backtest()
    d = df[df["P_MKT"].notna()].copy()
    t = team_day_table()
    cols = ["rest", "load7", "dist_km", "tz_shift", "road_streak",
            "fg3r", "ftr", "tovr", "poss", "margin_sd"]
    side = lambda s: t[["TEAM", "date"] + cols].rename(  # noqa: E731
        columns={"TEAM": s, "date": "DATE", **{c: f"{c}_{s[0]}" for c in cols}})
    d = d.merge(side("HOME"), on=["DATE", "HOME"], how="inner") \
         .merge(side("AWAY"), on=["DATE", "AWAY"], how="inner")
    lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))  # noqa: E731
    d["L_MKT"] = lg(d["P_MKT"])
    d["L_ABS"] = d["L_MKT"].abs()
    d["REST_DIFF"] = d["rest_H"].clip(0, 7) - d["rest_A"].clip(0, 7)
    d["B2B_DIFF"] = (d["rest_H"] <= 1).astype(int) - (d["rest_A"] <= 1).astype(int)
    d["LOAD7_DIFF"] = d["load7_H"] - d["load7_A"]
    d["TRAVEL_DIFF"] = (d["dist_km_H"].fillna(0) - d["dist_km_A"].fillna(0)) / 1000
    d["TZ_DIFF"] = d["tz_shift_H"].fillna(0).abs() - d["tz_shift_A"].fillna(0).abs()
    d["ROAD_DIFF"] = d["road_streak_H"] - d["road_streak_A"]
    d["FG3R_DIFF"] = d["fg3r_H"] - d["fg3r_A"]
    d["PACE_DIFF"] = d["poss_H"] - d["poss_A"]
    d["TOVR_DIFF"] = d["tovr_H"] - d["tovr_A"]
    d["FTR_DIFF"] = d["ftr_H"] - d["ftr_A"]
    d["MSD_DIFF"] = d["margin_sd_H"] - d["margin_sd_A"]
    fav_home = d["P_MKT"] >= 0.5
    dog = lambda c: np.where(fav_home, d[f"{c}_A"], d[f"{c}_H"])  # noqa: E731
    fav = lambda c: np.where(fav_home, d[f"{c}_H"], d[f"{c}_A"])  # noqa: E731
    d["L_x_FG3R"] = d["L_MKT"] * (d["fg3r_H"] + d["fg3r_A"])
    d["L_x_PACE"] = d["L_MKT"] * (d["poss_H"] + d["poss_A"])
    d["L_x_MSD"] = d["L_MKT"] * (d["margin_sd_H"] + d["margin_sd_A"])
    d["L_x_TOVR"] = d["L_MKT"] * (d["tovr_H"] + d["tovr_A"])
    d["L_x_DOG_FG3R"] = d["L_MKT"] * (dog("fg3r") - fav("fg3r"))
    d["L_x_DOG_MSD"] = d["L_MKT"] * dog("margin_sd")
    return d.dropna(subset=REST + VAR_DIFF + VAR_X)


SETS = {
    "market only (recalibrated)": ["L_MKT", "L_ABS"],
    "+ rest / travel": ["L_MKT", "L_ABS"] + REST,
    "+ variance (diffs)": ["L_MKT", "L_ABS"] + VAR_DIFF,
    "+ variance (x market: pulls toward 50/50?)": ["L_MKT", "L_ABS"] + VAR_X,
    "+ rest/travel + variance": ["L_MKT", "L_ABS"] + REST + VAR_DIFF + VAR_X,
}


def walk_forward(d, cols, first_test):
    ps = []
    for y in sorted(d["YEAR"].unique()):
        if y < first_test:
            continue
        tr, te = d[d["YEAR"] < y], d[d["YEAR"] == y]
        mu, sd = tr[cols].mean(), tr[cols].std().replace(0, 1)
        m = LogisticRegression(C=1.0, max_iter=2000).fit((tr[cols] - mu) / sd, tr[gm.TARGET])
        ps.append(pd.Series(m.predict_proba((te[cols] - mu) / sd)[:, 1], index=te.index))
    return pd.concat(ps)


def test():
    d = build_rows()
    yrs = sorted(d["YEAR"].unique())
    first = yrs[2]
    te = d[d["YEAR"] >= first]
    y = te[gm.TARGET]
    raw = info.log_loss_bits(te["P_MKT"], y).mean()
    print(f"{len(d):,} games with a clean line and both teams' signals; "
          f"testing {first}-{yrs[-1]} ({len(te):,} games). Market as-is {raw:.4f} bits/game\n")
    rows, preds = [], {}
    for name, cols in SETS.items():
        p = walk_forward(d, cols, first).loc[te.index]
        preds[name] = p
        bits = info.log_loss_bits(p, y).mean()
        flip = (p >= 0.5) != (te["P_MKT"] >= 0.5)
        flip_right = ((p[flip] >= 0.5) == (y[flip] == 1)).mean() if flip.any() else np.nan
        r = {"signals": name, "games": len(te), "bits": bits, "gain_vs_market": raw - bits,
             "acc": ((p >= 0.5) == (y == 1)).mean(), "flips": int(flip.sum()),
             "flip_right": flip_right}
        for lo, hi in ((first, 2021), (2022, yrs[-1])):
            sub = te[te["YEAR"].between(lo, hi)]
            b = pol.bets(p.loc[sub.index], sub["P_MKT"], sub["ML_HOME"], sub["ML_AWAY"],
                         sub[gm.TARGET], "gap", 0.03)
            rr = pol.roi(b)
            r[f"bets_{lo}_{hi}"], r[f"roi_{lo}_{hi}"] = rr["bets"], rr["roi"]
        rows.append(r)
    res = pd.DataFrame(rows)
    base = res.loc[0, "bits"]
    res["gain_vs_recalibrated"] = base - res["bits"]
    res.to_csv(RESULTS, index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(res.round(4).to_string(index=False))

    # Coefficients of the full model on all seasons, for interpretation.
    cols = SETS["+ rest/travel + variance"]
    mu, sd = d[cols].mean(), d[cols].std().replace(0, 1)
    m = LogisticRegression(C=1.0, max_iter=2000).fit((d[cols] - mu) / sd, d[gm.TARGET])
    coef = pd.Series(m.coef_[0], index=cols).round(4)
    print("\nStandardized coefficients (all seasons):")
    print(coef.to_string())
    return res, d


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "fetch":
        nums = [int(a) for a in sys.argv[2:]] or [2015, 2026]
        fetch(list(range(nums[0], nums[-1] + 1)))
    elif cmd == "test":
        test()
    else:
        print("Usage: python -m research.upset_signals fetch 2015 2026 | test")

# bob_b/availability.py — who's probably missing, from box scores alone.
#
# The idea: Barttorvik's ratings describe a team as it has played. When a key
# player goes down, the ratings only catch up slowly (one game at a time, mixed
# in with everything before). BOB-B adds a few numbers that say "this team is
# missing X% of its minutes / production right now".
#
# Inference rule (point-in-time: only games BEFORE the one being predicted):
#   - A ROTATION player has played >= MIN_GP of his team's games this season
#     and averages >= MIN_MPG minutes when he plays.
#   - He's ABSENT if he didn't play in his team's most recent game(s).
#   - His STREAK is how many of the team's most recent games he's missed in a
#     row. Absences longer than MAX_STREAK are dropped: by then the ratings have
#     mostly absorbed them (or he's gone for the season / transferred).
#
# Per team, per game, the features are:
#   MISS_MIN    sum of absent rotation players' minutes share (avg mpg / 200)
#   MISS_PROD   sum of their production share (gameScore/game / team's)
#   FRESH_PROD  MISS_PROD for absences of <= FRESH_STREAK games only (the ones
#               the ratings have had least time to absorb)
#   N_MISS      count of absent rotation players
#
# Known blind spots (why BOB-B still wants a manual override for live use):
#   - A player who is out for the FIRST time today is invisible until he
#     misses a game.
#   - A player returning today still looks absent.
#   - Rest / suspension / blowout DNPs look like injuries.
# The model learns how much these noisy signals are worth; the backtest decides
# whether they're worth anything at all.

import numpy as np
import pandas as pd

MIN_GP = 3
MIN_MPG = 10.0
MAX_STREAK = 8
FRESH_STREAK = 2
TEAM_MINUTES = 200.0      # 5 players x 40 minutes (OT ignored)

FEATURES = ["MISS_MIN", "MISS_PROD", "FRESH_PROD", "N_MISS"]
KEY = ["season", "team", "date"]


def _team_rows(tg):
    """One team-season's player-game rows -> one feature row per team game,
    plus a trailing 'next game' row (date=None) for live predictions."""
    # Plain tuples, not pandas, inside the loop: ~10x faster, same numbers.
    games = tg[["game_id", "date"]].drop_duplicates("game_id").sort_values(["date", "game_id"])
    played = tg[tg["minutes"] > 0]
    by_game = {}
    for gid, *line in zip(played["game_id"].tolist(), played["athlete_id"].tolist(),
                          played["name"].tolist(), played["minutes"].tolist(),
                          played["game_score"].tolist()):
        by_game.setdefault(gid, []).append(line)

    stats = {}            # athlete_id -> [gp, minutes, game_score, last_idx, name]
    team_gs = 0.0
    out = []
    order = list(games.itertuples(index=False)) + [None]
    for k, g in enumerate(order):
        # 1) features from games 0..k-1
        miss_min = miss_prod = fresh = 0.0
        n_miss, missing = 0, []
        team_gs_pg = team_gs / k if k else 0.0
        for aid, (gp, mins, gs, last, name) in stats.items():
            if gp < MIN_GP or mins / gp < MIN_MPG:
                continue
            streak = (k - 1) - last
            if streak < 1 or streak > MAX_STREAK:
                continue
            m_share = (mins / gp) / TEAM_MINUTES
            p_share = (max(gs, 0.0) / gp) / team_gs_pg if team_gs_pg > 0 else 0.0
            miss_min += m_share
            miss_prod += p_share
            if streak <= FRESH_STREAK:
                fresh += p_share
            n_miss += 1
            missing.append(f"{name} ({streak})")
        out.append({
            "date": None if g is None else g.date,
            "game_id": None if g is None else g.game_id,
            "team_game": k,
            "MISS_MIN": round(miss_min, 4), "MISS_PROD": round(miss_prod, 4),
            "FRESH_PROD": round(fresh, 4), "N_MISS": n_miss,
            "missing": "; ".join(missing),
        })
        if g is None:
            break
        # 2) fold game k into the running totals
        grp = by_game.get(g.game_id)
        if grp is None:
            continue
        team_gs += sum(gs for *_, gs in grp if gs > 0)       # skips NaN, like pandas
        for aid, name, minutes, gs in grp:
            s = stats.setdefault(aid, [0, 0.0, 0.0, -1, name])
            s[0] += 1
            s[1] += minutes
            s[2] += gs
            s[3] = k
    return out


def availability_table(box):
    """Player-game rows (box_scores.BOX_COLUMNS) -> one row per (season, team,
    game) with FEATURES, each computed only from that team's earlier games.
    Each team-season also gets a final row with date=NaN: its state going into
    its NEXT game, which is what the live job uses."""
    if box.empty:
        return pd.DataFrame(columns=KEY + ["game_id", "team_game"] + FEATURES + ["missing"])
    parts = []
    for (season, team), tg in box.groupby(["season", "team"], sort=False):
        parts.extend({"season": season, "team": team, **row} for row in _team_rows(tg))
    out = pd.DataFrame(parts)
    return out[KEY + ["game_id", "team_game"] + FEATURES + ["missing"]]


def next_game_state(table):
    """The trailing date=NaN row per team: availability going into the next
    game. Indexed by (season, team)."""
    return table[table["date"].isna()].set_index(["season", "team"])


def rotation(box):
    """Every rotation player this season and what he's worth, by the same rules
    as the features above: one row per (team, athlete_id) with name, games, mpg,
    min_share, prod_share, games_missed (in a row, 0 = played last time) and
    counted (is his absence in the team's MISS_* features right now?)."""
    cols = ["team", "athlete_id", "name", "games", "mpg", "min_share", "prod_share",
            "games_missed", "counted"]
    rows = []
    for team, tg in box.groupby("team", sort=False):
        order = tg[["game_id", "date"]].drop_duplicates("game_id") \
            .sort_values(["date", "game_id"])["game_id"].tolist()
        idx = {g: k for k, g in enumerate(order)}
        played = tg[tg["minutes"] > 0]
        team_gs = played["game_score"].clip(lower=0).sum() / max(len(order), 1)
        for aid, p in played.groupby("athlete_id", sort=False):
            gp, mpg = len(p), p["minutes"].mean()
            if gp < MIN_GP or mpg < MIN_MPG:
                continue
            missed = len(order) - 1 - max(idx[g] for g in p["game_id"])
            gs = max(p["game_score"].sum(), 0.0) / gp
            rows.append([team, aid, p["name"].iloc[-1], gp, round(mpg, 1),
                         round(mpg / TEAM_MINUTES, 4),
                         round(gs / team_gs, 4) if team_gs > 0 else 0.0,
                         missed, 1 <= missed <= MAX_STREAK])
    return pd.DataFrame(rows, columns=cols)


def apply_overrides(state, overrides, box):
    """Live only: adjust next-game availability with hand-entered news.

    overrides: rows of (team, athlete_id or name, status) with status
    'out' (force absent) or 'available' (force present). Shares come from the
    player's season box line. Returns (state copy, list of applied notes).

    Overrides are NEVER used in the backtest (there's no history of them), so a
    prediction that used one is flagged and scored separately.
    """
    st = state.copy()
    notes = []
    if overrides is None or overrides.empty:
        return st, notes
    played = box[box["minutes"] > 0]
    for o in overrides.to_dict("records"):
        team = o["team"]
        sel = played[(played["team"] == team)
                     & ((played["athlete_id"].astype(str) == str(o.get("athlete_id", "")))
                        | (played["name"] == o.get("name")))]
        if sel.empty or not any(st.index.get_level_values("team") == team):
            notes.append(f"skip {team}/{o.get('name')}: not found")
            continue
        idx = st.index[st.index.get_level_values("team") == team][0]
        tm = played[played["team"] == team]
        n_games = tm["game_id"].nunique()
        gp = sel["game_id"].nunique()
        m_share = sel["minutes"].sum() / gp / TEAM_MINUTES
        team_gs_pg = tm["game_score"].clip(lower=0).sum() / max(n_games, 1)
        p_share = (max(sel["game_score"].sum(), 0) / gp) / team_gs_pg if team_gs_pg else 0.0
        already = str(sel["name"].iloc[0]) in str(st.at[idx, "missing"])
        sign = {"out": 1, "available": -1}.get(str(o["status"]).lower(), 0)
        if sign == 0 or (sign == 1 and already) or (sign == -1 and not already):
            continue
        st.at[idx, "MISS_MIN"] = max(0.0, st.at[idx, "MISS_MIN"] + sign * m_share)
        st.at[idx, "MISS_PROD"] = max(0.0, st.at[idx, "MISS_PROD"] + sign * p_share)
        st.at[idx, "FRESH_PROD"] = max(0.0, st.at[idx, "FRESH_PROD"] + sign * p_share)
        st.at[idx, "N_MISS"] = max(0, st.at[idx, "N_MISS"] + sign)
        notes.append(f"{team}: {sel['name'].iloc[0]} -> {o['status']}")
    return st, notes


def diff_features(home_state, away_state):
    """Home-minus-away availability diffs, in FEATURES order (model columns)."""
    return np.array([float(home_state[f]) - float(away_state[f]) for f in FEATURES])

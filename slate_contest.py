# slate_contest.py — Weekly-slate contest logic: lock rules, game states, scoring.
#
# The slate itself (the model's 5 frozen picks) is a CSV in data/slates/, written
# by weekly_slate.py and committed to the repo. YOUR picks for slate games are
# ordinary Me-vs-Machine contest rows (contest.py → Postgres), tagged with the
# slate's game id, so they get the same guarantees as manual picks: the
# database stamps the lock time, the picks can never be edited, a game can be
# settled once, and the unique index allows exactly one pick per slate game.
#
# Rules (decided 2026-10-06, refined 2026-11-01):
#   * A game locks at its tip time (Eastern), from Barttorvik's schedule page.
#     With no listed time it locks at midnight ET at the start of game day.
#   * The model's pick is hidden until you lock yours, or the game locks.
#   * A game you didn't pick before the lock is DROPPED from both records.
#   * From CONFIDENCE_START, each pick also gets confidence points: 10 for your
#     surest game down to 1, each number once a week. A right pick earns them.
#     They lock with the pick, because locking reveals the BOBs. This is a second
#     game on the same picks; the straight-up record never uses points. Each BOB
#     plays too: its points follow its own frozen probabilities, surest first.
#   * After tip-off you record the winner on the card (or on Me vs Machine).

import glob
import json
import os
from datetime import date, datetime, time, timezone
from zoneinfo import ZoneInfo

import pandas as pd

import bracket_contest
import contest as ct

DATA_DIR = "data"
SLATE_DIR = os.path.join(DATA_DIR, "slates")
SEASON_DIR = os.path.join(DATA_DIR, "season")
BOBS_SUBDIR = "bobs"            # data/slates/bobs/<slate_id>.csv, from slate_bobs.py
SYSTEMS = {"BOB": ("model_pick", "model_prob_pick"),
           "BOB-B": ("bob_b_pick", "bob_b_prob"),
           "BOB-I": ("bob_i_pick", "bob_i_prob")}
BOBS_COLUMNS = ["game_id", "bob_b_pick", "bob_b_prob", "bob_b_utc",
                "bob_i_pick", "bob_i_prob", "bob_i_utc"]
CONFIDENCE_START = "2027-01-04"  # first week with confidence points (a Monday)
STATS_SUBDIR = "stats"          # data/slates/stats/<slate_id>.csv, from weekly_slate.py
ET = ZoneInfo("America/New_York")


def now_utc():
    return datetime.now(timezone.utc)


# ──────────────────────────────────────────────────────────────
# SLATES  (files in the repo)
# ──────────────────────────────────────────────────────────────

def load_slates(slate_dir=None):
    """Every frozen slate, one row per game, oldest week first."""
    paths = sorted(glob.glob(os.path.join(slate_dir or SLATE_DIR, "*.csv")))
    if not paths:
        return pd.DataFrame()
    df = pd.concat([pd.read_csv(p, keep_default_na=False) for p in paths],
                   ignore_index=True)
    if "tip_et" not in df.columns:
        df["tip_et"] = ""
    df["neutral"] = df["neutral"].astype(str).str.lower().isin(["true", "1"])
    return df.sort_values(["week_start", "date", "game_id"]).reset_index(drop=True)


def load_stats(slate_id, slate_dir=None):
    """The team-stats snapshot frozen with a slate (empty if that slate predates
    the stats feature). One row per (game_id, side)."""
    path = os.path.join(slate_dir or SLATE_DIR, STATS_SUBDIR, f"{slate_id}.csv")
    if not os.path.exists(path):
        return pd.DataFrame()
    return pd.read_csv(path, keep_default_na=False)


def load_cards(slate_id, slate_dir=None):
    """Extra facts per contest game (site_data.py): {game_id: card}."""
    path = os.path.join(slate_dir or SLATE_DIR, "cards", f"{slate_id}.json")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def load_bobs(slates, slate_dir=None, season_dir=None):
    """BOB-B's and BOB-I's frozen pick for each slate game, one row per game.

    First choice is the pick frozen with the slate (slate_bobs.py). Slates from
    before that existed fall back to the pick each system froze that morning
    (data/season/predictions_b|i). Games neither covers stay empty: a pick is
    never made up after the fact."""
    out = pd.DataFrame(columns=BOBS_COLUMNS)
    if slates.empty:
        return out
    parts = []
    for sid in slates["slate_id"].unique():
        path = os.path.join(slate_dir or SLATE_DIR, BOBS_SUBDIR, f"{sid}.csv")
        if os.path.exists(path):
            parts.append(pd.read_csv(path))
    out = slates[["game_id"]].drop_duplicates().set_index("game_id")
    frozen = (pd.concat(parts).drop_duplicates("game_id").set_index("game_id")
              if parts else pd.DataFrame(columns=BOBS_COLUMNS[1:]))
    out = out.join(frozen).astype(object)
    for x in "bi":
        for season in slates["season"].unique():
            path = os.path.join(season_dir or SEASON_DIR, f"predictions_{x}_{season}.csv")
            if not os.path.exists(path):
                continue
            d = pd.read_csv(path).drop_duplicates("game_id").set_index("game_id")
            p = d[f"p_home_{x}"].astype(float)
            daily = pd.DataFrame({f"bob_{x}_pick": d[f"bob_{x}_pick"],
                                  f"bob_{x}_prob": p.where(p >= 0.5, 1 - p),
                                  f"bob_{x}_utc": d["frozen_utc"]}).reindex(out.index)
            need = out[f"bob_{x}_pick"].isna()
            for c in daily:
                out[c] = out[c].where(~need, daily[c])
    return out.reset_index()[BOBS_COLUMNS]


def lock_time(game_date, tip_et=""):
    """When picks close: the listed tip time (ET) on game day, else midnight ET
    at the start of game day."""
    d = date.fromisoformat(str(game_date))
    t = time(0, 0)
    if isinstance(tip_et, str) and tip_et.strip():
        try:
            t = datetime.strptime(tip_et.strip().upper(), "%I:%M %p").time()
        except ValueError:
            pass
    return datetime.combine(d, t, tzinfo=ET)


def is_locked(game_date, tip_et="", at=None):
    return (at or now_utc()) >= lock_time(game_date, tip_et)


def hidden_game_ids(at=None):
    """Contest games that haven't tipped (the weekly slate, and the round of 64
    while brackets are open): no other page may show any system's pick for them,
    or it would spoil the blind contest."""
    slates, bracket = load_slates(), bracket_contest.blind_game_ids(at)
    if slates.empty:
        return bracket
    return bracket | {g for g, d, t in zip(slates["game_id"], slates["date"], slates["tip_et"])
            if not is_locked(d, t, at)}


def current_slate_id(slates, today=None):
    """The slate whose week contains today; else the next one ahead; else the
    most recent one. None if there are no slates at all."""
    if slates.empty:
        return None
    today = (today or datetime.now(ET).date()).isoformat()
    weeks = slates.drop_duplicates("slate_id")[["slate_id", "week_start", "week_end"]]
    now = weeks[(weeks.week_start <= today) & (weeks.week_end >= today)]
    if not now.empty:
        return now.slate_id.iloc[-1]
    ahead = weeks[weeks.week_start > today]
    if not ahead.empty:
        return ahead.sort_values("week_start").slate_id.iloc[0]
    return weeks.sort_values("week_start").slate_id.iloc[-1]


# ──────────────────────────────────────────────────────────────
# PICKS  (stored through contest.py: Postgres, or the CSV in local dev)
# ──────────────────────────────────────────────────────────────

def slate_picks(player=ct.OWNER):
    """One player's contest rows that belong to slate games: game_id, pick_id,
    user_pick, picked_utc, status, actual_winner."""
    p = ct.load_picks(player)
    p = p[p["slate_game_id"].astype(str) != ""]
    return pd.DataFrame({
        "game_id": p["slate_game_id"].values,
        "pick_id": p["id"].values,
        "user_pick": p["user_pick"].values,
        "picked_utc": p["created_utc"].values,
        "status": p["status"].values,
        "actual_winner": p["actual_winner"].values,
        "points": p["points"].values,
    })


def has_points(week_start):
    return str(week_start) >= CONFIDENCE_START


def bob_points(slates, bobs):
    """Each BOB's confidence points per slate game: game_id plus one column per
    system. Its surest pick of the week gets the top number; ties go by game id."""
    out = slates[["game_id", "slate_id", "week_start", "model_pick", "model_prob_pick"]].merge(
        bobs, on="game_id", how="left")
    size = out.groupby("slate_id")["game_id"].transform("size")
    out = out.assign(size=size).sort_values("game_id")
    for s, (pick, prob) in SYSTEMS.items():
        p = pd.to_numeric(out[prob], errors="coerce").where(out[pick].notna())
        rank = p.groupby(out["slate_id"]).rank(method="first", ascending=False)
        out[s] = (out["size"] + 1 - rank).where(out["week_start"].map(has_points))
    return out[["game_id", *SYSTEMS]].reset_index(drop=True)


def slate_size(slate_id):
    s = load_slates()
    return int((s["slate_id"] == slate_id).sum())


def _check_points(g, points, size):
    """The confidence points to store with a pick (None before the game began)."""
    if not has_points(g["week_start"]):
        return None
    if points is None or pd.isna(points):
        raise ValueError("Choose this pick's confidence points first.")
    size = size or slate_size(g["slate_id"])
    if int(points) != points or not 1 <= points <= size:
        raise ValueError(f"Confidence points go from 1 to {size}.")
    return int(points)


def _check_open(g, user_pick, at):
    if user_pick not in (g["home"], g["away"]):
        raise ValueError(f"{user_pick} isn't playing in this game.")
    if is_locked(g["date"], g.get("tip_et", ""), at):
        raise ValueError("This game is locked — picks close at tip-off.")


def save_draft(slate_row, user_pick, at=None, player=ct.OWNER, points=None, size=None):
    """Save a pick WITHOUT locking it: it can be changed, it never counts, and
    it doesn't reveal the model's pick. Lock it before tip-off to make it count.
    A draft may still be missing its confidence points; a lock may not."""
    g = slate_row
    _check_open(g, user_pick, at)
    if points is not None:
        points = _check_points(g, points, size)
        if points in used_points(g["slate_id"], player):
            raise ct.PointsUsed(points)
    ct.save_draft(g["game_id"], user_pick, player, g["slate_id"], points)


def used_points(slate_id, player=ct.OWNER):
    """The confidence points a player's locked picks already took this week."""
    p = ct.load_picks(player)
    return set(p.loc[p["slate_id"] == slate_id, "points"].dropna().astype(int))


def drafts(player=ct.OWNER):
    """One player's saved drafts: game_id, draft_pick, draft_saved_utc, draft_points."""
    d = ct.load_drafts(player)
    return d.rename(columns={"user_pick": "draft_pick", "saved_utc": "draft_saved_utc",
                             "points": "draft_points"})


def lock_pick(slate_row, user_pick, at=None, player=ct.OWNER, points=None, size=None):
    """Record a player's pick for one slate game, with the model's frozen pick from
    the slate. Refuses a team not in the game or a locked game; a second pick
    for the same game raises contest.AlreadyPicked, and confidence points used on
    another pick this week raise contest.PointsUsed. Returns the contest row id."""
    g = slate_row
    _check_open(g, user_pick, at)
    points = _check_points(g, points, size)
    # contest orientation: team_a = away, team_b = home ('B' = team_b at home)
    pick_id = ct.add_pick(int(g["season"]), g["away"], g["home"],
                          "N" if bool(g["neutral"]) else "B", user_pick,
                          g["model_pick"], float(g["model_prob_pick"]),
                          slate_game_id=g["game_id"], player=player,
                          slate_id=g["slate_id"], points=points)
    ct.release_points(g["game_id"], player, g["slate_id"], points)
    ct.delete_draft(g["game_id"], player)          # the locked pick supersedes the draft
    return pick_id


def lock_saved_drafts(board, at=None, player=ct.OWNER):
    """Lock every open game that has a saved draft, as drafted. Returns
    (locked_count, errors)."""
    n, errors = 0, []
    for g in board[(board["state"] == "open") & board["draft_pick"].notna()].to_dict("records"):
        try:
            lock_pick(g, g["draft_pick"], at, player, g["draft_points"])
            n += 1
        except ValueError as e:              # incl. contest.AlreadyPicked
            errors.append(f"{g['away']} vs {g['home']}: {e}")
    return n, errors


def sync_results(board):
    """Write auto-settled winners back to the picks store, so the database
    agrees with the board. Returns how many picks were settled."""
    todo = board[(board["state"] == "final") & board["pick_id"].notna()
                 & ~board["status"].eq("settled")]
    for r in todo.itertuples():
        ct.settle_pick(int(r.pick_id), r.winner)
    return len(todo)


def record_winner(pick_id, winner):
    """Settle a slate game once it's over (same as Me vs Machine's Settle)."""
    return ct.settle_pick(int(pick_id), winner)


# ──────────────────────────────────────────────────────────────
# GAME STATE + SCOREBOARD
# ──────────────────────────────────────────────────────────────

def results_from_predictions(preds):
    """game_id -> (status, winner) from BOB's daily predictions file, which the
    daily job settles automatically from CBBD finals."""
    if preds is None or preds.empty:
        return pd.DataFrame(columns=["game_id", "result_status", "result_winner"])
    r = preds[preds["status"].isin(["final", "void"])]
    return pd.DataFrame({"game_id": r["game_id"].values,
                         "result_status": r["status"].values,
                         "result_winner": r["winner"].values})


def game_board(slates, picks, at=None, drafts_df=None, results=None, bobs=None):
    """One row per slate game with what the page needs:
    state ∈ open | picked | missed | final | void; reveal (may we show the
    model's pick?); correctness once final; draft_pick (saved, not locked —
    never counts and never reveals anything).

    ``results`` (see results_from_predictions) settles games automatically; a
    winner recorded by hand in the picks store still counts for old slates.

    ``bobs`` (see load_bobs) adds BOB-B's and BOB-I's picks. One frozen at or
    after the lock is dropped: it might have known the result."""
    at = at or now_utc()
    if slates.empty:
        return slates
    b = slates.merge(picks, on="game_id", how="left")
    if drafts_df is None or drafts_df.empty:
        drafts_df = pd.DataFrame(columns=["game_id", "draft_pick", "draft_saved_utc", "draft_points"])
    b = b.merge(drafts_df[["game_id", "draft_pick", "draft_saved_utc", "draft_points"]],
                on="game_id", how="left")
    b["draft_pick"] = b["draft_pick"].astype(object).where(b["draft_pick"].notna(), None)
    b["lock_at"] = [lock_time(d, t) for d, t in zip(b["date"], b["tip_et"])]
    if bobs is None or bobs.empty:
        bobs = pd.DataFrame(columns=BOBS_COLUMNS)
    b = b.merge(bobs[BOBS_COLUMNS], on="game_id", how="left")
    for x in "bi":
        ok = [isinstance(u, str) and datetime.fromisoformat(u) < lk
              for u, lk in zip(b[f"bob_{x}_utc"], b["lock_at"])]
        for c in ("pick", "prob"):
            b[f"bob_{x}_{c}"] = b[f"bob_{x}_{c}"].astype(object).where(ok, None)
    # the database stamps created_utc; a pick only counts if it beat the lock
    b["picked_in_time"] = [
        isinstance(pu, str) and pu != "" and datetime.fromisoformat(pu) < lk
        for pu, lk in zip(b["picked_utc"], b["lock_at"])
    ]
    b["user_pick"] = b["user_pick"].astype(object).where(b["picked_in_time"], None)
    locked = pd.Series([at >= lk for lk in b["lock_at"]], index=b.index)
    has_pick = b["user_pick"].notna()

    if results is None or results.empty:
        results = pd.DataFrame(columns=["game_id", "result_status", "result_winner"])
    b = b.merge(results, on="game_id", how="left")
    manual = b["status"].eq("settled") & b["actual_winner"].notna() \
        & (b["actual_winner"].astype(str) != "")
    auto = b["result_status"].eq("final")
    winner = b["actual_winner"].astype(object).where(manual, None)
    winner = winner.where(manual, b["result_winner"].astype(object).where(auto, None))

    state = pd.Series("open", index=b.index)
    state[has_pick] = "picked"
    state[locked & ~has_pick] = "missed"
    state[has_pick & winner.notna()] = "final"
    state[b["result_status"].eq("void")] = "void"
    b["state"] = state
    b["locked"] = locked
    b["reveal"] = has_pick | locked
    final = b["state"] == "final"
    b["winner"] = winner.where(final, None)
    # plain object comparisons: None/NaN never equal a team, and never raise
    b["model_correct"] = final & (b["winner"] == b["model_pick"].astype(object))
    for x in "bi":
        b[f"bob_{x}_correct"] = final & (b["winner"] == b[f"bob_{x}_pick"])
    b["user_correct"] = final & (b["winner"] == b["user_pick"])
    return b


def _versus(f, pick_col):
    """You vs one system on the finished games it has a pick for."""
    g = f[f[pick_col].notna()]
    d = g[g["user_pick"] != g[pick_col]]
    return {"n": len(g), "w": int((g[pick_col] == g["winner"]).sum()),
            "user_w": int(g["user_correct"].sum()), "disagree": len(d),
            "dis_user": int(d["user_correct"].sum()),
            "dis_system": int((d[pick_col] == d["winner"]).sum())}


def scoreboard(board):
    """Season record over slate games you picked in time that have a result.
    Missed games are excluded from BOTH sides."""
    f = board[board["state"] == "final"] if not board.empty else board
    n = len(f)
    if n == 0:
        return {"n": 0}
    agree = f["user_pick"] == f["model_pick"]
    dis = f[~agree]
    return {
        "n": n,
        "user_w": int(f["user_correct"].sum()),
        "model_w": int(f["model_correct"].sum()),
        "agree": int(agree.sum()),
        "disagree": len(dis),
        "dis_user": int(dis["user_correct"].sum()),
        "dis_model": int(dis["model_correct"].sum()),
        "systems": {s: _versus(f, pick) for s, (pick, _) in SYSTEMS.items()},
        "missed": int((board["state"] == "missed").sum()),
        "void": int((board["state"] == "void").sum()),
    }

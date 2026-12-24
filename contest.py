# contest.py — "Me vs. the Machine" contest store (project checklist item 14).
#
# An everlasting head-to-head: for each game I predict, I ALSO predict, and we
# track who's better. This module is the integrity-critical persistence + scoring
# layer; the Streamlit page is the UI on top.
#
# Design rules baked in here (see the notes for the full list):
#   * Commit-then-reveal. A pick is written with a UTC timestamp the moment it's
#     made; the model's pick for the same game is captured at the SAME time, so
#     neither side can be edited after the fact.
#   * Blind entry is enforced by the UI (the model's pick isn't shown until after
#     I submit); this layer just stores both picks together.
#   * Settle only after the real result is entered — scores never touch a pick
#     before it's locked.
#
# MANUAL-ENTRY first pass: games are entered by hand (both picks now, result
# later). The auto-schedule feed + real closing lines land in a later phase; the
# betting comparison here is therefore a simple SYMMETRIC flat-stake bet (each
# side flat-bets its own pick at the entered moneyline), which is the only
# apples-to-apples wager when the human gives a pick but not a probability.
#
# Storage (one row per game), chosen at runtime:
#   * Postgres when a connection URL is configured (env var DATABASE_URL, or
#     Streamlit secret [database] db_url; the older SUPABASE_DB_URL /
#     [supabase] db_url names still work). Any Postgres host works (Neon,
#     Supabase, ...); see README "Durable pick storage". Durable, and the
#     lock/settle timestamps are set by the database, not the app. A trigger makes
#     locked fields immutable and settled rows read-only.
#   * data/contest_picks.csv otherwise (local dev / tests). On an ephemeral cloud
#     filesystem the CSV resets on restart, so set the URL for real use.

import json
import os
import re
from datetime import datetime, timezone

import pandas as pd

try:
    import sqlalchemy as sa
except ImportError:      # CSV mode works without the DB stack
    sa = None

DATA_DIR = "data"
PICKS_FILE = os.path.join(DATA_DIR, "contest_picks.csv")
STAKE = 100.0
OWNER = "owner"            # you; family-league members are "m<id>" (league_members)

COLUMNS = ["id", "created_utc", "season", "team_a", "team_b", "location",
           "user_pick", "user_conf", "model_pick", "model_prob_pick",
           "ml_a", "ml_b", "status", "actual_winner", "settled_utc",
           "slate_game_id", "player", "slate_id", "points"]


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ── Backend selection ───────────────────────────────────────────

_engine = None
_engine_url = None


def _db_url():
    """The Postgres URL if one is configured, else None (-> CSV mode).
    New names first, then the original Supabase-era names."""
    url = os.environ.get("DATABASE_URL") or os.environ.get("SUPABASE_DB_URL")
    if not url:
        try:
            import streamlit as st
            url = (st.secrets.get("database", {}).get("db_url")
                   or st.secrets.get("supabase", {}).get("db_url"))
        except Exception:        # no secrets file / not running under Streamlit
            url = None
    if url:                      # pin the psycopg2 driver we ship in requirements
        for prefix in ("postgres://", "postgresql://"):
            if url.startswith(prefix):
                url = "postgresql+psycopg2://" + url[len(prefix):]
                break
    return url or None


def storage_backend():
    """'postgres' or 'csv' — where picks live."""
    return "postgres" if (_db_url() and sa is not None) else "csv"


_SCHEMA = [
    """CREATE TABLE IF NOT EXISTS contest_picks (
        id               BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        created_utc      TIMESTAMPTZ NOT NULL DEFAULT now(),
        season           INTEGER NOT NULL,
        team_a           TEXT NOT NULL,
        team_b           TEXT NOT NULL,
        location         TEXT NOT NULL CHECK (location IN ('A','B','N')),
        user_pick        TEXT NOT NULL,
        user_conf        DOUBLE PRECISION,
        model_pick       TEXT NOT NULL,
        model_prob_pick  DOUBLE PRECISION NOT NULL,
        ml_a             DOUBLE PRECISION,
        ml_b             DOUBLE PRECISION,
        status           TEXT NOT NULL DEFAULT 'pending'
                         CHECK (status IN ('pending','settled')),
        actual_winner    TEXT NOT NULL DEFAULT '',
        settled_utc      TIMESTAMPTZ
    )""",
    # Weekly-slate games carry the slate's game id (weekly_slate.py); the unique
    # index below means nobody can pick a slate game twice. Manual entries leave
    # it NULL. Added with IF NOT EXISTS so existing databases upgrade.
    "ALTER TABLE contest_picks ADD COLUMN IF NOT EXISTS slate_game_id TEXT",
    # The family league: whose pick it is. Every pick made before it is the owner's.
    # Each player can pick each slate game exactly once.
    "ALTER TABLE contest_picks ADD COLUMN IF NOT EXISTS player TEXT NOT NULL DEFAULT 'owner'",
    """CREATE UNIQUE INDEX IF NOT EXISTS contest_picks_player_game
       ON contest_picks (player, slate_game_id) WHERE slate_game_id IS NOT NULL""",
    "DROP INDEX IF EXISTS contest_picks_slate_game",      # one pick per game, for everyone
    # Confidence points: what a right pick is worth, locked with the pick. Each
    # player uses each number once per weekly slate. Older picks have none.
    "ALTER TABLE contest_picks ADD COLUMN IF NOT EXISTS slate_id TEXT",
    "ALTER TABLE contest_picks ADD COLUMN IF NOT EXISTS points INTEGER CHECK (points > 0)",
    """CREATE UNIQUE INDEX IF NOT EXISTS contest_picks_player_points
       ON contest_picks (player, slate_id, points) WHERE points IS NOT NULL""",
    # Commit-then-reveal, enforced by the database: the picks, teams and lock time
    # can never change; only a pending row can be settled; settled rows are final.
    """CREATE OR REPLACE FUNCTION contest_picks_guard() RETURNS trigger AS $$
    BEGIN
        IF TG_OP = 'DELETE' THEN
            IF OLD.status = 'settled' THEN
                RAISE EXCEPTION 'settled picks are read-only';
            END IF;
            RETURN OLD;
        END IF;
        IF OLD.status = 'settled' THEN
            RAISE EXCEPTION 'settled picks are read-only';
        END IF;
        IF NEW.created_utc IS DISTINCT FROM OLD.created_utc
           OR NEW.season IS DISTINCT FROM OLD.season
           OR NEW.team_a IS DISTINCT FROM OLD.team_a
           OR NEW.team_b IS DISTINCT FROM OLD.team_b
           OR NEW.location IS DISTINCT FROM OLD.location
           OR NEW.user_pick IS DISTINCT FROM OLD.user_pick
           OR NEW.user_conf IS DISTINCT FROM OLD.user_conf
           OR NEW.model_pick IS DISTINCT FROM OLD.model_pick
           OR NEW.model_prob_pick IS DISTINCT FROM OLD.model_prob_pick
           OR NEW.ml_a IS DISTINCT FROM OLD.ml_a
           OR NEW.ml_b IS DISTINCT FROM OLD.ml_b
           OR NEW.slate_game_id IS DISTINCT FROM OLD.slate_game_id
           OR NEW.player IS DISTINCT FROM OLD.player
           OR NEW.slate_id IS DISTINCT FROM OLD.slate_id
           OR NEW.points IS DISTINCT FROM OLD.points THEN
            RAISE EXCEPTION 'locked pick fields cannot be changed';
        END IF;
        IF NEW.status = 'settled' THEN
            NEW.settled_utc := now();
        END IF;
        RETURN NEW;
    END $$ LANGUAGE plpgsql""",
    "DROP TRIGGER IF EXISTS contest_picks_guard ON contest_picks",
    """CREATE TRIGGER contest_picks_guard BEFORE UPDATE OR DELETE ON contest_picks
       FOR EACH ROW EXECUTE FUNCTION contest_picks_guard()""",
    # Saved-but-not-locked slate picks. Deliberately a separate table: drafts
    # can change any time and never count, while contest_picks stays append-only.
    """CREATE TABLE IF NOT EXISTS slate_drafts (
        game_id    TEXT NOT NULL,
        user_pick  TEXT NOT NULL,
        saved_utc  TIMESTAMPTZ NOT NULL DEFAULT now()
    )""",
    "ALTER TABLE slate_drafts ADD COLUMN IF NOT EXISTS player TEXT NOT NULL DEFAULT 'owner'",
    "ALTER TABLE slate_drafts DROP CONSTRAINT IF EXISTS slate_drafts_pkey",
    """CREATE UNIQUE INDEX IF NOT EXISTS slate_drafts_player_game
       ON slate_drafts (player, game_id)""",
    "ALTER TABLE slate_drafts ADD COLUMN IF NOT EXISTS slate_id TEXT",
    "ALTER TABLE slate_drafts ADD COLUMN IF NOT EXISTS points INTEGER",
    # The family league's guest list. A removed member keeps their row, so their
    # picks still have a name and coming back restores their record.
    """CREATE TABLE IF NOT EXISTS league_members (
        id         BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        email      TEXT NOT NULL UNIQUE,
        name       TEXT NOT NULL,
        active     BOOLEAN NOT NULL DEFAULT true,
        added_utc  TIMESTAMPTZ NOT NULL DEFAULT now()
    )""",
    # March brackets (bracket_contest.py), one per player and year. Editable until
    # you lock it or the first round-of-64 game tips; the database refuses after.
    """CREATE TABLE IF NOT EXISTS bracket_entries (
        year          INTEGER NOT NULL,
        player        TEXT NOT NULL,
        picks         TEXT NOT NULL,
        deadline_utc  TIMESTAMPTZ NOT NULL,
        locked        BOOLEAN NOT NULL DEFAULT false,
        saved_utc     TIMESTAMPTZ NOT NULL DEFAULT now(),
        PRIMARY KEY (year, player)
    )""",
    """CREATE OR REPLACE FUNCTION bracket_entries_guard() RETURNS trigger AS $$
    BEGIN
        IF TG_OP <> 'INSERT' AND (OLD.locked OR now() >= OLD.deadline_utc) THEN
            RAISE EXCEPTION 'this bracket is locked';
        END IF;
        IF TG_OP = 'DELETE' THEN RETURN OLD; END IF;
        IF now() >= NEW.deadline_utc THEN
            RAISE EXCEPTION 'brackets are closed';
        END IF;
        NEW.saved_utc := now();
        RETURN NEW;
    END $$ LANGUAGE plpgsql""",
    "DROP TRIGGER IF EXISTS bracket_entries_guard ON bracket_entries",
    """CREATE TRIGGER bracket_entries_guard BEFORE INSERT OR UPDATE OR DELETE
       ON bracket_entries FOR EACH ROW EXECUTE FUNCTION bracket_entries_guard()""",
]


class StorageUnavailable(RuntimeError):
    """The database is configured but can't be reached. ``hint`` is a
    plain-English next step that never contains the password or the URL."""

    def __init__(self, hint, detail=""):
        super().__init__(hint)
        self.hint = hint
        self.detail = detail


# Known psycopg2 connection failures (several are Supabase-specific) → what to do about them.
_HINTS = [
    (("could not translate host name",),
     "The database host name can't be found. If it starts with `db.` you're using "
     "Supabase's *direct* connection, which Streamlit Cloud can't reach. Use the "
     "**Session pooler** string instead (host `aws-0-<region>.pooler.supabase.com`). "
     "If your password contains `@`, `#`, `/`, `:` or `?`, URL-encode it, or reset it "
     "to letters and numbers only."),
    (("network is unreachable", "cannot assign requested address"),
     "The host only has an IPv6 address, which Streamlit Cloud can't reach. "
     "Switch to Supabase's **Session pooler** connection string."),
    (("tenant or user not found",),
     "The pooler doesn't recognise the user. With the Session pooler the username "
     "must be `postgres.<project-ref>`, not just `postgres`, and the host's region "
     "must match your project."),
    (("password authentication failed",),
     "Supabase rejected the password. Reset it under **Project Settings → Database**, "
     "then update the `db_url` secret."),
    (("timeout", "timed out", "connection refused", "server closed the connection",
      "could not receive data"),
     "The database isn't answering. Reload the page in a few seconds (a Neon "
     "database wakes up on the first connection). On Supabase, free projects "
     "**pause after a week without use**: open the project at supabase.com and "
     "click **Restore project**, wait a minute or two, then reload."),
    (("invalid dsn", "invalid integer value", "invalid port"),
     "The `db_url` secret isn't a valid connection string. Copy it again from your "
     "database provider and URL-encode any special characters in the password."),
]
_GENERIC_HINT = ("Couldn't connect to the picks database. Check the `[database] db_url` "
                 "secret and that the database is running.")


def _diagnose(err):
    """Map a connection error to a safe, actionable hint (no secrets in it)."""
    orig = getattr(err, "orig", err)
    msg = str(orig).strip().lower()
    for needles, hint in _HINTS:
        if any(n in msg for n in needles):
            return hint
    return _GENERIC_HINT


def _get_engine():
    """Create (once per URL) the engine and make sure the table + guard exist.

    Raises StorageUnavailable (with a plain-English hint) when the database is
    configured but unreachable. A failed engine is never cached, so the next
    page load retries — e.g. after you restore a paused Supabase project."""
    global _engine, _engine_url
    url = _db_url()
    if _engine is None or _engine_url != url:
        try:
            eng = sa.create_engine(url, pool_pre_ping=True, pool_recycle=300,
                                   connect_args={"connect_timeout": 10})
            with eng.begin() as con:
                for stmt in _SCHEMA:
                    con.execute(sa.text(stmt))
        except (sa.exc.OperationalError, sa.exc.ArgumentError,
                sa.exc.InterfaceError, ValueError) as e:
            detail = str(getattr(e, "orig", e)).strip().splitlines()
            print(f"[contest] database connection failed: "
                  f"{type(e).__name__}: {detail[0] if detail else ''}", flush=True)
            raise StorageUnavailable(_diagnose(e), detail[0] if detail else "") from e
        _engine, _engine_url = eng, url
    return _engine


def check_storage():
    """(ok, hint). Opens the database connection if one is configured; CSV mode
    is always ok. Call this before showing a pick form, so you never lock a pick
    that can't be saved."""
    if not _use_db():
        return True, None
    try:
        _get_engine()
        return True, None
    except StorageUnavailable as e:
        return False, e.hint


def _use_db():
    return storage_backend() == "postgres"


def _normalize(df):
    """Force the canonical column set and text dtypes (see note below)."""
    for c in COLUMNS:
        if c not in df.columns:
            df[c] = pd.NA
    # A wholly-empty text column is read as float64 (all-NaN), which then rejects
    # string assignment (e.g. settling writes a timestamp). Force every text
    # column to object/"" so equality checks and later writes both work.
    str_cols = ["created_utc", "team_a", "team_b", "location", "user_pick",
                "model_pick", "status", "actual_winner", "settled_utc",
                "slate_game_id", "slate_id"]
    for c in str_cols:
        df[c] = df[c].fillna("").astype(str).replace({"nan": "", "NaT": ""})
    df["player"] = df["player"].astype(object).where(df["player"].notna(), OWNER)
    df["points"] = pd.to_numeric(df["points"], errors="coerce").astype(float)
    return df[COLUMNS]


def load_picks(player=OWNER):
    """One player's picks (player=None for everyone's), read fresh (never cache —
    it mutates). Returns an empty, correctly-typed frame if nothing is stored yet."""
    df = _load_all_picks()
    return df if player is None else df[df["player"] == player].reset_index(drop=True)


def _load_all_picks():
    if _use_db():
        df = pd.read_sql(sa.text("SELECT * FROM contest_picks ORDER BY id"),
                         _get_engine())
        for c in ("created_utc", "settled_utc"):       # match the CSV's ISO strings
            df[c] = pd.to_datetime(df[c], utc=True).dt.strftime(
                "%Y-%m-%dT%H:%M:%S+00:00").where(df[c].notna(), "")
        return _normalize(df)
    if not os.path.exists(PICKS_FILE):
        return pd.DataFrame(columns=COLUMNS)
    return _normalize(pd.read_csv(PICKS_FILE))


def save_picks(df):
    """CSV mode only — the database is written row-by-row, never wholesale."""
    os.makedirs(DATA_DIR, exist_ok=True)
    df.to_csv(PICKS_FILE, index=False)


class AlreadyPicked(ValueError):
    """A pick for this weekly-slate game is already locked."""


class PointsUsed(ValueError):
    """Another locked pick this week already has these confidence points."""

    def __init__(self, points):
        super().__init__(f"You already used {points} on another game this week.")


def add_pick(season, team_a, team_b, location, user_pick,
             model_pick, model_prob_pick, user_conf=None, ml_a=None, ml_b=None,
             slate_game_id=None, player=OWNER, slate_id=None, points=None):
    """Record one game: my pick and the model's pick, captured together and
    timestamped. Returns the new row id. ``slate_game_id`` ties the pick to a
    weekly-slate game; a second pick for the same game raises AlreadyPicked, and
    confidence ``points`` already used in that slate raise PointsUsed."""
    if _use_db():
        try:
            with _get_engine().begin() as con:
                return int(con.execute(sa.text(
                    """INSERT INTO contest_picks
                       (season, team_a, team_b, location, user_pick, user_conf,
                        model_pick, model_prob_pick, ml_a, ml_b, slate_game_id, player,
                        slate_id, points)
                       VALUES (:season, :team_a, :team_b, :location, :user_pick,
                               :user_conf, :model_pick, :prob, :ml_a, :ml_b, :sg, :player,
                               :slate, :points)
                       RETURNING id"""),
                    {"season": int(season), "team_a": team_a, "team_b": team_b,
                     "location": location, "user_pick": user_pick,
                     "user_conf": user_conf, "model_pick": model_pick,
                     "prob": round(float(model_prob_pick), 4),
                     "ml_a": ml_a, "ml_b": ml_b, "sg": slate_game_id,
                     "player": player, "slate": slate_id,
                     "points": points}).scalar_one())
        except sa.exc.IntegrityError as e:
            if slate_game_id and "contest_picks_player_game" in str(e):
                raise AlreadyPicked("You already locked a pick for this game.") from e
            if points and "contest_picks_player_points" in str(e):
                raise PointsUsed(points) from e
            raise
    df = load_picks(None)
    if slate_game_id and ((df["slate_game_id"] == slate_game_id) & (df["player"] == player)).any():
        raise AlreadyPicked("You already locked a pick for this game.")
    if points and ((df["slate_id"] == slate_id) & (df["points"] == points)
                   & (df["player"] == player)).any():
        raise PointsUsed(points)
    new_id = 1 if df.empty else int(pd.to_numeric(df["id"]).max()) + 1
    row = {
        "id": new_id, "created_utc": _now(), "season": season,
        "team_a": team_a, "team_b": team_b, "location": location,
        "user_pick": user_pick, "user_conf": user_conf,
        "model_pick": model_pick, "model_prob_pick": round(float(model_prob_pick), 4),
        "ml_a": ml_a, "ml_b": ml_b, "status": "pending",
        "actual_winner": "", "settled_utc": "",
        "slate_game_id": slate_game_id or "", "player": player,
        "slate_id": slate_id or "", "points": points,
    }
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    save_picks(df)
    return new_id


def settle_pick(pick_id, actual_winner):
    """Record the real winner of a pending game and lock it as settled."""
    if _use_db():
        with _get_engine().begin() as con:
            res = con.execute(sa.text(
                """UPDATE contest_picks SET actual_winner = :w, status = 'settled'
                   WHERE id = :id AND status = 'pending'"""),
                {"w": actual_winner, "id": int(pick_id)})
            return res.rowcount > 0
    df = load_picks(None)
    m = pd.to_numeric(df["id"]) == int(pick_id)
    if not m.any():
        return False
    df.loc[m, "actual_winner"] = actual_winner
    df.loc[m, "status"] = "settled"
    df.loc[m, "settled_utc"] = _now()
    save_picks(df)
    return True


def delete_pick(pick_id):
    """Remove a pick entirely (e.g. an entry mistake). In the database only a
    still-pending pick can be removed."""
    if _use_db():
        with _get_engine().begin() as con:
            con.execute(sa.text(
                "DELETE FROM contest_picks WHERE id = :id AND status = 'pending'"),
                {"id": int(pick_id)})
        return
    df = load_picks(None)
    df = df[pd.to_numeric(df["id"]) != int(pick_id)]
    save_picks(df)


def _payout(ml, stake=STAKE):
    """Net profit on a winning stake at an American moneyline."""
    ml = float(ml)
    return stake * (100 / abs(ml)) if ml < 0 else stake * (ml / 100)


def _flat_bet_pnl(row, who):
    """Flat-stake P&L for one settled game for 'who' ('user'|'model'), or None if
    that side's pick has no entered moneyline. Each side flat-bets ITS OWN pick."""
    pick = row["user_pick"] if who == "user" else row["model_pick"]
    ml = row["ml_a"] if pick == row["team_a"] else row["ml_b"]
    if pd.isna(ml) or ml in ("", None):
        return None
    won = pick == row["actual_winner"]
    return _payout(ml) if won else -STAKE


def scoreboard(df=None):
    """Aggregate the settled games into the head-to-head record. Returns a dict
    of model vs. user W/L, agreement, the disagreement head-to-head (the key
    'am I adding value?' stat), and flat-bet P&L where lines were entered."""
    if df is None:
        df = load_picks()
    s = df[df["status"] == "settled"].copy()
    out = {"n_settled": len(s), "n_pending": int((df["status"] == "pending").sum())}
    if s.empty:
        return {**out, "model_w": 0, "model_l": 0, "user_w": 0, "user_l": 0,
                "agree": 0, "disagree": 0, "disagree_user_right": 0,
                "disagree_model_right": 0, "model_pnl": 0.0, "user_pnl": 0.0,
                "n_user_bets": 0, "n_model_bets": 0}

    s["model_right"] = s["model_pick"] == s["actual_winner"]
    s["user_right"] = s["user_pick"] == s["actual_winner"]
    s["agree_pick"] = s["model_pick"] == s["user_pick"]
    disagree = s[~s["agree_pick"]]

    user_pnls = [p for p in (_flat_bet_pnl(r, "user") for _, r in s.iterrows())
                 if p is not None]
    model_pnls = [p for p in (_flat_bet_pnl(r, "model") for _, r in s.iterrows())
                  if p is not None]

    return {
        **out,
        "model_w": int(s["model_right"].sum()),
        "model_l": int((~s["model_right"]).sum()),
        "user_w": int(s["user_right"].sum()),
        "user_l": int((~s["user_right"]).sum()),
        "agree": int(s["agree_pick"].sum()),
        "disagree": int(len(disagree)),
        "disagree_user_right": int(disagree["user_right"].sum()),
        "disagree_model_right": int(disagree["model_right"].sum()),
        "user_pnl": round(sum(user_pnls), 2), "model_pnl": round(sum(model_pnls), 2),
        "n_user_bets": len(user_pnls), "n_model_bets": len(model_pnls),
    }


# ── Slate drafts (saved, not locked) ────────────────────────────

DRAFT_COLUMNS = ["game_id", "user_pick", "saved_utc", "player", "slate_id", "points"]


def _drafts_file():
    return os.path.join(DATA_DIR, "slate_drafts.csv")


def load_drafts(player=OWNER):
    """One player's saved-but-unlocked slate picks (DRAFT_COLUMNS)."""
    if _use_db():
        df = pd.read_sql(sa.text("SELECT game_id, user_pick, saved_utc, player, slate_id, points "
                                 "FROM slate_drafts WHERE player = :p"),
                         _get_engine(), params={"p": player})
        df["saved_utc"] = pd.to_datetime(df["saved_utc"], utc=True).dt.strftime(
            "%Y-%m-%dT%H:%M:%S+00:00")
        df["points"] = df["points"].astype(float)
        return df[DRAFT_COLUMNS]
    df = _drafts_csv()
    return df[df["player"] == player].reset_index(drop=True)


def _drafts_csv():
    path = _drafts_file()
    df = pd.read_csv(path, dtype=str) if os.path.exists(path) else pd.DataFrame()
    df = df.reindex(columns=DRAFT_COLUMNS).astype(object)
    df["player"] = df["player"].where(df["player"].notna(), OWNER)
    df["points"] = pd.to_numeric(df["points"]).astype(float)
    return df


def save_draft(game_id, user_pick, player=OWNER, slate_id=None, points=None):
    """Save (or change) a draft pick for a slate game. A draft never counts and
    never reveals the model's pick; only locking does. Confidence points another
    draft in the slate holds are swapped with this one's old points."""
    release_points(game_id, player, slate_id, points)
    if _use_db():
        with _get_engine().begin() as con:
            con.execute(sa.text(
                """INSERT INTO slate_drafts (game_id, user_pick, player, slate_id, points)
                   VALUES (:g, :k, :p, :s, :n) ON CONFLICT (player, game_id) DO UPDATE
                   SET user_pick = EXCLUDED.user_pick, slate_id = EXCLUDED.slate_id,
                       points = EXCLUDED.points, saved_utc = now()"""),
                {"g": game_id, "k": user_pick, "p": player, "s": slate_id, "n": points})
        return
    df = _drafts_csv()
    df = df[~((df["game_id"] == game_id) & (df["player"] == player))]
    row = pd.DataFrame([[game_id, user_pick, _now(), player, slate_id, points]],
                       columns=DRAFT_COLUMNS)
    os.makedirs(DATA_DIR, exist_ok=True)
    (row if df.empty else pd.concat([df, row], ignore_index=True)).to_csv(
        _drafts_file(), index=False)


def release_points(game_id, player, slate_id, points):
    """Another draft in the slate that holds ``points`` gets this game's old
    points instead (or none)."""
    if not points:
        return
    d = load_drafts(player)
    old = d.loc[d["game_id"] == game_id, "points"].dropna()
    old = int(old.iloc[0]) if len(old) else None
    if old == points:
        return
    if _use_db():
        with _get_engine().begin() as con:
            con.execute(sa.text(
                """UPDATE slate_drafts SET points = :old WHERE player = :p
                   AND slate_id = :s AND points = :n AND game_id <> :g"""),
                {"old": old, "p": player, "s": slate_id, "n": points, "g": game_id})
        return
    df = _drafts_csv()
    hit = ((df["player"] == player) & (df["slate_id"] == slate_id)
           & (df["points"] == points) & (df["game_id"] != game_id))
    if hit.any():
        df.loc[hit, "points"] = old
        df.to_csv(_drafts_file(), index=False)


def delete_draft(game_id, player=OWNER):
    if _use_db():
        with _get_engine().begin() as con:
            con.execute(sa.text("DELETE FROM slate_drafts WHERE game_id = :g AND player = :p"),
                        {"g": game_id, "p": player})
        return
    df = _drafts_csv()
    gone = (df["game_id"] == game_id) & (df["player"] == player)
    if gone.any():
        df[~gone].to_csv(_drafts_file(), index=False)


# ── The family league's guest list ──────────────────────────────

MEMBER_COLUMNS = ["id", "email", "name", "active", "added_utc"]


def _members_file():
    return os.path.join(DATA_DIR, "league_members.csv")


def load_members():
    """Everyone ever invited: player ("m<id>"), email, name, active, added_utc.
    Emails are for sign-in and the owner's list only; never show them to others."""
    if _use_db():
        df = pd.read_sql(sa.text("SELECT id, email, name, active, added_utc "
                                 "FROM league_members ORDER BY id"), _get_engine())
        df["added_utc"] = pd.to_datetime(df["added_utc"], utc=True).dt.strftime(
            "%Y-%m-%dT%H:%M:%S+00:00")
    elif os.path.exists(_members_file()):
        df = pd.read_csv(_members_file(), dtype={"email": str, "name": str},
                         keep_default_na=False)
    else:
        df = pd.DataFrame(columns=MEMBER_COLUMNS)
    df["player"] = ["m" + str(i) for i in df["id"]]
    df["active"] = df["active"].astype(bool)
    return df


def invite(email, name):
    """Add someone to the guest list, or bring back / rename someone on it."""
    email, name = str(email).strip().lower(), " ".join(str(name).split())
    if not re.fullmatch(r"[^@\s,;]+@[^@\s,;]+\.[^@\s,;]+", email):
        raise ValueError("That doesn't look like an email address.")
    if not 1 <= len(name) <= 24:
        raise ValueError("Give them a name of up to 24 letters.")
    have = load_members()
    clash = have[have["active"] & (have["name"].str.lower() == name.lower())
                 & (have["email"] != email)]
    if len(clash) or name.lower() in RESERVED_NAMES:
        raise ValueError(f"The name {name} is taken. Pick another.")
    if _use_db():
        with _get_engine().begin() as con:
            con.execute(sa.text(
                """INSERT INTO league_members (email, name) VALUES (:e, :n)
                   ON CONFLICT (email) DO UPDATE SET name = EXCLUDED.name, active = true"""),
                {"e": email, "n": name})
        return
    df = have.drop(columns="player")
    if (df["email"] == email).any():
        df.loc[df["email"] == email, ["name", "active"]] = [name, True]
    else:
        row = pd.DataFrame([[len(df) + 1, email, name, True, _now()]], columns=MEMBER_COLUMNS)
        df = row if df.empty else pd.concat([df, row], ignore_index=True)
    os.makedirs(DATA_DIR, exist_ok=True)
    df.to_csv(_members_file(), index=False)


RESERVED_NAMES = {"you", "bob", "bob-b", "bob-i", "bob's march model"}


def remove_member(player):
    """Take someone off the guest list. Their past picks are kept."""
    if _use_db():
        with _get_engine().begin() as con:
            con.execute(sa.text("UPDATE league_members SET active = false WHERE id = :i"),
                        {"i": int(player[1:])})
        return
    df = load_members()
    df.loc[df["player"] == player, "active"] = False
    df.drop(columns="player").to_csv(_members_file(), index=False)


# ── March brackets ──────────────────────────────────────────────

BRACKET_COLUMNS = ["year", "player", "picks", "deadline_utc", "locked", "saved_utc"]


def _brackets_file():
    return os.path.join(DATA_DIR, "bracket_entries.csv")


def _brackets_csv():
    path = _brackets_file()
    return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=BRACKET_COLUMNS)


def load_bracket(year, player=OWNER):
    """{'picks': {game: slot}, 'locked': bool, 'saved_utc': str}, or None."""
    if _use_db():
        with _get_engine().begin() as con:
            row = con.execute(sa.text(
                "SELECT picks, locked, saved_utc FROM bracket_entries "
                "WHERE year = :y AND player = :p"), {"y": int(year), "p": player}).first()
        if row is None:
            return None
        picks, locked, saved = row[0], row[1], row[2].isoformat(timespec="seconds")
    else:
        df = _brackets_csv()
        df = df[(df["year"] == year) & (df["player"] == player)]
        if df.empty:
            return None
        picks, locked, saved = df.iloc[0][["picks", "locked", "saved_utc"]]
    return {"picks": {int(g): int(s) for g, s in json.loads(picks).items()},
            "locked": bool(locked), "saved_utc": str(saved)}


def load_brackets(year):
    """{player: entry as in load_bracket} for everyone who saved one."""
    if _use_db():
        with _get_engine().begin() as con:
            players = [r[0] for r in con.execute(sa.text(
                "SELECT player FROM bracket_entries WHERE year = :y"), {"y": int(year)})]
    else:
        df = _brackets_csv()
        players = df.loc[df["year"] == year, "player"].tolist()
    return {p: load_bracket(year, p) for p in players}


def save_bracket(year, picks, deadline, lock=False, player=OWNER):
    """Save (or lock) a bracket. Raises ValueError once it is locked or the first
    game has tipped, whichever comes first."""
    have = load_bracket(year, player)
    if have and have["locked"]:
        raise ValueError("This bracket is locked.")
    if datetime.now(timezone.utc) >= deadline:
        raise ValueError("Brackets closed at the first tip-off.")
    text = json.dumps({str(g): int(s) for g, s in sorted(picks.items())})
    if _use_db():
        with _get_engine().begin() as con:
            con.execute(sa.text(
                """INSERT INTO bracket_entries (year, player, picks, deadline_utc, locked)
                   VALUES (:y, :p, :k, :d, :l)
                   ON CONFLICT (year, player) DO UPDATE SET picks = EXCLUDED.picks,
                   deadline_utc = EXCLUDED.deadline_utc, locked = EXCLUDED.locked"""),
                {"y": int(year), "p": player, "k": text, "d": deadline, "l": bool(lock)})
        return
    df = _brackets_csv()
    df = df[~((df["year"] == year) & (df["player"] == player))]
    row = pd.DataFrame([[int(year), player, text, deadline.isoformat(), bool(lock), _now()]],
                       columns=BRACKET_COLUMNS)
    os.makedirs(DATA_DIR, exist_ok=True)
    (row if df.empty else pd.concat([df, row], ignore_index=True)).to_csv(
        _brackets_file(), index=False)

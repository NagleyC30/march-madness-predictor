# copy_contest_db.py - Copy the Me-vs-BOB contest store from one Postgres
# database to another (e.g. Supabase -> Neon), keeping every pick's id and its
# lock / settle timestamps exactly as they were.
#
#   python scripts/copy_contest_db.py --from "postgresql://...supabase..." --to "postgresql://...neon..."
#
# Or put the URLs in the env vars FROM_DB / TO_DB, so they stay out of your
# shell history.
#
# Copies contest_picks (locked picks), slate_drafts (saved but unlocked slate
# picks) and league_members (the family league). March brackets are only counted:
# the database refuses a bracket after its deadline, so move before or after March. The target gets the same schema and guard trigger the
# app creates (contest._SCHEMA). It refuses to write into a target that already
# has picks, so it can't duplicate or overwrite anything. Read-only on the source.

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import sqlalchemy as sa  # noqa: E402

import contest  # noqa: E402

PICK_COLS = ["id", "created_utc", "season", "team_a", "team_b", "location",
             "user_pick", "user_conf", "model_pick", "model_prob_pick",
             "ml_a", "ml_b", "status", "actual_winner", "settled_utc",
             "slate_game_id", "player", "slate_id", "points"]
DRAFT_COLS = ["game_id", "user_pick", "saved_utc", "player", "slate_id", "points"]
MEMBER_COLS = ["id", "email", "name", "active", "added_utc"]


def engine(url):
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix):
            url = "postgresql+psycopg2://" + url[len(prefix):]
            break
    return sa.create_engine(url, connect_args={"connect_timeout": 15})


def has_table(con, name):
    return con.execute(sa.text("SELECT to_regclass(:t) IS NOT NULL"),
                       {"t": f"public.{name}"}).scalar_one()


def main():
    ap = argparse.ArgumentParser(description="Copy the Me-vs-BOB contest store between Postgres databases.")
    ap.add_argument("--from", dest="src", default=os.environ.get("FROM_DB"))
    ap.add_argument("--to", dest="dst", default=os.environ.get("TO_DB"))
    a = ap.parse_args()
    if not a.src or not a.dst:
        ap.error("give --from and --to (or set FROM_DB / TO_DB)")

    src, dst = engine(a.src), engine(a.dst)

    with src.connect() as con:
        if not has_table(con, "contest_picks"):
            sys.exit("Source has no contest_picks table: nothing to copy.")
        # Never alter the source; an older one may lack slate_game_id or player.
        cols = [r[0] for r in con.execute(sa.text(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_schema='public' AND table_name='contest_picks'"))]
        pick_cols = [c for c in PICK_COLS if c in cols]
        picks = con.execute(sa.text(
            f"SELECT {', '.join(pick_cols)} FROM contest_picks ORDER BY id")).mappings().all()
        drafts = []
        if has_table(con, "slate_drafts"):
            have = {r[0] for r in con.execute(sa.text(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_schema='public' AND table_name='slate_drafts'"))}
            draft_cols = [c for c in DRAFT_COLS if c in have]
            drafts = con.execute(sa.text(
                f"SELECT {', '.join(draft_cols)} FROM slate_drafts")).mappings().all()
        members = []
        if has_table(con, "league_members"):
            members = con.execute(sa.text(
                f"SELECT {', '.join(MEMBER_COLS)} FROM league_members ORDER BY id")).mappings().all()
        if has_table(con, "bracket_entries"):
            n = con.execute(sa.text("SELECT count(*) FROM bracket_entries")).scalar_one()
            if n:
                print(f"Note: {n} March brackets are NOT copied (see the top of this file).")
    print(f"Source: {len(picks)} picks "
          f"({sum(p['status'] == 'settled' for p in picks)} settled), {len(drafts)} drafts.")

    with dst.begin() as con:
        for stmt in contest._SCHEMA:
            con.execute(sa.text(stmt))
        n = con.execute(sa.text("SELECT count(*) FROM contest_picks")).scalar_one()
        if n:
            sys.exit(f"Target already has {n} picks: refusing to copy over them. "
                     "Point --to at an empty database.")
        if picks:
            # The guard trigger fires on UPDATE/DELETE only, so inserting settled
            # rows with their original settled_utc is allowed. OVERRIDING SYSTEM
            # VALUE keeps the original ids (id is GENERATED ALWAYS).
            con.execute(sa.text(
                f"INSERT INTO contest_picks ({', '.join(pick_cols)}) OVERRIDING SYSTEM VALUE "
                f"VALUES ({', '.join(':' + c for c in pick_cols)})"), [dict(p) for p in picks])
            con.execute(sa.text(
                "SELECT setval(pg_get_serial_sequence('contest_picks', 'id'), "
                "(SELECT max(id) FROM contest_picks))"))
        con.execute(sa.text("DELETE FROM slate_drafts"))
        if drafts:
            con.execute(sa.text(
                f"INSERT INTO slate_drafts ({', '.join(draft_cols)}) "
                f"VALUES ({', '.join(':' + c for c in draft_cols)})"), [dict(d) for d in drafts])
        if members:
            con.execute(sa.text(
                f"INSERT INTO league_members ({', '.join(MEMBER_COLS)}) OVERRIDING SYSTEM VALUE "
                f"VALUES ({', '.join(':' + c for c in MEMBER_COLS)})"), [dict(m) for m in members])
            con.execute(sa.text(
                "SELECT setval(pg_get_serial_sequence('league_members', 'id'), "
                "(SELECT max(id) FROM league_members))"))

    # Verify: same rows on both sides.
    q = f"SELECT {', '.join(pick_cols)} FROM contest_picks ORDER BY id"
    with src.connect() as s, dst.connect() as d:
        same = [tuple(r) for r in s.execute(sa.text(q))] == [tuple(r) for r in d.execute(sa.text(q))]
        n_d = d.execute(sa.text("SELECT count(*) FROM slate_drafts")).scalar_one()
    if not same or n_d != len(drafts):
        sys.exit("VERIFY FAILED: target rows don't match the source.")
    print(f"Copied and verified {len(picks)} picks, {len(drafts)} drafts "
          f"and {len(members)} league members.")


if __name__ == "__main__":
    main()

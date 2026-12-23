# slate_bobs.py — freeze BOB-B's and BOB-I's picks for the Me vs The BOBs slate.
#
# bob_daily.py picks the week's 10 games and freezes BOB's pick for each. This
# runs after it in the same daily job and does the same for BOB-B and BOB-I, so
# on Sunday all three commit to the whole week from the same information and you
# play against three picks that can't move.
#
# Same honesty rules as everywhere else: first freeze wins, a game that has
# tipped is never predicted, and nothing is backfilled. If a system can't predict
# a game today (no box scores yet, say), only that system is tried again on the
# next run, until tip-off.
#
# No API calls: bob_b/shadow.py has already refreshed the box scores.
#
# Output: data/slates/bobs/<slate_id>.csv (slate_contest.BOBS_COLUMNS)
#
# Usage:
#   python slate_bobs.py              # after bob_daily.py and the shadow steps
#   python slate_bobs.py --dry-run

import argparse
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import cbbd
import game_model as gm
import slate_contest as sc


def bob_i_probs(games, ratings):
    """BOB-I's P(home) by game_id (empty if its model isn't trained)."""
    from bob_i import model_i as mi
    art = mi.load_model()
    if art is None:
        return {}
    p = mi.predict_matchups(games, ratings, art)
    return {g: float(x) for g, x in zip(games["game_id"], p) if np.isfinite(x)}


def bob_b_probs(games, ratings, state, now):
    """BOB-B's P(home) by game_id (empty without its model or box scores)."""
    from bob_b import model_b as mb
    from bob_b import shadow
    art = mb.load_model_b()
    if art is None or state.empty:
        return {}
    rows = shadow.shadow_rows(games, state, ratings, art["model"],
                              art["meta"]["features"], now)
    return dict(zip(rows["game_id"], rows["p_home_b"].astype(float)))


def freeze(slate, store, probs, now):
    """Pure: add each system's pick for untipped slate games it hasn't frozen
    yet. ``probs`` is {"b": {game_id: P(home)}, "i": {...}}. Returns
    (store, picks added)."""
    s = store.set_index("game_id").astype(object)
    stamp = now.astimezone(timezone.utc).isoformat(timespec="seconds")
    added = 0
    for g in slate.to_dict("records"):
        if sc.is_locked(g["date"], g["tip_et"], now):
            continue
        for x, p_by_game in probs.items():
            p = p_by_game.get(g["game_id"])
            have = g["game_id"] in s.index and pd.notna(s.at[g["game_id"], f"bob_{x}_pick"])
            if p is None or have:
                continue
            s.loc[g["game_id"], [f"bob_{x}_pick", f"bob_{x}_prob", f"bob_{x}_utc"]] = [
                g["home"] if p >= 0.5 else g["away"], round(max(p, 1 - p), 4), stamp]
            added += 1
    s.index.name = "game_id"
    return s.reset_index()[sc.BOBS_COLUMNS], added


def run(dry_run=False):
    now = datetime.now(timezone.utc)
    today = now.astimezone(cbbd.ET).date()
    slates = sc.load_slates()
    if slates.empty:
        return 0
    is_open = [not sc.is_locked(d, t, now) for d, t in zip(slates["date"], slates["tip_et"])]
    ratings = gm.load_ratings()
    from bob_b.shadow import next_game_availability
    availability = {s: next_game_availability(int(s), today)
                    for s in slates.loc[is_open, "season"].unique()}
    total = 0
    for sid, slate in slates[is_open].groupby("slate_id"):
        season = int(slate["season"].iloc[0])
        r = ratings[ratings["YEAR"] == season]
        path = os.path.join(sc.SLATE_DIR, sc.BOBS_SUBDIR, f"{sid}.csv")
        store = pd.read_csv(path) if os.path.exists(path) \
            else pd.DataFrame(columns=sc.BOBS_COLUMNS)
        probs = {"b": bob_b_probs(slate, r, availability[season], now),
                 "i": bob_i_probs(slate, r)}
        store, added = freeze(slate, store, probs, now)
        print(f"  slate {sid}: {added} BOB-B / BOB-I picks frozen", flush=True)
        if dry_run:
            print(store.to_string(index=False))
        elif added:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            store.to_csv(path, index=False)
        total += added
    return total


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Freeze BOB-B / BOB-I slate picks")
    ap.add_argument("--dry-run", action="store_true")
    run(dry_run=ap.parse_args().dry_run)

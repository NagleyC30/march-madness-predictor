# bob_b/shadow.py — run BOB-B live in SHADOW mode next to BOB.
#
# BOB's record is untouched. Each morning, after bob_daily.py has frozen BOB's
# picks, this freezes BOB-B's probability for the same games into its own file.
# Results come from BOB's file by game_id (BOB already settles them), so the two
# are always scored on identical games.
#
#   1. Update this season's box scores (1 CBBD call per new day).
#   2. Availability going into each team's next game (availability.py).
#   3. Optional hand-entered news from data/bob_b/injury_overrides.csv.
#   4. For every game BOB froze today that BOB-B hasn't: P(home) from BOB-B.
#
# Same honesty rules as BOB: first freeze wins, only games not yet tipped.
# Rows that used an override are marked, because the backtest can't vouch for
# overrides; the record is shown with and without them.
#
# Output: data/season/predictions_b_<season>.csv
#   game_id, date, home, away, p_home_b, bob_b_pick, home_miss_prod,
#   away_miss_prod, home_missing, away_missing, override_notes, frozen_utc
#
# Usage:
#   python -m bob_b.shadow              # after bob_daily.py
#   python -m bob_b.shadow --dry-run

import argparse
import os
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd

import bob_daily as bd
import cbbd
import game_model as gm
from bob_b import availability as av
from bob_b import box_scores as bx
from bob_b import model_b as mb

OVERRIDES_FILE = os.path.join("data", "bob_b", "injury_overrides.csv")
OVERRIDE_COLUMNS = ["date", "team", "name", "athlete_id", "status", "source", "note"]
SHADOW_COLUMNS = ["game_id", "date", "home", "away", "p_home_b", "bob_b_pick",
                  "home_miss_prod", "away_miss_prod", "home_missing", "away_missing",
                  "override_notes", "frozen_utc"]


def shadow_path(season):
    return os.path.join(bd.SEASON_DIR, f"predictions_b_{season}.csv")


def load_overrides(today, path=OVERRIDES_FILE):
    """Today's overrides only (news goes stale fast). Team names are CBBD's,
    as in the box scores."""
    if not os.path.exists(path):
        return pd.DataFrame(columns=OVERRIDE_COLUMNS)
    o = pd.read_csv(path, keep_default_na=False)
    return o[o["date"].astype(str) == today.isoformat()]


def shadow_rows(todays, state, ratings, model, features, now):
    """Pure: BOB's frozen rows for today + next-game availability (indexed by
    Barttorvik team) -> BOB-B rows. Games where either team has no box history
    get NaN availability and are skipped (no silent zero-filling)."""
    r = ratings.set_index("TEAM")
    stamp = now.astimezone(timezone.utc).isoformat(timespec="seconds")
    out = []
    for g in todays.to_dict("records"):
        h, a = g["home"], g["away"]
        if h not in state.index or a not in state.index or h not in r.index or a not in r.index:
            continue
        hs, as_ = state.loc[h], state.loc[a]
        rating_diff = (r.loc[h, features].to_numpy(float) - r.loc[a, features].to_numpy(float))
        hc = 0.0 if g["neutral"] else 1.0
        x = np.concatenate([rating_diff, [hc], av.diff_features(hs, as_)])[None, :]
        p = float(model.predict_proba(x)[0, list(model.classes_).index(1)])
        out.append({
            "game_id": g["game_id"], "date": g["date"], "home": h, "away": a,
            "p_home_b": round(p, 4), "bob_b_pick": h if p >= 0.5 else a,
            "home_miss_prod": hs["MISS_PROD"], "away_miss_prod": as_["MISS_PROD"],
            "home_missing": hs["missing"], "away_missing": as_["missing"],
            "override_notes": "; ".join(filter(None, [hs.get("override_notes", ""),
                                                      as_.get("override_notes", "")])),
            "frozen_utc": stamp,
        })
    return pd.DataFrame(out, columns=SHADOW_COLUMNS)


def next_game_availability(season, today):
    """Every team's availability going into its next game, indexed by its
    Barttorvik name, with today's news overrides applied."""
    box = bx.load_box(season)
    if box.empty:
        return pd.DataFrame()
    state = av.next_game_state(av.availability_table(box))
    state["override_notes"] = ""
    state, notes = av.apply_overrides(state, load_overrides(today), box)
    for n in notes:
        print(f"  override: {n}", flush=True)
        team = n.split(":")[0]
        if not n.startswith("skip") and (season, team) in state.index:
            state.at[(season, team), "override_notes"] = n

    # Map box (CBBD) team names onto Barttorvik names, matching BOB's file.
    matcher = mb.torvik_matcher()
    state = state.reset_index()
    state["team"] = [matcher.match(t) for t in state["team"]]
    return state[state["team"].notna()].drop_duplicates("team").set_index("team")


def run(today=None, dry_run=False):
    now = datetime.now(timezone.utc)
    today = today or now.astimezone(cbbd.ET).date()
    season = bd.season_for(today)
    art = mb.load_model_b()
    if art is None:
        raise SystemExit(f"No {mb.MODEL_B_FILE}. Train it: python -m bob_b.model_b train")
    model, features = art["model"], art["meta"]["features"]

    key = cbbd.get_key()
    if not dry_run:
        bx.update_season(season, key, through=today - timedelta(days=1))
    state = next_game_availability(season, today)

    bob = bd.load_predictions(season)
    store = pd.read_csv(shadow_path(season)) if os.path.exists(shadow_path(season)) \
        else pd.DataFrame(columns=SHADOW_COLUMNS)
    todays = bob[(bob["date"] == today.isoformat())
                 & ~bob["game_id"].isin(set(store["game_id"]))]
    todays = todays[[datetime.fromisoformat(s) > now for s in todays["start_utc"]]]

    ratings = gm.load_ratings()
    ratings = ratings[ratings["YEAR"] == season]
    new = shadow_rows(todays, state, ratings, model, features, now)
    print(f"  BOB-B shadow: {len(new)} new predictions for {today}", flush=True)
    if dry_run:
        print(new.head(20).to_string(index=False))
        return new
    out = new if store.empty else pd.concat([store, new], ignore_index=True)
    os.makedirs(bd.SEASON_DIR, exist_ok=True)
    out.to_csv(shadow_path(season), index=False)
    return new


def main(argv=None):
    ap = argparse.ArgumentParser(description="Freeze BOB-B shadow predictions")
    ap.add_argument("--date", type=date.fromisoformat, default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    run(today=a.date, dry_run=a.dry_run)


if __name__ == "__main__":
    main()

# bob_i/shadow.py — run BOB-I live next to BOB, and freeze its calls.
#
# Each morning, after bob_daily.py has frozen BOB's picks, this freezes BOB-I's
# for the same games into its own file. BOB's record is untouched, and results
# come from BOB's file by game_id, so all systems are scored on identical games.
#
# For every game BOB froze today that BOB-I hasn't (and that hasn't tipped):
#   p_home_i      BOB-I's P(home wins) (maximum-entropy model, model_i.py)
#   entropy_bits  its uncertainty, H(p)
#   p_mkt_home    the market's vig-free P(home), from the moneyline BOB froze
#   kl_bits       KL(BOB-I || market): how much BOB-I disagrees, in bits
#   tier          EDGE (bet 1u, kl_bits >= the frozen threshold), LOCK (H <= 0.469
#                 bits, i.e. >= 90%) or PASS
#
# Same honesty rules as BOB: first freeze wins, untipped games only, and the
# KL threshold comes from data/bob_i/policy.json, which is only re-tuned
# between seasons. No API calls: everything comes from files BOB already wrote.
#
# Output: data/season/predictions_i_<season>.csv
#
# Usage:
#   python -m bob_i.shadow              # after bob_daily.py
#   python -m bob_i.shadow --date 2026-12-21 --dry-run

import argparse
import os
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd

import bob_daily as bd
import cbbd
import game_model as gm
from bob_i import compare as cmp
from bob_i import info
from bob_i import model_i as mi
from bob_i import policy as pol

SHADOW_COLUMNS = ["game_id", "date", "home", "away", "neutral", "p_home_i", "bob_i_pick",
                  "bob_i_prob", "entropy_bits", "p_mkt_home", "kl_bits", "tier",
                  "bet_team", "bet_price", "kl_threshold", "model_k", "frozen_utc",
                  "ratings_as_of"]


def shadow_path(season):
    return os.path.join(bd.SEASON_DIR, f"predictions_i_{season}.csv")


def shadow_rows(todays, ratings, art, k_bits, now, ratings_as_of=""):
    """Pure: BOB's frozen rows (home, away, neutral, ml_home, ml_away, ...) ->
    BOB-I rows. Games with an unrated team are skipped."""
    if todays.empty:
        return pd.DataFrame(columns=SHADOW_COLUMNS)
    p = mi.predict_matchups(todays, ratings, art)
    g = todays.assign(p_i=p)
    g = g[g["p_i"].notna()].copy()
    mkt = pd.DataFrame({"HOME": g["home"].to_numpy(), "AWAY": g["away"].to_numpy(),
                        "ML_HOME": g["ml_home"].to_numpy(float),
                        "ML_AWAY": g["ml_away"].to_numpy(float)})
    mkt["P_MKT"] = info.devig_home(mkt["ML_HOME"], mkt["ML_AWAY"])
    mkt = cmp.drop_suspect_live_lines(mkt, ratings)
    pi, q = g["p_i"].to_numpy(float), mkt["P_MKT"].to_numpy(float)
    has_q = np.isfinite(q)
    kl = np.where(has_q, info.kl_bits(pi, np.where(has_q, q, 0.5)), np.nan)
    tiers = pol.tier(pi, q, k_bits)
    home_side = pi >= np.where(has_q, q, 0.5)
    bet_team = np.where(tiers == "EDGE", np.where(home_side, g["home"], g["away"]), "")
    bet_price = np.where(tiers == "EDGE", np.where(home_side, mkt["ML_HOME"], mkt["ML_AWAY"]),
                         np.nan)
    stamp = now.astimezone(timezone.utc).isoformat(timespec="seconds")
    return pd.DataFrame({
        "game_id": g["game_id"].to_numpy(), "date": g["date"].to_numpy(),
        "home": g["home"].to_numpy(), "away": g["away"].to_numpy(),
        "neutral": g["neutral"].to_numpy(),
        "p_home_i": np.round(pi, 4),
        "bob_i_pick": np.where(pi >= 0.5, g["home"], g["away"]),
        "bob_i_prob": np.round(np.maximum(pi, 1 - pi), 4),
        "entropy_bits": np.round(info.entropy_bits(pi), 4),
        "p_mkt_home": np.round(q, 4), "kl_bits": np.round(kl, 5), "tier": tiers,
        "bet_team": bet_team, "bet_price": bet_price, "kl_threshold": k_bits,
        "model_k": art["meta"]["k"], "frozen_utc": stamp, "ratings_as_of": ratings_as_of,
    }, columns=SHADOW_COLUMNS)


def run(today=None, dry_run=False):
    now = datetime.now(timezone.utc)
    today = today or now.astimezone(cbbd.ET).date()
    season = bd.season_for(today)
    art = mi.load_model()
    if art is None:
        raise SystemExit(f"No {mi.MODEL_FILE}. Train it: python -m bob_i.model_i train")
    k_bits = float(pol.load_policy()["rules"]["BOB-I"]["threshold"])

    bob = bd.load_predictions(season)
    path = shadow_path(season)
    store = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=SHADOW_COLUMNS)
    todays = bob[(bob["date"] == today.isoformat())
                 & ~bob["game_id"].isin(set(store["game_id"]))]
    todays = todays[[datetime.fromisoformat(s) > now for s in todays["start_utc"]]]

    ratings = gm.load_ratings()
    ratings = ratings[ratings["YEAR"] == season]
    # Same ratings snapshot BOB just froze from (bob_daily refuses stale ones).
    as_of = str(todays["ratings_as_of"].iloc[0]) if len(todays) else ""
    new = shadow_rows(todays, ratings, art, k_bits, now, as_of)
    n_edge = int((new["tier"] == "EDGE").sum())
    n_lock = int((new["tier"] == "LOCK").sum())
    print(f"  BOB-I: {len(new)} new predictions for {today} "
          f"({n_edge} EDGE bets, {n_lock} LOCKs, KL threshold {k_bits} bits)", flush=True)
    if dry_run:
        print(new.head(25).to_string(index=False))
        return new
    out = new if store.empty else pd.concat([store, new], ignore_index=True)
    os.makedirs(bd.SEASON_DIR, exist_ok=True)
    out.to_csv(path, index=False)
    return new


def main(argv=None):
    ap = argparse.ArgumentParser(description="Freeze BOB-I's live calls")
    ap.add_argument("--date", type=date.fromisoformat, default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    run(today=a.date, dry_run=a.dry_run)


if __name__ == "__main__":
    main()

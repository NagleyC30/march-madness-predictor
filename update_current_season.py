# update_current_season.py — Pull the in-progress season's Barttorvik ratings
# into data/ratings.csv so the Game Predictor can forecast the upcoming year's
# games (project checklist item 5).
#
# The general Game Predictor is trained on completed seasons (2008-2026). This
# adds the CURRENT season (2026-27 = year 2027) using Barttorvik's live/preseason
# T-Rank ratings, which refresh as games are played — re-run this any time to
# pull the latest numbers. The trained model doesn't change (the new season has
# no completed games to learn from); it simply gains a set of ratings to predict
# from, so head-to-head predictions for the new season work immediately.
#
# Barttorvik publishes preseason ratings months before tip-off, but the schedule
# (super_sked) only appears closer to the season. When it does, scheduled-game
# prediction can be layered on; until then this enables any 2026-27 matchup.
#
# Usage:
#   python update_current_season.py          # auto-detect next season, refresh
#   python update_current_season.py 2027     # a specific season
#   python update_current_season.py --remove 2027   # drop it again

import json
import os
import sys
from datetime import date, datetime, timezone

import pandas as pd

import fetch_data as fd

DATA_DIR = "data"
RATINGS_FILE = os.path.join(DATA_DIR, "ratings.csv")
# When the current season's rows in ratings.csv were last pulled from
# Barttorvik. bob_daily.py reads it to refuse predicting from stale ratings.
STAMP_FILE = os.path.join(DATA_DIR, "ratings_as_of.json")
META = ("YEAR", "TEAM", "CONF")


def _base_features(ratings):
    return [c for c in ratings.columns if c not in META]


def _write(ratings):
    ratings.sort_values(["YEAR", "TEAM"]).to_csv(RATINGS_FILE, index=False)


def write_stamp(year, as_of=None, source="barttorvik", path=None):
    """Record that ``year``'s ratings in ratings.csv are as of ``as_of``."""
    stamp = {"season": int(year), "as_of": (as_of or date.today()).isoformat(),
             "source": source,
             "fetched_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    with open(path or STAMP_FILE, "w") as f:
        json.dump(stamp, f, indent=2)
        f.write("\n")
    return stamp


def read_stamp(path=None):
    """The stamp dict, or None if there isn't one (or it's unreadable)."""
    try:
        with open(path or STAMP_FILE) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def remove_season(year):
    ratings = pd.read_csv(RATINGS_FILE)
    before = len(ratings)
    ratings = ratings[ratings["YEAR"] != year]
    _write(ratings)
    print(f"Removed {before - len(ratings)} rows for {year}. "
          f"ratings.csv now {sorted(ratings['YEAR'].unique())}")


def schedule_available(year):
    """Whether Barttorvik has published this season's super_sked.csv yet.

    Before it's published the URL still answers 200, but with a tiny HTML page
    that redirects to the preseason ratings (seen 2026-11-01 for 2027), so the
    download "succeeds" and parses to zero games. Treat that as not published.
    (The weekly slate doesn't need this file: weekly_slate.py reads the daily
    schedule pages, which list games as soon as they're scheduled.)"""
    try:
        text = fd._download(year, "super_sked")
    except Exception:
        return False
    return not text.lstrip().startswith("<") and len(text) > 1000


def current_season(today=None):
    """The in-progress season's year (the year it ends in). A season is named for
    its spring (2026-27 = 2027); the next one's preseason ratings appear from
    ~June, so from June on we target next spring, before June this spring."""
    today = today or date.today()
    return today.year + 1 if today.month >= 6 else today.year


def update(year=None):
    ratings = pd.read_csv(RATINGS_FILE)
    base = _base_features(ratings)
    if year is None:
        year = current_season()

    print(f"Fetching Barttorvik ratings for {year} "
          f"(season {year - 1}-{str(year)[-2:]})…", flush=True)
    try:
        new = fd.parse_team_results(year)
    except Exception as e:  # noqa: BLE001 — surface a clean message
        print(f"Could not fetch {year} ratings: {e}")
        print("Barttorvik may not have published this season yet — try again later.")
        return False

    # Align to the committed schema: every model feature must be present; keep
    # exactly those columns so ratings.csv stays uniform for the pickled model.
    missing = [c for c in base if c not in new.columns]
    if missing:
        print(f"Schema drift — {year} is missing model features {missing}. "
              "Not updating ratings.csv (investigate before forcing).")
        return False
    new = new[list(META) + base]
    n_null = int(new[base].isna().sum().sum())
    if n_null:
        print(f"Warning: {n_null} null feature values in {year} ratings.")

    # Refresh: drop any prior copy of this season, then append the fresh pull.
    ratings = pd.concat([ratings[ratings["YEAR"] != year], new], ignore_index=True)
    _write(ratings)
    write_stamp(year)

    print(f"\nMerged {len(new)} teams for {year}. "
          f"ratings.csv now covers {sorted(ratings['YEAR'].unique())}.")
    print(f"Stamped {STAMP_FILE} as of {date.today()}.")
    return True


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "--remove":
        remove_season(int(args[1]))
    else:
        sys.exit(0 if update(int(args[0]) if args else None) else 1)

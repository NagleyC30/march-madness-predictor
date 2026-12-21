# freeze_bracket.py — lock BOB's bracket after the Opening Round and before the
# round of 64.
#
# When: between the last Opening Round game (2027: March 17) and the first
# round-of-64 tip (2027: March 18). The 12 Opening Round winners are real by
# then, so BOB's bracket starts from the actual field of 64, the way most pools
# work.
#
# Honesty rules (same as the daily job's "first freeze wins"):
#   * every play-in game must be final (results come from CBBD, not typed in);
#   * no round-of-64 game may have started: if one has, nothing is frozen;
#   * an existing freeze is never overwritten. Commit and push the files right
#     away; the git history is the audit trail.
#
# The model: the production window from data/window_summary.csv (the same pick
# precompute.py makes), trained only on tournaments before this one.
#
# Usage:   python freeze_bracket.py            # the unplayed field (e.g. 2027)
#          python freeze_bracket.py 2027
# Needs:   the field in KenPom Barttorvik.csv (see check_field) and a CBBD key.
# Writes:  data/bracket_frozen_<year>.csv, data/bracket_frozen_play_in_<year>.csv

import os
import sys
from datetime import datetime, timezone

import pandas as pd

import cbbd
import mm_model as mm
from fetch_tourney_results import HIST_ALIASES

DATA_DIR = "data"


def frozen_paths(year):
    return (os.path.join(DATA_DIR, f"bracket_frozen_{year}.csv"),
            os.path.join(DATA_DIR, f"bracket_frozen_play_in_{year}.csv"))


def play_in_pairs(field):
    """[(team_a, team_b)] for every play-in slot in the field."""
    pairs = []
    for q in sorted(field.loc[field["QUAD NO"] != 0, "QUAD NO"].unique()):
        for _, grp in mm.play_in_slots(field[field["QUAD NO"] == q]).items():
            pairs.append(tuple(grp["TEAM"]))
    return pairs


def _start(g):
    return datetime.fromisoformat(str(g["startDate"]).replace("Z", "+00:00"))


def play_in_results(raw_games, field, now):
    """Opening Round winners from CBBD games, and the reasons not to freeze.

    raw_games: CBBD /games rows for the season. Returns (winners, problems):
    winners is a set of team names; problems is a list of strings (empty = OK
    to freeze). Pure, so it can be tested without the network."""
    year = int(field["YEAR"].iloc[0])
    matcher = cbbd.TeamMatcher(set(field["TEAM"]), HIST_ALIASES)
    pairs = {frozenset(p): p for p in play_in_pairs(field)}
    winners, problems, seen = set(), [], set()
    for g in raw_games:
        if g.get("tournament") != "NCAA":
            continue
        a, b = matcher.match(g["homeTeam"]), matcher.match(g["awayTeam"])
        key = frozenset((a, b))
        if key in pairs:
            seen.add(key)
            if g.get("status") != "final":
                problems.append(f"play-in {a} vs {b} isn't final yet")
            else:
                winners.add(a if g["homePoints"] > g["awayPoints"] else b)
        elif _start(g) <= now or g.get("status") in ("final", "in_progress"):
            problems.append(f"the round of 64 has started ({g['homeTeam']} vs "
                            f"{g['awayTeam']}, {g['startDate']}): too late to freeze")
    for key, (a, b) in pairs.items():
        if key not in seen:
            problems.append(f"no CBBD game found for play-in {a} vs {b}")
    if not pairs:
        problems.append(f"{year}: the field has no play-in slots")
    return winners, problems


def production_window():
    path = os.path.join(DATA_DIR, "window_summary.csv")
    if os.path.exists(path):
        s = pd.read_csv(path)
        return s.loc[s["indep_acc"].idxmax(), "window"]
    return "all_prior"


def freeze(year, winners, df=None, now=None):
    """Train, simulate with the real play-in winners, and write the frozen
    files. Refuses to overwrite an existing freeze."""
    out, out_pi = frozen_paths(year)
    if os.path.exists(out):
        raise SystemExit(f"{out} already exists. A freeze is never overwritten.")
    df = mm.load_data() if df is None else df
    features = mm.get_features(df)
    rows, years = mm.build_all_matchups(df)
    if year in years:
        raise SystemExit(f"{year} already has results; nothing to freeze.")
    window = production_window()
    train_years = mm.get_train_years_for_window(years, year, mm.TRAINING_WINDOWS[window])
    train = mm.build_model_dataset([r for r in rows if r["YEAR"] in train_years], df, features)
    model, model_name, cv = mm.train_best_model(train, features)

    field = df[df["YEAR"] == year]
    play_in = []
    pred = pd.DataFrame(mm.simulate_full_bracket(
        field, model, year, features, play_in_rows=play_in, play_in_winners=winners))
    stamp = (now or datetime.now(timezone.utc)).isoformat(timespec="seconds")
    pred["IMPLIED_LINE"] = [
        mm.prob_to_american_odds(p if w == h else 1 - p)
        for p, w, h in zip(pred["PROB_HIGH_WINS"], pred["PRED_WINNER"], pred["TEAM_HIGH"])]
    pred["WINDOW"], pred["MODEL"], pred["FROZEN_UTC"] = window, model_name, stamp
    pi = pd.DataFrame(play_in).assign(FROZEN_UTC=stamp)
    if not pi["PLAYED"].all():
        raise SystemExit("some play-ins are still predicted, not real; not freezing")
    pred.to_csv(out, index=False)
    pi.to_csv(out_pi, index=False)
    champ = pred.loc[pred["ROUND"] == "Championship", "PRED_WINNER"].iloc[0]
    print(f"Froze {year} at {stamp}: window {window}, {model_name} (cv {cv:.3f}), "
          f"trained on {min(train_years)}-{max(train_years)}. Champion: {champ}.")
    print(f"Wrote {out} and {out_pi}. Commit and push them now.")
    return pred


def main(argv):
    df = mm.load_data()
    _, years = mm.build_all_matchups(df)
    unplayed = sorted(set(int(y) for y in df["YEAR"].unique()) - set(years))
    year = int(argv[0]) if argv else (unplayed[-1] if unplayed else None)
    if year is None:
        raise SystemExit("No unplayed field in KenPom Barttorvik.csv.")
    field = df[df["YEAR"] == year]
    problems = mm.check_field(field)
    if problems:
        raise SystemExit(f"The {year} field doesn't fit a bracket: " + "; ".join(problems))
    raw = cbbd.api_get("/games", {"season": year, "seasonType": "postseason"},
                       cbbd.get_key())
    winners, problems = play_in_results(raw, field, datetime.now(timezone.utc))
    if problems:
        print(f"Not freezing {year}:")
        for p in problems:
            print("  -", p)
        sys.exit(1)
    print(f"Opening Round winners ({len(winners)}): {', '.join(sorted(winners))}")
    freeze(year, winners, df)


if __name__ == "__main__":
    main(sys.argv[1:])

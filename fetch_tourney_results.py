# fetch_tourney_results.py — NCAA tournament results from CBBD, and the ROUND
# column of `KenPom Barttorvik.csv` worked out from them.
#
# Why: the bracket models learn from ROUND (how far each team went). It was
# typed in by hand per year, and the 2026 rows were still 0 (not played), so the
# 2026 tournament wasn't in any backtest. CBBD has every tournament game since
# 2008, so ROUND can be derived instead of typed, and checked.
#
# ROUND encoding (same as the existing file):
#   68 lost in the First Four (or the old opening-round game)
#   64 lost in the round of 64, 32 lost in the round of 32, ... 2 runner-up
#    1 champion
#
# How a team's ROUND is worked out: count its wins outside the First Four. A
# team that lost after w such wins went out at 64 / 2**w; six wins = champion.
# Play-in games (column FIRST_FOUR: the First Four through 2026, the 12-game
# Opening Round of the 76-team field from 2027) are the first len - 63 games;
# their losers get 68. Run it after the tournament: it needs all 63 main games.
#
# Usage (needs a CBBD key, like the other fetchers — CBBD_API_KEY or .cbbd_key):
#   python fetch_tourney_results.py --check 2008 2025   # derived ROUND == file?
#   python fetch_tourney_results.py --fill 2026         # write ROUND for 2026
#   python fetch_tourney_results.py 2008 2026           # just the games CSV
#
# Every run (re)writes data/tourney_games_cbbd.csv for the years fetched (other
# years already in the file are kept): one row per tournament game with
# Barttorvik team names, seeds, scores, round and region.

import csv
import os
import re
import sys

import pandas as pd

import cbbd

DATA_FILE = "KenPom Barttorvik.csv"
OUT_PATH = os.path.join("data", "tourney_games_cbbd.csv")
NO_TOURNEY = {2020}

# CBBD names -> the Barttorvik name used in KenPom Barttorvik.csv for that era.
# (Barttorvik's own names change over time, e.g. "North Carolina St." in the
# historical file but "N.C. State" in today's ratings, so these live here rather
# than in cbbd.ALIASES, which serves the live daily job.)
HIST_ALIASES = {
    "NC State": "North Carolina St.",
    "Long Island University": "LIU Brooklyn",
    "Detroit Mercy": "Detroit",
    "Charleston": "College of Charleston",
    "Louisiana": "Louisiana Lafayette",
    "St. Francis (PA)": "Saint Francis",
    "California Baptist": "Cal Baptist",
    "Queens University": "Queens",
    "Pennsylvania": "Penn",
}

ROUND_ORDER = ["First Four", "R64", "R32", "S16", "E8", "F4", "Championship"]


def fetch_year(year, key):
    raw = cbbd.api_get("/games", {"season": year, "seasonType": "postseason"}, key)
    return [g for g in raw if g.get("tournament") == "NCAA"
            and (g.get("status") == "final" or _no_contest(g))]


def _no_contest(g):
    """2021 Oregon vs VCU: ruled a no-contest (COVID), Oregon advanced. CBBD
    keeps it as 'scheduled' with a 1-0 score; the existing file counts it as an
    Oregon win (VCU = 64), so we do too, flagged NO_CONTEST."""
    return "uncontested" in (g.get("gameNotes") or "").lower()


def _region(notes):
    m = re.search(r"\b(East|West|South|Midwest|Southeast|Southwest)\s+Region",
                  notes or "", re.I)
    return m.group(1).title() if m else ""


def tidy_games(year, raw, teams):
    """CBBD games -> one row per game with Barttorvik names (teams = that
    year's rows of KenPom Barttorvik.csv). Raises if a team can't be matched:
    a wrong name would silently corrupt ROUND."""
    matcher = cbbd.TeamMatcher(set(teams["TEAM"]), HIST_ALIASES)
    seed = dict(zip(teams["TEAM"], teams["SEED"]))
    rows = []
    for g in sorted(raw, key=lambda g: g["startDate"]):
        a, b = matcher.match(g["homeTeam"]), matcher.match(g["awayTeam"])
        if a is None or b is None:
            raise SystemExit(f"{year}: can't match {g['homeTeam']!r} / "
                             f"{g['awayTeam']!r} to a Barttorvik team. Add it "
                             f"to HIST_ALIASES.")
        pa, pb = g.get("homePoints"), g.get("awayPoints")
        nc = _no_contest(g)
        if nc:
            pa, pb = (1, 0) if g.get("homeWinner") else (0, 1)
        if pa is None or pb is None or pa == pb:
            raise SystemExit(f"{year}: no result for {a} vs {b}")
        rows.append({
            "YEAR": year, "DATE": g["startDate"][:10], "CBBD_ID": g["id"],
            "TEAM_A": a, "SEED_A": int(seed[a]), "PTS_A": int(pa),
            "TEAM_B": b, "SEED_B": int(seed[b]), "PTS_B": int(pb),
            "WINNER": a if pa > pb else b,
            "FIRST_FOUR": False,              # set below
            "REGION_CBBD": _region(g.get("gameNotes")),
            "NO_CONTEST": nc,
            "NOTES": g.get("gameNotes", ""),
        })
    # Play-in games (First Four 2011-2026, 4 games; Opening Round from 2027,
    # 12 games) all come before the round of 64, and the main bracket is always
    # 63 games, so the play-ins are the first len - 63 games. This doesn't rely on
    # the two teams sharing a seed (2027's automatic-qualifier games may not).
    n_play_in = max(len(rows) - 63, 0)
    for r in rows[:n_play_in]:
        r["FIRST_FOUR"] = True
    return pd.DataFrame(rows)


def label_rounds(games):
    """Add ROUND (First Four, R64 ... Championship) from each team's run."""
    games = games.copy()
    wins = {}
    labels = []
    for r in games.itertuples(index=False):
        if r.FIRST_FOUR:
            labels.append("First Four")
            continue
        n = max(wins.get(r.TEAM_A, 0), wins.get(r.TEAM_B, 0))
        labels.append(ROUND_ORDER[1 + n])
        wins[r.WINNER] = n + 1
    games["ROUND"] = labels
    return games


def derive_round_values(games, teams):
    """{team: ROUND value} in the file's encoding, for every team in the field."""
    main = games[~games["FIRST_FOUR"]]
    out = {}
    for t in teams["TEAM"]:
        played = games[(games["TEAM_A"] == t) | (games["TEAM_B"] == t)]
        if played.empty:
            out[t] = None
            continue
        if not (main["TEAM_A"].eq(t) | main["TEAM_B"].eq(t)).any():
            out[t] = 68                       # lost in the First Four
            continue
        w = int(((main["WINNER"] == t)).sum())
        out[t] = 1 if w == 6 else 64 // (2 ** w)
    return out


def load_years(years, key, df):
    frames, rounds = [], {}
    for y in years:
        teams = df[df["YEAR"] == y]
        if teams.empty:
            print(f"[{y}] not in {DATA_FILE}, skipped")
            continue
        g = label_rounds(tidy_games(y, fetch_year(y, key), teams))
        n_main = int((~g["FIRST_FOUR"]).sum())
        if n_main != 63:
            raise SystemExit(f"[{y}] expected 63 main-bracket games, got {n_main}")
        frames.append(g)
        rounds[y] = derive_round_values(g, teams)
        print(f"[{y}] {len(g)} games ({len(g) - n_main} First Four)")
    return (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()), rounds


def save_games(new):
    if new.empty:
        return
    if os.path.exists(OUT_PATH):
        old = pd.read_csv(OUT_PATH)
        new = pd.concat([old[~old["YEAR"].isin(new["YEAR"].unique())], new])
    new.sort_values(["YEAR", "DATE", "CBBD_ID"]).to_csv(OUT_PATH, index=False)
    print(f"Wrote {OUT_PATH} ({len(new)} games)")


def check(df, rounds):
    """Compare derived ROUND to the file. Returns the number of mismatches."""
    bad = 0
    for y, rv in rounds.items():
        teams = df[df["YEAR"] == y]
        for t, have in zip(teams["TEAM"], teams["ROUND"]):
            want = rv.get(t)
            if want is not None and int(have) != want:
                bad += 1
                print(f"  {y} {t}: file {int(have)}, CBBD {want}")
    print("check:", "all ROUND values match" if not bad else f"{bad} mismatches")
    return bad


def fill(df, rounds, force=False):
    """Write derived ROUND into DATA_FILE for the given years. Only the ROUND
    cells of those years change; every other cell keeps its exact text (a pandas
    round trip would reformat floats, e.g. 7 -> 7.0, across the whole file)."""
    for y, rv in rounds.items():
        mask = df["YEAR"] == y
        if not force and (df.loc[mask, "ROUND"] != 0).any():
            raise SystemExit(f"{y} already has ROUND values; use --force to overwrite")
        missing = [t for t in df.loc[mask, "TEAM"] if rv.get(t) is None]
        if missing:
            raise SystemExit(f"{y}: no tournament game found for {missing}")
    with open(DATA_FILE, newline="") as f:
        rows = list(csv.reader(f))
    head = rows[0]
    iy, it, ir = head.index("YEAR"), head.index("TEAM"), head.index("ROUND")
    changed = 0
    for row in rows[1:]:
        y = int(row[iy])
        if y in rounds:
            row[ir] = str(rounds[y][row[it]])
            changed += 1
    with open(DATA_FILE, "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows(rows)
    for y, rv in rounds.items():
        counts = pd.Series(list(rv.values())).value_counts().sort_index().to_dict()
        print(f"[{y}] ROUND filled: {counts}")
    print(f"Wrote {DATA_FILE} ({changed} rows changed)")


def parse_years(nums):
    nums = [int(a) for a in nums]
    if len(nums) == 2 and nums[0] < nums[1]:
        nums = list(range(nums[0], nums[1] + 1))
    return [y for y in nums if y not in NO_TOURNEY]


def main(argv):
    mode = None
    force = "--force" in argv
    argv = [a for a in argv if a != "--force"]
    if argv and argv[0] in ("--check", "--fill"):
        mode, argv = argv[0], argv[1:]
    if not argv:
        raise SystemExit("Give a year or a year range, e.g. --check 2008 2025")
    key = cbbd.get_key()
    df = pd.read_csv(DATA_FILE)
    games, rounds = load_years(parse_years(argv), key, df)
    save_games(games)
    if mode == "--check":
        sys.exit(1 if check(df, rounds) else 0)
    if mode == "--fill":
        fill(df, rounds, force)


if __name__ == "__main__":
    main(sys.argv[1:])

# bracket_contest.py — the March bracket battle: your 63 picks against the BOBs'.
#
# How a bracket is stored. The field is 64 slots in bracket order (slots 0-15 are
# one region, 1 v 16 first), and the 63 games are numbered 0-62: the round of 64
# is 0-31, then 32-47, 48-55, 56-59, the Final Four is 60-61 and the title game
# is 62. A pick is the SLOT that wins a game, not a team name, so picking "the
# 11 seed" before the Opening Round simply becomes whichever team won its way in.
#
# The daily job runs this file each day from Selection Sunday to the title game:
#   1. build the field from CBBD's NCAA games      data/brackets/field_<year>.csv
#   2. freeze each system's bracket, once          data/brackets/bobs_<year>.csv
#   3. record who won each game                    data/brackets/results_<year>.csv
# Regions 1+2 and 3+4 meet in the Final Four. CBBD doesn't publish that pairing
# in advance, so it goes in data/brackets/semis.csv by hand on Selection Sunday.
#
# Honesty rules, as everywhere: the BOBs freeze after the Opening Round and before
# the first round-of-64 tip, the first freeze wins, and nothing is backfilled.
# Your bracket closes at the same tip (contest.py; the database enforces it).
#
# Usage:  python bracket_contest.py [--dry-run]

import argparse
import os
from datetime import date, datetime, time, timezone

import numpy as np
import pandas as pd

import cbbd
import mm_model as mm

BRACKET_DIR = os.path.join("data", "brackets")
ROUNDS = mm.ALL_ROUND_NAMES
STARTS = dict(zip(ROUNDS, (0, 32, 48, 56, 60, 62)))
SIZES = dict(zip(ROUNDS, (32, 16, 8, 4, 2, 1)))
POINTS = dict(zip(ROUNDS, (10, 20, 40, 80, 160, 320)))
N_GAMES = 63
MAX_POINTS = 1920

FIELD_COLUMNS = ["slot", "region", "seed", "team", "alt", "game_id", "start_utc"]
# file column -> name on the page. "t" is freeze_bracket.py's tournament-only model.
SYSTEMS = {"bob": "BOB", "bob_b": "BOB-B", "bob_i": "BOB-I", "bob_t": "BOB's March model"}


# ── The shape of a bracket ──────────────────────────────────────

def round_of(game):
    return next(r for r in reversed(ROUNDS) if game >= STARTS[r])


def next_game(game):
    """The game this one's winner plays in (None after the title game)."""
    return None if game == N_GAMES - 1 else 32 + game // 2


def feeders(game):
    """The two games whose winners meet here (None in the round of 64)."""
    return None if game < 32 else (2 * (game - 32), 2 * (game - 32) + 1)


def path(slot):
    """The six games a slot would play on the way to the title."""
    out = [slot // 2]
    while next_game(out[-1]) is not None:
        out.append(next_game(out[-1]))
    return out


def meeting(a, b):
    """The game where two slots would meet."""
    return next(g for g in path(a) if g in path(b))


def contestants(game, picks):
    """The two slots in a game, given earlier picks (None = not picked yet)."""
    if game < 32:
        return 2 * game, 2 * game + 1
    return tuple(picks.get(f) for f in feeders(game))


def set_pick(picks, game, slot):
    """A new picks dict with this winner. Changing your mind drops the old team
    from every later game it had won."""
    out, old = dict(picks), picks.get(game)
    out[game] = slot
    g = next_game(game)
    while old is not None and old != slot and g is not None and out.get(g) == old:
        del out[g]
        g = next_game(g)
    return out


def clean(picks):
    """Only picks that make sense: ints, with each winner playing in its game."""
    out = {}
    for g in range(N_GAMES):
        s = picks.get(g, picks.get(str(g)))
        if s is not None and int(s) in contestants(g, out):
            out[g] = int(s)
    return out


def fill_by_seed(picks, field):
    """Fill the empty games with the better seed (the higher slot on a tie)."""
    seed = dict(zip(field["slot"], field["seed"]))
    out = dict(picks)
    for g in range(N_GAMES):
        if g not in out:
            out[g] = min(contestants(g, out), key=lambda s: (seed[s], s))
    return out


# ── Scoring ─────────────────────────────────────────────────────

def score(picks, results):
    """ESPN scoring. {'total', 'possible', round: right picks}. A pick counts
    when that team wins that round, whoever it beat. 'possible' is the most the
    bracket can still finish with."""
    out = {"total": 0, "possible": 0}
    won = {r: {s for g, s in results.items() if round_of(g) == r} for r in ROUNDS}
    for r in ROUNDS:
        out[r] = 0
        for g in range(STARTS[r], STARTS[r] + SIZES[r]):
            s = picks.get(g)
            if s is None:
                continue
            if s in won[r]:
                out[r] += 1
                out["total"] += POINTS[r]
            elif all(results.get(x, s) == s for x in path(s)):      # still alive
                out["possible"] += POINTS[r]
    out["possible"] += out["total"]
    return out


# ── Files ───────────────────────────────────────────────────────

def _file(kind, year, folder=None):
    return os.path.join(folder or BRACKET_DIR, f"{kind}_{year}.csv")


def load_field(year, folder=None):
    p = _file("field", year, folder)
    if not os.path.exists(p):
        return pd.DataFrame(columns=FIELD_COLUMNS)
    return pd.read_csv(p, keep_default_na=False, dtype={"team": str, "alt": str})


def load_results(year, folder=None):
    p = _file("results", year, folder)
    if not os.path.exists(p):
        return {}
    r = pd.read_csv(p)
    return dict(zip(r["game"].astype(int), r["slot"].astype(int)))


def load_bobs(year, folder=None):
    """{system: ({game: slot}, {game: probability})} for each frozen bracket."""
    p = _file("bobs", year, folder)
    if not os.path.exists(p):
        return {}
    b = pd.read_csv(p)
    return {s: (dict(zip(g["game"].astype(int), g["slot"].astype(int))),
                dict(zip(g["game"].astype(int), g["prob"])))
            for s, g in b.groupby("system")}


def years(folder=None):
    folder = folder or BRACKET_DIR
    if not os.path.isdir(folder):
        return []
    return sorted((int(f[6:10]) for f in os.listdir(folder)
                   if f.startswith("field_") and f.endswith(".csv")), reverse=True)


def deadline(field):
    """When brackets close: the first round-of-64 tip."""
    starts = [s for s in field["start_utc"] if s]
    return min(datetime.fromisoformat(s) for s in starts) if starts else None


def closed(field, now=None):
    d = deadline(field)
    return d is None or (now or datetime.now(timezone.utc)) >= d


def blind_game_ids(now=None, folder=None):
    """Round-of-64 games of a bracket that is still open: showing a system's pick
    for one would give away part of its bracket."""
    out = set()
    for y in years(folder)[:1]:
        f = load_field(y, folder)
        if not closed(f, now):
            out |= {g for g in f["game_id"] if g}
    return out


# ── 1. The field ────────────────────────────────────────────────

def load_semis(year, folder=None):
    """[(region, region), (region, region)] for the Final Four, or []."""
    p = os.path.join(folder or BRACKET_DIR, "semis.csv")
    if os.path.exists(p):
        s = pd.read_csv(p)
        s = s[s["year"] == year]
        if len(s) == 2:
            return [tuple(str(x).strip().title() for x in r)
                    for r in s[["region_a", "region_b"]].to_numpy()]
    m = mm.ALL_REGION_MAPS.get(year)
    return [(m[a], m[b]) for a, b in mm.final_four_pairs(m)] if m else []


def _region(g):
    notes = str(g.get("gameNotes") or "")
    return next((r for r in ("Midwest", "East", "West", "South") if f"{r} Region" in notes), None)


def _start(g):
    d = datetime.fromisoformat(str(g["startDate"]).replace("Z", "+00:00"))
    if g.get("startTimeTbd"):       # no time yet: assume the usual noon ET start
        d = datetime.combine(d.astimezone(cbbd.ET).date(), time(12), tzinfo=cbbd.ET)
    return d.astimezone(timezone.utc)


def _winner(g):
    """'home' / 'away' once a game is final with a score, else None."""
    h, a = g.get("homePoints"), g.get("awayPoints")
    if g.get("status") != "final" or h is None or a is None or h == a:
        return None
    return "home" if h > a else "away"


def build_field(raw, semis, match):
    """(field, problems) from CBBD's NCAA games. Two teams on one seed line are
    an Opening Round pair: 'team' is the winner once known, and until then 'alt'
    holds the other one. ``match`` maps a CBBD name to a Barttorvik name."""
    slots, problems = {}, []        # (region, seed) -> {team: won its play-in}
    games = {}                      # (region, seed) -> (game id, start)
    for g in raw:
        region = _region(g)
        seeds = [g.get("homeSeed"), g.get("awaySeed")]
        if region is None:
            continue
        play_in = seeds[0] is not None and seeds[0] == seeds[1]
        for side, seed in zip(("home", "away"), seeds):
            name = g.get(f"{side}Team")
            if seed is None or not name or str(name).upper().startswith("TB"):
                continue
            team = match(name)
            if team is None:
                problems.append(f"unknown team {name}")
                continue
            key = (region, int(seed))
            won = slots.setdefault(key, {})
            if play_in:
                won[team] = won.get(team, False) or _winner(g) == side
            else:
                won[team] = True    # it's in the main bracket
                if None in seeds or sum(seeds) == 17:       # a round-of-64 game
                    games.setdefault(key, (f"cbbd:{g['id']}", _start(g)))
    regions = sorted({r for r, _ in slots})
    if len(regions) != 4:
        return None, problems + [f"found {len(regions)} of 4 regions"]
    if sorted(r for pair in semis for r in pair) != regions:
        return None, problems + [
            "the Final Four pairing is missing: add two rows for this year to "
            "data/brackets/semis.csv (which regions meet)"]
    rows = []
    for region in [r for pair in semis for r in pair]:
        for seed in mm.BRACKET_SEED_ORDER:
            teams = slots.get((region, seed), {})
            winners = [t for t, w in teams.items() if w]
            if not 1 <= len(teams) <= 2 or len(winners) > 1:
                problems.append(f"{region} {seed} seed: {sorted(teams) or 'no team yet'}")
                continue
            # the opponent's listing also names this game while a side is TBD
            game = games.get((region, seed)) or games.get((region, 17 - seed)) or ("", None)
            first = winners[0] if winners else sorted(teams)[0]
            rows.append({"slot": len(rows), "region": region, "seed": seed, "team": first,
                         "alt": "" if winners or len(teams) == 1
                         else next(t for t in teams if t != first),
                         "game_id": game[0],
                         "start_utc": game[1].isoformat() if game[1] else ""})
    if problems:
        return None, problems
    field = pd.DataFrame(rows, columns=FIELD_COLUMNS)
    if deadline(field) is None:
        return None, ["no round-of-64 tip times yet"]
    return field, []


def same_bracket(old, new):
    """An existing field may only fill in play-in winners: slots never move, or
    saved picks would point at other teams."""
    return all(o.region == n.region and o.seed == n.seed
               and ({n.team} | {n.alt}) - {""} <= {o.team, o.alt}
               for o, n in zip(old.itertuples(), new.itertuples()))


# ── 3. Results ──────────────────────────────────────────────────

def build_results(raw, field, match):
    """{game: winning slot}. Where two teams meet tells us the game, and reaching
    a game proves every earlier win (so a no-contest needs no special case)."""
    slot = {}
    for r in field.itertuples(index=False):
        slot[r.team] = r.slot
        if r.alt:
            slot[r.alt] = r.slot
    out = {}
    for g in raw:
        pair = [slot.get(match(g.get(f"{s}Team") or "")) for s in ("home", "away")]
        if None in pair or pair[0] == pair[1]:
            continue
        game = meeting(*pair)
        for s in pair:
            out.update({x: s for x in path(s) if x < game})
        w = _winner(g)
        if w:
            out[game] = pair[0] if w == "home" else pair[1]
    return dict(sorted(out.items()))


# ── 2. The BOBs' brackets ───────────────────────────────────────

def simulate(field, p_home):
    """One system's bracket: the likelier team wins every game. ``p_home`` takes
    a DataFrame of home/away/neutral rows and returns P(home). Each game is asked
    both ways round and averaged, because on a neutral court the order of the
    teams shouldn't matter. Returns {game: (slot, probability)} or None if the
    system can't rate somebody."""
    def ask(pairs):
        n = len(pairs)
        both = pd.DataFrame(pairs + [(b, a) for a, b in pairs], columns=["home", "away"])
        both["neutral"] = True
        both["game_id"], both["date"] = [str(i) for i in range(2 * n)], ""
        p = np.asarray(p_home(both), float)
        return (p[:n] + 1 - p[n:]) / 2

    team = dict(zip(field["slot"], field["team"]))
    open_slots = field[field["alt"] != ""]
    if len(open_slots):
        p = ask(list(zip(open_slots["team"], open_slots["alt"])))
        if np.isnan(p).any():
            return None
        team.update({r.slot: r.team if x >= .5 else r.alt
                     for r, x in zip(open_slots.itertuples(), p)})
    out, picks = {}, {}
    for r in ROUNDS:
        games = list(range(STARTS[r], STARTS[r] + SIZES[r]))
        slots = [contestants(g, picks) for g in games]
        p = ask([(team[a], team[b]) for a, b in slots])
        if np.isnan(p).any():
            return None
        for g, (a, b), x in zip(games, slots, p):
            picks[g] = a if x >= .5 else b
            out[g] = (picks[g], round(float(max(x, 1 - x)), 4))
    return out


def from_frozen(pred, field, match):
    """freeze_bracket.py's file (team names) as {game: (slot, probability)}."""
    slot = {t: r.slot for r in field.itertuples(index=False) for t in (r.team, r.alt) if t}
    out = {}
    for r in ROUNDS:
        for i, g in enumerate(pred[pred["ROUND"] == r].itertuples(index=False)):
            s = slot.get(match(g.PRED_WINNER))
            if s is None:
                raise ValueError(f"{g.PRED_WINNER} isn't in the field")
            # by bracket position, except that 2026's file paired the wrong regions,
            # so both its finalists can come from one side: give one the free game
            n = path(s)[ROUNDS.index(r)]
            if n in out:
                n = next(k for k in range(STARTS[r], STARTS[r] + SIZES[r]) if k not in out)
            p = g.PROB_HIGH_WINS if g.PRED_WINNER == g.TEAM_HIGH else 1 - g.PROB_HIGH_WINS
            out[n] = (s, round(float(p), 4))
    return out


def live_systems(year, now):
    """{system: function giving P(home)} from this morning's ratings."""
    import game_model as gm
    import slate_bobs as sb
    from bob_b.shadow import next_game_availability
    from bob_daily import predict_p_home
    ratings = gm.load_ratings()
    ratings = ratings[ratings["YEAR"] == year]

    def bob(games):
        art = gm.load_model()
        return predict_p_home(games, ratings, art["model"], art["meta"]["features"])

    def by_id(probs):
        return lambda games: games["game_id"].map(probs(games)).to_numpy(float)

    def bob_b():
        state = next_game_availability(year, now.astimezone(cbbd.ET).date())
        return by_id(lambda g: sb.bob_b_probs(g, ratings, state, now))

    return {"bob": lambda: bob, "bob_b": bob_b,
            "bob_i": lambda: by_id(lambda g: sb.bob_i_probs(g, ratings))}


def freeze_due(field, now):
    """After the Opening Round; or on the first day itself, so a late play-in
    result can't leave the BOBs without a bracket."""
    if closed(field, now):
        return False
    return (field["alt"] == "").all() \
        or now.astimezone(cbbd.ET).date() >= deadline(field).astimezone(cbbd.ET).date()


def freeze_bobs(field, systems, have, now):
    """Rows for each system not frozen yet. One failing system can't stop the
    others; it's tried again on the next run until tip-off."""
    rows, problems = [], []
    for name, make in systems.items():
        if name in have:
            continue
        try:
            sim = simulate(field, make())
        except Exception as e:  # noqa: BLE001 — reported below
            sim, why = None, f"{type(e).__name__}: {e}"
        else:
            why = "a team has no rating"
        if sim is None:
            problems.append(f"{SYSTEMS[name]}'s bracket failed ({why})")
            continue
        rows += [{"system": name, "game": g, "slot": s, "prob": p,
                  "frozen_utc": now.isoformat(timespec="seconds")}
                 for g, (s, p) in sorted(sim.items())]
    return rows, problems


# ── The daily step ──────────────────────────────────────────────

def in_season(d):
    return date(d.year, 3, 10) <= d <= date(d.year, 4, 15)


def run(now=None, dry_run=False, raw=None, systems=None, names=None, folder=None):
    """Returns a list of problems that need a person."""
    now = now or datetime.now(timezone.utc)
    today = now.astimezone(cbbd.ET).date()
    if not in_season(today):
        print("  No tournament this time of year.")
        return []
    year, folder = today.year, folder or BRACKET_DIR
    if raw is None:
        raw = cbbd.api_get("/games", {"season": year, "tournament": "NCAA"}, cbbd.get_key())
    if len(raw) < 20:               # before Selection Sunday
        print(f"  The {year} field isn't out yet.")
        return []
    if names is None:
        import game_model as gm
        r = gm.load_ratings()
        names = set(r.loc[r["YEAR"] == year, "TEAM"])
    match = cbbd.TeamMatcher(names).match
    os.makedirs(folder, exist_ok=True)

    def write(kind, df):
        if not dry_run:
            df.to_csv(_file(kind, year, folder), index=False)

    old = load_field(year, folder)
    field, problems = old, []
    if old.empty or not closed(old, now):
        new, problems = build_field(raw, load_semis(year, folder), match)
        if new is not None and len(old) and not same_bracket(old, new):
            problems = ["CBBD's field no longer matches the saved one; keeping the saved one"]
        elif new is not None:
            field = new
            write("field", field)
    if field.empty:
        print("  No field yet: " + "; ".join(problems))
        return problems

    bobs = _file("bobs", year, folder)
    store = pd.read_csv(bobs) if os.path.exists(bobs) else pd.DataFrame()
    have = set(store["system"]) if len(store) else set()
    if freeze_due(field, now):
        rows, failed = freeze_bobs(field, systems or live_systems(year, now), have, now)
        problems += failed
        official = os.path.join("data", f"bracket_frozen_{year}.csv")
        if "bob_t" not in have and os.path.exists(official):
            from fetch_tourney_results import HIST_ALIASES
            teams = set(field["team"]) | set(field["alt"]) - {""}
            hist = {old_name: cbbd_name for cbbd_name, old_name in HIST_ALIASES.items()}
            m = cbbd.TeamMatcher(teams)
            rows += [{"system": "bob_t", "game": g, "slot": s, "prob": p,
                      "frozen_utc": now.isoformat(timespec="seconds")} for g, (s, p) in sorted(
                from_frozen(pd.read_csv(official), field,
                            lambda t: m.match(t) or m.match(hist.get(t, t))).items())]
        if rows:
            store = pd.concat([store, pd.DataFrame(rows)], ignore_index=True)
            write("bobs", store)
            print(f"  Froze: {', '.join(SYSTEMS[s] for s in dict.fromkeys(r['system'] for r in rows))}")
    results = build_results(raw, field, match)
    if results:
        write("results", pd.DataFrame({"game": list(results), "slot": list(results.values())}))
    print(f"  {year} bracket: {int((field['alt'] != '').sum())} Opening Round spots open, "
          f"{len(results)} of {N_GAMES} games decided.")
    return problems


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="The March bracket battle's daily step")
    ap.add_argument("--dry-run", action="store_true")
    found = run(dry_run=ap.parse_args().dry_run)
    for p in found:
        print(f"::warning::March bracket: {p}")
    if found and os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write(f"problems={'; '.join(found)}\n".replace("\r", " "))

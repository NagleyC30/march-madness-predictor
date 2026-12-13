# upset_quotas.py — Phase 1: re-derive the CIS upset quotas from rating gaps.
#
# The CIS bracket picks a fixed number of upsets per round: the 1985–2025 seed
# averages (7.45 R64, 2.88 R32, 0.68 S16, 0.35 E8; 8/9 and 7/10 games count).
# Those averages ignore how strong this year's field is, and in 2027 the seed
# lines change meaning (76 teams: every 16 and two 15s, plus most 10–12s, come
# through a 12-game Opening Round). This script replaces the fixed numbers with
# a quota computed from the actual field:
#
#   1. P(better seed wins) = logistic(a + b · rating gap), fit walk-forward on
#      earlier tournaments only (all games with different seeds, 2008 on).
#   2. Monte Carlo the year's 64-team bracket (after the play-ins) 20,000 times
#      and count upsets per round: the mean is the quota, and the spread shows
#      how much a year can vary.
#   3. Backtest 2011–2026 against the real upset counts, next to the fixed CIS
#      numbers and a walk-forward seed average from 2008 on.
#   4. Check the rating model against betting lines (2013–2026 round of 64):
#      market-implied expected upsets are free of rating leakage.
#
# An upset is the higher seed number winning, as in the CIS sheet (seed gap of 1
# or more). Equal-seed games (Final Four, title) aren't counted.
#
#   python upset_quotas.py            backtest; writes data/upset_quotas_*.csv
#   python upset_quotas.py --year Y   quotas for one field in KenPom Barttorvik.csv
#                                     (2027: run after the Opening Round)

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

DATA_DIR = "data"
FIELD_FILE = "KenPom Barttorvik.csv"
GAMES_FILE = os.path.join(DATA_DIR, "tourney_games_cbbd.csv")
LINES_FILE = os.path.join(DATA_DIR, "lines_cbbd_tourney.csv")

ROUNDS = ["R64", "R32", "S16", "E8"]
CIS_QUOTA = {"R64": 7.45, "R32": 2.88, "S16": 0.68, "E8": 0.35}   # 1985–2025
BRACKET_ORDER = [1, 16, 8, 9, 5, 12, 4, 13, 6, 11, 3, 14, 7, 10, 2, 15]
RATINGS = ["KADJ EM", "BADJ EM"]
FIRST_TEST_YEAR = 2011          # 3 earlier tournaments to fit on
N_SIMS = 20000


# ──────────────────────────────────────────────────────────────
# DATA
# ──────────────────────────────────────────────────────────────

def load_games(games_file=GAMES_FILE, field_file=FIELD_FILE):
    """Tournament games with each side's ratings, oriented better seed first."""
    g = pd.read_csv(games_file)
    f = pd.read_csv(field_file)[["YEAR", "TEAM"] + RATINGS]
    for side in "AB":
        g = g.merge(f.rename(columns={"TEAM": f"TEAM_{side}",
                                      **{r: f"{r}_{side}" for r in RATINGS}}),
                    on=["YEAR", f"TEAM_{side}"], how="left")
    a_better = g["SEED_A"] <= g["SEED_B"]
    out = pd.DataFrame({
        "YEAR": g["YEAR"], "ROUND": g["ROUND"], "CBBD_ID": g["CBBD_ID"],
        "REGION": g["REGION_CBBD"],
        "HIGH": np.where(a_better, g["TEAM_A"], g["TEAM_B"]),
        "LOW": np.where(a_better, g["TEAM_B"], g["TEAM_A"]),
        "SEED_HIGH": np.where(a_better, g["SEED_A"], g["SEED_B"]),
        "SEED_LOW": np.where(a_better, g["SEED_B"], g["SEED_A"]),
    })
    for r in RATINGS:
        out[f"GAP {r}"] = np.where(a_better, g[f"{r}_A"] - g[f"{r}_B"],
                                   g[f"{r}_B"] - g[f"{r}_A"])
    out["NO_CONTEST"] = g["NO_CONTEST"].values    # 2021 Oregon–VCU: in the
    # bracket (r64_field) but not fit or counted
    out["UPSET"] = (g["WINNER"].values == out["LOW"].values) & \
        (out["SEED_LOW"] > out["SEED_HIGH"])
    return out


def actual_upsets(games):
    """Real upsets per year and round (R64–E8)."""
    g = games[games["ROUND"].isin(ROUNDS) & ~games["NO_CONTEST"]]
    t = g.pivot_table(index="YEAR", columns="ROUND", values="UPSET",
                      aggfunc="sum").reindex(columns=ROUNDS)
    return t.astype(int)


# ──────────────────────────────────────────────────────────────
# MODEL
# ──────────────────────────────────────────────────────────────

class GapModel:
    """P(better seed wins) from the rating gap (better seed minus worse seed)."""

    def __init__(self, rating="KADJ EM"):
        self.rating = rating
        self.lr = LogisticRegression(C=1e6)

    def fit(self, games):
        d = games[(games["SEED_LOW"] > games["SEED_HIGH"]) & ~games["NO_CONTEST"]]
        self.lr.fit(d[[f"GAP {self.rating}"]].values, (~d["UPSET"]).astype(int))
        return self

    def p_high(self, gap):
        a, b = self.lr.intercept_[0], self.lr.coef_[0, 0]
        return 1 / (1 + np.exp(-(a + b * np.asarray(gap, float))))

    def p_wins(self, r1, s1, r2, s2):
        """P(team 1 beats team 2) given ratings and seeds; equal seeds use the
        gap model without its seed-favourite intercept."""
        if s1 == s2:
            b = self.lr.coef_[0, 0]
            return 1 / (1 + np.exp(-b * (r1 - r2)))
        if s1 < s2:
            return float(self.p_high(r1 - r2))
        return 1 - float(self.p_high(r2 - r1))


# ──────────────────────────────────────────────────────────────
# SIMULATION
# ──────────────────────────────────────────────────────────────

def r64_field(games, year):
    """{region: [(team, seed, ratings dict) in bracket order]} from the year's
    real round-of-64 games (so play-in winners are already in)."""
    g = games[(games["YEAR"] == year) & (games["ROUND"] == "R64")]
    field = {}
    for region, rg in g.groupby("REGION"):
        teams = {}
        for r in rg.itertuples(index=False):
            teams[r.SEED_HIGH] = r.HIGH
            teams[r.SEED_LOW] = r.LOW
        field[region] = [(teams[s], s) for s in BRACKET_ORDER]
    return field


def field_from_file(year, field_file=FIELD_FILE, play_in_winners=None):
    """Same, from the field rows in KenPom Barttorvik.csv. Play-in slots need
    their winners: from play_in_winners (a set of team names) or ROUND != 68."""
    f = pd.read_csv(field_file)
    f = f[(f["YEAR"] == year) & (f["SEED"].between(1, 16))]
    field = {}
    for region, rg in f.groupby("QUAD NO"):
        slots = []
        for s in BRACKET_ORDER:
            cands = rg[rg["SEED"] == s]
            if len(cands) > 1:
                if play_in_winners:
                    cands = cands[cands["TEAM"].isin(play_in_winners)]
                else:
                    cands = cands[cands["ROUND"] != 68]
            if len(cands) != 1:
                raise ValueError(f"{year} region {region} seed {s}: play-in not "
                                 "decided; pass the Opening Round winners")
            slots.append((cands["TEAM"].iloc[0], s))
        field[region] = slots
    return field


def ratings_for(year, rating, field_file=FIELD_FILE):
    f = pd.read_csv(field_file)
    f = f[f["YEAR"] == year]
    return dict(zip(f["TEAM"], f[rating]))


def simulate_upsets(field, ratings, model, n_sims=N_SIMS, seed=0):
    """Upset counts per round, shape (n_sims, 4) for R64, R32, S16, E8."""
    rng = np.random.default_rng(seed)
    counts = np.zeros((n_sims, len(ROUNDS)), dtype=int)
    cache = {}

    def p(t1, t2):
        k = (t1[0], t2[0])
        if k not in cache:
            cache[k] = model.p_wins(ratings[t1[0]], t1[1], ratings[t2[0]], t2[1])
        return cache[k]

    for i in range(n_sims):
        for slots in field.values():
            alive = list(slots)
            for ri in range(len(ROUNDS)):
                nxt = []
                for a, b in zip(alive[::2], alive[1::2]):
                    w = a if rng.random() < p(a, b) else b
                    loser = b if w is a else a
                    if w[1] > loser[1]:
                        counts[i, ri] += 1
                    nxt.append(w)
                alive = nxt
    return counts


def summarize(counts):
    """Mean, 10th/90th percentile and the most likely count for each round."""
    rows = []
    for ri, r in enumerate(ROUNDS):
        c = counts[:, ri]
        rows.append({"ROUND": r, "QUOTA": c.mean(),
                     "P10": np.percentile(c, 10), "P90": np.percentile(c, 90),
                     "MODE": np.bincount(c).argmax(),
                     "SD": c.std()})
    return pd.DataFrame(rows)


# ──────────────────────────────────────────────────────────────
# BACKTEST
# ──────────────────────────────────────────────────────────────

def choose_rating(games, years):
    """Walk-forward log loss of each rating's gap model."""
    out = {}
    for r in RATINGS:
        ll = []
        for y in years:
            m = GapModel(r).fit(games[games["YEAR"] < y])
            t = games[(games["YEAR"] == y) & (games["SEED_LOW"] > games["SEED_HIGH"])
                      & ~games["NO_CONTEST"]]
            ph = np.clip(m.p_high(t[f"GAP {r}"]), 1e-6, 1 - 1e-6)
            ll += list(-np.where(t["UPSET"], np.log(1 - ph), np.log(ph)))
        out[r] = float(np.mean(ll))
    return out


def backtest(games, rating, years, n_sims=N_SIMS):
    actual = actual_upsets(games)
    rows = []
    for y in years:
        m = GapModel(rating).fit(games[games["YEAR"] < y])
        counts = simulate_upsets(r64_field(games, y), ratings_for(y, rating), m,
                                 n_sims=n_sims, seed=y)
        s = summarize(counts).set_index("ROUND")
        seed_avg = actual[actual.index < y].mean()
        for r in ROUNDS:
            rows.append({"YEAR": y, "ROUND": r, "ACTUAL": actual.loc[y, r],
                         "RATING_QUOTA": s.loc[r, "QUOTA"],
                         "P10": s.loc[r, "P10"], "P90": s.loc[r, "P90"],
                         "CIS_QUOTA": CIS_QUOTA[r],
                         "SEED_AVG_2008": seed_avg[r]})
    return pd.DataFrame(rows)


def score_backtest(bt):
    """MAE per round for each quota, and how often the actual count fell inside
    the rating model's 10–90% band."""
    rows = []
    for r in ROUNDS:
        d = bt[bt["ROUND"] == r]
        rows.append({
            "ROUND": r, "MEAN_ACTUAL": d["ACTUAL"].mean(),
            "MEAN_RATING_QUOTA": d["RATING_QUOTA"].mean(),
            "MAE_RATING": (d["ACTUAL"] - d["RATING_QUOTA"]).abs().mean(),
            "MAE_CIS": (d["ACTUAL"] - d["CIS_QUOTA"]).abs().mean(),
            "MAE_SEED_AVG_2008": (d["ACTUAL"] - d["SEED_AVG_2008"]).abs().mean(),
            "CORR_RATING": d["ACTUAL"].corr(d["RATING_QUOTA"]),
            "IN_10_90": ((d["ACTUAL"] >= d["P10"]) & (d["ACTUAL"] <= d["P90"])).mean(),
        })
    return pd.DataFrame(rows)


def market_check(games, rating, lines_file=LINES_FILE):
    """Round of 64, 2013 on: expected upsets from the closing moneylines (no
    vig) vs from the walk-forward gap model, per year."""
    ln = pd.read_csv(lines_file)
    ln = ln[~ln["LINE_CONFLICT"] & ln["ML_HOME"].notna() & ln["ML_AWAY"].notna()]
    raw = pd.read_csv(GAMES_FILE)[["CBBD_ID", "TEAM_A", "PTS_A", "PTS_B"]]

    def implied(ml):
        ml = np.where(ml == -100, -100.0001, ml)
        return np.where(ml < 0, -ml / (-ml + 100), 100 / (ml + 100))

    g = games[(games["ROUND"] == "R64") & (games["SEED_LOW"] > games["SEED_HIGH"])
              & ~games["NO_CONTEST"]]
    g = g.merge(raw, on="CBBD_ID").merge(
        ln[["CBBD_ID", "ML_HOME", "ML_AWAY", "HOME_SCORE", "AWAY_SCORE"]],
        on="CBBD_ID")
    # Orient CBBD's home/away by the final score (names are spelled differently).
    a_home = (g["HOME_SCORE"] == g["PTS_A"]) & (g["AWAY_SCORE"] == g["PTS_B"])
    a_away = (g["HOME_SCORE"] == g["PTS_B"]) & (g["AWAY_SCORE"] == g["PTS_A"])
    g = g[a_home ^ a_away]
    a_home = a_home[g.index]
    ph, pa = implied(g["ML_HOME"].values), implied(g["ML_AWAY"].values)
    p_home = ph / (ph + pa)
    high_is_home = (g["HIGH"] == g["TEAM_A"]) == a_home
    g = g.assign(P_UPSET_MKT=np.where(high_is_home, 1 - p_home, p_home))

    rows = []
    for y, d in g.groupby("YEAR"):
        m = GapModel(rating).fit(games[games["YEAR"] < y])
        rows.append({"YEAR": y, "GAMES": len(d),
                     "MARKET_EXPECTED": d["P_UPSET_MKT"].sum(),
                     "RATING_EXPECTED": (1 - m.p_high(d[f"GAP {rating}"])).sum(),
                     "ACTUAL": int(d["UPSET"].sum())})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, help="quotas for this field only")
    ap.add_argument("--play-in-winners", nargs="*", default=None)
    ap.add_argument("--sims", type=int, default=N_SIMS)
    args = ap.parse_args()

    games = load_games()
    years = sorted(y for y in games["YEAR"].unique() if y >= FIRST_TEST_YEAR)
    lls = choose_rating(games, years)
    rating = min(lls, key=lls.get)
    print("Walk-forward log loss by rating:",
          {k: round(v, 4) for k, v in lls.items()}, "→ using", rating)

    if args.year:
        m = GapModel(rating).fit(games[games["YEAR"] < args.year])
        field = field_from_file(args.year, play_in_winners=args.play_in_winners)
        s = summarize(simulate_upsets(field, ratings_for(args.year, rating), m,
                                      n_sims=args.sims, seed=args.year))
        s["CIS_QUOTA"] = s["ROUND"].map(CIS_QUOTA)
        print(s.round(2).to_string(index=False))
        s.to_csv(os.path.join(DATA_DIR, f"upset_quotas_{args.year}.csv"), index=False)
        return

    bt = backtest(games, rating, years, n_sims=args.sims)
    sc = score_backtest(bt)
    mk = market_check(games, rating)
    seed_hist = actual_upsets(games)
    bt.to_csv(os.path.join(DATA_DIR, "upset_quotas_backtest.csv"), index=False)
    sc.to_csv(os.path.join(DATA_DIR, "upset_quotas_summary.csv"), index=False)
    mk.to_csv(os.path.join(DATA_DIR, "upset_quotas_market.csv"), index=False)
    print("\nReal upsets per year (R64–E8):")
    print(seed_hist.to_string())
    print("\n2008–2026 averages:", seed_hist.mean().round(2).to_dict())
    print(f"\nBacktest {years[0]}–{years[-1]}:")
    print(sc.round(3).to_string(index=False))
    print("\nRound of 64 vs the market:")
    print(mk.round(2).to_string(index=False))
    print("Totals:", mk[["MARKET_EXPECTED", "RATING_EXPECTED", "ACTUAL"]].sum().round(1).to_dict(),
          " corr(rating, market) =", round(mk["RATING_EXPECTED"].corr(mk["MARKET_EXPECTED"]), 3))


if __name__ == "__main__":
    main()

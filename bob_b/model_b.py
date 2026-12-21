# bob_b/model_b.py — BOB-B: BOB's model + player availability, and the test
# that decides whether it's worth switching.
#
# BOB-B = exactly BOB's inputs (every Barttorvik rating diff + HOME_COURT) plus
# home-minus-away availability diffs from availability.py. Same algorithm
# (HistGradientBoosting), same monotonic constraints on the ratings, and the
# availability diffs are constrained to only ever HURT the side that's missing
# players.
#
# The ship rule (BOB_B.md): BOB-B replaces BOB only if, walk-forward on the SAME
# games, it beats BOB on Brier score overall AND doesn't lose accuracy. The
# subset where availability actually differs (|MISS_PROD diff| >= 0.10) is
# reported separately, because that's where any edge has to come from.
#
# Needs (all local, like backtest_pit.py):
#   data/games_pit.csv                    python fetch_data.py --pit 2015 2026
#   data/bob_b/box/box_<season>.csv.gz    python -m bob_b.box_scores 2015 2026
#
# Usage:
#   python -m bob_b.model_b backtest      # BOB vs BOB-B, walk-forward
#   python -m bob_b.model_b train         # fit + save data/bob_b/game_model_b.joblib

import os
import sys

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import cbbd
import game_model as gm
from bob_b import availability as av
from bob_b import box_scores as bx

OUT_DIR = os.path.join("data", "bob_b")
MODEL_B_FILE = os.path.join(OUT_DIR, "game_model_b.joblib")
AVAIL_FILE = os.path.join(OUT_DIR, "availability_pit.csv")
SUMMARY_FILE = os.path.join(OUT_DIR, "backtest_summary.csv")
GAMES_FILE = os.path.join(OUT_DIR, "backtest_games.csv")
AVAIL_COLS = [f"{f}_DIFF" for f in av.FEATURES]
MIN_TRAIN_SEASONS = 3
BIG_GAP = 0.10            # |MISS_PROD_DIFF| at or above this = "availability game"
EPS = 1e-15


# ──────────────────────────────────────────────────────────────
# DATA
# ──────────────────────────────────────────────────────────────

def torvik_matcher():
    return cbbd.TeamMatcher(gm.load_ratings()["TEAM"].unique(), cbbd.load_alias_file())


def build_availability(seasons, matcher=None):
    """Availability table for the given seasons, team names mapped to
    Barttorvik. Unmappable (non-D1) teams are dropped."""
    matcher = matcher or torvik_matcher()
    parts = []
    for s in seasons:
        box = bx.load_box(s)
        if box.empty:
            print(f"  [skip] no box scores for {s}", flush=True)
            continue
        t = av.availability_table(box)
        t["team"] = [matcher.match(x) for x in t["team"]]
        parts.append(t[t["team"].notna()])
    if not parts:
        raise SystemExit("No box scores found. Run: python -m bob_b.box_scores 2015 2026")
    return pd.concat(parts, ignore_index=True)


def attach_availability(pit, avail):
    """Add {FEATURE}_DIFF (home - away) to point-in-time game rows. Games with
    no box-score row for either team are dropped (inner join), so BOB and BOB-B
    are always compared on the identical set of games."""
    a = avail[avail["date"].notna()][["season", "team", "date"] + av.FEATURES]
    a = a.rename(columns={"season": "YEAR", "date": "DATE"})
    m = pit.merge(a.rename(columns={"team": "HOME"}), on=["YEAR", "DATE", "HOME"], how="inner")
    m = m.merge(a.rename(columns={"team": "AWAY"}), on=["YEAR", "DATE", "AWAY"],
                how="inner", suffixes=("_H", "_A"))
    for f in av.FEATURES:
        m[f"{f}_DIFF"] = m[f"{f}_H"] - m[f"{f}_A"]
    return m.drop(columns=[f"{f}_{s}" for f in av.FEATURES for s in "HA"])


# ──────────────────────────────────────────────────────────────
# MODEL
# ──────────────────────────────────────────────────────────────

def columns_b(features):
    return gm.feature_columns(features) + AVAIL_COLS


def build_pipeline_b(features, random_state=0):
    """BOB's pipeline with availability columns appended. Missing players can
    only lower a side's chances: monotone -1 on every availability diff."""
    cst = gm.monotonic_constraints(features) + [-1] * len(AVAIL_COLS)
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", HistGradientBoostingClassifier(random_state=random_state,
                                               monotonic_cst=cst)),
    ])


def _metrics(y, p):
    p = np.clip(p, EPS, 1 - EPS)
    return {
        "n": int(len(y)),
        "acc": float(((p >= 0.5) == y).mean()) if len(y) else np.nan,
        "brier": float(np.mean((p - y) ** 2)) if len(y) else np.nan,
        "logloss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))) if len(y) else np.nan,
    }


def walk_forward(ds, features):
    """Train BOB and BOB-B on prior seasons only, predict each season. Returns
    per-game P_BOB / P_BOB_B on identical rows."""
    base, full = gm.feature_columns(features), columns_b(features)
    seasons = sorted(ds["YEAR"].unique())
    parts = []
    for i, year in enumerate(seasons):
        if i < MIN_TRAIN_SEASONS:
            continue
        tr, te = ds[ds["YEAR"] < year], ds[ds["YEAR"] == year].copy()
        bob = gm.build_pipeline(features=features).fit(tr[base].values, tr[gm.TARGET].values)
        bobb = build_pipeline_b(features).fit(tr[full].values, tr[gm.TARGET].values)
        te["P_BOB"] = bob.predict_proba(te[base].values)[:, 1]
        te["P_BOB_B"] = bobb.predict_proba(te[full].values)[:, 1]
        parts.append(te)
        print(f"  {year}: {len(te):,} games", flush=True)
    return pd.concat(parts, ignore_index=True)


def summarize(pred):
    rows = []
    big = pred["MISS_PROD_DIFF"].abs() >= BIG_GAP
    for label, mask in [("all", np.ones(len(pred), bool)),
                        (f"|MISS_PROD diff|>={BIG_GAP}", big.values)]:
        for year, g in [("ALL", pred[mask])] + list(pred[mask].groupby("YEAR")):
            y = g[gm.TARGET].values
            for model, col in (("BOB", "P_BOB"), ("BOB-B", "P_BOB_B")):
                rows.append({"subset": label, "season": year, "model": model,
                             **_metrics(y, g[col].values)})
    return pd.DataFrame(rows)


def verdict(summary):
    s = summary[(summary["subset"] == "all") & (summary["season"] == "ALL")].set_index("model")
    d_brier = s.at["BOB-B", "brier"] - s.at["BOB", "brier"]
    d_acc = s.at["BOB-B", "acc"] - s.at["BOB", "acc"]
    ship = d_brier < 0 and d_acc >= 0
    return ship, (f"Brier {s.at['BOB', 'brier']:.4f} -> {s.at['BOB-B', 'brier']:.4f} "
                  f"({d_brier:+.4f}), acc {s.at['BOB', 'acc']:.2%} -> "
                  f"{s.at['BOB-B', 'acc']:.2%} ({d_acc:+.2%}) on {int(s.at['BOB', 'n']):,} games. "
                  + ("SHIP: BOB-B beats BOB." if ship else "HOLD: BOB stays."))


# ──────────────────────────────────────────────────────────────
# ENTRY POINTS
# ──────────────────────────────────────────────────────────────

def _dataset():
    pit = gm.load_pit_dataset()
    features = gm.get_features(gm.load_ratings())
    avail = build_availability(sorted(pit["YEAR"].unique()))
    os.makedirs(OUT_DIR, exist_ok=True)
    avail.to_csv(AVAIL_FILE, index=False)
    ds = attach_availability(pit, avail)
    print(f"  {len(ds):,} of {len(pit):,} point-in-time games have box-score "
          "coverage for both teams", flush=True)
    return ds, features


def backtest():
    ds, features = _dataset()
    pred = walk_forward(ds, features)
    summary = summarize(pred)
    summary.to_csv(SUMMARY_FILE, index=False)
    # Per-game probabilities for the three-way comparison (bob_i/compare.py).
    games = pred[["YEAR", "DATE", "HOME", "AWAY", "P_BOB_B", "MISS_PROD_DIFF"]].copy()
    games[["P_BOB_B", "MISS_PROD_DIFF"]] = games[["P_BOB_B", "MISS_PROD_DIFF"]].round(4)
    games.to_csv(GAMES_FILE, index=False)
    ship, msg = verdict(summary)
    print(summary[summary["season"] == "ALL"].to_string(index=False))
    print(msg)
    return ship


def train():
    ds, features = _dataset()
    model = build_pipeline_b(features).fit(ds[columns_b(features)].values, ds[gm.TARGET].values)
    meta = {
        "features": features, "avail_features": av.FEATURES,
        "n_games": int(len(ds)), "year_min": int(ds["YEAR"].min()),
        "year_max": int(ds["YEAR"].max()), "sklearn_version": sklearn.__version__,
        "rules": {"MIN_GP": av.MIN_GP, "MIN_MPG": av.MIN_MPG,
                  "MAX_STREAK": av.MAX_STREAK, "FRESH_STREAK": av.FRESH_STREAK},
    }
    joblib.dump({"model": model, "meta": meta}, MODEL_B_FILE, compress=3)
    print(f"Saved {MODEL_B_FILE}: {meta['n_games']:,} games")
    return meta


def load_model_b(path=MODEL_B_FILE):
    return joblib.load(path) if os.path.exists(path) else None


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "backtest":
        backtest()
    elif cmd == "train":
        train()
    else:
        print("Usage: python -m bob_b.model_b backtest|train")

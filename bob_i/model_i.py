# bob_i/model_i.py — BOB-I's forecaster: a maximum-entropy model on the features
# that carry the most information.
#
# Every part of it is an information-theory choice:
#
#   1. FEATURES BY MUTUAL INFORMATION. All of BOB's inputs (34 Barttorvik rating
#      diffs + HOME_COURT) are ranked by mRMR: the bits each one tells you about
#      the result, minus the bits it shares with features already chosen. Most
#      of the 34 are near-copies of each other (adjoe, barthag, Qual O...), so
#      only a handful carry new information.
#   2. HOW MANY: the shortest description. k is the smallest number of ranked
#      features whose log loss (bits/game) on the last training season is
#      within KEEP_BITS of the best k. Fewer features = a shorter model.
#   3. THE MODEL: logistic regression, which is the MAXIMUM-ENTROPY distribution
#      that matches the chosen features' averages in the training games: it
#      assumes nothing beyond what the features say. It is fit by minimizing
#      cross-entropy, like BOB, but with no trees.
#
# Walk-forward and point-in-time exactly like BOB (backtest_pit.py): season Y is
# predicted by a model that never saw Y, from ratings as of the morning of each
# game. Feature ranking and k are re-chosen inside every training window.
#
# Needs data/games_pit.csv (python fetch_data.py --pit 2015 2026), like BOB.
#
# Usage:
#   python -m bob_i.model_i backtest   # -> data/bob_i/backtest_games.csv, feature_ranking.csv
#   python -m bob_i.model_i train      # -> data/bob_i/game_model_i.joblib

import os
import sys

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import game_model as gm
from bob_i import info

OUT_DIR = os.path.join("data", "bob_i")
MODEL_FILE = os.path.join(OUT_DIR, "game_model_i.joblib")
BACKTEST_FILE = os.path.join(OUT_DIR, "backtest_games.csv")
RANKING_FILE = os.path.join(OUT_DIR, "feature_ranking.csv")
MIN_TRAIN_SEASONS = 3          # same as BOB's backtest: first scored season is 2018
K_GRID = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 35]
KEEP_BITS = 0.0005             # "as good as the best" tolerance, bits/game
KEY = ["YEAR", "DATE", "HOME", "AWAY"]


def build_pipeline():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=1.0, max_iter=2000)),
    ])


def _xy(ds, cols):
    return ds[cols].to_numpy(float), ds[gm.TARGET].to_numpy(int)


def fit(train, features):
    """Rank features by mRMR on `train`, choose k on its last season, refit on
    all of it. Returns (pipeline, chosen columns, ranking DataFrame, k table)."""
    cols = gm.feature_columns(features)
    X, y = _xy(train, cols)
    ranking = info.mrmr_order(X, y, cols)
    order = ranking["feature"].tolist()

    seasons = sorted(train["YEAR"].unique())
    val = train["YEAR"] == seasons[-1]
    tr, va = train[~val], train[val]
    k_rows = []
    for k in [k for k in K_GRID if k <= len(order)]:
        use = order[:k]
        m = build_pipeline().fit(*_xy(tr, use))
        p = m.predict_proba(va[use].to_numpy(float))[:, 1]
        k_rows.append({"k": k, "val_bits": float(info.log_loss_bits(p, va[gm.TARGET]).mean())})
    k_tab = pd.DataFrame(k_rows)
    best = k_tab["val_bits"].min()
    k = int(k_tab.loc[k_tab["val_bits"] <= best + KEEP_BITS, "k"].min())
    use = order[:k]
    model = build_pipeline().fit(*_xy(train, use))
    return model, use, ranking, k_tab


def predict(model, cols, rows):
    """P(home wins) for rows that carry the model's columns."""
    return model.predict_proba(rows[cols].to_numpy(float))[:, 1]


def walk_forward(ds, features):
    seasons = sorted(ds["YEAR"].unique())
    parts, ranks = [], []
    for i, year in enumerate(seasons):
        if i < MIN_TRAIN_SEASONS:
            continue
        train, test = ds[ds["YEAR"] < year], ds[ds["YEAR"] == year]
        model, use, ranking, _ = fit(train, features)
        part = test[KEY + ["GAME_TYPE", "NEUTRAL", gm.TARGET]].copy()
        part["P_BOB_I"] = predict(model, use, test)
        parts.append(part)
        ranks.append(ranking.assign(season=year, rank=np.arange(1, len(ranking) + 1),
                                    chosen=ranking["feature"].isin(use)))
        print(f"  {year}: {len(test):,} games, k={len(use)} ({', '.join(use)})", flush=True)
    return pd.concat(parts, ignore_index=True), pd.concat(ranks, ignore_index=True)


def backtest():
    ds = gm.load_pit_dataset()
    features = gm.get_features(gm.load_ratings())
    pred, ranks = walk_forward(ds, features)
    os.makedirs(OUT_DIR, exist_ok=True)
    pred["P_BOB_I"] = pred["P_BOB_I"].round(4)
    pred.to_csv(BACKTEST_FILE, index=False)
    ranks.round(5).to_csv(RANKING_FILE, index=False)
    sc = info.scorecard(pred["P_BOB_I"], pred[gm.TARGET])
    print(f"BOB-I walk-forward: {sc['n']:,} games, acc {sc['acc']:.2%}, "
          f"Brier {sc['brier']:.4f}, {sc['bits']:.4f} bits/game")
    return pred


def train():
    ds = gm.load_pit_dataset()
    features = gm.get_features(gm.load_ratings())
    model, use, ranking, k_tab = fit(ds, features)
    meta = {
        "features": features, "columns": use, "k": len(use),
        "n_games": int(len(ds)), "year_min": int(ds["YEAR"].min()),
        "year_max": int(ds["YEAR"].max()), "sklearn_version": sklearn.__version__,
        "training_data": "point-in-time",
        "ranking": ranking.round(5).to_dict("records"),
        "k_table": k_tab.round(5).to_dict("records"),
    }
    os.makedirs(OUT_DIR, exist_ok=True)
    joblib.dump({"model": model, "meta": meta}, MODEL_FILE, compress=3)
    print(f"Saved {MODEL_FILE}: k={len(use)} ({', '.join(use)}), {meta['n_games']:,} games")
    return meta


def load_model(path=MODEL_FILE):
    return joblib.load(path) if os.path.exists(path) else None


def predict_matchups(games, ratings, art):
    """Live: P(home) for rows with home/away/neutral, from one season's
    ratings. Encoded exactly like BOB's live call (bob_daily.predict_p_home)
    and like the training rows: home-minus-away diffs, HOME_COURT 0 on a
    neutral floor. Returns an array (NaN where a team has no rating)."""
    model, meta = art["model"], art["meta"]
    feats, cols = meta["features"], meta["columns"]
    r = ratings.set_index("TEAM")
    out = np.full(len(games), np.nan)
    ok = (games["home"].isin(r.index) & games["away"].isin(r.index)).to_numpy()
    if ok.any():
        g = games[ok]
        d = r.loc[g["home"], feats].to_numpy(float) - r.loc[g["away"], feats].to_numpy(float)
        rows = pd.DataFrame(d, columns=[f"{c}_DIFF" for c in feats])
        rows[gm.HOME_COURT] = np.where(g["neutral"].astype(bool).to_numpy(), 0, 1)
        out[ok] = predict(model, cols, rows)
    return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "backtest":
        backtest()
    elif cmd == "train":
        train()
    else:
        print("Usage: python -m bob_i.model_i backtest|train")

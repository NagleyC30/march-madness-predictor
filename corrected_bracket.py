# corrected_bracket.py — re-make a past pre-tournament bracket with today's code,
# next to the frozen one, and score both against what happened.
#
# Why: BOB's frozen 2026 bracket (data/bracket_prediction_2026.csv) was made
# with two bugs since fixed: the Final Four paired the wrong regions, and
# unplayed play-in slots took whichever team was listed first. The frozen file
# stays as the record of what BOB actually picked. This writes what BOB would
# have picked without the bugs, as a separate file.
#
# Honest re-make, no hindsight:
#   * the target year's results are blanked (ROUND = 0) before predicting, so
#     play-ins are predicted, not looked up;
#   * the model trains only on tournaments before the target year, with the
#     same window the frozen bracket used (read from its BEST_WINDOW column);
#   * the ratings are the same Selection Sunday rows the frozen bracket used.
#
# Scoring is ESPN style (as in Bracketology.xlsx): a pick earns 10/20/40/80/
# 160/320 points when that team wins that round, whoever it actually played.
#
# Usage:  python corrected_bracket.py 2026
# Writes: data/bracket_prediction_<year>_corrected.csv
#         data/bracket_play_in_<year>_corrected.csv
#         data/bracket_scores_<year>.csv   (frozen vs corrected)

import os
import sys

import pandas as pd

import mm_model as mm

DATA_DIR = "data"
POINTS = {"R64": 10, "R32": 20, "S16": 40, "E8": 80, "F4": 160, "Championship": 320}


def actual_round_winners(year):
    """{round: set of winners} from data/tourney_games_cbbd.csv."""
    g = pd.read_csv(os.path.join(DATA_DIR, "tourney_games_cbbd.csv"))
    g = g[(g["YEAR"] == year) & ~g["FIRST_FOUR"]]
    if len(g) != 63:
        raise SystemExit(f"{year}: need all 63 games in tourney_games_cbbd.csv "
                         f"(run fetch_tourney_results.py {year})")
    out = {}
    for r in g.itertuples(index=False):
        out.setdefault(r.ROUND, set()).add(r.WINNER)
    return out


def score_espn(pred, winners):
    """ESPN-style score of a bracket (rows with ROUND and PRED_WINNER)."""
    row = {"total": 0}
    for rnd, pts in POINTS.items():
        picks = pred.loc[pred["ROUND"] == rnd, "PRED_WINNER"]
        n = int(picks.isin(winners.get(rnd, set())).sum())
        row[rnd] = n
        row["total"] += n * pts
    return row


def remake(year):
    df = mm.load_data()
    features = mm.get_features(df)
    frozen_path = os.path.join(DATA_DIR, f"bracket_prediction_{year}.csv")
    frozen = pd.read_csv(frozen_path)
    window = frozen["BEST_WINDOW"].iloc[0] if "BEST_WINDOW" in frozen else "all_prior"

    blind = df.copy()
    blind.loc[blind["YEAR"] == year, "ROUND"] = 0          # no peeking
    rows, years = mm.build_all_matchups(blind)
    train_years = mm.get_train_years_for_window(
        years, year, mm.TRAINING_WINDOWS[window])
    assert year not in train_years and max(train_years) < year
    train = mm.build_model_dataset(
        [r for r in rows if r["YEAR"] in train_years], blind, features)
    model, model_name, cv = mm.train_best_model(train, features)

    target = blind[blind["YEAR"] == year]
    play_in = []
    pred = pd.DataFrame(mm.simulate_full_bracket(
        target, model, year, features, play_in_rows=play_in))
    pred["IMPLIED_LINE"] = [
        mm.prob_to_american_odds(p if w == h else 1 - p)
        for p, w, h in zip(pred["PROB_HIGH_WINS"], pred["PRED_WINNER"], pred["TEAM_HIGH"])]
    pred["BEST_WINDOW"] = window
    pred["MODEL"] = model_name
    pred.to_csv(os.path.join(DATA_DIR, f"bracket_prediction_{year}_corrected.csv"),
                index=False)
    pd.DataFrame(play_in).to_csv(
        os.path.join(DATA_DIR, f"bracket_play_in_{year}_corrected.csv"), index=False)

    winners = actual_round_winners(year)
    scores = pd.DataFrame([
        {"bracket": "BOB frozen (pre-tournament, with the bugs)", **score_espn(frozen, winners)},
        {"bracket": "BOB corrected (same model setup, fixed code)", **score_espn(pred, winners)},
    ])
    scores.to_csv(os.path.join(DATA_DIR, f"bracket_scores_{year}.csv"), index=False)

    print(f"{year} corrected bracket: window {window}, {model_name} (cv {cv:.3f}), "
          f"trained on {min(train_years)}-{max(train_years)}")
    for p in play_in:
        print(f"  play-in {p['TEAM_A']} vs {p['TEAM_B']}: P({p['TEAM_A']}) "
              f"{p['PROB_A_WINS']:.2f} -> {p['PRED_WINNER']}")
    for name, b in (("frozen", frozen), ("corrected", pred)):
        f4 = b[b["ROUND"] == "F4"]
        ch = b[b["ROUND"] == "Championship"]
        print(f"  {name:9} semis: " + " | ".join(
            f"{h} vs {l} -> {w}" for h, l, w in zip(f4["TEAM_HIGH"], f4["TEAM_LOW"], f4["PRED_WINNER"]))
            + f" | champion {ch['PRED_WINNER'].iloc[0]}")
    print(scores.to_string(index=False))


if __name__ == "__main__":
    remake(int(sys.argv[1]) if len(sys.argv) > 1 else 2026)

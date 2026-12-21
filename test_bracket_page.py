# test_bracket_page.py — the March bracket tab (bob_pages/bracket.py).
import pandas as pd

from bob_pages import bracket as bp


def test_lists_frozen_2026_and_corrected():
    labels = [b["label"] for b in bp.available_brackets()]
    assert any("2026" in l and "frozen" in l for l in labels)
    assert any("2026" in l and "corrected" in l for l in labels)


def test_frozen_2026_score_matches_espn_scorer():
    b = next(x for x in bp.available_brackets() if x["order"] == 2 and x["year"] == 2026)
    winners, _ = bp.round_winners(2026)
    pts = {"R64": 10, "R32": 20, "S16": 40, "E8": 80, "F4": 160, "Championship": 320}
    br = b["bracket"]
    score = sum(p * br.loc[br["ROUND"] == r, "PRED_WINNER"].isin(winners[r]).sum()
                for r, p in pts.items())
    assert score == 970


def test_frozen_bracket_listed_first_and_play_in_table(tmp_path):
    frozen = pd.read_csv("data/bracket_prediction_2026.csv").assign(
        YEAR=2030, FROZEN_UTC="2030-03-18T00:00:00")
    frozen.to_csv(tmp_path / "bracket_frozen_2030.csv", index=False)
    pi = pd.DataFrame({"YEAR": [2030], "REGION": ["East"], "ROUND": ["Opening Round"],
                       "TEAM_A": ["A"], "TEAM_B": ["B"], "SEED": [16],
                       "PROB_A_WINS": [0.3], "PRED_WINNER": ["B"], "PLAYED": [True]})
    pi.to_csv(tmp_path / "bracket_frozen_play_in_2030.csv", index=False)
    got = bp.available_brackets(str(tmp_path))
    assert got[0]["year"] == 2030 and "frozen" in got[0]["label"]
    t = bp.play_in_table(got[0]["play_in"], {"B"})
    assert t["Win prob"].iloc[0] == 0.7 and t["Result"].iloc[0] == "✅"
    assert t["Status"].iloc[0] == "Real result"

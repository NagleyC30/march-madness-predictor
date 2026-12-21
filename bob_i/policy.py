# bob_i/policy.py — how each system SELECTS: which picks it calls locks and
# which games it bets. Pure functions, shared by the backtest comparison
# (compare.py), the live comparison and BOB-I's daily freeze (shadow.py).
#
#   LOCK   a pick whose uncertainty is at most LOCK_BITS (0.469 bits = 90%).
#          The same entropy line for all three systems, so "whose locks hold
#          up" is a fair contest.
#   BETS   flat 1 unit on the moneyline, on the side the system rates above
#          the market's vig-free price:
#            BOB, BOB-B  the probability-gap rule: |p - q| >= EDGE (percentage points)
#            BOB-I       the information rule:     KL(p || q) >= K (bits)
#          KL weighs the same 5-point gap more near the extremes (a 90-vs-95
#          disagreement is more bits than 50-vs-55), which is where a
#          calibrated model's disagreement with the market means most.
#
# Thresholds are tuned walk-forward: season Y uses the threshold with the best
# ROI over seasons before Y (at least MIN_BETS bets). Live play uses the value
# tuned on every backtest season, frozen in data/bob_i/policy.json.

import json
import os

import numpy as np
import pandas as pd

from bob_i import info

POLICY_FILE = os.path.join("data", "bob_i", "policy.json")
MIN_BETS = 150

RULES = {
    # name: (grid, default before any history, unit)
    "gap": ([0.02, 0.03, 0.04, 0.05, 0.07, 0.10, 0.15], 0.05, "pp"),
    "kl": ([0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.20], 0.02, "bits"),
}
SYSTEM_RULE = {"BOB": "gap", "BOB-B": "gap", "BOB-I": "kl"}


def disagreement(rule, p, q):
    """The quantity a rule thresholds: |p - q| or KL(p || q)."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    return np.abs(p - q) if rule == "gap" else info.kl_bits(p, q)


def bets(p, q, ml_home, ml_away, y=None, rule="gap", threshold=0.05):
    """Flat 1u moneyline bets. Returns a DataFrame aligned with the inputs:
    BET (bool), SIDE (+1 home / -1 away), PRICE, and if y is given WON and
    PROFIT (units). Games without a market price never bet."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    ml_h, ml_a = np.asarray(ml_home, float), np.asarray(ml_away, float)
    ok = np.isfinite(p) & np.isfinite(q) & np.isfinite(ml_h) & np.isfinite(ml_a)
    side = np.where(p >= q, 1, -1)
    bet = ok & (disagreement(rule, np.where(ok, p, .5), np.where(ok, q, .5)) >= threshold) \
        & (p != q)
    price = np.where(side == 1, ml_h, ml_a)
    out = pd.DataFrame({"BET": bet, "SIDE": side, "PRICE": price})
    if y is not None:
        y = np.asarray(y, float)
        won = np.where(side == 1, y == 1, y == 0)
        out["WON"] = won & bet
        out["PROFIT"] = np.where(bet, np.where(won, info.american_payout(price), -1.0), 0.0)
    return out


def roi(b):
    n = int(b["BET"].sum())
    return {"bets": n, "won": int(b["WON"].sum()), "units": float(b["PROFIT"].sum()),
            "roi": float(b["PROFIT"].sum() / n) if n else np.nan}


def tune_walk_forward(df, p_col, rule, q_col="P_MKT", y_col="HOME_WIN"):
    """Per-season threshold chosen on prior seasons only. Returns
    ({season: threshold}, threshold tuned on ALL seasons for live play)."""
    grid, default, _ = RULES[rule]
    m = df[df[p_col].notna() & df[q_col].notna()]
    seasons = sorted(m["YEAR"].unique())

    def best(sub):
        scores = []
        for t in grid:
            r = roi(bets(sub[p_col], sub[q_col], sub["ML_HOME"], sub["ML_AWAY"],
                         sub[y_col], rule, t))
            if r["bets"] >= MIN_BETS:
                scores.append((r["roi"], -t, t))
        return max(scores)[2] if scores else default

    per = {}
    for s in seasons:
        prior = m[m["YEAR"] < s]
        per[int(s)] = best(prior) if len(prior) else default
    return per, (best(m) if len(m) else default)


def tier(p, q, k_bits):
    """BOB-I's label for a game: EDGE (bet), LOCK (H <= 0.469 bits) or PASS."""
    p = np.asarray(p, float)
    q = np.asarray(q, float)
    has_q = np.isfinite(q)
    kl = np.where(has_q, info.kl_bits(p, np.where(has_q, q, .5)), np.nan)
    edge = has_q & (np.nan_to_num(kl) >= k_bits) & (p != q)
    lock = info.entropy_bits(p) <= info.LOCK_BITS
    return np.where(edge, "EDGE", np.where(lock, "LOCK", "PASS"))


def save_policy(thresholds, path=POLICY_FILE, extra=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    body = {"lock_bits": round(info.LOCK_BITS, 4), "lock_p": info.LOCK_P,
            "rules": {s: {"rule": SYSTEM_RULE[s], "threshold": thresholds[s],
                          "unit": RULES[SYSTEM_RULE[s]][2]} for s in thresholds},
            **(extra or {})}
    with open(path, "w") as f:
        json.dump(body, f, indent=2)
    return body


def load_policy(path=POLICY_FILE):
    """Frozen live thresholds; RULES defaults if the backtest hasn't run."""
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {"lock_bits": round(info.LOCK_BITS, 4), "lock_p": info.LOCK_P,
            "rules": {s: {"rule": r, "threshold": RULES[r][1], "unit": RULES[r][2]}
                      for s, r in SYSTEM_RULE.items()}}

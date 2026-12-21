# bob_i/info.py — the information-theory toolkit BOB-I is built from. Pure
# numpy/pandas, no I/O, everything in BITS (log base 2).
#
#   entropy_bits(p)          H(p): how uncertain a forecast is. 1 = coin flip, 0 = lock.
#   log_loss_bits(p, y)      cross-entropy: how surprised the forecast was by what happened.
#   info_gain_bits(p, q, y)  bits per game that forecast p saved over forecast q.
#   kl_bits(p, q)            KL(p || q): how far forecast p is from forecast q (the market).
#   devig_home(ml_h, ml_a)   the market's vig-free P(home) from two American moneylines.
#   mutual_info_bits(x, y)   I(X; Y): how much a feature tells you about the result.
#   mrmr_order(X, y, names)  max-relevance / min-redundancy feature ranking.

import numpy as np
import pandas as pd

EPS = 1e-12
LOCK_P = 0.90                 # a "lock" is a pick at >= 90%: H <= H(0.9)


def _p(p):
    return np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)


def entropy_bits(p):
    """Binary entropy in bits. Scalars or arrays; H(0) = H(1) = 0."""
    p = _p(p)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


LOCK_BITS = float(entropy_bits(LOCK_P))       # 0.469 bits


def log_loss_bits(p, y):
    """Per-game cross-entropy in bits of forecast p for outcome y (1/0)."""
    p, y = _p(p), np.asarray(y, dtype=float)
    return -(y * np.log2(p) + (1 - y) * np.log2(1 - p))


def info_gain_bits(p, q, y):
    """Per-game bits forecast p saved versus forecast q (positive = p better)."""
    return log_loss_bits(q, y) - log_loss_bits(p, y)


def kl_bits(p, q):
    """KL(p || q) in bits between two binary forecasts. If p is right, this is
    the expected log-growth a Kelly bettor at q's fair odds gains per game."""
    p, q = _p(p), _p(q)
    return p * np.log2(p / q) + (1 - p) * np.log2((1 - p) / (1 - q))


def american_to_prob(ml):
    """Raw (vigged) implied probability of an American moneyline. NaN-safe."""
    ml = np.asarray(ml, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(ml > 0, 100.0 / (ml + 100.0), -ml / (-ml + 100.0))


def american_payout(ml):
    """Profit per 1 unit staked on a winning American moneyline."""
    ml = np.asarray(ml, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(ml > 0, ml / 100.0, 100.0 / -ml)


def devig_home(ml_home, ml_away):
    """Vig-free market P(home wins) (proportional devig). NaN where a line is
    missing or the two prices don't make a valid two-way market."""
    h, a = american_to_prob(ml_home), american_to_prob(ml_away)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = h / (h + a)
    bad = ~np.isfinite(out) | (h + a < 0.98) | (h + a > 1.25)
    return np.where(bad, np.nan, out)


# ──────────────────────────────────────────────────────────────
# MUTUAL INFORMATION (feature selection)
# ──────────────────────────────────────────────────────────────

def _quantile_bins(x, n_bins):
    """Equal-frequency bin codes (0..n_bins-1) for a numeric vector. A feature
    with few distinct values (HOME_COURT) keeps its own values as codes, so ties
    are never split across bins at random."""
    s = pd.Series(np.asarray(x, dtype=float))
    if s.nunique() <= n_bins:
        return pd.factorize(s, sort=True)[0].astype(int)
    r = s.rank(method="first").to_numpy()
    return np.minimum((r - 1) * n_bins // len(r), n_bins - 1).astype(int)


def _mi_codes(a, b):
    """I(A; B) in bits for two integer code vectors (plug-in estimate)."""
    ka, kb = a.max() + 1, b.max() + 1
    joint = np.bincount(a * kb + b, minlength=ka * kb).reshape(ka, kb) / len(a)
    pa, pb = joint.sum(1, keepdims=True), joint.sum(0, keepdims=True)
    nz = joint > 0
    return float((joint[nz] * np.log2(joint[nz] / (pa @ pb)[nz])).sum())


def mutual_info_bits(x, y, n_bins=10):
    """I(X; Y) in bits between a numeric feature (binned into equal-frequency
    bins) and a binary outcome. With 10 bins and tens of thousands of games the
    plug-in bias is ~0.0001 bits, far below the signal."""
    return _mi_codes(_quantile_bins(x, n_bins), np.asarray(y, dtype=int))


def mrmr_order(X, y, names, n_bins=10):
    """Rank features by mRMR (max relevance, min redundancy): at each step take
    the feature with the highest  I(f; y) - mean_{s chosen} I(f; s).
    Returns a DataFrame in selection order: feature, relevance, redundancy, score.
    Constant features (zero relevance) go last."""
    X = np.asarray(X, dtype=float)
    codes = [_quantile_bins(X[:, j], n_bins) for j in range(X.shape[1])]
    y = np.asarray(y, dtype=int)
    rel = np.array([_mi_codes(c, y) for c in codes])
    chosen, rows = [], []
    remaining = list(range(X.shape[1]))
    red_sum = np.zeros(X.shape[1])
    while remaining:
        if chosen:
            last = chosen[-1]
            for j in remaining:
                red_sum[j] += _mi_codes(codes[j], codes[last])
            red = red_sum / len(chosen)
        else:
            red = np.zeros(X.shape[1])
        score = rel - red
        j = max(remaining, key=lambda k: (score[k], rel[k]))
        rows.append({"feature": names[j], "relevance_bits": rel[j],
                     "redundancy_bits": red[j], "mrmr_bits": score[j]})
        chosen.append(j)
        remaining.remove(j)
    return pd.DataFrame(rows)


# ──────────────────────────────────────────────────────────────
# SCORECARDS
# ──────────────────────────────────────────────────────────────

def scorecard(p, y, base=None):
    """Accuracy, Brier, log loss (bits/game) and, if a baseline forecast is
    given, information gain over it (bits/game)."""
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    out = {"n": int(len(y))}
    if not len(y):
        return {**out, "acc": np.nan, "brier": np.nan, "bits": np.nan, "gain_bits": np.nan}
    out["acc"] = float(((p >= 0.5) == (y == 1)).mean())
    out["brier"] = float(np.mean((p - y) ** 2))
    out["bits"] = float(log_loss_bits(p, y).mean())
    out["gain_bits"] = float(info_gain_bits(p, base, y).mean()) if base is not None else np.nan
    return out

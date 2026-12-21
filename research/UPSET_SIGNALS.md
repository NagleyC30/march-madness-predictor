# Can anything predict market upsets? (2026-12-21)

`python -m research.upset_signals test`. Walk-forward, 2020-2026, 29,485 games
with a clean moneyline and both teams' signals. Score: out-of-sample log loss
(bits/game) of a small logistic model that starts from the market's log-odds.

## Result: no, not rest, travel or variance

| Signals added to the market | Bits gained vs the re-fitted market |
|---|---|
| Market only, re-fitted (favorite-longshot fix) | 0 (it is +0.0024 vs the raw market) |
| + rest / travel | -0.0002 |
| + variance (home-minus-away) | -0.0001 |
| + variance x market (does variance pull games toward 50/50?) | -0.0001 |
| + everything | -0.0003 |

Every group makes the forecast slightly *worse* out of sample, and when a model
flips the market's favorite it is right 46-50% of the time. Betting the
disagreements loses 1-4% in every era.

## Direct check (favorites priced 60-90%, 22,622 games)

Upsets happen less often than priced in every slice (the favorite-longshot
bias). The directions match intuition, the sizes don't clear noise (± ~0.5 pt):

| Slice | Upset rate | Priced | Excess |
|---|---|---|---|
| Underdog 3PA rate, low / high third | 23.8% / 24.6% | 26.2% / 26.1% | -2.3 / -1.6 pts |
| Underdog margin volatility, low / high third | 24.2% / 24.8% | 26.4% / 25.8% | -2.2 / -1.0 pts |
| Game pace, slow / fast third | 25.2% / 23.9% | 26.6% / 25.9% | -1.4 / -2.0 pts |
| Favorite on a back-to-back (532) | 27.3% | 27.4% | ~0 |
| Favorite crossed 2+ time zones (99) | 34.3% | 29.9% | +4.4 (n too small) |

## What this means

The market already prices rest, travel and style. Including all prior tests,
nothing in our data (ratings, availability, calendar, rest, travel, variance)
beats the re-fitted market price. The only reliable pattern is that underdogs
win less often than their price implies, which means a calibrated "upset model"
mostly learns to bet against upsets, and the vig eats that edge.

Remaining ideas that could carry information the market prices late: line
movement (open vs close, CBBD has opening lines from 2025) and real-time
lineup news (no history to test).

## Data

data/upset/: CBBD games with venues, per-game team stats, team home cities
(2015-2026, ~220 calls). Venues geocoded offline with geonamescache (state
centre as fallback).

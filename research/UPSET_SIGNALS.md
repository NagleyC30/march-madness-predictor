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

# Line movement (2026-12-21)

`python -m research.line_movement fetch 2022 2027` then `test`. CBBD has
opening spreads from 2025 on (none before), no opening moneylines. MOVE = open
minus close spread (home side). Fitted on 2025, scored on 2026 (4,999 games
with both spreads and a matching venue), plus BOB's frozen live 2026-27 picks.

## 1. Does the move predict upsets beyond the closing price? No.

With the closing price from the same CBBD record as the move: -0.0003
bits/game (95% CI -0.0007 to +0.0001). A first version that used the closing
moneyline from lines_history showed +0.0016, but that mixed two price sources;
it disappears on a like-for-like close. The closing line has already absorbed
the move.

## 2. Does BOB see the move coming? Yes, the clearest signal found so far.

When BOB disagrees with the OPENING line, the line tends to move BOB's way
before tip-off (closing-line value):

| | Games | corr(BOB vs open, move) | Line moved BOB's way | Avg CLV | ATS at the open |
|---|---|---|---|---|---|
| Backtest 2026, BOB gap >= 5 pts | 2,372 | +0.16 | 51.4% | +0.66 prob pts | 51.3% |
| Backtest 2026, BOB-B gap >= 10 pts | 1,064 | +0.18 | 54.2% | +1.26 | 52.7% |
| **Live 2026-27, BOB gap >= 5 pts** | 326 | +0.19 | **65.0%** | **+1.36** | 51.8% |
| **Live 2026-27, BOB gap >= 10 pts** | 130 | | **66.3%** | **+1.84** | 51.5% |

"Moved BOB's way" counts games where the line moved at all. ATS break-even at
-110 is 52.4%.

Reading: BOB's numbers predict where the market is going, so its value is at
the opening number, not the close. That is the standard sign of a real edge
(beating the closing line), but against-the-spread results at the open are not
yet above break-even (51.5-52.9% on 130-2,372 games, roughly +/-1.5-4 pts of
noise). Part of the move is likely the market converging on the same public
ratings BOB uses, which an early bettor can still capture.

Next: record the line at BOB's 8 a.m. freeze and at close every day, and track
CLV live; the season adds ~4,000 games with opening lines.

# Linear-extrapolate uptrend signal method

## Date and Context
2026-11-14. Requested a new PyTAAA variant (`naz100_extrap`) that uses
a gapped linear-trend extrapolation to classify stocks as up- or
down-trending when monthly holdings are selected.

## Problem Statement
Add `uptrendSignalMethod: "linear_extrapolate"` so down-trending stocks
receive signal 0 and are excluded from ranking/selection for the month.

## Solution Overview
For each stock and date `j`, fit a least-squares line to the midpoint
of the min/max price channel (`dpgchannel_2D`, using `minperiod`,
`maxperiod`, `incperiod`) over the `numdaysinfit` days ending at
`j - offset`, and extrapolate it to `j`. Signal is 1 when the price is
at or above the extrapolated value. The existing pipeline freezes the
signal on the first trading day of each month, and all weighting
methods already exclude signal-0 stocks.

## Key Changes
- `functions/ta/signal_generation.py`: `linear_extrapolated_trend_2D()`
  (vectorized rolling OLS via cumulative sums) and the new
  `computeSignal2D` branch. `linear_extrap` is accepted as an alias.
- `functions/dailyBacktest.py`: pass `minperiod`, `maxperiod`,
  `incperiod`, `numdaysinfit`, `offset` from JSON into signal params.
- `functions/backtesting/core_backtest.py`: pass `numdaysinfit` and
  `offset` to `computeSignal2D` for Monte Carlo backtests.
- `tests/test_compute_signal.py`: polyfit-equivalence and signal tests.
- `pytaaa_naz100_extrap.json`: method renamed to `linear_extrapolate`.

## Technical Details
- No look-ahead: the fit uses only data up to `j - offset`.
- Dates without a full, NaN-free fit window get signal 0.
- Unlike the legacy `recentChannelFit`, abscissas are aligned exactly
  with the data indices (legacy code is shifted by one day).

## Testing
- New unit tests pass; full suite: 3 pre-existing unrelated failures.
- Real Naz100 data (223 x 9034): signal computed in ~0.6 s; daily
  backtest ran successfully against a temporary copy of the config.

## Follow-up Items
- Web rank table trend columns were intentionally not restored.
- Tune `numdaysinfit`/`offset` via Monte Carlo for this variant.

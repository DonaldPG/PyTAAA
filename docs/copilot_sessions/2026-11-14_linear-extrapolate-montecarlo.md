# Linear-Extrapolate Monte Carlo Optimization

## Date and Context

2026-11-14. Follow-up to the `linear_extrapolate` uptrend signal
(see `2026-11-14_linear-extrapolate-uptrend-signal.md`). The user asked
for a Monte Carlo entry point that tunes the new method's parameters.
Plan: `docs/LINEAR_EXTRAPOLATE_MONTE_CARLO_PLAN.md`.

## Problem Statement

`pytaaa_backtest_montecarlo.py` mapped `linear_extrapolate` onto the
`naz100_pine` scenario, so `numdaysinfit` and `offset` were never
varied, the CSV had no columns for them, and there was no way to fit
prices directly instead of the channel midpoint.

## Solution Overview

- New JSON key `linearFitTarget` (`channel_mid` default, or `prices`).
- New `naz100_extrap` / `sp500_extrap` sampling scenarios that vary
  `numdaysinfit`, `offset` and `linearFitTarget`.
- CSV columns, failed-trial guard, CLI `--fixed-weight-method` and
  `--seed`, an evaluation script, and an apply-trial script.

## Key Changes

- `functions/ta/signal_generation.py`: `_rolling_ols_extrapolate()`,
  `fit_target` argument, `LINEAR_FIT_TARGETS`.
- `functions/config_accessors.py`, `functions/dailyBacktest.py`,
  `functions/backtesting/core_backtest.py`: pass `linearFitTarget`.
- `functions/backtesting/parameter_exploration.py`: extrap scenarios,
  constraints, JSON+one choices 13–15, `fixed_weight_method`.
- `functions/backtesting/output_writers.py`: 3 new trailing columns.
- `functions/backtesting/monte_carlo_runner.py`: skip `'error'`
  results, `failed_trials` in summary, forward `fixed_weight_method`.
- `pytaaa_backtest_montecarlo.py`: `--fixed-weight-method`, `--seed`.
- New `scripts/evaluate_extrap_montecarlo.py`,
  `scripts/apply_montecarlo_trial.py`.
- `pytaaa_naz100_extrap.json`: added `"linearFitTarget": "channel_mid"`.

## Technical Details

- Extrap-only sampling draws happen after the existing draws, and the
  extra JSON keys are copied only for extrap scenarios, so other
  models' seeded parameter streams and trial dicts are unchanged
  (verified by diffing seeded output before and after).
- In extrap scenarios `monthsToHold` is fixed to the JSON value.
- `offset` is clamped to `[0, numdaysinfit - 1]`, `numdaysinfit >= 5`.
- With `--fixed-weight-method` the weight-method draw still happens so
  the random stream matches a random-weight run with the same seed.

## Testing

- New tests in `tests/test_compute_signal.py`,
  `tests/test_config_split.py`,
  `tests/test_backtesting_parameter_exploration.py`,
  `tests/test_backtesting_output_writers.py`,
  `tests/test_pytaaa_backtest_montecarlo.py`,
  `tests/test_evaluate_extrap_montecarlo.py`,
  `tests/test_apply_montecarlo_trial.py`.
- 3-trial smoke run on a temp JSON copy (outputs in `/tmp`, removed):
  CSV fit columns matched each per-trial JSON; evaluation and apply
  `--dry-run` scripts ran on the real output.

## Follow-up Items

- Run the production studies in Section 6.2 of the plan.
- Consider removing signal-irrelevant MA/percentile parameters from
  JSON+one choices for extrap scenarios.
- `Naz100_symbols.txt` (lowercase `s`) is missing from the CLI
  `runnum_map`; use `--tag`.

## Follow-up: beat-BuyHold values on backtest plots

- `plot_generation.generate_backtest_plot` had hard-coded
  `beatBuyHoldTest2 = 0.0` (and the VarPct variant), so every PNG showed
  `0.00%`. It now calls `monte_carlo_runner.compute_beat_buy_hold`, which
  uses the same benchmark (`np.mean(value, axis=0)`) and formulas as the
  CSV. `core_backtest` passes `stock_values=value`.
- Each line now reads `beatBuyHoldTest2 (beatBuyHoldTest)` and adds
  "beats BuyHold..." when `beatBuyHoldTest > 0`, as in the legacy script.
  Black is the traded portfolio and matches the CSV row; blue is VarPct.
- `beatBuyHoldTest` is not a fraction. It is the 1/N-weighted average of
  (portfolio Sharpe − B&H Sharpe) over 15/10/5/3/2/1 years, identical to
  `PyTAAA_backtest_sp500_pine_refactored.py`. Typical range is about −1
  to 3. The fraction is `beatBuyHoldTest2` (score / 27, shown as %).
- Test: `tests/test_backtesting_plot_beat_buy_hold.py`.

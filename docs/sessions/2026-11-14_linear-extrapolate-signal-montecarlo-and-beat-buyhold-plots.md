# Session Summary: Linear-Extrapolate Uptrend Signal, Monte Carlo Tuning, and Beat-BuyHold Plot Fix (2026-11-14)

## Context and Goals
- The daily webpage holdings table used to show price-trend columns based
  on a linear fit to adjusted prices (skipping the most recent few days),
  extrapolated to today and compared with the current price. The goal was
  to reuse that idea as a new stock-selection signal, not to restore the
  columns.
- Add a new PyTAAA variant, `naz100_extrap`, that:
  - classifies stocks as up- or down-trending at the start of each month
    from the linear-fit extrapolation, and
  - adjusts ranks so down-trending stocks aren't selected for that month.
- Add `"linear_extrapolate"` as an `uptrendSignalMethod` value. Config:
  `/Users/donaldpg/pyTAAA_data/naz100_extrap/pytaaa_naz100_extrap.json`.
- Plan and implement a Monte Carlo (MC) optimization of the new method.
  It should vary:
  - the fit length (`numdaysinfit`),
  - the number of excluded recent days (`offset`), and
  - whether the fit uses prices directly or the midpoint of the min/max
    channel.
- Keep saving a per-trial params JSON and value-history PNG, and document
  how to evaluate the resulting CSV.
- Fix the MC per-trial PNGs, which showed 0.00% for the beat-buy-and-hold
  metrics even though the CSV had real `beatBuyHoldTest` /
  `beatBuyHoldTest2` values.
- Check whether the CSV range of `beatBuyHoldTest` (about -0.4 to 3.0)
  is correct, since a fraction was expected.

## What Was Done
- Added the `linear_extrapolate` uptrend signal:
  - Stocks whose price is below the extrapolated trend get signal 0.
  - The existing pipeline freezes the signal on the first trading day of
    each month, and all weighting methods already exclude signal-0
    stocks, so down-trending names drop out of selection for the month.
- Added a new JSON key `linearFitTarget`:
  - `channel_mid` (default) fits the min/max channel midpoint.
  - `prices` fits adjusted closes directly.
- Wrote the plan `docs/LINEAR_EXTRAPOLATE_MONTE_CARLO_PLAN.md` and then
  implemented its Tasks 1–8:
  - New `naz100_extrap` / `sp500_extrap` MC sampling scenarios that vary
    `numdaysinfit`, `offset` and `linearFitTarget`.
  - Three new trailing CSV columns: `numdaysinfit`, `offset`,
    `linearFitTarget`.
  - Failed trials are skipped and counted in the run summary.
  - New CLI options `--fixed-weight-method` and `--seed`.
  - New `scripts/evaluate_extrap_montecarlo.py`, which ranks trials, shows
    a fit-target summary and a binned heat map, and recommends a trial.
  - New `scripts/apply_montecarlo_trial.py`, which copies tuned keys into
    the params JSON with a timestamped backup and supports `--dry-run`.
- Confirmed the plot bug: `plot_generation.py` hard-coded
  `beatBuyHoldTest2 = 0.0` and `beatBuyHoldTest2VarPct = 0.0`, and never
  showed `beatBuyHoldTest`. The plots now show both values, matching the
  CSV.
- Confirmed the CSV `beatBuyHoldTest` values are correct:
  - It is not a fraction. It is a weighted average of the portfolio's
    Sharpe ratio minus buy-and-hold's over 15/10/5/3/2/1 years.
  - The formula and benchmark are the same as the legacy
    `PyTAAA_backtest_sp500_pine_refactored.py`.
  - Earlier naz100_pine MC CSVs show similar ranges (about -1.25 to 2.2).
  - The fraction is `beatBuyHoldTest2`.

## How Was It Done
- Signal (`functions/ta/signal_generation.py`):
  - `linear_extrapolated_trend_2D()` computes a vectorized rolling
    least-squares fit using cumulative sums (`_rolling_ols_extrapolate`).
  - For date `j` it fits the `numdaysinfit` days ending at `j - offset`
    and extrapolates to `j`, so there is no look-ahead. Dates without a
    full, NaN-free window get signal 0.
  - `computeSignal2D` reads `numdaysinfit`, `offset` and
    `linearFitTarget`. An unknown fit target raises `ValueError`.
- Parameter plumbing: `functions/config_accessors.py`,
  `functions/dailyBacktest.py` and
  `functions/backtesting/core_backtest.py` pass the fit settings into the
  signal parameters.
- MC sampling (`functions/backtesting/parameter_exploration.py`):
  - Ranges: `numdaysinfit` 10/40/150 (min/typical/max), `offset` 0/5/20,
    merged onto the naz100_pine ranges.
  - Constraints: `numdaysinfit >= 5`, `offset` clamped to
    `[0, numdaysinfit - 1]`. `monthsToHold` is fixed to the JSON value.
  - The extra random draws happen after the existing ones, so other
    models' seeded parameter streams are unchanged (verified by diffing
    seeded output).
- Beat-BuyHold plot fix:
  - Added `compute_beat_buy_hold()` to
    `functions/backtesting/monte_carlo_runner.py`. It reuses
    `_compute_bh_stats` and `_compute_metrics`, the same code that fills
    the CSV.
  - `generate_backtest_plot()` takes a new `stock_values` argument;
    `core_backtest` passes `stock_values=value`.
  - The plot computes both metrics for the traded portfolio (black line)
    and the variable-percent-invested portfolio (blue line).
  - Each line reads `beatBuyHoldTest2 (beatBuyHoldTest)` and adds
    "beats BuyHold..." when `beatBuyHoldTest > 0`, as in the legacy
    script.
- Validation:
  - Unit tests for each change.
  - Smoke MC runs on a temporary copy of the config with outputs in
    `/tmp`, removed afterwards because the config contains credentials.
  - In the 1-trial check, the plot text matched the CSV rows exactly
    (1.656 / 66.67% and 1.784 / 66.67%).

## When Was It Done and By Whom
- Date: 2026-11-14
- Performed by: Donald Griffith with GitHub Copilot (AI assistant using
  Copilot SDK in VS Code)

## Basic Info (Relevant Commits, Files Involved)
- Branch at time of work: refactor-2026-08-30
- Code files touched:
  - functions/ta/signal_generation.py
  - functions/config_accessors.py
  - functions/dailyBacktest.py
  - functions/backtesting/core_backtest.py
  - functions/backtesting/parameter_exploration.py
  - functions/backtesting/output_writers.py
  - functions/backtesting/monte_carlo_runner.py
  - functions/backtesting/plot_generation.py
  - pytaaa_backtest_montecarlo.py
  - scripts/evaluate_extrap_montecarlo.py (new)
  - scripts/apply_montecarlo_trial.py (new)
  - docs/ARCHITECTURE.md
- Tests:
  - tests/test_compute_signal.py
  - tests/test_config_split.py
  - tests/test_backtesting_parameter_exploration.py
  - tests/test_backtesting_output_writers.py
  - tests/test_pytaaa_backtest_montecarlo.py
  - tests/test_evaluate_extrap_montecarlo.py (new)
  - tests/test_apply_montecarlo_trial.py (new)
  - tests/test_backtesting_plot_beat_buy_hold.py (new)
- Docs:
  - docs/LINEAR_EXTRAPOLATE_MONTE_CARLO_PLAN.md
  - docs/copilot_sessions/2026-11-14_linear-extrapolate-uptrend-signal.md
  - docs/copilot_sessions/2026-11-14_linear-extrapolate-montecarlo.md
- Config outside the repo: `pytaaa_naz100_extrap.json` (method set to
  `linear_extrapolate`; added `"linearFitTarget": "channel_mid"`).
- Test status:
  - Targeted tests pass.
  - Full suite: 3 failures that were already present and are unrelated
    (`test_read_symbols_changes` x2,
    `test_synthetic_backtest::test_noise_utils_imports`).
- Commit/push details: reported after the commit/push step.

## Next and/or Future Follow-up Work Suggestions
- Run the production MC studies in Section 6.2 of the plan, evaluate them
  with `scripts/evaluate_extrap_montecarlo.py`, then apply the chosen
  trial with `scripts/apply_montecarlo_trial.py --dry-run` first.
- Consider dropping MA/percentile parameters from the "JSON+one" choices
  in extrap scenarios, because they don't affect the `linear_extrapolate`
  signal.
- Add `Naz100_symbols.txt` (lowercase `s`) to the CLI `runnum_map`; until
  then use `--tag`.
- Optionally restore the webpage price-trend columns using
  `linear_extrapolated_trend_2D` so the table shows the same signal used
  for selection.

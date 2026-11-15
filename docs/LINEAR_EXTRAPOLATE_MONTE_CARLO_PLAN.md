# Monte Carlo Optimization Plan — `linear_extrapolate` Uptrend Method

Status: **Implemented** 2026-11-14 (Tasks 1–8). See Section 8.
Model: `naz100_extrap`
Config: `/Users/donaldpg/pyTAAA_data/naz100_extrap/pytaaa_naz100_extrap.json`

---

## 1. Goal

Find the parameters for the `linear_extrapolate` uptrend signal that
work best. This signal decides which stocks count as up-trending on the
first trading day of each month. Only those stocks can be chosen as
holdings for that month. The Monte Carlo run must vary these settings:

| Parameter | JSON key | Meaning | Type |
|---|---|---|---|
| Fit window length | `numdaysinfit` | Days in the least-squares fit | int |
| Excluded recent days | `offset` | Most recent days left out of the fit, then extrapolated across | int |
| Fit target | `linearFitTarget` (**new**) | `"channel_mid"` = fit the midpoint of the min/max channel (current behavior); `"prices"` = fit adjusted closes directly | str |

Each trial must:

- write one CSV row that includes the three values above;
- save a complete PyTAAA params JSON (one per trial), which already
  happens;
- save a PNG plot of portfolio value history, which already happens.

The values that win must be easy to copy into the main params JSON.

---

## 2. State Before Implementation (verified in code)

All rows below were addressed by Tasks 1–8; see Section 8 for the
resulting behavior.

| Area | File | Current behavior |
|---|---|---|
| CLI entry point | `pytaaa_backtest_montecarlo.py` | Driven by the JSON file. Options: `--json`, `--trials`, `--max-plots`, `--tag`, `--params-file` |
| Orchestrator | `functions/backtesting/monte_carlo_runner.py` → `run_monte_carlo_backtest()` | Loops over trials, writes CSV rows, saves checkpoints, and exports the best-Sharpe JSON |
| Parameter sampling | `functions/backtesting/parameter_exploration.py` → `generate_random_parameters()` | Uses 3 phases (exploration 90%, JSON+one-varied 10%, JSON-exact last trial). `_derive_scenario()` maps `linear_extrapolate` to **`naz100_pine`**, so `numdaysinfit` and `offset` are **never varied** |
| Per-trial JSON | `core_backtest.create_temporary_json()` | Deep-copies the base `Valuation` section, overlays the trial params, and writes `{model_id}_backtest_montecarlo_{date}_{runnum}_{trial:03d}.json` |
| Per-trial PNG | `core_backtest.execute_single_backtest(generate_plot=True)` | Writes the PNG with the same name stem, limited by `--max-plots` |
| Signal | `functions/ta/signal_generation.py` | `linear_extrapolated_trend_2D()` fits **channel midpoint only**. `computeSignal2D` reads `numdaysinfit` and `offset` |
| MC signal params | `core_backtest.execute_single_backtest()` → `signal_params` | Already passes `numdaysinfit` and `offset` (added 2026-11-14) |
| Daily pipeline params | `functions/config_accessors.get_json_params()` | Uses an **explicit whitelist** of keys. A new key such as `linearFitTarget` is dropped unless it is added here |
| Daily backtest | `functions/dailyBacktest.py` | Copies `minperiod`, `maxperiod`, `incperiod`, `numdaysinfit`, `offset` from the JSON. A new key must be added to this list |
| CSV columns | `functions/backtesting/output_writers.py` → `_CSV_COLUMNS`, `format_csv_row()` | Has no `numdaysinfit`, `offset`, or fit-target columns |
| Failure handling | `core_backtest.run_single_monte_carlo_realization()` | When a trial raises an exception it returns a fallback dict (`'error'` key, B&H `monthvalue`). The runner then **writes that fallback as a valid CSV row** |

Other facts:

- `symbols_file` basename is `Naz100_symbols.txt` (lowercase `s`).
  the `runnum_map` in `pytaaa_backtest_montecarlo.py` doesn't match it, so the default runnum
  `run2508d` and default `hold_months` are used. **Use `--tag`.**
- `model_id` is taken from the `webpage` path, giving `naz100_extrap`.
- Outputs go to `/Users/donaldpg/pyTAAA_data/naz100_extrap/pytaaa_backtest/`.
- `stockWeightMethod` is chosen at random for every trial
  (42.5% / 15% / 42.5%).

---

## 3. Design Decisions

1. **New JSON key `linearFitTarget`**, values `"channel_mid"` (the
   default, same as today) or `"prices"`. When the key is missing,
   behavior stays as it is now.
2. **New scenario key `naz100_extrap`** (plus `sp500_extrap` for
   symmetry) in `_derive_scenario()`. It applies whenever
   `uptrendSignalMethod` is `linear_extrapolate` or `linear_extrap`.
   `_RANGES` gets entries for those scenarios that copy the
   `naz100_pine` ranges and add:

   | Key | (low, mid, high) | Constraint |
   |---|---|---|
   | `numdaysinfit` | `(10, 40, 150)` | int, `>= 5` |
   | `offset` | `(0, 5, 20)` | int, `>= 0`, `offset < numdaysinfit` |

   `linearFitTarget` is drawn from `["channel_mid", "prices"]` with
   50/50 probability. Extrapolation-specific sampling only happens for
   extrap scenarios, so the other models produce **identical** random
   streams and CSVs.
3. **Hold period**: in extrap scenarios, fix `monthsToHold` to the
   JSON value (1). Don't sample it from `hold_months`. The study is
   about the selection made at the start of each month.
4. **Stock weight method**: add the CLI flag
   `--fixed-weight-method/--random-weight-method`, default *random*
   (same as now). Using `--fixed-weight-method` keeps the JSON's
   `stockWeightMethod`, so the effect of the signal parameters can be
   isolated.
5. **CSV**: append three columns **after** `param varied`:
   `numdaysinfit,offset,linearFitTarget`. Adding them at the end keeps
   existing positional parsers and spreadsheets working.
6. **JSON+one-varied phase**: extend the varied-parameter index with
   `13 = numdaysinfit`, `14 = offset`, `15 = linearFitTarget`, only for
   extrap scenarios.
7. **JSON-exact trial**: add `numdaysinfit`, `offset`,
   `linearFitTarget` to `_JSON_PARAM_KEYS` so the final trial
   reproduces the JSON and its CSV row shows those values.
8. **Failed trials**: when `results` contains `'error'`, log it and
   `continue` without writing a CSV row. Otherwise a B&H fallback
   counts as a real trial.
9. **Applying winners to the main JSON**: add a new CLI,
   `scripts/apply_montecarlo_trial.py`. It copies the tunable
   `Valuation` keys from a chosen per-trial JSON into the main params
   JSON. It writes a timestamped backup first and **never** copies
   paths, credentials, or the `trial` key.

---

## 4. Implementation Tasks

Each task is small, has its own tests, and can be committed alone.
Do them in order.

### Task 1 — Direct-price fit option (signal)

- `functions/ta/signal_generation.py`
  - Move the cumulative-sum rolling OLS into a private helper,
    `_rolling_ols_extrapolate(y, numdaysinfit, offset)`.
  - Add the parameter `fit_target: str = "channel_mid"` to
    `linear_extrapolated_trend_2D(...)`. `"channel_mid"` keeps the
    current path. `"prices"` passes `adjClose` straight to the helper.
    Any other value raises `ValueError`.
  - In `computeSignal2D`, read
    `params.get("linearFitTarget", "channel_mid")`.
- Tests (`tests/test_compute_signal.py`):
  - `fit_target="prices"` gives the same result as an explicit
    `np.polyfit` on prices at several dates.
  - An invalid `fit_target` raises `ValueError`.
  - The existing channel-mid tests still pass without changes.

### Task 2 — Plumb `linearFitTarget` through configs

- `functions/config_accessors.py` → `get_json_params()`: add
  `"linearFitTarget": valuation_section.get("linearFitTarget", "channel_mid")`.
- `functions/dailyBacktest.py`: add `"linearFitTarget"` to the
  key-copy tuple (`minperiod`, ..., `offset`).
- `functions/backtesting/core_backtest.py` → `signal_params`: add
  `'linearFitTarget': validated_params.get('linearFitTarget', 'channel_mid')`.
- Add `"linearFitTarget": "channel_mid"` to the naz100_extrap JSON.
- Test: `get_json_params` on a temp JSON with and without the key.

### Task 3 — Sampling: extrap scenario

- `functions/backtesting/parameter_exploration.py`
  - Add `_LINEAR_EXTRAP_METHODS = ("linear_extrapolate", "linear_extrap")`.
  - `_derive_scenario()`: return `naz100_extrap` or `sp500_extrap` when
    `usm` is one of those methods.
  - Add those two entries to `_RANGES` (the `naz100_pine` ranges plus
    `numdaysinfit` and `offset`).
  - Add `_apply_extrap_constraints(p)`: `numdaysinfit >= 5`,
    `0 <= offset < numdaysinfit`, both cast to int.
  - `_generate_exploration_params(...)`: when the scenario is extrap,
    sample the 3 new keys and fix `monthsToHold` to the JSON value.
    Pass `params` and the scenario in. Keep the existing signature
    working with keyword defaults.
  - `_generate_json_plus_one_param(...)`: extrap scenarios use
    `randint(0, 15)` with the new branches 13–15. Other scenarios keep
    `randint(0, 12)`.
  - Add `numdaysinfit`, `offset`, `linearFitTarget` to `_JSON_PARAM_KEYS`.
  - `generate_random_parameters(..., fixed_weight_method=False)`: when
    True, use `params["stockWeightMethod"]`.
- Tests (`tests/test_backtesting_parameter_exploration.py`):
  - The scenario derivation covers both method names.
  - Over 200 seeded draws, exploration params stay within bounds and
    meet the constraints, and both fit targets appear.
  - With a fixed seed, the draws for non-extrap scenarios match what
    they were before the change. This is a regression guard: compare
    against values captured before editing.
  - The JSON-exact trial reproduces the three JSON values.

### Task 4 — CSV columns and failed-trial guard

- `output_writers.py`: append `,numdaysinfit,offset,linearFitTarget`
  to `_CSV_COLUMNS` and the matching values to `format_csv_row()`, as
  empty strings when missing.
- `monte_carlo_runner.py`: skip the CSV row when `"error" in results`,
  log it, and increment a `failed_trials` counter that goes into the
  returned summary.
- Tests (`tests/test_backtesting_output_writers.py`): the header ends
  with the new columns, and the header and row have the same number of
  fields.

### Task 5 — CLI options

- `pytaaa_backtest_montecarlo.py`:
  - `--fixed-weight-method/--random-weight-method` (default random),
    passed down through `output_paths` or a kwarg to
    `generate_random_parameters`.
  - `--seed INT` (optional). It seeds `numpy.random` and `random` so
    runs can be repeated.
  - Update the module docstring with an extrap example.
- Test (`tests/test_pytaaa_backtest_montecarlo.py`): Click
  `CliRunner` checks that both options parse. Mock
  `run_monte_carlo_backtest`.

### Task 6 — Evaluation script

New file `scripts/evaluate_extrap_montecarlo.py` (Click CLI). Section 6
describes how it is used.

- Inputs: `--csv PATH`, `--top N` (default 20),
  `--min-trials-per-bin` (default 5), and `--metric` (default
  `composite`).
- Steps:
  1. Load with pandas and drop rows where `Portfolio Sharpe` is NaN.
  2. Composite score = mean of the percentile ranks of
     `Sharpe 15 Yr`, `Sharpe 5 Yr`, `CAGR 15 Yr`, `CAGR 5 Yr`,
     `Avg Drawdown 15 Yr` (less negative is better), and
     `beatBuyHoldTest`.
  3. Print the top N trials with the 3 extrap params, the weight
     method, the key metrics, and the matching per-trial JSON and PNG
     paths. Each path is built by replacing `.csv` with `_{trial:03d}`.
  4. Print a group-by on `linearFitTarget`: count, and the median and
     IQR of the composite score and `Sharpe 15 Yr`.
  5. Pivot table: bins of `numdaysinfit` × bins of `offset`, median
     composite. Mask cells with too few trials. Save a heat-map PNG
     next to the CSV.
  6. Print the "robust region": the bin with the best median composite
     that has enough trials. Recommend the trial inside it with the
     highest composite.
- Test: run on a small synthetic CSV and check the top-N ordering and
  the group-by output.

### Task 7 — Apply chosen trial to main JSON

New file `scripts/apply_montecarlo_trial.py` (Click CLI):

- `--trial-json PATH` (the per-trial JSON) and `--json PATH` (the main
  config), plus `--dry-run`.
- Copies only these tunable `Valuation` keys: `numberStocksTraded`,
  `monthsToHold`, `LongPeriod`, `stddevThreshold`, `MA1`, `MA2`, `MA3`,
  `sma2factor`, `rankThresholdPct`, `riskDownside_min`,
  `riskDownside_max`, `sma_filt_val`, `lowPct`, `hiPct`,
  `stockWeightMethod`, `max_weight_factor`, `min_weight_factor`,
  `absolute_max_weight`, `apply_constraints`, `numdaysinfit`,
  `offset`, `linearFitTarget`.
- Writes `<json>.bak_<YYYYmmdd_HHMMSS>` first, then the updated JSON
  with `indent=4`. Prints a before/after diff of the changed keys.
- Test: use temp files to check that paths and credentials are
  untouched, the backup exists, and `--dry-run` writes nothing.

### Task 8 — Docs

- Update the "Current State" table in this file to reflect what was
  done.
- Add a session summary in `docs/copilot_sessions/`.

---

## 5. Instructions for Implementing Autonomously with Copilot

### 5.1 Prompt to paste into Copilot (agent mode)

```
Implement docs/LINEAR_EXTRAPOLATE_MONTE_CARLO_PLAN.md, Tasks 1–8, in
order. Work autonomously; do not ask questions unless a task is
genuinely blocked.

Rules:
- Follow .github/copilot-instructions.md (uv, PEP 8, 79-char lines,
  double quotes, type hints, block-comment style).
- After each task: run the targeted tests listed for that task with
  `PYTHONPATH=$(pwd) uv run pytest <files> -q`, fix failures, then
  commit with a conventional message (feat:/test:/docs:) and the
  Co-authored-by trailer. One commit per task.
- Do not change behavior for non-extrap scenarios. Before Task 3,
  capture seeded outputs of generate_random_parameters for
  naz100_pine and sp500_hma and assert they are unchanged afterwards.
- Do not modify pre-existing uncommitted changes unrelated to the
  task; if a file you need already has uncommitted edits, make
  additive edits only.
- Never print or commit credentials from the JSON configs.
- At the end, run the full suite (`PYTHONPATH=$(pwd) uv run pytest -q`)
  and report any failures, noting which pre-existed (known
  pre-existing failures: tests/test_read_symbols_changes.py x2,
  tests/test_synthetic_backtest.py::test_noise_utils_imports).
- Finish with a 3-trial smoke run (Section 6.1) and confirm the CSV
  has the new columns and that 3 JSON + 3 PNG files were written.
```

### 5.2 Checkpoints to review yourself

| After | Check |
|---|---|
| Task 1 | `pytest tests/test_compute_signal.py` passes and the daily signal is unchanged for `channel_mid` |
| Task 3 | The non-extrap regression test passes, which means the other models' MC runs are unaffected |
| Task 4 | The CSV header ends with `param varied,numdaysinfit,offset,linearFitTarget` |
| Smoke run | The per-trial JSON contains `numdaysinfit`, `offset`, `linearFitTarget` with values matching the CSV row |

---

## 6. Running the Monte Carlo and Evaluating

### 6.1 Smoke test (about a few minutes)

```bash
cd /Users/donaldpg/PyProjects/worktree2/PyTAAA
uv run python pytaaa_backtest_montecarlo.py \
    --json /Users/donaldpg/pyTAAA_data/naz100_extrap/pytaaa_naz100_extrap.json \
    --trials 3 --tag extrap-smoke --seed 1 \
    2>&1 | tee logs/naz100_extrap_mc_smoke.log
```

Then check that these files exist:

```bash
ls /Users/donaldpg/pyTAAA_data/naz100_extrap/pytaaa_backtest/ \
    | grep extrap-smoke
```

You should see 1 `.csv`, 1 `.log`, and the per-trial `_000.json` and
`_000.png` files, and so on for each trial.

### 6.2 Production run

Two runs are recommended. Each writes to its own CSV.

```bash
# A. Isolate signal params (weight method fixed to JSON value).
uv run python pytaaa_backtest_montecarlo.py \
    --json /Users/donaldpg/pyTAAA_data/naz100_extrap/pytaaa_naz100_extrap.json \
    --trials 500 --max-plots 500 --tag extrap-sig \
    --fixed-weight-method --seed 20261114 \
    2>&1 | tee logs/naz100_extrap_mc_sig.log

# B. Full exploration (weight method sampled too).
uv run python pytaaa_backtest_montecarlo.py \
    --json /Users/donaldpg/pyTAAA_data/naz100_extrap/pytaaa_naz100_extrap.json \
    --trials 500 --max-plots 100 --tag extrap-full \
    2>&1 | tee logs/naz100_extrap_mc_full.log
```

The CSV path is
`/Users/donaldpg/pyTAAA_data/naz100_extrap/pytaaa_backtest/naz100_extrap_backtest_montecarlo_<Y-M-D>_<tag>.csv`.

### 6.3 Evaluate the CSV

```bash
uv run python scripts/evaluate_extrap_montecarlo.py \
    --csv /Users/donaldpg/pyTAAA_data/naz100_extrap/pytaaa_backtest/naz100_extrap_backtest_montecarlo_<Y-M-D>_extrap-sig.csv \
    --top 20
```

How to read the output:

1. **Fit target comparison.** Compare the median composite score and
   `Sharpe 15 Yr` for `channel_mid` and `prices`. If the IQRs overlap
   heavily, there's no clear winner; prefer `channel_mid`, the
   existing behavior.
2. **Heat map** (`*_heatmap.png`). Look for a broad plateau of good
   `numdaysinfit` × `offset` values, not a single sharp peak. A lone
   peak is probably overfit.
3. **Top-N table.** Choose a trial from the robust region with strong
   long-term metrics (`Sharpe 15 Yr`, `CAGR 15 Yr`) and acceptable
   recent ones (`Sharpe 3 Yr`, `Sharpe 1 Yr`). Open its PNG to check
   the shape of the equity curve.
4. **Sanity check.** Compare against the JSON-exact baseline, which is
   the last trial row (`param varied` = `-999`, i.e. `paramNumberToVary`). A change is only
   worth making if it clearly beats the baseline.

Quick ad-hoc check without the script:

```bash
uv run python - <<'EOF'
import pandas as pd
df = pd.read_csv("<csv path>")
cols = ["trial", "numdaysinfit", "offset", "linearFitTarget",
        "stockWeightMethod", "Sharpe 15 Yr", "Sharpe 5 Yr",
        "CAGR 15 Yr", "Avg Drawdown 15 Yr", "beatBuyHoldTest"]
print(df.sort_values("Sharpe 15 Yr", ascending=False)[cols].head(20))
print(df.groupby("linearFitTarget")[["Sharpe 15 Yr", "CAGR 15 Yr"]]
        .describe().T)
EOF
```

### 6.4 Apply the chosen parameters

```bash
uv run python scripts/apply_montecarlo_trial.py \
    --trial-json /Users/donaldpg/pyTAAA_data/naz100_extrap/pytaaa_backtest/naz100_extrap_backtest_montecarlo_<Y-M-D>_extrap-sig_<NNN>.json \
    --json /Users/donaldpg/pyTAAA_data/naz100_extrap/pytaaa_naz100_extrap.json \
    --dry-run          # review diff, then rerun without --dry-run
```

Then run the daily pipeline once to confirm everything works:

```bash
uv run pytaaa_main.py \
    --json /Users/donaldpg/pyTAAA_data/naz100_extrap/pytaaa_naz100_extrap.json \
    2>&1 | tee logs/pytaaa_naz100_extrap.wt2-02.log
```

---

## 7. Risks and Notes

- **Overfitting**: about 1,000 trials over roughly 20 parameters can
  find lucky combinations. Trust plateaus in the heat map more than
  single top rows. Also check that the chosen trial does well in the
  15-, 5-, and 3-year windows.
- **Runtime**: the extrap signal itself is fast (about 0.6 s for the
  full Naz100 history). Most of each trial's time goes to weighting and
  plotting. Use `--max-plots` to limit how many PNGs are written.
- **Look-ahead**: the signal uses only data up to `j - offset` for the
  fit and today's price for the comparison. Sampling `offset = 0` is
  valid.
- **Disk**: each trial writes a JSON of about 3 KB and a PNG of about
  160 KB. 500 plots take roughly 80 MB.
- **Credentials**: per-trial JSONs are copies of the base config and
  contain its email and FTP passwords. Don't commit or share the
  `pytaaa_backtest/` folder.

---

## 8. Implementation Status (2026-11-14)

| Task | Result |
|---|---|
| 1 | `linear_extrapolated_trend_2D(..., fit_target=)` with `"channel_mid"` / `"prices"`; shared `_rolling_ols_extrapolate()` helper; `computeSignal2D` reads `linearFitTarget` |
| 2 | `linearFitTarget` in `get_json_params()`, `dailyBacktest.py` key copy, and MC `signal_params`; added to `pytaaa_naz100_extrap.json` as `"channel_mid"` |
| 3 | `naz100_extrap` / `sp500_extrap` scenarios; exploration samples `numdaysinfit` (10/40/150), `offset` (0/5/20), fit target 50/50; `monthsToHold` held at JSON value; JSON+one indices 13–15; `fixed_weight_method` argument. Seeded draws for non-extrap scenarios verified identical to pre-change output |
| 4 | CSV ends with `param varied,numdaysinfit,offset,linearFitTarget`; failed trials (`'error'` in results) are skipped and counted as `failed_trials` |
| 5 | CLI `--fixed-weight-method/--random-weight-method` and `--seed` |
| 6 | `scripts/evaluate_extrap_montecarlo.py` |
| 7 | `scripts/apply_montecarlo_trial.py` |
| 8 | This section and `docs/copilot_sessions/2026-11-14_linear-extrapolate-montecarlo.md` |

Smoke run (`--trials 3 --seed 1 --fixed-weight-method`, about 2.3
minutes for 4 trials): 4 JSON + 4 PNG written, CSV fit columns match
each per-trial JSON, JSON-exact trial reproduced 50 / 7 /
`channel_mid`, no failed trials.

Note: in extrap scenarios the MA/percentile parameters (`MA1`, `MA2`,
`MA2offset`, `sma2factor`, `lowPct`, `hiPct`, `sma_filt_val`) do not
affect the `linear_extrapolate` signal, so JSON+one trials that vary
them reproduce the baseline. Ranking still uses `LongPeriod`,
`stddevThreshold`, `rankThresholdPct` and `riskDownside_*`.


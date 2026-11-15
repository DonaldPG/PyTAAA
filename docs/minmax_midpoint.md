# Medium-midpoint min/max signal

Set these keys in the JSON `Valuation` section to opt in:

```json
{
    "uptrendSignalMethod": "minmaxChannels",
    "minmaxSignalRule": "mediumMidpoint",
    "narrowDays_min": 3,
    "narrowDays_max": 9,
    "mediumDays_min": 7,
    "mediumDays_max": 45,
    "wideDays_min": 60,
    "wideDays_max": 175
}
```

The daily signal is 1 when price is strictly above the average of the
medium channel's lower and upper bounds, and 0 otherwise. This matches
the ARM study's red "Medium midpoint" signal, divided by its plotting
scale of 1.2. Narrow and wide ranges do not affect this particular rule.

Lookbacks use `arange(min, max, (max - min) / 7)`, excluding the maximum.
Fractional window starts are truncated to integer indices as in the study.
No separate increment setting is required.

For this opt-in rule, production analysis and the daily backtest use
loaded prices before despiking for signal generation, matching the study.
Sharpe weighting retains its existing despiked inputs. Data membership
masks still apply; monthly eligibility remains held according to
`monthsToHold`. Thus a daily signal match does not imply daily trading.

Omitting `minmaxSignalRule`, or setting it to `combined`, retains the
existing narrow/medium/wide combined signal. Unknown rules raise an error.

The study PNG may have been generated with different lookbacks; compare
against recomputed 7-45 medium channels, not a stale image.

## Naz100 mmchan configuration and verification

The local configuration is
`/Users/donaldpg/pyTAAA_data/naz100_mmchan/pytaaa_naz100_mmchan.json`.
It was derived from the Naz100 Pine JSON without changing the source.
It shares the configured Nasdaq symbols/HDF data and uses the existing
`naz100_mmchan/data_store` and `naz100_mmchan/webpage` directories.
Existing holdings, ranks, status, and webpage assets were preserved, not
reset. Historical performance files may therefore describe an older
strategy until regenerated; initial holdings are not a fresh cash account.

Verification on 2026-10-16 found no differences between the production
daily ARM signal and the 7-45 study midpoint comparison over 701 quote
dates since 2024-01-01. The study was regenerated with narrow 3-9,
medium 7-45, and wide 60-175. Output directories were writable, required
state/symbol files were present, holdings/status parsed, and CLI help
loaded successfully. The full email/webpage pipeline was not launched,
so network/email/deployment behavior was not certified by this preflight.

From the repository root:

```bash
PYTHONPATH="$(pwd)" uv run pytaaa_main.py \
  --json /Users/donaldpg/pyTAAA_data/naz100_mmchan/pytaaa_naz100_mmchan.json \
  2>&1 | tee logs/pytaaa_naz100_mmchan.wt2-02.log &
```

## Nearby recent-performance search

`studies/run_mmchan_recent_search.py` wraps the production daily backtest
instead of the broader Monte Carlo sampler. It loads quotes once, holds
other settings fixed, and runs an exact baseline followed by seeded
uniform draws: narrow minimum 2-4, narrow maximum 7-12, integer medium
minimum 5-25, integer medium maximum minimum+60 through minimum+120
(inclusive). Narrow parameters are explicitly marked
inactive for this rule. Wide remains at the source JSON's values.
The offset range was expanded on October 19 for a separate 75-realization
batch; the earlier 250-realization batch used offsets +1 through +60.
Edit `BOUNDS` in the study runner to change future sampling ranges.

Every baseline/trial is flushed to a new CSV, including six periods of
Sharpe, annualized gross return ratio ("AvgProfit"), and mean drawdown.
Life acceptance requires Sharpe >=1.63, AvgProfit >=1.45, and mean
drawdown >=-0.064. Passing candidates are ranked by mean improvement
in 6/3/1-month Sharpe versus the exact baseline, not by maximum drawdown.
No candidate is automatically promoted to the live configuration.

The October 16 exact-config pilot took 44.8 seconds and reproduced Life
1.439 / 1.401 / -9.91%, below the supplied hard targets. A 250-trial
search is therefore approximately three hours, subject to system load.
The live holdings/state and source JSON are never written. Temporary
configs/outputs are cleaned up; a private diagnostic log accompanies
the CSV. Run with `PYTHONPATH="$(pwd)" uv run python`, specifying
`--json`, a new `--output` CSV path, `--trials 250`, and `--seed 20261016`.

This is an in-sample search over recent results, not evidence of future
performance. Validate promising candidates out of sample before use.

Each trial also writes a single-panel PNG beside the CSV named
`<csv-stem>_trial_NNN.png`. Only the strategy (black) and precomputed
buy-and-hold benchmark (red) are drawn, rebased to $10,000 at the first
displayed quote in 2013. Parameters and full-history/recent statistics
are retained. There are no component-stock curves, extra Monte Carlo
paths, or lower subplot. Plotting does not rerun any backtests.
The subtitle includes the final rebased traded value formatted as dollars
with commas and no cents. CSV columns retain numeric and formatted versions
of both raw and rebased final traded values.
All plots use a fixed y-axis maximum of $5,000,000. Values exceeding
that display ceiling are clipped visually, but statistics and CSV values
retain their full values.

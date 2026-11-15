#!/usr/bin/env python3
"""Copy tuned parameters from a Monte Carlo trial JSON into a config.

Each Monte Carlo trial writes a complete PyTAAA params JSON
(``<model>_backtest_montecarlo_<date>_<tag>_<NNN>.json``).  This tool
copies only the tunable ``Valuation`` keys from a chosen trial into the
main params JSON.  Paths, credentials, and the ``trial`` marker are
never copied.  A timestamped backup is written before any change.

Usage
-----
::

    uv run python scripts/apply_montecarlo_trial.py \\
        --trial-json <trial>.json --json pytaaa_naz100_extrap.json \\
        --dry-run

See ``docs/LINEAR_EXTRAPOLATE_MONTE_CARLO_PLAN.md`` (Section 6.4).
"""

import datetime
import json
import shutil

import click

TUNABLE_KEYS: tuple = (
    "numberStocksTraded",
    "monthsToHold",
    "LongPeriod",
    "stddevThreshold",
    "MA1",
    "MA2",
    "MA3",
    "MA2offset",
    "sma2factor",
    "rankThresholdPct",
    "riskDownside_min",
    "riskDownside_max",
    "sma_filt_val",
    "lowPct",
    "hiPct",
    "stockWeightMethod",
    "max_weight_factor",
    "min_weight_factor",
    "absolute_max_weight",
    "apply_constraints",
    "numdaysinfit",
    "offset",
    "linearFitTarget",
)


def compute_changes(trial_valuation: dict, valuation: dict) -> dict:
    """Return the tunable keys whose values differ.

    Args:
        trial_valuation: ``Valuation`` section of the trial JSON.
        valuation: ``Valuation`` section of the main config JSON.

    Returns:
        Dict mapping key to ``(old, new)``; ``old`` is None when the
        key is missing from the main config.
    """
    changes = {}
    for key in TUNABLE_KEYS:
        if key not in trial_valuation:
            continue
        new = trial_valuation[key]
        old = valuation.get(key)
        if old != new:
            changes[key] = (old, new)
    return changes


def apply_trial(trial_json: str, json_fn: str, dry_run: bool) -> dict:
    """Copy tunable values from ``trial_json`` into ``json_fn``.

    Args:
        trial_json: Path to a per-trial Monte Carlo JSON.
        json_fn: Path to the main params JSON to update.
        dry_run: When True, report the changes without writing.

    Returns:
        The changes dict from ``compute_changes``.
    """
    with open(trial_json) as fid:
        trial_valuation = json.load(fid).get("Valuation", {})
    with open(json_fn) as fid:
        config = json.load(fid)
    valuation = config.setdefault("Valuation", {})

    changes = compute_changes(trial_valuation, valuation)
    if dry_run or not changes:
        return changes

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    shutil.copy2(json_fn, f"{json_fn}.bak_{stamp}")
    for key, (_, new) in changes.items():
        valuation[key] = new
    with open(json_fn, "w") as fid:
        json.dump(config, fid, indent=4)
        fid.write("\n")
    return changes


@click.command()
@click.option("--trial-json", "trial_json", required=True,
              type=click.Path(exists=True, dir_okay=False),
              help="Per-trial JSON written by the Monte Carlo run.")
@click.option("--json", "json_fn", required=True,
              type=click.Path(exists=True, dir_okay=False),
              help="Main PyTAAA params JSON to update.")
@click.option("--dry-run", is_flag=True, default=False,
              help="Show the changes without writing anything.")
def main(trial_json: str, json_fn: str, dry_run: bool) -> None:
    """Apply a Monte Carlo trial's tuned parameters to a params JSON."""
    changes = apply_trial(trial_json, json_fn, dry_run)
    if not changes:
        print("No tunable parameter differs; nothing to do.")
        return
    print(f"{'key':<22} {'current':>22}   {'trial':>22}")
    for key, (old, new) in changes.items():
        print(f"{key:<22} {str(old):>22} -> {str(new):>22}")
    if dry_run:
        print("\nDry run: no files written.")
    else:
        print(f"\nUpdated {json_fn} (backup written alongside).")


if __name__ == "__main__":
    main()

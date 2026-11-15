"""Search nearby midpoint lookbacks using the production daily backtest.

Live configuration and state are never written. CSV rows are flushed after
each trial. Narrow lookbacks are recorded but inactive for mediumMidpoint.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import tempfile
import time
from copy import deepcopy
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gmean

from functions.config_cache import config_cache
from functions.GetParams import get_json_params
from functions.data_loaders import load_quotes_for_analysis
from functions.PortfolioPerformanceCalcs import _write_daily_backtest


PERIODS = {"Life": None, "3Yr": 756, "1Yr": 252,
           "6Mo": 126, "3Mo": 63, "1Mo": 21}
BOUNDS = {
    "narrowDays_min": (2.0, 4.0),
    "narrowDays_max": (7.0, 12.0),
    "mediumDays_min": (5, 25),
    "mediumDays_max": (60, 120),  # Offsets from the sampled minimum.
}


def sample_lookbacks(rng: np.random.Generator) -> dict:
    """Sample inclusive integer medium bounds and inactive narrow bounds."""
    min_low, min_high = BOUNDS["mediumDays_min"]
    offset_low, offset_high = BOUNDS["mediumDays_max"]
    minimum = int(rng.integers(min_low, min_high + 1))
    return {
        "narrowDays_min": round(
            float(rng.uniform(*BOUNDS["narrowDays_min"])), 3
        ),
        "narrowDays_max": round(
            float(rng.uniform(*BOUNDS["narrowDays_max"])), 3
        ),
        "mediumDays_min": minimum,
        "mediumDays_max": minimum + int(
            rng.integers(offset_low, offset_high + 1)
        ),
    }


def final_values(history: np.ndarray) -> dict:
    """Return raw and plot-rebased final strategy values without cents."""
    values = history[:, 2].astype(float)
    visible = history[:, 0].astype("datetime64[D]") >= np.datetime64(
        "2013-01-01"
    )
    if not visible.any():
        raise ValueError("No backtest history on or after 2013-01-01.")
    plotted = 10000 * values[-1] / values[visible][0]
    return {
        "final_traded_value": float(values[-1]),
        "final_traded_value_formatted": f"${values[-1]:,.0f}",
        "plot_final_traded_value": float(plotted),
        "plot_final_traded_value_formatted": f"${plotted:,.0f}",
    }


def performance(values: np.ndarray) -> dict[str, float]:
    """Match the displayed Life/recent AvgProfit and drawdown formulas."""
    if len(values) < 757 or not np.all(np.isfinite(values)):
        raise ValueError("Need at least 757 finite portfolio values.")
    if np.any(values <= 0):
        raise ValueError("Portfolio values must be strictly positive.")
    gains = values[1:] / values[:-1]
    drawdown = values / np.maximum.accumulate(values) - 1
    metrics = {}
    for label, window in PERIODS.items():
        n = len(gains) if window is None else window
        returns = gains[-n:]
        volatility = np.std(returns) * np.sqrt(252)
        if volatility == 0:
            raise ValueError(f"Zero return volatility for {label}.")
        metrics[f"{label}_Sharpe"] = (
            gmean(returns) ** 252 - 1
        ) / volatility
        metrics[f"{label}_AvgProfit"] = (
            values[-1] / values[-n]
        ) ** (252 / n)
        metrics[f"{label}_AvgDD"] = float(np.mean(drawdown[-n:]))
    return metrics


def plot_trial(
    history: np.ndarray,
    valuation: dict,
    metrics: dict,
    trial: int,
    output: Path,
) -> None:
    """Plot only this strategy and the precomputed benchmark, since 2013."""
    dates = history[:, 0].astype("datetime64[D]")
    visible = dates >= np.datetime64("2013-01-01")
    if not visible.any():
        raise ValueError("No backtest history on or after 2013-01-01.")
    fig, ax = plt.subplots(figsize=(14, 7))
    try:
        strategy = history[visible, 2].astype(float)
        benchmark = history[visible, 1].astype(float)
        ax.semilogy(
            dates[visible], 10000 * strategy / strategy[0],
            color="black", linewidth=2.5, label="Strategy",
        )
        ax.semilogy(
            dates[visible], 10000 * benchmark / benchmark[0],
            color="red", linewidth=2.0, label="Nasdaq basket buy and hold",
        )
        ranges = ", ".join(
            f"{group}={valuation[f'{group}Days_min']:g}"
            f"-{valuation[f'{group}Days_max']:g}"
            for group in ("narrow", "medium", "wide")
        )
        ax.set_title(
            f"mmchan trial {trial:03d}: minmaxChannels / mediumMidpoint\n"
            f"{ranges} (narrow/wide inactive); "
            f"N={valuation['numberStocksTraded']}, "
            f"hold={valuation['monthsToHold']}mo, "
            f"LongPeriod={valuation['LongPeriod']}, "
            f"stddev={valuation['stddevThreshold']:.4g}\n"
            f"weight={valuation['stockWeightMethod']}; "
            f"Final traded={final_values(history)['plot_final_traded_value_formatted']}; "
            f"quote cutoff={dates[-1]}; "
            f"Life stats use full history from {dates[0]}",
            fontsize=9,
        )
        table = ["Period  Sharpe  AvgProfit   Avg DD"]
        for label in PERIODS:
            table.append(
                f"{label:<6} {metrics[f'{label}_Sharpe']:6.2f} "
                f"{metrics[f'{label}_AvgProfit']:9.2f} "
                f"{metrics[f'{label}_AvgDD']:8.1%}"
            )
        ax.text(
            0.015, 0.97, "\n".join(table), transform=ax.transAxes,
            va="top", family="monospace", fontsize=9,
            bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "none"},
        )
        ax.set_xlabel("Date")
        ax.set_ylabel("Portfolio value (rebased to $10,000 in 2013)")
        ax.set_ylim(top=5_000_000)
        ax.grid(True, alpha=0.4)
        ax.legend(loc="lower right")
        fig.tight_layout()
        fig.savefig(output, dpi=150)
    finally:
        plt.close(fig)


def search(config_path: Path, output: Path, trials: int, seed: int) -> None:
    """Run one exact baseline followed by seeded neighboring trials."""
    source = json.loads(config_path.read_text())
    valuation = source["Valuation"]
    if (valuation["uptrendSignalMethod"] != "minmaxChannels"
            or valuation.get("minmaxSignalRule") != "mediumMidpoint"):
        raise ValueError("Search requires minmaxChannels/mediumMidpoint.")
    output.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    fields = [
        "trial", "seed", "quote_start", "quote_end", "seconds",
        "uptrendSignalMethod", "minmaxSignalRule", "narrow_active",
        *BOUNDS, "wideDays_min", "wideDays_max",
        "life_pass", "recent_sharpe_improvement",
        "final_traded_value", "final_traded_value_formatted",
        "plot_final_traded_value", "plot_final_traded_value_formatted",
        *[f"{label}_{metric}" for label in PERIODS
          for metric in ("Sharpe", "AvgProfit", "AvgDD")],
    ]
    log_path = output.with_suffix(".log")
    baseline = None
    with output.open("x", newline="") as csv_handle:
        writer = csv.DictWriter(csv_handle, fieldnames=fields)
        writer.writeheader()
        csv_handle.flush()
        with tempfile.TemporaryDirectory(prefix="mmchan-search-") as work:
            work_path = Path(work)
            trial_config = work_path / "trial.json"
            # Logs may include flattened config values; keep them private.
            log_path.touch(mode=0o600, exist_ok=False)
            with log_path.open("w") as log_handle:
                with contextlib.redirect_stdout(log_handle):
                    original_params = get_json_params(str(config_path))
                    prices, symbols, dates, active = load_quotes_for_analysis(
                        original_params["symbols_file"], str(config_path),
                        include_active_mask=True,
                    )
                for trial in range(trials + 1):
                    candidate = deepcopy(source)
                    v = candidate["Valuation"]
                    if trial:
                        v.update(sample_lookbacks(rng))
                    v["performance_store"] = work
                    v["webpage"] = work
                    trial_config.write_text(json.dumps(candidate))
                    config_cache.invalidate(str(trial_config))
                    history_path = (
                        work_path / "pyTAAAweb_backtestPortfolioValue.params"
                    )
                    # A failed writer must not reuse the preceding trial.
                    history_path.unlink(missing_ok=True)
                    started = time.monotonic()
                    with contextlib.redirect_stdout(log_handle):
                        params = get_json_params(str(trial_config))
                        _write_daily_backtest(
                            str(trial_config), np.array(dates), symbols,
                            prices, params, active_mask=active,
                        )
                    history = np.loadtxt(history_path, dtype=str)
                    if history[-1, 0] != str(dates[-1]):
                        raise ValueError("Backtest output quote cutoff mismatch.")
                    metrics = performance(history[:, 2].astype(float))
                    plot_trial(
                        history, v, metrics, trial,
                        output.with_name(
                            f"{output.stem}_trial_{trial:03d}.png"
                        ),
                    )
                    if baseline is None:
                        baseline = metrics.copy()
                    score = float(np.mean([
                        metrics[f"{period}_Sharpe"]
                        - baseline[f"{period}_Sharpe"]
                        for period in ("6Mo", "3Mo", "1Mo")
                    ]))
                    passed = (
                        metrics["Life_Sharpe"] >= 1.63
                        and metrics["Life_AvgProfit"] >= 1.45
                        and metrics["Life_AvgDD"] >= -0.064
                    )
                    row = {
                        "trial": trial, "seed": seed,
                        "quote_start": dates[0], "quote_end": dates[-1],
                        "seconds": round(time.monotonic() - started, 3),
                        "uptrendSignalMethod": "minmaxChannels",
                        "minmaxSignalRule": "mediumMidpoint",
                        "narrow_active": False,
                        **{key: v[key] for key in BOUNDS},
                        "wideDays_min": v["wideDays_min"],
                        "wideDays_max": v["wideDays_max"],
                        "life_pass": passed,
                        "recent_sharpe_improvement": score,
                        **final_values(history),
                        **metrics,
                    }
                    writer.writerow(row)
                    csv_handle.flush()
                    log_handle.flush()
                    print(
                        f"Trial {trial}/{trials}: {row['seconds']:.1f}s "
                        f"Life={metrics['Life_Sharpe']:.3f}/"
                        f"{metrics['Life_AvgProfit']:.3f}/"
                        f"{metrics['Life_AvgDD']:.2%} "
                        f"pass={passed} recent improvement={score:.3f}",
                        flush=True,
                    )
    print(f"CSV: {output}", flush=True)


def main() -> None:
    """Parse search settings without changing live model configuration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trials", type=int, default=250)
    parser.add_argument("--seed", type=int, default=20261016)
    args = parser.parse_args()
    if args.trials < 0:
        parser.error("--trials must be nonnegative")
    search(args.json, args.output, args.trials, args.seed)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Compare ARM percentile and min/max channels from the live HDF data.

This study script reads the JSON configuration used by the active PyTAAA run,
loads the ARM price history from the Naz100 HDF store, computes upper and lower
channels and trend signals using the configured parameters, and saves a PNG.
All three min/max channel groups are displayed and used for the trend signal.
Standalone narrow/medium signals compare price with each channel midpoint.
Min/max lookbacks use study-only overrides; percentile settings and quote
paths continue to come from the JSON, which is not modified.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


MINMAX_LOOKBACKS = {
    "narrow": (3.0, 9.0),
    "medium": (7.0, 45.0),
    "wide": (60.0, 175.0),
}


def load_json_params(json_path: str) -> dict:
    with open(json_path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def resolve_hdf_path(symbols_file: str) -> str:
    directory = os.path.dirname(symbols_file)
    stem = os.path.splitext(os.path.basename(symbols_file))[0]
    return os.path.join(directory, f"{stem}_.hdf5")


def find_hdf_key(store: pd.HDFStore, symbols_file: str) -> str:
    stem = os.path.splitext(os.path.basename(symbols_file))[0]
    candidates = [key.strip("/") for key in store.keys()]
    for candidate in [stem, stem.replace("_symbols", "_Symbols")]:
        lowered = candidate.lower()
        for plain in candidates:
            if plain.lower() == lowered:
                return "/" + plain
    if candidates:
        return "/" + candidates[0]
    raise KeyError(f"No HDF keys found in {store}")


def percentile_channel(
    values: np.ndarray,
    minperiod: int,
    maxperiod: int,
    incperiod: int,
    low_pct: float,
    hi_pct: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute percentile channels for a one-dimensional price series.

    This study copy intentionally mirrors PyTAAA's ``percentileChannel``
    implementation so it can be changed independently.
    """
    values = np.asarray(values, dtype=float)
    periods = np.arange(minperiod, maxperiod, incperiod)
    if periods.size == 0:
        raise ValueError(
            "minperiod, maxperiod, and incperiod do not produce periods."
        )

    lower = np.zeros(len(values), dtype=float)
    upper = np.zeros(len(values), dtype=float)
    for date_index in range(len(values)):
        divisor = 0
        for period in periods:
            start_index = max(1, date_index - period)
            window = values[start_index : date_index + 1]
            if len(values[start_index:date_index]) < 1:
                lower[date_index] += values[date_index]
                upper[date_index] += values[date_index]
            else:
                lower[date_index] += np.percentile(window, low_pct)
                upper[date_index] += np.percentile(window, hi_pct)
            divisor += 1
        lower[date_index] /= divisor
        upper[date_index] /= divisor

    return lower, upper


def minmax_channel(
    values: np.ndarray,
    minperiod: float,
    maxperiod: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Average rolling extremes over a configured min/max channel range.

    Use the production seven-step spacing. Convert fractional lookbacks
    to integer slice boundaries because NumPy slices require integers.
    """
    values = np.asarray(values, dtype=float)
    if maxperiod <= minperiod or minperiod <= 0:
        raise ValueError("Require 0 < minperiod < maxperiod.")
    incperiod = (maxperiod - minperiod) / 7.0
    periods = np.arange(minperiod, maxperiod, incperiod)
    lower = np.zeros(values.shape, dtype=float)
    upper = np.zeros(values.shape, dtype=float)
    for date_index in range(len(values)):
        divisor = 0
        for period in periods:
            start_index = int(max(1, date_index - period))
            window = values[start_index : date_index + 1]
            if len(values[start_index:date_index]) < 1:
                lower[date_index] += values[date_index]
                upper[date_index] += values[date_index]
            else:
                lower[date_index] += np.min(window)
                upper[date_index] += np.max(window)
            divisor += 1
        lower[date_index] /= divisor
        upper[date_index] /= divisor
    return lower, upper


def minmax_trend_signal(
    prices: np.ndarray,
    narrow: tuple[np.ndarray, np.ndarray],
    medium: tuple[np.ndarray, np.ndarray],
    wide: tuple[np.ndarray, np.ndarray],
) -> np.ndarray:
    """Return 0/1 signals from combined medium/wide channel positions."""
    narrow_mid = (narrow[0] + narrow[1]) / 2.0
    scores = []
    for lower, upper in (medium, wide):
        width = upper - lower
        score = np.full(len(prices), np.nan)
        np.divide(narrow_mid - lower, width, out=score, where=width != 0)
        scores.append((score - 0.5) * 2.0)
    signal = (scores[0] + scores[1] > 0).astype(float)
    gainloss = np.ones(len(prices), dtype=float)
    gainloss[1:] = prices[1:] / prices[:-1]
    first_change = np.argmax(
        np.clip(np.abs(gainloss - 1), 0, 1e-8)
    ) - 1
    signal[:first_change] = 0.0
    return signal


def percentile_trend_signal(
    prices: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> np.ndarray:
    """Return daily 1/0 signals using production channel-crossing rules.

    Between crossings, retain the previous signal. Compute on the full
    history so the plotted interval starts with the correct prior state.
    """
    signal = np.zeros(len(prices), dtype=float)
    for i in range(1, len(prices)):
        crosses_lower_up = (
            prices[i] > lower[i] and prices[i - 1] <= lower[i - 1]
        )
        crosses_upper_down = (
            prices[i] < upper[i] and prices[i - 1] >= upper[i - 1]
        )
        if crosses_lower_up or prices[i] > upper[i]:
            signal[i] = 1.0
        elif crosses_upper_down or prices[i] < lower[i]:
            signal[i] = 0.0
        else:
            signal[i] = signal[i - 1]

    gainloss = np.ones(len(prices), dtype=float)
    gainloss[1:] = prices[1:] / prices[:-1]
    first_change = np.argmax(
        np.clip(np.abs(gainloss - 1), 0, 1e-8)
    ) - 1
    signal[:first_change] = 0.0
    return signal


def ensure_symbol_found(df: pd.DataFrame, ticker: str) -> str:
    for column in df.columns:
        if str(column).upper() == ticker.upper():
            return str(column)
    sample_columns = list(df.columns[:10])
    raise KeyError(
        f"Ticker {ticker!r} not found in the HDF table columns: "
        f"{sample_columns}"
    )


def plot_arm_percentile_channels(json_path: str, ticker: str = "ARM") -> Path:
    params = load_json_params(json_path)
    valuation = params.get("Valuation", params)
    if valuation["uptrendSignalMethod"] != "percentileChannels":
        raise ValueError(
            "This study requires uptrendSignalMethod=percentileChannels."
        )

    symbols_file = valuation.get("symbols_file")
    if not symbols_file:
        raise ValueError(
            "JSON file does not define a symbols_file under Valuation."
        )

    minperiod = int(valuation["minperiod"])
    maxperiod = int(valuation["maxperiod"])
    incperiod = int(valuation["incperiod"])
    low_pct = float(valuation["lowPct"])
    hi_pct = float(valuation["hiPct"])

    hdf_path = resolve_hdf_path(symbols_file)
    if not os.path.exists(hdf_path):
        raise FileNotFoundError(f"HDF data file not found: {hdf_path}")

    with pd.HDFStore(hdf_path, mode="r") as store:
        key = find_hdf_key(store, symbols_file)
        df = pd.read_hdf(store, key=key)

    if df.empty:
        raise ValueError(f"No rows found in HDF table {key!r}.")

    df = df.copy()
    df.index = pd.to_datetime(df.index)

    symbol_column = ensure_symbol_found(df, ticker)
    full_series = df[symbol_column].astype(float)
    if full_series.empty:
        raise ValueError(f"No price history found for ticker {ticker!r}.")
    if full_series.isna().any():
        raise ValueError(
            f"Price history for ticker {ticker!r} contains missing values."
        )

    start_date = pd.Timestamp("2024-01-01")
    end_date = full_series.index.max()

    lower_1d, upper_1d = percentile_channel(
        full_series.to_numpy(),
        minperiod=minperiod,
        maxperiod=maxperiod,
        incperiod=incperiod,
        low_pct=low_pct,
        hi_pct=hi_pct,
    )
    prices = full_series.to_numpy()
    minmax_groups = [
        minmax_channel(prices, *MINMAX_LOOKBACKS[group])
        for group in ("narrow", "medium", "wide")
    ]
    minmax_signal = minmax_trend_signal(prices, *minmax_groups)
    trend_signal = percentile_trend_signal(
        prices, lower_1d, upper_1d
    )

    plot_mask = (full_series.index >= start_date) & (
        full_series.index <= end_date
    )
    plot_dates = full_series.index[plot_mask]
    plot_prices = full_series.to_numpy()[plot_mask]
    plot_lower_1d = lower_1d[plot_mask]
    plot_upper_1d = upper_1d[plot_mask]

    figure_dir = Path(__file__).resolve().parent
    output_path = figure_dir / "arm_percentile_channels.png"

    fig, (ax, trend_ax) = plt.subplots(
        2,
        1,
        figsize=(14, 10),
        sharex=True,
        gridspec_kw={"height_ratios": [5, 1]},
    )
    ax.plot(
        plot_dates,
        plot_prices,
        color="black",
        linewidth=2.0,
        label=f"{ticker} price",
    )
    ax.plot(
        plot_dates,
        plot_upper_1d,
        color="red",
        linewidth=1.0,
        alpha=0.9,
        label="1D upper channel",
    )
    ax.plot(
        plot_dates,
        plot_lower_1d,
        color="red",
        linewidth=1.0,
        alpha=0.9,
        label="1D lower channel",
    )
    for group, (lower, upper), color in zip(
        ("Narrow", "Medium", "Wide"),
        minmax_groups,
        ("blue", "darkorange", "green"),
    ):
        ax.plot(
            plot_dates,
            upper[plot_mask],
            color=color,
            linewidth=0.8,
            alpha=0.9,
            label=f"{group} min/max upper",
        )
        ax.plot(
            plot_dates,
            lower[plot_mask],
            color=color,
            linewidth=0.8,
            alpha=0.9,
            label=f"{group} min/max lower",
        )

    ax.set_title(
        f"{ticker} price, percentile and min/max channels\n"
        f"{start_date.date()} to {end_date.date()} | "
        f"minperiod={minperiod}, maxperiod={maxperiod}, "
        f"incperiod={incperiod}, lowPct={low_pct:.4f}, "
        f"hiPct={hi_pct:.4f}\n"
        + "Min/max lookbacks: "
        + ", ".join(
            f"{group}={bounds[0]:g}-{bounds[1]:g}"
            for group, bounds in MINMAX_LOOKBACKS.items()
        )
    )
    ax.set_ylabel("Price")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    trend_ax.step(
        plot_dates,
        trend_signal[plot_mask],
        where="post",
        color="black",
        linewidth=1.0,
        label="Percentile: up=1, down=0",
    )
    trend_ax.step(
        plot_dates,
        1.1 * minmax_signal[plot_mask],
        where="post",
        color="green",
        linewidth=1.0,
        label="Min/max: up=1.1, down=0",
    )
    for group, (lower, upper), up_value, color in zip(
        ("Narrow", "Medium"),
        minmax_groups[:2],
        (1.3, 1.2),
        ("blue", "red"),
    ):
        midpoint_signal = (prices > (lower + upper) / 2.0).astype(float)
        trend_ax.step(
            plot_dates,
            up_value * midpoint_signal[plot_mask],
            where="post",
            color=color,
            linewidth=1.0,
            label=f"{group} midpoint: up={up_value}, down=0",
        )
    trend_ax.set_ylim(-0.1, 1.4)
    trend_ax.set_yticks([0, 1, 1.1, 1.2, 1.3])
    trend_ax.legend(loc="upper left", fontsize=8, ncol=2)
    trend_ax.set_ylabel("Trend")
    trend_ax.set_xlabel("Date")
    trend_ax.grid(True, alpha=0.25)
    current_trend = "up" if trend_signal[-1] == 1.0 else "down"
    print(
        f"{ticker} trend on {end_date.date()}: "
        f"{current_trend} ({int(trend_signal[-1])})"
    )
    current_minmax = "up" if minmax_signal[-1] == 1.0 else "down"
    print(
        f"{ticker} min/max trend on {end_date.date()}: {current_minmax}"
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)

    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--json",
        default=(
            "/Users/donaldpg/pyTAAA_data/naz100_pine/"
            "pytaaa_naz100_pine.json"
        ),
        help=(
            "Path to the PyTAAA JSON file. Defaults to the supplied "
            "Naz100 Pine config."
        ),
    )
    parser.add_argument(
        "--ticker",
        default="ARM",
        help="Ticker symbol to inspect in the HDF quote file.",
    )
    args = parser.parse_args()

    output_path = plot_arm_percentile_channels(args.json, args.ticker)
    print(f"Saved ARM percentile-channel plot to: {output_path}")


if __name__ == "__main__":
    main()

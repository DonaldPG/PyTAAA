#!/usr/bin/env python3

"""Rank Nasdaq 100 stocks with Jevinik's 30-day probability model.

Use the same /api/analyze endpoint as the website. AI Gateway authentication
errors require the service operator to fix the server's AI_GATEWAY_API_KEY;
changing the client URL cannot resolve them.
"""

from __future__ import annotations

import argparse
import math
import time
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Sequence

import pandas as pd
import requests
import yfinance as yf


API_URL = "https://jevinik.up.railway.app/api/analyze"
DEFAULT_SYMBOLS_FILE = Path(
    "/Users/donaldpg/pyTAAA_data/Naz100/symbols/Naz100_symbols.txt"
)
DEFAULT_OUTPUT_DIR = Path(
    "/Users/donaldpg/pyTAAA_data/naz100_jevnik/data_store"
)
DEFAULT_CAPITAL = 100_000.0
DEFAULT_TOP_N = 7


def load_symbols(symbols_file: Path) -> list[str]:
    """Read unique, non-empty tickers while preserving file order."""
    symbols = [
        line.strip().upper()
        for line in symbols_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return list(dict.fromkeys(symbols))


def fetch_probability(
    session: requests.Session,
    ticker: str,
    timeout: float = 120.0,
) -> float:
    """Fetch and validate a ticker's Jevinik 30-day up probability."""
    response = session.post(
        API_URL,
        json={"ticker": ticker},
        timeout=timeout,
    )
    try:
        response.raise_for_status()
    except requests.HTTPError as exc:
        try:
            error_result = response.json()
        except requests.exceptions.JSONDecodeError:
            raise exc
        error = (
            error_result.get("error")
            if isinstance(error_result, dict)
            else None
        )
        if isinstance(error, str) and error.strip():
            raise requests.HTTPError(
                f"{exc}: {error.strip()}",
                request=exc.request,
                response=exc.response,
            ) from exc
        raise
    result = response.json()
    classification = result.get("classification")
    probability = result.get("probabilityUp")
    if probability is None and isinstance(classification, dict):
        probability = classification.get("probabilityUp")
    if probability is None:
        raise ValueError("API response is missing probabilityUp")
    if isinstance(probability, bool):
        raise ValueError("probabilityUp must be a numeric probability")
    probability = float(probability)
    if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
        raise ValueError(f"Invalid probabilityUp value: {probability}")
    return probability


def get_latest_close(ticker: str) -> float:
    """Return the latest available unadjusted daily closing price."""
    history = yf.Ticker(ticker).history(
        period="5d",
        interval="1d",
        auto_adjust=False,
    )
    if history.empty or "Close" not in history:
        raise ValueError(f"No recent closing price available for {ticker}")
    close = history["Close"].dropna()
    if close.empty or float(close.iloc[-1]) <= 0:
        raise ValueError(f"Invalid recent closing price for {ticker}")
    return float(close.iloc[-1])


def rank_probabilities(table: pd.DataFrame, limit: int) -> pd.DataFrame:
    """Sort probability results from highest to lowest."""
    return (
        table.sort_values(
            ["probability", "ticker"],
            ascending=[False, True],
            kind="stable",
        )
        .head(limit)
        .reset_index(drop=True)
    )


def format_holdings_entry(
    tickers: Sequence[str],
    prices: dict[str, float],
    capital: float,
    trade_date: date,
) -> str:
    """Format whole-share purchases and unspent dollars as CASH."""
    if not tickers:
        raise ValueError("At least one ticker is required")
    capital_decimal = Decimal(str(capital))
    if capital_decimal <= 0:
        raise ValueError("Starting capital must be positive")

    target_per_stock = capital_decimal / Decimal(len(tickers))
    share_counts: list[int] = []
    invested = Decimal("0")
    for ticker in tickers:
        price = Decimal(str(prices[ticker]))
        if price <= 0:
            raise ValueError(f"Invalid price for {ticker}: {price}")
        shares = int(target_per_stock // price)
        if shares < 1:
            raise ValueError(
                f"Budget per stock is insufficient to buy one share of {ticker}"
            )
        share_counts.append(shares)
        invested += Decimal(shares) * price

    cash = capital_decimal - invested
    columns = [*tickers, "CASH"]
    width = max(5, max(len(ticker) for ticker in columns)) + 1
    stock_line = "stocks:   " + "".join(
        f"{ticker:<{width}}" for ticker in columns
    ).rstrip()
    shares_line = "shares:   " + "".join(
        f"{shares:<{width}}" for shares in [*share_counts, f"{cash:.2f}"]
    ).rstrip()
    price_values = [f"{prices[ticker]:.2f}" for ticker in tickers]
    price_line = "buyprice: " + " ".join([*price_values, f"{1.0:.1f}"])

    return "\n".join(
        [
            f"TradeDate: {trade_date.year}-{trade_date.month}-{trade_date.day}",
            stock_line,
            shares_line,
            price_line,
        ]
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Rank Nasdaq 100 tickers by Jevinik's probability of being "
            "higher in 30 days and print a holdings entry."
        )
    )
    parser.add_argument(
        "--symbols-file",
        type=Path,
        default=DEFAULT_SYMBOLS_FILE,
        help="File containing one ticker per line.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for the dated probability CSV.",
    )
    parser.add_argument(
        "--capital",
        type=float,
        default=DEFAULT_CAPITAL,
        help="Starting portfolio value in dollars (default: 100000).",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=DEFAULT_TOP_N,
        help="Number of top-ranked stocks to purchase (default: 7).",
    )
    parser.add_argument(
        "--request-delay",
        type=float,
        default=0.5,
        help="Seconds to wait between Jevinik requests (default: 0.5).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.capital <= 0 or args.top_n < 1 or args.request_delay < 0:
        print("Error: capital and top-n must be positive; delay cannot be negative.")
        return 2

    try:
        symbols = load_symbols(args.symbols_file)
        if len(symbols) < args.top_n:
            raise ValueError(
                f"Found {len(symbols)} tickers; need at least {args.top_n}."
            )
    except (OSError, ValueError) as exc:
        print(f"Error loading ticker symbols: {exc}")
        return 1

    run_time = datetime.now()
    run_date = run_time.date()
    results: list[dict[str, object]] = []
    failures: list[tuple[str, str]] = []
    with requests.Session() as session:
        for index, ticker in enumerate(symbols, start=1):
            try:
                probability = fetch_probability(session, ticker)
                results.append(
                    {
                        "date": run_date.isoformat(),
                        "ticker": ticker,
                        "probability": probability,
                    }
                )
                print(f"[{index}/{len(symbols)}] {ticker}: {probability:.1%}")
            except (requests.RequestException, KeyError, TypeError, ValueError) as exc:
                failures.append((ticker, str(exc)))
                print(f"[{index}/{len(symbols)}] {ticker}: FAILED ({exc})")
            if index < len(symbols) and args.request_delay:
                time.sleep(args.request_delay)

    table = pd.DataFrame(results, columns=["date", "ticker", "probability"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / (
        f"jevnik_probabilities_{run_time:%Y-%m-%d_%H%M%S}.csv"
    )
    table.to_csv(csv_path, index=False)
    print(f"\nProbability results saved to: {csv_path}")

    if failures:
        print(
            f"\nNo holdings entry generated: {len(failures)} of "
            f"{len(symbols)} ticker requests failed."
        )
        return 1

    ranked = rank_probabilities(table, args.top_n)
    print("\nProbability ranking:")
    display_table = ranked.copy()
    display_table["probability"] = display_table["probability"].map(
        lambda value: f"{value:.1%}"
    )
    print(display_table.to_string(index=False))

    selected_tickers = ranked["ticker"].tolist()
    try:
        prices = {
            ticker: get_latest_close(ticker) for ticker in selected_tickers
        }
        holdings_entry = format_holdings_entry(
            selected_tickers,
            prices,
            args.capital,
            run_date,
        )
    except (KeyError, ValueError, TypeError) as exc:
        print(f"\nNo holdings entry generated: {exc}")
        return 1

    print("\nHoldings entry to add to PyTAAA_holdings.params:\n")
    print(holdings_entry)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
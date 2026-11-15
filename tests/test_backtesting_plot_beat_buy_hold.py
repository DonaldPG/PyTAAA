"""Tests that backtest plots show the CSV beat-BuyHold metrics."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from functions.backtesting.monte_carlo_runner import (
    _compute_bh_stats,
    _compute_metrics,
    compute_beat_buy_hold,
)
from functions.backtesting.plot_generation import beat_buy_hold_text


@pytest.fixture
def synthetic_values():
    """Return (portfolio_value, stock_values) spanning 16 years."""
    rng = np.random.default_rng(0)
    n_days = 252 * 16
    returns = 1.0 + rng.normal(0.0003, 0.012, size=(5, n_days))
    stock_values = 10000.0 * np.cumprod(returns, axis=1)
    portfolio_returns = 1.0 + rng.normal(0.0007, 0.010, size=n_days)
    portfolio_value = 10000.0 * np.cumprod(portfolio_returns)
    return portfolio_value, stock_values


def test_compute_beat_buy_hold_matches_csv_metrics(synthetic_values):
    portfolio_value, stock_values = synthetic_values
    bh_stats = _compute_bh_stats(stock_values)
    metrics = _compute_metrics(portfolio_value, stock_values, *bh_stats)

    beat, beat2 = compute_beat_buy_hold(portfolio_value, stock_values)

    assert beat == pytest.approx(metrics["beatBuyHoldTest"])
    assert beat2 == pytest.approx(metrics["beatBuyHoldTest2"])
    assert beat2 > 0.0


def test_beat_buy_hold_text_flags_positive_sharpe_test():
    assert beat_buy_hold_text(1.48, 0.8519) == (
        "85.19%  (1.480)  beats BuyHold..."
    )
    assert beat_buy_hold_text(-0.2, 0.5) == "50.00%  (-0.200)"

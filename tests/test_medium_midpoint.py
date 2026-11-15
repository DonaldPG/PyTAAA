"""Regression coverage for the opt-in study-compatible midpoint signal."""

import numpy as np
import pytest

from functions.ta.signal_generation import computeSignal2D
from studies.plot_arm_percentile_channels import minmax_channel


def params() -> dict:
    """Return signal settings matching the medium-midpoint study."""
    return {
        "MA1": 201, "MA2": 24, "MA2offset": 6, "MA2factor": 1.7,
        "uptrendSignalMethod": "minmaxChannels",
        "minmaxSignalRule": "mediumMidpoint",
        "narrowDays": [3.0, 9.0], "mediumDays": [7.0, 45.0],
        "wideDays": [60.0, 175.0], "lowPct": 28.7, "hiPct": 82.6,
    }


def test_midpoint_matches_study() -> None:
    """Fractional period spacing must reproduce the study at every date."""
    t = np.arange(250)
    prices = np.vstack([
        100 + t * 0.1 + 8 * np.sin(t / 4),
        np.full(250, 100.0),
    ])
    gainloss = np.ones_like(prices)
    gainloss[:, 1:] = prices[:, 1:] / prices[:, :-1]
    actual = computeSignal2D(prices, gainloss, params())
    expected = []
    for row in prices:
        lower, upper = minmax_channel(row, 7.0, 45.0)
        expected.append((row > (lower + upper) / 2).astype(float))
    np.testing.assert_array_equal(actual, expected)
    assert set(np.unique(actual)) == {0.0, 1.0}
    assert not actual[1].any()


def test_unknown_rule_rejected() -> None:
    """A mistyped rule must not silently select a different strategy."""
    settings = params()
    settings["minmaxSignalRule"] = "typo"
    with pytest.raises(ValueError, match="Unknown minmaxSignalRule"):
        computeSignal2D(np.ones((1, 10)), np.ones((1, 10)), settings)


def test_combined_remains_default() -> None:
    """Existing combined configurations retain their selection rule."""
    settings = params()
    del settings["minmaxSignalRule"]
    prices = np.array([100 + np.arange(200) * 0.1])
    gainloss = np.ones_like(prices)
    with np.errstate(divide="ignore", invalid="ignore"):
        default = computeSignal2D(prices, gainloss, settings)
        settings["minmaxSignalRule"] = "combined"
        explicit = computeSignal2D(prices, gainloss, settings)
    np.testing.assert_array_equal(default, explicit)


def test_portfolio_uses_raw_prices_for_midpoint(monkeypatch) -> None:
    """Despiking must not change the study-compatible daily signal."""
    import datetime
    import functions.output_generators as output
    import functions.TAfunctions as ta

    t = np.arange(100)
    prices = np.array([100 + 8 * np.sin(t / 4)])
    dates = np.array([
        datetime.date(2024, 1, 1) + datetime.timedelta(days=int(i))
        for i in t
    ])
    settings = params()
    settings.update(
        monthsToHold=1, numberStocksTraded=1, LongPeriod=20,
        stddevThreshold=5, rankThresholdPct=0.2,
        riskDownside_min=0.1, riskDownside_max=10,
        stockList="Naz100", stockWeightMethod="abs_sharpe_weight",
        enable_rolling_filter=False,
    )
    monkeypatch.setattr(
        output, "despike_2D", lambda x, *a, **kw: np.ones_like(x) * 100
    )
    monkeypatch.setattr(
        ta, "sharpeWeightedRank_2D",
        lambda *a, **kw: np.ones_like(prices),
    )
    result = output.compute_portfolio_metrics(
        prices, ["ARM"], dates, settings, "unused.json",
        active_mask=np.ones_like(prices, dtype=bool),
    )
    lower, upper = minmax_channel(prices[0], 7, 45)
    expected = (prices[0] > (lower + upper) / 2).astype(float)
    np.testing.assert_array_equal(result["signal2D_daily"][0], expected)

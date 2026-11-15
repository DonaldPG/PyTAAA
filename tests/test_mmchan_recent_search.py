"""Tests for study search metrics and fixed strategy requirements."""

import numpy as np
import pytest
from scipy.stats import gmean

from studies.run_mmchan_recent_search import (
    final_values, performance, plot_trial, sample_lookbacks,
)


def test_integer_conditional_ranges() -> None:
    """Medium endpoints are inclusive integers with conditional maxima."""
    rng = np.random.default_rng(20261016)
    samples = [sample_lookbacks(rng) for _ in range(10000)]
    assert {s["mediumDays_min"] for s in samples} == set(range(5, 26))
    offsets = set()
    for sample in samples:
        minimum = sample["mediumDays_min"]
        maximum = sample["mediumDays_max"]
        assert isinstance(minimum, int) and isinstance(maximum, int)
        assert minimum + 60 <= maximum <= minimum + 120
        offsets.add(maximum - minimum)
    assert offsets == set(range(60, 121))


def test_final_value_formatting() -> None:
    """Currency strings contain separators and no cents."""
    history = np.array([
        ["2013-01-02", "10000", "10000"],
        ["2026-10-16", "20000", "10743623.45"],
    ])
    result = final_values(history)
    assert result["final_traded_value_formatted"] == "$10,743,623"
    assert result["plot_final_traded_value_formatted"] == "$10,743,623"


def test_metrics_match_chart_definitions() -> None:
    """Recent windows use chart annualization and full-history drawdown."""
    t = np.arange(1000)
    values = 10000 * np.exp(0.0004 * t + 0.05 * np.sin(t / 20))
    result = performance(values)
    gains = values[1:] / values[:-1]
    expected = (
        (gmean(gains[-21:]) ** 252 - 1)
        / (np.std(gains[-21:]) * np.sqrt(252))
    )
    assert result["1Mo_Sharpe"] == pytest.approx(expected)
    assert result["1Mo_AvgProfit"] == pytest.approx(
        (values[-1] / values[-21]) ** 12
    )
    dd = values / np.maximum.accumulate(values) - 1
    assert result["3Mo_AvgDD"] == pytest.approx(dd[-63:].mean())
    assert result["Life_AvgDD"] == pytest.approx(dd[1:].mean())


def test_invalid_history_rejected() -> None:
    """Do not produce plausible optimization metrics from invalid data."""
    with pytest.raises(ValueError):
        performance(np.ones(100))
    with pytest.raises(ValueError, match="strictly positive"):
        performance(np.zeros(1000))


def test_trial_plot_has_only_two_curves(tmp_path, monkeypatch) -> None:
    """Keep benchmark/strategy, metrics and parameters, but no subplot."""
    from matplotlib.axes import Axes

    dates = np.arange(
        np.datetime64("2013-01-01"), np.datetime64("2016-01-01")
    )
    t = np.arange(len(dates))
    values = 10000 * np.exp(0.0004 * t + 0.05 * np.sin(t / 20))
    history = np.column_stack([dates.astype(str), values, values])
    settings = {
        "narrowDays_min": 3, "narrowDays_max": 9,
        "mediumDays_min": 7, "mediumDays_max": 45,
        "wideDays_min": 60, "wideDays_max": 175,
        "numberStocksTraded": 11, "monthsToHold": 1,
        "LongPeriod": 358, "stddevThreshold": 11.7,
        "stockWeightMethod": "abs_sharpe_weight",
    }
    lines = []
    original = Axes.semilogy
    original_ylim = Axes.set_ylim
    fixed_limits = []

    def record_ylim(self, *args, **kwargs):
        if kwargs.get("top") == 5_000_000:
            fixed_limits.append(kwargs["top"])
        return original_ylim(self, *args, **kwargs)

    def record(self, *args, **kwargs):
        lines.append(kwargs["color"])
        assert len(self.figure.axes) == 1
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Axes, "semilogy", record)
    monkeypatch.setattr(Axes, "set_ylim", record_ylim)
    output = tmp_path / "trial.png"
    plot_trial(history, settings, performance(values), 0, output)
    assert lines == ["black", "red"]
    assert fixed_limits == [5_000_000]
    assert output.read_bytes().startswith(b"\x89PNG")

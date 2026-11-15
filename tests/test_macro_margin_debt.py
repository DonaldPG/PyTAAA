from types import SimpleNamespace

import pandas as pd

from macro import margin_debt


def test_fred_series_returns_empty_series_for_malformed_csv(
    monkeypatch,
    caplog,
):
    response = SimpleNamespace(
        text="Service unavailable\nstill unavailable\n"
        "try again\nreason,details,code\n",
        raise_for_status=lambda: None,
    )
    monkeypatch.setattr(
        margin_debt.requests,
        "get",
        lambda *args, **kwargs: response,
    )
    margin_debt._fred_series.cache_clear()

    with caplog.at_level("WARNING", logger=margin_debt.__name__):
        series = margin_debt._fred_series("BROKEN_SERIES")

    assert series.empty
    assert series.name == "BROKEN_SERIES"
    assert "Unable to parse FRED CSV" in caplog.text


def test_fred_series_parses_valid_csv(monkeypatch):
    response = SimpleNamespace(
        text="observation_date,TEST_SERIES\n2026-01-01,12.5\n",
        raise_for_status=lambda: None,
    )
    monkeypatch.setattr(
        margin_debt.requests,
        "get",
        lambda *args, **kwargs: response,
    )
    margin_debt._fred_series.cache_clear()

    series = margin_debt._fred_series("TEST_SERIES")

    assert series.index.tolist() == [pd.Timestamp("2026-01-01")]
    assert series.tolist() == [12.5]
    assert series.name == "TEST_SERIES"

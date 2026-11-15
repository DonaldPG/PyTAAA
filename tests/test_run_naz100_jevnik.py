from datetime import date
from unittest.mock import Mock

import pandas as pd
import pytest
import requests

from run_naz100_jevnik import (
    API_URL,
    fetch_probability,
    format_holdings_entry,
    rank_probabilities,
)


def test_api_url_matches_website_endpoint() -> None:
    assert API_URL == "https://jevinik.up.railway.app/api/analyze"


def test_fetch_probability_reads_api_probability_up() -> None:
    session = Mock()
    response = Mock()
    response.json.return_value = {
        "ticker": "NVDA",
        "classification": {"probabilityUp": 0.73},
    }
    session.post.return_value = response

    probability = fetch_probability(session, "NVDA")

    assert probability == 0.73
    session.post.assert_called_once_with(
        API_URL,
        json={"ticker": "NVDA"},
        timeout=120.0,
    )
    response.raise_for_status.assert_called_once_with()


def test_fetch_probability_supports_legacy_root_field() -> None:
    session = Mock()
    response = Mock()
    response.json.return_value = {"ticker": "NVDA", "probabilityUp": 0.73}
    session.post.return_value = response

    assert fetch_probability(session, "NVDA") == 0.73


def test_fetch_probability_reports_server_error() -> None:
    session = Mock()
    response = requests.Response()
    response.status_code = 500
    response.url = API_URL
    response._content = (
        b'{"error":"AI Gateway authentication failed: Invalid API key '
        b'or token. Set AI_GATEWAY_API_KEY."}'
    )
    session.post.return_value = response

    with pytest.raises(requests.HTTPError) as caught:
        fetch_probability(session, "AAPL")

    assert "500 Server Error" in str(caught.value)
    assert API_URL in str(caught.value)
    assert "Invalid API key or token" in str(caught.value)
    assert "AI_GATEWAY_API_KEY" in str(caught.value)
    assert caught.value.response is response


@pytest.mark.parametrize(
    "body",
    [
        b"<html>Internal Server Error</html>",
        b'{"error": null}',
        b'{"error": ""}',
        b'{"error": {"message": "Internal Server Error"}}',
        b"[]",
    ],
)
def test_fetch_probability_preserves_other_http_errors(body: bytes) -> None:
    session = Mock()
    response = requests.Response()
    response.status_code = 500
    response.url = API_URL
    response._content = body
    session.post.return_value = response

    with pytest.raises(requests.HTTPError, match="500 Server Error") as caught:
        fetch_probability(session, "AAPL")

    assert caught.value.response is response


def test_rank_probabilities_sorts_descending_with_stable_ties() -> None:
    table = pd.DataFrame(
        [
            {"date": "2026-10-10", "ticker": "MSFT", "probability": 0.7},
            {"date": "2026-10-10", "ticker": "AAPL", "probability": 0.7},
            {"date": "2026-10-10", "ticker": "NVDA", "probability": 0.9},
        ]
    )

    ranked = rank_probabilities(table, 2)

    assert ranked["ticker"].tolist() == ["NVDA", "AAPL"]


def test_format_holdings_entry_rounds_shares_down_and_keeps_cash() -> None:
    entry = format_holdings_entry(
        ["AAA", "BBB"],
        {"AAA": 30.0, "BBB": 40.0},
        700.0,
        date(2026, 10, 10),
    )

    assert entry == (
        "TradeDate: 2026-10-10\n"
        "stocks:   AAA   BBB   CASH\n"
        "shares:   11    8     50.00\n"
        "buyprice: 30.00 40.00 1.0"
    )


def test_format_holdings_entry_separates_thousand_dollar_prices() -> None:
    tickers = ["MU", "NVDA", "AMZN", "ASML", "AVGO", "META", "SNPS"]
    prices = {
        "MU": 1029.00,
        "NVDA": 229.28,
        "AMZN": 262.43,
        "ASML": 1780.34,
        "AVGO": 361.54,
        "META": 718.67,
        "SNPS": 509.99,
    }

    entry = format_holdings_entry(
        tickers,
        prices,
        100_000.0,
        date(2026, 10, 10),
    )

    assert entry.splitlines()[-1] == (
        "buyprice: 1029.00 229.28 262.43 1780.34 "
        "361.54 718.67 509.99 1.0"
    )
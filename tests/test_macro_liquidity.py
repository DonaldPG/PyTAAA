import requests

from macro import liquidity


def _raise_outage(*args, **kwargs):
    raise requests.RequestException("simulated outage")


def _clear_caches():
    for value in vars(liquidity).values():
        if hasattr(value, "cache_clear"):
            value.cache_clear()


def test_liquidity_plot_survives_all_sources_failing(
    monkeypatch,
    tmp_path,
):
    """The page should still build when every data source is down."""
    monkeypatch.setattr(liquidity.requests, "get", _raise_outage)
    monkeypatch.setattr(liquidity.pd, "read_excel", _raise_outage)
    monkeypatch.setattr(
        liquidity, "get_webpage_store", lambda json_fn: str(tmp_path)
    )
    monkeypatch.setattr(
        liquidity, "get_performance_store", lambda json_fn: str(tmp_path)
    )
    _clear_caches()

    try:
        assert liquidity.central_bank_liquidity_components().empty
        html = liquidity.make_liquidity_plot("unused.json")
    finally:
        _clear_caches()

    assert (tmp_path / "PyTAAA_globalLiquidity.png").is_file()
    assert "Current liquidity regime: <b>neutral</b>" in html

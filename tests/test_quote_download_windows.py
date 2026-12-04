"""Offline tests for Increment 1: optimal yfinance download windows."""

from __future__ import annotations

import datetime
import json
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest

from functions import clean_quote_data
from functions.UpdateSymbols_inHDF5 import (
    _compute_incremental_start_date,
    _compute_new_symbol_start_date,
    _normalize_yf_adj_close_frame,
)
from functions.clean_quote_data import _fix_quotes_locked, get_quote_corrections
from functions.hdf_lock import empty_repaired_windows_df
from functions.hdf_quote_repair import repair_hdf_quotes


def _smooth(n: int, base: float = 100.0, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rets = np.clip(rng.normal(0.001, 0.015, size=n), -0.04, 0.04)
    rets[np.abs(rets) < 0.002] = 0.003
    return base * np.cumprod(1.0 + rets)


def test_repair_year_bucketing_isolated_per_bucket_bases(
    tmp_path: Path,
) -> None:
    """Year buckets fetch narrow windows and never mix bases across buckets."""
    # Build two non-overlapping year spans: 2013 and 2019 (same ticker JEF).
    d2013 = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2013-01-02", periods=90)]
    d2019 = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2019-07-01", periods=90)]
    dates = d2013 + d2019

    p13 = _smooth(len(d2013), 20.0, seed=10)
    p19 = _smooth(len(d2019), 25.0, seed=11)
    jef_true = np.concatenate([p13, p19])
    jef_hdf = jef_true.copy()
    # Corrupt March 2013 (interior) and Sept 2019 (flat_to_end)
    mar13_start = next(i for i, d in enumerate(d2013) if d >= "2013-03-08")
    mar13_end = next(i for i, d in enumerate(d2013) if d >= "2013-04-01")
    jef_hdf[mar13_start : mar13_end + 1] = jef_hdf[mar13_start - 1]

    sep19_start = len(d2013) + next(
        i for i, d in enumerate(d2019) if d >= "2019-09-10"
    )
    jef_hdf[sep19_start:] = jef_hdf[sep19_start - 1]

    hdf_path = tmp_path / "SP500_Symbols_.hdf5"
    with pd.HDFStore(str(hdf_path), mode="w") as st:
        st.put(
            "SP500_Symbols",
            pd.DataFrame({"JEF": jef_hdf, "CASH": np.ones(len(dates))}, index=dates),
            format="fixed",
        )
    syms_file = tmp_path / "SP500_Symbols.txt"
    syms_file.write_text("CASH\n", encoding="utf-8")

    scan_csv = tmp_path / "scan.csv"
    pd.DataFrame(
        [
            {
                "date": d2013[mar13_start + 4],
                "symbol": "JEF",
                "condition": "consecutive repeated returns",
                "decision_date": "2013-03-01",
                "fill_date": "2013-03-04",
                "consecutive_repeat_count": 5,
            },
            {
                "date": dates[sep19_start + 4],
                "symbol": "JEF",
                "condition": "consecutive repeated returns",
                "decision_date": "2019-09-03",
                "fill_date": "2019-09-04",
                "consecutive_repeat_count": 5,
            },
        ]
    ).to_csv(scan_csv, index=False)

    calls: list[tuple[list[str], str, str]] = []

    def bucket_fetcher(
        tickers: list[str], start_dt: str, end_dt: str
    ) -> dict[str, pd.Series]:
        calls.append((list(tickers), start_dt, end_dt))
        if start_dt.startswith("2012") or start_dt.startswith("2013"):
            # Deliberately different basis (0.5x) in 2013 bucket!
            return {"JEF": pd.Series(p13 * 0.5, index=d2013)}
        # Deliberately different basis (2.0x) in 2019 bucket!
        return {"JEF": pd.Series(p19 * 2.0, index=d2019)}

    res = repair_hdf_quotes(
        hdf5_path=str(hdf_path),
        target_key="SP500_Symbols",
        symbols_file=str(syms_file),
        scan_csv_path=str(scan_csv),
        dry_run=False,
        audit_dir=str(tmp_path / "audit"),
        fetcher=bucket_fetcher,
    )
    assert res.exit_code == 0
    assert res.repaired_count == 2
    # Must have made 2 separate narrow bucket calls (not one 6-year span!)
    assert len(calls) == 2
    assert calls[0][1] < "2013-03-01" and calls[0][2] < "2013-06-01"
    assert calls[1][1] > "2019-01-01" and calls[1][2] < "2019-12-01"

    repaired_df = pd.read_hdf(str(hdf_path), "SP500_Symbols")
    np.testing.assert_allclose(
        repaired_df.loc[d2013[mar13_start : mar13_end + 1], "JEF"].values,
        p13[mar13_start : mar13_end + 1],
        rtol=1e-6,
    )


def test_update_hdf_14d_overlap_new_symbol_merge_and_dot_hyphen() -> None:
    """Verifies 14d overlap, hdf_first-10d new-sym start, single-ticker & BRK.B."""
    hdf_first = datetime.date(2000, 1, 3)
    assert _compute_incremental_start_date(hdf_first, "2026-11-30") == datetime.date(
        2026, 11, 16
    )
    # Clamps at hdf_first when HDF5 is younger than 14 days
    assert _compute_incremental_start_date(hdf_first, "2000-01-10") == hdf_first
    assert _compute_new_symbol_start_date(hdf_first) == datetime.date(1999, 12, 24)

    # Single-ticker Series shape + dot/hyphen round-trip (BRK.B <-> BRK-B)
    idx = pd.to_datetime(["2026-11-28", "2026-11-30"])
    single_df = pd.DataFrame(
        {"Adj Close": [450.0, 452.0], "Close": [450.0, 452.0]}, index=idx
    )
    arr, syms, dates = _normalize_yf_adj_close_frame(single_df, ["BRK.B"])
    assert arr.shape == (2, 1)
    assert syms == ["BRK.B"]
    assert dates == ["2026-11-28", "2026-11-30"]

    # Multi-ticker with one missing column -> filled with NaN
    multi_cols = pd.MultiIndex.from_product([["Adj Close"], ["BRK-B"]])
    multi_df = pd.DataFrame([[450.0], [452.0]], index=idx, columns=multi_cols)
    arr2, syms2, _ = _normalize_yf_adj_close_frame(multi_df, ["BRK.B", "MISS"])
    assert arr2.shape == (2, 2)
    assert syms2 == ["BRK.B", "MISS"]
    assert np.isnan(arr2[:, 1]).all()


def test_get_quote_corrections_single_download_2d_normalization_and_nan_guards() -> None:
    """get_quote_corrections uses 1 auto_adjust=False call with 2D & NaN guards."""
    idx = pd.to_datetime(["2024-01-02", "2024-01-03"])
    cols = pd.MultiIndex.from_product(
        [["Adj Close", "Close", "Volume"], ["AAPL", "BRK-B"]]
    )
    df_multi = pd.DataFrame(
        [[180.0, 360.0, 200.0, 0.0, 1000.0, 0.0], [182.0, 362.0, 200.0, 362.0, 1200.0, 500.0]],
        index=idx,
        columns=cols,
    )

    with mock.patch("functions.clean_quote_data.yf.download", return_value=df_multi) as m_dl:
        dates, syms, quotes, vol, adj_cf, adj_vf = get_quote_corrections(
            "AAPL BRK.B MISS", start_date="2024-01-01"
        )
        assert m_dl.call_count == 1
        assert m_dl.call_args.kwargs["auto_adjust"] is False

    assert list(syms) == ["AAPL", "BRK.B", "MISS"]
    assert len(dates) == 2
    assert quotes.shape == (3, 2)
    assert adj_cf.shape == (3, 2)
    assert adj_vf.shape == (3, 2)
    assert np.isclose(adj_cf[0, 0], 180.0 / 200.0)
    assert np.isnan(adj_cf[1, 0])  # Close == 0 guarded to NaN
    assert np.isnan(adj_vf[1, 0])  # Volume == 0 guarded to NaN
    assert adj_vf[0, 0] == 1.0
    assert np.isnan(quotes[2, :]).all()  # MISS column padded with NaN

    # Single-ticker flat DataFrame
    df_single = pd.DataFrame(
        {"Adj Close": [90.0, 91.0], "Close": [100.0, 100.0], "Volume": [50.0, 60.0]},
        index=idx,
    )
    with mock.patch("functions.clean_quote_data.yf.download", return_value=df_single):
        _, syms_s, quotes_s, _, adj_cf_s, _ = get_quote_corrections("AAPL")
    assert list(syms_s) == ["AAPL"]
    assert quotes_s.shape == (1, 2)
    assert np.isclose(adj_cf_s[0, 0], 0.9)

    # Missing Adj Close -> fail closed
    df_no_adj = pd.DataFrame({"Close": [100.0], "Volume": [10.0]}, index=idx[:1])
    with mock.patch("functions.clean_quote_data.yf.download", return_value=df_no_adj):
        with pytest.raises(RuntimeError, match="Adj Close"):
            get_quote_corrections("AAPL")


def test_fix_quotes_no_download1_no_dead_quotes_nameerror(
    tmp_path: Path,
) -> None:
    """_fix_quotes_locked never calls yf.download directly and has no NameError."""
    dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2024-01-02", periods=10)]
    dt_dates = [datetime.date.fromisoformat(d) for d in dates]
    aapl = _smooth(len(dates), 180.0, seed=7)

    sym_dir = tmp_path / "symbols"
    sym_dir.mkdir()
    (tmp_path / "pngs").mkdir()
    syms_file = sym_dir / "SP500_Symbols.txt"
    syms_file.write_text("AAPL\n", encoding="utf-8")
    hdf_path = sym_dir / "SP500_Symbols_.hdf5"
    df_init = pd.DataFrame({"AAPL": aapl, "CASH": np.ones(len(dates))}, index=dates)
    with pd.HDFStore(str(hdf_path), mode="w") as st:
        st.put("SP500_Symbols", df_init, format="fixed")
    cfg_path = tmp_path / "sp500.json"
    cfg_path.write_text(
        json.dumps(
            {
                "Valuation": {
                    "stockList": "SP500",
                    "symbols_file": str(syms_file),
                    "hdf_store": str(hdf_path),
                }
            }
        ),
        encoding="utf-8",
    )

    arr_2d = np.vstack([aapl, np.ones(len(dates))])
    fresh_arr = aapl.reshape(1, -1)
    ones_arr = np.ones_like(fresh_arr)

    captured_write: dict = {}

    def fake_atomic_write(**kwargs):
        captured_write.update(kwargs)

    with (
        mock.patch.object(clean_quote_data.yf, "download") as m_yf,
        mock.patch.object(
            clean_quote_data,
            "get_quote_corrections",
            return_value=(dt_dates, pd.Index(["AAPL"]), fresh_arr, ones_arr, ones_arr, ones_arr),
        ) as m_corr,
        mock.patch.object(
            clean_quote_data,
            "get_stored_quotes",
            return_value=(arr_2d, arr_2d.copy(), ["AAPL", "CASH"], dt_dates),
        ),
    ):
        _fix_quotes_locked(
            json_fn=str(cfg_path),
            _data_path=str(tmp_path),
            stockList="SP500",
            hdf5filename=str(hdf_path),
            listname="SP500_Symbols",
            initial_stat=None,
            existing_registry=empty_repaired_windows_df(),
            atomic_write_fn=fake_atomic_write,
        )
        # Download #1 is completely gone -> yf.download never called directly!
        m_yf.assert_not_called()
        # get_quote_corrections called with tightened first_date - 10 days!
        assert m_corr.call_args.kwargs["start_date"] == datetime.date(2023, 12, 23)
        assert "target_df" in captured_write

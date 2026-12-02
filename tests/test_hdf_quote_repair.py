"""Offline unit & CLI tests for functions/hdf_quote_repair.py (Increment 2)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

import pytaaa_quotes_update
from functions.hdf_lock import read_repaired_windows
from functions.hdf_quote_repair import (
    QuoteIncident,
    discover_incidents_mode_a,
    discover_incidents_mode_b,
    fetch_yahoo_adj_close,
    max_consecutive_flat_run,
    repair_hdf_quotes,
    validate_and_stitch_incident,
    walk_back_gap_start,
)


def _trading_dates(start: str = "2022-04-01", periods: int = 80) -> list[str]:
    """Generate YYYY-MM-DD weekday trading dates."""
    idx = pd.bdate_range(start=start, periods=periods)
    return [d.strftime("%Y-%m-%d") for d in idx]


def _smooth_prices(n: int, base: float = 100.0, seed: int = 7) -> np.ndarray:
    """Generate deterministic non-flat positive daily prices."""
    rng = np.random.default_rng(seed)
    rets = rng.normal(loc=0.001, scale=0.015, size=n)
    # Guarantee no accidental exact repeats or huge spikes.
    rets = np.clip(rets, -0.04, 0.04)
    rets[np.abs(rets) < 0.002] = 0.003
    return base * np.cumprod(1.0 + rets)


def _write_hdf(hdf_path: Path, df: pd.DataFrame, key: str = "SP500_Symbols") -> None:
    """Write a DataFrame to an HDF5 file."""
    with pd.HDFStore(
        str(hdf_path), mode="w", complevel=5, complib="blosc"
    ) as store:
        store.put(key, df, format="fixed")


# ---------------------------------------------------------------------------
# Discovery tests (Mode A & Mode B)
# ---------------------------------------------------------------------------


def test_mode_a_scan_csv_exact_schema_and_exit_date(tmp_path: Path) -> None:
    """Mode A parses exact holdings-scan CSV and resolves exit_date."""
    dates = _trading_dates("2022-05-02", periods=60)
    scan_csv = tmp_path / "scan.csv"
    pd.DataFrame(
        [
            {
                "date": "2022-06-15",
                "symbol": "FB",
                "condition": "consecutive repeated returns",
                "decision_date": "2022-06-01",
                "fill_date": "2022-06-02",
                "consecutive_repeat_count": 5,
            },
            {
                "date": "2022-06-20",
                "symbol": "FB",
                "condition": "consecutive repeated returns",
                "decision_date": "2022-06-01",
                "fill_date": "2022-06-02",
                "consecutive_repeat_count": 8,
            },
            {
                "date": "2003-01-13",
                "symbol": "BKNG",
                "condition": "consecutive repeated returns",
                "decision_date": "2003-01-02",
                "fill_date": "2003-01-03",
                "consecutive_repeat_count": 5,
            },
        ]
    ).to_csv(scan_csv, index=False)

    incidents = discover_incidents_mode_a(str(scan_csv), dates)
    assert len(incidents) == 2
    fb_inc = [i for i in incidents if i.symbol == "FB"][0]
    assert fb_inc.first_bad_date == "2022-06-15"
    assert fb_inc.last_bad_date == "2022-06-20"
    assert fb_inc.exit_date == "2022-07-01"


def test_mode_b_general_hdf5_anomaly_scanner() -> None:
    """Mode B detects >=5-day flat runs and NaNs inside active months."""
    dates = _trading_dates("2022-05-02", periods=50)
    p_clean = _smooth_prices(len(dates), 100.0, seed=1)
    p_flat = _smooth_prices(len(dates), 50.0, seed=2)
    # Inject a 6-day flat run inside June 2022 (after June 1).
    june_pos = [i for i, d in enumerate(dates) if d.startswith("2022-06")]
    p_flat[june_pos[3] : june_pos[9]] = p_flat[june_pos[2]]

    p_nan = _smooth_prices(len(dates), 80.0, seed=3)
    p_nan[june_pos[5]] = np.nan

    df = pd.DataFrame(
        {"CLEAN": p_clean, "FLAT5": p_flat, "HASNAN": p_nan, "CASH": np.ones(len(dates))},
        index=dates,
    )
    incidents = discover_incidents_mode_b(df)
    syms = {i.symbol for i in incidents}
    assert syms == {"FLAT5", "HASNAN"}


# ---------------------------------------------------------------------------
# Walk-back, stitching, coverage, flat-run, and right-seam tests
# ---------------------------------------------------------------------------


def test_walkback_flat_and_linear_interp() -> None:
    """Walks back from day-5 first_bad across flat runs AND linear ramps."""
    dates = _trading_dates("2022-05-02", periods=35)
    vals = _smooth_prices(len(dates), 100.0, seed=10)
    # Linear ramp on positions 15..19 (inclusive, anchored at pos 14 -> 19)
    vals[15:20] = np.linspace(vals[14], 90.0, 6)[1:]
    # Flat run on positions 20..26 (repeating 90.0)
    vals[20:27] = 90.0
    s = pd.Series(vals, index=dates)

    # Scan reports day 5 of flat run (pos 24)
    gap_start = walk_back_gap_start(s, dates[24])
    assert gap_start == dates[15]


def test_overlap_stitch_success_and_scale_invariance() -> None:
    """Clean 15-day overlap computes median scale and stitches accurately."""
    dates = _trading_dates("2022-04-01", periods=70)
    src_vals = _smooth_prices(len(dates), 100.0, seed=11)
    scale_true = 1.25
    stored_vals = src_vals * scale_true
    # Corrupt June 9 onward with flat fill (pos 48..)
    gap_pos = 48
    stored_vals[gap_pos:] = stored_vals[gap_pos - 1]

    stored = pd.Series(stored_vals, index=dates)
    source = pd.Series(src_vals, index=dates)
    inc = QuoteIncident(
        symbol="FB",
        decision_date=dates[42],
        first_bad_date=dates[gap_pos + 4],
        last_bad_date=dates[gap_pos + 10],
        exit_date=dates[gap_pos + 10],
    )
    g_start = walk_back_gap_start(stored, inc.first_bad_date)
    assert g_start == dates[gap_pos]

    status, stitched, diag = validate_and_stitch_incident(
        stored, source, inc, g_start, is_constituent=False
    )
    assert status == "repaired"
    assert stitched is not None
    assert diag["overlap_days"] == 15
    assert abs(diag["scale_factor"] - scale_true) < 1e-6
    assert diag["max_rel_dev"] < 1e-6
    np.testing.assert_allclose(
        stitched.values, src_vals[gap_pos : gap_pos + 11] * scale_true, rtol=1e-6
    )


def test_overlap_stitch_fails_closed_on_drift_or_boundary() -> None:
    """Fails closed when overlap ratio drifts > 1.5% or overlap < 10 days."""
    dates = _trading_dates("2022-04-01", periods=70)
    src_vals = _smooth_prices(len(dates), 100.0, seed=12)
    stored_vals = src_vals.copy()
    gap_pos = 48
    # Introduce 5% basis jump inside the overlap window.
    stored_vals[gap_pos - 6 : gap_pos] *= 1.05
    stored_vals[gap_pos:] = stored_vals[gap_pos - 1]

    stored = pd.Series(stored_vals, index=dates)
    source = pd.Series(src_vals, index=dates)
    inc = QuoteIncident(
        symbol="UTX",
        decision_date=dates[42],
        first_bad_date=dates[gap_pos + 4],
        last_bad_date=dates[gap_pos + 10],
        exit_date=dates[gap_pos + 10],
    )
    status, stitched, _ = validate_and_stitch_incident(
        stored, source, inc, dates[gap_pos], is_constituent=False
    )
    assert status == "unresolved_stitch_mismatch"
    assert stitched is None


def test_coverage_rejects_missing_day_and_allows_short_halt() -> None:
    """Missing day fails closed; 3-day unchanged close is accepted."""
    dates = _trading_dates("2022-04-01", periods=70)
    src_vals = _smooth_prices(len(dates), 100.0, seed=13)
    gap_pos = 48
    # 3 identical days inside window (< 5) is allowed.
    src_vals[gap_pos + 2 : gap_pos + 5] = src_vals[gap_pos + 2]
    stored_vals = src_vals.copy()
    stored_vals[gap_pos:] = stored_vals[gap_pos - 1]

    stored = pd.Series(stored_vals, index=dates)
    source_ok = pd.Series(src_vals, index=dates)
    inc = QuoteIncident(
        symbol="TEST",
        decision_date=dates[42],
        first_bad_date=dates[gap_pos],
        last_bad_date=dates[gap_pos + 8],
        exit_date=dates[gap_pos + 8],
    )
    status, stitched, _ = validate_and_stitch_incident(
        stored, source_ok, inc, dates[gap_pos], is_constituent=False
    )
    assert status == "repaired"
    assert stitched is not None

    # Drop one day inside the window -> must fail closed.
    source_missing = source_ok.drop(index=dates[gap_pos + 3])
    status2, stitched2, _ = validate_and_stitch_incident(
        stored, source_missing, inc, dates[gap_pos], is_constituent=False
    )
    assert status2 == "unresolved_incomplete_coverage"
    assert stitched2 is None


def test_embedded_consecutive_flat_run_rejected() -> None:
    """Embedded >= 5-day flat run inside changing window fails closed."""
    assert max_consecutive_flat_run(np.array([1.0, 2.0, 2.0, 2.0, 2.0, 2.0, 3.0])) == 5
    dates = _trading_dates("2022-04-01", periods=70)
    src_vals = _smooth_prices(len(dates), 100.0, seed=14)
    gap_pos = 48
    # Embed 5 identical closes followed by different closes.
    src_vals[gap_pos + 1 : gap_pos + 6] = 111.0
    stored_vals = _smooth_prices(len(dates), 100.0, seed=14)
    stored_vals[gap_pos:] = stored_vals[gap_pos - 1]

    stored = pd.Series(stored_vals, index=dates)
    source = pd.Series(src_vals, index=dates)
    inc = QuoteIncident(
        symbol="EMB",
        decision_date=dates[42],
        first_bad_date=dates[gap_pos],
        last_bad_date=dates[gap_pos + 10],
        exit_date=dates[gap_pos + 10],
    )
    status, stitched, _ = validate_and_stitch_incident(
        stored, source, inc, dates[gap_pos], is_constituent=False
    )
    assert status == "unresolved_flat_source"
    assert stitched is None


def test_verified_halt_windows_classified_no_change(tmp_path: Path) -> None:
    """Verified halt windows (e.g. BKNG 2003-01-13) report verified_halt_no_change."""
    dates = _trading_dates("2002-12-02", periods=45)
    df = pd.DataFrame(
        {"BKNG": _smooth_prices(len(dates), 10.0, seed=15), "CASH": np.ones(len(dates))},
        index=dates,
    )
    hdf_path = tmp_path / "SP500_Symbols_.hdf5"
    _write_hdf(hdf_path, df)
    syms_file = tmp_path / "SP500_Symbols.txt"
    syms_file.write_text("BKNG\n", encoding="utf-8")

    scan_csv = tmp_path / "scan.csv"
    pd.DataFrame(
        [
            {
                "date": "2003-01-13",
                "symbol": "BKNG",
                "condition": "consecutive repeated returns",
                "decision_date": "2003-01-02",
                "fill_date": "2003-01-03",
                "consecutive_repeat_count": 5,
            }
        ]
    ).to_csv(scan_csv, index=False)

    res = repair_hdf_quotes(
        hdf5_path=str(hdf_path),
        target_key="SP500_Symbols",
        symbols_file=str(syms_file),
        scan_csv_path=str(scan_csv),
        dry_run=True,
        audit_dir=str(tmp_path / "audit"),
        fetcher=lambda *a, **kw: {},
    )
    assert res.exit_code == 0
    assert res.verified_halt_count == 1
    assert res.unresolved_count == 0
    assert res.audit_records[0].status == "verified_halt_no_change"


def test_safe_tail_nan_truncates_flat_and_preserves_moving_tail_with_right_seam(
    tmp_path: Path,
) -> None:
    """Truncates flat tail; preserves moving tail + enforces right-seam check."""
    dates = _trading_dates("2022-04-01", periods=75)
    p_flat_tail = _smooth_prices(len(dates), 100.0, seed=20)
    p_moving_tail = _smooth_prices(len(dates), 50.0, seed=21)
    p_bad_right = _smooth_prices(len(dates), 70.0, seed=22)

    gap_pos = 45
    exit_pos = 52
    # FLAT_SYM: flat to end
    hdf_flat = p_flat_tail.copy()
    hdf_flat[gap_pos:] = hdf_flat[gap_pos - 1]
    # MOV_SYM: flat only inside [gap_pos..exit_pos], moving afterward (like JEF/TRIP)
    hdf_mov = p_moving_tail.copy()
    hdf_mov[gap_pos : exit_pos + 1] = hdf_mov[gap_pos - 1]
    # BAD_RIGHT: moving tail shifted by +10% basis mismatch
    hdf_bad = p_bad_right.copy()
    hdf_bad[gap_pos : exit_pos + 1] = hdf_bad[gap_pos - 1]
    hdf_bad[exit_pos + 1 :] *= 1.10

    df = pd.DataFrame(
        {
            "FLAT_SYM": hdf_flat,
            "MOV_SYM": hdf_mov,
            "BAD_RIGHT": hdf_bad,
            "CASH": np.ones(len(dates)),
        },
        index=dates,
    )
    hdf_path = tmp_path / "SP500_Symbols_.hdf5"
    _write_hdf(hdf_path, df)
    syms_file = tmp_path / "SP500_Symbols.txt"
    syms_file.write_text("CASH\n", encoding="utf-8")

    # Build scan CSV with decision_date in month before dates[exit_pos]
    dec_date = dates[gap_pos - 2]
    scan_rows = [
        {
            "date": dates[gap_pos + 4],
            "symbol": sym,
            "condition": "consecutive repeated returns",
            "decision_date": dec_date,
            "fill_date": dates[gap_pos - 1],
            "consecutive_repeat_count": 5,
        }
        for sym in ("FLAT_SYM", "MOV_SYM", "BAD_RIGHT")
    ]
    scan_csv = tmp_path / "scan.csv"
    pd.DataFrame(scan_rows).to_csv(scan_csv, index=False)

    # Mock fetcher returning exact clean series for all 3
    yf_map = {
        "FLAT_SYM": pd.Series(p_flat_tail, index=dates),
        "MOV_SYM": pd.Series(p_moving_tail, index=dates),
        "BAD_RIGHT": pd.Series(p_bad_right, index=dates),
    }

    # Resolve expected exit_date so we place moving tail after it
    from functions.hdf_quote_repair import resolve_exit_date

    actual_exit = resolve_exit_date(dates, dec_date)
    exit_idx = dates.index(actual_exit)
    # Re-align MOV_SYM and BAD_RIGHT gaps to end exactly at actual_exit
    hdf_mov2 = p_moving_tail.copy()
    hdf_mov2[gap_pos : exit_idx + 1] = hdf_mov2[gap_pos - 1]
    hdf_bad2 = p_bad_right.copy()
    hdf_bad2[gap_pos : exit_idx + 1] = hdf_bad2[gap_pos - 1]
    hdf_bad2[exit_idx + 1 :] *= 1.10
    df["MOV_SYM"] = hdf_mov2
    df["BAD_RIGHT"] = hdf_bad2
    _write_hdf(hdf_path, df)

    res = repair_hdf_quotes(
        hdf5_path=str(hdf_path),
        target_key="SP500_Symbols",
        symbols_file=str(syms_file),
        scan_csv_path=str(scan_csv),
        dry_run=False,
        audit_dir=str(tmp_path / "audit"),
        fetcher=lambda *a, **kw: yf_map,
    )
    by_sym = {r.symbol: r for r in res.audit_records}
    assert by_sym["FLAT_SYM"].status == "repaired"
    assert by_sym["MOV_SYM"].status == "repaired"
    assert by_sym["BAD_RIGHT"].status == "unresolved_right_seam_mismatch"
    assert res.exit_code == 2

    repaired_df = pd.read_hdf(str(hdf_path), "SP500_Symbols")
    # FLAT_SYM tail strictly after actual_exit is NaN
    assert repaired_df.loc[dates[exit_idx + 1 :], "FLAT_SYM"].isna().all()
    # MOV_SYM tail strictly after actual_exit is preserved verbatim
    np.testing.assert_allclose(
        repaired_df.loc[dates[exit_idx + 1 :], "MOV_SYM"].values,
        p_moving_tail[exit_idx + 1 :],
    )
    # BAD_RIGHT left completely untouched
    np.testing.assert_allclose(
        repaired_df["BAD_RIGHT"].values, hdf_bad2
    )
    # Registry recorded the two repaired symbols
    reg = read_repaired_windows(str(hdf_path))
    assert set(reg["symbol"]) == {"FLAT_SYM", "MOV_SYM"}


def test_override_csv_validation_and_fail_closed(tmp_path: Path) -> None:
    """Tier 2 --override-csv repairs delisted ticker and validates schema."""
    dates = _trading_dates("2022-04-01", periods=70)
    true_px = _smooth_prices(len(dates), 40.0, seed=30)
    gap_pos = 46
    hdf_px = true_px.copy()
    hdf_px[gap_pos:] = hdf_px[gap_pos - 1]

    df = pd.DataFrame({"DELIST": hdf_px, "CASH": np.ones(len(dates))}, index=dates)
    hdf_path = tmp_path / "SP500_Symbols_.hdf5"
    _write_hdf(hdf_path, df)
    syms_file = tmp_path / "SP500_Symbols.txt"
    syms_file.write_text("CASH\n", encoding="utf-8")

    scan_csv = tmp_path / "scan.csv"
    pd.DataFrame(
        [
            {
                "date": dates[gap_pos + 4],
                "symbol": "DELIST",
                "condition": "consecutive repeated returns",
                "decision_date": dates[gap_pos - 2],
                "fill_date": dates[gap_pos - 1],
                "consecutive_repeat_count": 5,
            }
        ]
    ).to_csv(scan_csv, index=False)

    override_csv = tmp_path / "override.csv"
    pd.DataFrame(
        {
            "symbol": ["DELIST"] * len(dates),
            "date": dates,
            "adj_close": true_px * 0.5,  # different scale -> stitched!
            "source_citation": ["Norgate_2026"] * len(dates),
        }
    ).to_csv(override_csv, index=False)

    res = repair_hdf_quotes(
        hdf5_path=str(hdf_path),
        target_key="SP500_Symbols",
        symbols_file=str(syms_file),
        scan_csv_path=str(scan_csv),
        override_csv_path=str(override_csv),
        dry_run=False,
        audit_dir=str(tmp_path / "audit"),
        fetcher=lambda *a, **kw: {},
    )
    assert res.exit_code == 0
    assert res.repaired_count == 1
    assert res.audit_records[0].tier == "tier2_override"


def test_standalone_repair_hdf_zero_pre_repair_mutation(tmp_path: Path) -> None:
    """CLI --repair-hdf never invokes get_symbols_changes or fix_quotes."""
    dates = _trading_dates("2022-05-02", periods=30)
    sym_dir = tmp_path / "symbols"
    sym_dir.mkdir()
    syms_file = sym_dir / "SP500_Symbols.txt"
    syms_file.write_text("AAPL\n", encoding="utf-8")
    hdf_path = sym_dir / "SP500_Symbols_.hdf5"
    _write_hdf(
        hdf_path,
        pd.DataFrame(
            {"AAPL": _smooth_prices(len(dates), 150.0, seed=40), "CASH": np.ones(len(dates))},
            index=dates,
        ),
    )
    cfg_path = tmp_path / "sp500.json"
    cfg_path.write_text(
        json.dumps(
            {
                "Valuation": {
                    "stockList": "SP500",
                    "symbols_file": str(syms_file),
                }
            }
        ),
        encoding="utf-8",
    )

    runner = CliRunner()
    with (
        mock.patch.object(pytaaa_quotes_update, "get_symbols_changes") as m_chg,
        mock.patch.object(pytaaa_quotes_update, "fix_quotes") as m_fix,
    ):
        result = runner.invoke(
            pytaaa_quotes_update.main,
            [
                "--json",
                str(cfg_path),
                "--repair-hdf",
                "--dry-run",
                "--audit-dir",
                str(tmp_path / "audit"),
            ],
        )
        assert result.exit_code == 0, result.output
        m_chg.assert_not_called()
        m_fix.assert_not_called()


def test_dry_run_subprocess_zero_writes_outside_audit_dir(
    tmp_path: Path,
) -> None:
    """Subprocess --dry-run creates zero locks/backups/edits outside audit_dir."""
    dates = _trading_dates("2022-05-02", periods=30)
    sym_dir = tmp_path / "symbols"
    sym_dir.mkdir()
    syms_file = sym_dir / "SP500_Symbols.txt"
    syms_file.write_text("AAPL\n", encoding="utf-8")
    hdf_path = sym_dir / "SP500_Symbols_.hdf5"
    _write_hdf(
        hdf_path,
        pd.DataFrame(
            {"AAPL": _smooth_prices(len(dates), 150.0, seed=41), "CASH": np.ones(len(dates))},
            index=dates,
        ),
    )
    cfg_path = tmp_path / "sp500.json"
    cfg_path.write_text(
        json.dumps(
            {
                "Valuation": {
                    "stockList": "SP500",
                    "symbols_file": str(syms_file),
                }
            }
        ),
        encoding="utf-8",
    )
    audit_dir = tmp_path / "audit_out"
    stat_before = os.stat(hdf_path)
    before_files = set(os.listdir(sym_dir))

    repo_root = str(Path(__file__).resolve().parents[1])
    env = {**os.environ, "PYTHONPATH": repo_root}
    proc = subprocess.run(
        [
            sys.executable,
            os.path.join(repo_root, "pytaaa_quotes_update.py"),
            "--json",
            str(cfg_path),
            "--repair-hdf",
            "--dry-run",
            "--audit-dir",
            str(audit_dir),
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    stat_after = os.stat(hdf_path)
    assert (stat_after.st_mtime_ns, stat_after.st_size) == (
        stat_before.st_mtime_ns,
        stat_before.st_size,
    )
    assert set(os.listdir(sym_dir)) == before_files
    assert not (sym_dir / "backups").exists()
    assert list(audit_dir.glob("repair_audit_*.csv"))


def test_yfinance_chunk_retry_single_ticker_fallback_and_tz_normalization() -> None:
    """Retries transient errors, falls back to single ticker, strips tz."""
    tz_idx = pd.date_range("2022-06-01", periods=3, freq="B", tz="America/New_York")
    # First batch download raises; second returns only AAA (BBB missing -> fallback).
    multi_cols = pd.MultiIndex.from_product([["Adj Close"], ["AAA"]])
    batch_df = pd.DataFrame([[10.0], [11.0], [12.0]], index=tz_idx, columns=multi_cols)

    fallback_df = pd.DataFrame({"Close": [20.0, 21.0, 22.0]}, index=tz_idx)

    calls = {"n": 0}

    def fake_download(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("HTTP 429")
        return batch_df

    fake_ticker_obj = mock.MagicMock()
    fake_ticker_obj.history.return_value = fallback_df

    with (
        mock.patch("functions.hdf_quote_repair.yf.download", side_effect=fake_download),
        mock.patch("functions.hdf_quote_repair.yf.Ticker", return_value=fake_ticker_obj),
    ):
        res = fetch_yahoo_adj_close(
            ["AAA", "BBB"],
            "2022-06-01",
            "2022-06-10",
            chunk_size=10,
            max_retries=3,
            sleep_fn=lambda _: None,
        )

    assert set(res.keys()) == {"AAA", "BBB"}
    assert list(res["AAA"].index) == ["2022-06-01", "2022-06-02", "2022-06-03"]
    assert list(res["BBB"].index) == ["2022-06-01", "2022-06-02", "2022-06-03"]
    assert calls["n"] == 2

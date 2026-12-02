"""Offline tests for Increment 3 downstream hardening & end-to-end persistence.

Covers:
- functions/data_loaders.py: active_mask finite-value guard (interior NaNs)
- functions/UpdateSymbols_inHDF5.py: loadQuotes_fromHDF fail-closed on
  existing corrupt store; _apply_protected_incremental_update (non-constituent
  skip, fresh-date NaN-ing, 1e-4 incremental basis shift full-column refresh,
  protected overlap preservation)
- functions/clean_quote_data.py: headless Agg backend, lock before first HDF
  read, _apply_fix_quotes_protections (verbatim non-constituent restoration,
  raw-download validation & direct commit for repaired + halt windows,
  retained registry, dual-boundary re-stitching / fail-closed abort)
- End-to-end round-trip: repair -> incremental update -> fix_quotes
  protections -> atomic commit -> load_quotes_for_analysis active_mask check
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from unittest import mock

import matplotlib
import numpy as np
import pandas as pd
import pytest

from functions import clean_quote_data
from functions.UpdateSymbols_inHDF5 import (
    _apply_protected_incremental_update,
    loadQuotes_fromHDF,
)
from functions.clean_quote_data import _apply_fix_quotes_protections, fix_quotes
from functions.data_loaders import load_quotes_for_analysis
from functions.hdf_lock import (
    HDFLockError,
    REPAIRED_WINDOWS_COLUMNS,
    acquire_hdf_lock,
    atomic_write_hdf,
    empty_repaired_windows_df,
    read_repaired_windows,
)
from functions.hdf_quote_repair import repair_hdf_quotes


def _dates(start: str = "2022-04-01", periods: int = 70) -> list[str]:
    return [d.strftime("%Y-%m-%d") for d in pd.bdate_range(start=start, periods=periods)]


def _smooth(n: int, base: float = 100.0, seed: int = 5) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rets = np.clip(rng.normal(0.001, 0.015, size=n), -0.04, 0.04)
    rets[np.abs(rets) < 0.002] = 0.003
    return base * np.cumprod(1.0 + rets)


def _write_hdf(hdf_path: Path, df: pd.DataFrame, key: str = "SP500_Symbols") -> None:
    with pd.HDFStore(str(hdf_path), mode="w", complevel=5, complib="blosc") as st:
        st.put(key, df, format="fixed")


# ---------------------------------------------------------------------------
# 1. data_loaders.py finite-value active_mask guard
# ---------------------------------------------------------------------------


def test_data_loaders_active_mask_masks_interior_nans(tmp_path: Path) -> None:
    """Isolated interior NaNs are masked inactive on non-CASH; CASH stays active."""
    dates = _dates("2024-01-02", periods=20)
    aapl = _smooth(len(dates), 180.0, seed=1)
    aapl[10] = np.nan  # isolated interior NaN
    df = pd.DataFrame(
        {"AAPL": aapl, "MSFT": _smooth(len(dates), 350.0, seed=2), "CASH": np.ones(len(dates))},
        index=dates,
    )
    sym_dir = tmp_path / "symbols"
    sym_dir.mkdir()
    syms_file = sym_dir / "SP500_Symbols.txt"
    syms_file.write_text("AAPL\nMSFT\n", encoding="utf-8")
    hdf_path = sym_dir / "SP500_Symbols_.hdf5"
    _write_hdf(hdf_path, df)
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

    adj, symbols, _, active_mask = load_quotes_for_analysis(
        str(syms_file), str(cfg_path), verbose=False, include_active_mask=True
    )
    aapl_idx = symbols.index("AAPL")
    cash_idx = symbols.index("CASH")
    assert active_mask[aapl_idx, 10] == False  # noqa: E712
    assert active_mask[aapl_idx, 9] == True  # noqa: E712
    assert bool(np.all(active_mask[cash_idx, :])) is True


# ---------------------------------------------------------------------------
# 2. loadQuotes_fromHDF fail-closed on existing corrupt store
# ---------------------------------------------------------------------------


def test_load_quotes_from_hdf_fails_closed_on_existing_corrupt_store(
    tmp_path: Path,
) -> None:
    """Existing corrupt HDF5 raises instead of calling createHDF()."""
    sym_dir = tmp_path / "symbols"
    sym_dir.mkdir()
    syms_file = sym_dir / "SP500_Symbols.txt"
    syms_file.write_text("AAPL\n", encoding="utf-8")
    hdf_path = sym_dir / "SP500_Symbols_.hdf5"
    hdf_path.write_bytes(b"corrupt-not-an-hdf5-file")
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

    with mock.patch("functions.UpdateSymbols_inHDF5.createHDF") as m_create:
        with pytest.raises(Exception):
            loadQuotes_fromHDF(str(syms_file), str(cfg_path))
        m_create.assert_not_called()


# ---------------------------------------------------------------------------
# 3. UpdateHDF_yf incremental update hardening
# ---------------------------------------------------------------------------


def test_update_hdf_yf_skips_non_constituent_cleaning_and_nans_fresh_dates() -> None:
    """Non-constituent history is untouched; fresh dates are NaN-ed."""
    all_dates = _dates("2024-01-02", periods=15)
    old_dates = all_dates[:12]
    new_dates = all_dates[10:]

    aapl_all = _smooth(len(all_dates), 180.0, seed=10)
    removed_old = _smooth(len(old_dates), 50.0, seed=11)
    # Give removed symbol an intentional sharp move + trailing NaN that
    # cleanspikes/interpolate would corrupt if not skipped.
    removed_old[5] = removed_old[4] * 2.5
    removed_old[10:] = np.nan

    quote = pd.DataFrame(
        {"AAPL": aapl_all[:12], "OLDCO": removed_old, "CASH": np.ones(12)},
        index=old_dates,
    )
    quoteupdate = pd.DataFrame(
        {"AAPL": aapl_all[10:]},
        index=new_dates,
    )

    updated = _apply_protected_incremental_update(
        quote=quote,
        quoteupdate=quoteupdate,
        current_index_set={"AAPL"},
        registry_df=empty_repaired_windows_df(),
        end_date_str=all_dates[-1],
    )
    # OLDCO historical values preserved verbatim (including sharp move & NaNs)
    np.testing.assert_allclose(
        updated.loc[old_dates[:10], "OLDCO"].values, removed_old[:10]
    )
    assert updated.loc[old_dates[10:], "OLDCO"].isna().all()
    # Newly appended dates for OLDCO are NaN
    assert updated.loc[all_dates[12:], "OLDCO"].isna().all()


def test_update_hdf_yf_protects_overlap_and_detects_1e4_basis_shift() -> None:
    """Preserves protected overlap when basis matches; refreshes on >1e-4 shift."""
    all_dates = _dates("2024-01-02", periods=15)
    old_dates = all_dates[:12]
    new_dates = all_dates[9:]

    aapl_old = _smooth(len(all_dates), 180.0, seed=20)
    reg = pd.DataFrame(
        [
            {
                "symbol": "AAPL",
                "start_date": old_dates[9],
                "end_date": old_dates[11],
                "source": "tier1_direct:AAPL",
                "repaired_at": "2026-12-01T18:00:00Z",
            }
        ],
        columns=REPAIRED_WINDOWS_COLUMNS,
    )

    # Case A: basis matches (<= 1e-4), but overlap has a tiny 5e-5 perturbation.
    quote = pd.DataFrame(
        {"AAPL": aapl_old[:12], "CASH": np.ones(12)}, index=old_dates
    )
    q_upd_same = pd.DataFrame(
        {"AAPL": aapl_old[9:] * 1.00005}, index=new_dates
    )
    updated_same = _apply_protected_incremental_update(
        quote=quote,
        quoteupdate=q_upd_same,
        current_index_set={"AAPL"},
        registry_df=reg,
        end_date_str=all_dates[-1],
    )
    # Protected overlap cells preserved verbatim from quote
    np.testing.assert_allclose(
        updated_same.loc[old_dates[9:12], "AAPL"].values, aapl_old[9:12]
    )

    # Case B: small 0.2% dividend shifts Yahoo basis (> 1e-4) -> full refresh!
    aapl_new_basis = aapl_old * 0.998
    q_upd_shift = pd.DataFrame({"AAPL": aapl_new_basis[9:]}, index=new_dates)
    fetcher = mock.MagicMock(
        return_value={"AAPL": pd.Series(aapl_new_basis, index=all_dates)}
    )
    updated_shift = _apply_protected_incremental_update(
        quote=quote,
        quoteupdate=q_upd_shift,
        current_index_set={"AAPL"},
        registry_df=reg,
        end_date_str=all_dates[-1],
        full_refresh_fetcher=fetcher,
    )
    fetcher.assert_called_once()
    np.testing.assert_allclose(
        updated_shift["AAPL"].values, aapl_new_basis, rtol=1e-6
    )

    # Case C: basis shift but full refresh returns empty -> fail closed!
    with pytest.raises(RuntimeError, match="full-column refresh returned no data"):
        _apply_protected_incremental_update(
            quote=quote,
            quoteupdate=q_upd_shift,
            current_index_set={"AAPL"},
            registry_df=reg,
            end_date_str=all_dates[-1],
            full_refresh_fetcher=lambda *a, **kw: {},
        )


# ---------------------------------------------------------------------------
# 4. clean_quote_data.py protections & lock ordering
# ---------------------------------------------------------------------------


def test_fix_quotes_protections_preserve_non_constituents_and_commit_raw_fresh() -> None:
    """Restores non-constituents verbatim, commits raw fresh, retains registry."""
    assert matplotlib.get_backend().lower() == "agg"

    dates = _dates("2024-01-02", periods=30)
    aapl_raw = _smooth(len(dates), 190.0, seed=30)
    old_nonconst = _smooth(len(dates), 45.0, seed=31)
    old_nonconst[20:] = np.nan

    notupdated = pd.DataFrame(
        {"AAPL": aapl_raw * 1.02, "OLDCO": old_nonconst, "CASH": np.ones(len(dates))},
        index=dates,
    )
    # Simulate cleanspikes/interpolate corrupting AAPL inside [dates[10], dates[14]]
    # and flat-filling OLDCO.
    df_updated = pd.DataFrame(
        {
            "AAPL": aapl_raw.copy(),
            "OLDCO": np.full(len(dates), 999.0),
            "CASH": np.ones(len(dates)),
        },
        index=dates,
    )
    df_updated.loc[dates[10:15], "AAPL"] = 123.45  # post-cleaning corruption

    reg = pd.DataFrame(
        [
            {
                "symbol": "AAPL",
                "start_date": dates[10],
                "end_date": dates[14],
                "source": "tier1_direct:AAPL",
                "repaired_at": "2026-12-01T18:00:00Z",
            }
        ],
        columns=REPAIRED_WINDOWS_COLUMNS,
    )
    raw_fresh = {"AAPL": pd.Series(aapl_raw, index=dates)}

    out_df, out_reg = _apply_fix_quotes_protections(
        df_updated=df_updated,
        notupdated_data=notupdated,
        fresh_symbol_set={"AAPL"},
        raw_fresh_by_symbol=raw_fresh,
        existing_registry=reg,
    )
    # Non-constituent restored verbatim (including trailing NaNs)
    np.testing.assert_allclose(out_df.loc[dates[:20], "OLDCO"].values, old_nonconst[:20])
    assert out_df.loc[dates[20:], "OLDCO"].isna().all()
    # Current constituent committed directly from raw_fresh (not 123.45!)
    np.testing.assert_allclose(out_df.loc[dates[10:15], "AAPL"].values, aapl_raw[10:15])
    # Protection entry retained in registry (not retired)
    assert len(out_reg) == 1
    assert out_reg.iloc[0]["symbol"] == "AAPL"


def test_fix_quotes_protections_restitch_bad_raw_fresh_or_abort_fail_closed() -> None:
    """Re-stitches bad raw fresh window with dual seams; aborts if stitch fails."""
    dates = _dates("2024-01-02", periods=60)
    true_px = _smooth(len(dates), 100.0, seed=40)
    # New basis is 0.5x (e.g., 2:1 split), with NaN gap in raw_fresh at 35..38.
    raw_fresh_vals = true_px * 0.5
    raw_fresh_vals[35:39] = np.nan

    notupdated = pd.DataFrame(
        {"AAPL": true_px, "CASH": np.ones(len(dates))}, index=dates
    )
    df_updated = pd.DataFrame(
        {"AAPL": raw_fresh_vals.copy(), "CASH": np.ones(len(dates))}, index=dates
    )
    reg = pd.DataFrame(
        [
            {
                "symbol": "AAPL",
                "start_date": dates[35],
                "end_date": dates[38],
                "source": "tier1_direct:AAPL",
                "repaired_at": "2026-12-01T18:00:00Z",
            }
        ],
        columns=REPAIRED_WINDOWS_COLUMNS,
    )

    out_df, out_reg = _apply_fix_quotes_protections(
        df_updated=df_updated,
        notupdated_data=notupdated,
        fresh_symbol_set={"AAPL"},
        raw_fresh_by_symbol={"AAPL": pd.Series(raw_fresh_vals, index=dates)},
        existing_registry=reg,
    )
    # Re-stitched cleanly onto 0.5x basis!
    np.testing.assert_allclose(
        out_df.loc[dates[35:39], "AAPL"].values, true_px[35:39] * 0.5, rtol=1e-6
    )
    assert out_reg.iloc[0]["source"] == "fix_quotes_restitched"

    # Now break right-seam basis -> must fail closed (raise RuntimeError).
    broken_raw = raw_fresh_vals.copy()
    broken_raw[39:] *= 1.25  # +25% right-seam mismatch
    with pytest.raises(RuntimeError, match="Fail-closed abort"):
        _apply_fix_quotes_protections(
            df_updated=df_updated,
            notupdated_data=notupdated,
            fresh_symbol_set={"AAPL"},
            raw_fresh_by_symbol={"AAPL": pd.Series(broken_raw, index=dates)},
            existing_registry=reg,
        )


def test_fix_quotes_acquires_lock_before_first_read(tmp_path: Path) -> None:
    """fix_quotes acquires the sidecar lock before any HDF5 read."""
    sym_dir = tmp_path / "symbols"
    sym_dir.mkdir()
    syms_file = sym_dir / "SP500_Symbols.txt"
    syms_file.write_text("AAPL\n", encoding="utf-8")
    hdf_path = sym_dir / "SP500_Symbols_.hdf5"
    _write_hdf(
        hdf_path,
        pd.DataFrame({"AAPL": [100.0, 101.0], "CASH": [1.0, 1.0]}, index=["2024-01-02", "2024-01-03"]),
    )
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

    # Simulate another thread holding the lock -> fix_quotes must fail BEFORE
    # calling loadQuotes_fromHDF!
    import threading

    errors: list[Exception] = []
    with (
        acquire_hdf_lock(str(hdf_path)),
        mock.patch.object(clean_quote_data, "loadQuotes_fromHDF") as m_load,
    ):
        def run_fix() -> None:
            try:
                fix_quotes(str(cfg_path), str(tmp_path), stockList="SP500")
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        t = threading.Thread(target=run_fix)
        t.start()
        t.join(timeout=5)
        assert not t.is_alive()
        m_load.assert_not_called()

    assert len(errors) == 1
    assert isinstance(errors[0], HDFLockError)


# ---------------------------------------------------------------------------
# 5. End-to-end round-trip: repair -> UpdateHDF_yf -> fix_quotes -> load
# ---------------------------------------------------------------------------


def test_end_to_end_repair_update_fix_load_preserves_repairs_and_active_mask(
    tmp_path: Path,
) -> None:
    """Full lifecycle preserves repaired windows, registry, and active_mask."""
    all_dates = _dates("2022-04-01", periods=75)
    initial_dates = all_dates[:70]
    fresh_dates = all_dates[68:]

    aapl_true = _smooth(len(all_dates), 150.0, seed=50)
    fb_true = _smooth(len(all_dates), 200.0, seed=51)

    gap_pos = 45
    fb_hdf = fb_true[:70].copy()
    fb_hdf[gap_pos:] = fb_hdf[gap_pos - 1]  # flat_to_end

    sym_dir = tmp_path / "symbols"
    sym_dir.mkdir()
    syms_file = sym_dir / "SP500_Symbols.txt"
    syms_file.write_text("AAPL\n", encoding="utf-8")
    hdf_path = sym_dir / "SP500_Symbols_.hdf5"
    _write_hdf(
        hdf_path,
        pd.DataFrame(
            {"AAPL": aapl_true[:70], "FB": fb_hdf, "CASH": np.ones(70)},
            index=initial_dates,
        ),
    )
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

    # Step 1: Repair FB via verified rename FB -> META
    dec_date = initial_dates[gap_pos - 2]
    scan_csv = tmp_path / "scan.csv"
    pd.DataFrame(
        [
            {
                "date": initial_dates[gap_pos + 4],
                "symbol": "FB",
                "condition": "consecutive repeated returns",
                "decision_date": dec_date,
                "fill_date": initial_dates[gap_pos - 1],
                "consecutive_repeat_count": 5,
            }
        ]
    ).to_csv(scan_csv, index=False)

    res = repair_hdf_quotes(
        hdf5_path=str(hdf_path),
        target_key="SP500_Symbols",
        symbols_file=str(syms_file),
        scan_csv_path=str(scan_csv),
        dry_run=False,
        audit_dir=str(tmp_path / "audit"),
        fetcher=lambda *a, **kw: {"META": pd.Series(fb_true[:70], index=initial_dates)},
    )
    assert res.exit_code == 0
    assert res.repaired_count == 1
    exit_date = res.audit_records[0].exit_date
    exit_pos = all_dates.index(exit_date)

    # Step 2: Subsequent incremental UpdateHDF_yf appends fresh_dates for AAPL
    repaired_df = pd.read_hdf(str(hdf_path), "SP500_Symbols")
    reg_df = read_repaired_windows(str(hdf_path))
    after_update = _apply_protected_incremental_update(
        quote=repaired_df,
        quoteupdate=pd.DataFrame({"AAPL": aapl_true[68:]}, index=fresh_dates),
        current_index_set={"AAPL"},
        registry_df=reg_df,
        end_date_str=all_dates[-1],
    )
    atomic_write_hdf(str(hdf_path), "SP500_Symbols", after_update)

    # Step 3: Subsequent fix_quotes protection pass
    after_fix, out_reg = _apply_fix_quotes_protections(
        df_updated=after_update.assign(FB=999.0),
        notupdated_data=after_update,
        fresh_symbol_set={"AAPL"},
        raw_fresh_by_symbol={"AAPL": pd.Series(aapl_true, index=all_dates)},
        existing_registry=read_repaired_windows(str(hdf_path)),
    )
    atomic_write_hdf(
        str(hdf_path), "SP500_Symbols", after_fix, repaired_windows_df=out_reg
    )

    # Step 4: load_quotes_for_analysis verifies repaired prices & active_mask!
    adj, symbols, _, active_mask = load_quotes_for_analysis(
        str(syms_file), str(cfg_path), verbose=False, include_active_mask=True
    )
    fb_idx = symbols.index("FB")
    # Repaired holding window [gap_pos..exit_pos] survived intact and active!
    np.testing.assert_allclose(
        adj[fb_idx, gap_pos : exit_pos + 1], fb_true[gap_pos : exit_pos + 1], rtol=1e-6
    )
    assert bool(np.all(active_mask[fb_idx, gap_pos : exit_pos + 1])) is True
    # Post-exit dates are NaN -> active_mask is False!
    assert bool(np.all(~active_mask[fb_idx, exit_pos + 1 :])) is True

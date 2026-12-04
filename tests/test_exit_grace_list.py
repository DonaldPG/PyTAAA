"""Offline tests for Increment 2: In-HDF5 Exit-Month Grace List & journal."""

from __future__ import annotations

import json
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from functions.UpdateSymbols_inHDF5 import _apply_protected_incremental_update
from functions.clean_quote_data import _apply_fix_quotes_protections
from functions.data_loaders import load_quotes_for_analysis
from functions.hdf_lock import (
    EXIT_GRACE_COLUMNS,
    atomic_write_hdf,
    clear_pending_removals,
    compute_exit_month_prefix,
    empty_exit_grace_df,
    empty_repaired_windows_df,
    merge_exit_grace,
    read_exit_grace,
    read_pending_removals,
    record_pending_removals,
)
from functions.readSymbols import get_symbols_changes


def _smooth(n: int, base: float = 100.0, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rets = np.clip(rng.normal(0.001, 0.015, size=n), -0.04, 0.04)
    rets[np.abs(rets) < 0.002] = 0.003
    return base * np.cumprod(1.0 + rets)


def test_atomic_write_hdf_commits_and_preserves_exit_grace(
    tmp_path: Path,
) -> None:
    """Commits /_pytaaa_exit_grace atomically and preserves it when omitted."""
    hdf_path = tmp_path / "SP500_Symbols_.hdf5"
    dates = ["2026-03-16", "2026-03-17", "2026-03-18"]
    df1 = pd.DataFrame(
        {"AAPL": [200.0, 201.0, 202.0], "CASH": [1.0, 1.0, 1.0]}, index=dates
    )
    grace = pd.DataFrame(
        [
            {
                "symbol": "OLDCO",
                "removed_date": "2026-03-18",
                "exit_month_prefix": "2026-04-01",
                "status": "active",
            }
        ],
        columns=EXIT_GRACE_COLUMNS,
    )
    atomic_write_hdf(
        str(hdf_path), "SP500_Symbols", df1, exit_grace_df=grace
    )
    pd.testing.assert_frame_equal(read_exit_grace(str(hdf_path)), grace)

    # Subsequent write omitting exit_grace_df preserves it verbatim.
    df2 = df1.copy()
    df2["AAPL"] += 1.0
    atomic_write_hdf(str(hdf_path), "SP500_Symbols", df2)
    pd.testing.assert_frame_equal(read_exit_grace(str(hdf_path)), grace)


def test_exit_grace_durable_journal_merge_reconcile_and_no_reenrollment(
    tmp_path: Path,
) -> None:
    """Journal merges consecutive failures, reconciles files, tombstones hold."""
    sym_dir = tmp_path / "SP500" / "symbols"
    sym_dir.mkdir(parents=True)
    hdf_path = sym_dir / "SP500_Symbols_.hdf5"
    syms_file = sym_dir / "SP500_Symbols.txt"
    cn_file = sym_dir / "SP500_companyNames.txt"

    # Seed initial state: AAPL, OLD1, OLD2
    syms_file.write_text("AAPL\nOLD1\nOLD2\n", encoding="utf-8")
    cn_file.write_text(
        "AAPL;Apple\nOLD1;Old One\nOLD2;Old Two\n", encoding="utf-8"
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

    # 1. Consecutive removals merge under lock without overwriting earlier entry.
    record_pending_removals(
        str(sym_dir), [("OLD1", "2026-03-10")], hdf5_path=str(hdf_path)
    )
    merged = record_pending_removals(
        str(sym_dir),
        [("OLD1", "2026-03-15"), ("OLD2", "2026-03-15")],
        hdf5_path=str(hdf_path),
    )
    assert merged == [("OLD1", "2026-03-10"), ("OLD2", "2026-03-15")]

    # 2. Simulate crash between companyNames.txt and SP500_Symbols.txt:
    # companyNames already dropped OLD2, but SP500_Symbols.txt still has OLD2.
    cn_file.write_text("AAPL;Apple\n", encoding="utf-8")
    syms_file.write_text("AAPL\nOLD2\n", encoding="utf-8")
    with (
        mock.patch(
            "functions.GetParams.get_symbols_file", return_value=str(syms_file)
        ),
        mock.patch(
            "functions.GetParams.get_hdf_store", return_value=str(hdf_path)
        ),
        mock.patch(
            "functions.readSymbols.read_company_names_local",
            return_value=(["AAPL"], ["Apple"]),
        ),
        mock.patch(
            "functions.readSymbols.read_symbols_list_web",
            return_value=(["Apple"], ["AAPL"]),
        ) as m_web,
    ):
        get_symbols_changes(str(cfg_path), verbose=False)
        assert m_web.call_args.kwargs.get("write_files") is False

    # Reconciled SP500_Symbols.txt now matches web list ["AAPL"].
    assert syms_file.read_text(encoding="utf-8").splitlines() == ["AAPL"]

    # 3. Clear committed symbols removes them from journal.
    clear_pending_removals(
        str(sym_dir), {"OLD1", "OLD2"}, hdf5_path=str(hdf_path)
    )
    assert read_pending_removals(str(sym_dir)) == []

    # 4. Retired tombstone prevents re-enrollment on subsequent runs.
    retired = pd.DataFrame(
        [
            {
                "symbol": "OLD1",
                "removed_date": "2026-03-10",
                "exit_month_prefix": "2026-04-01",
                "status": "retired",
            }
        ],
        columns=EXIT_GRACE_COLUMNS,
    )
    after_dup = merge_exit_grace(
        retired, [("OLD1", "2026-04-02")], current_index_set={"AAPL"}
    )
    assert len(after_dup) == 1
    assert after_dup.iloc[0]["status"] == "retired"
    assert after_dup.iloc[0]["removed_date"] == "2026-03-10"


def test_exit_grace_calendar_anchored_rebalance_and_active_mask(
    tmp_path: Path,
) -> None:
    """Calendar-anchored monthsToHold + active through exit_date then NaN/retired."""
    # Verify calendar-anchored schedule matching dailyBacktest.py:330
    assert compute_exit_month_prefix("2026-02-15", months_to_hold=1) == "2026-03-01"
    assert compute_exit_month_prefix("2026-02-15", months_to_hold=2) == "2026-03-01"
    assert compute_exit_month_prefix("2026-01-15", months_to_hold=2) == "2026-03-01"
    assert compute_exit_month_prefix("2026-02-15", months_to_hold=3) == "2026-04-01"
    assert compute_exit_month_prefix("2026-12-10", months_to_hold=1) == "2027-01-01"

    # Simulate March removal -> exit_month_prefix = 2026-04-01.
    all_dates = [
        d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-03-02", periods=30)
    ]
    pre_dates = [d for d in all_dates if d <= "2026-03-20"]
    mid_dates = [d for d in all_dates if "2026-03-16" <= d <= "2026-03-31"]
    post_dates = [d for d in all_dates if d >= "2026-03-25"]
    exit_date = min(d for d in all_dates if d >= "2026-04-01")

    aapl = _smooth(len(all_dates), 200.0, seed=10)
    oldco = _smooth(len(all_dates), 50.0, seed=11)
    idx_map = {d: i for i, d in enumerate(all_dates)}

    quote = pd.DataFrame(
        {
            "AAPL": [aapl[idx_map[d]] for d in pre_dates],
            "OLDCO": [oldco[idx_map[d]] for d in pre_dates],
            "CASH": np.ones(len(pre_dates)),
        },
        index=pre_dates,
    )
    grace = merge_exit_grace(
        empty_exit_grace_df(),
        [("OLDCO", "2026-03-18")],
        current_index_set={"AAPL"},
        months_to_hold=1,
    )

    # Phase 1: Still in March (before 2026-04-01) -> OLDCO stays populated & active.
    upd_mid = pd.DataFrame(
        {
            "AAPL": [aapl[idx_map[d]] for d in mid_dates],
            "OLDCO": [oldco[idx_map[d]] for d in mid_dates],
        },
        index=mid_dates,
    )
    q1, g1 = _apply_protected_incremental_update(
        quote=quote,
        quoteupdate=upd_mid,
        current_index_set={"AAPL"},
        registry_df=empty_repaired_windows_df(),
        end_date_str=mid_dates[-1],
        exit_grace_df=grace,
        return_grace=True,
    )
    assert g1.iloc[0]["status"] == "active"
    assert q1.loc["2026-03-31", "OLDCO"] > 0.0

    # Phase 2: Crosses exit_date (2026-04-01) -> keeps <= exit_date, NaNs > exit_date, retires!
    upd_post = pd.DataFrame(
        {
            "AAPL": [aapl[idx_map[d]] for d in post_dates],
            "OLDCO": [oldco[idx_map[d]] for d in post_dates],
        },
        index=post_dates,
    )
    q2, g2 = _apply_protected_incremental_update(
        quote=q1,
        quoteupdate=upd_post,
        current_index_set={"AAPL"},
        registry_df=empty_repaired_windows_df(),
        end_date_str=post_dates[-1],
        exit_grace_df=g1,
        return_grace=True,
    )
    assert g2.iloc[0]["status"] == "retired"
    assert np.isfinite(q2.loc[exit_date, "OLDCO"])
    assert q2.loc[q2.index > exit_date, "OLDCO"].isna().all()

    # Verify load_quotes_for_analysis active_mask marks OLDCO inactive after exit_date
    sym_dir = tmp_path / "symbols"
    sym_dir.mkdir()
    syms_file = sym_dir / "SP500_Symbols.txt"
    syms_file.write_text("AAPL\n", encoding="utf-8")
    hdf_path = sym_dir / "SP500_Symbols_.hdf5"
    atomic_write_hdf(str(hdf_path), "SP500_Symbols", q2, exit_grace_df=g2)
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
    _, syms, dates_arr, active_mask = load_quotes_for_analysis(
        str(syms_file), str(cfg_path), verbose=False, include_active_mask=True
    )
    old_idx = syms.index("OLDCO")
    exit_pos = [str(d) for d in dates_arr].index(exit_date)
    assert bool(active_mask[old_idx, exit_pos]) is True
    assert bool(np.all(~active_mask[old_idx, exit_pos + 1 :])) is True


def test_exit_grace_basis_shift_and_yahoo_404_isolation() -> None:
    """Grace dividend triggers refresh; 404/all-NaN never fails daily update."""
    all_dates = [
        d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-03-02", periods=20)
    ]
    old_dates = all_dates[:14]
    new_dates = all_dates[10:]

    aapl = _smooth(len(all_dates), 200.0, seed=20)
    div_sym = _smooth(len(all_dates), 80.0, seed=21)
    dead_sym = _smooth(len(old_dates), 30.0, seed=22)

    quote = pd.DataFrame(
        {
            "AAPL": aapl[:14],
            "DIVG": div_sym[:14],
            "DEADG": dead_sym,
            "CASH": np.ones(14),
        },
        index=old_dates,
    )
    grace = merge_exit_grace(
        empty_exit_grace_df(),
        [("DIVG", "2026-03-16"), ("DEADG", "2026-03-16")],
        current_index_set={"AAPL"},
    )
    # DIVG shifts by 0.5% (> 1e-4); DEADG returns all-NaN (delisted 404).
    div_shifted = div_sym * 0.995
    quoteupdate = pd.DataFrame(
        {
            "AAPL": aapl[10:],
            "DIVG": div_shifted[10:],
            "DEADG": np.full(len(new_dates), np.nan),
        },
        index=new_dates,
    )
    fetcher = mock.MagicMock(
        return_value={"DIVG": pd.Series(div_shifted, index=all_dates)}
    )

    q_out, g_out = _apply_protected_incremental_update(
        quote=quote,
        quoteupdate=quoteupdate,
        current_index_set={"AAPL"},
        registry_df=empty_repaired_windows_df(),
        end_date_str=all_dates[-1],
        full_refresh_fetcher=fetcher,
        exit_grace_df=grace,
        return_grace=True,
    )
    fetcher.assert_called_once()
    np.testing.assert_allclose(q_out["DIVG"].values, div_shifted, rtol=1e-6)
    # DEADG preserved stored history and left fresh dates NaN without failing!
    np.testing.assert_allclose(q_out.loc[old_dates, "DEADG"].values, dead_sym)
    assert q_out.loc[all_dates[14:], "DEADG"].isna().all()
    assert set(g_out["status"]) == {"active"}

    # Full-mode parity in _apply_fix_quotes_protections: DEADG 404 restored!
    out_df, _, out_g = _apply_fix_quotes_protections(
        df_updated=q_out.assign(DEADG=np.nan),
        notupdated_data=quote,
        fresh_symbol_set={"AAPL", "DIVG", "DEADG"},
        raw_fresh_by_symbol={
            "AAPL": pd.Series(aapl, index=all_dates),
            "DIVG": pd.Series(div_shifted, index=all_dates),
            "DEADG": pd.Series(np.full(len(all_dates), np.nan), index=all_dates),
        },
        existing_registry=empty_repaired_windows_df(),
        exit_grace_df=grace,
        current_index_set={"AAPL"},
        return_grace=True,
    )
    np.testing.assert_allclose(out_df.loc[old_dates, "DEADG"].values, dead_sym)
    assert out_df.loc[all_dates[14:], "DEADG"].isna().all()


def test_exit_grace_readded_and_duplicate_removal_edge_cases() -> None:
    """Re-adding clears grace row; duplicate removal keeps original date."""
    g1 = merge_exit_grace(
        empty_exit_grace_df(),
        [("X", "2026-03-10")],
        current_index_set={"AAPL"},
    )
    # Duplicate removal keeps earliest removed_date.
    g2 = merge_exit_grace(
        g1, [("X", "2026-03-20")], current_index_set={"AAPL"}
    )
    assert len(g2) == 1
    assert g2.iloc[0]["removed_date"] == "2026-03-10"

    # Re-adding X to current_index_set clears it immediately.
    g3 = merge_exit_grace(g2, [], current_index_set={"AAPL", "X"})
    assert g3.empty

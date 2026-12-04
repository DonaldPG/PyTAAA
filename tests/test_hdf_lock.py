"""Unit tests for functions/hdf_lock.py (Increment 1).

Covers:
- Thread-owner-aware reentrant locking and multi-thread contention
- POSIX os.fork() child contention and os.register_at_fork mutex reset
- Pre-update HDF5 backup policy (4-week freshness check, 6-month prune)
- Single-transaction atomic commit of target key + repaired registry
- Crash-before-swap rollback and temp cleanup
- Type-aware multi-key preservation (DataFrame, table, Series)
- Fail-closed rejection of raw non-pandas PyTables nodes
- External modification detection via (st_mtime_ns, st_size)
"""

from __future__ import annotations

import datetime
import os
import threading
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest
import tables

from functions.hdf_lock import (
    BACKUP_TIMESTAMP_FMT,
    HDFExternalModificationError,
    HDFLockError,
    HDFUnsupportedNodeError,
    REPAIRED_WINDOWS_COLUMNS,
    REPAIRED_WINDOWS_KEY,
    acquire_hdf_lock,
    atomic_write_hdf,
    ensure_hdf_backup,
    merge_repaired_windows,
    read_repaired_windows,
)


def _sample_quotes_df(offset: float = 0.0) -> pd.DataFrame:
    """Create a small string-indexed quote DataFrame matching SP500 schema."""
    dates = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
    return pd.DataFrame(
        {
            "AAPL": [185.0 + offset, 186.0 + offset, 184.5 + offset, 187.0 + offset],
            "MSFT": [370.0 + offset, 372.0 + offset, 371.0 + offset, 375.0 + offset],
            "CASH": [1.0, 1.0, 1.0, 1.0],
        },
        index=dates,
    )


def _sample_registry_df(symbol: str = "AAPL") -> pd.DataFrame:
    """Create a minimal repaired-windows registry DataFrame."""
    return pd.DataFrame(
        [
            {
                "symbol": symbol,
                "start_date": "2024-01-03",
                "end_date": "2024-01-05",
                "source": "yahoo_direct",
                "repaired_at": "2026-12-01T18:00:00Z",
            }
        ],
        columns=REPAIRED_WINDOWS_COLUMNS,
    )


def _write_initial_hdf(hdf_path: Path, df: pd.DataFrame) -> None:
    """Write a baseline SP500_Symbols HDF5 file."""
    with pd.HDFStore(
        str(hdf_path), mode="w", complevel=5, complib="blosc"
    ) as store:
        store.put("SP500_Symbols", df, format="fixed")


# ---------------------------------------------------------------------------
# Locking tests (reentrancy, multi-thread, fork + at_fork)
# ---------------------------------------------------------------------------


def test_lock_same_thread_reentrant_and_releases_cleanly(tmp_path: Path) -> None:
    """Same thread may reenter acquire_hdf_lock (including mixed case on macOS)."""
    hdf_path = tmp_path / "Naz100_Symbols_.hdf5"
    hdf_path_lower = tmp_path / "Naz100_symbols_.hdf5"
    with acquire_hdf_lock(str(hdf_path)) as lock_outer:
        with acquire_hdf_lock(str(hdf_path)) as lock_inner:
            assert lock_outer == lock_inner
            assert Path(lock_outer).exists()
        # Case-variant path on macOS APFS must reenter rather than self-collide.
        with acquire_hdf_lock(str(hdf_path_lower)):
            pass
    # After full exit, another acquisition succeeds cleanly.
    with acquire_hdf_lock(str(hdf_path)) as lock_again:
        assert lock_again == lock_outer


def test_lock_multithread_contention_fails_fast(tmp_path: Path) -> None:
    """A second thread in the same process fails fast with HDFLockError."""
    hdf_path = tmp_path / "SP500_Symbols_.hdf5"
    errors: list[Exception] = []

    def contender() -> None:
        try:
            with acquire_hdf_lock(str(hdf_path)):
                pass
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    with acquire_hdf_lock(str(hdf_path)):
        t = threading.Thread(target=contender)
        t.start()
        t.join(timeout=5)
        assert not t.is_alive()

    assert len(errors) == 1
    assert isinstance(errors[0], HDFLockError)

    # Once released, a new thread acquires without error.
    errors.clear()
    t2 = threading.Thread(target=contender)
    t2.start()
    t2.join(timeout=5)
    assert not t2.is_alive()
    assert errors == []


@pytest.mark.skipif(not hasattr(os, "fork"), reason="POSIX fork required")
def test_lock_fork_child_resets_state_and_fails_fast(tmp_path: Path) -> None:
    """Forked child resets lock state via at_fork and fails on held lock."""
    hdf_path = tmp_path / "SP500_Symbols_.hdf5"

    with acquire_hdf_lock(str(hdf_path)):
        pid = os.fork()
        if pid == 0:
            # Child must NOT inherit reentrancy or deadlock; must get HDFLockError.
            try:
                with acquire_hdf_lock(str(hdf_path)):
                    os._exit(2)
            except HDFLockError:
                os._exit(0)
            except Exception:  # noqa: BLE001
                os._exit(3)
        _, status = os.waitpid(pid, 0)
        assert os.WIFEXITED(status)
        assert os.WEXITSTATUS(status) == 0


# ---------------------------------------------------------------------------
# Backup retention tests (4-week freshness check, 6-month prune)
# ---------------------------------------------------------------------------


def test_backup_created_when_missing_and_reused_within_4_weeks(
    tmp_path: Path,
) -> None:
    """Creates backup when none exists; skips duplicate within 4 weeks."""
    hdf_path = tmp_path / "SP500_Symbols_.hdf5"
    _write_initial_hdf(hdf_path, _sample_quotes_df())
    t0 = datetime.datetime(2026, 12, 1, 12, 0, 0, tzinfo=datetime.timezone.utc)

    res1 = ensure_hdf_backup(str(hdf_path), now=t0)
    assert res1.created_backup_path is not None
    assert Path(res1.created_backup_path).exists()
    assert Path(res1.created_backup_path).parent == tmp_path / "backups"
    assert res1.pruned_paths == []

    # 10 days later (< 28 days): should reuse existing backup, no new copy.
    t10 = t0 + datetime.timedelta(days=10)
    res2 = ensure_hdf_backup(str(hdf_path), now=t10)
    assert res2.created_backup_path is None
    assert res2.recent_backup_path == res1.created_backup_path
    assert res2.pruned_paths == []


def test_backup_created_after_4_weeks_and_pruned_after_6_months(
    tmp_path: Path,
) -> None:
    """Creates new backup if > 4 weeks old; deletes backups > 6 months old."""
    hdf_path = tmp_path / "SP500_Symbols_.hdf5"
    _write_initial_hdf(hdf_path, _sample_quotes_df())
    backup_dir = tmp_path / "backups"
    backup_dir.mkdir()

    now = datetime.datetime(2026, 12, 1, 12, 0, 0, tzinfo=datetime.timezone.utc)
    # Seed 35-day-old (>4w, <6m), 90-day-old (<6m), 200-day-old (>6m),
    # and an unrelated file that must never be touched.
    ts_35 = (now - datetime.timedelta(days=35)).strftime(BACKUP_TIMESTAMP_FMT)
    ts_90 = (now - datetime.timedelta(days=90)).strftime(BACKUP_TIMESTAMP_FMT)
    ts_200 = (now - datetime.timedelta(days=200)).strftime(BACKUP_TIMESTAMP_FMT)

    bak_35 = backup_dir / f"{hdf_path.name}.bak.{ts_35}"
    bak_90 = backup_dir / f"{hdf_path.name}.bak.{ts_90}"
    bak_200 = backup_dir / f"{hdf_path.name}.bak.{ts_200}"
    unrelated = backup_dir / "notes.txt"
    for p in (bak_35, bak_90, bak_200, unrelated):
        p.write_text("placeholder", encoding="utf-8")

    res = ensure_hdf_backup(str(hdf_path), now=now)

    assert res.created_backup_path is not None
    assert Path(res.created_backup_path).exists()
    assert res.pruned_paths == [str(bak_200)]
    assert not bak_200.exists()
    assert bak_35.exists()
    assert bak_90.exists()
    assert unrelated.exists()


# ---------------------------------------------------------------------------
# Atomic write, registry, crash rollback, multi-key, and PyTables node tests
# ---------------------------------------------------------------------------


def test_single_transaction_commit_and_crash_before_swap(
    tmp_path: Path,
) -> None:
    """Commits target + registry atomically; crash before swap leaves disk clean."""
    hdf_path = tmp_path / "SP500_Symbols_.hdf5"
    df_orig = _sample_quotes_df(offset=0.0)
    df_new = _sample_quotes_df(offset=5.0)
    reg_df = _sample_registry_df("AAPL")
    _write_initial_hdf(hdf_path, df_orig)

    # Simulate crash right at the final HDF5 os.replace (after backup succeeds):
    # original HDF5 must remain untouched and temp file must be cleaned up.
    real_replace = os.replace

    def fail_on_final_swap(src: str, dst: str) -> None:
        if os.path.abspath(dst) == os.path.abspath(str(hdf_path)):
            raise OSError("boom")
        real_replace(src, dst)

    with mock.patch("functions.hdf_lock.os.replace", side_effect=fail_on_final_swap):
        with pytest.raises(OSError, match="boom"):
            atomic_write_hdf(
                str(hdf_path),
                "SP500_Symbols",
                df_new,
                repaired_windows_df=reg_df,
            )

    # Temp file cleaned up, original data intact, no registry written.
    assert not list(tmp_path.glob("*.tmp.*"))
    pd.testing.assert_frame_equal(
        pd.read_hdf(str(hdf_path), "SP500_Symbols"), df_orig
    )
    assert read_repaired_windows(str(hdf_path)).empty

    # Real commit succeeds and writes both keys + creates pre-update backup.
    result = atomic_write_hdf(
        str(hdf_path),
        "SP500_Symbols",
        df_new,
        repaired_windows_df=reg_df,
    )
    assert result.wrote_registry is True
    assert result.backup_result is not None
    assert result.backup_result.recent_backup_path is not None
    pd.testing.assert_frame_equal(
        pd.read_hdf(str(hdf_path), "SP500_Symbols"), df_new
    )
    pd.testing.assert_frame_equal(read_repaired_windows(str(hdf_path)), reg_df)


def test_multikey_preserves_dataframe_table_series_and_rejects_raw_node(
    tmp_path: Path,
) -> None:
    """Preserves extra DataFrame/table/Series keys; fails closed on raw node."""
    hdf_path = tmp_path / "SP500_Symbols_.hdf5"
    df_orig = _sample_quotes_df(offset=0.0)
    df_new = _sample_quotes_df(offset=2.0)
    extra_table = pd.DataFrame({"x": [1, 2, 3], "y": ["a", "b", "c"]})
    extra_series = pd.Series([10.5, 20.5], index=["2024-01-02", "2024-01-03"])

    with pd.HDFStore(str(hdf_path), mode="w") as store:
        store.put("SP500_Symbols", df_orig, format="fixed")
        store.put("extra_table", extra_table, format="table")
        store.put("extra_series", extra_series, format="fixed")

    res = atomic_write_hdf(str(hdf_path), "SP500_Symbols", df_new)
    assert set(res.preserved_keys) == {"extra_table", "extra_series"}

    with pd.HDFStore(str(hdf_path), mode="r") as store:
        pd.testing.assert_frame_equal(store.get("SP500_Symbols"), df_new)
        pd.testing.assert_frame_equal(store.get("extra_table"), extra_table)
        pd.testing.assert_series_equal(store.get("extra_series"), extra_series)
        assert store.get_storer("extra_table").is_table is True
        assert store.get_storer("extra_series").is_table is False

    # Inject a raw non-pandas PyTables Array node at root and verify fail-closed.
    with tables.open_file(str(hdf_path), mode="a") as h5f:
        h5f.create_array(h5f.root, "raw_non_pandas_array", np.array([1, 2, 3]))

    with pytest.raises(HDFUnsupportedNodeError, match="raw_non_pandas_array"):
        atomic_write_hdf(str(hdf_path), "SP500_Symbols", _sample_quotes_df(9.0))


def test_external_modification_guard_aborts_write(tmp_path: Path) -> None:
    """Raises HDFExternalModificationError if expected_stat does not match."""
    hdf_path = tmp_path / "SP500_Symbols_.hdf5"
    _write_initial_hdf(hdf_path, _sample_quotes_df(0.0))
    stale_stat = (0, 0)

    with pytest.raises(HDFExternalModificationError):
        atomic_write_hdf(
            str(hdf_path),
            "SP500_Symbols",
            _sample_quotes_df(1.0),
            expected_stat=stale_stat,
        )


def test_merge_repaired_windows_retains_and_deduplicates() -> None:
    """Merging retains existing windows and updates matching keys cleanly."""
    reg1 = _sample_registry_df("AAPL")
    reg2 = pd.DataFrame(
        [
            {
                "symbol": "AAPL",
                "start_date": "2024-01-03",
                "end_date": "2024-01-05",
                "source": "yahoo_direct_v2",
                "repaired_at": "2026-12-01T19:00:00Z",
            },
            {
                "symbol": "FB",
                "start_date": "2022-06-09",
                "end_date": "2022-07-01",
                "source": "yahoo_rename:META",
                "repaired_at": "2026-12-01T19:00:00Z",
            },
        ],
        columns=REPAIRED_WINDOWS_COLUMNS,
    )
    merged = merge_repaired_windows(reg1, reg2)
    assert len(merged) == 2
    assert set(merged["symbol"]) == {"AAPL", "FB"}
    aapl_row = merged[merged["symbol"] == "AAPL"].iloc[0]
    assert aapl_row["source"] == "yahoo_direct_v2"

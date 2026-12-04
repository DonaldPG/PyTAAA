"""HDF5 sidecar locking, backup retention, and atomic multi-key writes.

Provides:
- Thread-owner-aware, fork-safe reentrant file locking on a stable
  sidecar path (``<hdf5_path>.lock``) using ``fcntl.flock``.
- Pre-update HDF5 backup management (4-week freshness check and
  6-month pruning inside a dedicated ``backups/`` subfolder).
- Single-transaction atomic HDF5 replacement committing both the target
  quote DataFrame and ``/_pytaaa_repaired_windows`` metadata, with full
  PyTables node traversal and type-aware multi-key preservation.
"""

from __future__ import annotations

import contextlib
import dataclasses
import datetime
import fcntl
import json
import os
import re
import shutil
import threading
from typing import Any, Iterator, Optional

import pandas as pd

from functions.logger_config import get_logger

logger = get_logger(__name__, log_file="hdf_lock.log")

REPAIRED_WINDOWS_KEY = "_pytaaa_repaired_windows"
REPAIRED_WINDOWS_COLUMNS = [
    "symbol",
    "start_date",
    "end_date",
    "source",
    "repaired_at",
]
EXIT_GRACE_KEY = "_pytaaa_exit_grace"
EXIT_GRACE_COLUMNS = [
    "symbol",
    "removed_date",
    "exit_month_prefix",
    "status",
]
PENDING_REMOVALS_FILENAME = ".pending_removals.json"
BACKUP_TIMESTAMP_FMT = "%Y%m%dT%H%M%SZ"


class HDFLockError(BlockingIOError):
    """Raised when an HDF5 sidecar lock cannot be acquired."""


class HDFUnsupportedNodeError(ValueError):
    """Raised when an HDF5 store contains unsupported PyTables nodes."""


class HDFExternalModificationError(RuntimeError):
    """Raised when an HDF5 file changes outside the active lock."""


@dataclasses.dataclass
class BackupResult:
    """Summary of pre-update HDF5 backup inspection and retention."""

    backup_dir: str
    recent_backup_path: Optional[str]
    created_backup_path: Optional[str]
    pruned_paths: list[str]


@dataclasses.dataclass
class AtomicWriteResult:
    """Summary of a completed atomic HDF5 write transaction."""

    hdf5_path: str
    target_key: str
    backup_result: Optional[BackupResult]
    preserved_keys: list[str]
    wrote_registry: bool


@dataclasses.dataclass
class _LockState:
    """Internal per-process/per-path reentrant lock tracking record."""

    fd: int
    owner_pid: int
    owner_tid: int
    depth: int


_STATE_MUTEX: threading.Lock = threading.Lock()
_LOCK_STATES: dict[tuple[int, str], _LockState] = {}


def _reset_lock_state_in_child() -> None:
    """Reset mutex and inherited lock descriptors after ``os.fork()``.

    Re-instantiates ``_STATE_MUTEX`` so a child process never deadlocks
    if another thread held the mutex at fork time, closes any inherited
    lock descriptors on a best-effort basis, and clears ``_LOCK_STATES``.
    """
    global _STATE_MUTEX
    _STATE_MUTEX = threading.Lock()
    inherited_states = list(_LOCK_STATES.values())
    _LOCK_STATES.clear()
    for state in inherited_states:
        try:
            os.close(state.fd)
        except OSError:
            pass


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_lock_state_in_child)


def _resolve_lock_path(hdf5_path: str) -> str:
    """Return the stable sidecar lock path for ``hdf5_path``."""
    abs_path = os.path.abspath(hdf5_path)
    parent = os.path.realpath(os.path.dirname(abs_path))
    return os.path.join(parent, f"{os.path.basename(abs_path)}.lock")


def _lock_state_key(pid: int, lock_path: str) -> tuple[int, str]:
    """Return a filesystem-aware lookup key for ``_LOCK_STATES``.

    Uses ``os.path.normcase`` (and lowercase on macOS Darwin APFS/HFS+
    case-insensitive volumes) so paths differing only in letter case
    (e.g. ``Naz100_symbols_.hdf5.lock`` vs ``Naz100_Symbols_.hdf5.lock``)
    reenter cleanly on the same thread instead of colliding on ``flock``.
    """
    norm = os.path.normcase(lock_path)
    if os.uname().sysname == "Darwin":
        norm = norm.lower()
    return (pid, norm)


@contextlib.contextmanager
def acquire_hdf_lock(hdf5_path: str) -> Iterator[str]:
    """Acquire a thread-owner-aware, fork-safe reentrant HDF5 lock.

    Uses a stable sidecar file ``<hdf5_path>.lock`` so atomic
    ``os.replace`` on the HDF5 file never invalidates the locked inode.

    - Same thread in the same process may re-enter (increments depth).
    - Another thread in the same process fails fast with
      :class:`HDFLockError`.
    - Another process (including a forked child) fails fast with
      :class:`HDFLockError` via non-blocking ``fcntl.flock``.

    Args:
        hdf5_path: Path to the target HDF5 file.

    Yields:
        Resolved path to the sidecar lock file.

    Raises:
        HDFLockError: If the lock is already held by another thread or
            another process.
    """
    lock_path = _resolve_lock_path(hdf5_path)
    pid = os.getpid()
    tid = threading.get_ident()
    key = _lock_state_key(pid, lock_path)

    parent_dir = os.path.dirname(lock_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    with _STATE_MUTEX:
        # Clean up any stale entries from a different PID (safety net).
        stale_keys = [
            k for k, st in _LOCK_STATES.items()
            if k[1] == key[1] and st.owner_pid != pid
        ]
        for stale_key in stale_keys:
            stale_state = _LOCK_STATES.pop(stale_key)
            try:
                os.close(stale_state.fd)
            except OSError:
                pass

        existing = _LOCK_STATES.get(key)
        if existing is not None:
            if existing.owner_tid != tid:
                raise HDFLockError(
                    f"HDF5 lock {lock_path} is held by another thread "
                    f"(owner_tid={existing.owner_tid}, current_tid={tid})."
                )
            existing.depth += 1
            reentered = True
        else:
            fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                os.close(fd)
                raise HDFLockError(
                    f"HDF5 lock {lock_path} is held by another process."
                ) from exc
            except OSError as exc:
                os.close(fd)
                raise HDFLockError(
                    f"Failed to acquire HDF5 lock {lock_path}: {exc}"
                ) from exc
            _LOCK_STATES[key] = _LockState(
                fd=fd, owner_pid=pid, owner_tid=tid, depth=1
            )
            reentered = False

    try:
        yield lock_path
    finally:
        with _STATE_MUTEX:
            state = _LOCK_STATES.get(key)
            if state is not None and state.owner_tid == tid:
                state.depth -= 1
                if state.depth <= 0:
                    _LOCK_STATES.pop(key, None)
                    try:
                        fcntl.flock(state.fd, fcntl.LOCK_UN)
                    finally:
                        os.close(state.fd)
            elif not reentered:
                logger.warning(
                    "Lock state missing during release for %s", lock_path
                )


def _normalize_key(key: str) -> str:
    """Return HDF5 key without leading slash."""
    return key.lstrip("/")


def _parse_backup_timestamp(
    filename: str, base_name: str
) -> Optional[datetime.datetime]:
    """Parse UTC timestamp from a managed backup filename, or None."""
    pattern = rf"^{re.escape(base_name)}\.bak\.(\d{{8}}T\d{{6}}Z)$"
    match = re.match(pattern, filename)
    if not match:
        return None
    try:
        return datetime.datetime.strptime(
            match.group(1), BACKUP_TIMESTAMP_FMT
        ).replace(tzinfo=datetime.timezone.utc)
    except ValueError:
        return None


def ensure_hdf_backup(
    hdf5_path: str,
    backup_subdir: str = "backups",
    max_age_days: int = 28,
    prune_older_than_days: int = 180,
    now: Optional[datetime.datetime] = None,
) -> BackupResult:
    """Ensure a recent HDF5 backup exists and prune expired backups.

    Checks ``<hdf5_dir>/<backup_subdir>/`` for managed backups matching
    ``<hdf5_basename>.bak.<YYYYMMDDTHHMMSSZ>``:
    - Any managed backup older than ``prune_older_than_days`` (default
      180 days / 6 months) is deleted.
    - If no managed backup exists within ``max_age_days`` (default 28
      days / 4 weeks) and ``hdf5_path`` exists, copies ``hdf5_path``
      atomically into a new timestamped backup inside the subfolder.

    Args:
        hdf5_path: Path to the HDF5 file to back up.
        backup_subdir: Subfolder name inside the HDF5 file's directory.
        max_age_days: Maximum backup age in days before creating a new
            backup (default 28 days = 4 weeks).
        prune_older_than_days: Age threshold in days beyond which old
            managed backups are deleted (default 180 days = 6 months).
        now: Optional UTC datetime override for deterministic testing.

    Returns:
        A :class:`BackupResult` describing recent, created, and pruned
        backups.
    """
    abs_hdf = os.path.abspath(hdf5_path)
    hdf_dir = os.path.dirname(abs_hdf)
    base_name = os.path.basename(abs_hdf)
    backup_dir = os.path.join(hdf_dir, backup_subdir)

    if now is None:
        now_utc = datetime.datetime.now(datetime.timezone.utc)
    elif now.tzinfo is None:
        now_utc = now.replace(tzinfo=datetime.timezone.utc)
    else:
        now_utc = now.astimezone(datetime.timezone.utc)

    fresh_cutoff = now_utc - datetime.timedelta(days=max_age_days)
    prune_cutoff = now_utc - datetime.timedelta(days=prune_older_than_days)

    pruned_paths: list[str] = []
    recent_candidates: list[tuple[datetime.datetime, str]] = []

    if os.path.isdir(backup_dir):
        for entry in sorted(os.listdir(backup_dir)):
            ts = _parse_backup_timestamp(entry, base_name)
            if ts is None:
                continue
            full_path = os.path.join(backup_dir, entry)
            if not os.path.isfile(full_path):
                continue
            if ts < prune_cutoff:
                os.remove(full_path)
                pruned_paths.append(full_path)
                logger.info("Pruned expired HDF5 backup: %s", full_path)
            elif ts >= fresh_cutoff:
                recent_candidates.append((ts, full_path))

    recent_backup_path: Optional[str] = None
    if recent_candidates:
        recent_candidates.sort(key=lambda item: item[0], reverse=True)
        recent_backup_path = recent_candidates[0][1]

    created_backup_path: Optional[str] = None
    if recent_backup_path is None and os.path.exists(abs_hdf):
        os.makedirs(backup_dir, exist_ok=True)
        ts_str = now_utc.strftime(BACKUP_TIMESTAMP_FMT)
        dest_path = os.path.join(backup_dir, f"{base_name}.bak.{ts_str}")
        tmp_backup = f"{dest_path}.tmp.{os.getpid()}"
        try:
            shutil.copy2(abs_hdf, tmp_backup)
            os.replace(tmp_backup, dest_path)
        except Exception:
            if os.path.exists(tmp_backup):
                os.remove(tmp_backup)
            raise
        created_backup_path = dest_path
        recent_backup_path = dest_path
        logger.info("Created HDF5 backup: %s", dest_path)

    return BackupResult(
        backup_dir=backup_dir,
        recent_backup_path=recent_backup_path,
        created_backup_path=created_backup_path,
        pruned_paths=pruned_paths,
    )


def empty_repaired_windows_df() -> pd.DataFrame:
    """Return an empty repaired-windows registry DataFrame."""
    return pd.DataFrame(columns=REPAIRED_WINDOWS_COLUMNS)


def read_repaired_windows(hdf5_path: str) -> pd.DataFrame:
    """Read ``/_pytaaa_repaired_windows`` from an HDF5 store if present.

    Returns an empty DataFrame with the canonical schema when the file
    or registry key does not exist.
    """
    if not os.path.exists(hdf5_path):
        return empty_repaired_windows_df()
    with pd.HDFStore(hdf5_path, mode="r") as store:
        norm_keys = {_normalize_key(k): k for k in store.keys()}
        if REPAIRED_WINDOWS_KEY not in norm_keys:
            return empty_repaired_windows_df()
        df = store.get(norm_keys[REPAIRED_WINDOWS_KEY])
    if not isinstance(df, pd.DataFrame):
        raise HDFUnsupportedNodeError(
            f"Key {REPAIRED_WINDOWS_KEY} must be a DataFrame, "
            f"got {type(df).__name__}."
        )
    for col in REPAIRED_WINDOWS_COLUMNS:
        if col not in df.columns:
            raise HDFUnsupportedNodeError(
                f"Registry {REPAIRED_WINDOWS_KEY} missing column '{col}'."
            )
    return df[REPAIRED_WINDOWS_COLUMNS].copy()


def merge_repaired_windows(
    existing: pd.DataFrame, additions: pd.DataFrame
) -> pd.DataFrame:
    """Merge repaired-window records while retaining existing entries.

    Deduplicates on ``(symbol, start_date, end_date)`` keeping the
    latest metadata row so protection never silently expires.
    """
    if existing.empty and additions.empty:
        return empty_repaired_windows_df()
    frames = [
        df[REPAIRED_WINDOWS_COLUMNS].copy()
        for df in (existing, additions)
        if not df.empty
    ]
    merged = pd.concat(frames, ignore_index=True)
    for col in REPAIRED_WINDOWS_COLUMNS:
        merged[col] = merged[col].astype(str)
    merged = merged.drop_duplicates(
        subset=["symbol", "start_date", "end_date"], keep="last"
    ).reset_index(drop=True)
    return merged


def empty_exit_grace_df() -> pd.DataFrame:
    """Return an empty exit-grace DataFrame with canonical schema."""
    return pd.DataFrame(columns=EXIT_GRACE_COLUMNS)


def compute_exit_month_prefix(
    removed_date: str, months_to_hold: int = 1
) -> str:
    """Compute next calendar-anchored rebalance month prefix (YYYY-MM-01).

    Matches ``functions/dailyBacktest.py:330`` where scheduled rebalances
    occur on months satisfying ``(month - 1) % months_to_hold == 0``.
    Returns the earliest scheduled rebalance month strictly after
    ``removed_date``'s ``(year, month)``.
    """
    dt = datetime.date.fromisoformat(str(removed_date).strip().split(" ")[0])
    step = max(1, int(months_to_hold))
    year, month = dt.year, dt.month
    while True:
        month += 1
        if month > 12:
            month = 1
            year += 1
        if (month - 1) % step == 0:
            return f"{year:04d}-{month:02d}-01"


def read_exit_grace(hdf5_path: str) -> pd.DataFrame:
    """Read ``/_pytaaa_exit_grace`` from an HDF5 store if present."""
    if not os.path.exists(hdf5_path):
        return empty_exit_grace_df()
    with pd.HDFStore(hdf5_path, mode="r") as store:
        norm_keys = {_normalize_key(k): k for k in store.keys()}
        if EXIT_GRACE_KEY not in norm_keys:
            return empty_exit_grace_df()
        df = store.get(norm_keys[EXIT_GRACE_KEY])
    if not isinstance(df, pd.DataFrame):
        raise HDFUnsupportedNodeError(
            f"Key {EXIT_GRACE_KEY} must be a DataFrame, "
            f"got {type(df).__name__}."
        )
    for col in EXIT_GRACE_COLUMNS:
        if col not in df.columns:
            raise HDFUnsupportedNodeError(
                f"Key {EXIT_GRACE_KEY} missing column '{col}'."
            )
    return df[EXIT_GRACE_COLUMNS].copy()


def merge_exit_grace(
    existing: pd.DataFrame,
    removed_events: list[tuple[str, str]],
    current_index_set: set[str],
    months_to_hold: int = 1,
) -> pd.DataFrame:
    """Merge removal events into ``/_pytaaa_exit_grace`` idempotently.

    - Removes any row whose symbol is currently in ``current_index_set``
      (re-added to the index).
    - Keeps existing active and ``retired`` tombstone rows intact (never
      re-enrolling an already-tracked or retired symbol).
    - Enrolls new removals with ``status="active"`` and calendar-anchored
      ``exit_month_prefix``.
    """
    rows: dict[str, dict[str, str]] = {}
    if existing is not None and not existing.empty:
        for _, r in existing.iterrows():
            sym = str(r["symbol"]).strip()
            if not sym or sym in current_index_set or sym == "CASH":
                continue
            rows[sym] = {
                "symbol": sym,
                "removed_date": str(r["removed_date"]),
                "exit_month_prefix": str(r["exit_month_prefix"]),
                "status": str(r["status"]),
            }

    for sym_raw, rem_date in removed_events:
        sym = str(sym_raw).strip()
        if not sym or sym == "CASH" or sym in current_index_set:
            continue
        if sym in rows:
            # Idempotent: keep earliest removed_date / existing tombstone.
            continue
        rows[sym] = {
            "symbol": sym,
            "removed_date": str(rem_date),
            "exit_month_prefix": compute_exit_month_prefix(
                rem_date, months_to_hold=months_to_hold
            ),
            "status": "active",
        }

    if not rows:
        return empty_exit_grace_df()
    out = pd.DataFrame(
        [rows[k] for k in sorted(rows.keys())], columns=EXIT_GRACE_COLUMNS
    )
    for col in EXIT_GRACE_COLUMNS:
        out[col] = out[col].astype(str)
    return out


def _pending_removals_path(symbols_dir: str) -> str:
    """Return path to the durable pending-removals journal."""
    return os.path.join(os.path.abspath(symbols_dir), PENDING_REMOVALS_FILENAME)


def read_pending_removals(symbols_dir: str) -> list[tuple[str, str]]:
    """Read durable pending removal events ``[(symbol, removed_date), ...]``."""
    path = _pending_removals_path(symbols_dir)
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    events: list[tuple[str, str]] = []
    for item in raw if isinstance(raw, list) else []:
        sym = str(item.get("symbol", "")).strip()
        rem = str(item.get("removed_date", "")).strip()
        if sym and rem:
            events.append((sym, rem))
    return events


def _write_pending_removals_atomic(
    symbols_dir: str, events: list[tuple[str, str]]
) -> None:
    """Atomically write ``.pending_removals.json`` via temp + os.replace."""
    os.makedirs(symbols_dir, exist_ok=True)
    path = _pending_removals_path(symbols_dir)
    tmp_path = f"{path}.tmp.{os.getpid()}"
    payload = [
        {"symbol": sym, "removed_date": rem} for sym, rem in events
    ]
    try:
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def record_pending_removals(
    symbols_dir: str,
    removed_events: list[tuple[str, str]],
    hdf5_path: Optional[str] = None,
) -> list[tuple[str, str]]:
    """Merge new removals into ``.pending_removals.json`` atomically.

    Never overwrites earlier pending entries (deduplicates ``keep="first"``
    by symbol). When ``hdf5_path`` is supplied, executes under
    :func:`acquire_hdf_lock`.
    """
    ctx = (
        acquire_hdf_lock(hdf5_path)
        if hdf5_path
        else contextlib.nullcontext()
    )
    with ctx:
        merged_map: dict[str, str] = {}
        for sym, rem in read_pending_removals(symbols_dir):
            merged_map.setdefault(sym, rem)
        for sym_raw, rem_raw in removed_events:
            sym = str(sym_raw).strip()
            rem = str(rem_raw).strip()
            if sym and rem and sym != "CASH":
                merged_map.setdefault(sym, rem)
        merged_list = sorted(merged_map.items())
        _write_pending_removals_atomic(symbols_dir, merged_list)
        return merged_list


def clear_pending_removals(
    symbols_dir: str,
    committed_symbols: set[str],
    hdf5_path: Optional[str] = None,
) -> list[tuple[str, str]]:
    """Remove committed symbols from ``.pending_removals.json`` atomically."""
    ctx = (
        acquire_hdf_lock(hdf5_path)
        if hdf5_path
        else contextlib.nullcontext()
    )
    with ctx:
        remaining = [
            (sym, rem)
            for sym, rem in read_pending_removals(symbols_dir)
            if sym not in committed_symbols
        ]
        path = _pending_removals_path(symbols_dir)
        if os.path.exists(path) or remaining:
            _write_pending_removals_atomic(symbols_dir, remaining)
        return remaining


def _extract_storer_attrs(storer: Any) -> dict[str, Any]:
    """Extract comparable metadata attributes from a pandas HDF storer."""
    attrs_obj = getattr(storer, "attrs", None)
    if attrs_obj is None:
        return {}
    result: dict[str, Any] = {}
    for attr_name in (
        "pandas_type",
        "pandas_version",
        "table_type",
        "encoding",
        "errors",
    ):
        if hasattr(attrs_obj, attr_name):
            result[attr_name] = getattr(attrs_obj, attr_name)
    return result


def _inspect_hdf_store(
    store: pd.HDFStore,
) -> tuple[list[str], dict[str, tuple[Any, bool, dict[str, Any]]]]:
    """Inspect all PyTables nodes and pandas keys in an open HDFStore.

    Traverses ``store._handle.walk_nodes("/")`` to detect raw
    non-pandas PyTables nodes and validates that every pandas key is a
    supported ``DataFrame`` or ``Series``.

    Returns:
        Tuple of ``(normalized_keys, key_snapshots)`` where each
        snapshot is ``(obj, is_table, storer_attrs)``.

    Raises:
        HDFUnsupportedNodeError: If any raw non-pandas PyTables node or
            unsupported pandas object type is encountered.
    """
    raw_keys = store.keys()
    norm_keys = [_normalize_key(k) for k in raw_keys]

    # Collect valid pandas storer roots and their ancestor groups.
    valid_roots = {f"/{k}" for k in norm_keys}
    ancestor_groups: set[str] = {"/"}
    for root in valid_roots:
        parts = root.strip("/").split("/")
        for idx in range(1, len(parts)):
            ancestor_groups.add("/" + "/".join(parts[:idx]))

    handle = store._handle
    for node in handle.walk_nodes("/"):
        node_path = node._v_pathname
        if node_path in ancestor_groups or node_path in valid_roots:
            continue
        is_child_of_valid = any(
            node_path.startswith(f"{root}/") for root in valid_roots
        )
        if not is_child_of_valid:
            raise HDFUnsupportedNodeError(
                f"Unsupported non-pandas PyTables node found: {node_path} "
                f"({type(node).__name__})."
            )

    snapshots: dict[str, tuple[Any, bool, dict[str, Any]]] = {}
    for raw_k, norm_k in zip(raw_keys, norm_keys):
        storer = store.get_storer(raw_k)
        if storer is None:
            raise HDFUnsupportedNodeError(
                f"HDF5 key '{raw_k}' has no pandas storer."
            )
        obj = store.get(raw_k)
        if not isinstance(obj, (pd.DataFrame, pd.Series)):
            raise HDFUnsupportedNodeError(
                f"Unsupported pandas object type for key '{raw_k}': "
                f"{type(obj).__name__}."
            )
        is_table = bool(getattr(storer, "is_table", False))
        attrs = _extract_storer_attrs(storer)
        snapshots[norm_k] = (obj, is_table, attrs)

    return norm_keys, snapshots


def _verify_object_equal(
    actual: Any, expected: Any, key_name: str
) -> None:
    """Verify two pandas objects match by exact type and values."""
    if type(actual) is not type(expected):
        raise HDFUnsupportedNodeError(
            f"Type mismatch on readback for key '{key_name}': "
            f"expected {type(expected).__name__}, "
            f"got {type(actual).__name__}."
        )
    if isinstance(expected, pd.DataFrame):
        pd.testing.assert_frame_equal(
            actual, expected, check_exact=False, rtol=0, atol=0
        )
    elif isinstance(expected, pd.Series):
        pd.testing.assert_series_equal(
            actual, expected, check_exact=False, rtol=0, atol=0
        )
    else:
        raise HDFUnsupportedNodeError(
            f"Unsupported object type for key '{key_name}': "
            f"{type(expected).__name__}."
        )


def atomic_write_hdf(
    hdf5_path: str,
    target_key: str,
    target_df: pd.DataFrame,
    repaired_windows_df: Optional[pd.DataFrame] = None,
    exit_grace_df: Optional[pd.DataFrame] = None,
    expected_stat: Optional[tuple[int, int]] = None,
    backup_subdir: str = "backups",
    max_backup_age_days: int = 28,
    prune_backups_older_than_days: int = 180,
    now: Optional[datetime.datetime] = None,
    complevel: int = 5,
    complib: str = "blosc",
) -> AtomicWriteResult:
    """Atomically write ``target_df`` (and optional registry) to HDF5.

    Protocol:
    1. Acquires :func:`acquire_hdf_lock` (reentrant on same thread).
    2. Inspects existing store via PyTables ``walk_nodes("/")``; fails
       closed on any unsupported non-pandas node or object type.
    3. Writes to sibling temp file ``<hdf5_path>.tmp.<pid>``:
       - Single-target fast path (``mode="w"``) if only ``target_key``
         and optional ``_pytaaa_repaired_windows`` exist.
       - Multi-key path (``shutil.copy2`` + ``mode="a"``) replacing
         only ``target_key`` and ``_pytaaa_repaired_windows`` when
         other pandas keys exist.
    4. Verifies full readback of ``target_key``, registry (if written),
       and every preserved non-target key (value, type, ``is_table``,
       and storer attributes).
    5. Re-checks ``(st_mtime_ns, st_size)`` against ``expected_stat``
       (or stat captured at entry) to detect unlocked external writes.
    6. Runs :func:`ensure_hdf_backup` prior to replacing an existing
       HDF5 file.
    7. Executes one ``os.replace(tmp_path, hdf5_path)`` and removes the
       temp file on any exception.

    Args:
        hdf5_path: Destination HDF5 file path.
        target_key: HDF5 key for ``target_df`` (e.g. ``"SP500_Symbols"``).
        target_df: DataFrame to commit under ``target_key``.
        repaired_windows_df: Optional repaired-windows registry DataFrame
            to commit atomically under ``/_pytaaa_repaired_windows``.
        expected_stat: Optional ``(st_mtime_ns, st_size)`` captured
            before the caller read the file.
        backup_subdir: Backup subfolder name (default ``"backups"``).
        max_backup_age_days: Backup freshness window (default 28 days).
        prune_backups_older_than_days: Backup expiration threshold
            (default 180 days).
        now: Optional UTC datetime override for testing backup retention.
        complevel: HDF5 compression level (default 5).
        complib: HDF5 compression library (default ``"blosc"``).

    Returns:
        :class:`AtomicWriteResult` with backup and preserved-key info.
    """
    abs_hdf = os.path.abspath(hdf5_path)
    norm_target = _normalize_key(target_key)
    tmp_path = f"{abs_hdf}.tmp.{os.getpid()}"

    with acquire_hdf_lock(abs_hdf):
        file_exists = os.path.exists(abs_hdf)
        initial_stat: Optional[tuple[int, int]] = None
        if file_exists:
            st = os.stat(abs_hdf)
            initial_stat = (st.st_mtime_ns, st.st_size)
            if expected_stat is not None and initial_stat != expected_stat:
                raise HDFExternalModificationError(
                    f"HDF5 file {abs_hdf} was modified externally before "
                    f"write (expected={expected_stat}, actual={initial_stat})."
                )
        elif expected_stat is not None:
            raise HDFExternalModificationError(
                f"HDF5 file {abs_hdf} disappeared before write."
            )

        existing_keys: list[str] = []
        existing_snapshots: dict[str, tuple[Any, bool, dict[str, Any]]] = {}
        if file_exists:
            with pd.HDFStore(abs_hdf, mode="r") as store:
                existing_keys, existing_snapshots = _inspect_hdf_store(store)

        managed_keys = {norm_target, REPAIRED_WINDOWS_KEY, EXIT_GRACE_KEY}
        extra_keys = [k for k in existing_keys if k not in managed_keys]

        # Preserve existing registry / exit_grace if caller did not supply new.
        registry_to_write: Optional[pd.DataFrame] = repaired_windows_df
        if (
            registry_to_write is None
            and REPAIRED_WINDOWS_KEY in existing_snapshots
        ):
            registry_to_write = existing_snapshots[REPAIRED_WINDOWS_KEY][0]

        if registry_to_write is not None:
            if not isinstance(registry_to_write, pd.DataFrame):
                raise HDFUnsupportedNodeError(
                    "repaired_windows_df must be a DataFrame."
                )
            registry_to_write = registry_to_write[
                REPAIRED_WINDOWS_COLUMNS
            ].copy()

        grace_to_write: Optional[pd.DataFrame] = exit_grace_df
        if grace_to_write is None and EXIT_GRACE_KEY in existing_snapshots:
            grace_to_write = existing_snapshots[EXIT_GRACE_KEY][0]

        if grace_to_write is not None:
            if not isinstance(grace_to_write, pd.DataFrame):
                raise HDFUnsupportedNodeError(
                    "exit_grace_df must be a DataFrame."
                )
            grace_to_write = grace_to_write[EXIT_GRACE_COLUMNS].copy()

        try:
            if extra_keys:
                shutil.copy2(abs_hdf, tmp_path)
                with pd.HDFStore(
                    tmp_path,
                    mode="a",
                    complevel=complevel,
                    complib=complib,
                ) as tmp_store:
                    tmp_store.put(norm_target, target_df, format="fixed")
                    if registry_to_write is not None:
                        tmp_store.put(
                            REPAIRED_WINDOWS_KEY,
                            registry_to_write,
                            format="fixed",
                        )
                    if grace_to_write is not None:
                        tmp_store.put(
                            EXIT_GRACE_KEY,
                            grace_to_write,
                            format="fixed",
                        )
            else:
                with pd.HDFStore(
                    tmp_path,
                    mode="w",
                    complevel=complevel,
                    complib=complib,
                ) as tmp_store:
                    tmp_store.put(norm_target, target_df, format="fixed")
                    if registry_to_write is not None:
                        tmp_store.put(
                            REPAIRED_WINDOWS_KEY,
                            registry_to_write,
                            format="fixed",
                        )
                    if grace_to_write is not None:
                        tmp_store.put(
                            EXIT_GRACE_KEY,
                            grace_to_write,
                            format="fixed",
                        )

            # Full readback verification before backup or swap.
            with pd.HDFStore(tmp_path, mode="r") as verify_store:
                _, verify_snapshots = _inspect_hdf_store(verify_store)
                if norm_target not in verify_snapshots:
                    raise RuntimeError(
                        f"Target key '{norm_target}' missing on readback."
                    )
                _verify_object_equal(
                    verify_snapshots[norm_target][0], target_df, norm_target
                )
                if registry_to_write is not None:
                    if REPAIRED_WINDOWS_KEY not in verify_snapshots:
                        raise RuntimeError(
                            f"Registry key '{REPAIRED_WINDOWS_KEY}' "
                            "missing on readback."
                        )
                    _verify_object_equal(
                        verify_snapshots[REPAIRED_WINDOWS_KEY][0],
                        registry_to_write,
                        REPAIRED_WINDOWS_KEY,
                    )
                if grace_to_write is not None:
                    if EXIT_GRACE_KEY not in verify_snapshots:
                        raise RuntimeError(
                            f"Exit-grace key '{EXIT_GRACE_KEY}' "
                            "missing on readback."
                        )
                    _verify_object_equal(
                        verify_snapshots[EXIT_GRACE_KEY][0],
                        grace_to_write,
                        EXIT_GRACE_KEY,
                    )

                for extra_k in extra_keys:
                    if extra_k not in verify_snapshots:
                        raise RuntimeError(
                            f"Preserved key '{extra_k}' missing on readback."
                        )
                    orig_obj, orig_is_table, orig_attrs = existing_snapshots[
                        extra_k
                    ]
                    new_obj, new_is_table, new_attrs = verify_snapshots[
                        extra_k
                    ]
                    _verify_object_equal(new_obj, orig_obj, extra_k)
                    if new_is_table != orig_is_table:
                        raise RuntimeError(
                            f"Storage format changed for key '{extra_k}': "
                            f"is_table {orig_is_table} -> {new_is_table}."
                        )
                    if new_attrs != orig_attrs:
                        raise RuntimeError(
                            f"Storer attributes changed for key '{extra_k}': "
                            f"{orig_attrs} -> {new_attrs}."
                        )

            # Re-verify source file was not externally modified.
            if file_exists:
                st_after = os.stat(abs_hdf)
                current_stat = (st_after.st_mtime_ns, st_after.st_size)
                if current_stat != initial_stat:
                    raise HDFExternalModificationError(
                        f"HDF5 file {abs_hdf} changed during write "
                        f"(before={initial_stat}, after={current_stat})."
                    )

            backup_result: Optional[BackupResult] = None
            if file_exists:
                backup_result = ensure_hdf_backup(
                    abs_hdf,
                    backup_subdir=backup_subdir,
                    max_age_days=max_backup_age_days,
                    prune_older_than_days=prune_backups_older_than_days,
                    now=now,
                )

            os.replace(tmp_path, abs_hdf)
        except Exception:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            raise

    return AtomicWriteResult(
        hdf5_path=abs_hdf,
        target_key=norm_target,
        backup_result=backup_result,
        preserved_keys=extra_keys,
        wrote_registry=registry_to_write is not None,
    )

"""Fail-closed HDF5 quote repair engine (Increment 2).

Implements:
- Mode A (``--scan-csv``) holdings-scan incident discovery and
  Mode B built-in general HDF5 anomaly discovery.
- True ``gap_start_date`` walk-back across NaN/constant runs and
  linear-interpolation ramps.
- Fail-closed overlap scale-stitching, left/right seam validation,
  and embedded ``>= 5``-day consecutive flat-run rejection.
- Verified 25-entry 1-to-1 ticker rename map and 5 verified historical
  halt windows.
- Safe tail-NaN truncation preserving moving post-exit histories.
- Optional Tier 2 ``--override-csv`` support and strictly read-only
  ``--dry-run`` execution.
"""

from __future__ import annotations

import dataclasses
import datetime
import json
import os
import time
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd
import yfinance as yf

from functions.GetParams import get_hdf_store, get_json_params, get_symbols_file
from functions.hdf_lock import (
    AtomicWriteResult,
    REPAIRED_WINDOWS_COLUMNS,
    acquire_hdf_lock,
    atomic_write_hdf,
    merge_repaired_windows,
    read_repaired_windows,
)
from functions.logger_config import get_logger

logger = get_logger(__name__, log_file="hdf_quote_repair.log")

FLAT_REL_TOL = 1e-8
LINEAR_RAMP_TOL = 1e-5
SPIKE_RET_TOL = 0.50
OVERLAP_LOOKBACK_DAYS = 40
OVERLAP_TARGET_DAYS = 15
OVERLAP_MIN_DAYS = 10
MAX_REL_DEV_TOL = 0.015
MAX_BOUNDARY_RET_DIFF = 0.015
FLAT_RUN_REJECT_LEN = 5

SCAN_CSV_COLUMNS = [
    "date",
    "symbol",
    "condition",
    "decision_date",
    "fill_date",
    "consecutive_repeat_count",
]
OVERRIDE_CSV_COLUMNS = [
    "symbol",
    "date",
    "adj_close",
    "source_citation",
]

# Empirically verified 1-to-1 same-entity ticker renames (Tier 1).
VERIFIED_RENAMES: dict[str, str] = {
    "ABC": "COR",
    "ADS": "BFH",
    "ANTM": "ELV",
    "BBT": "TFC",
    "BHGE": "BKR",
    "BK": "BNY",
    "CTL": "LUMN",
    "FB": "META",
    "FBHS": "FBIN",
    "FI": "FISV",
    "FLT": "CPAY",
    "GPS": "GAP",
    "HFC": "DINO",
    "HRS": "LHX",
    "JEC": "J",
    "KORS": "CPRI",
    "LUK": "JEF",
    "MMC": "MRSH",
    "NLOK": "GEN",
    "PEAK": "DOC",
    "PKI": "RVTY",
    "PX": "LIN",
    "RE": "EG",
    "TMK": "GL",
    "WLTW": "WTW",
}

# Verified historical halt / flat-close windows matching Yahoo Finance.
VERIFIED_HALT_WINDOWS: tuple[dict[str, str], ...] = (
    {
        "symbol": "BKNG",
        "decision_date": "2003-01-02",
        "start_date": "2003-01-13",
        "end_date": "2003-01-13",
    },
    {
        "symbol": "MNST",
        "decision_date": "2003-05-01",
        "start_date": "2003-05-27",
        "end_date": "2003-05-27",
    },
    {
        "symbol": "SMCI",
        "decision_date": "2017-02-01",
        "start_date": "2017-02-21",
        "end_date": "2017-02-21",
    },
    {
        "symbol": "TPL",
        "decision_date": "2007-04-02",
        "start_date": "2007-04-27",
        "end_date": "2007-04-27",
    },
    {
        "symbol": "TTWO",
        "decision_date": "2002-01-02",
        "start_date": "2002-01-29",
        "end_date": "2002-02-01",
    },
)


@dataclasses.dataclass(frozen=True)
class QuoteIncident:
    """Canonical incident record for a single holding-month window."""

    symbol: str
    decision_date: str
    first_bad_date: str
    last_bad_date: str
    exit_date: str
    condition: str = ""


@dataclasses.dataclass
class IncidentAuditRecord:
    """Structured per-incident audit outcome for CSV/JSON reporting."""

    symbol: str
    decision_date: str
    first_bad_date: str
    gap_start_date: str
    exit_date: str
    tier: str
    source_ticker: str
    status: str
    overlap_days: int = 0
    scale_factor: Optional[float] = None
    max_rel_dev: Optional[float] = None
    boundary_ret_diff: Optional[float] = None
    rows_written: int = 0
    trailing_nans_set: int = 0
    hdf_last_valid_date: str = ""
    hdf_last_valid_price: Optional[float] = None
    notes: str = ""


@dataclasses.dataclass
class RepairRunResult:
    """Summary of a full repair_hdf_quotes execution."""

    hdf5_path: str
    target_key: str
    dry_run: bool
    exit_code: int
    total_incidents: int
    repaired_count: int
    verified_halt_count: int
    unresolved_count: int
    audit_records: list[IncidentAuditRecord]
    audit_csv_path: str
    audit_json_path: str
    unresolved_csv_path: str
    write_result: Optional[AtomicWriteResult] = None


def resolve_hdf_target(json_fn: str) -> tuple[str, str, str]:
    """Resolve ``(hdf5_path, target_key, symbols_file)`` from JSON config."""
    with open(json_fn, "r", encoding="utf-8") as fh:
        raw_cfg = json.load(fh)
    val_section = raw_cfg.get("Valuation", {})

    symbols_file = os.path.abspath(
        val_section.get("symbols_file") or get_symbols_file(json_fn)
    )
    symbols_dir = os.path.dirname(symbols_file)

    stock_list = val_section.get("stockList")
    if not stock_list:
        params = get_json_params(json_fn) or {}
        stock_list = params["stockList"]
    target_key = f"{stock_list}_Symbols"

    override_hdf = val_section.get("hdf_store") or get_hdf_store(json_fn)
    hdf5_path = (
        os.path.abspath(override_hdf)
        if override_hdf
        else os.path.join(symbols_dir, f"{target_key}_.hdf5")
    )
    return hdf5_path, target_key, symbols_file


def load_current_constituents(symbols_file: str) -> set[str]:
    """Load current index constituent symbols from ``symbols_file``."""
    if not os.path.exists(symbols_file):
        return set()
    with open(symbols_file, "r", encoding="utf-8") as fh:
        return {line.strip() for line in fh if line.strip()}


def resolve_exit_date(hdf_index: list[str], decision_date: str) -> str:
    """Return the first HDF5 trading day of the month after ``decision_date``.

    Falls back to the last available HDF5 trading day if the following
    month is not yet present in ``hdf_index``.
    """
    dt = datetime.date.fromisoformat(decision_date)
    if dt.month == 12:
        next_month_prefix = f"{dt.year + 1:04d}-01-01"
    else:
        next_month_prefix = f"{dt.year:04d}-{dt.month + 1:02d}-01"
    for d in hdf_index:
        if d >= next_month_prefix:
            return d
    return hdf_index[-1]


def is_verified_halt_window(
    symbol: str, first_bad_date: str, last_bad_date: str
) -> bool:
    """Return True if ``(symbol, first_bad_date, last_bad_date)`` is allowlisted."""
    for entry in VERIFIED_HALT_WINDOWS:
        if (
            entry["symbol"] == symbol
            and first_bad_date >= entry["start_date"]
            and last_bad_date <= entry["end_date"]
        ):
            return True
    return False


def _is_flat_pair(a: float, b: float) -> bool:
    """Return True if two finite prices are equal within FLAT_REL_TOL."""
    return bool(
        np.isfinite(a)
        and np.isfinite(b)
        and abs(a - b) <= FLAT_REL_TOL * max(1.0, abs(b))
    )


def max_consecutive_flat_run(values: np.ndarray) -> int:
    """Return length of the longest consecutive equal-value run.

    A single value has run length 1; five identical consecutive values
    return 5. Non-finite values break runs.
    """
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return 0
    max_run = 0
    cur_run = 0
    prev = np.nan
    for val in arr:
        if not np.isfinite(val):
            cur_run = 0
            prev = np.nan
            continue
        if cur_run > 0 and _is_flat_pair(float(val), float(prev)):
            cur_run += 1
        else:
            cur_run = 1
        prev = float(val)
        if cur_run > max_run:
            max_run = cur_run
    return max_run


def discover_incidents_mode_a(
    scan_csv_path: str,
    hdf_index: list[str],
    symbols_filter: Optional[set[str]] = None,
) -> list[QuoteIncident]:
    """Discover incidents from a Mode A holdings-scan CSV file."""
    df = pd.read_csv(scan_csv_path, keep_default_na=False)
    missing_cols = [c for c in SCAN_CSV_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Scan CSV {scan_csv_path} missing required columns: "
            f"{missing_cols}"
        )
    if symbols_filter is not None:
        df = df[df["symbol"].isin(symbols_filter)]
    if df.empty:
        return []

    grouped = (
        df.groupby(["symbol", "decision_date"], sort=True)
        .agg(
            first_bad_date=("date", "min"),
            last_bad_date=("date", "max"),
            condition=("condition", "first"),
        )
        .reset_index()
    )
    incidents: list[QuoteIncident] = []
    for _, row in grouped.iterrows():
        dec_date = str(row["decision_date"])
        exit_date = resolve_exit_date(hdf_index, dec_date)
        incidents.append(
            QuoteIncident(
                symbol=str(row["symbol"]),
                decision_date=dec_date,
                first_bad_date=str(row["first_bad_date"]),
                last_bad_date=str(row["last_bad_date"]),
                exit_date=exit_date,
                condition=str(row["condition"]),
            )
        )
    return incidents


def discover_incidents_mode_b(
    hdf_df: pd.DataFrame,
    symbols_filter: Optional[set[str]] = None,
) -> list[QuoteIncident]:
    """General post-update HDF5 anomaly scanner (Mode B).

    Scans non-CASH columns for any NaN / <= 0 cell or >= 5-day
    consecutive flat run occurring within a calendar month where the
    symbol had a valid, finite, > 0, non-flat price on the first
    trading day of that month.
    """
    hdf_index = [str(d) for d in hdf_df.index]
    if not hdf_index:
        return []

    # Map YYYY-MM -> list of positional indices in hdf_index.
    month_positions: dict[str, list[int]] = {}
    for pos, d_str in enumerate(hdf_index):
        month_positions.setdefault(d_str[:7], []).append(pos)

    incidents: list[QuoteIncident] = []
    for col in hdf_df.columns:
        sym = str(col)
        if sym == "CASH":
            continue
        if symbols_filter is not None and sym not in symbols_filter:
            continue

        vals = hdf_df[col].to_numpy(dtype=float)
        n = len(vals)
        # Precompute positions belonging to a >= 5-day flat run.
        in_flat5 = np.zeros(n, dtype=bool)
        run_start = 0
        for i in range(1, n + 1):
            is_same = (
                i < n
                and np.isfinite(vals[i])
                and np.isfinite(vals[i - 1])
                and _is_flat_pair(float(vals[i]), float(vals[i - 1]))
            )
            if not is_same:
                if i - run_start >= FLAT_RUN_REJECT_LEN:
                    in_flat5[run_start:i] = True
                run_start = i

        for month_key in sorted(month_positions.keys()):
            positions = month_positions[month_key]
            first_pos = positions[0]
            first_val = vals[first_pos]
            if not (np.isfinite(first_val) and first_val > 0.0):
                continue
            if in_flat5[first_pos]:
                continue

            bad_positions = [
                p
                for p in positions[1:]
                if (not np.isfinite(vals[p]))
                or vals[p] <= 0.0
                or in_flat5[p]
            ]
            if not bad_positions:
                continue

            dec_date = hdf_index[first_pos]
            exit_date = resolve_exit_date(hdf_index, dec_date)
            first_bad = hdf_index[bad_positions[0]]
            last_bad = hdf_index[bad_positions[-1]]
            cond = (
                "NaN"
                if any(
                    (not np.isfinite(vals[p])) or vals[p] <= 0.0
                    for p in bad_positions
                )
                else "consecutive repeated returns"
            )
            incidents.append(
                QuoteIncident(
                    symbol=sym,
                    decision_date=dec_date,
                    first_bad_date=first_bad,
                    last_bad_date=last_bad,
                    exit_date=exit_date,
                    condition=cond,
                )
            )
    return incidents


def walk_back_gap_start(series: pd.Series, first_bad_date: str) -> str:
    """Walk backward from ``first_bad_date`` to the true first corrupted day.

    Steps backward across:
    1. Contiguous NaN / <= 0 or constant runs (within FLAT_REL_TOL).
    2. Any immediately preceding >= 3-day linear-interpolation ramp
       (``|p[i] - 2*p[i-1] + p[i-2]| <= LINEAR_RAMP_TOL``).
    """
    idx = [str(d) for d in series.index]
    vals = series.to_numpy(dtype=float)
    pos = idx.index(first_bad_date)

    # Phase 1: walk back across NaN / <= 0 / flat run.
    while pos > 0:
        cur = vals[pos]
        prev = vals[pos - 1]
        if (not np.isfinite(cur)) or cur <= 0.0:
            pos -= 1
        elif np.isfinite(prev) and prev > 0.0 and _is_flat_pair(cur, prev):
            pos -= 1
        else:
            break

    # If we stopped on the valid anchor day before a flat run, the first
    # corrupted day is pos + 1 (unless pos itself is invalid).
    if np.isfinite(vals[pos]) and vals[pos] > 0.0 and pos + 1 < len(vals):
        nxt = vals[pos + 1]
        if (not np.isfinite(nxt)) or nxt <= 0.0 or _is_flat_pair(nxt, vals[pos]):
            gap_pos = pos + 1
        else:
            gap_pos = pos
    else:
        gap_pos = pos

    # Phase 2: walk back across any immediately preceding >= 3-day linear ramp.
    ramp_end = gap_pos - 1
    if ramp_end >= 2:
        k = ramp_end
        ramp_steps = 0
        while k >= 2:
            p0, p1, p2 = vals[k - 2], vals[k - 1], vals[k]
            if not (np.isfinite(p0) and np.isfinite(p1) and np.isfinite(p2)):
                break
            if abs(p2 - 2.0 * p1 + p0) <= LINEAR_RAMP_TOL:
                ramp_steps += 1
                k -= 1
            else:
                break
        if ramp_steps >= 1:
            # First interior interpolated point is k (true anchor is k - 1).
            gap_pos = min(gap_pos, k)

    return idx[gap_pos]


def build_clean_overlap(
    stored: pd.Series, source: pd.Series, gap_start_date: str
) -> list[str]:
    """Select up to 15 clean uncontaminated overlap dates before gap_start."""
    idx = [str(d) for d in stored.index]
    gap_pos = idx.index(gap_start_date)
    start_pos = max(0, gap_pos - OVERLAP_LOOKBACK_DAYS)
    pre_idx = idx[start_pos:gap_pos]
    if not pre_idx:
        return []

    pre_vals = stored.iloc[start_pos:gap_pos].to_numpy(dtype=float)
    m = len(pre_vals)
    bad = np.zeros(m, dtype=bool)
    for i in range(m):
        v = pre_vals[i]
        if (not np.isfinite(v)) or v <= 0.0:
            bad[i] = True
            continue
        if i > 0 and np.isfinite(pre_vals[i - 1]) and pre_vals[i - 1] > 0.0:
            if _is_flat_pair(v, pre_vals[i - 1]):
                bad[i] = True
            elif abs(v / pre_vals[i - 1] - 1.0) > SPIKE_RET_TOL:
                bad[i] = True
        if i >= 2:
            p0, p1, p2 = pre_vals[i - 2], pre_vals[i - 1], v
            if (
                np.isfinite(p0)
                and np.isfinite(p1)
                and abs(p2 - 2.0 * p1 + p0) <= LINEAR_RAMP_TOL
            ):
                bad[i - 1] = True
                bad[i] = True

    source_valid = {
        str(d)
        for d, v in source.items()
        if np.isfinite(float(v)) and float(v) > 0.0
    }
    clean = [
        pre_idx[i]
        for i in range(m)
        if (not bad[i]) and (pre_idx[i] in source_valid)
    ]
    return clean[-OVERLAP_TARGET_DAYS:]


def should_truncate_tail(
    stored: pd.Series, exit_date: str, is_constituent: bool
) -> bool:
    """Return True if dates > exit_date should be NaN-ed after repair."""
    if is_constituent:
        return False
    tail = stored.loc[stored.index > exit_date].dropna()
    return int(tail.nunique()) <= 1


def validate_and_stitch_incident(
    stored: pd.Series,
    source: pd.Series,
    incident: QuoteIncident,
    gap_start_date: str,
    is_constituent: bool,
) -> tuple[str, Optional[pd.Series], dict[str, Any]]:
    """Run fail-closed overlap scale-stitching and seam/flat validation."""
    diag: dict[str, Any] = {
        "overlap_days": 0,
        "scale_factor": None,
        "max_rel_dev": None,
        "boundary_ret_diff": None,
        "notes": "",
    }
    overlap_dates = build_clean_overlap(stored, source, gap_start_date)
    diag["overlap_days"] = len(overlap_dates)
    if len(overlap_dates) < OVERLAP_MIN_DAYS:
        diag["notes"] = (
            f"Only {len(overlap_dates)} clean overlap days "
            f"(minimum {OVERLAP_MIN_DAYS})."
        )
        return "unresolved_insufficient_overlap", None, diag

    stored_ov = stored.loc[overlap_dates].to_numpy(dtype=float)
    source_ov = source.loc[overlap_dates].to_numpy(dtype=float)
    ratios = stored_ov / source_ov
    scale = float(np.median(ratios))
    max_rel_dev = float(np.max(np.abs(ratios / scale - 1.0)))
    diag["scale_factor"] = scale
    diag["max_rel_dev"] = max_rel_dev

    if max_rel_dev > MAX_REL_DEV_TOL:
        diag["notes"] = (
            f"Overlap ratio dispersion {max_rel_dev:.5f} > "
            f"{MAX_REL_DEV_TOL}."
        )
        return "unresolved_stitch_mismatch", None, diag

    # Full coverage check on [gap_start_date, exit_date].
    window_dates = [
        str(d)
        for d in stored.index
        if gap_start_date <= str(d) <= incident.exit_date
    ]
    if not window_dates:
        diag["notes"] = "Empty repair window."
        return "unresolved_incomplete_coverage", None, diag

    source_index_set = set(str(d) for d in source.index)
    missing_win = [
        d
        for d in window_dates
        if (d not in source_index_set)
        or (not np.isfinite(float(source.loc[d])))
        or float(source.loc[d]) <= 0.0
    ]
    if missing_win:
        diag["notes"] = (
            f"Missing/invalid source prices for {len(missing_win)}/"
            f"{len(window_dates)} window days (first={missing_win[0]})."
        )
        return "unresolved_incomplete_coverage", None, diag

    stitched_window = source.loc[window_dates].astype(float) * scale

    # Left boundary return continuity check across t_prev -> gap_start_date.
    t_prev = overlap_dates[-1]
    t_0 = gap_start_date
    r_stitched = (
        float(stitched_window.loc[t_0]) / float(stored.loc[t_prev]) - 1.0
    )
    r_source = float(source.loc[t_0]) / float(source.loc[t_prev]) - 1.0
    boundary_ret_diff = abs(r_stitched - r_source)
    diag["boundary_ret_diff"] = boundary_ret_diff
    if boundary_ret_diff > MAX_BOUNDARY_RET_DIFF:
        diag["notes"] = (
            f"Left boundary return diff {boundary_ret_diff:.5f} > "
            f"{MAX_BOUNDARY_RET_DIFF}."
        )
        return "unresolved_stitch_mismatch", None, diag

    # Embedded >= 5-day flat-run rejection.
    max_flat = max_consecutive_flat_run(stitched_window.to_numpy(dtype=float))
    if max_flat >= FLAT_RUN_REJECT_LEN:
        diag["notes"] = (
            f"Source contains embedded flat run of {max_flat} days "
            f"(>= {FLAT_RUN_REJECT_LEN})."
        )
        return "unresolved_flat_source", None, diag

    # Right-seam validation when existing tail after exit_date has moving prices.
    tail_after = stored.loc[stored.index > incident.exit_date]
    valid_tail = tail_after[
        np.isfinite(tail_after.to_numpy(dtype=float))
        & (tail_after.to_numpy(dtype=float) > 0.0)
    ]
    has_moving_tail = is_constituent or int(valid_tail.nunique()) > 1
    if has_moving_tail and len(valid_tail) > 0:
        t_next = str(valid_tail.index[0])
        if (
            (t_next not in source_index_set)
            or (not np.isfinite(float(source.loc[t_next])))
            or float(source.loc[t_next]) <= 0.0
        ):
            diag["notes"] = (
                f"Right-seam date {t_next} missing or invalid in source."
            )
            return "unresolved_right_seam_missing", None, diag

        src_next = float(source.loc[t_next])
        stitched_next = src_next * scale
        stored_next = float(stored.loc[t_next])
        right_scale_dev = abs(stitched_next / stored_next - 1.0)
        r_right_stitched = (
            stored_next / float(stitched_window.loc[incident.exit_date]) - 1.0
        )
        r_right_source = src_next / float(source.loc[incident.exit_date]) - 1.0
        right_ret_diff = abs(r_right_stitched - r_right_source)
        if (
            right_scale_dev > MAX_REL_DEV_TOL
            or right_ret_diff > MAX_BOUNDARY_RET_DIFF
        ):
            diag["notes"] = (
                f"Right-seam mismatch at {t_next}: "
                f"scale_dev={right_scale_dev:.5f}, "
                f"ret_diff={right_ret_diff:.5f}."
            )
            return "unresolved_right_seam_mismatch", None, diag

    return "repaired", stitched_window, diag


def load_override_csv(
    override_csv_path: str,
) -> dict[str, tuple[pd.Series, str]]:
    """Load and validate a Tier 2 ``--override-csv`` file."""
    df = pd.read_csv(override_csv_path)
    missing = [c for c in OVERRIDE_CSV_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Override CSV {override_csv_path} missing required columns: "
            f"{missing}"
        )
    if df.empty:
        return {}

    result: dict[str, tuple[pd.Series, str]] = {}
    for sym, grp in df.groupby("symbol"):
        sym_str = str(sym).strip()
        citations = [
            str(c).strip()
            for c in grp["source_citation"].dropna().unique()
            if str(c).strip()
        ]
        if not citations:
            raise ValueError(
                f"Override CSV missing non-empty source_citation for {sym_str}."
            )
        dates: list[str] = []
        prices: list[float] = []
        for _, row in grp.iterrows():
            d_str = str(row["date"]).strip()
            datetime.date.fromisoformat(d_str)
            val = float(row["adj_close"])
            if (not np.isfinite(val)) or val <= 0.0:
                raise ValueError(
                    f"Override CSV invalid adj_close={val} for "
                    f"{sym_str} on {d_str}."
                )
            dates.append(d_str)
            prices.append(val)
        series = pd.Series(prices, index=dates, dtype=float)
        series = series[~series.index.duplicated(keep="last")].sort_index()
        result[sym_str] = (series, ";".join(citations))
    return result


def _normalize_yf_series(series: pd.Series) -> pd.Series:
    """Strip timezone and normalize Yahoo series index to YYYY-MM-DD."""
    s = series.dropna().astype(float)
    if s.empty:
        return pd.Series(dtype=float)
    idx = pd.to_datetime(s.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    s.index = idx.strftime("%Y-%m-%d")
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s


def _extract_adj_close_frame(
    data: pd.DataFrame, chunk: list[str]
) -> dict[str, pd.Series]:
    """Extract per-ticker adjusted close Series from yf.download output."""
    extracted: dict[str, pd.Series] = {}
    if data is None or data.empty:
        return extracted

    if isinstance(data.columns, pd.MultiIndex):
        lvl0 = set(data.columns.get_level_values(0))
        price_field = "Adj Close" if "Adj Close" in lvl0 else "Close"
        if price_field not in lvl0:
            return extracted
        sub = data[price_field]
        if isinstance(sub, pd.Series):
            if len(chunk) == 1:
                extracted[chunk[0]] = _normalize_yf_series(sub)
        else:
            for ticker in chunk:
                if ticker in sub.columns:
                    norm = _normalize_yf_series(sub[ticker])
                    if not norm.empty:
                        extracted[ticker] = norm
    else:
        price_field = "Adj Close" if "Adj Close" in data.columns else "Close"
        if price_field in data.columns and len(chunk) == 1:
            norm = _normalize_yf_series(data[price_field])
            if not norm.empty:
                extracted[chunk[0]] = norm
    return extracted


def fetch_yahoo_adj_close(
    tickers: list[str],
    start_date: str,
    end_date: str,
    chunk_size: int = 25,
    max_retries: int = 3,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, pd.Series]:
    """Download Yahoo adjusted close prices with chunking, backoff, fallback."""
    unique_tickers = sorted({t.replace(".", "-") for t in tickers if t})
    if not unique_tickers:
        return {}

    results: dict[str, pd.Series] = {}
    for offset in range(0, len(unique_tickers), chunk_size):
        chunk = unique_tickers[offset : offset + chunk_size]
        chunk_data: Optional[pd.DataFrame] = None
        for attempt in range(max_retries):
            try:
                chunk_data = yf.download(
                    tickers=chunk if len(chunk) > 1 else chunk[0],
                    start=start_date,
                    end=end_date,
                    interval="1d",
                    auto_adjust=False,
                    progress=False,
                    threads=True,
                )
                break
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Yahoo chunk download attempt %d/%d failed: %s",
                    attempt + 1,
                    max_retries,
                    exc,
                )
                if attempt + 1 < max_retries:
                    sleep_fn(float(2 ** (attempt + 1)))

        if chunk_data is not None:
            results.update(_extract_adj_close_frame(chunk_data, chunk))

        # Single-ticker fallback for any ticker missing from batch chunk.
        for ticker in chunk:
            if ticker in results and not results[ticker].empty:
                continue
            for attempt in range(max_retries):
                try:
                    hist = yf.Ticker(ticker).history(
                        start=start_date,
                        end=end_date,
                        interval="1d",
                        auto_adjust=True,
                    )
                    if hist is not None and not hist.empty and "Close" in hist:
                        norm = _normalize_yf_series(hist["Close"])
                        if not norm.empty:
                            results[ticker] = norm
                    break
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "Yahoo fallback %s attempt %d/%d failed: %s",
                        ticker,
                        attempt + 1,
                        max_retries,
                        exc,
                    )
                    if attempt + 1 < max_retries:
                        sleep_fn(float(2 ** (attempt + 1)))

    return results


def _last_valid_hdf_info(series: pd.Series) -> tuple[str, Optional[float]]:
    """Return ``(last_valid_date, last_valid_price)`` for a Series."""
    valid = series[
        np.isfinite(series.to_numpy(dtype=float))
        & (series.to_numpy(dtype=float) > 0.0)
    ]
    if valid.empty:
        return "", None
    return str(valid.index[-1]), float(valid.iloc[-1])


def _write_audit_artifacts(
    audit_dir: str,
    records: list[IncidentAuditRecord],
    metadata: dict[str, Any],
) -> tuple[str, str, str]:
    """Write audit CSV/JSON and unresolved_delisted CSV into ``audit_dir``."""
    os.makedirs(audit_dir, exist_ok=True)
    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    audit_csv = os.path.join(audit_dir, f"repair_audit_{ts}.csv")
    audit_json = os.path.join(audit_dir, f"repair_audit_{ts}.json")
    unresolved_csv = os.path.join(audit_dir, f"unresolved_delisted_{ts}.csv")

    rows = [dataclasses.asdict(r) for r in records]
    pd.DataFrame(rows).to_csv(audit_csv, index=False)

    unresolved_rows = [
        {
            "symbol": r.symbol,
            "decision_date": r.decision_date,
            "first_bad_date": r.first_bad_date,
            "exit_date": r.exit_date,
            "hdf_last_valid_date": r.hdf_last_valid_date,
            "hdf_last_valid_price": r.hdf_last_valid_price,
            "yf_status": r.status,
        }
        for r in records
        if r.status.startswith("unresolved")
    ]
    pd.DataFrame(
        unresolved_rows,
        columns=[
            "symbol",
            "decision_date",
            "first_bad_date",
            "exit_date",
            "hdf_last_valid_date",
            "hdf_last_valid_price",
            "yf_status",
        ],
    ).to_csv(unresolved_csv, index=False)

    payload = {**metadata, "records": rows}
    with open(audit_json, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    return audit_csv, audit_json, unresolved_csv


def _incident_bucket_id(gap_start_date: str, bucket_years: int = 1) -> int:
    """Return deterministic year-bucket ID for ``gap_start_date``."""
    return int(gap_start_date[:4]) // max(1, int(bucket_years))


def _fetch_incidents_by_year_bucket(
    incidents: list[QuoteIncident],
    gap_starts: dict[tuple[str, str], str],
    overrides: dict[str, tuple[pd.Series, str]],
    fetch_fn: Callable[[list[str], str, str], dict[str, pd.Series]],
    bucket_years: int = 1,
) -> dict[tuple[int, str], pd.Series]:
    """Download Yahoo adjusted closes isolated per calendar-year bucket.

    Returns a dict keyed by ``(bucket_id, yf_key)`` without concatenating
    across buckets so differing adjustment bases never mix inside an incident.
    """
    buckets: dict[int, list[tuple[str, str, str]]] = {}
    for inc in incidents:
        key = (inc.symbol, inc.decision_date)
        if key not in gap_starts or inc.symbol in overrides:
            continue
        g_start = gap_starts[key]
        b_id = _incident_bucket_id(g_start, bucket_years=bucket_years)
        yf_sym = VERIFIED_RENAMES.get(inc.symbol, inc.symbol)
        buckets.setdefault(b_id, []).append((yf_sym, g_start, inc.exit_date))

    by_bucket: dict[tuple[int, str], pd.Series] = {}
    for b_id in sorted(buckets.keys()):
        entries = buckets[b_id]
        bucket_tickers = sorted({t for t, _, _ in entries})
        min_gap = min(g for _, g, _ in entries)
        max_exit = max(e for _, _, e in entries)
        start_dt = (
            datetime.date.fromisoformat(min_gap) - datetime.timedelta(days=90)
        ).isoformat()
        end_dt = (
            datetime.date.fromisoformat(max_exit) + datetime.timedelta(days=15)
        ).isoformat()
        fetched = fetch_fn(bucket_tickers, start_dt, end_dt)
        for yf_k, series in fetched.items():
            by_bucket[(b_id, yf_k)] = series
    return by_bucket


def repair_hdf_quotes(
    hdf5_path: str,
    target_key: str,
    symbols_file: str,
    scan_csv_path: Optional[str] = None,
    override_csv_path: Optional[str] = None,
    symbols_filter: Optional[set[str]] = None,
    dry_run: bool = False,
    audit_dir: str = "./repair_audit",
    force_overwrite: bool = False,
    fetcher: Optional[
        Callable[[list[str], str, str], dict[str, pd.Series]]
    ] = None,
    bucket_years: int = 1,
) -> RepairRunResult:
    """Execute fail-closed HDF5 quote repair (Tier 1 Yahoo + Tier 2 override).

    When ``dry_run=True``, makes zero filesystem writes outside
    ``audit_dir`` (no lock file, no backup, no HDF5 mutation, and reads
    directly via ``pd.HDFStore(..., mode="r")``).
    """
    abs_hdf = os.path.abspath(hdf5_path)
    if not os.path.exists(abs_hdf):
        raise FileNotFoundError(f"HDF5 file not found: {abs_hdf}")

    current_constituents = load_current_constituents(symbols_file)
    overrides = (
        load_override_csv(override_csv_path) if override_csv_path else {}
    )
    fetch_fn = fetcher or fetch_yahoo_adj_close

    def _run_pipeline(
        initial_stat: Optional[tuple[int, int]],
    ) -> RepairRunResult:
        with pd.HDFStore(abs_hdf, mode="r") as store:
            hdf_df = store.get(target_key)
        if not isinstance(hdf_df, pd.DataFrame):
            raise ValueError(
                f"Target key '{target_key}' is not a DataFrame."
            )
        hdf_df = hdf_df.copy()
        hdf_index = [str(d) for d in hdf_df.index]
        hdf_df.index = hdf_index

        existing_registry = read_repaired_windows(abs_hdf)
        registered_keys = {
            (str(r["symbol"]), str(r["start_date"]), str(r["end_date"]))
            for _, r in existing_registry.iterrows()
        }

        if scan_csv_path is not None:
            incidents = discover_incidents_mode_a(
                scan_csv_path, hdf_index, symbols_filter=symbols_filter
            )
        else:
            incidents = discover_incidents_mode_b(
                hdf_df, symbols_filter=symbols_filter
            )

        # Precompute gap_start_date and fetch Yahoo prices per year bucket.
        gap_starts: dict[tuple[str, str], str] = {}
        for inc in incidents:
            if inc.symbol not in hdf_df.columns:
                continue
            if is_verified_halt_window(
                inc.symbol, inc.first_bad_date, inc.last_bad_date
            ):
                continue
            g_start = walk_back_gap_start(hdf_df[inc.symbol], inc.first_bad_date)
            gap_starts[(inc.symbol, inc.decision_date)] = g_start

        yf_series_by_bucket = _fetch_incidents_by_year_bucket(
            incidents=incidents,
            gap_starts=gap_starts,
            overrides=overrides,
            fetch_fn=fetch_fn,
            bucket_years=bucket_years,
        )

        audit_records: list[IncidentAuditRecord] = []
        new_registry_rows: list[dict[str, str]] = []
        now_iso = datetime.datetime.now(datetime.timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
        repaired_tail_candidates: dict[str, str] = {}
        any_mutation = False

        for inc in incidents:
            if inc.symbol not in hdf_df.columns:
                audit_records.append(
                    IncidentAuditRecord(
                        symbol=inc.symbol,
                        decision_date=inc.decision_date,
                        first_bad_date=inc.first_bad_date,
                        gap_start_date=inc.first_bad_date,
                        exit_date=inc.exit_date,
                        tier="none",
                        source_ticker="",
                        status="unresolved_missing_column",
                        notes="Symbol not present in HDF5.",
                    )
                )
                continue

            stored_col = hdf_df[inc.symbol]
            last_dt, last_px = _last_valid_hdf_info(stored_col)

            if is_verified_halt_window(
                inc.symbol, inc.first_bad_date, inc.last_bad_date
            ):
                audit_records.append(
                    IncidentAuditRecord(
                        symbol=inc.symbol,
                        decision_date=inc.decision_date,
                        first_bad_date=inc.first_bad_date,
                        gap_start_date=inc.first_bad_date,
                        exit_date=inc.exit_date,
                        tier="tier1_halt",
                        source_ticker=inc.symbol,
                        status="verified_halt_no_change",
                        hdf_last_valid_date=last_dt,
                        hdf_last_valid_price=last_px,
                        notes="Allowlisted verified historical halt/flat close.",
                    )
                )
                continue

            g_start = gap_starts[(inc.symbol, inc.decision_date)]
            reg_key = (inc.symbol, g_start, inc.exit_date)
            if (not force_overwrite) and (reg_key in registered_keys):
                audit_records.append(
                    IncidentAuditRecord(
                        symbol=inc.symbol,
                        decision_date=inc.decision_date,
                        first_bad_date=inc.first_bad_date,
                        gap_start_date=g_start,
                        exit_date=inc.exit_date,
                        tier="registered",
                        source_ticker="",
                        status="skipped_already_repaired",
                        hdf_last_valid_date=last_dt,
                        hdf_last_valid_price=last_px,
                        notes="Already in /_pytaaa_repaired_windows.",
                    )
                )
                continue

            if inc.symbol in overrides:
                source_series, citation = overrides[inc.symbol]
                tier = "tier2_override"
                src_ticker = f"override:{citation}"
            else:
                mapped = VERIFIED_RENAMES.get(inc.symbol, inc.symbol)
                yf_key = mapped.replace(".", "-")
                b_id = _incident_bucket_id(g_start, bucket_years=bucket_years)
                source_series = yf_series_by_bucket.get(
                    (b_id, yf_key), pd.Series(dtype=float)
                )
                tier = (
                    "tier1_rename"
                    if inc.symbol in VERIFIED_RENAMES
                    else "tier1_direct"
                )
                src_ticker = mapped

            if source_series.empty:
                audit_records.append(
                    IncidentAuditRecord(
                        symbol=inc.symbol,
                        decision_date=inc.decision_date,
                        first_bad_date=inc.first_bad_date,
                        gap_start_date=g_start,
                        exit_date=inc.exit_date,
                        tier=tier,
                        source_ticker=src_ticker,
                        status="unresolved_no_source_data",
                        hdf_last_valid_date=last_dt,
                        hdf_last_valid_price=last_px,
                        notes="Source returned no price history.",
                    )
                )
                continue

            is_const = inc.symbol in current_constituents
            status, stitched, diag = validate_and_stitch_incident(
                stored_col, source_series, inc, g_start, is_const
            )
            if status != "repaired" or stitched is None:
                audit_records.append(
                    IncidentAuditRecord(
                        symbol=inc.symbol,
                        decision_date=inc.decision_date,
                        first_bad_date=inc.first_bad_date,
                        gap_start_date=g_start,
                        exit_date=inc.exit_date,
                        tier=tier,
                        source_ticker=src_ticker,
                        status=status,
                        overlap_days=int(diag["overlap_days"]),
                        scale_factor=diag["scale_factor"],
                        max_rel_dev=diag["max_rel_dev"],
                        boundary_ret_diff=diag["boundary_ret_diff"],
                        hdf_last_valid_date=last_dt,
                        hdf_last_valid_price=last_px,
                        notes=str(diag["notes"]),
                    )
                )
                continue

            # Apply repaired window in memory.
            hdf_df.loc[stitched.index, inc.symbol] = stitched.values
            any_mutation = True
            prev_max = repaired_tail_candidates.get(inc.symbol)
            if prev_max is None or inc.exit_date > prev_max:
                repaired_tail_candidates[inc.symbol] = inc.exit_date

            new_registry_rows.append(
                {
                    "symbol": inc.symbol,
                    "start_date": g_start,
                    "end_date": inc.exit_date,
                    "source": f"{tier}:{src_ticker}",
                    "repaired_at": now_iso,
                }
            )
            audit_records.append(
                IncidentAuditRecord(
                    symbol=inc.symbol,
                    decision_date=inc.decision_date,
                    first_bad_date=inc.first_bad_date,
                    gap_start_date=g_start,
                    exit_date=inc.exit_date,
                    tier=tier,
                    source_ticker=src_ticker,
                    status="repaired",
                    overlap_days=int(diag["overlap_days"]),
                    scale_factor=diag["scale_factor"],
                    max_rel_dev=diag["max_rel_dev"],
                    boundary_ret_diff=diag["boundary_ret_diff"],
                    rows_written=len(stitched),
                    hdf_last_valid_date=last_dt,
                    hdf_last_valid_price=last_px,
                    notes="Validated and staged.",
                )
            )

        # Apply safe tail-NaN rule using max(exit_date) per repaired symbol.
        tail_nan_counts: dict[str, int] = {}
        for sym, max_exit in repaired_tail_candidates.items():
            is_const = sym in current_constituents
            if should_truncate_tail(hdf_df[sym], max_exit, is_const):
                tail_mask = hdf_df.index > max_exit
                n_tail = int(tail_mask.sum())
                if n_tail > 0:
                    hdf_df.loc[tail_mask, sym] = np.nan
                    tail_nan_counts[sym] = n_tail

        for rec in audit_records:
            if rec.status == "repaired" and rec.symbol in tail_nan_counts:
                rec.trailing_nans_set = tail_nan_counts[rec.symbol]

        write_result: Optional[AtomicWriteResult] = None
        if (not dry_run) and any_mutation:
            additions_df = pd.DataFrame(
                new_registry_rows, columns=REPAIRED_WINDOWS_COLUMNS
            )
            merged_registry = merge_repaired_windows(
                existing_registry, additions_df
            )
            write_result = atomic_write_hdf(
                hdf5_path=abs_hdf,
                target_key=target_key,
                target_df=hdf_df,
                repaired_windows_df=merged_registry,
                expected_stat=initial_stat,
            )

        repaired_count = sum(
            1 for r in audit_records if r.status == "repaired"
        )
        halt_count = sum(
            1 for r in audit_records if r.status == "verified_halt_no_change"
        )
        unresolved_count = sum(
            1 for r in audit_records if r.status.startswith("unresolved")
        )
        exit_code = 2 if unresolved_count > 0 else 0

        metadata = {
            "hdf5_path": abs_hdf,
            "target_key": target_key,
            "dry_run": dry_run,
            "mode": "mode_a_scan_csv" if scan_csv_path else "mode_b_hdf_scan",
            "total_incidents": len(audit_records),
            "repaired_count": repaired_count,
            "verified_halt_count": halt_count,
            "unresolved_count": unresolved_count,
            "exit_code": exit_code,
        }
        audit_csv, audit_json, unresolved_csv = _write_audit_artifacts(
            audit_dir, audit_records, metadata
        )
        return RepairRunResult(
            hdf5_path=abs_hdf,
            target_key=target_key,
            dry_run=dry_run,
            exit_code=exit_code,
            total_incidents=len(audit_records),
            repaired_count=repaired_count,
            verified_halt_count=halt_count,
            unresolved_count=unresolved_count,
            audit_records=audit_records,
            audit_csv_path=audit_csv,
            audit_json_path=audit_json,
            unresolved_csv_path=unresolved_csv,
            write_result=write_result,
        )

    if dry_run:
        return _run_pipeline(initial_stat=None)

    with acquire_hdf_lock(abs_hdf):
        st = os.stat(abs_hdf)
        return _run_pipeline(initial_stat=(st.st_mtime_ns, st.st_size))

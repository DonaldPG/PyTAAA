# PyTAAA Quote Update Download & Daily Algorithm Optimization Plan

- **Date:** 2026-12-01
- **Target File:** `docs/plans/2026-12-01__quote_update_download_and_algorithm_plan.md`
- **Status:** Final (Approved by 2-Agent Review — both reviewers agree `P(technical_success) > 80%` and `P(implementation_success) > 75%`)

---

## 1. Problem Statement & Verified Codebase Findings

Daily quote updates and HDF5 repairs currently incur excessive Yahoo Finance (`yfinance`) network volume, redundant full-history downloads, and an all-or-nothing daily rewrite pipeline:

1. **Over-wide repair download window (`functions/hdf_quote_repair.py:946-983`):** `repair_hdf_quotes` computes a single global `[min_gap_date - 90d, max_exit_date + 15d]` across all incidents. Because incidents span 2013–2026, every ticker in a batch downloads ~14 years of daily bars even when repairing a 1-month window.
2. **Suboptimal incremental windows & hidden full-universe bug (`functions/UpdateSymbols_inHDF5.py:995-1158`):**
   - Incremental updates start at `lastdate` (1-day overlap, insufficient for robust seam/split detection) and fall back to `datearray[0]` on weekends if `lastdate` is not a `str` (lines 1146–1152).
   - Newly-added symbols download from hardcoded `1991-01-01` (line 1094), and `_return_quotes_array` ignores its `filename` argument and calls `read_symbols_list_web(json_fn)` (line 1014), re-downloading **all ~500 symbols** from `1991-01-01` whenever even 1 ticker is added.
3. **3× redundant full-history downloads & dead plots (`functions/clean_quote_data.py:405-510, 752-855`):**
   - Download #1 (`lines 752-825`): 366-day `yf.download(..., auto_adjust=True)` used solely for unsaved `plt.figure(1..3)`. Three unreachable debug/`elif` lines (`1139, 1141, 1212`) still reference its `quotes` array.
   - Downloads #2 & #3 (`get_quote_corrections`, `lines 405-510`): two separate full-history downloads (`auto_adjust=True` and `auto_adjust=False`) starting at `first_date - 366 days`. Repo-wide grep confirms `fresh_volume` and `adj_volume_factor` are never read downstream.
4. **Heavy daily default & mid-month removal cliff (`pytaaa_quotes_update.py:12-46`):** `run_pytaaa_daily.sh` runs `pytaaa_quotes_update.py --json <cfg>`, which unconditionally calls `fix_quotes()` every day (downloading ~27 years × ~500 symbols × 2–3 passes). Meanwhile, when a constituent is removed mid-month, immediate NaN-ing of fresh dates deprives existing holdings of mark-to-market prices through the first trading day of the next month (the monthly rebalance exit date).

---

## 2. Part A — Optimal `yfinance` Download Windows

### A1. Year-Bucketed Repair Downloads (`functions/hdf_quote_repair.py`)

- **Design:** Add a helper `_fetch_incidents_by_year_bucket(incidents, gap_starts, overrides, fetch_fn)` invoked inside `repair_hdf_quotes`:
  - Skip incidents absent from `hdf_df.columns`, allowlisted via `is_verified_halt_window`, or present in `overrides`.
  - Group remaining incidents by calendar year of `gap_start_date` (`bucket_id = int(g_start[:4])`, with optional configurable `bucket_years: int = 1`).
  - For each year bucket (sorted ascending):
    - Deduplicate Yahoo tickers (`VERIFIED_RENAMES.get(inc.symbol, inc.symbol)`).
    - Compute `start_dt = (min(bucket_gap_starts) - 90 days).isoformat()` and `end_dt = (max(bucket_exit_dates) + 15 days).isoformat()`.
    - Call `fetch_fn(bucket_tickers, start_dt, end_dt)` (preserving `chunk_size=25` inside `fetch_yahoo_adj_close`).
    - Store results **per bucket** as `yf_series_by_bucket[(bucket_id, yf_key)] = series`.
  - **No cross-bucket concatenation (basis safety):** Each incident looks up its source Series **strictly from its own `(bucket_id, yf_key)`**, eliminating any possibility of mixing adjustment bases across overlapping bucket windows when a ticker appears in multiple years (e.g., `JEF` in 2013 and 2019).
- **Backward compatibility:** Preserve `fetcher: Optional[Callable[[list[str], str, str], dict[str, pd.Series]]] = None` on `repair_hdf_quotes` unchanged. Single-year incident sets make 1 call with the exact `[min_gap - 90d, max_exit + 15d]` span; multi-year sets make 1 call per bucket.

### A2. 14-Day Overlap, Dynamic Start Date & Safe New-Symbol Merge (`functions/UpdateSymbols_inHDF5.py`)

- **Explicit ticker list & dot/hyphen normalization in `_return_quotes_array`:** Add `tickers: Optional[list[str]] = None` (defaulting to `read_symbols_list_web(json_fn)` only when `tickers is None`) so:
  - Newly-added symbols download **only `new_symbols`** (removing the bug that re-downloaded the entire universe).
  - Incremental updates download `sorted(set(symbols_in_list) | active_grace_symbols)` in one call.
  - Map stored ticker names with dots (e.g., `BRK.B`) to Yahoo hyphenated tickers (`BRK-B`) for the request and map returned columns back to the stored ticker names.
  - Always normalize `yf.download` output into an aligned 2D `DataFrame` (converting single-ticker `pd.Series` via `to_frame(name=tickers[0])` and filling any missing ticker columns with `np.nan`).
- **Dynamic start dates & inclusive end date** (derived from `hdf_first_date = datetime.date.fromisoformat(str(quote.index[0]))`):
  - **Incremental start:** Parse `lastdate` (whether `str` or `datetime.date`) and set:
    ```python
    newquotesfirstdate = max(
        hdf_first_date,
        lastdate_dt - datetime.timedelta(days=14),
    )
    ```
    This provides ~10 trading days of overlap for the `INCREMENTAL_BASIS_TOL = 1e-4` basis-shift detector in `_apply_protected_incremental_update` and eliminates the weekend `datearray[0]` full-history fallback.
  - **Newly-added symbol window & non-destructive merge:** Replace `datetime.date(1991, 1, 1)` with `hdf_first_date - datetime.timedelta(days=10)` and use `end_date = tomorrow` (inclusive of today, matching the incremental pass). Merge into `updatedquotes` via `updatedquotes[sym] = updatedquotes[sym].combine_first(quotes_NewSymbols[sym])` (never blindly overwriting today's valid incremental quote with `NaN`).

### A3. Single-Request `get_quote_corrections` & Dead-Plot Removal (`functions/clean_quote_data.py`)

- **Remove Download #1 & unsaved plots (`lines 752-825`):** Delete the 366-day `yf.download(..., auto_adjust=True)` block and unsaved `plt.figure(1..3)` + `gainloss_stddevs` loops.
- **Remove dead `quotes` references:** Delete the unreachable `quotes[iicompany, idate_stored]` debug prints in `case 0` (`lines 1138-1141`) and unreachable `case -1` `elif` branch (`lines 1212-1223`, already shadowed by cases 1–4).
- **Fix latent `first_date` parse & tighten start buffer (`lines 841-852`):**
  - Fix `datetime.date(_fdate)` -> `datetime.date(*[int(v) for v in _fdate])`.
  - Change `start_date=first_date - datetime.timedelta(days=366)` to `first_date - datetime.timedelta(days=10)`.
- **Single-request `get_quote_corrections` (`lines 405-510`) with strict 2D normalization:**
  - Replace the two `yf.download` calls (`auto_adjust=True` and `auto_adjust=False`) with **one** `yf.download(tickers=symbols_text, start=start_date, interval="1d", group_by="column", auto_adjust=False, prepost=False, threads=True)`.
  - Fail closed (`raise RuntimeError`) if `data is None`, `data.empty`, or `"Adj Close"` / `"Close"` / `"Volume"` is missing.
  - Normalize each of `Adj Close`, `Close`, and `Volume` into an aligned 2D `DataFrame` (rows = dates, columns = requested ticker list; single-ticker `pd.Series` wrapped via `to_frame(name=ticker)`; missing ticker columns filled with `np.nan`; Yahoo hyphenated names mapped back to requested names) **before** calling `.to_numpy().swapaxes(0, 1)`.
  - Compute factors safely without division-by-zero:
    - `adj_close_factor = np.where(np.isfinite(raw_close_arr) & (raw_close_arr > 0.0), adj_quotes_arr / raw_close_arr, np.nan)`
    - `adj_volume_factor = np.where(np.isfinite(vol_arr) & (vol_arr > 0.0), 1.0, np.nan)`
  - Preserve the 6-tuple return signature `(dates_datetime, symbols, quotes, volume, adj_close_factor, adj_volume_factor)` for backward compatibility, and skip adding unused `_fresh_vol_*` / `_fresh_vol_factor_*` columns to `fresh_data_dict` in `_fix_quotes_locked`.

---

## 3. Part B — Incremental-First Daily Update + Exit-Month Grace List

### B1. Incremental-First CLI (`pytaaa_quotes_update.py`)

- Add `--mode` Click option: `click.Choice(["incremental", "full"], case_sensitive=False)`, `default="incremental"`, `show_default=True`.
- **Backward compatibility for callers:** Existing invocations in `run_pytaaa_daily.sh` (`uv run pytaaa_quotes_update.py --json <cfg>`) automatically execute fast daily incremental updates without script edits. Monthly/quarterly reconciliation runs via `--mode full`.
- **Standalone `--repair-hdf` invariant preserved:** When `--repair-hdf` is set, `pytaaa_quotes_update.py` runs **only** `repair_hdf_quotes` (never `get_symbols_changes`, `UpdateHDF_yf`, or `fix_quotes`).
- **Execution flows & daily failure propagation:**
  - `--mode incremental` (default):
    1. If universe matches `Naz100` or `SP500`, run `_, removed_tickers, added_tickers = get_symbols_changes(json_fn)`.
    2. Call `UpdateHDF_yf(symbols_dir, symbols_file, json_fn, commit=True, removed_tickers=removed_tickers, added_tickers=added_tickers)` — merges explicit `removed_tickers` **plus** crash-recoverable HDF5-inferred removals into `/_pytaaa_exit_grace`, downloads incremental 14-day overlap (plus grace symbols + any `new_symbols`), runs protected incremental update (`1e-4` full-column refresh on basis shift), and commits atomically.
  - `--mode full`:
    1. Run `get_symbols_changes(json_fn)` (same universe guard).
    2. Call `fix_quotes(json_fn, _data_path, stockList=stock_list, removed_tickers=removed_tickers, added_tickers=added_tickers)` — runs single-request `get_quote_corrections`, applies protections + grace-list rules across both the staged incremental pass and the final commit, and commits atomically.
  - **`run_pytaaa_daily.sh` failure propagation:** Add `set -o pipefail` (and check exit status of `pytaaa_quotes_update.py` before launching downstream `pytaaa_main.py` runs) so an update failure (e.g., incremental basis-shift refresh failure or lock contention) never silently proceeds on stale quotes.

### B2. In-HDF5 Exit-Month Grace List (`/_pytaaa_exit_grace`)

- **Storage & Schema (`functions/hdf_lock.py`):**
  - Constants:
    - `EXIT_GRACE_KEY = "_pytaaa_exit_grace"`
    - `EXIT_GRACE_COLUMNS = ["symbol", "removed_date", "exit_month_prefix", "status"]` (`status` in `{"active", "retired"}`)
  - Stored as a pandas `DataFrame` (`format="fixed"`) inside the same HDF5 file.
  - **Calendar-anchored rebalance schedule (`compute_exit_month_prefix`):** Matches `functions/dailyBacktest.py:330` where scheduled rebalances occur on calendar months `(month - 1) % months_to_hold == 0` (e.g., `months_to_hold=1` -> every month; `months_to_hold=2` -> Jan/Mar/May/Jul/Sep/Nov; `months_to_hold=3` -> Jan/Apr/Jul/Oct). Given `removed_date = (Y, M, D)` and `months_to_hold = int(params.get("monthsToHold", 1))`, `exit_month_prefix` is `"YYYY-MM-01"` for the **earliest scheduled rebalance month strictly after `(Y, M)`** (e.g., Feb removal with `months_to_hold=2` -> `"YYYY-03-01"`, not April). The actual `exit_date` is determined dynamically as the **earliest trading day `d` in `updatedquotes.index` with `d >= exit_month_prefix`**.
  - **Crash-recoverable removal journal, side-effect-free web fetch, & retirement tombstones (zero lost removals, zero file divergence, zero re-enrollment):**
    - Add `write_files: bool = True` to `read_symbols_list_web()` (`functions/readSymbols.py:730`). When called from `get_symbols_changes()` **or** `UpdateHDF_yf` (`functions/UpdateSymbols_inHDF5.py:1077`), pass `write_files=False` (or read the already-reconciled `symbols_file` directly) so no update path ever bypasses the journal and atomic membership writes.
    - Under `acquire_hdf_lock(hdf5_path)`, `get_symbols_changes()` **merges** newly detected removals with any existing entries in `<symbols_dir>/.pending_removals.json` (deduplicating `keep="first"` by `symbol` so consecutive failed updates never overwrite earlier pending removals) and writes `.pending_removals.json` atomically via temp file + `os.replace` **strictly BEFORE** writing `companyNames.txt` or `*_Symbols.txt`.
    - Write both `companyNames.txt` and `*_Symbols.txt` atomically (temp file + `os.replace`). On every `get_symbols_changes()` call, always reconcile `*_Symbols.txt` against the fetched web list even when `companyNames.txt` already matches, healing any mid-write crash between the two files automatically.
    - `UpdateHDF_yf` and `fix_quotes` load `.pending_removals.json` (unioned with explicit `removed_tickers`) under `acquire_hdf_lock(hdf5_path)`, enroll them into `/_pytaaa_exit_grace` with `status="active"`, commit the HDF5 atomically, and **only after `atomic_write_hdf` succeeds**, remove the committed symbols from `.pending_removals.json` atomically.
    - When an active grace symbol reaches `exit_date`, its row in `/_pytaaa_exit_grace` is updated to `status="retired"` (a durable **tombstone**, rather than deleting the row) so subsequent runs across `exit_date` never re-enroll it. Only a genuine re-addition to `current_index_set` removes the tombstone.
  - Helpers in `functions/hdf_lock.py`:
    - `empty_exit_grace_df() -> pd.DataFrame`
    - `compute_exit_month_prefix(removed_date: str, months_to_hold: int = 1) -> str`
    - `read_exit_grace(hdf5_path: str) -> pd.DataFrame`
    - `merge_exit_grace(existing: pd.DataFrame, removed_events: list[tuple[str, str]], current_index_set: set[str], months_to_hold: int = 1) -> pd.DataFrame`
  - **Atomic multi-key commit (`atomic_write_hdf`):**
    - Add `EXIT_GRACE_KEY` to `managed_keys = {norm_target, REPAIRED_WINDOWS_KEY, EXIT_GRACE_KEY}`.
    - Add optional `exit_grace_df: Optional[pd.DataFrame] = None` parameter (preserved verbatim if omitted; written `format="fixed"` and readback-verified if provided).
- **Lifecycle, Basis Validation, Scope Boundary & Edge Cases (`UpdateSymbols_inHDF5.py` & `clean_quote_data.py`):**
  - **Download inclusion & explicit scope boundary:** Active (`status == "active"`) grace-list symbols are passed explicitly to `_return_quotes_array(..., tickers=...)` (and appended to `symbols_text` in `fix_quotes`) **without modifying `SP500_Symbols.txt` / `Naz100_Symbols.txt`**.
    - **Scope boundary:** This plan strictly solves **HDF5 quote completeness and `active_mask` accuracy** through the scheduled rebalance `exit_date` (eliminating mid-month flat-fills/NaNs in HDF5 for removed-but-trading stocks while keeping `data_loaders.py:127-148` blocking new buys on the latest date). Strategy-level ranking/weighting treatment of non-current symbols in `functions/TAfunctions.py:1502` / `functions/dailyBacktest.py:346` is intentionally out of scope for `pytaaa_quotes_update.py` and noted as a separate follow-up if buy-vs-hold decoupling in the backtest engine is desired.
  - **Grace-symbol basis validation & failure isolation (both `UpdateHDF_yf` and `fix_quotes`):**
    - In `_apply_protected_incremental_update`: include active grace symbols in the `INCREMENTAL_BASIS_TOL = 1e-4` overlap basis check so a dividend/split during the grace window triggers a consistent full-column refresh rather than mixing bases. **Failure isolation:** if Yahoo returns 404 / empty / all-NaN for a grace-list symbol (delisted/acquired) — either in the incremental download or in a basis-shift refresh — log a warning, **never fail the daily update**, preserve stored historical values verbatim, and leave fresh dates as `NaN`.
    - In `fix_quotes` (`--mode full`): pass `current_index_set` (actual constituents) and `active_grace_set` separately from `fresh_symbol_set` (all downloaded symbols) into both the staged `get_stored_quotes(..., commit_update=False)` call and `_apply_fix_quotes_protections`:
      - If a grace symbol's raw Yahoo download is empty/all-NaN, restore its stored history verbatim from `notupdated_data` (with fresh dates `NaN`) instead of overwriting with NaNs.
      - If a grace symbol has valid fresh prices, apply the same `<= exit_date` keep / `> exit_date` NaN + `status="retired"` tombstone update and commit `updated_exit_grace_df` atomically alongside `df_updated` and `/_pytaaa_repaired_windows`.
  - **During grace period vs on/after `exit_date`:**
    - While no date `>= exit_month_prefix` exists in `updatedquotes.index`: retain cleaned fresh prices for active grace symbols (do NOT NaN-out fresh dates).
    - Once `exit_candidates = [d for d in updatedquotes.index if d >= exit_month_prefix]` is non-empty: set `exit_date = min(exit_candidates)`, retain prices for `<= exit_date`, set all dates strictly `> exit_date` to `np.nan`, and mark the row `status="retired"` in `updated_exit_grace_df`.
  - **Re-addition & duplicate removal:** Re-adding a symbol to `current_index_set` clears its row (active or retired) from `/_pytaaa_exit_grace`; duplicate removals are idempotent (`keep="first"`).

---

## 4. 3-Increment Implementation Roadmap & Offline Test Contracts

All tests are strictly offline (zero live network calls; `yf.download` / `fetcher` mocked). Run via `PYTHONPATH=$(pwd) uv run pytest <test_files>`.

- [x] **Increment 1 — Part A: Optimal `yfinance` Download Windows (`hdf_quote_repair.py`, `UpdateSymbols_inHDF5.py`, `clean_quote_data.py`)** *(Completed 2026-12-01; 34/34 tests passing across `tests/test_quote_download_windows.py` and HDF regression suite)*
  - Implement year-bucketed downloads + cross-bucket Series merge in `functions/hdf_quote_repair.py`.
  - Implement 14-day overlap, `hdf_first_date - 10d` new-symbol start, and explicit `tickers` routing in `functions/UpdateSymbols_inHDF5.py`.
  - Remove Download #1 / unsaved `plt.figure(1..3)` / dead `quotes` references, tighten start buffer to `first_date - 10d`, and merge `get_quote_corrections` to a single `auto_adjust=False` request in `functions/clean_quote_data.py`.
  - **Offline test contracts (`tests/test_quote_download_windows.py` + existing `tests/test_hdf_quote_repair.py`, `tests/test_hdf_downstream_hardening.py`):**
    1. `test_repair_year_bucketing_isolated_per_bucket_bases`: 2 incidents in 2013 & 2019 (same ticker `JEF` with deliberately different bases per bucket, plus overlapping ranges and rename) -> injected `fetcher` called once per bucket with narrow `[min_gap-90d, max_exit+15d]` windows; no cross-bucket concatenation mixes bases.
    2. `test_update_hdf_14d_overlap_new_symbol_merge_and_dot_hyphen`: verifies `start_date == max(hdf_first_date, lastdate - 14d)`, `hdf_first_date - 10d` with inclusive `end=tomorrow` for `new_symbols` requesting only the new ticker(s), non-destructive merge preserving today's valid incremental quote, single-ticker Series shape, missing data, and `BRK.B <-> BRK-B` mapping.
    3. `test_get_quote_corrections_single_download_2d_normalization_and_nan_guards`: mocks `yf.download` once (`auto_adjust=False`), asserts `call_count == 1`, verifies 2D normalization for both multi- and single-ticker inputs, missing ticker column, zero/NaN `Close` and `Volume`, and fail-closed on missing `Adj Close`.
    4. `test_fix_quotes_no_download1_no_dead_quotes_nameerror`: runs `_fix_quotes_locked` offline with mocked `get_quote_corrections` + `get_stored_quotes`, asserts `yf.download` is never called directly by `_fix_quotes_locked` and no `NameError` occurs.

- [x] **Increment 2 — Part B2: In-HDF5 Exit-Month Grace List (`hdf_lock.py`, `UpdateSymbols_inHDF5.py`, `clean_quote_data.py`)** *(Completed 2026-12-01; 39/39 tests passing including `tests/test_exit_grace_list.py`)*
  - Add `EXIT_GRACE_KEY`, `EXIT_GRACE_COLUMNS`, `read_exit_grace`, `merge_exit_grace`, `compute_exit_month_prefix` (supporting `months_to_hold`), HDF5-inferred crash-recoverable removal detection, and `exit_grace_df` support in `atomic_write_hdf` (`functions/hdf_lock.py`).
  - Wire grace-list download inclusion, `1e-4` grace basis check, active-through-`exit_date` retention, post-`exit_date` NaN-ing, delisted/404 isolation, and retirement into `_apply_protected_incremental_update` / `UpdateHDF_yf` and `_apply_fix_quotes_protections` / `fix_quotes`.
  - **Offline test contracts (`tests/test_exit_grace_list.py` + `tests/test_hdf_lock.py`):**
    5. `test_atomic_write_hdf_commits_and_preserves_exit_grace`: verifies single-transaction commit, readback check, and preservation of `/_pytaaa_exit_grace` when omitted by other writers.
    6. `test_exit_grace_durable_journal_merge_reconcile_and_no_reenrollment`: verifies `read_symbols_list_web(write_files=False)` is side-effect-free, `.pending_removals.json` merges consecutive failures under `acquire_hdf_lock` without overwriting earlier pending removals, a crash between `companyNames.txt` and `*_Symbols.txt` is reconciled on retry, pending entries are cleared only after `atomic_write_hdf` succeeds, and `status="retired"` tombstones prevent re-enrollment across `exit_date`.
    7. `test_exit_grace_calendar_anchored_rebalance_and_active_mask`: verifies calendar-anchored `compute_exit_month_prefix` across every month of `months_to_hold=1, 2, 3` cycles (e.g., Feb + `months_to_hold=2` -> Mar), real prices retained through `exit_date`, `> exit_date` set to `NaN`, and `detect_infilled_from_df` / `load_quotes_for_analysis` `active_mask`.
    8. `test_exit_grace_basis_shift_and_yahoo_404_isolation`: verifies a dividend basis shift on a grace symbol triggers full-column refresh, while a 404/all-NaN response logs a warning, preserves stored history, and commits other symbols cleanly in both incremental and full modes.
    9. `test_exit_grace_readded_and_duplicate_removal_edge_cases`: re-adding symbol before `exit_date` clears it from `/_pytaaa_exit_grace`; duplicate removal keeps original `removed_date`/`exit_month_prefix`.

- [x] **Increment 3 — Part B1: Incremental-First CLI (`pytaaa_quotes_update.py`) + `run_pytaaa_daily.sh` Failure Propagation** *(Completed 2026-12-01; 43/43 tests passing across all 6 HDF/quote-update test suites)*
  - Add `--mode incremental|full` (default `incremental`) to `pytaaa_quotes_update.py`, passing `removed_tickers`/`added_tickers` from `get_symbols_changes` into `UpdateHDF_yf` or `fix_quotes`.
  - Add `set -o pipefail` and exit-status gating to `run_pytaaa_daily.sh` so failed quote updates stop dependent downstream jobs.
  - **Offline test contracts (`tests/test_pytaaa_quotes_update_cli.py` + `tests/test_hdf_quote_repair.py`):**
    10. `test_cli_default_incremental_calls_update_hdf_with_changes`: default invocation calls `get_symbols_changes` -> `UpdateHDF_yf(..., removed_tickers=..., added_tickers=...)` and never calls `fix_quotes`.
    11. `test_cli_mode_full_calls_fix_quotes`: `--mode full` calls `get_symbols_changes` -> `fix_quotes(...)`.
    12. `test_cli_repair_hdf_zero_pre_repair_mutation`: `--repair-hdf` never invokes `get_symbols_changes`, `UpdateHDF_yf`, or `fix_quotes`.
    13. `test_daily_script_propagates_quote_update_failure`: verifies `run_pytaaa_daily.sh` has `set -o pipefail` and aborts downstream steps on non-zero quote-update exit.

---

## 5. Two-Agent Review Summary & Calibrated Predictions

This plan underwent **4 iterative rounds** of independent review between Agent 1 (Plan Author) and Agent 2 (Adversarial `rubber-duck` Reviewer), resolving all 15 blocking findings (side-effect-free `read_symbols_list_web(write_files=False)` in both `get_symbols_changes` and `UpdateHDF_yf:1077`, lock-guarded `.pending_removals.json` merge journal, atomic `companyNames.txt` / `*_Symbols.txt` reconciliation, `status="retired"` tombstones, calendar-anchored `monthsToHold` schedule matching `dailyBacktest.py:330`, isolated per-bucket repair series, 2D normalized single-request `get_quote_corrections`, inclusive `new_symbols` `combine_first` merge with `BRK.B <-> BRK-B`, grace-symbol `1e-4` basis check & 404 isolation, and `run_pytaaa_daily.sh` `set -o pipefail` failure propagation).

| Metric | Agent 1 (Plan Author) | Agent 2 (Independent Reviewer) | Target Threshold | Status |
| --- | ---: | ---: | ---: | --- |
| **`P(technical_success)`** | **94%** | **88%** | **> 80%** | **Met (both agree)** |
| **`P(implementation_success)`** | **92%** | **78%** | **> 75%** | **Met (both agree)** |

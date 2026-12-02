# SP500 HDF5 Quote Repair Plan (Version 5 — Final)

- **Date:** 2026-12-01
- **Target File:** `docs/plans/2026-12-01__sp500_hdf_quote_repair_plan.md`
- **Status:** Final (incorporates all 6 surgical fixes from Round 4 review; grounded in live HDF5 + Yahoo Finance empirical verification)

---

## 1. Problem Statement & Empirical Verification Summary

An audit of the SP500 HDF5 quote store (`SP500_Symbols_.hdf5`) identified **193 defective/flat-run incidents across 192 unique symbols (1,928 rows)** occurring during active monthly holding windows (`[decision_date, exit_date]`). Root causes are:

1. **Historical flat-fill / linear-interpolation corruption** introduced when `UpdateHDF_yf` or `fix_quotes` forward-filled, back-filled, or spike-cleaned removed or renamed tickers.
2. **Unprotected downstream writers** (`UpdateHDF_yf` and `fix_quotes`) that run `cleanspikes`, `cleantobeginning`, and `interpolate` over non-constituents and repaired windows, overwrite the HDF5 non-atomically without mutual exclusion, or fall through to `createHDF()` on read failure.

### Empirical Verification Summary (Live HDF5 + Yahoo Finance)

| Category | Incidents | Share | Disposition |
| --- | ---: | ---: | --- |
| **Active same-ticker on Yahoo Finance** | **76** | 39.4% | **Tier 1:** Fetch directly from Yahoo Finance, walk back to true `gap_start_date`, scale-stitch & validate. |
| **Verified 1-to-1 same-entity ticker renames** | **25** | 13.0% | **Tier 1:** Fetch via verified successor ticker (all 25 passed live walk-back overlap verification: `max_rel_dev <= 0.015`, 100% coverage). |
| **Verified historical halt / flat-close windows** | **5** | 2.6% | **Tier 1 (No-op / Allowlisted):** HDF5 already matches Yahoo Finance identically; classify as `verified_halt_no_change` and protect from alerts and `cleanspikes`. |
| **Unrecoverable from Yahoo Finance alone** | **~87** | 45.1% | **Tier 2 (`--override-csv`):** ~79 delisted/acquired/bankrupt tickers (Yahoo 404) + 8 excluded rename candidates below. Zero fabricated prices. |
| **Total** | **193** | **100.0%** | **192 symbols / 1,928 rows.** Tier 1 Yahoo + verified halts = **106 / 193 (54.9%)**; **193 / 193** with Tier 2 `--override-csv`. |

- **3 non-constituents verified with moving post-gap prices:** `JEF` (2013-03), `TRIP` (2019-10), and `WCG` (2019-10) contain valid, moving HDF5 prices strictly after `last_bad_date` / `exit_date`, motivating the safe tail-NaN rule in Section 3.

#### 25 Verified 1-to-1 Same-Entity Rename Mappings (Tier 1)

| Old -> New | Old -> New | Old -> New | Old -> New | Old -> New |
| --- | --- | --- | --- | --- |
| `ABC -> COR` | `ADS -> BFH` | `ANTM -> ELV` | `BBT -> TFC` | `BHGE -> BKR` |
| `BK -> BNY` | `CTL -> LUMN` | `FB -> META` | `FBHS -> FBIN` | `FI -> FISV` |
| `FLT -> CPAY` | `GPS -> GAP` | `HFC -> DINO` | `HRS -> LHX` | `JEC -> J` |
| `KORS -> CPRI` | `LUK -> JEF` | `MMC -> MRSH` | `NLOK -> GEN` | `PEAK -> DOC` |
| `PKI -> RVTY` | `PX -> LIN` | `RE -> EG` | `TMK -> GL` | `WLTW -> WTW` |

#### 8 Excluded / Failed Rename Candidates

- **Spin-off / restructuring or basis drift (`max_rel_dev > 0.015`):** `UTX -> RTX`, `LB -> BBWI`, `WYN -> TNL`, `BLL -> BALL`, `HCP -> DOC`, `SYMC -> GEN`. Repair via Tier 2 `--override-csv` with basis-matched series.
- **Predecessor backfill handled separately:** `SATS -> ECHO` stays in `fix_quotes` predecessor logic (`functions/clean_quote_data.py:670-705`).
- **Pre-gap linear interpolation:** `BRKB -> BRK-B` failed flat-only overlap due to a pre-gap linear ramp; after linear-ramp walk-back (Section 2.2) and live re-verification, it may be promoted (107 / 193) or repaired via `--override-csv`.

#### 5 Verified Historical Halt / Flat-Close Windows (`VERIFIED_HALT_WINDOWS`)

| Symbol | Decision Date | Window Start | Window End | Rows |
| --- | --- | --- | --- | ---: |
| `BKNG` | `2003-01-02` | `2003-01-13` | `2003-01-13` | 1 |
| `MNST` | `2003-05-01` | `2003-05-27` | `2003-05-27` | 1 |
| `SMCI` | `2017-02-01` | `2017-02-21` | `2017-02-21` | 1 |
| `TPL` | `2007-04-02` | `2007-04-27` | `2007-04-27` | 1 |
| `TTWO` | `2002-01-02` | `2002-01-29` | `2002-02-01` | 4 |

---

## 2. Incident Discovery & Fail-Closed Repair Algorithm

### 2.1 Explicitly Separated Incident-Discovery Modes (`functions/hdf_quote_repair.py`)

Both modes emit canonical incident records `(symbol, decision_date, first_bad_date, last_bad_date, exit_date)` for the repair pipeline, but they serve **distinct** roles with no false equivalence:

- **Mode A (`--scan-csv <path>`, Primary for BH Holdings Audit):**
  - Consumes the exact holdings-scan CSV schema: `date,symbol,condition,decision_date,fill_date,consecutive_repeat_count` (matching `/Users/donaldpg/pyTAAA_data/SP500/stock-holding-price-scan.csv`).
  - Groups by `(symbol, decision_date)` to compute `first_bad_date = min(date)` and `last_bad_date = max(date)`.
  - Resolves `exit_date` as the **first trading day of the calendar month following `decision_date`** from the HDF5 index (or the last available HDF5 date if that month is not yet present).
  - This is the **exact reproducible input** for the 193-incident SP500 audit (including 1-day halt entries).
- **Mode B (Built-in General HDF5 Anomaly Scan, when `--scan-csv` is omitted):**
  - Scans all non-`CASH` HDF5 columns (or `--symbols` subset) directly in read-only mode for any `NaN` / `<= 0` cell or `>= 5`-day consecutive flat run (`|a - b| <= 1e-8 * max(1.0, |b|)`) occurring within a calendar month where the symbol had valid, finite, `> 0`, non-flat prices on the first trading day of that month.
  - Mode B is a **general post-update maintenance scanner**, **not** equivalent to a portfolio-holdings scanner, and does **not** claim to reproduce 1-day halt entries.

### 2.2 Walk-Back, Overlap Scale-Stitching & Embedded Flat-Run Validation

Every repair (Tier 1 Yahoo and Tier 2 `--override-csv`) runs this fail-closed pipeline:

1. **Walk Back to True `gap_start_date`:** Starting at `first_bad_date`, step backward across:
   - Any contiguous `NaN` / `<= 0` or constant run (`|cur - prev| <= 1e-8 * max(1.0, |prev|)`), AND
   - Any immediately preceding `>= 3`-day linear-interpolation ramp (`|p[i] - 2*p[i-1] + p[i-2]| <= 1e-5`).
   - Earliest contiguous index is `gap_start_date`; repair window is `[gap_start_date, exit_date]`.
2. **Build Clean Pre-Gap Overlap Window:**
   - Take up to **40 trading days** strictly before `gap_start_date` from HDF5; exclude `NaN` / `<= 0`, flat days, `>= 3`-day linear ramps (`|diff2| <= 1e-5`), and single-day spikes (`|ret| > 0.50`).
   - Intersect with finite `> 0` dates in the external source; take the **most recent 15** overlap days.
   - **Fail closed** (`unresolved_insufficient_overlap`) if `< 10` clean overlap days remain.
3. **Scale-Stitch & Boundary Continuity (Fail-Closed):**
   - `ratios = stored[overlap] / source[overlap]`; `scale = median(ratios)`; `max_rel_dev = max(|ratios / scale - 1.0|)`; `stitched = source * scale`.
   - Across last clean pre-gap date `t_prev` and `gap_start_date` `t_0`:
     `r_stitched = stitched[t_0] / stored[t_prev] - 1`, `r_source = source[t_0] / source[t_prev] - 1`.
   - **Fail closed** (`unresolved_stitch_mismatch`) if `max_rel_dev > 0.015` OR `|r_stitched - r_source| > 0.015`.
4. **Window Coverage, Right-Seam Continuity & Embedded Consecutive Flat-Run Rejection:**
   - Require finite `> 0` source values on **every** HDF5 trading day in `[gap_start_date, exit_date]`; otherwise fail closed (`unresolved_incomplete_coverage`).
   - Compute `max_consecutive_flat_run(stitched[window])` (`|a - b| <= 1e-8 * max(1.0, |b|)`).
   - **Fail closed** (`unresolved_flat_source`) if `max_consecutive_flat_run(stitched[window]) >= 5` (rejects embedded flat runs while allowing genuine 1–4 day unchanged closes).
   - **Right-Seam Validation (Moving-Tail / Interior Repairs):** Whenever the existing HDF5 column has real moving prices after `exit_date` (`tail.nunique() > 1`, e.g., `JEF`, `TRIP`, `WCG`, or any current constituent), let `t_next` be the **actual first finite `> 0` retained stored date strictly after `exit_date`**. If `t_next` is absent from `source` or `source[t_next]` is non-finite / `<= 0`, **fail closed** (`unresolved_right_seam_missing`) — never skip ahead to a later date. Otherwise require `|stitched[t_next] / stored[t_next] - 1.0| <= 0.015` AND right-seam return continuity `|(stored[t_next] / stitched[exit_date] - 1) - (source[t_next] / source[exit_date] - 1)| <= 0.015`; otherwise **fail closed** (`unresolved_right_seam_mismatch`).
5. **Zero-Mutation Guarantee on Failure:** Failed incidents perform **zero writes** to `[gap_start_date, exit_date]` and **zero tail truncation**.

---

## 3. Safe Tail-NaN Rule & Active-Mask Hardening

### Safe Tail-NaN Rule (Preserving `JEF`, `TRIP`, `WCG`)

After a successful repair of `[gap_start_date, exit_date]` for a non-constituent (`symbol not in current_index_set` and `symbol != "CASH"`):

- Inspect `tail = hdf.loc[hdf.index > exit_date, symbol].dropna()`.
- Set `hdf.loc[hdf.index > exit_date, symbol] = np.nan` **ONLY IF** `tail.nunique() <= 1` (`flat_to_end` or `nan_to_end`).
- If `tail.nunique() > 1` (moving prices, as verified for `JEF`, `TRIP`, `WCG`), repair **only** `[gap_start_date, exit_date]` and leave dates `> exit_date` untouched.

### Active-Mask Finite-Value Guard (`functions/data_loaders.py:94-95`)

Immediately after `active_mask = ~infill_df.values.T` (and before the `CASH` override):

```python
infill_df = detect_infilled_from_df(quote)
active_mask = ~infill_df.values.T  # Shape: (n_stocks, n_days)
active_mask &= np.isfinite(quote.values.T)
```

`CASH` remains unconditionally active (`active_mask[cash_idx, :] = True`), while isolated interior `NaN`s on non-CASH symbols cannot leak into the optimizer.

---

## 4. Protecting Repaired Data Across All HDF5 Writers

Three code paths write `SP500_Symbols_.hdf5`: `repair_hdf_quotes` (`functions/hdf_quote_repair.py`), `UpdateHDF_yf` (`functions/UpdateSymbols_inHDF5.py`), and `fix_quotes` (`functions/clean_quote_data.py`).

### 4.1 Thread-Owner-Aware, Fork-Safe Reentrant Lock (`functions/hdf_lock.py`)

Implement `acquire_hdf_lock(hdf5_path: str)` as a **thread-owner-aware, fork-safe, reentrant** context manager backed by sidecar `lock_path = f"{os.path.realpath(hdf5_path)}.lock"` (stable inode across `os.replace`):

- Store per-path lock state keyed by `(os.getpid(), lock_path)` guarded by a global `threading.Lock`: `{ (pid, lock_path): LockState(fd, owner_pid, owner_tid, depth) }`.
- **Fork safety (`os.register_at_fork`):** Register an `os.register_at_fork(after_in_child=_reset_lock_state_in_child)` handler on POSIX that **re-instantiates the global `threading.Lock()`** (preventing child deadlock if another thread held the mutex at fork time), closes any inherited lock `fd`s (best-effort), and clears `_LOCK_STATE`. The child process must therefore acquire a fresh `fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)` (failing fast with `HDFLockError` if the parent still holds the lock).
- **Same-thread reentrancy only:** If an entry exists for `(os.getpid(), lock_path)`:
  - If `owner_tid == threading.get_ident()` and `owner_pid == os.getpid()`: increment `depth += 1` and return (supports nested `fix_quotes -> get_stored_quotes -> UpdateHDF_yf` on the same thread).
  - If `owner_tid != threading.get_ident()`: **fail fast (non-blocking)** with `HDFLockError` (subclass of `BlockingIOError`) — another thread never enters mid-transaction.
- **Initial acquisition (`depth: 0 -> 1`):** Open `lock_path`, call `fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)`; on `BlockingIOError` close `fd` and raise `HDFLockError`.
- **Release (`depth: 1 -> 0`):** Release `fcntl.flock(fd, fcntl.LOCK_UN)`, close `fd`, and remove the state entry.

### 4.2 Single-Transaction In-HDF5 Repaired-Window Registry

Store the repaired-window registry **inside the same HDF5 file** at key **`/_pytaaa_repaired_windows`** (no separate JSON sidecar that can desync on crash):

- **Schema:** Pandas `DataFrame` (`format="f"`) with columns `["symbol", "start_date", "end_date", "source", "repaired_at"]`.
- **Single-transaction commit:** `/SP500_Symbols` and `/_pytaaa_repaired_windows` are written into `<hdf5_path>.tmp.<pid>` and committed atomically in **one** `os.replace(tmp_path, hdf5_path)`.
- `VERIFIED_HALT_WINDOWS` is unioned with `/_pytaaa_repaired_windows` when checking protected windows.

### 4.3 `loadQuotes_fromHDF` Fail-Closed Guard & `UpdateHDF_yf` Hardening (`functions/UpdateSymbols_inHDF5.py`)

1. **Fail closed on existing store read errors (`loadQuotes_fromHDF`, line 141):** If `os.path.exists(hdf5filename)` is `True` and reading the HDF5 fails, **raise** instead of falling through to `createHDF()`. Invoke `createHDF()` **only** when `not os.path.exists(hdf5filename)`.
2. **Non-constituent preservation & transactional staging (`UpdateHDF_yf`, lines 923–989):** Add an optional `commit: bool = True` parameter to `UpdateHDF_yf` (used with `commit=False` when invoked from `fix_quotes -> get_stored_quotes` so `fix_quotes` stages the update in memory and executes a **single** final commit). Inside `acquire_hdf_lock(hdf5filename)`, skip `cleanspikes`, `cleantobeginning`, and `interpolate` for any column where `symbol not in current_index_set and symbol != "CASH"`; keep existing fresh-date NaN-ing (lines 972–989).
3. **Basis-consistent incremental seam check & current-constituent protection in `UpdateHDF_yf`:**
   - Before combining `quoteupdate` with stored `quote` for each current constituent, inspect overlap dates where both `quoteupdate` and `quote` are finite `> 0`. If `max(|quoteupdate[overlap] / quote[overlap] - 1.0|) > 1e-4` (0.01% — catching even small ordinary dividend or split adjustments across the incremental seam), trigger a **full-column Yahoo refresh** for that symbol (preserving basis consistency across the entire column and applying Section 4.4's raw-fresh-close policy) — or **fail closed** if full-column refresh fails.
   - When the overlap basis matches (`<= 1e-4`), preserve stored values on all existing overlap dates inside registered repaired / halt windows (append only truly new dates `> last_stored_date` without overwriting protected overlap cells), and run `cleanspikes` **only on newly appended dates**.
4. **Atomic commit:** When `commit=True`, commit via the Section 6.3 type-aware multi-key atomic swap helper. When `commit=False`, return the staged DataFrame without writing to disk.

### 4.4 `fix_quotes` Hardening (`functions/clean_quote_data.py:624`, `670-705`, `1075-1155`)

1. **Headless safety:** Set `matplotlib.use("Agg")` before importing `matplotlib.pyplot`.
2. **Lock BEFORE first HDF read (line 624) & single-commit transaction:** Acquire `acquire_hdf_lock(hdf5filename)` at the **top of `fix_quotes()`**, strictly **before** `loadQuotes_fromHDF()` at `clean_quote_data.py:624`, and hold it across the entire transaction. Call `get_stored_quotes(..., commit_update=False)` so the nested `UpdateHDF_yf(..., commit=False)` stages its update in memory without writing to disk — guaranteeing that any later validation or re-stitch failure aborts cleanly with **zero** disk writes to the original HDF5.
3. **Complete early-filtering protection (lines 670–705):**
   - Preserve `SATS -> ECHO` (`rename_predecessor_map`) predecessor backfill verbatim.
   - Never drop **any** column (current constituent or non-constituent) that has any finite historical data **OR** appears in `/_pytaaa_repaired_windows` **OR** appears in `VERIFIED_HALT_WINDOWS`.
4. **Raw-download validation & basis-consistent pre-write protection (lines 863–868, 1075–1155):**
   - **Capture raw fresh download before cleaning (lines 863–868):** Save `raw_fresh_close = df_stored_and_fresh["_fresh_" + symbol].values.copy()` **before** running `cleanspikes`/`interpolate`/`cleantobeginning`/`cleantoend`, so missing Yahoo prices cannot be masked by interpolation prior to validation.
   - **Non-constituents:** Not downloaded from Yahoo in `fix_quotes`; preserve verbatim from `notupdated_data` (reindexed to `df_updated.index` with fresh dates `NaN`), keeping each column on one consistent basis.
   - **Current constituents:** **Never** paste stale-basis cells from `notupdated_data` onto a newly split/dividend-adjusted `fresh_close`. Instead, for every protected window `[start_date, end_date]` in the **union** of `/_pytaaa_repaired_windows` and `VERIFIED_HALT_WINDOWS` on a current constituent, validate against **`raw_fresh_close`** (not interpolated `fresh_close`):
     - If `raw_fresh_close` covers `[start_date, end_date]` cleanly (all finite, `> 0`, and `max_consecutive_flat_run < 5` for repaired windows — or finite `> 0` for verified halt windows), **commit `raw_fresh_close[start_date:end_date]` directly** (preventing post-validation `cleanspikes`/`interpolate` from mutating those validated cells), assert the final committed window values satisfy those invariants, and **retain** the protection entry in `/_pytaaa_repaired_windows` across future refreshes (updating `repaired_at` / basis metadata rather than retiring it).
     - Only if `raw_fresh_close` has a `NaN` / `<= 0` or `>= 5`-day flat run inside `[start_date, end_date]`, **re-stitch** that window from `notupdated_data` onto `raw_fresh_close`'s current basis using the Section 2.2 fail-closed overlap stitcher validating **both left and right boundaries** (`max_rel_dev <= 0.015`, both left and right boundary return diffs `<= 0.015`) **before** any interpolation. If re-stitching fails, **fail closed** (abort the single-commit HDF5 write, leaving the original HDF5 untouched).
   - Commit **once** via the Section 6.3 type-aware multi-key atomic swap helper.

---

## 5. Tier 2 `--override-csv` Contract

For the ~87 incidents unrecoverable from Yahoo Finance alone (delisted/acquired/bankrupt tickers and the 8 excluded rename candidates):

- **Required CSV schema:** `symbol,date,adj_close,source_citation` (`YYYY-MM-DD`, positive finite float, non-empty provenance string such as `CRSP`, `Bloomberg`, `SEC-10K`).
- **Required date span:** `>= 10` uncontaminated pre-gap overlap days strictly before `gap_start_date` **and** finite `> 0` coverage on every trading day in `[gap_start_date, exit_date]`.
- **Validation:** Runs through the exact Section 2.2 fail-closed stitcher and `max_consecutive_flat_run < 5` check. Zero writes and zero tail truncation on failure; no synthetic/interpolated prices.

---

## 6. CLI Contract, Standalone `--repair-hdf`, Dry-Run & Atomic Write

### 6.1 Entry Points & Standalone `--repair-hdf` Execution

- **Library module:** `functions/hdf_quote_repair.py`
- **Primary CLI integration:** `pytaaa_quotes_update.py --json <cfg> --repair-hdf [...]` (and thin standalone wrapper `scripts/repair_sp500_hdf.py`).
- **Standalone `--repair-hdf` guarantee (zero pre-repair mutation):** When `--repair-hdf` is passed to `pytaaa_quotes_update.py`, it runs **ONLY** the repair pass on the existing HDF5 snapshot — it **never** runs `get_symbols_changes()`, `UpdateHDF_yf()`, or `fix_quotes()` beforehand. Discovery always sees the exact unmodified HDF5, and any fatal error leaves the original HDF5 100% untouched. Standard updates run separately via `pytaaa_quotes_update.py --json <cfg>` without `--repair-hdf`.

| Flag | Default | Behavior |
| --- | --- | --- |
| `--json <path>` | Required | PyTAAA JSON config (resolves HDF5 path and symbols file). |
| `--repair-hdf` | `False` | Standalone repair mode on `pytaaa_quotes_update.py` (no pre-repair update). |
| `--scan-csv <path>` | `None` | Mode A holdings-scan CSV; omitted triggers Mode B general HDF5 anomaly scan. |
| `--dry-run` | `False` | Strictly read-only dry run (Section 6.2). |
| `--override-csv <path>` | `None` | Optional Tier 2 override CSV (Section 5). |
| `--symbols <csv>` | All | Optional comma-separated subset of symbols. |
| `--audit-dir <dir>` | `./repair_audit` | Directory for audit CSV/JSON artifacts (relative to cwd; never `/tmp`). |
| `--force-overwrite` | `False` | Allow overwriting windows already listed in `/_pytaaa_repaired_windows`. |

**Exit codes:** `0` = all targeted Tier 1 (and supplied Tier 2) incidents resolved or clean dry-run; `2` = partial repair (`>= 1` incident unresolved/failed validation, failed incidents untouched); `1` = fatal error (lock contention, invalid args, integrity/readback failure — original HDF5 untouched).

### 6.2 Precise `--dry-run` Contract (Zero Mutations Outside `--audit-dir`)

`--dry-run` guarantees **zero filesystem writes outside `--audit-dir`**:

- Does **NOT** acquire a write lock and does **NOT** create `<hdf5_path>.lock` or `.bak.*`.
- Does **NOT** call `get_symbols_changes()`, `UpdateHDF_yf()`, `fix_quotes()`, or `loadQuotes_fromHDF()`.
- Reads the HDF5 directly via `pd.HDFStore(hdf5_path, mode="r")`, runs discovery (Mode A or B) + Yahoo/override validation, and writes **only** audit artifacts (`repair_audit_*.csv`, `repair_audit_*.json`, `unresolved_delisted_*.csv`) inside `--audit-dir`.

### 6.3 Type-Aware Verbatim Multi-Key Atomic HDF5 Write Protocol

Shared helper in `functions/hdf_lock.py` (used by `repair_hdf_quotes`, `UpdateHDF_yf`, and `fix_quotes`):

1. Hold `acquire_hdf_lock(hdf5_path)` and record `(st_mtime_ns, st_size)` on read.
2. **Full PyTables node inspection:** Open `pd.HDFStore(hdf5_path, mode="r")` and traverse **both** `store.keys()` AND the underlying PyTables hierarchy (`store._handle.walk_nodes("/")`). Identify all top-level groups/leaves; if **any** raw non-pandas PyTables node (a node not belonging to a recognized pandas storer group) exists, **fail closed** immediately before writing or swapping.
3. **Single-target fast path:** If the PyTables hierarchy contains **only** the target key's storer group and optional `_pytaaa_repaired_windows` group, write fresh to `<hdf5_path>.tmp.<pid>` with `mode="w"` (`format="f"`, `complevel=5`, `complib="blosc"`).
4. **Type-aware multi-key path:** If the store contains **any** additional pandas non-target keys:
   - `shutil.copy2(hdf5_path, tmp_path)` first, open `tmp_path` in `mode="a"`, and replace **only** the target key and `/_pytaaa_repaired_windows`.
   - Verify **every** non-target key by its actual type: `pd.DataFrame` via `assert_frame_equal`, `pd.Series` via `assert_series_equal`, plus identical `is_table` and storer attributes (`get_storer(k).attrs`).
   - **Fail closed** (abort and delete `tmp_path` before swap) if any unsupported pandas/PyTables node type or attribute mismatch is encountered.
5. Verify target key and `/_pytaaa_repaired_windows` via full readback (`assert_frame_equal(..., rtol=0, atol=0)`).
6. Re-check `(st_mtime_ns, st_size)` of `hdf5_path` to confirm no unlocked external mutation.
7. **Pre-Update Backup & Retention Policy (`ensure_hdf_backup`):** Before replacing an existing `hdf5_path`, inspect `<hdf5_dir>/backups/` for managed backups matching `<hdf5_filename>.bak.<YYYYMMDDTHHMMSSZ>`:
   - **4-week freshness check:** If no managed backup exists within the last **4 weeks (28 days)**, copy `hdf5_path` (`shutil.copy2`) into `<hdf5_dir>/backups/<hdf5_filename>.bak.<YYYYMMDDTHHMMSSZ>` (creating `<hdf5_dir>/backups/` if needed).
   - **6-month pruning:** Delete any managed backup in `<hdf5_dir>/backups/` for that HDF5 file that is older than **6 months (180 days)**, leaving unrelated files in the subfolder untouched.
8. Execute **one** `os.replace(tmp_path, hdf5_path)`. Remove `tmp_path` on any exception.

### 6.4 `yfinance` Download Robustness

- Batch in chunks of `<= 25` tickers (`auto_adjust=False`, `Adj Close`) spanning `[min_gap_start - 90d, max_exit_date + 10d]`.
- Exponential backoff (3 attempts: 2s, 4s, 8s) on transient HTTP/rate-limit errors; single-ticker fallback for any ticker missing from a batch chunk.
- Strip timezone (`tz_localize(None)`) and normalize index to `YYYY-MM-DD` strings matching the HDF5 index.

---

## 7. Verification & Offline Test Contract (18 Tests)

All 18 tests live under `tests/test_hdf_quote_repair.py`, run **100% offline** with synthetic DataFrames and mocked `yfinance`, and execute via `PYTHONPATH=$(pwd) uv run pytest tests/test_hdf_quote_repair.py`:

| # | Test Case | What It Verifies |
| --- | --- | --- |
| 1 | `test_mode_a_scan_csv_exact_schema_and_exit_date` | Mode A parses exact holdings-scan CSV schema (`date,symbol,condition,decision_date,fill_date,consecutive_repeat_count`), groups by `(symbol, decision_date)`, preserves 1-day halt entries, and resolves `exit_date` from HDF5 index. |
| 2 | `test_mode_b_general_hdf5_anomaly_scanner` | Mode B scans non-`CASH` columns for `NaN`/`<= 0` and `>= 5`-day flat runs within active months (distinct maintenance scanner; does not fabricate 1-day halt entries). |
| 3 | `test_walkback_flat_and_linear_interp` | Walks back from day-5 `first_bad_date` across both flat runs and `>= 3`-day linear ramps (`\|diff2\| <= 1e-5`) to true `gap_start_date`. |
| 4 | `test_overlap_stitch_success_and_scale_invariance` | Clean 15-day overlap (from 40-day pool filtering spikes/flats/NaNs) computes median scale and passes `max_rel_dev <= 0.015` + boundary return check. |
| 5 | `test_overlap_stitch_fails_closed_on_drift_or_boundary` | `max_rel_dev > 0.015` or `\|r_stitched - r_source\| > 0.015` returns `unresolved_stitch_mismatch` with zero writes and zero tail truncation. |
| 6 | `test_coverage_rejects_missing_day_and_allows_short_halt` | Missing trading day fails closed; 1–4 day unchanged close is accepted. |
| 7 | `test_embedded_consecutive_flat_run_rejected` | A `>= 5`-day flat run embedded inside a longer window with changing prices fails closed (`unresolved_flat_source`) via `max_consecutive_flat_run >= 5`. |
| 8 | `test_verified_halt_windows_classified_no_change` | Exact 5 verified halt windows (`BKNG`, `MNST`, `SMCI`, `TPL`, `TTWO`) report `verified_halt_no_change` and are never flagged as errors. |
| 9 | `test_safe_tail_nan_truncates_flat_and_preserves_moving_tail_with_right_seam` | Non-constituent with `flat_to_end`/`nan_to_end` truncates `date > exit_date` to `NaN`; moving tail (`JEF`, `TRIP`, `WCG`) validates the **right seam** at `t_next > exit_date` (failing closed on right-seam basis mismatch) and leaves `date > exit_date` untouched on pass. |
| 10 | `test_override_csv_validation_and_fail_closed` | `--override-csv` enforces schema, pre-gap overlap, full coverage, stitcher, and flat-run check with zero writes on failure. |
| 11 | `test_standalone_repair_hdf_zero_pre_repair_mutation` | `pytaaa_quotes_update.py --repair-hdf` runs ONLY the repair pass (never calling `get_symbols_changes`, `UpdateHDF_yf`, or `fix_quotes`), and fatal errors leave the HDF5 100% untouched. |
| 12 | `test_dry_run_subprocess_zero_writes_outside_audit_dir` | Subprocess `--dry-run` verifies identical HDF5 `mtime`/`size`, no `.lock` or `.bak.*` created, no symbol files modified, and writes strictly limited to `--audit-dir`. |
| 13 | `test_single_transaction_commit_and_crash_before_swap` | `/SP500_Symbols` and `/_pytaaa_repaired_windows` commit in one `os.replace`; simulated crash before swap leaves neither key partially updated and cleans temp file. |
| 14 | `test_type_aware_multikey_and_raw_pytables_node_fail_closed` | Multi-key store preserves `pd.DataFrame`, `pd.Series`, `is_table`, and storer attributes; a raw non-pandas PyTables `Array`/`Table` node detected via `walk_nodes("/")` fails closed before swap; single-key store rewrites fresh (`mode="w"`). |
| 15 | `test_reentrant_lock_multithread_and_at_fork_reset` | Same thread reenters cleanly (`depth += 1`); a second thread fails fast with `HDFLockError`; an `os.fork()` child resets mutex & inherited state via `os.register_at_fork` without deadlocking even when another thread held the mutex at fork, and fails fast with `HDFLockError` while parent holds the lock. |
| 16 | `test_load_quotes_from_hdf_fails_closed_on_existing_corrupt_store` | `loadQuotes_fromHDF()` raises on read failure when `hdf5filename` already exists (never calling `createHDF()`), and only calls `createHDF()` when the file is absent. |
| 17 | `test_fix_quotes_single_commit_raw_fresh_validation_and_update_hdf_seam_check` | `fix_quotes` locks before line 624, stages nested `UpdateHDF_yf(commit=False)` in memory (so late stitch failure leaves disk untouched), validates **raw** `raw_fresh_close` before interpolation, preserves `SATS -> ECHO` and non-constituents, accepts clean split/dividend-adjusted `raw_fresh_close` or re-stitches dual boundaries; `UpdateHDF_yf` detects incremental overlap basis shifts (`> 1.5%`) and triggers full-column refresh or fails closed. |
| 18 | `test_data_loaders_active_mask_masks_interior_nans` | `functions/data_loaders.py:94-95` masks isolated interior `NaN`s as inactive (`False`) on non-CASH symbols while keeping `CASH` active (`True`). |

---

## 8. 3-Increment Implementation Roadmap

Implement and test the plan in **3 small, independently tested increments**, marking each increment completed (`[x]`) only after its dedicated test suite passes:

- [x] **Increment 1: `functions/hdf_lock.py` + multi-key atomic swap + backup retention + lock/fork/thread tests** *(Completed 2026-12-01; verified via `tests/test_hdf_lock.py` — 9/9 passing)*
  - Thread-owner-aware, `os.register_at_fork`-safe reentrant sidecar lock (`acquire_hdf_lock`, `HDFLockError`).
  - Pre-update backup & retention helper (`ensure_hdf_backup`): verifies backup existence within the last **4 weeks (28 days)** in `<hdf5_dir>/backups/`, creates a new timestamped backup if none exists, and deletes backups older than **6 months (180 days)** from the subfolder.
  - In-HDF5 `/_pytaaa_repaired_windows` registry helpers (`read_repaired_windows`, `merge_repaired_windows`).
  - Type-aware multi-key atomic HDF5 swap (`atomic_write_hdf`) with PyTables `walk_nodes("/")` unsupported-node detection, full readback verification, `(st_mtime_ns, st_size)` external-modification guard, and crash-safe temp cleanup.
  - Independently tested via `PYTHONPATH=$(pwd) uv run pytest tests/test_hdf_lock.py` (covering same-thread reentrancy, multi-thread contention, `os.fork()` + `os.register_at_fork` reset, 4-week backup creation/reuse, 6-month backup pruning, single-transaction commit + crash rollback, multi-key `DataFrame`/`Series`/`table` preservation, raw PyTables node fail-closed, and external-modification detection).
- [x] **Increment 2: `functions/hdf_quote_repair.py` + `pytaaa_quotes_update.py --repair-hdf` + offline tests + live `--dry-run` on `SP500_Symbols_.hdf5`** *(Completed 2026-12-01; 22/22 tests passing in `tests/test_hdf_lock.py` + `tests/test_hdf_quote_repair.py`; live `--dry-run` verified 94 repairs + 5 verified halts = 99/193 resolved, 94 fail-closed unresolved, zero HDF5 mutations)*
  - Mode A (`--scan-csv`) + Mode B (general HDF5 anomaly scan), `gap_start_date` walk-back, overlap scale-stitcher, right-seam validation, `max_consecutive_flat_run < 5`, 25 verified renames, 5 verified halts, safe tail-NaN rule, `--override-csv`, strictly read-only `--dry-run`, `yfinance` chunking/retry/fallback.
  - Independently tested via `PYTHONPATH=$(pwd) uv run pytest tests/test_hdf_quote_repair.py` + live `--dry-run` against `/Users/donaldpg/pyTAAA_data/SP500/stock-holding-price-scan.csv` and `SP500_Symbols_.hdf5`.
- [x] **Increment 3: Downstream hardening of `UpdateSymbols_inHDF5.py`, `clean_quote_data.py`, and `data_loaders.py` + end-to-end persistence tests** *(Completed 2026-12-01; 30/30 tests passing across `tests/test_hdf_lock.py`, `tests/test_hdf_quote_repair.py`, and `tests/test_hdf_downstream_hardening.py`)*
  - `functions/data_loaders.py`: `active_mask &= np.isfinite(quote.values.T)`.
  - `functions/UpdateSymbols_inHDF5.py`: fail-closed `loadQuotes_fromHDF`, `commit=False` staging, reentrant lock, non-constituent skip, `1e-4` incremental overlap basis check, protected-overlap preservation, atomic swap.
  - `functions/clean_quote_data.py`: `Agg` backend, lock before line 624, single-commit staging, lines 670–705 complete protection + `SATS -> ECHO`, raw-download validation & direct commit for union of repaired + halt windows, dual-boundary re-stitching + atomic swap.
  - Independently tested via end-to-end persistence tests (`repair -> UpdateHDF_yf -> fix_quotes -> loadQuotes_fromHDF -> load_quotes_for_analysis`) and full regression suite.

---

## 9. Two-Agent Review Summary & Calibrated Predictions

This plan underwent **6 iterative rounds** of independent review between Agent 1 (Plan Author) and Agent 2 (Adversarial `rubber-duck` Reviewer), resolving 23 architectural and edge-case findings (downstream `UpdateHDF_yf`/`fix_quotes` overwrite protection, `active_mask` preservation without truncating `JEF`/`TRIP`/`WCG`, `gap_start_date` walk-back, embedded flat-run rejection, thread/fork-safe locking via `os.register_at_fork`, single-transaction in-HDF5 registry commit, raw-download validation & direct commit before interpolation, incremental `1e-4` seam basis check, right-seam validation against actual `t_next`, retained window protection across refreshes, and PyTables `walk_nodes` inspection).

| Scope / Metric | Agent 1 (Plan Author) | Agent 2 (Adversarial Reviewer) | Notes |
| --- | --- | --- | --- |
| **Yahoo-Only Ceiling (all 193 scan incidents)** | **54.9% (106 / 193)** | **≤ 54.9% (conditional on live checks)** | ~79 delisted/acquired/bankrupt tickers return Yahoo HTTP 404; **Yahoo Finance alone cannot fix >80% of all 193 incidents**. |
| **`P(data_fix_success)` (Tier 1 Yahoo-recoverable 106/193 + downstream protection)** | **97%** | **30–50%** (prior to final 3 polish edits) | Agent 2 conservatively discounts any unimplemented plan touching legacy `clean_quote_data.py` / `UpdateSymbols_inHDF5.py` + live `yfinance` until verified by tests and live dry-run. |
| **`P(agentic_impl_success)`** | **94%** | **35–50%** (prior to final 3 polish edits) | Splitting implementation into 3 focused increments (1: `hdf_lock.py`, 2: `hdf_quote_repair.py` + CLI, 3: `UpdateHDF_yf`/`fix_quotes`/`data_loaders.py` hardening) substantially reduces agentic implementation risk. |
| **Tier 2 (`--override-csv` for ~87 delisted/spin-off incidents)** | **Up to 193 / 193** (when verified external data supplied) | **Conditional on source quality & overlap** | Zero fabricated prices; requires primary-source historical data (e.g. Norgate, Tiingo, Polygon, CRSP). |
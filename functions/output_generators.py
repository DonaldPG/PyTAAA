"""Output generation functions for PyTAAA.

This module contains functions for generating plots and other output artifacts
from portfolio computation results. These functions have side effects (file I/O)
and are separated from pure computation logic for testability.

Phase 4b1: Extracted from PortfolioPerformanceCalcs.py
Phase 4b3: Added compute_portfolio_metrics (pure computation)
Async phase: Added async_mode support via fire-and-forget subprocess.
"""

import logging
import numpy as np
from numpy import isnan
import datetime
import os
import pickle
import subprocess
import sys
import tempfile
from typing import Dict, List, Any, Optional

logger = logging.getLogger(__name__)

import matplotlib

from functions.GetParams import get_json_params
matplotlib.use('Agg')
from matplotlib import pylab as plt

# Set DPI for inline plots and saved figures
plt.rcParams['figure.figsize'] = (14, 8)
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 150

from functions.TAfunctions import (
    despike_2D,
    recentTrendAndMidTrendChannelFitWithAndWithoutGap
)
import functions.ystockquote as ysq


def write_portfolio_status_files(
    dailyNumberUptrendingStocks: np.ndarray,
    activeCount: np.ndarray,
    datearray: np.ndarray,
    output_dir: str
) -> None:
    """Write portfolio status files for web display.
    
    Writes the number of uptrending stocks and active count for each date
    to a .params file that can be displayed on the web page.
    
    Args:
        dailyNumberUptrendingStocks: Count of uptrending stocks per day (n_days,)
        activeCount: Count of active (non-NaN) stocks per day (n_days,)
        datearray: Array of datetime objects for each day (n_days,)
        output_dir: Directory to write status file
    
    Returns:
        None (writes file to output_dir)
    
    Side Effects:
        - Writes pyTAAAweb_numberUptrendingStocks_status.params to output_dir
        - Prints success/error messages to stdout
    """
    try:
        filepath = os.path.join(output_dir, "pyTAAAweb_numberUptrendingStocks_status.params")
        textmessage = ""
        for jj in range(dailyNumberUptrendingStocks.shape[0]):
            textmessage = textmessage + str(datearray[jj]) + "  " + \
                         str(dailyNumberUptrendingStocks[jj]) + "  " + \
                         str(activeCount[jj]) + "\n"
        with open(filepath, "w") as f:
            f.write(textmessage)
        print(
            f" Successfully updated to pyTAAAweb_numberUptrendingStocks_status.params at "
            f"{datetime.datetime.now().strftime('%A, %d. %B %Y %I:%M%p')}"
        )
        print("")
    except Exception as e:
        print(" Error: unable to update pyTAAAweb_numberUptrendingStocks_status.params")
        print(f" Exception: {e}")
        print("")


def write_rank_list_html(
    json_fn: str,
    symbols: List[str],
    adjClose: np.ndarray,
    signal2D_daily: np.ndarray,
    monthgainlossweight: np.ndarray,
    datearray: Optional[np.ndarray] = None,
) -> None:
    """Write the composite pyTAAAweb_RankList.txt for the webpage.

    Restores the behaviour of the legacy ``sharpeWeightedRank_2D(
    makeQCPlots=True)`` block that was removed during refactoring.
    The file contains two sections:

    1. Hypothetical-trades HTML – read from
       ``<p_store>/PyTAAA_hypothetical_trades.txt`` (written by
       ``trade_today()`` on the *previous* run).  If the file does not
       exist the section is omitted silently.
    2. Rank-table HTML – built from the already-computed weights and
       signals; symbols are ordered by current weight (highest first).

    The combined HTML is written to
    ``<webpage_dir>/pyTAAAweb_RankList.txt``, which
    ``WriteWebPage_pi.writeWebPage()`` reads each run.

    Args:
        json_fn: Path to the JSON configuration file.
        symbols: List of stock ticker symbols (n_stocks,).
        adjClose: Adjusted close prices array (n_stocks, n_days).
        signal2D_daily: Daily uptrend signal array (n_stocks, n_days);
            1 = uptrending, 0 = downtrending.
        monthgainlossweight: Portfolio weight array (n_stocks, n_days).

    Returns:
        None

    Side Effects:
        - Reads ``<p_store>/PyTAAA_hypothetical_trades.txt`` if present.
        - Writes ``<webpage_dir>/pyTAAAweb_RankList.txt``.
        - Prints success or error messages to stdout.
    """
    from functions.GetParams import (
        get_performance_store, get_webpage_store,
    )

    p_store = get_performance_store(json_fn)
    webpage_dir = get_webpage_store(json_fn)

    ############################################################
    # Section 1 — hypothetical-trades HTML
    # Read plain-text file written by trade_today() on prior run.
    ############################################################
    hypothetical_trades_html = ""
    hyp_filepath = os.path.join(
        p_store, "PyTAAA_hypothetical_trades.txt"
    )
    try:
        with open(hyp_filepath, "r") as f:
            lines = f.readlines()
        # Convert plain text to HTML: spaces → &nbsp;, newlines → <br>.
        html_lines = ""
        for line in lines:
            # Preserve leading spaces by replacing them with &nbsp;.
            html_line = line.rstrip("\n").replace(" ", "&nbsp;")
            html_lines += html_line + "<br>"
        hypothetical_trades_html = (
            "\n\n\n<font face='courier new' size=5>"
            "<p>PyTAAA_hypothetical_trades (if performed today):"
            "</p></h3><font face='courier new' size=4><pre>"
            + html_lines
            + "</pre></p></h3><font face='courier new' size=4>"
            "         \n\n"
        )
    except FileNotFoundError:
        print(
            " ... write_rank_list_html: "
            "PyTAAA_hypothetical_trades.txt not found, "
            "omitting hypothetical trades section"
        )
    except Exception as e:
        print(
            f" ... write_rank_list_html: "
            f"could not read hypothetical trades file: {e}"
        )

    ############################################################
    # Section 2 — rank-table HTML
    # Load company names via read_company_names_local() which resolves
    # the correct filename (Naz100_companyNames.txt / SP500_companyNames.txt).
    ############################################################
    from functions.readSymbols import read_company_names_local
    try:
        companySymbolList, companyNameList = read_company_names_local(
            json_fn, verbose=False
        )
    except Exception as e:
        print(
            f" ... write_rank_list_html: "
            f"could not load company names: {e}"
        )
        companySymbolList = []
        companyNameList = []

    # Today's weights (last column) and month-start weights (first
    # trading day of the current calendar month).
    last_weights = monthgainlossweight[:, -1]

    _n_days_all = monthgainlossweight.shape[1]
    _month_start_idx = _n_days_all - 1  # safe fallback: use today
    if datearray is not None and len(datearray) > 0:
        try:
            _last_d = datearray[-1]
            _cur_yr = _last_d.year if hasattr(_last_d, 'year') else _last_d.item().year
            _cur_mo = _last_d.month if hasattr(_last_d, 'month') else _last_d.item().month
            for _d_idx, _d in enumerate(datearray):
                _dy = _d.year if hasattr(_d, 'year') else _d.item().year
                _dm = _d.month if hasattr(_d, 'month') else _d.item().month
                if _dy == _cur_yr and _dm == _cur_mo:
                    _month_start_idx = _d_idx
                    break
        except Exception:
            pass  # Keep fallback index.
    weights_month_start = monthgainlossweight[:, _month_start_idx]

    ############################################################
    # Compute "Rank (start of month)" — must be consistent with
    # "Wt (mo start)" the same way rank_today is consistent with
    # Wt (today): use a single shared sort that uses the same
    # primary/secondary keys that actually determined the weights.
    #
    # Primary key  : was the stock selected at month start?
    #                (weights_month_start > 0)
    # Secondary key: Sharpe computed over the window ending at the
    #                month-start trading day (_sharpe_mo_start).
    #
    # This guarantees ranks 1..numberStocksTraded == stocks with
    # non-zero Wt (mo start), matching how sharpeWeightedRank_2D
    # assigned those weights.
    ############################################################
    from math import sqrt as _sqrt
    _params_mo = {}
    try:
        _params_mo = get_json_params(json_fn)
        _long_period_mo = int(_params_mo.get("LongPeriod", 65))
    except Exception:
        _params_mo = {}
        _long_period_mo = 65

    _n_stocks_mo = adjClose.shape[0]
    _n_days_mo = adjClose.shape[1]
    _lookback_mo = min(_long_period_mo, _n_days_mo - 1)

    # Daily gain/loss ratios: shape (n_stocks, n_days).
    _daily_gl = np.ones((_n_stocks_mo, _n_days_mo), dtype=float)
    _daily_gl[:, 1:] = adjClose[:, 1:] / adjClose[:, :-1]
    _daily_gl = np.nan_to_num(_daily_gl, nan=1.0, posinf=1.0, neginf=1.0)

    # Sharpe at today's date — used for Rank (today) / Wt (today).
    _start_today = max(0, _n_days_mo - _lookback_mo - 1)
    _returns_today = _daily_gl[:, _start_today:-1] - 1.0
    _mean_today = np.nanmean(_returns_today, axis=1)
    _std_today  = np.nanstd(_returns_today, axis=1, ddof=1)
    _std_today[_std_today == 0.0] = np.nan
    _sharpe_mo = np.nan_to_num(
        _mean_today / _std_today * _sqrt(252), nan=0.0
    )

    # Sharpe at the month-start trading day — used for
    # Rank (start of month). Window ends 1 day before _month_start_idx
    # (same convention as the "today" window above).
    _ms = _month_start_idx  # shorthand
    if _ms > 0:
        _start_ms = max(0, _ms - _lookback_mo)
        _returns_ms = _daily_gl[:, _start_ms:_ms] - 1.0
        _mean_ms = np.nanmean(_returns_ms, axis=1)
        _std_ms  = np.nanstd(_returns_ms, axis=1, ddof=1)
        _std_ms[_std_ms == 0.0] = np.nan
        _sharpe_mo_start = np.nan_to_num(
            _mean_ms / _std_ms * _sqrt(252), nan=0.0
        )
    else:
        # Month start IS day 0 — no history; fall back to today's Sharpe.
        _sharpe_mo_start = _sharpe_mo.copy()

    # CASH is not ranked (forced to bottom-most rank).
    _cash_mask = np.array(
        [s.strip() == "CASH" for s in symbols], dtype=bool
    )
    _sharpe_mo[_cash_mask] = -np.inf
    _sharpe_mo_start[_cash_mask] = -np.inf

    # Stocks not in the current index (ex-members still in the HDF5
    # price store) must be excluded from both ranking and display.
    # companySymbolList is already the authoritative current-member
    # list loaded from Naz100_companyNames.txt / SP500_companyNames.txt.
    _in_index_mask = np.array(
        [s.strip() in companySymbolList for s in symbols], dtype=bool
    )
    _sharpe_mo[~_in_index_mask & ~_cash_mask] = -np.inf
    _sharpe_mo_start[~_in_index_mask & ~_cash_mask] = -np.inf

    def _ma1_sharpe_tie_break() -> np.ndarray:
        """Return MA1-window Sharpe values for deterministic HMA tie-breaks."""
        _ma1_days = int(_params_mo.get("MA1", max(20, _lookback_mo)))
        _ma1_days = max(1, min(_ma1_days, max(1, _n_days_mo - 1)))
        _start_ma1 = max(0, _n_days_mo - _ma1_days - 1)
        _returns_ma1 = _daily_gl[:, _start_ma1:-1] - 1.0
        _mean_ma1 = np.nanmean(_returns_ma1, axis=1)
        _std_ma1 = np.nanstd(_returns_ma1, axis=1, ddof=1)
        _std_ma1[_std_ma1 == 0.0] = np.nan
        _sharpe_ma1 = np.nan_to_num(
            _mean_ma1 / _std_ma1 * _sqrt(252), nan=0.0
        )
        _sharpe_ma1[_cash_mask] = -np.inf
        _sharpe_ma1[~_in_index_mask & ~_cash_mask] = -np.inf
        return _sharpe_ma1

    def _rank_from_weights(weight_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Build deterministic in-index ranks from a weight vector.

        For HMA tables, equal weight or equal rank values are resolved by the
        MA1-window Sharpe ratio rather than by ticker-name alphabetization.
        """
        _eligible = [
            ji for ji in range(_n_stocks_mo)
            if _in_index_mask[ji] and (not _cash_mask[ji])
        ]
        _ma1_tie_break = _ma1_sharpe_tie_break()
        _sorted = sorted(
            _eligible,
            key=lambda ji: (
                float(weight_vec[ji]) <= 0.0,
                -float(weight_vec[ji]),
                -float(_ma1_tie_break[ji]),
                ji,
            ),
        )
        _rank = np.zeros(_n_stocks_mo, dtype=int)
        for _r, _ji in enumerate(_sorted, 1):
            _rank[_ji] = _r
        return _rank, np.array(_sorted, dtype=int)

    ############################################################
    # Compute "Rank (today)" and "Wt (today)" from a single shared
    # sort order so they are definitionally consistent:
    #   rank 1..numberStocksTraded → non-zero Wt (today)
    #   rank >numberStocksTraded  → Wt (today) == 0.000
    #
    # Only in-index non-CASH stocks receive real scores.
    # Primary sort key : today's daily signal (1=up > 0=down).
    # Secondary sort key: _sharpe_mo (descending).
    # All other stocks (ex-index, CASH) receive score -inf and
    # rank at the bottom.
    ############################################################
    try:
        _num_stocks_traded = int(
            _params_mo.get("numberStocksTraded", 7)
        )
        _max_wt_factor = float(
            _params_mo.get("max_weight_factor", 3.0)
        )
        _min_wt_factor = float(
            _params_mo.get("min_weight_factor", 0.3)
        )
        _abs_max_wt = float(
            _params_mo.get("absolute_max_weight", 0.9)
        )
        _stock_weight_method_mo = str(
            _params_mo.get(
                "stockWeightMethod", "delta_rank_sharpe_weight"
            )
        )
    except Exception:
        _num_stocks_traded = 7
        _max_wt_factor = 3.0
        _min_wt_factor = 0.3
        _abs_max_wt = 0.9
        _stock_weight_method_mo = "delta_rank_sharpe_weight"

    _is_hma_table_mode = (
        str(_params_mo.get("uptrendSignalMethod", "")) == "HMAs"
        and str(_params_mo.get("stockList", "")) in ("SP500", "Naz100")
    )

    if _is_hma_table_mode:
        # HMA tables must reflect the exact backtest-held weights so
        # month-start and today columns are internally consistent.
        weights_today = last_weights.copy()
        rank_today, _today_sort_order = _rank_from_weights(weights_today)
        rank_month_start, sort_order = _rank_from_weights(weights_month_start)

        # On the first trading day, month start is today by definition.
        if _month_start_idx == (_n_days_all - 1):
            weights_month_start = weights_today.copy()
            rank_month_start = rank_today.copy()
            sort_order = _today_sort_order
    else:
        _today_signal_arr = signal2D_daily[:, -1]   # 0.0 or 1.0

        # Build a score for every stock; only in-index non-CASH get real
        # values. ex-index and CASH go to -inf so they tail the ranking.
        _active_for_rank = _in_index_mask & ~_cash_mask
        _rank_score_today = np.full(_n_stocks_mo, -np.inf)
        _rank_score_today[_active_for_rank] = (
            _today_signal_arr[_active_for_rank] * 1000.0
            + _sharpe_mo[_active_for_rank]
        )

        # Single shared sort order — used for BOTH rank and weight.
        _today_sort_order = np.argsort(-_rank_score_today, kind="stable")

        # Rank (today): 1-based position within in-index stocks only,
        # matching the same ordering used to select Wt (today) stocks.
        # ex-index stocks are excluded from the count (rank stays 0).
        rank_today = np.zeros(_n_stocks_mo, dtype=int)
        _today_rank_ctr = 0
        for _ji in _today_sort_order:
            if _in_index_mask[_ji]:
                _today_rank_ctr += 1
                rank_today[_ji] = _today_rank_ctr

        # Wt (today): walk the same sort order, collect only uptrending
        # in-index stocks until we have numberStocksTraded selected.
        weights_today = np.zeros(_n_stocks_mo, dtype=float)
        _selected_today = []
        for _ji in _today_sort_order:
            if (_today_signal_arr[_ji] > 0) and _active_for_rank[_ji]:
                _selected_today.append(_ji)
                if len(_selected_today) == _num_stocks_traded:
                    break
        if _selected_today:
            _sel_idx = np.array(_selected_today, dtype=int)
            # Assign weights using the configured stockWeightMethod so
            # that Wt (today) is consistent with Wt (mo start).
            if _stock_weight_method_mo == "equal_weight":
                _cw = np.ones(len(_sel_idx)) / len(_sel_idx)
            else:
                # Sharpe-proportional with min/max clipping (matches
                # sharpeWeightedRank_2D / abs_sharpe_weight behaviour).
                _sel_sharpe = np.nan_to_num(
                    _sharpe_mo[_sel_idx], nan=0.0
                )
                if _sel_sharpe.sum() == 0:
                    _raw_wt = np.ones(len(_sel_idx)) / len(_sel_idx)
                else:
                    _raw_wt = _sel_sharpe / _sel_sharpe.sum()
                _eq_wt = 1.0 / len(_sel_idx)
                _cw = np.clip(
                    _raw_wt,
                    _min_wt_factor * _eq_wt,
                    min(_max_wt_factor * _eq_wt, _abs_max_wt),
                )
                if _cw.sum() > 0:
                    _cw /= _cw.sum()
                else:
                    _cw = np.ones(len(_sel_idx)) / len(_sel_idx)
            weights_today[_sel_idx] = _cw

        # Table display order for month-start: walk the global sort of
        # _rank_score_mo, keeping only in-index stocks.
        _active_for_mo = _in_index_mask & ~_cash_mask
        _rank_score_mo = np.full(_n_stocks_mo, -np.inf)
        _rank_score_mo[_active_for_mo] = (
            (weights_month_start[_active_for_mo] > 0).astype(float) * 1000.0
            + _sharpe_mo_start[_active_for_mo]
        )
        # sort_order: in-index stocks in descending _rank_score_mo order.
        sort_order = np.array(
            [j for j in np.argsort(-_rank_score_mo, kind="stable")
             if _in_index_mask[j]]
        )
        # Rank (start of month): 1-based position within the displayed
        # in-index set. Stocks with weight = 0 are ranked beyond Wt-holders.
        rank_month_start = np.zeros(_n_stocks_mo, dtype=int)
        for _r, _ji in enumerate(sort_order, 1):
            rank_month_start[_ji] = _r

    # Column header widths (px).  Text wrapping is allowed inside cells.
    _COL_RANK_MO   = 60
    _COL_RANK_NOW  = 60
    _COL_SYMBOL    = 60
    _COL_COMPANY   = 180
    _COL_WEIGHT_MO = 60
    _COL_WEIGHT    = 60
    _COL_PRICE     = 80
    _COL_TREND     = 50

    def _th(label: str, width: int) -> str:
        """Return a header cell with fixed width and text wrapping."""
        return (
            f"<td style='width:{width}px; max-width:{width}px; "
            f"word-wrap:break-word; white-space:normal'>"
            f"{label}</td>"
        )

    def _td(content: str, width: int) -> str:
        """Return a data cell with fixed width."""
        return (
            f"<td style='width:{width}px; max-width:{width}px; "
            f"word-wrap:break-word; white-space:normal'>"
            f"{content}</td>"
        )

    rank_text = (
        "<div id='rank_table_container'><h3>"
        "<p>Current stocks, with ranks, weights, and prices "
        "are :</p></h3>"
        "<font face='courier new' size=3>"
        "<table border='1' style='border-collapse:collapse;'>"
        "<tr>"
        + _th("Rank (start of month)", _COL_RANK_MO)
        + _th("Rank (today)", _COL_RANK_NOW)
        + _th("Symbol", _COL_SYMBOL)
        + _th("Company", _COL_COMPANY)
        + _th("Wt (mo start)", _COL_WEIGHT_MO)
        + _th("Wt (today)", _COL_WEIGHT)
        + _th("Price", _COL_PRICE)
        + _th("Trend", _COL_TREND)
        + "</tr>\n"
    )
    for j in sort_order:
        trend = "up" if signal2D_daily[j, -1] == 1.0 else "down"
        sym_stripped = symbols[j].strip()
        try:
            idx = companySymbolList.index(sym_stripped)
            company_name = companyNameList[idx]
        except (ValueError, IndexError):
            company_name = ""
        rank_text += (
            "<tr>"
            + _td(str(rank_month_start[j]), _COL_RANK_MO)
            + _td(str(rank_today[j]), _COL_RANK_NOW)
            + _td(sym_stripped, _COL_SYMBOL)
            + _td(company_name, _COL_COMPANY)
            + _td(f"{weights_month_start[j]:5.03f}", _COL_WEIGHT_MO)
            + _td(f"{weights_today[j]:5.03f}", _COL_WEIGHT)
            + _td(f"{adjClose[j, -1]:6.2f}", _COL_PRICE)
            + _td(trend, _COL_TREND)
            + "</tr>\n"
        )
    rank_text += "</table></div>\n"

    composite = hypothetical_trades_html + rank_text

    ############################################################
    # Write composite HTML to webpage store.
    ############################################################
    filepath = os.path.join(webpage_dir, "pyTAAAweb_RankList.txt")
    try:
        with open(filepath, "w") as f:
            f.write(composite)
        print(
            f" Successfully wrote pyTAAAweb_RankList.txt at "
            f"{datetime.datetime.now().strftime('%A, %d. %B %Y %I:%M%p')}"
        )
    except Exception as e:
        print(
            f" Error: unable to write pyTAAAweb_RankList.txt: {e}"
        )


def _generate_full_history_plots(
    adjClose: np.ndarray,
    symbols: List[str],
    datearray: np.ndarray,
    signal2D: np.ndarray,
    params: Dict[str, Any],
    output_dir: str,
    lowChannel: Optional[np.ndarray] = None,
    hiChannel: Optional[np.ndarray] = None,
) -> None:
    """Generate full-history PNG plots for all symbols (synchronous).

    Writes one ``0_<symbol>.png`` file per symbol into *output_dir*.
    Files less than 20 hours old are skipped.

    Args:
        adjClose: Adjusted close prices (n_symbols x n_days).
        symbols: List of stock ticker symbols.
        datearray: Array of datetime objects for each trading day.
        signal2D: Monthly uptrend signals (n_symbols x n_days).
        params: Parameter dictionary (requires ``LongPeriod``,
            ``stddevThreshold``, ``uptrendSignalMethod``).
        output_dir: Directory where PNG files are written.
        lowChannel: Optional low percentile channel (n_symbols x n_days).
        hiChannel: Optional high percentile channel (n_symbols x n_days).

    Returns:
        None
    """
    today = datetime.datetime.now()
    LongPeriod = params['LongPeriod']
    stddevThreshold = float(params['stddevThreshold'])
    uptrendSignalMethod = params['uptrendSignalMethod']

    for i in range(len(symbols)):
        plotfilepath = os.path.join(output_dir, f"0_{symbols[i]}.png")

        # Skip if less than 20 hours old
        if os.path.isfile(plotfilepath):
            mtime = datetime.datetime.fromtimestamp(
                os.path.getmtime(plotfilepath)
            )
            modified_time = datetime.datetime.now() - mtime
            modified_hours = (
                modified_time.days * 24 + modified_time.seconds / 3600
            )
            if modified_hours < 20.0:
                continue

        # Despike quotes for this symbol
        quotes = adjClose[i, :].copy().reshape(1, -1)
        quotes_despike = despike_2D(
            quotes, LongPeriod, stddevThreshold=stddevThreshold
        )

        plt.clf()
        plt.grid(True)
        plt.plot(datearray, adjClose[i, :])
        plt.plot(datearray, signal2D[i, :] * adjClose[i, -1], lw=.2)

        despiked_quotes = quotes_despike[0, :]
        if despiked_quotes[np.isnan(despiked_quotes)].shape[0] == 0:
            plt.plot(datearray, quotes_despike[0, :])

        if uptrendSignalMethod == 'percentileChannels' and lowChannel is not None:
            plt.plot(datearray, lowChannel[i, :], 'm-')
            plt.plot(datearray, hiChannel[i, :], 'm-')

        plot_text = str(adjClose[i, -7:])
        plt.text(datearray[50], 0, plot_text)

        x_range = datearray[-1] - datearray[0]
        text_x = datearray[0] + datetime.timedelta(x_range.days / 20.)
        adjClose_noNaNs = adjClose[i, :][~np.isnan(adjClose[i, :])]
        text_y = (
            (np.max(adjClose_noNaNs) - np.min(adjClose_noNaNs)) * .085
            + np.min(adjClose_noNaNs)
        )

        plt.text(
            text_x, text_y,
            f"most recent value from {datearray[-1]}\n"
            f"plotted at {today.strftime('%A, %d. %B %Y %I:%M%p')}\n"
            f"value = {adjClose[i, -1]}",
            fontsize=8
        )
        plt.title(f"{symbols[i]}\n{ysq.get_company_name(symbols[i])}")
        plt.yscale('log')

        print(f" ...inside PortfolioPerformanceCalcs... plotfilepath = {plotfilepath}")
        plt.savefig(plotfilepath, format='png')


def _generate_recent_plots(
    adjClose: np.ndarray,
    symbols: List[str],
    datearray: np.ndarray,
    signal2D: np.ndarray,
    signal2D_daily: np.ndarray,
    params: Dict[str, Any],
    output_dir: str,
    firstdate_index: int,
    lowChannel: Optional[np.ndarray] = None,
    hiChannel: Optional[np.ndarray] = None,
) -> None:
    """Generate recent-history PNG plots for all symbols (synchronous).

    Writes one ``0_recent_<symbol>.png`` file per symbol into *output_dir*.
    Files less than 20 hours old are skipped.

    Args:
        adjClose: Adjusted close prices (n_symbols x n_days).
        symbols: List of stock ticker symbols.
        datearray: Array of datetime objects for each trading day.
        signal2D: Monthly uptrend signals (n_symbols x n_days).
        signal2D_daily: Daily uptrend signals (n_symbols x n_days).
        params: Parameter dictionary.
        output_dir: Directory where PNG files are written.
        firstdate_index: Index of the first date for 2013+ recent plots.
        lowChannel: Optional low percentile channel (n_symbols x n_days).
        hiChannel: Optional high percentile channel (n_symbols x n_days).

    Returns:
        None
    """
    today = datetime.datetime.now()
    LongPeriod = params['LongPeriod']
    stddevThreshold = float(params['stddevThreshold'])
    uptrendSignalMethod = params['uptrendSignalMethod']

    for i in range(len(symbols)):
        plotfilepath = os.path.join(output_dir, f"0_recent_{symbols[i]}.png")

        # Skip if less than 20 hours old
        if os.path.isfile(plotfilepath):
            mtime = datetime.datetime.fromtimestamp(
                os.path.getmtime(plotfilepath)
            )
            modified_time = datetime.datetime.now() - mtime
            modified_hours = (
                modified_time.days * 24 + modified_time.seconds / 3600
            )
            if modified_hours < 20.0:
                continue

        quotes = adjClose[i, :].copy().reshape(1, -1)
        quotes_despike = despike_2D(
            quotes, LongPeriod, stddevThreshold=stddevThreshold
        )
        quotes_despike *= (
            quotes[0, firstdate_index]
            / quotes_despike[0, firstdate_index]
        )

        lowerTrend, upperTrend, NoGapLowerTrend, NoGapUpperTrend = \
            recentTrendAndMidTrendChannelFitWithAndWithoutGap(
                adjClose[i, :],
                minperiod=params['minperiod'],
                maxperiod=params['maxperiod'],
                incperiod=params['incperiod'],
                numdaysinfit=params['numdaysinfit'],
                numdaysinfit2=params['numdaysinfit2'],
                offset=params['offset']
            )

        try:
            plt.figure(10)
            plt.clf()
            plt.grid(True)

            plt.plot(
                datearray[firstdate_index:],
                signal2D[i, firstdate_index:] * adjClose[i, -1],
                lw=.25, alpha=.6
            )
            plt.plot(
                datearray[firstdate_index:],
                signal2D_daily[i, firstdate_index:] * adjClose[i, -1],
                lw=.25, alpha=.6
            )
            plt.plot(
                datearray[firstdate_index:],
                quotes_despike[0, firstdate_index:],
                lw=.15
            )

            adjClose_noNaNs = adjClose[i, :][~np.isnan(adjClose[i, :])]
            ymax = np.around(np.max(adjClose_noNaNs[firstdate_index:]) * 1.1)

            if uptrendSignalMethod == 'percentileChannels' and lowChannel is not None:
                ymin = np.around(
                    np.min(lowChannel[i, firstdate_index:]) * 0.85
                )
            else:
                ymin = np.around(
                    np.min(adjClose[i, firstdate_index:]) * 0.90
                )

            plt.ylim((ymin, ymax))
            xmin = datearray[firstdate_index]
            xmax = datearray[-1] + datetime.timedelta(10)
            plt.xlim((xmin, xmax))

            if uptrendSignalMethod == 'percentileChannels' and lowChannel is not None:
                plt.plot(
                    datearray[firstdate_index:],
                    lowChannel[i, firstdate_index:], 'm-'
                )
                plt.plot(
                    datearray[firstdate_index:],
                    hiChannel[i, firstdate_index:], 'm-'
                )

            relativedates = list(
                range(
                    -params['numdaysinfit'] - params['offset'],
                    -params['offset'] + 1
                )
            )
            plt.plot(np.array(datearray)[relativedates], upperTrend, 'y-', lw=.5)
            plt.plot(np.array(datearray)[relativedates], lowerTrend, 'y-', lw=.5)
            plt.plot(
                [datearray[-1]],
                [(upperTrend[-1] + lowerTrend[-1]) / 2.],
                'y.', ms=10, alpha=.6
            )

            plt.plot(
                np.array(datearray)[-params['numdaysinfit2']:],
                NoGapUpperTrend, ls='-', c=(0, 0, 1), lw=1.
            )
            plt.plot(
                np.array(datearray)[-params['numdaysinfit2']:],
                NoGapLowerTrend, ls='-', c=(0, 0, 1), lw=1.
            )
            plt.plot(
                [datearray[-1]],
                [(NoGapUpperTrend[-1] + NoGapLowerTrend[-1]) / 2.],
                '.', c=(0, 0, 1), ms=10, alpha=.6
            )

            plt.plot(
                datearray[firstdate_index:],
                adjClose[i, firstdate_index:], 'k-', lw=.5
            )

            plot_text = str(adjClose[i, -7:])
            plt.text(
                datearray[firstdate_index + 10], ymin, plot_text, fontsize=10
            )

            x_range = datearray[-1] - datearray[firstdate_index]
            text_x = datearray[firstdate_index] + datetime.timedelta(
                x_range.days / 20.
            )
            text_y = (ymax - ymin) * .085 + ymin

            plt.text(
                text_x, text_y,
                f"most recent value from {datearray[-1]}\n"
                f"plotted at {today.strftime('%A, %d. %B %Y %I:%M%p')}\n"
                f"value = {adjClose[i, -1]}",
                fontsize=8
            )
            plt.title(f"{symbols[i]}\n{ysq.get_company_name(symbols[i])}")

            plt.tick_params(axis='both', which='major', labelsize=8)
            plt.tick_params(axis='both', which='minor', labelsize=6)

            print(f" ...inside PortfolioPerformanceCalcs... plotfilepath = {plotfilepath}")
            plt.savefig(plotfilepath, format='png')

        except Exception as e:
            print(
                f" ERROR in PortfolioPerformanceCalcs -- no plot generated "
                f"for symbol {symbols[i]}"
            )
            print(f" Exception: {e}")


def _spawn_background_plot_generation(
    adjClose: np.ndarray,
    symbols: List[str],
    datearray: np.ndarray,
    signal2D: np.ndarray,
    signal2D_daily: np.ndarray,
    params: Dict[str, Any],
    output_dir: str,
    max_workers: int = 2,
    lowChannel: Optional[np.ndarray] = None,
    hiChannel: Optional[np.ndarray] = None,
) -> None:
    """Serialize plot data and spawn a detached background process.

    Writes plot data to a temporary pickle file then launches
    ``functions/background_plot_generator.py`` as a fully detached
    subprocess (new session, stdout/stderr redirected to a log file).
    Returns immediately; the caller does not wait for plot generation.

    Args:
        adjClose: Adjusted close prices (n_symbols x n_days).
        symbols: List of stock ticker symbols.
        datearray: Array of datetime objects for each trading day.
        signal2D: Monthly uptrend signals (n_symbols x n_days).
        signal2D_daily: Daily uptrend signals (n_symbols x n_days).
        params: Parameter dictionary.
        output_dir: Directory where PNG files will be written.
        max_workers: Number of parallel worker processes.
        lowChannel: Optional low percentile channel.
        hiChannel: Optional high percentile channel.

    Returns:
        None

    Side Effects:
        - Creates a temporary pickle file (deleted by the subprocess).
        - Spawns a detached background process.
        - Writes subprocess stdout/stderr to ``plot_generation.log``
          in *output_dir*.
    """
    # Serialize data to a temporary pickle file
    data = {
        'adjClose': adjClose,
        'symbols': symbols,
        'datearray': datearray,
        'signal2D': signal2D,
        'signal2D_daily': signal2D_daily,
        'params': params,
        'output_dir': output_dir,
    }
    if lowChannel is not None:
        data['lowChannel'] = lowChannel
    if hiChannel is not None:
        data['hiChannel'] = hiChannel

    fd, data_file = tempfile.mkstemp(suffix='.pkl', prefix='pytaaa_plots_')
    try:
        with os.fdopen(fd, 'wb') as fh:
            pickle.dump(data, fh)
    except Exception:
        try:
            os.remove(data_file)
        except OSError:
            pass
        raise

    # Determine path to the background_plot_generator module
    generator_module = os.path.join(
        os.path.dirname(__file__), 'background_plot_generator.py'
    )
    log_file = os.path.join(output_dir, 'plot_generation.log')

    # Get project root directory (parent of 'functions' folder)
    project_root = os.path.dirname(os.path.dirname(__file__))
    
    # Set up environment with PYTHONPATH
    env = os.environ.copy()
    if 'PYTHONPATH' in env:
        env['PYTHONPATH'] = f"{project_root}{os.pathsep}{env['PYTHONPATH']}"
    else:
        env['PYTHONPATH'] = project_root

    cmd = [
        sys.executable,
        generator_module,
        '--data-file', data_file,
        '--max-workers', str(max_workers),
    ]

    with open(log_file, 'w') as log_fh:
        log_fh.write(
            f"[{datetime.datetime.now().isoformat()}] "
            f"Spawning background plot generation\n"
        )

    # Launch a fully detached process (new session, no stdin)
    with open(log_file, 'a') as log_fh:
        subprocess.Popen(
            cmd,
            stdout=log_fh,
            stderr=log_fh,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
            env=env,
        )

    print(
        f" [async] Background plot generation started "
        f"(max_workers={max_workers}). Log: {log_file}"
    )


def generate_portfolio_plots(
    adjClose: np.ndarray,
    symbols: List[str],
    datearray: np.ndarray,
    signal2D: np.ndarray,
    signal2D_daily: np.ndarray,
    params: Dict[str, Any],
    output_dir: str,
    lowChannel: Optional[np.ndarray] = None,
    hiChannel: Optional[np.ndarray] = None,
    async_mode: bool = False,
    max_workers: int = 2,
) -> None:
    """Generate all portfolio plots for web display.
    
    Creates two types of plots for each symbol:
    1. Full history plots (0_<symbol>.png)
    2. Recent 2-year plots with trend channels (0_recent_<symbol>.png)
    
    Plot generation is conditional on time of day to avoid excessive CPU usage
    during market hours. Plots are skipped if less than 20 hours old.

    When *async_mode* is ``True``, plot data is serialized to a temporary
    file and a detached background process is spawned via
    :func:`_spawn_background_plot_generation`.  The main program returns
    immediately without waiting for plots to finish.
    
    Args:
        adjClose: Adjusted close prices (n_symbols x n_days)
        symbols: List of stock symbols
        datearray: Array of datetime objects for each day
        signal2D: Monthly uptrend signals (n_symbols x n_days)
        signal2D_daily: Daily uptrend signals (n_symbols x n_days)
        params: Dictionary of parameters including:
            - LongPeriod: Period for despiking
            - stddevThreshold: Threshold for despike detection
            - uptrendSignalMethod: 'percentileChannels' or other
            - minperiod, maxperiod, incperiod: Channel fit parameters
            - numdaysinfit, numdaysinfit2: Days in channel fit
            - offset: Offset for channel fit
        output_dir: Directory to write PNG files
        lowChannel: Optional low percentile channel (if percentileChannels method)
        hiChannel: Optional high percentile channel (if percentileChannels method)
        async_mode: If ``True``, spawn a detached background process and
            return immediately.  If ``False`` (default), generate plots
            synchronously.
        max_workers: Number of parallel worker processes used in async mode.
    
    Returns:
        None (writes PNG files to output_dir)
    
    Side Effects:
        - Writes ~200 PNG files (2 per symbol) to output_dir (sync mode)
        - Spawns detached background process (async mode)
        - Prints progress messages to stdout
    """
    if os.environ.get("PYTAAA_SKIP_PLOTS") == "1":
        print(" [gate] Portfolio plot generation skipped")
        return

    ##########################################################################
    # Async mode: fire-and-forget background process
    ##########################################################################
    if async_mode:
        _spawn_background_plot_generation(
            adjClose, symbols, datearray, signal2D, signal2D_daily,
            params, output_dir,
            max_workers=max_workers,
            lowChannel=lowChannel,
            hiChannel=hiChannel,
        )
        return

    ##########################################################################
    # Synchronous mode (default): generate plots inline
    ##########################################################################

    # Determine first date index for recent plots using recent_plot_start_date parameter
    recent_plot_start_date = params.get('recent_plot_start_date')
    if recent_plot_start_date is None:
        # Fallback to default if parameter not in params dict.
        # Convert to date() so comparison with datearray entries
        # (datetime.date) does not raise a TypeError.
        recent_plot_start_date = (
            datetime.datetime.now() - datetime.timedelta(days=4 * 365)
        ).date()
    
    firstdate_index = 0
    for ii in range(len(datearray)):
        if datearray[ii] >= recent_plot_start_date:
            firstdate_index = ii
            break

    # 1. Full history plots
    _generate_full_history_plots(
        adjClose, symbols, datearray, signal2D, params, output_dir,
        lowChannel=lowChannel, hiChannel=hiChannel,
    )

    # 2. Recent (2-year) plots with trend channels
    _generate_recent_plots(
        adjClose, symbols, datearray, signal2D, signal2D_daily,
        params, output_dir, firstdate_index,
        lowChannel=lowChannel, hiChannel=hiChannel,
    )


def compute_portfolio_metrics(
    adjClose: np.ndarray,
    symbols: List[str],
    datearray: np.ndarray,
    params: Dict[str, Any],
    json_fn: str,
    active_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Pure computation function for portfolio metrics.
    
    Computes all portfolio metrics including gains/losses, signals, weights,
    and portfolio values. This function has no side effects (no I/O, no prints)
    to enable testing and verification of computation logic.
    
    Args:
        adjClose: Adjusted closing prices (n_stocks, n_days)
        symbols: List of stock symbols (n_stocks,)
        datearray: Array of datetime objects (n_days,)
        params: Dictionary of parameters from JSON config
        json_fn: Path to JSON config file (for sharpeWeightedRank_2D)
    
    Returns:
        Dictionary containing all computed portfolio metrics:
            - gainloss: Daily gain/loss ratios (n_stocks, n_days)
            - value: Buy-and-hold values (n_stocks, n_days)
            - BuyHoldFinalValue: Final B&H portfolio value (scalar)
            - lastEmptyPriceIndex: Last index with constant price (n_stocks,)
            - activeCount: Count of active stocks per day (n_days,)
            - monthgainloss: Monthly gain/loss ratios (n_stocks, n_days)
            - signal2D: Uptrending signal (n_stocks, n_days)
            - signal2D_daily: Daily uptrending signal (n_stocks, n_days)
            - numberStocks: Count of uptrending stocks per day (n_days,)
            - dailyNumberUptrendingStocks: Same as numberStocks (n_days,)
            - lowChannel: Lower channel (optional, n_stocks, n_days)
            - hiChannel: Upper channel (optional, n_stocks, n_days)
            - monthgainlossweight: Portfolio weights (n_stocks, n_days)
            - monthvalue: Portfolio values (n_stocks, n_days)
            - numberSharesCalc: Number of shares (n_stocks, n_days)
            - last_symbols_text: List of currently held symbols
            - last_symbols_weight: List of current weights
            - last_symbols_price: List of current prices
    """
    
    #############################################################################
    # Phase 1: Initialize arrays (placeholder)
    #############################################################################
    
    # Note: gainloss will be computed after despiking in Phase 2b
    # This placeholder section is kept for organizational clarity
    activeCount = np.zeros(adjClose.shape[1], dtype=float)
    numberSharesCalc = np.zeros((adjClose.shape[0], adjClose.shape[1]), dtype=float)
    
    #############################################################################
    # Phase 2: Extract parameters
    #############################################################################
    
    monthsToHold = params['monthsToHold']
    numberStocksTraded = params['numberStocksTraded']
    LongPeriod = params['LongPeriod']
    stddevThreshold = float(params['stddevThreshold'])
    rankThresholdPct = float(params['rankThresholdPct'])
    riskDownside_min = float(params['riskDownside_min'])
    riskDownside_max = float(params['riskDownside_max'])
    
    #############################################################################
    # Phase 2b: Apply despike filter to remove interpolated/anomalous data
    #############################################################################
    
    # Apply despike_2D to detect and filter out stocks with interpolated or
    # linear-trending prices that would artificially inflate Sharpe ratios
    # (e.g., JEF 2015-2018 with linearly interpolated missing data)
    adjClose_despike = despike_2D(adjClose, LongPeriod, stddevThreshold=stddevThreshold)
    
    # Compute gainloss from despiked prices
    gainloss = np.ones((adjClose.shape[0], adjClose.shape[1]), dtype=float)
    gainloss[:, 1:] = adjClose_despike[:, 1:] / adjClose_despike[:, :-1]
    gainloss[np.isnan(gainloss)] = 1.
    gainloss[np.isinf(gainloss)] = 1.
    value = 10000. * np.cumprod(gainloss, axis=1)

    # B&H: average only stocks that were actively in the index on each
    # date. active_mask[i, j] = True when stock i was a current index
    # member at date j. Without this filter, ex-index stocks whose
    # prices were infilled before/after index membership inflate the
    # B&H benchmark.
    # active_mask is bool (True = real price, False = infilled);
    # zero-out infilled rows by setting them to NaN before nanmean.
    if active_mask is not None:
        _value_masked = value.copy()
        _value_masked[~active_mask] = np.nan
        BuyHoldFinalValue = float(np.nanmean(_value_masked[:, -1]))
    else:
        BuyHoldFinalValue = np.average(value, axis=0)[-1]
    
    lastEmptyPriceIndex = np.zeros(adjClose.shape[0], dtype=int)
    
    for ii in range(adjClose.shape[0]):
        # Take care of special case where constant share price is inserted at beginning
        index = np.argmax(np.clip(np.abs(gainloss[ii, :] - 1), 0, 1e-8)) - 1
        lastEmptyPriceIndex[ii] = index
        activeCount[lastEmptyPriceIndex[ii] + 1:] += 1
    
    # Remove NaN's from count for each day
    for ii in range(adjClose.shape[1]):
        numNaNs = (np.isnan(adjClose_despike[:, ii]))
        numNaNs = numNaNs[numNaNs == True].shape[0]
        activeCount[ii] = activeCount[ii] - np.clip(numNaNs, 0., 99999)
    
    #############################################################################
    # Phase 3: Compute monthly gain/loss
    #############################################################################
    
    monthgainloss = np.ones((adjClose.shape[0], adjClose.shape[1]), dtype=float)
    monthgainloss[:, LongPeriod:] = adjClose_despike[:, LongPeriod:] / adjClose_despike[:, :-LongPeriod]
    monthgainloss[isnan(monthgainloss)] = 1.
    
    #############################################################################
    # Phase 4: Compute signal for uptrending stocks
    #############################################################################
    
    # Import here to avoid circular dependency
    from functions.TAfunctions import computeSignal2D
    
    if params['uptrendSignalMethod'] == 'percentileChannels':
        signal2D, lowChannel, hiChannel = computeSignal2D(adjClose_despike, gainloss, params)
    else:
        signal_prices = adjClose_despike
        if (params["uptrendSignalMethod"] == "minmaxChannels"
                and params.get("minmaxSignalRule") == "mediumMidpoint"):
            signal_prices = adjClose
        signal2D = computeSignal2D(signal_prices, gainloss, params)
        lowChannel = None
        hiChannel = None
    
    signal2D_1 = signal2D.copy()

    # SP500 pre-2002 condition: Force 100% CASH allocation (overrides rolling window filter)
    if params.get('stockList') == 'SP500':
        print("\n   . DEBUG: Applying SP500 pre-2002 condition: Forcing 100% CASH allocation for all stocks before 2002-01-01")
        cutoff_date = datetime.date(2002, 1, 1)
        for date_idx in range(len(datearray)):
            if datearray[date_idx] < cutoff_date:
                # Zero all stock signals for 100% CASH allocation
                signal2D[:, date_idx] = 0.0

    signal2D_2 = signal2D.copy()
    iii,jjj = np.where(signal2D_1 != signal2D_2)

    print(
        "\n   . DEBUG: output_generators: Completed SP500 pre-2002 condition (if applicable). "
        "number of changed signals in signal2D = ", len(iii)
    )

    # SP500 pre-2002 condition: Force 100% CASH allocation (overrides rolling window filter)
    # Apply rolling window data quality filter (enabled by default to catch interpolated data)
    print(f"DEBUG: About to check enable_rolling_filter, value = {params.get('enable_rolling_filter', True)}")
    if params.get('enable_rolling_filter', True):  # Changed default to True for data quality
        from functions.rolling_window_filter import apply_rolling_window_filter
        print(" ... Applying rolling window data quality filter to detect interpolated data...")
        signal2D = apply_rolling_window_filter(
            adjClose_despike, signal2D, params.get('window_size', 50),
            symbols=symbols, datearray=datearray, verbose=False
        )
        print(" ... Rolling window filter complete")
    else:
        print("DEBUG: Rolling filter SKIPPED because enable_rolling_filter is False or not set")

    signal2D_3 = signal2D.copy()
    iii,jjj = np.where(signal2D_3 != signal2D_2)
    print(
        "\n   . DEBUG: output_generators: Completed rolling_window_filter application. "
         "number of changed signals in signal2D = ", len(iii)
    )

    # # SP500 pre-2002 condition: Force 100% CASH allocation
    # _params = get_json_params(json_fn)
    # if _params.get('stockList') == 'SP500':
    #     print("\n   . DEBUG: Applying SP500 pre-2002 condition: Forcing 100% CASH allocation for all stocks before 2002-01-01")
    #     cutoff_date = datetime.date(2002, 1, 1)
    #     for date_idx in range(len(datearray)):
    #         if datearray[date_idx] < cutoff_date:
    #             # Zero all stock signals for 100% CASH allocation
    #             signal2D[:, date_idx] = 0.0
    
    # Copy to daily signal
    signal2D_daily = signal2D.copy()
    
    # Hold signal constant for each month
    for jj in np.arange(1, adjClose.shape[1]):
        if not ((datearray[jj].month != datearray[jj - 1].month) and 
                (datearray[jj].month - 1) % monthsToHold == 0):
            signal2D[:, jj] = signal2D[:, jj - 1]

    # Transient overwrite check: ensure monthly-held signals at rebalance
    # dates were taken from the filtered daily signals (signal2D_daily).
    try:
        print(f"DEBUG ids post-fill: id(signal2D)={id(signal2D)}, id(signal2D_daily)={id(signal2D_daily)}")
        rebalance_indices = []
        for jj in range(1, adjClose.shape[1]):
            is_rebalance = (
                (datearray[jj].month != datearray[jj-1].month) and
                ((datearray[jj].month - 1) % monthsToHold == 0)
            )
            if is_rebalance:
                rebalance_indices.append(jj)
        mismatches = []
        for jj in rebalance_indices:
            if not np.array_equal(signal2D[:, jj], signal2D_daily[:, jj]):
                mismatches.append((jj, int(np.sum(signal2D_daily[:, jj] > 0)), int(np.sum(signal2D[:, jj] > 0))))
        if mismatches:
            print("\nOUTPUT_GENERATORS OVERWRITE ASSERT: mismatches at rebalance dates")
            for m in mismatches[:10]:
                print(m)
            raise AssertionError("Monthly signals differ from filtered daily signals after forward-fill in output_generators.py")
    except AssertionError:
        raise
    except Exception:
        # Be permissive if variables or shapes are unexpected
        pass
    
    # Apply index-membership mask: zero signals for stocks that are not
    # currently in the index (removed stocks have trailing NaN in HDF5
    # which become constant prices after cleaning — their signals must
    # be forced to 0 so they receive no portfolio weight).
    if active_mask is not None:
        n_masked = int(np.sum(~active_mask))
        signal2D[~active_mask] = 0
        signal2D_daily[~active_mask] = 0
        print(
            f"   . active_mask applied to signals: {n_masked} "
            f"(symbol,date) cells forced to signal=0"
        )

    numberStocks = np.sum(signal2D, axis=0)
    dailyNumberUptrendingStocks = np.sum(signal2D, axis=0)

    #############################################################################
    # Phase 5: Compute weights for each stock
    #############################################################################

    # 3-way dispatch based on stockWeightMethod config key.
    # AR-2: "delta_rank_sharpe_weight" currently uses a stub that calls
    # through to sharpeWeightedRank_2D; replace stub body to activate
    # the restored master algorithm.
    _stock_weight_method = params.get(
        "stockWeightMethod", "delta_rank_sharpe_weight"
    )

    signal2D_4before = signal2D.copy()

    if _stock_weight_method == "equal_weight":
        from functions.TAfunctions import UnWeightedRank_2D
        monthgainlossweight = UnWeightedRank_2D(
            datearray, adjClose_despike, signal2D,
            LongPeriod, numberStocksTraded,
            riskDownside_min, riskDownside_max, rankThresholdPct,
        )
    elif _stock_weight_method == "delta_rank_sharpe_weight":
        from functions.TAfunctions import delta_rank_sharpe_weight_2D
        monthgainlossweight = delta_rank_sharpe_weight_2D(
            json_fn, datearray, symbols, adjClose_despike,
            signal2D, signal2D_daily, LongPeriod, numberStocksTraded,
            riskDownside_min, riskDownside_max, rankThresholdPct,
            stddevThreshold=stddevThreshold,
            is_backtest=False, makeQCPlots=True,
            stockList=params.get("stockList", "SP500"),
        )
    elif _stock_weight_method == "abs_sharpe_weight":
        from functions.TAfunctions import sharpeWeightedRank_2D
        monthgainlossweight = sharpeWeightedRank_2D(
            json_fn, datearray, symbols, adjClose_despike,
            signal2D, signal2D_daily, LongPeriod, numberStocksTraded,
            riskDownside_min, riskDownside_max, rankThresholdPct,
            stddevThreshold=stddevThreshold,
            is_backtest=False, makeQCPlots=True,
            stockList=params.get("stockList", "SP500"),
        )
    else:
        raise ValueError(
            f"Unknown stockWeightMethod: {_stock_weight_method!r}"
        )

    signal2D_4after = signal2D.copy()
    iii,jjj = np.where(signal2D_4after != signal2D_4before)
    print(
        f"\n   . DEBUG: output_generators: Completed {_stock_weight_method}. "
        "number of changed signals in signal2D = ", len(iii)
    )
    del signal2D_4after
    del signal2D_4before
    del signal2D_3
    del signal2D_2
    del signal2D_1

    #############################################################################
    # Phase 6: Compute traded value of stock for each month
    #############################################################################
    
    monthvalue = value.copy()
    for ii in np.arange(1, monthgainloss.shape[1]):
        if ((datearray[ii].month != datearray[ii - 1].month) and 
            ((datearray[ii].month - 1) % monthsToHold == 0)):
            valuesum = np.sum(monthvalue[:, ii - 1])
            for jj in range(value.shape[0]):
                # Re-balance using weights (that sum to 1.0)
                monthvalue[jj, ii] = monthgainlossweight[jj, ii] * valuesum * gainloss[jj, ii]
        else:
            for jj in range(value.shape[0]):
                monthvalue[jj, ii] = monthvalue[jj, ii - 1] * gainloss[jj, ii]
    
    numberSharesCalc = monthvalue / adjClose_despike  # For info only
    
    #############################################################################
    # Phase 7: Extract current holdings
    #############################################################################
    
    last_symbols_text = []
    last_symbols_weight = []
    last_symbols_price = []
    for ii in range(len(symbols)):
        if monthgainlossweight[ii, -1] > 0:
            last_symbols_text.append(symbols[ii])
            last_symbols_weight.append(float(round(monthgainlossweight[ii, -1], 4)))
            # Use raw adjClose for today's market price, not adjClose_despike.
            # despike_2D can alter recent prices when a stock has had a sharp
            # move, causing calculateTrades to compute wrong share counts.
            last_symbols_price.append(float(round(adjClose[ii, -1], 2)))
    
    #############################################################################
    # Return all computed metrics
    #############################################################################
    
    result = {
        'gainloss': gainloss,
        'value': value,
        'BuyHoldFinalValue': BuyHoldFinalValue,
        'lastEmptyPriceIndex': lastEmptyPriceIndex,
        'activeCount': activeCount,
        'monthgainloss': monthgainloss,
        'signal2D': signal2D,
        'signal2D_daily': signal2D_daily,
        'numberStocks': numberStocks,
        'dailyNumberUptrendingStocks': dailyNumberUptrendingStocks,
        'monthgainlossweight': monthgainlossweight,
        'monthvalue': monthvalue,
        'numberSharesCalc': numberSharesCalc,
        'last_symbols_text': last_symbols_text,
        'last_symbols_weight': last_symbols_weight,
        'last_symbols_price': last_symbols_price
    }
    
    # Add optional channels if percentileChannels method
    if lowChannel is not None:
        result['lowChannel'] = lowChannel
    if hiChannel is not None:
        result['hiChannel'] = hiChannel
    
    return result

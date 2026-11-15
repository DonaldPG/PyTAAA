"""Signal generation functions for trading decisions.

This module provides the core computeSignal2D function that generates buy/sell
signals based on various technical indicators including moving averages and channels.
"""

import logging
import numpy as np
from numpy import isnan
from numpy.typing import NDArray
from typing import Union

# Import from sibling modules
from functions.ta.moving_averages import SMA_2D, hma
from functions.ta.channels import dpgchannel_2D, percentileChannel_2D

logger = logging.getLogger(__name__)

# Accepted names for the linear-extrapolation uptrend method. The
# short form is an alias kept for existing JSON configurations.
LINEAR_EXTRAPOLATE_METHODS = ("linear_extrapolate", "linear_extrap")


LINEAR_FIT_TARGETS = ("channel_mid", "prices")


def _rolling_ols_extrapolate(
    y_in: NDArray[np.floating],
    numdaysinfit: int,
    offset: int,
) -> NDArray[np.floating]:
    """Rolling least-squares fit extrapolated forward by ``offset`` days.

    For every row and date ``j`` a line is fitted to ``y_in`` over the
    ``numdaysinfit`` days ending at ``j - offset`` and evaluated at
    ``j``.

    Args:
        y_in: Values of shape (n_stocks, n_dates) to fit.
        numdaysinfit: Number of days in the linear-fit window (>= 2).
        offset: Number of most recent days excluded from the fit.

    Returns:
        Array of shape (n_stocks, n_dates) with the extrapolated value.
        NaN where the fit window is incomplete or contains NaN.
    """
    n_stocks, n_days = y_in.shape
    n = int(numdaysinfit)
    offset = int(offset)
    trend = np.full(y_in.shape, np.nan)
    first_day = n - 1 + offset
    if n < 2 or offset < 0 or first_day >= n_days:
        return trend

    #############################################################
    # Rolling OLS via cumulative sums so every (stock, date) fit
    # is computed without an explicit loop over dates.
    #############################################################
    finite = np.isfinite(y_in)
    y = np.where(finite, y_in, 0.0)
    k = np.arange(n_days, dtype=float)
    zero_col = np.zeros((n_stocks, 1))
    cum_y = np.concatenate([zero_col, np.cumsum(y, axis=1)], axis=1)
    cum_ky = np.concatenate([zero_col, np.cumsum(y * k, axis=1)], axis=1)
    cum_bad = np.concatenate(
        [zero_col, np.cumsum(~finite, axis=1)], axis=1
    )

    ends = np.arange(first_day, n_days) - offset  # Last fitted index.
    starts = ends - n + 1
    sum_y = cum_y[:, ends + 1] - cum_y[:, starts]
    # Local abscissa is x = k - start, running 0..n-1 in each window.
    sum_xy = (cum_ky[:, ends + 1] - cum_ky[:, starts]) - starts * sum_y
    n_bad = cum_bad[:, ends + 1] - cum_bad[:, starts]

    sum_x = n * (n - 1) / 2.0
    sum_xx = (n - 1) * n * (2 * n - 1) / 6.0
    slope = (n * sum_xy - sum_x * sum_y) / (n * sum_xx - sum_x ** 2)
    intercept = (sum_y - slope * sum_x) / n
    extrapolated = intercept + slope * (n - 1 + offset)
    extrapolated[n_bad > 0] = np.nan
    trend[:, first_day:] = extrapolated
    return trend


def linear_extrapolated_trend_2D(
    adjClose: NDArray[np.floating],
    minperiod: int,
    maxperiod: int,
    incperiod: int,
    numdaysinfit: int,
    offset: int,
    fit_target: str = "channel_mid",
) -> NDArray[np.floating]:
    """Extrapolate a gapped linear trend fit to each date.

    For every stock and date ``j``, a least-squares line is fitted over
    the ``numdaysinfit`` days ending at ``j - offset``. The most recent
    ``offset`` days are excluded from the fit; the line is then
    extrapolated forward to date ``j``. Only data available on date
    ``j`` is used, so the result has no look-ahead.

    Args:
        adjClose: Prices of shape (n_stocks, n_dates).
        minperiod: Minimum channel lookback period in days.
        maxperiod: Maximum channel lookback period in days.
        incperiod: Step between channel lookback periods.
        numdaysinfit: Number of days in the linear-fit window (>= 2).
        offset: Number of most recent days excluded from the fit.
        fit_target: ``"channel_mid"`` fits the midpoint of the min/max
            price channel (``dpgchannel_2D``); ``"prices"`` fits the
            adjusted closes directly.

    Returns:
        Array of shape (n_stocks, n_dates) with the extrapolated trend
        value. NaN where the fit window is incomplete or contains NaN.

    Raises:
        ValueError: If ``fit_target`` is not a supported value.
    """
    if fit_target == "channel_mid":
        lower, upper = dpgchannel_2D(
            adjClose, minperiod, maxperiod, incperiod
        )
        y = (lower + upper) / 2.0
    elif fit_target == "prices":
        y = np.asarray(adjClose, dtype=float)
    else:
        raise ValueError(
            f"Unknown linearFitTarget {fit_target!r}; "
            f"expected one of {LINEAR_FIT_TARGETS}"
        )
    return _rolling_ols_extrapolate(y, numdaysinfit, offset)


def computeSignal2D(adjClose: NDArray[np.floating], gainloss: NDArray[np.floating], 
                    params: dict) -> Union[NDArray[np.floating], tuple[NDArray[np.floating], NDArray[np.floating], NDArray[np.floating]]]:
    """Compute buy/sell signals for multiple stocks using technical indicators.
    
    This is a core function that generates trading signals (1=buy, 0=sell) for each
    stock on each date based on price trends. Supports multiple signal generation
    methods: simple moving averages (SMAs), Hull moving averages (HMAs), min/max
    channels, and percentile channels.
    
    Args:
        adjClose: 2D array of shape (n_stocks, n_dates) with adjusted closing prices
        gainloss: 2D array of shape (n_stocks, n_dates) with daily gain/loss ratios
        params: Dictionary containing signal parameters including:
            - MA1 (int): Longest moving average period
            - MA2 (int): Shortest moving average period
            - MA2offset (int): Offset for middle moving average
            - MA2factor (float): Multiplier for longest MA
            - uptrendSignalMethod (str): Method name ('SMAs', 'HMAs', 
              'minmaxChannels', 'percentileChannels',
              'linear_extrapolate' (alias 'linear_extrap'))
            - numdaysinfit, offset (int): Fit window length and number
              of excluded recent days for 'linear_extrapolate'
            - linearFitTarget (str): 'channel_mid' (default) or 'prices'
              for 'linear_extrapolate'
            - narrowDays, mediumDays, wideDays (list): Channel periods
            - minmaxSignalRule (str): 'combined' (default) or
              'mediumMidpoint' for price above the medium-channel midpoint
            - lowPct, hiPct (float): Percentile levels for channels
            
    Returns:
        For 'SMAs', 'HMAs', 'minmaxChannels': NDArray of shape (n_stocks, n_dates)
            with 1.0 for buy signal, 0.0 for sell signal
        For 'percentileChannels': Tuple of (signal2D, lowChannel, hiChannel)
        
    Example:
        >>> adjClose = np.random.rand(100, 500)  # 100 stocks, 500 days
        >>> gainloss = np.ones_like(adjClose)
        >>> params = {'MA1': 200, 'MA2': 50, 'MA2offset': 50, 
        ...           'MA2factor': 1.0, 'uptrendSignalMethod': 'SMAs'}
        >>> signals = computeSignal2D(adjClose, gainloss, params)
        >>> # Returns 2D array of buy/sell signals
        
    Note:
        - Stocks with NaN prices on last date get signal set to 0
        - Constant prices at series beginning get signal set to 0
        - SMAs method: Signal=1 if price > long MA OR (price > min(short,mid) AND short rising)
        - HMAs method: Same logic as SMAs but uses Hull Moving Averages
        - minmaxChannels: Signal=1 if combined medium+wide channel signals > 0
        - percentileChannels: Signal=1 on crossing above low channel or above high channel
        - linear_extrapolate: Signal=1 if price >= linear fit of the
          channel midpoint (excluding the last `offset` days)
          extrapolated to the current date
        
    Raises:
        No explicit raises, but will fail if params dict is missing required keys
    """
    logger.debug(" ... inside computeSignal2D ... ")
    logger.debug(" params = %s", params)
    MA1 = int(params['MA1'])
    MA2 = int(params['MA2'])
    MA2offset = int(params['MA2offset'])

    narrowDays = params['narrowDays']
    mediumDays = params['mediumDays']
    wideDays = params['wideDays']

    lowPct = float(params['lowPct'])
    hiPct = float(params['hiPct'])
    sma2factor = float(params['MA2factor'])
    uptrendSignalMethod = params['uptrendSignalMethod']
    
    # Parameters for percentile channels
    minperiod = int(params.get('minperiod', 4))
    maxperiod = int(params.get('maxperiod', 12))
    incperiod = int(params.get('incperiod', 3))

    if uptrendSignalMethod == 'SMAs':
        logger.info("Using 3 SMA's for signal2D")
        logger.info("Calculating signal2D using '%s' method", uptrendSignalMethod)
        #############################################################################
        # Calculate signal for all stocks based on 3 simple moving averages (SMA's)
        #############################################################################
        sma0 = SMA_2D(adjClose, MA2)               # MA2 is shortest
        sma1 = SMA_2D(adjClose, MA2 + MA2offset)
        sma2 = sma2factor * SMA_2D(adjClose, MA1)  # MA1 is longest

        signal2D = np.zeros((adjClose.shape[0], adjClose.shape[1]), dtype=float)
        for ii in range(adjClose.shape[0]):
            for jj in range(adjClose.shape[1]):
                if adjClose[ii, jj] > sma2[ii, jj] or ((adjClose[ii, jj] > min(sma0[ii, jj], sma1[ii, jj]) and sma0[ii, jj] > sma0[ii, jj-1])):
                    signal2D[ii, jj] = 1
                    if jj == adjClose.shape[1]-1 and isnan(adjClose[ii, -1]):
                        signal2D[ii, jj] = 0  # added to avoid choosing stocks no longer in index
            # take care of special case where constant share price is inserted at beginning of series
            index = np.argmax(np.clip(np.abs(gainloss[ii, :]-1), 0, 1e-8)) - 1
            signal2D[ii, 0:index] = 0

        dailyNumberUptrendingStocks = np.sum(signal2D, axis=0)
        return signal2D

    if uptrendSignalMethod == 'HMAs':
        logger.info("Using 3 HMA's (hull moving average) for signal2D")
        logger.info("Calculating signal2D using '%s' method", uptrendSignalMethod)
        #############################################################################
        # Calculate signal for all stocks based on 3 Hull moving averages (HMA's)
        #############################################################################
        sma0 = hma(adjClose, MA2)               # MA2 is shortest
        sma1 = hma(adjClose, MA2 + MA2offset)
        sma2 = sma2factor * hma(adjClose, MA1)  # MA1 is longest

        signal2D = np.zeros((adjClose.shape[0], adjClose.shape[1]), dtype=float)
        for ii in range(adjClose.shape[0]):
            for jj in range(adjClose.shape[1]):
                if adjClose[ii, jj] > sma2[ii, jj] or ((adjClose[ii, jj] > min(sma0[ii, jj], sma1[ii, jj]) and sma0[ii, jj] > sma0[ii, jj-1])):
                    signal2D[ii, jj] = 1
                    if jj == adjClose.shape[1]-1 and isnan(adjClose[ii, -1]):
                        signal2D[ii, jj] = 0  # added to avoid choosing stocks no longer in index
            # take care of special case where constant share price is inserted at beginning of series
            index = np.argmax(np.clip(np.abs(gainloss[ii, :]-1), 0, 1e-8)) - 1
            signal2D[ii, 0:index] = 0

        dailyNumberUptrendingStocks = np.sum(signal2D, axis=0)
        return signal2D

    elif uptrendSignalMethod == 'minmaxChannels':
        rule = params.get("minmaxSignalRule", "combined")
        if rule not in ("combined", "mediumMidpoint"):
            raise ValueError(f"Unknown minmaxSignalRule: {rule!r}")
        if rule == "mediumMidpoint":
            minimum, maximum = mediumDays[0], mediumDays[-1]
            if not 0 < minimum < maximum:
                raise ValueError(
                    "Medium-channel periods require 0 < min < max."
                )
            lower, upper = dpgchannel_2D(
                adjClose, minimum, maximum, (maximum - minimum) / 7.0
            )
            # Match the study's strict comparison, including flat history.
            return (adjClose > (lower + upper) / 2.0).astype(float)

        logger.info("Using 3 minmax channels for signal2D")
        logger.info("Calculating signal2D using '%s' method", uptrendSignalMethod)

        #############################################################################
        # Calculate signal for all stocks based on 3 minmax channels (dpgchannels)
        #############################################################################

        # narrow channel is designed to remove day-to-day variability
        logger.debug("narrow days min=%d, max=%d, inc=%f", narrowDays[0], narrowDays[-1], (narrowDays[-1]-narrowDays[0])/7.)
        narrow_minChannel, narrow_maxChannel = dpgchannel_2D(adjClose, narrowDays[0], narrowDays[-1], (narrowDays[-1]-narrowDays[0])/7.)
        narrow_midChannel = (narrow_minChannel+narrow_maxChannel)/2.

        medium_minChannel, medium_maxChannel = dpgchannel_2D(adjClose, mediumDays[0], mediumDays[-1], (mediumDays[-1]-mediumDays[0])/7.)
        medium_midChannel = (medium_minChannel+medium_maxChannel)/2.
        mediumSignal = ((narrow_midChannel-medium_minChannel)/(medium_maxChannel-medium_minChannel)-0.5)*2.0

        wide_minChannel, wide_maxChannel = dpgchannel_2D(adjClose, wideDays[0], wideDays[-1], (wideDays[-1]-wideDays[0])/7.)
        wide_midChannel = (wide_minChannel+wide_maxChannel)/2.
        wideSignal = ((narrow_midChannel-wide_minChannel)/(wide_maxChannel-wide_minChannel)-0.5)*2.0

        signal2D = np.zeros((adjClose.shape[0], adjClose.shape[1]), dtype=float)
        for ii in range(adjClose.shape[0]):
            for jj in range(adjClose.shape[1]):
                if mediumSignal[ii, jj] + wideSignal[ii, jj] > 0:
                    signal2D[ii, jj] = 1
                    if jj == adjClose.shape[1]-1 and isnan(adjClose[ii, -1]):
                        signal2D[ii, jj] = 0  # added to avoid choosing stocks no longer in index
            # take care of special case where constant share price is inserted at beginning of series
            index = np.argmax(np.clip(np.abs(gainloss[ii, :]-1), 0, 1e-8)) - 1
            signal2D[ii, 0:index] = 0

        return signal2D

    elif uptrendSignalMethod == 'percentileChannels':
        logger.info("Calculating signal2D using '%s' method", uptrendSignalMethod)
        signal2D = np.zeros((adjClose.shape[0], adjClose.shape[1]), dtype=float)
        lowChannel, hiChannel = percentileChannel_2D(adjClose, minperiod, maxperiod, incperiod, lowPct, hiPct)
        for ii in range(adjClose.shape[0]):
            for jj in range(1, adjClose.shape[1]):
                if (adjClose[ii, jj] > lowChannel[ii, jj] and adjClose[ii, jj-1] <= lowChannel[ii, jj-1]) or adjClose[ii, jj] > hiChannel[ii, jj]:
                    signal2D[ii, jj] = 1
                elif (adjClose[ii, jj] < hiChannel[ii, jj] and adjClose[ii, jj-1] >= hiChannel[ii, jj-1]) or adjClose[ii, jj] < lowChannel[ii, jj]:
                    signal2D[ii, jj] = 0
                else:
                    signal2D[ii, jj] = signal2D[ii, jj-1]

                if jj == adjClose.shape[1]-1 and isnan(adjClose[ii, -1]):
                    signal2D[ii, jj] = 0  # added to avoid choosing stocks no longer in index
            # take care of special case where constant share price is inserted at beginning of series
            index = np.argmax(np.clip(np.abs(gainloss[ii, :]-1), 0, 1e-8)) - 1
            signal2D[ii, 0:index] = 0

        logger.debug("Finished calculating signal2D... mean signal2D = %f", signal2D.mean())

        return signal2D, lowChannel, hiChannel

    elif uptrendSignalMethod in LINEAR_EXTRAPOLATE_METHODS:
        logger.info("Calculating signal2D using '%s' method", uptrendSignalMethod)
        numdaysinfit = int(params.get('numdaysinfit', 28))
        offset = int(params.get('offset', 3))
        fit_target = params.get('linearFitTarget', 'channel_mid')
        trend = linear_extrapolated_trend_2D(
            adjClose, minperiod, maxperiod, incperiod, numdaysinfit, offset,
            fit_target=fit_target,
        )
        # Uptrend when today's price is at or above the extrapolated
        # trend; NaN prices or trends compare False (downtrend).
        signal2D = (adjClose >= trend).astype(float)
        for ii in range(adjClose.shape[0]):
            # Constant share price inserted at the start of a series.
            index = np.argmax(np.clip(np.abs(gainloss[ii, :]-1), 0, 1e-8)) - 1
            signal2D[ii, 0:index] = 0

        logger.debug("Finished calculating signal2D... mean signal2D = %f", signal2D.mean())
        return signal2D

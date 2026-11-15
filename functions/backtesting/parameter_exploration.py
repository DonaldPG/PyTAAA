"""Random parameter generation for Monte Carlo backtesting.

This module provides functions for sampling trading parameters from
statistical distributions.  Three trial modes are used:

- **Exploration** (first half of trials): draw all parameters from
  broad triangular distributions bounded by per-scenario ranges.
- **JSON + one varied** (second half minus last): start from the JSON
  config values and perturb exactly one parameter per trial.
- **JSON exact** (final trial only): reproduce the JSON config values
  unchanged, giving a reproducible single-point baseline.

Scenarios using the ``linear_extrapolate`` uptrend method
(``naz100_extrap`` / ``sp500_extrap``) additionally sample the fit
window ``numdaysinfit``, the excluded recent days ``offset`` and the fit
target ``linearFitTarget``, and hold ``monthsToHold`` at the JSON value.

Per-scenario triangular ranges are stored in ``_RANGES``.  Run
``scripts/extract_montecarlo_ranges.py`` after xlsx optimisation files
are ready to update them, then paste the printed dict back here.
"""

import os
import random as stdlib_random
from random import choice
from typing import Union

import numpy as np
from numpy import random

from functions.logger_config import get_logger

logger = get_logger(__name__, log_file="pytaaa_backtest_montecarlo.log")

#############################################################################
# Per-scenario triangular sampling ranges
#
# Each sub-dict maps parameter names → (low, mid, high) triples for
# random_triangle().  Initialised from the original hard-coded exploration
# literals.  Update by running scripts/extract_montecarlo_ranges.py.
#############################################################################

_RANGES: dict[str, dict[str, tuple]] = {
    "naz100_pine": {
        "LongPeriod":       (150,   300,    600),
        "stddevThreshold":  (2.0,   8.0,    20.0),
        "MA1":              (75,    151,    300),
        "MA2":              (7,     22,     45),
        "MA2offset":        (2,     7,      12),
        "sma2factor":       (1.65,  2.5,    2.75),
        "rankThresholdPct": (0.14,  0.20,   0.26),
        "riskDownside_min": (0.50,  0.70,   0.90),
        "riskDownside_max": (8.0,   10.0,   13.0),
        "sma_filt_val":     (0.010, 0.015,  0.0225),
        "lowPct":           (10.0,  20.0,   30.0),
        "hiPct":            (70.0,  80.0,   90.0),
    },
    "naz100_hma": {
        "LongPeriod":       (150,   300,    600),
        "stddevThreshold":  (2.0,   8.0,    20.0),
        "MA1":              (75,    151,    300),
        "MA2":              (7,     22,     45),
        "MA2offset":        (2,     7,      12),
        "sma2factor":       (1.65,  2.5,    2.75),
        "rankThresholdPct": (0.14,  0.20,   0.26),
        "riskDownside_min": (0.50,  0.70,   0.90),
        "riskDownside_max": (8.0,   10.0,   13.0),
        "sma_filt_val":     (0.010, 0.015,  0.0225),
        "lowPct":           (10.0,  20.0,   30.0),
        "hiPct":            (70.0,  80.0,   90.0),
    },
    "naz100_pi": {
        "LongPeriod":       (150,   300,    600),
        "stddevThreshold":  (2.0,   8.0,    20.0),
        "MA1":              (75,    151,    300),
        "MA2":              (7,     22,     45),
        "MA2offset":        (2,     7,      12),
        "sma2factor":       (1.65,  2.5,    2.75),
        "rankThresholdPct": (0.14,  0.20,   0.26),
        "riskDownside_min": (0.50,  0.70,   0.90),
        "riskDownside_max": (8.0,   10.0,   13.0),
        "sma_filt_val":     (0.010, 0.015,  0.0225),
        "lowPct":           (10.0,  20.0,   30.0),
        "hiPct":            (70.0,  80.0,   90.0),
    },
    "sp500_pine": {
        "LongPeriod":       (150,   300,    600),
        "stddevThreshold":  (2.0,   8.0,    20.0),
        "MA1":              (75,    151,    300),
        "MA2":              (7,     22,     45),
        "MA2offset":        (2,     7,      12),
        "sma2factor":       (1.65,  2.5,    2.75),
        "rankThresholdPct": (0.14,  0.20,   0.26),
        "riskDownside_min": (0.50,  0.70,   0.90),
        "riskDownside_max": (8.0,   10.0,   13.0),
        "sma_filt_val":     (0.010, 0.015,  0.0225),
        "lowPct":           (10.0,  20.0,   30.0),
        "hiPct":            (70.0,  80.0,   90.0),
    },
    "sp500_hma": {
        "LongPeriod":       (150,   300,    600),
        "stddevThreshold":  (2.0,   8.0,    20.0),
        "MA1":              (75,    151,    300),
        "MA2":              (7,     22,     45),
        "MA2offset":        (2,     7,      12),
        "sma2factor":       (1.65,  2.5,    2.75),
        "rankThresholdPct": (0.14,  0.20,   0.26),
        "riskDownside_min": (0.50,  0.70,   0.90),
        "riskDownside_max": (8.0,   10.0,   13.0),
        "sma_filt_val":     (0.010, 0.015,  0.0225),
        "lowPct":           (10.0,  20.0,   30.0),
        "hiPct":            (70.0,  80.0,   90.0),
    },
}

#############################################################################
# Scenarios for the 'linear_extrapolate' uptrend method reuse the
# naz100_pine ranges and add the gapped linear-fit parameters.
#############################################################################

_LINEAR_EXTRAP_METHODS: tuple = ("linear_extrapolate", "linear_extrap")
_EXTRAP_SCENARIOS: tuple = ("naz100_extrap", "sp500_extrap")
_LINEAR_FIT_TARGETS: tuple = ("channel_mid", "prices")
_EXTRAP_FIT_RANGES: dict[str, tuple] = {
    "numdaysinfit":     (10,    40,     150),
    "offset":           (0,     5,      20),
}
for _scenario in _EXTRAP_SCENARIOS:
    _RANGES[_scenario] = {**_RANGES["naz100_pine"], **_EXTRAP_FIT_RANGES}

#############################################################################
# JSON parameter keys to copy verbatim into each trial dict.
# MA3 is excluded because it is always derived from MA2 + MA2offset.
#############################################################################

_JSON_PARAM_KEYS: tuple = (
    "numberStocksTraded",
    "monthsToHold",
    "LongPeriod",
    "stddevThreshold",
    "MA1",
    "MA2",
    "MA2offset",
    "sma2factor",
    "rankThresholdPct",
    "riskDownside_min",
    "riskDownside_max",
    "sma_filt_val",
    "lowPct",
    "hiPct",
)

# Extra keys copied from the JSON config for extrap scenarios only, so
# trial dicts for other scenarios are unchanged.
_EXTRAP_PARAM_KEYS: tuple = ("numdaysinfit", "offset", "linearFitTarget")


def random_triangle(
    low: float,
    mid: float,
    high: float,
    size: int = 1,
) -> Union[float, list]:
    """Sample from a triangular distribution.

    Args:
        low: Lower limit of the distribution.
        mid: Mode (peak) of the distribution.
        high: Upper limit of the distribution.
        size: Number of samples to draw.

    Returns:
        A single float when ``size == 1``, otherwise a list of floats.

    Example:
        >>> val = random_triangle(100.0, 200.0, 300.0)
        >>> 100.0 <= val <= 300.0
        True
    """
    samples = [random.triangular(low, mid, high) for _ in range(size)]
    return samples[0] if size == 1 else samples


def _generate_weight_constraints() -> dict:
    """Return randomly sampled weight constraint parameters.

    Returns:
        Dict with keys max_weight_factor, min_weight_factor,
        absolute_max_weight, apply_constraints.
    """
    return {
        "max_weight_factor": random_triangle(2.0, 3.0, 5.0),
        "min_weight_factor": random_triangle(0.1, 0.3, 0.5),
        "absolute_max_weight": random_triangle(0.7, 0.9, 1.0),
        "apply_constraints": True,
    }


def _apply_ma_constraints(params: dict) -> dict:
    """Enforce minimum values and MA3 derivation on MA parameters.

    Enforces:
    - MA2 >= 3
    - MA1 >= MA2 + 1
    - MA3 = MA2 + MA2offset

    Args:
        params: Parameter dict containing MA1, MA2, MA2offset.

    Returns:
        The same dict with enforced MA values.
    """
    params["MA2"] = max(int(params["MA2"]), 3)
    params["MA1"] = max(int(params["MA1"]), params["MA2"] + 1)
    params["MA3"] = int(params["MA2"]) + int(params["MA2offset"])
    return params


def _apply_extrap_constraints(params: dict) -> dict:
    """Enforce valid linear-fit window settings.

    Enforces ``numdaysinfit >= 5`` and ``0 <= offset < numdaysinfit``,
    both as ints.

    Args:
        params: Parameter dict containing numdaysinfit and offset.

    Returns:
        The same dict with enforced values.
    """
    params["numdaysinfit"] = max(int(params["numdaysinfit"]), 5)
    params["offset"] = min(
        max(int(params["offset"]), 0), params["numdaysinfit"] - 1
    )
    return params


def _is_extrap_scenario(scenario: str) -> bool:
    """Return True when the scenario uses the linear_extrapolate method."""
    return scenario in _EXTRAP_SCENARIOS


def _derive_scenario(params: dict) -> str:
    """Derive the scenario key from JSON config params.

    Maps the combination of ``symbols_file`` basename and
    ``uptrendSignalMethod`` to one of the five known scenario keys.

    Args:
        params: Flattened JSON config dict containing at least
            ``symbols_file`` and ``uptrendSignalMethod``.

    Returns:
        One of: ``naz100_pine``, ``naz100_hma``, ``naz100_pi``,
        ``naz100_extrap``, ``sp500_pine``, ``sp500_hma``,
        ``sp500_extrap``.  Falls back to
        ``naz100_pine`` with a warning when unrecognised.
    """
    sf = os.path.basename(
        params.get("symbols_file", "")
    ).lower()
    usm = params.get("uptrendSignalMethod", "percentileChannels")

    is_naz = "naz100" in sf or "naz_100" in sf
    is_sp500 = "sp500" in sf or "biglist" in sf

    if is_naz:
        if usm in _LINEAR_EXTRAP_METHODS:
            return "naz100_extrap"
        if usm == "HMAs":
            return "naz100_hma"
        if usm == "SMAs":
            return "naz100_pi"
        return "naz100_pine"

    if is_sp500:
        if usm in _LINEAR_EXTRAP_METHODS:
            return "sp500_extrap"
        if usm == "HMAs":
            return "sp500_hma"
        return "sp500_pine"

    logger.warning(
        "Could not derive scenario from symbols_file=%r "
        "uptrendSignalMethod=%r; defaulting to naz100_pine.",
        params.get("symbols_file", ""),
        usm,
    )
    return "naz100_pine"


def _get_ranges(params: dict) -> dict:
    """Return the triangular-range sub-dict for the current scenario.

    Args:
        params: Flattened JSON config dict.

    Returns:
        Dict mapping parameter names to (low, mid, high) tuples.
    """
    return _RANGES[_derive_scenario(params)]


def _generate_json_exact_params(
    params: dict,
    usm: str,
    extrap: bool = False,
) -> dict:
    """Build a trial dict using JSON config values exactly.

    No randomisation is applied to the trading parameters.  Weight
    constraints are still randomly sampled because they are not stored
    in the JSON config.

    Args:
        params: Flattened JSON config dict.
        usm: ``uptrendSignalMethod`` value.
        extrap: True to also copy the linear-fit keys.

    Returns:
        Trial parameter dict with all required keys.
    """
    p = _copy_json_keys(params, extrap)
    p["uptrendSignalMethod"] = usm
    p["paramNumberToVary"] = -999
    p.update(_generate_weight_constraints())
    p = _apply_ma_constraints(p)
    return p


def _copy_json_keys(params: dict, extrap: bool) -> dict:
    """Copy tunable JSON config values into a new trial dict.

    Args:
        params: Flattened JSON config dict.
        extrap: True to also copy the linear-fit keys (with defaults
            when missing from the JSON).

    Returns:
        New dict with the copied keys.
    """
    p = {k: params[k] for k in _JSON_PARAM_KEYS if k in params}
    if extrap:
        p["numdaysinfit"] = params.get("numdaysinfit", 28)
        p["offset"] = params.get("offset", 3)
        p["linearFitTarget"] = params.get("linearFitTarget", "channel_mid")
        p = _apply_extrap_constraints(p)
    return p


def _generate_json_plus_one_param(
    params: dict,
    iter_num: int,
    usm: str,
    ranges: dict,
    extrap: bool = False,
) -> dict:
    """Build a trial dict from JSON values with one parameter randomised.

    Copies all JSON config values, then randomly selects one parameter
    (``paramNumberToVary``) and replaces it with a triangular-sampled
    value drawn from ``ranges``.

    Args:
        params: Flattened JSON config dict.
        iter_num: Current iteration index (used for logging only).
        usm: ``uptrendSignalMethod`` value.
        ranges: Per-scenario (low, mid, high) triples from ``_get_ranges``.
        extrap: True for linear_extrapolate scenarios, which add
            ``paramNumberToVary`` choices 13 (numdaysinfit), 14 (offset)
            and 15 (linearFitTarget, switched to the other target).

    Returns:
        Trial parameter dict with all required keys.
    """
    p = _copy_json_keys(params, extrap)
    paramNumberToVary = stdlib_random.randint(0, 15 if extrap else 12)
    # Replace exactly one parameter with a range-sampled value.
    if paramNumberToVary == 0:
        p["numberStocksTraded"] = stdlib_random.randint(3, 12)
    elif paramNumberToVary == 1:
        p["LongPeriod"] = int(random_triangle(*ranges["LongPeriod"]))
    elif paramNumberToVary == 2:
        p["stddevThreshold"] = random_triangle(*ranges["stddevThreshold"])
    elif paramNumberToVary == 3:
        p["MA1"] = int(random_triangle(*ranges["MA1"]))
    elif paramNumberToVary == 4:
        p["MA2"] = int(random_triangle(*ranges["MA2"]))
    elif paramNumberToVary == 5:
        p["MA2offset"] = int(random_triangle(*ranges["MA2offset"]))
    elif paramNumberToVary == 6:
        p["sma2factor"] = random_triangle(*ranges["sma2factor"])
    elif paramNumberToVary == 7:
        p["rankThresholdPct"] = random_triangle(
            *ranges["rankThresholdPct"]
        )
    elif paramNumberToVary == 8:
        p["riskDownside_min"] = random_triangle(
            *ranges["riskDownside_min"]
        )
    elif paramNumberToVary == 9:
        p["riskDownside_max"] = random_triangle(
            *ranges["riskDownside_max"]
        )
    elif paramNumberToVary == 10:
        p["sma_filt_val"] = random_triangle(*ranges["sma_filt_val"])
    elif paramNumberToVary == 11:
        p["lowPct"] = random_triangle(*ranges["lowPct"])
    elif paramNumberToVary == 12:
        p["hiPct"] = random_triangle(*ranges["hiPct"])
    elif paramNumberToVary == 13:
        p["numdaysinfit"] = int(random_triangle(*ranges["numdaysinfit"]))
    elif paramNumberToVary == 14:
        p["offset"] = int(random_triangle(*ranges["offset"]))
    elif paramNumberToVary == 15:
        p["linearFitTarget"] = (
            "prices" if p["linearFitTarget"] == "channel_mid"
            else "channel_mid"
        )
    if extrap:
        p = _apply_extrap_constraints(p)
    p["uptrendSignalMethod"] = usm
    p["paramNumberToVary"] = paramNumberToVary
    p.update(_generate_weight_constraints())
    p = _apply_ma_constraints(p)
    logger.debug(
        "Trial %d: JSON+one phase, varying param %d",
        iter_num, paramNumberToVary,
    )
    return p


def _generate_exploration_params(
    hold_months: list,
    usm: str,
    ranges: dict,
    params: dict = None,
    extrap: bool = False,
) -> dict:
    """Build a trial dict by sampling all parameters from ranges.

    All numeric trading parameters are drawn independently from
    triangular distributions.  ``monthsToHold`` is sampled uniformly
    from ``hold_months`` and ``numberStocksTraded`` uses randint.

    Args:
        hold_months: List of valid holding-period values (months).
        usm: ``uptrendSignalMethod`` value.
        ranges: Per-scenario (low, mid, high) triples from ``_get_ranges``.
        params: Flattened JSON config dict (used for extrap scenarios).
        extrap: True for linear_extrapolate scenarios.  Also samples
            ``numdaysinfit``, ``offset`` and ``linearFitTarget`` and
            holds ``monthsToHold`` at the JSON value.

    Returns:
        Trial parameter dict with all required keys.
    """
    MA2 = int(random_triangle(*ranges["MA2"]))
    MA2offset = int(random_triangle(*ranges["MA2offset"]))
    p = {
        "monthsToHold": choice(hold_months),
        "numberStocksTraded": stdlib_random.randint(3, 12),
        "LongPeriod": int(random_triangle(*ranges["LongPeriod"])),
        "stddevThreshold": random_triangle(*ranges["stddevThreshold"]),
        "MA1": int(random_triangle(*ranges["MA1"])),
        "MA2": MA2,
        "MA3": MA2 + MA2offset,
        "MA2offset": MA2offset,
        "sma2factor": random_triangle(*ranges["sma2factor"]),
        "rankThresholdPct": random_triangle(*ranges["rankThresholdPct"]),
        "riskDownside_min": random_triangle(*ranges["riskDownside_min"]),
        "riskDownside_max": random_triangle(*ranges["riskDownside_max"]),
        "sma_filt_val": random_triangle(*ranges["sma_filt_val"]),
        "lowPct": random_triangle(*ranges["lowPct"]),
        "hiPct": random_triangle(*ranges["hiPct"]),
        "uptrendSignalMethod": usm,
        "paramNumberToVary": -999,
    }
    p.update(_generate_weight_constraints())
    p = _apply_ma_constraints(p)
    if extrap:
        p["monthsToHold"] = int((params or {}).get(
            "monthsToHold", p["monthsToHold"]
        ))
        p["numdaysinfit"] = int(random_triangle(*ranges["numdaysinfit"]))
        p["offset"] = int(random_triangle(*ranges["offset"]))
        p["linearFitTarget"] = str(
            np.random.choice(_LINEAR_FIT_TARGETS)
        )
        p = _apply_extrap_constraints(p)
    return p


def generate_random_parameters(
    hold_months: list,
    iter_num: int,
    total_trials: int,
    params: dict = None,
    fixed_weight_method: bool = False,
) -> dict:
    """Generate random parameters for a single Monte Carlo trial.

    Dispatches to one of three modes based on ``iter_num``:

    1. **JSON exact** (``iter_num == total_trials - 1``, when
       ``total_trials > 1``): copy JSON config values unchanged.  Gives
       a reproducible single-point baseline at the end of every run.
    2. **Exploration** (first 90 % of non-final trials): draw all
       parameters from broad triangular distributions.
    3. **JSON + one varied** (remaining ~10 % of non-final trials):
       start from JSON config values, replace exactly one randomly
       selected parameter with a range-sampled value.

    With ``total_trials == 1`` the single trial uses exploration mode
    so that random sampling is always exercised.

    Args:
        hold_months: List of valid holding-period values (months) to
            sample from.
        iter_num: Current iteration index (0-based).
        total_trials: Total number of Monte Carlo trials.
        params: Flattened JSON config dict.  Must contain
            ``symbols_file`` and ``uptrendSignalMethod`` for correct
            scenario selection.
        fixed_weight_method: When True, use the JSON config's
            ``stockWeightMethod`` for every trial instead of sampling
            it.  The random draw is still made so the random stream is
            the same either way.
    """
    usm = (params or {}).get("uptrendSignalMethod", "percentileChannels")
    # Randomly select stockWeightMethod each trial so the Monte Carlo
    # explores the full weight-method space.  Probabilities are set
    # higher for the two Sharpe-based methods than for equal-weight.
    _SWM_CHOICES = [
        "delta_rank_sharpe_weight",
        "equal_weight",
        "abs_sharpe_weight",
    ]
    _SWM_PROBS = [0.425, 0.15, 0.425]
    swm = str(
        np.random.choice(_SWM_CHOICES, p=_SWM_PROBS)
    )
    if fixed_weight_method:
        swm = (params or {}).get("stockWeightMethod", swm)
    scenario = _derive_scenario(params or {})
    extrap = _is_extrap_scenario(scenario)
    ranges = _RANGES[scenario]
    # Boundary between exploration (first 90 %) and JSON+one (last 10 %)
    # of non-final trials.  max(1, ...) guarantees at least one exploration
    # trial even when total_trials is very small.
    mid = max(1, round(0.9 * (total_trials - 1)))

    # Final trial: JSON values verbatim (skip when only one trial).
    if total_trials > 1 and iter_num == total_trials - 1:
        logger.debug("Trial %d: JSON-exact phase", iter_num)
        result = _generate_json_exact_params(params or {}, usm, extrap)
        result["stockWeightMethod"] = swm
        return result

    # First half: broad exploration across the full parameter space.
    if iter_num < mid:
        logger.debug("Trial %d: exploration phase", iter_num)
        result = _generate_exploration_params(
            hold_months, usm, ranges, params=params, extrap=extrap
        )
        result["stockWeightMethod"] = swm
        return result

    # Second half (minus last): JSON baseline with one param varied.
    result = _generate_json_plus_one_param(
        params or {}, iter_num, usm, ranges, extrap=extrap
    )
    result["stockWeightMethod"] = swm
    return result

"""base R's ``max``, ``min`` and ``sum`` of a numeric vector, which hea.R
leaves out because Python's builtins have their names. A leaf module, so
the plot expression environment and ggplot's ``get()`` share them."""

from __future__ import annotations

import warnings

import numpy as np


def r_max(x, na_rm=False) -> float:
    """base's ``max`` of a numeric vector: NA (NaN) when it has one unless
    ``na_rm``; ``-Inf`` with R's warning when empty."""
    x = np.asarray(x, dtype=float).ravel()
    if na_rm:
        x = x[~np.isnan(x)]
    if x.size == 0:
        warnings.warn(
            "no non-missing arguments to max; returning -Inf", UserWarning, stacklevel=2
        )
        return -np.inf
    return float(np.max(x))


def r_min(x, na_rm=False) -> float:
    """base's ``min`` of a numeric vector: NA (NaN) when it has one unless
    ``na_rm``; ``Inf`` with R's warning when empty."""
    x = np.asarray(x, dtype=float).ravel()
    if na_rm:
        x = x[~np.isnan(x)]
    if x.size == 0:
        warnings.warn(
            "no non-missing arguments to min; returning Inf", UserWarning, stacklevel=2
        )
        return np.inf
    return float(np.min(x))


def r_sum(x, na_rm=False) -> float:
    """base's ``sum`` of a numeric vector, accumulated as R does."""
    from ._rsum import r_sum as _accumulate

    x = np.asarray(x, dtype=float).ravel()
    if na_rm:
        x = x[~np.isnan(x)]
    return float(_accumulate(x))

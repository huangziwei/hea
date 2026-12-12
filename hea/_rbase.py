"""base R's ``max``, ``min`` and ``sum`` of a numeric vector, which hea.R
leaves out because Python's builtins have their names. A leaf module, so
the plot expression environment and ggplot's ``get()`` share them."""

from __future__ import annotations

import warnings

import numpy as np


def _r_extreme(x, na_rm: bool, first_index, empty: float, name: str) -> float:
    """summary.c's ``rmin``/``rmax`` of one double vector: an NA anywhere
    wins over NaN, else a NaN (the last), else the first element at the
    extreme by strict comparison (so of ``-0`` and ``0`` the first one);
    with nothing left, ``empty`` and R's warning."""
    from ._rformat import r_isna

    x = np.asarray(x, dtype=float).ravel()
    nan = np.isnan(x)
    if na_rm:
        x = x[~nan]
        nan = nan[~nan]
    if x.size == 0:
        warnings.warn(
            f"no non-missing arguments to {name}; returning {empty:g}".replace(
                "inf", "Inf"
            ),
            UserWarning,
            stacklevel=3,
        )
        return empty
    if nan.any():
        nans = x[nan]
        for v in nans:
            if r_isna(float(v)):
                return float(v)
        return float(nans[-1])
    return float(x[first_index(x)])


def r_max(x, na_rm=False) -> float:
    """base's ``max`` of a numeric vector (summary.c's ``rmax``): NA or NaN
    when it has one unless ``na_rm``; the first of equal maxima; ``-Inf``
    with R's warning when empty."""
    return _r_extreme(x, na_rm, np.argmax, -np.inf, "max")


def r_min(x, na_rm=False) -> float:
    """base's ``min`` of a numeric vector (summary.c's ``rmin``): NA or NaN
    when it has one unless ``na_rm``; the first of equal minima; ``Inf``
    with R's warning when empty."""
    return _r_extreme(x, na_rm, np.argmin, np.inf, "min")


def r_sum(x, na_rm=False) -> float:
    """base's ``sum`` of a numeric vector, accumulated as R does."""
    from ._rsum import r_sum as _accumulate

    x = np.asarray(x, dtype=float).ravel()
    if na_rm:
        x = x[~np.isnan(x)]
    return float(_accumulate(x))

"""scales' bounds.R: ``rescale`` and the out-of-bounds handlers, what a
scale does with the values outside its limits (``oob``), each
``f(x, range)``."""

from __future__ import annotations

import math

import numpy as np


def rescale(x, to=(0.0, 1.0), from_=None) -> np.ndarray:
    """scales' ``rescale.numeric``: ``x`` mapped linearly from ``from_``
    (the range of its finite values by default) to ``to``; the middle of
    ``to`` (NA kept) when either range is a zero range. A missing end makes
    ``zero_range`` NA, R's error unless the other range is a zero one."""
    from .continuous import _zero_range

    def zero(lo: float, hi: float):
        return None if math.isnan(lo) or math.isnan(hi) else _zero_range(lo, hi)

    x = np.asarray(x, dtype=float)
    if from_ is None:
        fin = x[np.isfinite(x)]
        from_ = (
            (float(fin.min()), float(fin.max())) if fin.size else (math.inf, -math.inf)
        )
    f0, f1 = float(from_[0]), float(from_[1])
    t0, t1 = float(to[0]), float(to[1])
    zf, zt = zero(f0, f1), zero(t0, t1)
    if zf is True or zt is True:
        return np.where(np.isnan(x), np.nan, (t0 + t1) / 2)
    if zf is None or zt is None:
        raise ValueError("missing value where TRUE/FALSE needed")
    return (x - f0) / (f1 - f0) * (t1 - t0) + t0


def oob_censor(x, range=(0.0, 1.0), only_finite: bool = True) -> np.ndarray:
    """Values outside ``range`` become NA (only the finite ones with
    ``only_finite``)."""
    x = np.array(x, dtype=float)
    finite = np.isfinite(x) if only_finite else np.ones(x.shape, dtype=bool)
    with np.errstate(invalid="ignore"):
        x[finite & (x < range[0])] = np.nan
        x[finite & (x > range[1])] = np.nan
    return x


def oob_censor_any(x, range=(0.0, 1.0)) -> np.ndarray:
    """:func:`oob_censor` of every value, infinite ones too."""
    return oob_censor(x, range, only_finite=False)


def oob_discard(x, range=(0.0, 1.0)) -> np.ndarray:
    """Only the values inside ``range``."""
    x = np.asarray(x, dtype=float)
    with np.errstate(invalid="ignore"):
        return x[(x >= range[0]) & (x <= range[1])]


def oob_squish(x, range=(0.0, 1.0), only_finite: bool = True) -> np.ndarray:
    """Values outside ``range`` moved to its nearer end (only the finite ones
    with ``only_finite``)."""
    x = np.array(x, dtype=float)
    finite = np.isfinite(x) if only_finite else np.ones(x.shape, dtype=bool)
    with np.errstate(invalid="ignore"):
        x[finite & (x < range[0])] = range[0]
        x[finite & (x > range[1])] = range[1]
    return x


def oob_squish_any(x, range=(0.0, 1.0)) -> np.ndarray:
    """:func:`oob_squish` of every value, infinite ones too."""
    return oob_squish(x, range, only_finite=False)


def oob_squish_infinite(x, range=(0.0, 1.0)) -> np.ndarray:
    """``-Inf`` and ``Inf`` at the ends of ``range``."""
    x = np.array(x, dtype=float)
    x[x == -np.inf] = range[0]
    x[x == np.inf] = range[1]
    return x


def oob_keep(x, range=(0.0, 1.0)) -> np.ndarray:
    """The values as they are."""
    return np.asarray(x, dtype=float)


censor = oob_censor
discard = oob_discard
squish = oob_squish
squish_infinite = oob_squish_infinite

"""R's ``quantile(x, probs, type)`` (``quantile.default``, R's
stats/R/quantile.R), as R evaluates it.

A leaf module, so :mod:`hea.formula` can place knots with it without importing
:mod:`hea.R`.
"""

from __future__ import annotations

import numpy as np

_PARTIAL_MAX = 32


def _order_stats(x: np.ndarray, pos) -> np.ndarray:
    """``x`` with the order statistics at the 0-based positions ``pos`` in
    place, as ``sort(x, partial = pos + 1)`` leaves them: a partition at a
    few positions, a full sort for many."""
    kth = np.unique(np.asarray(pos, dtype=np.int64))
    if kth.size > _PARTIAL_MAX:
        return np.sort(x)
    return np.partition(x, kth)


def r_quantile7(x, probs) -> np.ndarray:
    """``quantile(x, probs, names = FALSE)``, type 7, for finite ``x``:
    ``index <- 1 + (n - 1) * probs``, ``qs <- x[floor(index)]`` of the sorted
    ``x``, and where ``index`` is fractional and the bracketing order
    statistics differ, ``(1 - h) * qs + h * x[ceiling(index)]`` with
    ``h = index - floor(index)``, each operation rounded on its own."""
    x = np.asarray(x, dtype=float).ravel()
    p = np.atleast_1d(np.asarray(probs, dtype=float))
    p = np.maximum(0.0, np.minimum(1.0, p))
    n = x.size
    index = 1.0 + float(max(n - 1, 0)) * p
    xs = _order_stats(x, np.concatenate([np.floor(index), np.ceil(index)]) - 1)
    lo = np.floor(index)
    hi = np.ceil(index)
    qs = xs[lo.astype(np.int64) - 1].copy()
    x_hi = xs[hi.astype(np.int64) - 1]
    i = (index > lo) & (x_hi != qs)
    h = (index - lo)[i]
    qs[i] = (1.0 - h) * qs[i] + h * x_hi[i]
    return qs


_DBL_EPS = 2.220446049250313e-16
_NA_REAL = np.frombuffer(np.uint64(0x7FF80000000007A2).tobytes(), dtype=np.float64)[0]
_TYPE_AB = {
    4: (0.0, 1.0),
    5: (0.5, 0.5),
    6: (0.0, 0.0),
    8: (1 / 3, 1 / 3),
    9: (3 / 8, 3 / 8),
}


def r_quantile(x, probs=(0.0, 0.25, 0.5, 0.75, 1.0), na_rm=False, type=7) -> np.ndarray:
    """``quantile(x, probs, na.rm, names = FALSE, type)`` of a numeric
    vector, every type 1 to 9.

    Type 7 interpolates between the order statistics at ``floor`` and
    ``ceiling`` of ``1 + (n - 1) p``. Types 1 to 3 step at ``n p`` (``n p -
    0.5`` for type 3) and types 4 to 9 interpolate at ``a + p (n + 1 - a -
    b)``, with the integer part taken as ``floor(np (1 + 4 eps))`` and a
    fraction below ``4 eps`` set to zero, over ``x`` padded with two copies
    of its minimum and maximum at each end. Interpolation is ``(1 - h) lo +
    h hi`` with each operation rounded, and only where the two order
    statistics differ, so equal infinities come back as they are. A NaN
    probability comes back as itself, and an empty ``x`` gives NA.
    """
    if type not in (1, 2, 3, 4, 5, 6, 7, 8, 9):
        raise ValueError("'type' must be an integer in 1..9")
    x = np.asarray(x, dtype=float).ravel()
    if na_rm:
        x = x[~np.isnan(x)]
    elif np.isnan(x).any():
        raise ValueError("missing values and NaN's not allowed if 'na.rm' is FALSE")
    p = np.atleast_1d(np.asarray(probs, dtype=float)).astype(float).ravel()
    p_ok = ~np.isnan(p)
    eps = 100 * _DBL_EPS
    if np.any(p_ok & ((p < -eps) | (p > 1 + eps))):
        raise ValueError("'probs' outside [0,1]")
    p = np.where(p_ok, np.maximum(0.0, np.minimum(1.0, p)), p)
    n = x.size
    qs = np.where(p_ok, _NA_REAL, p)
    if n == 0 or not p_ok.any():
        return qs
    pk = p[p_ok]
    if type == 7:
        index = 1.0 + float(n - 1) * pk
        lo = np.floor(index)
        hi = np.ceil(index)
        xs = _order_stats(x, np.concatenate([lo, hi]) - 1)
        q = xs[lo.astype(np.int64) - 1].copy()
        x_hi = xs[hi.astype(np.int64) - 1]
        i = (index > lo) & (x_hi != q)
        h = (index - lo)[i]
        with np.errstate(invalid="ignore"):
            q[i] = (1.0 - h) * q[i] + h * x_hi[i]
        qs[p_ok] = q
        return qs
    fuzz = 4 * _DBL_EPS
    if type <= 3:
        nppm = n * pk - 0.5 if type == 3 else n * pk
        j = np.floor(nppm * (1 + fuzz))
        if type == 1:
            h = (nppm > j).astype(float)
        elif type == 2:
            h = ((nppm > j).astype(float) + 1.0) / 2.0
        else:
            h = ((nppm != j) | (np.mod(j, 2.0) == 1.0)).astype(float)
    else:
        a, b = _TYPE_AB[type]
        nppm = a + pk * (n + 1 - a - b)
        j = np.floor(nppm * (1 + fuzz))
        h = nppm - j
        h[np.abs(h) < fuzz] = 0.0
    ji = j.astype(np.int64)
    pos = np.concatenate([[0, n - 1], ji - 1, ji])
    xs = _order_stats(x, pos[(pos >= 0) & (pos < n)])
    xx = np.concatenate([xs[:1], xs[:1], xs, xs[-1:], xs[-1:]])
    x_lo = xx[ji + 1]
    x_hi = xx[ji + 2]
    q = np.where(h == 1.0, x_hi, x_lo)
    other = (h > 0.0) & (h < 1.0) & (x_lo != x_hi)
    with np.errstate(invalid="ignore"):
        q[other] = (1.0 - h[other]) * x_lo[other] + h[other] * x_hi[other]
    qs[p_ok] = q
    return qs


def r_median(x, na_rm: bool = False) -> float:
    """``median(x, na.rm)`` (stats' ``median.default``) of a numeric vector:
    the middle order statistic for odd ``n``, R's two-pass ``mean`` of the
    two middle ones for even ``n``; NA when ``x`` is empty or holds an NA
    that ``na_rm`` does not drop."""
    from ._rsum import r_mean

    x = np.asarray(x, dtype=float).ravel()
    if na_rm:
        x = x[~np.isnan(x)]
    elif np.isnan(x).any():
        return float(_NA_REAL)
    n = x.size
    if n == 0:
        return float(_NA_REAL)
    half = (n + 1) // 2
    if n % 2 == 1:
        return float(np.partition(x, half - 1)[half - 1])
    xs = np.partition(x, (half - 1, half))
    return float(r_mean(xs[half - 1 : half + 1]))

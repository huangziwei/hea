"""R's ``lowess`` (stats: lowess.R, and lowess.c's ``clowess`` and
``lowest``): Cleveland's locally weighted linear fit with robustness
iterations, as ``panel.smooth`` draws it in ``plot.lm``.

The products clang contracts into fused multiply-adds when it builds
lowess.c for arm64 are fused here too (``_rfma``): the window size ``f*n +
1e-7``, the slope factor ``b*(x[j]-a) + 1``, and the interpolation
``alpha*ys[i] + (1-alpha)*ys[last]``. The three weighted sums in ``lowest``
are fused too, except where clang vectorizes them: a sum over 8 or more
terms runs its first ``count & ~7`` terms as rounded products added in
order, and fuses only the rest (``_wsum``)."""

from __future__ import annotations

import math

import numpy as np

from .._dispatch import rs_fn
from .._rfma import _rfma

_clowess_rs = rs_fn("clowess")

__all__ = ["lowess"]


def lowess(x, y=None, f: float = 2 / 3, iter: int = 3, delta=None) -> dict:
    """R ``lowess(x, y, f, iter, delta)``: the points ordered by ``x``
    (``order``, ties kept in their order) and the smooth at each. ``y``
    omitted smooths ``x`` against its index (``xy.coords``); ``delta``
    defaults to ``0.01 * diff(range(x))``. Returns ``{"x": ..., "y": ...}``."""
    xv = np.asarray(x, dtype=float).ravel()
    if y is None:
        yv = xv
        xv = np.arange(1, xv.size + 1, dtype=float)
    else:
        yv = np.asarray(y, dtype=float).ravel()
        if yv.size != xv.size:
            raise ValueError("'x' and 'y' lengths differ")
    if xv.size == 0:
        raise ValueError("invalid input")
    o = np.argsort(xv, kind="stable")
    xs = xv[o]
    ys = yv[o]
    if delta is None:
        # range(x) is the sorted ends; a NaN sorts last, as NA makes the range
        delta = 0.01 * (float(xs[-1]) - float(xs[0]))
    f = float(f)
    if not math.isfinite(f) or f <= 0:
        raise ValueError("'f' must be finite and > 0")
    if iter is None or (isinstance(iter, float) and not math.isfinite(iter)):
        raise ValueError("'iter' must be finite and >= 0")
    it = int(iter)
    if it < 0:
        raise ValueError("'iter' must be finite and >= 0")
    delta = float(delta)
    if not math.isfinite(delta) or delta < 0:
        raise ValueError("'delta' must be finite and > 0")
    if _clowess_rs is not None:
        fit = np.asarray(_clowess_rs(xs, ys, f, it, delta))
    else:
        fit = _clowess(xs, ys, f, it, delta)
    return {"x": xs, "y": fit}


def _wsum(w, v, lo: int, hi: int) -> float:
    """``s = 0; for (j = lo; j <= hi; j++) s += w[j]*v[j]`` (1-based) as
    lowess.c's build runs it: 8 or more terms go through the vector loop,
    two lanes unrolled four times, whose products are rounded and added in
    order, and the ``count % 8`` left over are fused one at a time."""
    count = hi - lo + 1
    split = lo - 1 + (count & ~7 if count >= 8 else 0)
    s = 0.0
    for k in range(lo - 1, split):
        s += w[k] * v[k]
    for k in range(split, hi):
        s = _rfma(w[k], v[k], s)
    return s


def _lowest(x, y, n, xs, nleft, nright, w, userw, rw):
    """lowess.c's ``lowest``: the fit at ``xs`` from points ``nleft`` to
    ``nright`` (1-based), weights written to ``w``; ``None`` when they
    sum to zero."""
    rng = x[n - 1] - x[0]
    d_l = xs - x[nleft - 1]
    d_r = x[nright - 1] - xs
    h = d_l + d_r if (math.isnan(d_l) or math.isnan(d_r)) else max(d_l, d_r)
    h9 = 0.999 * h
    h1 = 0.001 * h
    a = 0.0
    j = nleft
    while j <= n:
        w[j - 1] = 0.0
        r = abs(x[j - 1] - xs)
        if r <= h9:
            if r <= h1:
                w[j - 1] = 1.0
            else:
                t = r / h
                u = 1.0 - t * t * t
                w[j - 1] = u * u * u
            if userw:
                w[j - 1] *= rw[j - 1]
            a += w[j - 1]
        elif x[j - 1] > xs:
            break
        j += 1
    nrt = j - 1
    if a <= 0.0:
        return None
    for j in range(nleft, nrt + 1):
        w[j - 1] /= a
    if h > 0.0:
        a = _wsum(w, x, nleft, nrt)
        b = xs - a
        sq = [0.0] * n
        for j in range(nleft, nrt + 1):
            d = x[j - 1] - a
            sq[j - 1] = d * d
        c = _wsum(w, sq, nleft, nrt)
        if math.sqrt(c) > 0.001 * rng:
            b /= c
            for j in range(nleft, nrt + 1):
                w[j - 1] *= _rfma(b, x[j - 1] - a, 1.0)
    return _wsum(w, y, nleft, nrt)


def _clowess(x, y, f: float, nsteps: int, delta: float) -> np.ndarray:
    """lowess.c's ``clowess`` on ``x`` sorted: windows of ``ns`` points,
    fits ``delta`` apart with linear interpolation between them, then
    ``nsteps`` reweightings by the bisquare of the residuals over six
    times their median."""
    x = x.tolist()
    y = y.tolist()
    n = len(x)
    ys = [0.0] * n
    if n < 2:
        ys[0] = y[0]
        return np.asarray(ys)
    res = [0.0] * n
    rw = [0.0] * n
    ns = max(2, min(n, int(_rfma(f, float(n), 1e-7))))
    it = 1
    while it <= nsteps + 1:
        nleft = 1
        nright = ns
        last = 0
        i = 1
        while True:
            if nright < n:
                d1 = x[i - 1] - x[nleft - 1]
                d2 = x[nright] - x[i - 1]
                if d1 > d2:
                    nleft += 1
                    nright += 1
                    continue
            fit = _lowest(x, y, n, x[i - 1], nleft, nright, res, it > 1, rw)
            ys[i - 1] = y[i - 1] if fit is None else fit
            if last < i - 1:
                denom = x[i - 1] - x[last - 1]
                for j in range(last + 1, i):
                    alpha = (x[j - 1] - x[last - 1]) / denom
                    ys[j - 1] = _rfma(alpha, ys[i - 1], ys[last - 1] * (1.0 - alpha))
            last = i
            cut = x[last - 1] + delta
            i = last + 1
            while i <= n:
                if x[i - 1] > cut:
                    break
                if x[i - 1] == x[last - 1]:
                    ys[i - 1] = ys[last - 1]
                    last = i
                i += 1
            i = max(last + 1, i - 1)
            if last >= n:
                break
        for k in range(n):
            res[k] = y[k] - ys[k]
        sc = 0.0
        for k in range(n):
            sc += abs(res[k])
        sc /= n
        if it > nsteps:
            break
        ar = np.abs(np.asarray(res))
        m1 = n // 2
        if n % 2 == 0:
            m2 = n - m1 - 1
            part = np.partition(ar, (m2, m1))
            cmad = 3.0 * (float(part[m1]) + float(part[m2]))
        else:
            cmad = 6.0 * float(np.partition(ar, m1)[m1])
        if cmad < 1e-7 * sc:
            break
        c9 = 0.999 * cmad
        c1 = 0.001 * cmad
        for k in range(n):
            r = abs(res[k])
            if r <= c1:
                rw[k] = 1.0
            elif r <= c9:
                t = r / cmad
                u = 1.0 - t * t
                rw[k] = u * u
            else:
                rw[k] = 0.0
        it += 1
    return np.asarray(ys)

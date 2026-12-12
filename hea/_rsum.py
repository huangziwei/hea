"""R's in-order ``LDOUBLE`` accumulation, the primitive under base R's
``mean``, ``colSums``, ``colMeans``, ``rowSums`` and ``rowMeans``.

R sums a double vector with a plain loop, ``LDOUBLE s = 0.0; for (k) s += x[k];``
(``real_mean`` in summary.c, ``do_colsum`` in array.c). numpy's ``sum`` and
``mean`` reduce pairwise, which rounds differently in the last bits; those
bits decide eigenvector signs downstream (the thin-plate basis is built from
covariates centred on ``mean(x)``). ``np.cumsum`` is a left-to-right loop, and
``np.longdouble`` is the C ``long double`` R's ``LDOUBLE`` names on the same
platform (80-bit on x86-64 Linux, double on arm64 macOS).

A leaf module: :mod:`hea.formula` and :mod:`hea.R` both import it, and
:mod:`hea.R` imports :mod:`hea.formula`.
"""

from __future__ import annotations

import math

import numpy as np

from ._dispatch import rs_fn
from ._rformat import NA_REAL, r_isna

_BLOCK = 1 << 20
# where ``long double`` is ``double`` the in-order sum is a plain double loop,
# which the extension runs without materializing the cumulative sums
_LD_IS_DOUBLE = np.finfo(np.longdouble).nmant == 52
_sum_cols_rs = rs_fn("sum_cols_inorder") if _LD_IS_DOUBLE else None
_sum_rs = rs_fn("sum_inorder") if _LD_IS_DOUBLE else None
_rowsums_prod_rs = rs_fn("rowsums_prod") if _LD_IS_DOUBLE else None


_QUIET_BIT = 1 << 51


def _fadd_ordered(a: float, b: float) -> float:
    """What AArch64's ``fadd(a, b)`` returns (``FPProcessNaNs``): a
    signaling NaN operand quieted, ``a`` before ``b``; else a quiet NaN
    operand, ``a`` before ``b``; else the sum. Which NaN a sum ends in
    decides whether R prints NA or NaN."""

    def bits(v: float) -> int:
        return int(np.float64(v).view(np.uint64))

    def quieted(v: float) -> float:
        return float(np.uint64(bits(v) | _QUIET_BIT).view(np.float64))

    for v in (a, b):
        if math.isnan(v) and not bits(v) & _QUIET_BIT:
            return quieted(v)
    for v in (a, b):
        if math.isnan(v):
            return v
    return a + b


def _ld_sum_rows(xl: np.ndarray, elem_first: bool = False) -> np.ndarray:
    """Column sums of a 2-D ``long double`` array, each column accumulated
    over rows in order from ``0.0``. Row blocks are chained by seeding each
    block's ``cumsum`` with the running sum, which keeps the order intact
    while bounding the scratch memory. Where ``long double`` is ``double``,
    a column whose sum is NaN is summed again by :func:`_fadd_ordered` with
    the running sum as the first operand (``sum``, ``colSums``, ``mean``),
    or the element first when ``elem_first`` (``rowSums``, whose loop clang
    compiles that way); the extension does the same."""
    n, p = xl.shape
    s = np.zeros(p, dtype=np.longdouble)
    if n == 0 or p == 0:
        return s
    if _sum_cols_rs is not None:
        return np.asarray(
            _sum_cols_rs(np.asarray(xl, dtype=np.float64), elem_first=elem_first)
        )
    step = max(1, _BLOCK // p)
    with np.errstate(invalid="ignore", over="ignore"):
        for a in range(0, n, step):
            blk = np.concatenate([s[None, :], xl[a : a + step]], axis=0)
            s = np.cumsum(blk, axis=0)[-1]
    if _LD_IS_DOUBLE:
        for j in np.flatnonzero(np.isnan(s)):
            t = 0.0
            for v in np.asarray(xl[:, j], dtype=float).tolist():
                t = _fadd_ordered(v, t) if elem_first else _fadd_ordered(t, v)
            s[j] = t
    return s


def _ld_sum(xl: np.ndarray) -> np.longdouble:
    """``LDOUBLE s = 0.0; for (k) s += x[k];`` over a 1-D ``long double`` array."""
    return _ld_sum_rows(np.asarray(xl, dtype=np.longdouble).reshape(-1, 1))[0]


def r_sum(x) -> float:
    """R's ``sum(x)`` for a double vector or matrix: the elements in R's
    (column-major) order accumulated left to right in ``LDOUBLE``."""
    x = np.asarray(x, dtype=float).ravel(order="F")
    if _sum_rs is not None:
        return _sum_rs(x)
    return float(_ld_sum(x))


def r_prod(x) -> float:
    """R's ``prod(x)`` for a double vector or matrix (summary.c ``rprod``):
    the elements in R's (column-major) order multiplied left to right into
    an ``LDOUBLE`` starting at 1, then ``Inf`` past ``DBL_MAX``, ``-Inf``
    past ``-DBL_MAX``, else the double."""
    x = np.asarray(x, dtype=float).ravel(order="F")
    if _LD_IS_DOUBLE:
        s = 1.0
        for v in x.tolist():
            s *= v
        return s
    acc = np.longdouble(1.0)
    with np.errstate(over="ignore", invalid="ignore"):
        for v in x:
            acc = acc * np.longdouble(v)
    big = np.longdouble(np.finfo(float).max)
    if acc > big:
        return math.inf
    if acc < -big:
        return -math.inf
    return float(acc)


def r_mean(x) -> float:
    """``real_mean`` (R summary.c), the body of ``mean.default`` for a double
    vector: the in-order sum divided by n, then the in-order sum of the
    residuals from it, divided by n, added back. If the first sum overflows,
    each term is divided by n (in double) before summing, and the residual
    correction is accumulated pre-divided too. n = 0 gives NaN, as in R. A
    matrix is read in R's column-major order."""
    xd = np.asarray(x, dtype=float).ravel(order="F")
    n = xd.size
    xl = xd.astype(np.longdouble)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        s = _ld_sum(xl)
        finite_s = math.isfinite(float(s))
        if finite_s:
            s = s / n
        else:
            s = _ld_sum((xd / n).astype(np.longdouble))
        if finite_s and math.isfinite(float(s)):
            t = _ld_sum(xl - s)
            s = s + t / n
        elif math.isfinite(float(s)):
            t = _ld_sum((xl - s) / n)
            s = s + t
    return float(s)


def r_mean_int(x) -> float:
    """``integer_mean`` / ``logical_mean`` (R summary.c), ``mean`` of an
    integer or logical vector: the in-order sum in R's long double divided by
    n in it, then rounded to double, in one pass where :func:`r_mean`
    corrects a double vector's mean in a second."""
    xl = np.asarray(x).astype(np.longdouble).ravel()
    with np.errstate(invalid="ignore", divide="ignore"):
        return float(_ld_sum(xl) / np.longdouble(xl.size))


def r_colsums(x: np.ndarray, na_rm: bool = False, mean: bool = False) -> np.ndarray:
    """``do_colsum`` (R array.c) for ``colSums`` / ``colMeans`` on a double
    matrix: each column summed in order in ``LDOUBLE``; with ``na_rm`` NaNs
    are skipped and not counted; ``colMeans`` divides by that count (NaN when
    it is zero)."""
    a = np.asarray(x, dtype=float)
    if a.ndim == 1:
        a = a.reshape(-1, 1)
    xl = a.astype(np.longdouble)
    if na_rm:
        miss = np.isnan(a)
        xl[
            miss
        ] = (
            -0.0
        )  # the additive identity: skipping a term and adding -0.0 agree bit-for-bit
        cnt = (~miss).sum(axis=0)
    else:
        cnt = np.full(a.shape[1], a.shape[0])
    s = _ld_sum_rows(xl)
    if mean:
        with np.errstate(invalid="ignore", divide="ignore"):
            s = s / cnt
    return s.astype(float)


def r_rowsums(x: np.ndarray, na_rm: bool = False, mean: bool = False) -> np.ndarray:
    """``do_colsum`` (R array.c) for ``rowSums`` / ``rowMeans`` on a double
    matrix: an ``LDOUBLE`` accumulator per row, adding the columns in order;
    ``rowMeans`` divides by p, or by the per-row count of non-NaN entries
    when ``na_rm``."""
    a = np.asarray(x, dtype=float)
    if a.ndim == 1:
        a = a.reshape(-1, 1)
    # a column-major ``a`` is summed where it lies when long double is double
    xl = a.astype(np.longdouble) if na_rm else np.asarray(a, dtype=np.longdouble)
    if na_rm:
        miss = np.isnan(a)
        xl[miss] = -0.0
        cnt = (~miss).sum(axis=1)
    else:
        cnt = np.full(a.shape[0], a.shape[1])
    s = _ld_sum_rows(np.ascontiguousarray(xl.T), elem_first=True)
    if mean:
        with np.errstate(invalid="ignore", divide="ignore"):
            s = s / cnt
    return s.astype(float)


def r_rowsums_prod(h: np.ndarray, x: np.ndarray) -> np.ndarray:
    """``rowSums(h * x)`` for two matrices of one shape: :func:`r_rowsums`
    of the elementwise product. When both are column-major the extension
    adds each row's products in R's order without forming the product."""
    h = np.asarray(h, dtype=float)
    x = np.asarray(x, dtype=float)
    if (
        _rowsums_prod_rs is not None
        and h.ndim == 2
        and h.shape == x.shape
        and h.flags.f_contiguous
        and x.flags.f_contiguous
    ):
        return np.asarray(_rowsums_prod_rs(h, x))
    return r_rowsums(h * x)


def _fuses_in_double() -> bool:
    """Whether R's ``LDOUBLE`` is ``double`` and its build contracts
    ``a*b + c`` (arm64 macOS)."""
    from ._rfma import _R_FMA

    return _R_FMA and np.finfo(np.longdouble).bits == 64


def _two_pass_mean(xd: np.ndarray) -> float:
    """cov.c's ``MEAN`` / ``MEAN_`` for one column restricted to the rows
    used: the in-order ``LDOUBLE`` sum over n, then, when that is finite,
    the in-order sum of the residuals from it over n added back; stored as a
    double."""
    n = xd.size
    xl = xd.astype(np.longdouble)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        tmp = _ld_sum(xl) / n
        if math.isfinite(float(tmp)):
            tmp = tmp + _ld_sum(xl - tmp) / n
    return float(tmp)


def _cross_sum(x, mx: float, y, my: float, *, fused: bool) -> np.longdouble:
    """``sum += (LDOUBLE)(xx[k] - xxm) * (yy[k] - yym)`` from 0 over the rows
    used, in order. Where :func:`_fuses_in_double`, a loop clang leaves
    scalar (``fused``: the complete-case and pairwise loops, whose
    ``if (ind[k])`` / ``ISNAN`` tests it does not vectorize, and
    ``cov_na_2``'s standard-deviation loop) makes every term one fused
    multiply-add; the NA-propagating cross products are vectorized, eight
    rounded products at a time added in order, with only the last ``n % 8``
    terms fused (every term when n < 8). Elsewhere the differences from the
    ``LDOUBLE`` means, the products and the sum are ``long double``."""
    from ._rfma import _rfma, _rfma_dot

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    with np.errstate(invalid="ignore", over="ignore"):
        if _fuses_in_double():
            d = x - mx
            e = y - my
            if fused:
                return np.longdouble(_rfma_dot(d, e))
            n = d.size
            nv = n - n % 8 if n >= 8 else 0
            s = float(_ld_sum(d[:nv] * e[:nv])) if nv else 0.0
            for a, b in zip(d[nv:].tolist(), e[nv:].tolist()):
                s = _rfma(a, b, s)
            return np.longdouble(s)
        dl = x.astype(np.longdouble) - np.longdouble(mx)
        el = y.astype(np.longdouble) - np.longdouble(my)
        return _ld_sum(dl * el)


def r_var(x) -> float:
    """R's ``var(x)`` for a double vector without NA: stats' C ``cov`` on its
    ``"everything"`` path (``cov_na_1``), :func:`_two_pass_mean` and the
    vectorized :func:`_cross_sum` over ``n - 1``. n < 2 gives R's NA
    (``NA_REAL``)."""
    xd = np.asarray(x, dtype=float).ravel()
    n = xd.size
    if n < 2:
        return NA_REAL
    m = _two_pass_mean(xd)
    with np.errstate(invalid="ignore", divide="ignore"):
        return float(_cross_sum(xd, m, xd, m, fused=False) / (n - 1))


def r_var_complete(x) -> float:
    """R's ``var(x, na.rm = TRUE)``: stats' C ``cov`` on its
    ``"na.or.complete"`` path (``cov_complete1``) over the entries that are
    not NA or NaN, :func:`_two_pass_mean` and the scalar :func:`_cross_sum`
    over ``nobs - 1``. Fewer than two complete entries give R's NA
    (``NA_REAL``)."""
    xd = np.asarray(x, dtype=float).ravel()
    xd = xd[~np.isnan(xd)]
    n = xd.size
    if n < 2:
        return NA_REAL
    m = _two_pass_mean(xd)
    with np.errstate(invalid="ignore", divide="ignore"):
        return float(_cross_sum(xd, m, xd, m, fused=True) / (n - 1))


_COR_USES = (
    "all.obs",
    "complete.obs",
    "pairwise.complete.obs",
    "everything",
    "na.or.complete",
)


def _r_sqrt(v: np.longdouble) -> float:
    """``(double) SQRTL(v)``."""
    return float(np.sqrt(np.longdouble(v)))


def _clamp(v: float) -> float:
    """cov.c's ``CLAMP``: 1 at or above 1, -1 at or below -1, else ``v``
    (NaN passes through)."""
    if v >= 1.0:
        return 1.0
    if v <= -1.0:
        return -1.0
    return v


def _pairwise_body(xx, yy, cor: bool, sd_0: list) -> float:
    """``COV_PAIRWISE_BODY`` for one pair of columns: the rows where neither
    is NA; the means are one in-order ``LDOUBLE`` pass each (no residual
    correction), and the cross sum and, for ``cor``, the two sums of squares
    accumulate in the same scalar loop."""
    ok = ~(np.isnan(xx) | np.isnan(yy))
    nobs = int(ok.sum())
    if nobs < 2:
        return NA_REAL
    xs = xx[ok]
    ys = yy[ok]
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        xmean = _ld_sum(xs.astype(np.longdouble)) / nobs
        ymean = _ld_sum(ys.astype(np.longdouble)) / nobs
        n1 = nobs - 1
        if _fuses_in_double():
            sm = _cross_sum(xs, float(xmean), ys, float(ymean), fused=True)
        else:
            dl = xs.astype(np.longdouble) - xmean
            el = ys.astype(np.longdouble) - ymean
            sm = _ld_sum(dl * el)
        if not cor:
            return float(sm / n1)
        if _fuses_in_double():
            xsd = _cross_sum(xs, float(xmean), xs, float(xmean), fused=True)
            ysd = _cross_sum(ys, float(ymean), ys, float(ymean), fused=True)
        else:
            xsd = _ld_sum(dl * dl)
            ysd = _ld_sum(el * el)
        if xsd == 0.0 or ysd == 0.0:
            sd_0[0] = True
            return NA_REAL
        xsd = xsd / n1
        ysd = ysd / n1
        sm = sm / n1
        sm = sm / (np.sqrt(xsd) * np.sqrt(ysd))
        return _clamp(float(sm))


def _kendall_sum(xx, yy) -> float:
    """cov.c's Kendall cross sum: ``sign(xx[k] - xx[n1]) * sign(yy[k] -
    yy[n1])`` over every ordered pair of rows, each unordered pair twice.
    A sum of integers, exact in any order; an infinite difference's NaN
    carries through."""
    n = xx.size
    s = 0.0
    step = max(1, (1 << 22) // max(n, 1))
    with np.errstate(invalid="ignore"):
        for a in range(0, n, step):
            dx = np.sign(xx[a : a + step, None] - xx[None, :])
            dy = np.sign(yy[a : a + step, None] - yy[None, :])
            s += float((dx * dy).sum())
    return s


def _kendall_unequal(xx) -> float:
    """``COV_SDEV``'s Kendall count: the ordered pairs of rows whose values
    differ (``sign(. - .)^2``)."""
    n = xx.size
    c = 0
    step = max(1, (1 << 22) // max(n, 1))
    for a in range(0, n, step):
        c += int(np.count_nonzero(xx[a : a + step, None] != xx[None, :]))
    return float(c)


def _cov_kendall(X, Y, rows, ans, cor: bool, sd_0: list) -> None:
    """The Kendall branches of ``cov_complete1``/``cov_complete2`` (``rows``
    the complete rows) and ``cov_na_1``/``cov_na_2`` (``rows`` None: every
    row, a column with NA giving NA). With ``y`` absent the standard
    deviations are ``sqrt`` of the diagonal sums and the diagonal is 1, NA
    columns included; with ``y`` they are ``SQRTL`` of each column's count
    of unequal pairs."""
    n = X.shape[0]
    if (n if rows is None else int(rows.sum())) <= 1:
        ans[:] = NA_REAL
        return
    if rows is not None:
        X = X[rows]
        Y = None if Y is None else Y[rows]
        has_x = np.zeros(X.shape[1], dtype=bool)
        has_y = None if Y is None else np.zeros(Y.shape[1], dtype=bool)
    else:
        has_x = np.isnan(X).any(axis=0)
        has_y = None if Y is None else np.isnan(Y).any(axis=0)
    ncx = X.shape[1]
    with np.errstate(invalid="ignore", divide="ignore"):
        if Y is None:
            for i in range(ncx):
                for j in range(i + 1):
                    if has_x[i] or has_x[j]:
                        ans[i, j] = ans[j, i] = NA_REAL
                    else:
                        ans[i, j] = ans[j, i] = _kendall_sum(X[:, i], X[:, j])
            if cor:
                xm = [NA_REAL if has_x[i] else math.sqrt(ans[i, i]) for i in range(ncx)]
                for i in range(ncx):
                    if not has_x[i]:
                        for j in range(i):
                            if xm[i] == 0 or xm[j] == 0:
                                sd_0[0] = True
                                ans[i, j] = ans[j, i] = NA_REAL
                            else:
                                v = _clamp(ans[i, j] / (xm[i] * xm[j]))
                                ans[i, j] = ans[j, i] = v
                    ans[i, i] = 1.0
            return
        ncy = Y.shape[1]
        for i in range(ncx):
            for j in range(ncy):
                if has_x[i] or has_y[j]:
                    ans[i, j] = NA_REAL
                else:
                    ans[i, j] = _kendall_sum(X[:, i], Y[:, j])
        if cor:
            xm = [_r_sqrt(_kendall_unequal(X[:, i])) for i in range(ncx)]
            ym = [_r_sqrt(_kendall_unequal(Y[:, j])) for j in range(ncy)]
            for i in range(ncx):
                if has_x[i]:
                    continue
                for j in range(ncy):
                    if has_y[j]:
                        continue
                    if xm[i] == 0.0 or ym[j] == 0.0:
                        sd_0[0] = True
                        ans[i, j] = NA_REAL
                    else:
                        ans[i, j] = _clamp(ans[i, j] / (xm[i] * ym[j]))


def _pairwise_kendall(xx, yy, cor: bool, sd_0: list) -> float:
    """``COV_PAIRWISE_BODY``'s Kendall branch: each unordered pair of the
    rows where neither is NA once, so half the ordered sums."""
    ok = ~(np.isnan(xx) | np.isnan(yy))
    if int(ok.sum()) < 2:
        return NA_REAL
    xs, ys = xx[ok], yy[ok]
    sm = _kendall_sum(xs, ys) / 2
    if not cor:
        return sm
    xsd = _kendall_unequal(xs) / 2
    ysd = _kendall_unequal(ys) / 2
    if xsd == 0.0 or ysd == 0.0:
        sd_0[0] = True
        return NA_REAL
    return _clamp(sm / (_r_sqrt(xsd) * _r_sqrt(ysd)))


def r_corcov(
    x, y=None, use: str = "everything", cor: bool = False, kendall: bool = False
):
    """stats' C ``corcov`` (cov.c) for ``cov``/``cor``/``var``:
    ``x`` a vector or an n-by-p matrix, ``y`` ``None`` or the same with n
    rows, ``use`` partially matched as R's ``pmatch`` does. ``"everything"``
    propagates a column's NA (``cov_na_1``/``cov_na_2``); ``"all.obs"``,
    ``"complete.obs"`` and ``"na.or.complete"`` use the rows complete in
    every column (``cov_complete1``/``cov_complete2``), the first refusing
    an NA, the first two an empty result; ``"pairwise.complete.obs"`` takes
    each pair's own complete rows. The means are :func:`_two_pass_mean`
    except on the pairwise path. ``cor`` divides by the standard deviations
    (with ``y = None``, the square roots of the covariance diagonal, whose
    entries are then 1 even for a column with NA) and clamps to [-1, 1];
    a zero standard deviation gives NA and R's warning. ``kendall`` takes
    cov.c's Kendall branches: sums of sign products over pairs of rows in
    place of cross products about the means. Returns the ``ncx``-by-``ncy``
    matrix when ``x`` or ``y`` is one, else the flat vector R returns."""
    import warnings

    X = np.asarray(x, dtype=float)
    ansmat = X.ndim == 2
    X = X if ansmat else X.reshape(-1, 1)
    n, ncx = X.shape
    Y = None
    ncy = ncx
    if y is not None:
        Y = np.asarray(y, dtype=float)
        if Y.ndim == 2:
            ansmat = True
        else:
            Y = Y.reshape(-1, 1)
        if Y.shape[0] != n:
            raise ValueError("incompatible dimensions")
        ncy = Y.shape[1]
    hits = [k for k, u in enumerate(_COR_USES) if u == use] or [
        k for k, u in enumerate(_COR_USES) if use and u.startswith(use)
    ]
    if len(hits) != 1:
        raise ValueError("invalid 'use' argument")
    method = hits[0] + 1
    na_fail = method == 1
    pair = method == 3
    everything = method == 4
    empty_err = method in (1, 2, 3)
    if method == 2 and X.size == 0:
        raise ValueError("no complete element pairs")
    if empty_err and X.size == 0:
        raise ValueError("'x' is empty")
    ans = np.empty((ncx, ncy))
    sd_0 = [False]
    if everything:
        if kendall:
            _cov_kendall(X, Y, None, ans, cor, sd_0)
        else:
            _cov_na(X, Y, ans, cor, sd_0)
    elif not pair:
        ind = ~np.isnan(X).any(axis=1)
        if Y is not None:
            ind &= ~np.isnan(Y).any(axis=1)
        if na_fail and not ind.all():
            raise ValueError("missing observations in cov/cor")
        if kendall:
            _cov_kendall(X, Y, ind, ans, cor, sd_0)
        else:
            _cov_complete(X, Y, ind, ans, cor, sd_0)
        if empty_err and not ind.any():
            raise ValueError("no complete element pairs")
    else:
        body = _pairwise_kendall if kendall else _pairwise_body
        for i in range(ncx):
            for j in range(i + 1 if Y is None else ncy):
                ans[i, j] = body(X[:, i], (X if Y is None else Y)[:, j], cor, sd_0)
                if Y is None:
                    ans[j, i] = ans[i, j]
    if sd_0[0]:
        warnings.warn("the standard deviation is zero", RuntimeWarning, stacklevel=2)
    return ans if ansmat else ans.ravel()


def _cov_na(X, Y, ans, cor: bool, sd_0: list) -> None:
    """``cov_na_1`` (``Y`` is ``None``) and ``cov_na_2``."""
    n, ncx = X.shape
    if n <= 1:
        ans[:] = NA_REAL
        return
    n1 = n - 1
    has_x = np.isnan(X).any(axis=0)
    xm = [NA_REAL if has_x[i] else _two_pass_mean(X[:, i]) for i in range(ncx)]
    with np.errstate(invalid="ignore", divide="ignore"):
        if Y is None:
            for i in range(ncx):
                for j in range(i + 1):
                    if has_x[i] or has_x[j]:
                        ans[i, j] = ans[j, i] = NA_REAL
                    else:
                        s = _cross_sum(X[:, i], xm[i], X[:, j], xm[j], fused=False)
                        ans[i, j] = ans[j, i] = float(s / n1)
            if cor:
                sdv = [xm[i] if has_x[i] else math.sqrt(ans[i, i]) for i in range(ncx)]
                for i in range(ncx):
                    if not has_x[i]:
                        for j in range(i):
                            if sdv[i] == 0 or sdv[j] == 0:
                                sd_0[0] = True
                                ans[i, j] = ans[j, i] = NA_REAL
                            else:
                                v = _clamp(ans[i, j] / (sdv[i] * sdv[j]))
                                ans[i, j] = ans[j, i] = v
                    ans[i, i] = 1.0
            return
        ncy = Y.shape[1]
        has_y = np.isnan(Y).any(axis=0)
        ym = [NA_REAL if has_y[j] else _two_pass_mean(Y[:, j]) for j in range(ncy)]
        for i in range(ncx):
            for j in range(ncy):
                if has_x[i] or has_y[j]:
                    ans[i, j] = NA_REAL
                else:
                    s = _cross_sum(X[:, i], xm[i], Y[:, j], ym[j], fused=False)
                    ans[i, j] = float(s / n1)
        if cor:
            xs = [
                xm[i]
                if has_x[i]
                else _r_sqrt(
                    _cross_sum(X[:, i], xm[i], X[:, i], xm[i], fused=True) / n1
                )
                for i in range(ncx)
            ]
            ys = [
                ym[j]
                if has_y[j]
                else _r_sqrt(
                    _cross_sum(Y[:, j], ym[j], Y[:, j], ym[j], fused=True) / n1
                )
                for j in range(ncy)
            ]
            for i in range(ncx):
                if has_x[i]:
                    continue
                for j in range(ncy):
                    if has_y[j]:
                        continue
                    if xs[i] == 0.0 or ys[j] == 0.0:
                        sd_0[0] = True
                        ans[i, j] = NA_REAL
                    else:
                        ans[i, j] = _clamp(ans[i, j] / (xs[i] * ys[j]))


def _cov_complete(X, Y, ind, ans, cor: bool, sd_0: list) -> None:
    """``cov_complete1`` (``Y`` is ``None``) and ``cov_complete2`` over the
    rows ``ind``."""
    nobs = int(ind.sum())
    if nobs <= 1:
        ans[:] = NA_REAL
        return
    n1 = nobs - 1
    Xc = X[ind]
    ncx = X.shape[1]
    xm = [_two_pass_mean(Xc[:, i]) for i in range(ncx)]
    with np.errstate(invalid="ignore", divide="ignore"):
        if Y is None:
            for i in range(ncx):
                for j in range(i + 1):
                    s = _cross_sum(Xc[:, i], xm[i], Xc[:, j], xm[j], fused=True)
                    ans[i, j] = ans[j, i] = float(s / n1)
            if cor:
                sdv = [math.sqrt(ans[i, i]) for i in range(ncx)]
                for i in range(ncx):
                    for j in range(i):
                        if sdv[i] == 0 or sdv[j] == 0:
                            sd_0[0] = True
                            ans[i, j] = ans[j, i] = NA_REAL
                        else:
                            v = _clamp(ans[i, j] / (sdv[i] * sdv[j]))
                            ans[i, j] = ans[j, i] = v
                    ans[i, i] = 1.0
            return
        Yc = Y[ind]
        ncy = Y.shape[1]
        ym = [_two_pass_mean(Yc[:, j]) for j in range(ncy)]
        for i in range(ncx):
            for j in range(ncy):
                s = _cross_sum(Xc[:, i], xm[i], Yc[:, j], ym[j], fused=True)
                ans[i, j] = float(s / n1)
        if cor:
            xs = [
                _r_sqrt(_cross_sum(Xc[:, i], xm[i], Xc[:, i], xm[i], fused=True) / n1)
                for i in range(ncx)
            ]
            ys = [
                _r_sqrt(_cross_sum(Yc[:, j], ym[j], Yc[:, j], ym[j], fused=True) / n1)
                for j in range(ncy)
            ]
            for i in range(ncx):
                for j in range(ncy):
                    if xs[i] == 0.0 or ys[j] == 0.0:
                        sd_0[0] = True
                        ans[i, j] = NA_REAL
                    else:
                        ans[i, j] = _clamp(ans[i, j] / (xs[i] * ys[j]))


def r_all_equal_msg(target, current, tolerance: float | None = None) -> str | None:
    """``all.equal(target, current, tolerance)`` for two plain double
    vectors (``all.equal.numeric``, ``scale = NULL``, ``countEQ = FALSE``):
    ``None`` where R returns ``TRUE``, else R's message. Unequal lengths and
    a differing NA pattern are reported as R reports them. Otherwise the
    entries equal in both (or NA in both) are set aside and the rest
    compared by their mean absolute difference, relative to the mean
    absolute target unless that is not above ``tolerance``. The default
    tolerance is ``sqrt(.Machine$double.eps)``."""
    from ._rformat import r_format_num

    if tolerance is None:
        tolerance = math.sqrt(float(np.finfo(float).eps))
    t = np.asarray(target, dtype=float).ravel(order="F")
    c = np.asarray(current, dtype=float).ravel(order="F")
    if t.size != c.size:
        return f"Numeric: lengths ({t.size}, {c.size}) differ"
    out = np.isnan(t)
    if np.any(out != np.isnan(c)):
        return (
            f"'is.NA' value mismatch: {int(np.isnan(c).sum())} in current "
            f"{int(out.sum())} in target"
        )
    out = out | (t == c)
    if np.all(out):
        return None
    keep = ~out
    t = t[keep]
    c = c[keep]
    N = t.size
    scale = r_sum(np.abs(t) / N)
    what = "relative"
    if not (math.isfinite(scale) and scale > tolerance):
        scale = 1.0
        what = "absolute"
    xy = r_sum(np.abs(t - c) / (N * scale))
    if math.isnan(xy) or xy > tolerance:
        return f"Mean {what} difference: {r_format_num([xy])[0]}"
    return None


def r_all_equal(target, current, tolerance: float | None = None) -> bool:
    """``isTRUE(all.equal(target, current, tolerance))`` for two plain double
    vectors: :func:`r_all_equal_msg` found nothing."""
    return r_all_equal_msg(target, current, tolerance) is None


def r_cumsum(x, axis: int = 0) -> np.ndarray:
    """R's ``cumsum`` of doubles (cum.c), along ``axis`` of an array: each
    partial sum accumulated in ``LDOUBLE`` from ``0.`` and stored as a
    double, so a leading run of ``-0`` sums to ``+0``. Where a slice's total
    is NaN, ``handleNaN`` rewrites it: R's ``NaN`` from the first NaN input
    on, and ``NA`` once an NA comes at or after that NaN."""
    x = np.asarray(x, dtype=float)
    if _LD_IS_DOUBLE:
        out = np.cumsum(x, axis=axis)
    else:
        out = np.cumsum(x.astype(np.longdouble), axis=axis).astype(float)
    # numpy's first partial sum is x[0] itself; R's is 0. + x[0]. The two
    # sequences differ only in the sign of a zero, and R's is never -0
    np.add(out, 0.0, out=out)
    if x.size and np.isnan(np.take(out, -1, axis=axis)).any():
        xm = np.moveaxis(x, axis, -1)
        om = np.moveaxis(out, axis, -1)
        for idx in np.ndindex(xm.shape[:-1]):
            o = om[idx]
            if not math.isnan(o[-1]):
                continue
            has_nan = has_na = False
            for i, v in enumerate(xm[idx].tolist()):
                has_nan = has_nan or math.isnan(v)
                has_na = has_na or (has_nan and r_isna(v))
                if has_na:
                    o[i] = NA_REAL
                elif has_nan:
                    o[i] = math.nan
    return out

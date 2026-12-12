"""hea.R.distance — base-R ``stats`` distance layer.

Mechanical port of R's ``src/library/stats/R/dist.R`` and the compiled core
``src/library/stats/src/distance.c`` (``C_Cdist``). This is the metric-space
layer: it has **no clustering dependency** and is independently useful
(``cmdscale``, ``mahalanobis`` and a precomputed-matrix ``hclust`` all consume a
``Dist``). ``hea.R.clustering`` imports from here one-way (acyclic).

Surface
-------
* :class:`Dist` — R's ``"dist"`` object: the packed **lower-triangle** vector
  (column-major, exactly R's layout) plus the ``Size``/``Labels``/``Diag``/
  ``Upper``/``method``/``p`` attributes.
* :func:`dist` — the six metrics (``euclidean``, ``maximum``, ``manhattan``,
  ``canberra``, ``binary``, ``minkowski``), NA-aware, bit-exact to ``stats::dist``.
* :func:`as_dist` — square matrix → ``Dist`` (the other input path to ``hclust``).
* :func:`as_matrix_dist` — ``Dist`` → full symmetric matrix.
* :func:`format_dist`, :func:`labels_dist`, :func:`print_dist` — text accessors.

Bit-exactness
-------------
``C_Cdist`` accumulates each pair's reduction **sequentially over columns**
(``dist += dev*dev`` for ``j = 0 .. nc-1``). Floating-point ``+`` is not
associative, so the column order is load-bearing; and euclidean's ``dev*dev +
dist`` step fuses to a single ``fmadd`` on arm64 (clang's default contraction in
R's build), reproduced per-arch by ``_rfma_vec`` (see :mod:`hea.R._shared`). We
reproduce the order by keeping the reduction loop over columns sequential while
vectorizing across the independent pairs (``for j: dist = rfma(dev, dev, dist)``
over the whole pair vector) — identical arithmetic to the C loop, so the
pure-Python kernel is the 0-ulp spec the Rust kernel is checked against.
"""

from __future__ import annotations

import warnings

import numpy as np

from .._dispatch import rs_fn
from .._rlinalg import r_eigen
from .._rsum import r_sum
from ._shared import _pmatch, _rfma_vec

__all__ = [
    "Dist",
    "as_dist",
    "as_matrix_dist",
    "cmdscale",
    "dist",
    "format_dist",
    "labels_dist",
    "mahalanobis",
    "print_dist",
]

_METHODS = ("euclidean", "maximum", "manhattan", "canberra", "binary", "minkowski")

_DBL_MIN = 2.2250738585072014e-308
_DBL_MAX = 1.7976931348623157e308

_rs_cdist = rs_fn("cdist")


def _lower_tri_ij(n):
    """Row/column index arrays for R's ``dist`` packing: the strict lower
    triangle in **column-major** order — for ``j = 0..n-2``, ``i = j+1..n-1``.
    """
    if n < 2:
        z = np.empty(0, dtype=np.intp)
        return z, z
    tr, tc = np.triu_indices(n, k=1)
    return tc.astype(np.intp), tr.astype(np.intp)


def _as_matrix(x):
    """Coerce ``x`` to a 2-D float ndarray (R ``as.matrix``); a 1-D vector
    becomes an ``n x 1`` column. Row labels are not wired yet (numeric parity
    does not need them); ``Labels`` is ``None`` until a labelled consumer lands.
    """
    if not isinstance(x, np.ndarray) and hasattr(x, "to_numpy"):
        x = x.to_numpy()
    arr = np.asarray(x, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    elif arr.ndim != 2:
        raise ValueError("'x' must be a matrix or a vector")
    return arr, None


def _finish_scaled(dist, count, nc):
    """Shared tail for euclidean/manhattan/canberra/minkowski:
    ``count==0 -> NA``; ``count!=nc -> dist /= count/nc`` (the C up-scaling for
    columns dropped to NA).
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        scaled = dist / (count / nc)
        out = np.where(count != nc, scaled, dist)
        out = np.where(count != 0, out, np.nan)
    return out


def _r_pow_nonneg(x, y):
    """``R_pow(x, y)`` for non-negative ``x`` (mirrors R's ``src/main/arithmetic.c``).
    ``minkowski`` calls ``R_pow`` -- not bare libm
    ``pow`` -- so parity requires its special cases: ``y==2`` is ``x*x``, and for
    ``|x|<=11`` ``y==3``/``y==4`` are the *naive* products ``x*x*x``/``x*x*x*x``
    (one/two more roundings than ``pow``, so up to 1 ulp from it); all else is libm
    ``pow``. ``x`` here is ``|dev|`` or the running ``dist`` (both >= 0), so the
    ``x>=-11`` half of R's range test is automatic and the ``x==1``/``x==0`` short
    circuits coincide with the products.
    """
    if y == 2.0:
        return x * x
    if y == 3.0:
        return np.where(x <= 11.0, x * x * x, np.power(x, 3.0))
    if y == 4.0:
        return np.where(x <= 11.0, x * x * x * x, np.power(x, 4.0))
    return np.power(x, y)


def _cdist(x, mi, p):
    """Packed lower-triangle distance vector for method index ``mi`` (0-based
    into :data:`_METHODS`). Mirrors ``R_distance`` / the per-metric C functions.
    """
    n, nc = x.shape
    rows, cols = _lower_tri_ij(n)
    m = rows.size
    if m == 0:
        return np.empty(0, dtype=float)

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        if mi == 0:  # R_euclidean
            dist = np.zeros(m)
            count = np.zeros(m, dtype=np.int64)
            for j in range(nc):
                a, b = x[rows, j], x[cols, j]
                ok = ~(np.isnan(a) | np.isnan(b))
                dev = a - b
                use = ok & ~np.isnan(dev)
                dist = np.where(use, _rfma_vec(dev, dev, dist), dist)
                count += use
            return np.sqrt(_finish_scaled(dist, count, nc))

        if mi == 1:  # R_maximum
            dist = np.full(m, -_DBL_MAX)
            count = np.zeros(m, dtype=np.int64)
            for j in range(nc):
                a, b = x[rows, j], x[cols, j]
                ok = ~(np.isnan(a) | np.isnan(b))
                dev = np.abs(a - b)
                use = ok & ~np.isnan(dev)
                dist = np.where(use, np.maximum(dist, dev), dist)
                count += use
            return np.where(count != 0, dist, np.nan)

        if mi == 2:  # R_manhattan
            dist = np.zeros(m)
            count = np.zeros(m, dtype=np.int64)
            for j in range(nc):
                a, b = x[rows, j], x[cols, j]
                ok = ~(np.isnan(a) | np.isnan(b))
                dev = np.abs(a - b)
                use = ok & ~np.isnan(dev)
                dist += np.where(use, dev, 0.0)
                count += use
            return _finish_scaled(dist, count, nc)

        if mi == 3:  # R_canberra
            dist = np.zeros(m)
            count = np.zeros(m, dtype=np.int64)
            for j in range(nc):
                a, b = x[rows, j], x[cols, j]
                ok = ~(np.isnan(a) | np.isnan(b))
                s = np.abs(a) + np.abs(b)
                diff = np.abs(a - b)
                outer = ok & ((s > _DBL_MIN) | (diff > _DBL_MIN))
                dev = diff / s
                special = (~np.isfinite(diff)) & (diff == s)
                accept = outer & (~np.isnan(dev) | special)
                dev_used = np.where(np.isnan(dev), 1.0, dev)
                dist += np.where(accept, dev_used, 0.0)
                count += accept
            return _finish_scaled(dist, count, nc)

        if mi == 4:  # R_dist_binary
            dist = np.zeros(m, dtype=np.int64)
            count = np.zeros(m, dtype=np.int64)
            total = np.zeros(m, dtype=np.int64)
            warned = False
            for j in range(nc):
                a, b = x[rows, j], x[cols, j]
                nn = ~(np.isnan(a) | np.isnan(b))  # both_non_NA
                fin = np.isfinite(a) & np.isfinite(b)  # both_FINITE
                if np.any(nn & ~fin):
                    warned = True
                valid = nn & fin
                either = (a != 0.0) | (b != 0.0)
                both = (a != 0.0) & (b != 0.0)
                cnt = valid & either
                count += cnt
                dist += (cnt & ~both).astype(np.int64)
                total += valid
            if warned:
                warnings.warn("treating non-finite values as NA", stacklevel=2)
            ratio = dist / count
            out = np.where(count != 0, ratio, 0.0)
            return np.where(total != 0, out, np.nan)

        if mi == 5:  # R_minkowski
            dist = np.zeros(m)
            count = np.zeros(m, dtype=np.int64)
            for j in range(nc):
                a, b = x[rows, j], x[cols, j]
                ok = ~(np.isnan(a) | np.isnan(b))
                dev = a - b
                use = ok & ~np.isnan(dev)
                dist += np.where(use, _r_pow_nonneg(np.abs(dev), p), 0.0)
                count += use
            return _r_pow_nonneg(_finish_scaled(dist, count, nc), 1.0 / p)

    raise ValueError("distance(): invalid distance")  # pragma: no cover


class Dist:
    """R's ``"dist"`` object — a packed lower-triangle distance vector + attrs.

    ``data`` is the column-major strict-lower-triangle vector (length
    ``Size*(Size-1)/2``); the object is vector-like (``len``, iteration,
    ``np.asarray``) so ``as.vector``/``format`` style callers see the raw values,
    exactly as in R.
    """

    __slots__ = ("Diag", "Labels", "Size", "Upper", "call", "data", "method", "p")

    def __init__(
        self,
        data,
        Size,
        Labels=None,
        Diag=False,
        Upper=False,
        method=None,
        p=None,
        call=None,
    ):
        self.data = np.ascontiguousarray(data, dtype=float)
        self.Size = int(Size)
        self.Labels = list(Labels) if Labels is not None else None
        self.Diag = bool(Diag)
        self.Upper = bool(Upper)
        self.method = method
        self.p = p
        self.call = call

    def __array__(self, dtype=None, copy=None):
        if copy:
            return self.data.astype(dtype) if dtype is not None else self.data.copy()
        return self.data.astype(dtype) if dtype is not None else self.data

    def __len__(self):
        return int(self.data.size)

    def __iter__(self):
        return iter(self.data)

    def __getitem__(self, key):
        return self.data[key]

    def __repr__(self):
        return print_dist(self, _return=True)


def dist(x, method="euclidean", diag=False, upper=False, p=2):
    """R ``stats::dist(x, method, diag, upper, p)`` — pairwise distances.

    Returns a :class:`Dist` (packed lower triangle). ``method`` is partial-matched
    against ``euclidean``/``maximum``/``manhattan``/``canberra``/``binary``/
    ``minkowski`` (with R's ``euclidian`` misspelling alias). NA-aware: columns
    where either value is NA are skipped and the result up-scaled, per R.
    """
    if _pmatch(method, ("euclidian",)) is not None:
        method = "euclidean"
    mi = _pmatch(method, _METHODS)
    if mi is None:
        raise ValueError("invalid distance method")

    arr, labels = _as_matrix(x)
    n = arr.shape[0]
    if mi == 5 and (not np.isfinite(p) or p <= 0):
        raise ValueError("distance(): invalid p")

    if _rs_cdist is not None:  # Rust accelerator (step 10); pure-Python is the spec
        data = _rs_cdist(np.ascontiguousarray(arr, dtype=float), mi, float(p))
    else:
        data = _cdist(arr, mi, float(p))

    return Dist(
        data,
        Size=n,
        Labels=labels,
        Diag=diag,
        Upper=upper,
        method=_METHODS[mi],
        p=(float(p) if mi == 5 else None),
    )


_MISSING = object()


def as_dist(m, diag=_MISSING, upper=_MISSING):
    """R ``stats::as.dist(m, diag, upper)`` — coerce a square matrix to a
    :class:`Dist` (its strict lower triangle, column-major). If ``m`` is already
    a :class:`Dist` it is returned (with ``Diag``/``Upper`` updated when given).
    """
    dg = False if diag is _MISSING else bool(diag)
    up = False if upper is _MISSING else bool(upper)

    if isinstance(m, Dist):
        out = Dist(m.data.copy(), m.Size, m.Labels, m.Diag, m.Upper, m.method, m.p)
        if diag is not _MISSING:
            out.Diag = dg
        if upper is not _MISSING:
            out.Upper = up
        return out

    if not isinstance(m, np.ndarray) and hasattr(m, "to_numpy"):
        m = m.to_numpy()
    mat = np.asarray(m, dtype=float)
    if mat.ndim != 2:
        mat = np.atleast_2d(mat)
    p = mat.shape[0]
    if mat.shape[1] != p:
        warnings.warn("non-square matrix", stacklevel=2)
    rows, cols = _lower_tri_ij(p)
    data = mat[rows, cols] if p > 1 else np.empty(0, dtype=float)
    return Dist(data, Size=p, Labels=None, Diag=dg, Upper=up)


def as_matrix_dist(x):
    """R ``as.matrix(<dist>)`` — expand a :class:`Dist` to a full ``n x n``
    symmetric matrix with a zero diagonal."""
    n = x.Size
    mat = np.zeros((n, n), dtype=float)
    if n > 1:
        rows, cols = _lower_tri_ij(n)
        mat[rows, cols] = x.data
        mat[cols, rows] = x.data
    return mat


def _double_centre(a):
    """``C_DoubleCentre`` (stats ``dblcen.c``) on a copy of the square ``a``:
    each row less its mean, then each column less its mean, every mean a
    double sum from 0 in index order divided by ``n``."""
    a = np.array(a, dtype=float)
    n = a.shape[0]
    zero = np.zeros((n, 1))
    a -= (np.add.accumulate(np.hstack([zero, a]), axis=1)[:, -1] / n)[:, None]
    a -= (np.add.accumulate(np.vstack([zero.T, a]), axis=0)[-1, :] / n)[None, :]
    return a


def cmdscale(d, k=2, eig=False, add=False, x_ret=False, list_=None):
    """R ``stats::cmdscale(d, k, eig, add, x.ret, list.)``: classical
    (metric) multidimensional scaling, as ``cmdscale.R`` computes it. The
    squared distances are double centred (:func:`_double_centre`), the
    eigen decomposition of ``-x/2`` is R's ``eigen(symmetric = TRUE)``
    (:func:`hea._rlinalg.r_eigen`, R's LAPACK ``dsyevr``), and the
    leading ``k`` eigenvectors are scaled by the square roots of their
    eigenvalues. With ``add`` the additive constant is the largest real part
    of the eigenvalues of the ``2n``-square block matrix ``Z``, R's
    ``eigen(Z, symmetric = FALSE, only.values = TRUE)`` (R's LAPACK
    ``dgeev``), the first maximum as R's ``max`` takes it.

    Returns the ``points`` array, or when ``list_`` (by default ``eig or add
    or x_ret``) a dict ``{points, eig, x, ac, GOF}`` like R's list.
    """
    if list_ is None:
        list_ = eig or add or x_ret
    if isinstance(d, Dist):
        if np.any(np.isnan(d.data)):
            raise ValueError("NA values not allowed in 'd'")
    elif np.any(np.isnan(np.asarray(d, dtype=float))):
        raise ValueError("NA values not allowed in 'd'")
    if not list_:
        if eig:
            warnings.warn("eig=TRUE is disregarded when list.=FALSE", stacklevel=2)
        if x_ret:
            warnings.warn("x.ret=TRUE is disregarded when list.=FALSE", stacklevel=2)

    if isinstance(d, Dist):
        n = d.Size
        rows, cols = _lower_tri_ij(n)
        x = np.zeros((n, n))
        x[rows, cols] = d.data**2
        x = x + x.T
        dfull = None
        if add:
            d0 = np.zeros((n, n))
            d0[rows, cols] = d.data
            dfull = d0 + d0.T
    else:
        mat = np.asarray(d, dtype=float)
        dfull = mat if add else None
        x = mat**2
        if x.ndim != 2 or x.shape[0] != x.shape[1]:
            raise ValueError("distances must be result of 'dist' or a square matrix")
        n = x.shape[0]

    n = int(n)
    if n > 46340:
        raise ValueError("invalid value of 'n'")
    k = int(k)
    if k > n - 1 or k < 1:
        raise ValueError("'k' must be in {1, 2, ..  n - 1}")

    x = _double_centre(x)

    add_c = 0.0
    if add:
        z = np.zeros((2 * n, 2 * n))
        z[:n, n:] = -x
        z[n:, :n] = -np.eye(n)
        z[n:, n:] = _double_centre(2.0 * dfull)
        re = np.real(r_eigen(z, only_values=True, symmetric=False))
        add_c = float(re[int(np.argmax(re))])
        x2 = np.zeros((n, n))
        non_diag = ~np.eye(n, dtype=bool)
        x2[non_diag] = (dfull[non_diag] + add_c) ** 2
        x = _double_centre(x2)

    mx = -x / 2.0
    evalues, evectors = r_eigen(mx)
    ev = evalues[:k]
    evec = evectors[:, :k]
    k1 = int(np.sum(ev > 0))
    if k1 < k:
        warnings.warn(f"only {k1} of the first {k} eigenvalues are > 0", stacklevel=2)
        evec = evec[:, ev > 0]
        ev = ev[ev > 0]
    points = evec * np.sqrt(ev)

    if list_:
        return {
            "points": points,
            "eig": evalues if eig else None,
            "x": x if x_ret else None,
            "ac": add_c if add else 0,
            "GOF": r_sum(ev)
            / np.array([r_sum(np.abs(evalues)), r_sum(np.maximum(evalues, 0.0))]),
        }
    return points


def _sweep_cols(x, stats):
    """``sweep(x, 2L, stats)`` (``FUN = "-"``, ``check.margin = TRUE``,
    ``sweep.R``): the margin checks and their warnings, then ``x`` minus
    ``aperm(array(stats, c(ncol(x), nrow(x))))``, ``stats`` recycled down
    the columns (all NA when it is empty, as ``array`` fills)."""
    n, p = x.shape
    st_arr = np.asarray(stats, dtype=float)
    st = st_arr.ravel()
    lst = st.size
    if lst > p:
        warnings.warn(
            "STATS is longer than the extent of 'dim(x)[MARGIN]'", stacklevel=3
        )
    elif st_arr.ndim <= 1:
        # cumDim = c(1, p): upper = min(cumDim[cumDim >= lst]),
        # lower = max(cumDim[cumDim <= lst])
        if lst == 0:
            warnings.warn(
                "no non-missing arguments to max; returning -Inf", stacklevel=3
            )
        else:
            upper = 1 if lst <= 1 else p
            lower = p if lst >= p else 1
            if upper % lst != 0 or lst % lower != 0:
                warnings.warn(
                    "STATS does not recycle exactly across MARGIN", stacklevel=3
                )
    else:
        dimmargin = [d for d in (p,) if d > 1]
        dimstats = [d for d in st_arr.shape if d > 1]
        if dimstats != dimmargin:
            warnings.warn(
                "length(STATS) or dim(STATS) do not match dim(x)[MARGIN]",
                stacklevel=3,
            )
    if lst == 0:
        return np.full((n, p), np.nan)
    if lst == p:
        return x - st[None, :]
    idx = (np.arange(p)[None, :] + p * np.arange(n)[:, None]) % lst
    return x - st[idx]


def mahalanobis(x, center, cov, inverted=False, **kwargs):
    """R ``stats::mahalanobis(x, center, cov, inverted, ...)`` — squared
    Mahalanobis distance of each row of ``x`` from ``center`` under
    covariance ``cov``.

    ``mahalanobis.R`` line for line: a vector ``x`` is one row; ``center``
    is swept from the columns (``sweep(x, 2L, center)``, skipped when
    ``center is False``, R's ``isFALSE(center)``); ``cov`` is inverted by
    ``solve(cov, ...)`` (:func:`hea._rlinalg.r_solve`, R's ``La_solve``;
    ``kwargs`` are its ``tol``) unless ``inverted``; the result is
    ``rowSums(x %*% cov * x)`` (R's ``matprod`` then ``rowSums``,
    :func:`hea._rlinalg.r_rowsums_xvx`). Returns a 1-D ndarray of length
    ``nrow(x)``.
    """
    from .._rlinalg import r_rowsums_xvx, r_solve

    x = np.asarray(x, dtype=float)
    if x.ndim <= 1:
        x = x.reshape(1, -1)  # is.vector(x): matrix(x, ncol=length(x))
    if center is not False:  # R: if(!isFALSE(center)) x <- sweep(x, 2L, center)
        x = _sweep_cols(x, center)
    cov = np.asarray(cov, dtype=float)
    if cov.ndim == 0:
        cov = cov.reshape(1, 1)
    if not inverted:
        cov = r_solve(cov, **kwargs)  # R: cov <- solve(cov, ...)
    return r_rowsums_xvx(x, cov)


def labels_dist(x):
    """R ``labels(<dist>)`` — the ``Labels`` attribute (or ``None``)."""
    return x.Labels


def format_dist(x, digits: int = 7, nsmall: int = 0):
    """R ``format(<dist>)``: ``format(as.vector(x))``, the packed values
    at one width (``formatReal`` over all of them at ``digits``), as a
    string ndarray."""
    from .._rformat import r_format_num

    return np.array(r_format_num(x.data, digits=digits, nsmall=nsmall), dtype=object)


def print_dist(x, diag=None, upper=None, digits: int = 7, right=True, _return=False):
    """R ``print(<dist>)`` (stats' ``print.dist``): ``as.matrix(x)``
    formatted at one width (``format(m, digits)``), the cells above the
    diagonal blanked unless ``upper`` and the diagonal unless ``diag``,
    printed as a character matrix with ``quote = FALSE`` and ``right``,
    without its first row and last column when neither is shown."""
    from .._rformat import r_format_num, r_print_string_matrix

    n = x.Size
    if len(x) == 0:
        s = "dist(0)\n"
    else:
        if diag is None:
            diag = bool(x.Diag)
        if upper is None:
            upper = bool(x.Upper)
        mat = as_matrix_dist(x)
        labels = (
            [str(v) for v in x.Labels]
            if x.Labels is not None
            else [str(i + 1) for i in range(n)]
        )
        flat = r_format_num(mat.ravel(order="F"), digits=digits)
        cf = [[flat[j * n + i] for j in range(n)] for i in range(n)]
        for i in range(n):
            for j in range(n):
                if (not upper and i < j) or (not diag and i == j):
                    cf[i][j] = ""
        if diag or upper:
            rows, cols = range(n), range(n)
        else:
            rows, cols = range(1, n), range(n - 1)
        s = r_print_string_matrix(
            [[cf[i][j] for j in cols] for i in rows],
            row_labels=[labels[i] for i in rows],
            col_labels=[labels[j] for j in cols],
            quote=False,
            right=right,
        )
    if _return:
        return s
    print(s, end="")
    return None

"""Base R's dense linear algebra on doubles, issuing R's own BLAS/LAPACK calls.

``r_matprod`` is ``%*%`` (``matprod`` in R's array.c). With R's default ``matprod`` option, a product whose operands are all finite
is one BLAS call: ``dgemv('N')`` when ``y`` has one column, ``dgemv('T')`` on
``y`` when ``x`` has one row, ``dgemm('N', 'N')`` otherwise. Operands holding
NaN or Inf go to ``simple_matprod``, a plain triple loop. The BLAS calls go
through :mod:`hea._rblas`, to the routines R's build calls (on darwin,
Accelerate's Fortran symbols); numpy's ``@`` and SciPy's BLAS wrappers reach
the same library through other interfaces, which round some products
differently, so a port of R code that multiplies matrices calls this instead.

``r_eigen`` is ``eigen``, ``r_eigen_sym`` its ``La_rs`` and
``r_eigen_values_general`` its ``La_rg`` without vectors, ``r_backsolve`` is
``backsolve`` / ``forwardsolve``, ``r_norm`` is ``norm`` and ``r_solve`` is
``solve``. ``r_qr`` / ``r_qr_qy`` / ``r_qr_coef`` are ``qr`` and its methods
for R's default LINPACK QR (``dqrdc2``, ``dqrsl``), ``r_qr_lapack`` /
``r_qr_qy_lapack`` the same for ``qr(x, LAPACK = TRUE)`` (``dgeqp3``,
``dormqr``), and ``r_qr_R`` is ``qr.R`` for either. ``r_svd`` is ``svd``
(``La.svd``'s ``dgesdd``) and ``mgcv_svd_full`` mgcv's C SVD.

A leaf module, importable from :mod:`hea.formula` without :mod:`hea.R`.
"""

from __future__ import annotations

import ctypes
import functools
import math

import numpy as np

from . import _rlapack
from ._dispatch import rs_fn
from ._rfma import _rfma, _rfma_dot, _rfma_vec

_r_dsyevr_rs = rs_fn("r_dsyevr")
_r_dgeev_nn_rs = rs_fn("r_dgeev_nn")
_r_dgeqp3_rs = rs_fn("r_dgeqp3")
_r_dgeqp3_jpvt_rs = rs_fn("r_dgeqp3_jpvt")
_r_dormqr_rs = rs_fn("r_dormqr_l")
_r_dgesv_rs = rs_fn("r_dgesv")
_r_dgecon_rs = rs_fn("r_dgecon")
_r_dpstrf_rs = rs_fn("r_dpstrf")
_r_dpotrf_rs = rs_fn("r_dpotrf")
_r_dpotri_rs = rs_fn("r_dpotri")
_r_dgesdd_rs = rs_fn("r_dgesdd")
_all_abs_below_rs = rs_fn("all_abs_below")


def r_may_have_nan_or_inf(a: np.ndarray) -> bool:
    """R's ``mayHaveNaNOrInf`` (array.c:643) on ``a``'s column-major data:
    an odd first element not finite, or the sum of any later pair (``x[i] +
    x[i+1]`` from ``i = n & 1``, in steps of two) not finite, so two huge
    finite values whose sum overflows count too. A pair can overflow only
    once an entry reaches 2^1023."""
    a = np.asarray(a, dtype=float)
    if a.size == 0:
        return False
    if _finite_below(a, 2.0**1023):
        return False
    if not _finite_below(a, math.inf):
        return True
    if a.size < 2:
        return False
    v = a.ravel(order="F")
    i0 = v.size & 1
    with np.errstate(over="ignore"):
        s = v[i0::2] + v[i0 + 1 :: 2]
    return not bool(np.isfinite(s).all())


def r_matprod_safe(a: np.ndarray) -> bool:
    """Whether every arrangement of ``a``'s entries - ``a`` itself, a subset
    of its rows, its transpose - passes :func:`r_may_have_nan_or_inf`: all
    finite and none at or above 2^1023, so no pair can overflow."""
    a = np.asarray(a, dtype=float)
    if a.size == 0:
        return True
    return _finite_below(a, 2.0**1023)


def _finite_below(a: np.ndarray, bound: float) -> bool:
    """Whether every entry of the non-empty ``a`` is finite with magnitude
    below ``bound``: its maximum and minimum, which a NaN makes NaN, are.
    The extension tests a large contiguous ``a`` in one threaded pass."""
    if (
        _all_abs_below_rs is not None
        and a.size >= 1 << 15
        and (a.flags.c_contiguous or a.flags.f_contiguous)
    ):
        return bool(_all_abs_below_rs(a, bound))
    mx = float(a.max())
    mn = float(a.min())
    return math.isfinite(mx) and math.isfinite(mn) and mx < bound and -mn < bound


def r_matprod(x: np.ndarray, y: np.ndarray, *, x_finite: bool = False) -> np.ndarray:
    """``x %*% y`` for 2-D double arrays, R's ``matprod``: the BLAS unless
    ``mayHaveNaNOrInf`` flags either operand, then the plain loop.
    ``x_finite`` says the caller already knows that test passes for ``x``,
    sparing the scan of a large ``x`` multiplied repeatedly."""
    from ._rblas import dgemm, dgemv

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    nrx, ncx = x.shape
    nry, ncy = y.shape
    if ncx != nry:
        raise ValueError("non-conformable arguments")
    if nrx == 0 or ncx == 0 or nry == 0 or ncy == 0:
        return np.zeros((nrx, ncy))
    if (not x_finite and r_may_have_nan_or_inf(x)) or r_may_have_nan_or_inf(y):
        # simple_matprod: every z[i, k] accumulates j in order from 0.0,
        # each step one contracted multiply-add; here a step over j at a time
        z = np.zeros((nrx, ncy))
        for j in range(ncx):
            z = _rfma_vec(x[:, j, None], y[None, j, :], z)
        return z
    if ncy == 1:
        return np.asarray(dgemv(1.0, np.asfortranarray(x), y[:, 0])).reshape(nrx, 1)
    if nrx == 1:
        return np.asarray(dgemv(1.0, np.asfortranarray(y), x[0, :], trans=1)).reshape(
            1, ncy
        )
    return np.asarray(dgemm(1.0, np.asfortranarray(x), np.asfortranarray(y)))


def r_matvec(x: np.ndarray, b: np.ndarray, *, x_finite: bool = False) -> np.ndarray:
    """``drop(x %*% b)`` for a matrix ``x`` and a vector ``b``
    (:func:`r_matprod`: a ``dgemv`` on the column-major ``x``)."""
    return r_matprod(x, np.asarray(b, dtype=float).reshape(-1, 1), x_finite=x_finite)[
        :, 0
    ]


def r_rowsums_xvx(
    x: np.ndarray, v: np.ndarray, *, x_finite: bool = False
) -> np.ndarray:
    """``rowSums((x %*% v) * x)``, the diagonal of ``x v x'`` in the
    arithmetic of mgcv's predict methods: R's ``matprod`` then ``rowSums``."""
    from ._rsum import r_rowsums_prod

    x = np.asarray(x, dtype=float)
    return r_rowsums_prod(r_matprod(x, v, x_finite=x_finite), x)


# Blue's scaling constants for doubles (LAPACK la_constants.f90).
_TSML = 2.0**-511
_TBIG = 2.0**486
_SSML = 2.0**537
_SBIG = 2.0**-538


def _dlassq(x: np.ndarray, scale: float, sumsq: float) -> tuple[float, float]:
    """LAPACK 3.12 ``DLASSQ`` (dlassq.f90, Blue's algorithm): ``(scale,
    sumsq)`` updated so ``scale**2 * sumsq`` gains ``sum(x**2)``, with big,
    small and mid-range entries accumulated apart (small ones only until the
    first big one) and the incoming sum merged into the matching
    accumulator. As R's gfortran 14.2 build compiles it, every accumulation,
    each ``scale * (scale * sumsq)`` merge, ``(amed*sbig)*sbig`` and
    ``1 + (ymin/ymax)**2`` are fused multiply-adds."""
    if math.isnan(scale) or math.isnan(sumsq):
        return scale, sumsq
    if sumsq == 0.0:
        scale = 1.0
    if scale == 0.0:
        scale = 1.0
        sumsq = 0.0
    ax = np.abs(np.asarray(x, dtype=float).ravel())
    if ax.size == 0:
        return scale, sumsq
    big = ax > _TBIG
    small = ~big & (ax < _TSML)
    med = ~big & ~small
    first_big = np.flatnonzero(big)
    notbig = first_big.size == 0
    cut = ax.size if notbig else int(first_big[0])
    tb = ax[big] * _SBIG
    abig = _rfma_dot(tb, tb) if tb.size else 0.0
    ts = ax[:cut][small[:cut]] * _SSML
    asml = _rfma_dot(ts, ts) if ts.size else 0.0
    tm = ax[med]
    amed = _rfma_dot(tm, tm) if tm.size else 0.0
    # Put the existing sum of squares into one of the accumulators
    if sumsq > 0.0:
        a = scale * math.sqrt(sumsq)
        if a > _TBIG:
            if scale > 1.0:
                scale = scale * _SBIG
                abig = _rfma(scale, scale * sumsq, abig)
            else:
                abig = _rfma(scale, scale * (_SBIG * (_SBIG * sumsq)), abig)
        elif a < _TSML:
            if notbig:
                if scale < 1.0:
                    scale = scale * _SSML
                    asml = _rfma(scale, scale * sumsq, asml)
                else:
                    asml = _rfma(scale, scale * (_SSML * (_SSML * sumsq)), asml)
        else:
            amed = _rfma(scale, scale * sumsq, amed)
    # Combine abig and amed or amed and asml if more than one accumulator
    # was used.
    if abig > 0.0:
        if amed > 0.0 or math.isnan(amed):
            abig = _rfma(amed * _SBIG, _SBIG, abig)
        return 1.0 / _SBIG, abig
    if asml > 0.0:
        if amed > 0.0 or math.isnan(amed):
            amed = math.sqrt(amed)
            asml = math.sqrt(asml) / _SSML
            ymin, ymax = (amed, asml) if asml > amed else (asml, amed)
            q = ymin / ymax
            return 1.0, (ymax * ymax) * _rfma(q, q, 1.0)
        return 1.0 / _SSML, asml
    return 1.0, amed


def r_crossprod(
    x: np.ndarray, y: np.ndarray | None = None, *, x_finite: bool = False
) -> np.ndarray:
    """R ``crossprod(x)`` / ``crossprod(x, y)`` (array.c): ``t(x) %*% x`` by
    BLAS ``dsyrk('U', 'T')`` with the lower triangle copied from the upper
    (``symcrossprod``), ``t(x) %*% y`` by ``dgemv('T')`` when one side has a
    single column and ``dgemm('T', 'N')`` otherwise. When
    :func:`r_may_have_nan_or_inf` flags an operand, the plain loop ``sum +=
    x[j,i] * y[j,k]``, fused on arm64. ``x_finite`` says the caller already
    knows that test passes for ``x`` (:func:`r_matprod_safe`)."""
    from ._rblas import dgemm, dgemv, dsyrk

    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    yy = x if y is None else np.asarray(y, dtype=float)
    if yy.ndim == 1:
        yy = yy.reshape(-1, 1)
    nrx, ncx = x.shape
    nry, ncy = yy.shape
    if nrx != nry:
        raise ValueError("non-conformable arguments")
    if nrx == 0 or ncx == 0 or ncy == 0:
        return np.zeros((ncx, ncy))
    if (not x_finite and r_may_have_nan_or_inf(x)) or (
        y is not None and r_may_have_nan_or_inf(yy)
    ):
        z = np.empty((ncx, ncy))
        for i in range(ncx):
            for k in range(ncy):
                acc = 0.0
                for j in range(nrx):
                    acc = _rfma(float(x[j, i]), float(yy[j, k]), acc)
                z[i, k] = acc
        return z
    xf = np.asfortranarray(x)
    if y is None:
        z = np.array(dsyrk(1.0, xf, trans=1, lower=0), dtype=float)
        lo = np.tril_indices(ncx, -1)
        z[lo] = z.T[lo]
        return z
    if ncy == 1:
        return np.asarray(dgemv(1.0, xf, yy[:, 0], trans=1)).reshape(ncx, 1)
    if ncx == 1:
        return np.asarray(dgemv(1.0, np.asfortranarray(yy), x[:, 0], trans=1)).reshape(
            1, ncy
        )
    return np.asarray(dgemm(1.0, xf, np.asfortranarray(yy), trans_a=1))


def r_tcrossprod(x: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
    """R ``tcrossprod(x)`` (array.c ``symtcrossprod``): ``x %*% t(x)`` by
    BLAS ``dsyrk('U', 'N')`` with the lower triangle copied from the upper.
    When :func:`r_may_have_nan_or_inf` flags the operand, the plain loop
    ``sum += x[i,j] * x[k,j]``, fused on arm64. With ``y``, R's
    ``tcrossprod(x, y)`` (``tcrossprod``): ``x %*% t(y)`` by ``dgemv('N')``
    when either has one row and ``dgemm('N', 'T')`` otherwise, or the plain
    loop when either operand is flagged."""
    from ._rblas import dsyrk

    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    if y is not None:
        return _r_tcrossprod_xy(x, y)
    nr, nc = x.shape
    if nr == 0 or nc == 0:
        return np.zeros((nr, nr))
    if r_may_have_nan_or_inf(x):
        z = np.empty((nr, nr))
        for i in range(nr):
            for k in range(nr):
                acc = 0.0
                for j in range(nc):
                    acc = _rfma(float(x[i, j]), float(x[k, j]), acc)
                z[i, k] = acc
        return z
    z = np.array(dsyrk(1.0, np.asfortranarray(x), trans=0, lower=0), dtype=float)
    lo = np.tril_indices(nr, -1)
    z[lo] = z.T[lo]
    return z


def _r_tcrossprod_xy(x: np.ndarray, y) -> np.ndarray:
    """array.c's ``tcrossprod`` for the 2-D ``x`` and ``y``."""
    from ._rblas import dgemm, dgemv

    y = np.asarray(y, dtype=float)
    if y.ndim == 1:
        y = y.reshape(-1, 1)
    nrx, ncx = x.shape
    nry, ncy = y.shape
    if ncx != ncy:
        raise ValueError("non-conformable arguments")
    if nrx == 0 or ncx == 0 or nry == 0:
        return np.zeros((nrx, nry))
    if r_may_have_nan_or_inf(x) or r_may_have_nan_or_inf(y):
        z = np.empty((nrx, nry))
        for i in range(nrx):
            for k in range(nry):
                acc = 0.0
                for j in range(ncx):
                    acc = _rfma(float(x[i, j]), float(y[k, j]), acc)
                z[i, k] = acc
        return z
    if nry == 1:
        return np.asarray(dgemv(1.0, np.asfortranarray(x), y[0, :])).reshape(nrx, 1)
    if nrx == 1:
        return np.asarray(dgemv(1.0, np.asfortranarray(y), x[0, :])).reshape(1, nry)
    return np.asarray(dgemm(1.0, np.asfortranarray(x), np.asfortranarray(y), trans_b=1))


def r_norm(x: np.ndarray, type: str = "O") -> float:
    """R ``norm(x, type)``: LAPACK ``dlange``. For ``"O"`` (``"1"``), ``"I"``
    and ``"M"`` its sums run in its loop order (each column top to bottom
    for the one norm, each row across the columns in turn for the infinity
    norm), so a cumulative sum reproduces them, and a NaN sum is returned as
    the norm, as its ``DISNAN`` test does. ``"F"`` (``"E"``) is ``DLASSQ``
    over the columns in turn, ``scale * sqrt(sumsq)``."""
    a = np.abs(np.asarray(x, dtype=float))
    if a.ndim != 2:
        a = a.reshape(-1, 1)
    if a.size == 0:
        return 0.0
    t = type.upper()
    if t in ("F", "E"):
        scale, sumsq = 0.0, 1.0
        for j in range(a.shape[1]):
            scale, sumsq = _dlassq(a[:, j], scale, sumsq)
        return scale * math.sqrt(sumsq)
    if t in ("O", "1"):
        sums = np.cumsum(a, axis=0)[-1]
    elif t == "I":
        sums = np.cumsum(a, axis=1)[:, -1]
    elif t == "M":
        sums = a.ravel(order="F")
    else:
        raise ValueError(f"norm type {type!r} is not ported")
    # dlange's ``IF (VALUE.LT.TEMP .OR. DISNAN(TEMP)) VALUE = TEMP`` from 0:
    # NaN once any sum is NaN, else the largest
    if np.isnan(sums).any():
        return float("nan")
    return max(0.0, float(sums.max()))


def _dsyevr_descending(A: np.ndarray, only_values: bool):
    """LAPACK ``dsyevr`` on the lower triangle with ``abstol = 0`` and its
    queried workspace, eigenvalues in descending order and the vectors
    reordered to match, and ``INFO``. The solve is the port of R's bundled
    LAPACK ``dsyevr``, with the bisection and inverse iteration
    (``DSTEBZ``, ``DSTEIN``) it falls back to when its MRRR stage fails, in
    Rust when the extension is present and otherwise its Python twin; both
    reproduce R's bit for bit. A negative ``INFO`` is ``DSTEIN`` rejecting
    unconverged bisection output, which R's ``XERBLA`` turns into an
    error."""
    A = np.asarray(A, dtype=float)
    w, zt, info = (_r_dsyevr_rs or _rlapack.r_dsyevr)(
        np.ascontiguousarray(A), bool(only_values)
    )
    if info < 0:
        # R's XERBLA reports -(its argument), i.e. DSTEIN's own INFO
        raise np.linalg.LinAlgError(
            f"BLAS/LAPACK routine 'DSTEIN' gave error code {info}"
        )
    w = np.asarray(w)[::-1].copy()
    if only_values:
        return w, None, info
    return w, np.ascontiguousarray(np.asarray(zt).T[:, ::-1]), info


def r_eigen_sym(A: np.ndarray, only_values: bool = False):
    """R ``eigen(A, symmetric=TRUE)``: LAPACK ``dsyevr`` on the lower
    triangle with ``abstol = 0`` (R's ``La_rs``), eigenvalues in descending
    order and the vectors reordered to match. The routine decides each
    eigenvector's sign. A nonzero ``INFO`` (the fallback's bisection or
    inverse iteration not converging) is ``La_rs``'s error."""
    w, V, info = _dsyevr_descending(A, only_values)
    if info != 0:
        raise np.linalg.LinAlgError(f"error code {info} from Lapack routine 'dsyevr'")
    return w if only_values else (w, V)


def r_mgcv_symeig(A: np.ndarray, only_values: bool = False):
    """mgcv's ``mgcv_symeig`` (mat.c) with ``use_dsyevd = 0`` and
    ``descending = 1``: the ``dsyevr`` call :func:`r_eigen_sym` makes, but
    mgcv never reads ``INFO``, so what the routine leaves is returned even
    when the fallback's inverse iteration reports vectors that did not
    converge."""
    w, V, _info = _dsyevr_descending(A, only_values)
    return w if only_values else (w, V)


def r_eigen_values_general(A: np.ndarray) -> np.ndarray:
    """R's ``La_rg`` with ``only.values = TRUE``, ordered as ``eigen()``
    orders it: LAPACK ``dgeev('N', 'N')`` with the workspace its query
    returns, the port of R's bundled LAPACK in Rust when the extension is
    present and otherwise its Python twin, both bit for bit R's. The values
    are complex when some ``|Im|`` exceeds ``10 eps |Re|`` (``La_rg``'s
    test), else real, and sorted by decreasing modulus with ties in
    LAPACK's order (``sort.list(Mod(values), decreasing = TRUE)``, a stable
    sort). A positive ``INFO`` (the QR algorithm not converging) is
    ``La_rg``'s error; a negative one is ``DGEBAL`` meeting a NaN norm,
    which R's ``XERBLA`` reports."""
    A = np.asarray(A, dtype=float)
    wr, wi, info = (_r_dgeev_nn_rs or _rlapack.r_dgeev_nn)(np.ascontiguousarray(A.T))
    if info < 0:
        raise np.linalg.LinAlgError(
            f"BLAS/LAPACK routine 'DGEBAL' gave error code {info}"
        )
    if info > 0:
        raise np.linalg.LinAlgError(f"error code {info} from Lapack routine 'dgeev'")
    wr = np.asarray(wr, dtype=float)
    wi = np.asarray(wi, dtype=float)
    if np.any(np.abs(wi) > 10 * np.finfo(float).eps * np.abs(wr)):
        values = np.empty(wr.size, dtype=complex)
        values.real = wr
        values.imag = wi
        mod = np.hypot(wr, wi)
    else:
        values = wr
        mod = np.abs(wr)
    return values[np.argsort(-mod, kind="stable")]


def r_eigen(x, only_values: bool = False, *, symmetric: bool = True):
    """R ``eigen(x, symmetric, only.values)`` (``eigen.R``):
    ``as.matrix(x)``, the errors R raises for a non-square, 0 x 0 or
    non-finite matrix, then ``La_rs`` (:func:`r_eigen_sym`) or, with
    ``symmetric = False``, ``La_rg`` (:func:`r_eigen_values_general`, whose
    eigenvectors are not ported, so ``only_values`` must be set)."""
    x = np.asarray(x, dtype=float)
    if x.ndim < 2:
        x = x.reshape(-1, 1)
    n = x.shape[0]
    if n != x.shape[1]:
        raise ValueError("non-square matrix in 'eigen'")
    if not n:
        raise ValueError("0 x 0 matrix")
    if not np.all(np.isfinite(x)):
        raise ValueError("infinite or missing values in 'x'")
    if symmetric:
        return r_eigen_sym(x, only_values)
    if not only_values:
        raise NotImplementedError(
            "eigen(symmetric = FALSE) eigenvectors are not ported"
        )
    return r_eigen_values_general(x)


def r_backsolve(
    r: np.ndarray, x: np.ndarray, upper: bool = True, transpose: bool = False
) -> np.ndarray:
    """R ``backsolve(r, x, upper.tri = upper, transpose = transpose)`` with
    ``k = ncol(r)`` (``do_backsolve``): the first k rows of x copied, then one
    BLAS ``dtrsm('L', uplo, trans, 'N')``. ``forwardsolve(l, x)`` is
    ``upper=False``."""
    from ._rblas import dtrsm

    r = np.asarray(r, dtype=float)
    x = np.asarray(x, dtype=float)
    vec = x.ndim == 1
    b = x.reshape(-1, 1) if vec else x
    k = r.shape[1]
    if np.any(np.diag(r)[:k] == 0.0):
        first = int(np.flatnonzero(np.diag(r)[:k] == 0.0)[0]) + 1
        raise np.linalg.LinAlgError(
            f"singular matrix in 'backsolve'. First zero in diagonal [{first}]"
        )
    ans = np.asfortranarray(b[:k, :].copy())
    if ans.size:
        ans = dtrsm(
            1.0,
            np.asfortranarray(r),
            ans,
            side=0,
            lower=0 if upper else 1,
            trans_a=1 if transpose else 0,
            diag=0,
        )
    ans = np.asarray(ans)
    return ans[:, 0] if vec else ans


def r_solve(a, b=None, tol: float = float(np.finfo(float).eps)) -> np.ndarray:
    """R ``solve(a, b)`` (``solve.default`` then ``La_solve``): LAPACK
    ``dgesv`` on copies of ``a`` and ``b`` (``b`` defaulting to the
    identity, which gives the inverse), then, when every factor is finite
    and ``tol > 0``, the reciprocal condition number of ``a`` from
    ``dgecon`` on the LU factors with ``anorm = norm(a, "1")``, an error
    below ``tol``. A vector ``b`` gives a vector. Both are R's bundled
    LAPACK: ``dgesv`` (the Rust port, or :func:`_dgesv_twin`) and
    ``dgecon`` (the Rust port, or :func:`hea._rlapack.r_dgecon`)."""
    A = np.asarray(a, dtype=float)
    if A.ndim != 2:
        raise ValueError("'a' must be a numeric matrix")
    n = A.shape[0]
    if n == 0:
        raise ValueError("'a' is 0-diml")
    if A.shape[1] != n:
        raise ValueError(f"'a' ({n} x {A.shape[1]}) must be square")
    vec = False
    if b is None:
        B = np.eye(n)
    else:
        B = np.asarray(b, dtype=float)
        vec = B.ndim == 1
        if vec:
            B = B.reshape(-1, 1)
        if B.shape[0] != n:
            raise ValueError(
                f"'b' ({B.shape[0]} x {B.shape[1]}) must be compatible with 'a' ({n} x {n})"
            )
    xt, lut, _ipiv, info = (_r_dgesv_rs or _dgesv_twin)(
        np.ascontiguousarray(A.T), np.ascontiguousarray(B.T)
    )
    X = np.asarray(xt)[:, :n].T
    LU = np.asarray(lut)[:, :n].T
    if info < 0:
        raise ValueError(f"argument {-info} of Lapack routine dgesv had invalid value")
    if info > 0:
        raise np.linalg.LinAlgError(
            f"Lapack routine dgesv: system is exactly singular: U[{info},{info}] = 0"
        )
    if tol > 0 and np.all(np.isfinite(LU)):
        rcond, _info = (_r_dgecon_rs or _rlapack.r_dgecon)(
            np.ascontiguousarray(np.asarray(lut)[:, :n]), r_norm(A, "O")
        )
        if rcond < tol:
            raise np.linalg.LinAlgError(
                f"system is computationally singular: reciprocal condition number = {rcond:g}"
            )
    X = np.ascontiguousarray(X)
    return X[:, 0] if vec else X


def r_determinant(x, logarithm: bool = True) -> tuple[float, int]:
    """R ``determinant.matrix(x, logarithm)`` (det.R into Lapack.c's
    ``det_ge_real``) as ``(modulus, sign)``. A non-square ``x`` is R's
    error; a 0 x 0 one has modulus 0 (1 without the logarithm) and sign 1.
    Otherwise LAPACK ``dgetrf`` (the factors of :func:`r_solve`'s
    ``dgesv``): a zero pivot (``INFO > 0``) gives modulus ``-Inf`` (0);
    else the sign flips at each row interchange and at each negative
    ``U[i, i]``, and the modulus is ``log|U[i, i]|`` summed in order or,
    without the logarithm, the product of the ``U[i, i]`` with its sign
    moved to ``sign``."""
    A = np.asarray(x, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("'x' must be a square matrix")
    n = A.shape[0]
    if n < 1:
        return (0.0 if logarithm else 1.0), 1
    _xt, lut, ipiv, info = (_r_dgesv_rs or _dgesv_twin)(
        np.ascontiguousarray(A.T), np.zeros((0, n))
    )
    if info < 0:
        raise np.linalg.LinAlgError(f"error code {info} from Lapack routine 'dgetrf'")
    if info > 0:
        return (-math.inf if logarithm else 0.0), 1
    d = np.diagonal(np.asarray(lut)[:, :n]).tolist()
    sign = 1
    for i, piv in enumerate(np.asarray(ipiv).tolist()):
        if piv != i + 1:
            sign = -sign
    if logarithm:
        modulus = 0.0
        for dii in d:
            a = -dii if dii < 0 else dii
            modulus += math.log(a) if a > 0 else (a if math.isnan(a) else -math.inf)
            if dii < 0:
                sign = -sign
        return modulus, sign
    modulus = 1.0
    for dii in d:
        modulus *= dii
    if modulus < 0:
        modulus = -modulus
        sign = -sign
    return modulus, sign


def r_det(x) -> float:
    """R ``det(x)``: ``sign * exp(modulus)`` of
    :func:`r_determinant` with the logarithm, so a 1 x 1 ``x`` comes back
    through ``exp(log|x|)``."""
    modulus, sign = r_determinant(x, True)
    try:
        e = math.exp(modulus)
    except OverflowError:
        e = math.inf
    return sign * e


def r_matrix_solve(a, b, tol: float = float(np.finfo(float).eps)) -> np.ndarray:
    """Matrix's ``solve(<dgeMatrix>, b)`` for a square ``a`` and a matrix
    ``b``: ``.solve.checkCond``, an error when ``rcond(a)`` — ``dgecon('O')``
    on ``lu(a)`` with ``anorm = norm(a, "O")`` — is below ``tol``, then
    ``dgetrs`` against ``lu(a)``. Unlike ``solve.default`` the condition is
    tested whatever the factors hold, and a singular ``a`` (``rcond`` 0)
    stops there."""
    A = np.asarray(a, dtype=float)
    B = np.asarray(b, dtype=float)
    n = A.shape[0]
    if A.shape[1] != n:
        raise ValueError("'a' is not square")
    if B.shape[0] != n:
        raise ValueError("dimensions of 'a' and 'b' are inconsistent")
    if n == 0:
        return np.zeros(B.shape)
    xt, lut, _ipiv, _info = (_r_dgesv_rs or _dgesv_twin)(
        np.ascontiguousarray(A.T), np.ascontiguousarray(B.T)
    )
    if tol > 0:
        rcond, _ = (_r_dgecon_rs or _rlapack.r_dgecon)(
            np.ascontiguousarray(np.asarray(lut)[:, :n]), r_norm(A, "O")
        )
        if math.isnan(rcond):
            raise ValueError("missing value where TRUE/FALSE needed")
        if rcond < tol:
            raise ValueError(f"'a' is computationally singular, rcond(a)={rcond:g}")
    return np.ascontiguousarray(np.asarray(xt)[:, :n].T)


# LAPACK's DLAMCH('S').
_SAFMIN = 2.2250738585072014e-308

# ILAENV(1, 'DGETRF', ...).
_GETRF_NB = 64


@functools.cache
def _lu_blas():
    """``dgemm``, ``dtrsm``, ``dscal`` and ``idamax`` as R's LAPACK calls
    them (:func:`hea._rblas.blas_fn`)."""
    from ._rblas import blas_fn

    P = ctypes.c_void_p
    return (
        blas_fn("dgemm", None, *[P] * 13),
        blas_fn("dtrsm", None, *[P] * 11),
        blas_fn("dscal", None, P, P, P, P),
        blas_fn("idamax", ctypes.c_int, P, P, P),
    )


def _dgesv_twin(at, bt):
    """The Python twin of ``hea._rs.r_dgesv``: R's bundled LAPACK's
    ``DGESV`` on column-major copies of ``a`` and ``b``, whose columns
    ``at`` and ``bt`` hold as rows. ``DGETRF`` factors ``a`` in panels of 64
    columns, each by the recursive ``DGETRF2`` (halving the columns; a
    column's pivot from ``idamax``, then ``dscal`` by its reciprocal, or a
    division per element below the safe minimum), with ``dtrsm`` and
    ``dgemm`` updating the rest; ``DGETRS`` applies the interchanges to
    ``b`` and solves the two triangles with ``dtrsm``. ``DLASWP`` swaps the
    rows ``k1..k2`` with their pivots in order. Returns ``(xt, lut, ipiv,
    info)`` as the kernel does: the solution and the factors, columns as
    rows, the 1-based pivots and ``INFO``."""
    dgemm, dtrsm, dscal, idamax = _lu_blas()
    at = np.asarray(at, dtype=float)
    bt = np.asarray(bt, dtype=float)
    n, nrhs = at.shape[0], bt.shape[0]
    ld = max(n, 1)
    a = np.zeros(ld * n)
    a[:] = at.reshape(-1)
    b = np.zeros(ld * nrhs)
    b[:] = bt.reshape(-1)
    A = a.reshape((ld, n), order="F")
    B = b.reshape((ld, nrhs), order="F")
    ipiv = np.zeros(max(n, 1), dtype=np.int32)

    def i_(v):
        return ctypes.byref(ctypes.c_int(int(v)))

    def d_(v):
        return ctypes.byref(ctypes.c_double(float(v)))

    def c_(s):
        return ctypes.c_char_p(s)

    def at_(M, r, c):
        return ctypes.c_void_p(M.ctypes.data + 8 * (r + c * ld))

    def laswp(M, ncol, r0, c0, k1, k2, p0):
        for i in range(k1, k2 + 1):
            ip = int(ipiv[p0 + i - 1])
            if ip != i:
                rows = [r0 + i - 1, r0 + ip - 1]
                M[rows, c0 : c0 + ncol] = M[rows[::-1], c0 : c0 + ncol]

    def getrf2(m, nn, r0, c0, p0):
        if m == 0 or nn == 0:
            return 0
        info = 0
        if m == 1:
            ipiv[p0] = 1
            if A[r0, c0] == 0.0:
                info = 1
        elif nn == 1:
            i = int(idamax(i_(m), at_(A, r0, c0), i_(1)))
            ipiv[p0] = i
            if A[r0 + i - 1, c0] != 0.0:
                if i != 1:
                    A[[r0, r0 + i - 1], c0] = A[[r0 + i - 1, r0], c0]
                if abs(A[r0, c0]) >= _SAFMIN:
                    dscal(i_(m - 1), d_(1.0 / A[r0, c0]), at_(A, r0 + 1, c0), i_(1))
                else:
                    for k in range(1, m):
                        A[r0 + k, c0] = A[r0 + k, c0] / A[r0, c0]
            else:
                info = 1
        else:
            n1 = min(m, nn) // 2
            n2 = nn - n1
            iinfo = getrf2(m, n1, r0, c0, p0)
            if info == 0 and iinfo > 0:
                info = iinfo
            laswp(A, n2, r0, c0 + n1, 1, n1, p0)
            dtrsm(c_(b"L"), c_(b"L"), c_(b"N"), c_(b"U"), i_(n1), i_(n2), d_(1.0),
                  at_(A, r0, c0), i_(ld), at_(A, r0, c0 + n1), i_(ld))  # fmt: skip
            dgemm(c_(b"N"), c_(b"N"), i_(m - n1), i_(n2), i_(n1), d_(-1.0),
                  at_(A, r0 + n1, c0), i_(ld), at_(A, r0, c0 + n1), i_(ld), d_(1.0),
                  at_(A, r0 + n1, c0 + n1), i_(ld))  # fmt: skip
            iinfo = getrf2(m - n1, n2, r0 + n1, c0 + n1, p0 + n1)
            if info == 0 and iinfo > 0:
                info = iinfo + n1
            for k in range(n1 + 1, min(m, nn) + 1):
                ipiv[p0 + k - 1] += n1
            laswp(A, n1, r0, c0, n1 + 1, min(m, nn), p0)
        return info

    def getrf(m, nn):
        if m == 0 or nn == 0:
            return 0
        if _GETRF_NB <= 1 or _GETRF_NB >= min(m, nn):
            return getrf2(m, nn, 0, 0, 0)
        info = 0
        j = 1
        while j <= min(m, nn):
            jb = min(min(m, nn) - j + 1, _GETRF_NB)
            iinfo = getrf2(m - j + 1, jb, j - 1, j - 1, j - 1)
            if info == 0 and iinfo > 0:
                info = iinfo + j - 1
            for i in range(j, min(m, j + jb - 1) + 1):
                ipiv[i - 1] += j - 1
            laswp(A, j - 1, 0, 0, j, j + jb - 1, 0)
            if j + jb <= nn:
                laswp(A, nn - j - jb + 1, 0, j + jb - 1, j, j + jb - 1, 0)
                dtrsm(c_(b"L"), c_(b"L"), c_(b"N"), c_(b"U"), i_(jb),
                      i_(nn - j - jb + 1), d_(1.0), at_(A, j - 1, j - 1), i_(ld),
                      at_(A, j - 1, j + jb - 1), i_(ld))  # fmt: skip
                if j + jb <= m:
                    dgemm(c_(b"N"), c_(b"N"), i_(m - j - jb + 1), i_(nn - j - jb + 1),
                          i_(jb), d_(-1.0), at_(A, j + jb - 1, j - 1), i_(ld),
                          at_(A, j - 1, j + jb - 1), i_(ld), d_(1.0),
                          at_(A, j + jb - 1, j + jb - 1), i_(ld))  # fmt: skip
            j += _GETRF_NB
        return info

    info = getrf(n, n)
    if info == 0 and n > 0 and nrhs > 0:
        laswp(B, nrhs, 0, 0, 1, n, 0)
        dtrsm(c_(b"L"), c_(b"L"), c_(b"N"), c_(b"U"), i_(n), i_(nrhs), d_(1.0),
              at_(A, 0, 0), i_(ld), at_(B, 0, 0), i_(ld))  # fmt: skip
        dtrsm(c_(b"L"), c_(b"U"), c_(b"N"), c_(b"N"), i_(n), i_(nrhs), d_(1.0),
              at_(A, 0, 0), i_(ld), at_(B, 0, 0), i_(ld))  # fmt: skip
    return b.reshape(nrhs, ld), a.reshape(n, ld), ipiv[:n].copy(), int(info)


def r_qr(x: np.ndarray, tol: float = 1e-7) -> dict:
    """R ``qr(x, tol)`` with the default LINPACK method: ``dqrdc2`` on a
    copy of ``x``. Returns R's list ``qr``, ``rank``, ``qraux``, ``pivot``
    (1-based)."""
    from .R.linalg import dqrdc2

    qr, qraux, jpvt, rank = dqrdc2(np.asarray(x, dtype=float), tol)
    return {
        "qr": qr,
        "rank": int(rank),
        "qraux": np.asarray(qraux),
        "pivot": np.asarray(jpvt),
    }


def r_qr_qy(q: dict, y, transpose: bool = False) -> np.ndarray:
    """R ``qr.qy(q, y)`` (``transpose=False``, ``dqrqy``) or ``qr.qty(q, y)``
    (``transpose=True``, ``dqrqty``) for a LINPACK QR: ``dqrsl`` on each
    column of ``y`` with ``k = q$rank`` reflectors, written into a copy of
    ``y`` laid out as the one ``.Fortran`` passes. The result has the shape
    of ``y``."""
    from .R.linalg import dqrsl, r_vector_like

    qr = np.asarray(q["qr"], dtype=float)
    n = qr.shape[0]
    Y = np.asarray(y, dtype=float)
    vec = Y.ndim == 1
    Y2 = Y.reshape(-1, 1) if vec else Y
    if Y2.shape[0] != n:
        raise ValueError("'qr' and 'y' must have the same number of rows")
    k = int(q["rank"])
    out = r_vector_like(Y2.shape)
    out[...] = Y2
    for j in range(Y2.shape[1]):
        if transpose:
            dqrsl(qr, n, k, q["qraux"], Y2[:, j], 1000, qty=out[:, j])
        else:
            dqrsl(qr, n, k, q["qraux"], Y2[:, j], 10000, qy=out[:, j])
    out = np.ascontiguousarray(out)
    return out[:, 0] if vec else out


def r_qr_fitted(q: dict, y) -> np.ndarray:
    """R ``qr.fitted(q, y)`` for a LINPACK QR: ``dqrxb``, i.e. ``dqrsl`` job 1
    on each column of ``y`` with ``k = q$rank`` - ``Q'y``, its entries past
    ``k`` zeroed, and ``Q`` applied back. The result has the shape of
    ``y``."""
    from .R.linalg import dqrsl, r_vector_like

    qr = np.asarray(q["qr"], dtype=float)
    n = qr.shape[0]
    Y = np.asarray(y, dtype=float)
    vec = Y.ndim == 1
    Y2 = Y.reshape(-1, 1) if vec else Y
    if Y2.shape[0] != n:
        raise ValueError("'qr' and 'y' must have the same number of rows")
    k = int(q["rank"])
    out = r_vector_like(Y2.shape)
    out[...] = Y2
    for j in range(Y2.shape[1]):
        dqrsl(qr, n, k, q["qraux"], Y2[:, j], 1, xb=out[:, j])
    out = np.ascontiguousarray(out)
    return out[:, 0] if vec else out


def r_qr_coef(q: dict, y) -> np.ndarray:
    """R ``qr.coef(q, y)`` for a LINPACK QR: ``dqrcf`` (``dqrsl`` job 100
    on each column of ``y`` with ``k = q$rank`` reflectors); for
    ``k < ncol(q$qr)`` the ``k`` coefficients go to the pivot positions
    ``q$pivot[1:k]`` and the rest are NaN (R's NA). A vector ``y`` gives a
    vector."""
    from .R.linalg import dqrsl, r_vector_like

    qr = np.asarray(q["qr"], dtype=float)
    n, p = qr.shape
    k = int(q["rank"])
    Y = np.asarray(y, dtype=float)
    vec = Y.ndim == 1
    Y2 = Y.reshape(-1, 1) if vec else Y
    ny = Y2.shape[1]
    if p == 0:
        return np.zeros(0) if vec else np.zeros((0, ny))
    if k == 0:
        out = np.full((p, ny), np.nan)
        return out[:, 0] if vec else out
    if Y2.shape[0] != n:
        raise ValueError("'qr' and 'y' must have the same number of rows")
    ybuf = r_vector_like(Y2.shape)
    ybuf[...] = Y2
    b = r_vector_like((k, ny))
    for j in range(ny):
        col = ybuf[:, j]
        *_, info = dqrsl(qr, n, k, q["qraux"], col, 100, qty=col, b=b[:, j])
        if info:
            raise np.linalg.LinAlgError("exact singularity in 'qr.coef'")
    b = np.ascontiguousarray(b)
    if k < p:
        coef = np.full((p, ny), np.nan)
        coef[np.asarray(q["pivot"])[:k] - 1] = b
    else:
        coef = b
    return coef[:, 0] if vec else coef


def r_qr_lapack(x: np.ndarray) -> dict:
    """R ``qr(x, LAPACK = TRUE)`` (``La_qr``): LAPACK ``dgeqp3`` on a copy of
    ``x`` with every column free. Returns R's list: ``qr`` (``R`` on and
    above the diagonal, the Householder vectors below), ``rank``
    (``min(dim(x))``, as R reports it for a LAPACK QR), ``qraux`` (the
    reflector scalars) and ``pivot`` (1-based). The Rust port of R's
    bundled LAPACK, or its twin :func:`hea._rlapack.r_dgeqp3`."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 2:
        raise ValueError("'a' must be a numeric matrix")
    m, n = x.shape
    qrt, tau, jpvt = (_r_dgeqp3_rs or _rlapack.r_dgeqp3)(np.ascontiguousarray(x.T))
    return {
        "qr": np.asarray(qrt)[:, :m].T,
        "rank": min(m, n),
        "qraux": np.asarray(tau),
        "pivot": np.asarray(jpvt, dtype=np.int64),
    }


def r_dgeqp3(a: np.ndarray, jpvt=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """LAPACK ``dgeqp3`` on the ``m``-by-``n`` ``a`` as defined, with the
    workspace its query returns: a column whose ``jpvt`` entry is non-zero
    on entry is fixed - moved to the front in its order and factored
    unpivoted (``dgeqrf``, the other columns updated by ``dormqr('L',
    'T')``) - and the rest are pivoted by norm. Returns ``(qr, tau, jpvt)``:
    the factored ``m``-by-``n`` matrix, the ``min(m, n)`` reflector scalars
    and the 1-based column permutation. R's LAPACK through the extension,
    or its twin :func:`hea._rlapack.r_dgeqp3_jpvt`."""
    a = np.asarray(a, dtype=float)
    m, n = a.shape
    jp = (
        np.zeros(n, dtype=np.int32)
        if jpvt is None
        else np.asarray(jpvt).astype(np.int32)
    )
    qrt, tau, jpo = (_r_dgeqp3_jpvt_rs or _rlapack.r_dgeqp3_jpvt)(
        np.ascontiguousarray(a.T), np.ascontiguousarray(jp)
    )
    qr = np.asarray(qrt)[:, :m].T.copy(order="F")
    return qr, np.asarray(tau), np.asarray(jpo, dtype=np.int64)


def r_dormqr_left(a: np.ndarray, tau, b: np.ndarray, trans: bool) -> np.ndarray:
    """LAPACK ``dormqr('L', 'T' or 'N', ...)`` with the workspace its query
    returns: ``Q' B`` (``trans``) or ``Q B`` for the ``m``-by-``c`` ``b`` and
    the ``Q`` of the ``len(tau)`` reflectors in the columns of the
    ``m``-row ``a``. R's LAPACK through the extension, or its twin
    :func:`hea._rlapack.r_dormqr_l`."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    tau = np.asarray(tau, dtype=float)
    k = tau.size
    ct = (_r_dormqr_rs or _rlapack.r_dormqr_l)(
        np.ascontiguousarray(a[:, :k].T),
        np.ascontiguousarray(tau),
        np.ascontiguousarray(b.T),
        bool(trans),
    )
    return np.asarray(ct).T.copy(order="F")


def r_qr_qy_lapack(q: dict, y, transpose: bool = False) -> np.ndarray:
    """R ``qr.qy(q, y)`` (``transpose=False``) or ``qr.qty(q, y)``
    (``transpose=True``) for a LAPACK QR (``qr_qy_real``): LAPACK
    ``dormqr('L', 'N' or 'T')`` with the reflectors of ``q`` and the
    workspace its query returns (the Rust port or its twin). ``y`` is taken ``as.matrix``; the result
    is a matrix with ``nrow(q$qr)`` rows."""
    qr = np.asarray(q["qr"], dtype=float)
    tau = np.ascontiguousarray(q["qraux"], dtype=float)
    Y = np.asarray(y, dtype=float)
    if Y.ndim == 1:
        Y = Y.reshape(-1, 1)
    m = qr.shape[0]
    if Y.shape[0] != m:
        raise ValueError(f"right-hand side should have {m} not {Y.shape[0]} rows")
    ct = (_r_dormqr_rs or _rlapack.r_dormqr_l)(
        np.ascontiguousarray(qr.T), tau, np.ascontiguousarray(Y.T), bool(transpose)
    )
    return np.ascontiguousarray(np.asarray(ct)[:, :m].T)


def r_qr_R(q: dict) -> np.ndarray:
    """R ``qr.R(q)``: the first ``min(dim(q$qr))`` rows of ``q$qr`` with the
    entries below the diagonal set to zero."""
    qr = np.asarray(q["qr"], dtype=float)
    return np.triu(qr[: min(qr.shape), :])


def _dgesdd(x: np.ndarray, jobz: str, calloc_work: bool):
    """LAPACK ``dgesdd`` on a copy of ``x`` with the workspace its query
    returns: the port of R's bundled LAPACK, in Rust when the extension is
    present and otherwise its Python twin, both bit for bit R's. Returns
    ``(d, u, vt, x_out, info)`` (``u``/``vt`` as ``jobz`` forms them)."""
    d, ut, vtt, xt, info = (_r_dgesdd_rs or _rlapack.r_dgesdd)(
        np.ascontiguousarray(x.T), jobz, bool(calloc_work)
    )
    return (
        np.asarray(d),
        np.ascontiguousarray(np.asarray(ut).T),
        np.ascontiguousarray(np.asarray(vtt).T),
        np.ascontiguousarray(np.asarray(xt).T),
        int(info),
    )


def r_svd(x: np.ndarray, nu: int | None = None, nv: int | None = None) -> dict:
    """R ``svd(x, nu, nv)``: ``La.svd``'s LAPACK ``dgesdd`` with ``jobu``
    ``'N'`` when no vectors are asked for, ``'S'`` when at most
    ``min(dim(x))`` of each are, else ``'A'``, then ``u`` truncated to ``nu``
    columns and ``v = t(vt)`` to ``nv``. Returns ``{"d", "u", "v"}``, the
    vectors only when asked for."""
    x = np.asarray(x, dtype=float)
    if x.ndim < 2:
        x = x.reshape(-1, 1)
    if not np.all(np.isfinite(x)):
        raise ValueError("infinite or missing values in 'x'")
    n, p = x.shape
    if n == 0 or p == 0:
        raise ValueError("a dimension is zero")
    k = min(n, p)
    nu = k if nu is None else int(nu)
    nv = k if nv is None else int(nv)
    if nu or nv:
        jobu = "S" if nu <= k and nv <= k else "A"
        nu0, nv0 = (k, k) if jobu == "S" else (n, p)
    else:
        jobu = "N"
        nu0 = nv0 = 0
    d, u, vt, _x, info = _dgesdd(x, jobu, False)
    if info != 0:
        raise np.linalg.LinAlgError(f"error code {info} from Lapack routine 'dgesdd'")
    res = {"d": d}
    if nu:
        res["u"] = u[:, : min(n, nu)] if nu < nu0 else u
    if nv:
        vt = vt[: min(p, nv), :] if nv < nv0 else vt
        res["v"] = np.ascontiguousarray(vt.T)
    return res


def mgcv_svd_full(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """mgcv's C ``mgcv_svd_full`` (mat.c): LAPACK ``dgesdd`` with ``JOBZ =
    'O'`` on the ``r``-by-``c`` ``x`` (``r >= c``), its workspace from
    ``calloc``. Returns ``(u, d, vt)``: ``U`` (``r``-by-``c``, written over
    ``x``), the singular values and ``V'`` (``c``-by-``c``)."""
    x = np.asarray(x, dtype=float)
    if x.shape[0] < x.shape[1]:
        raise ValueError("mgcv_svd_full needs nrow(x) >= ncol(x)")
    d, _u, vt, xo, info = _dgesdd(x, "O", True)
    if info != 0:
        raise np.linalg.LinAlgError(f"error code {info} from Lapack routine 'dgesdd'")
    return xo, d, vt


def r_chol2inv(x: np.ndarray, size: int | None = None) -> np.ndarray:
    """R ``chol2inv(x, size)`` (``La_chol2inv``): the inverse of ``R'R`` from
    the upper triangle of the leading ``size x size`` block of ``x``, by
    R's bundled LAPACK ``dpotri('U')`` (the Rust port, or its twin
    :func:`hea._rlapack.r_dpotri`) and mirrored to the lower triangle.
    ``size`` defaults to ``NCOL(x)`` and must lie in ``1..min(dim(x))``; a
    vector stands for the 1 x 1 matrix of its first element."""
    x = np.asarray(x, dtype=float)
    n = (x.shape[1] if x.ndim == 2 else 1) if size is None else int(size)
    if n < 1:
        raise ValueError("'size' argument must be a positive integer")
    if x.ndim != 2:
        if n != 1:
            raise ValueError("'a' must be a numeric matrix")
        x = x.reshape(-1)[:1].reshape(1, 1)
    if n > x.shape[1]:
        raise ValueError(f"'size' cannot exceed ncol(x) = {x.shape[1]}")
    if n > x.shape[0]:
        raise ValueError(f"'size' cannot exceed nrow(x) = {x.shape[0]}")
    a = np.triu(x[:n, :n])
    inv, info = (_r_dpotri_rs or _rlapack.r_dpotri)(np.ascontiguousarray(a.T))
    inv = np.asarray(inv)
    if info > 0:
        raise np.linalg.LinAlgError(
            f"element ({info}, {info}) is zero, so the inverse cannot be computed"
        )
    return np.ascontiguousarray(inv)


# ILAENV(1, 'DPOTRF', ...).
_POTRF_NB = 64


@functools.cache
def _chol_blas():
    """``dsyrk``, ``dgemm`` and ``dtrsm`` as R's LAPACK calls them
    (:func:`hea._rblas.blas_fn`)."""
    from ._rblas import blas_fn

    P = ctypes.c_void_p
    return (
        blas_fn("dsyrk", None, *[P] * 10),
        blas_fn("dgemm", None, *[P] * 13),
        blas_fn("dtrsm", None, *[P] * 11),
    )


def _dpotrf_twin(at):
    """The Python twin of ``hea._rs.r_dpotrf``: R's bundled LAPACK's
    ``DPOTRF('U')`` on a copy of the matrix whose columns ``at`` holds as
    rows, laid out where R puts a vector of its length
    (:func:`hea.R.linalg.r_vector_like`). Panels of 64 columns: ``dsyrk``
    downdates the diagonal block, the recursive ``DPOTRF2`` factors it
    (halving the columns; ``dtrsm`` and ``dsyrk`` between the halves, a
    square root at each 1-by-1 block, failing on one not above zero), and
    ``dgemm`` and ``dtrsm`` form the block row. Returns ``(ut, info)`` as
    the kernel does: the factor's columns as rows and ``INFO``."""
    from .R.linalg import r_vector_like

    dsyrk, dgemm, dtrsm = _chol_blas()
    at = np.asarray(at, dtype=float)
    n = at.shape[0]
    if at.ndim != 2 or at.shape[1] != n:
        raise ValueError("the matrix must be square")
    A = r_vector_like((n, n))
    A[:, :] = at.T
    lda = max(n, 1)

    def i_(v):
        return ctypes.byref(ctypes.c_int(int(v)))

    def d_(v):
        return ctypes.byref(ctypes.c_double(float(v)))

    def c_(s):
        return ctypes.c_char_p(s)

    def at_(r, c):
        return ctypes.c_void_p(A.ctypes.data + 8 * (r + c * lda))

    def potrf2(m, r0):
        if m == 0:
            return 0
        if m == 1:
            v = A[r0, r0]
            if v <= 0.0 or math.isnan(v):
                return 1
            A[r0, r0] = math.sqrt(v)
            return 0
        n1 = m // 2
        n2 = m - n1
        iinfo = potrf2(n1, r0)
        if iinfo != 0:
            return iinfo
        dtrsm(c_(b"L"), c_(b"U"), c_(b"T"), c_(b"N"), i_(n1), i_(n2), d_(1.0),
              at_(r0, r0), i_(lda), at_(r0, r0 + n1), i_(lda))  # fmt: skip
        dsyrk(c_(b"U"), c_(b"T"), i_(n2), i_(n1), d_(-1.0), at_(r0, r0 + n1),
              i_(lda), d_(1.0), at_(r0 + n1, r0 + n1), i_(lda))  # fmt: skip
        iinfo = potrf2(n2, r0 + n1)
        return iinfo + n1 if iinfo != 0 else 0

    def potrf():
        if n == 0:
            return 0
        if _POTRF_NB <= 1 or _POTRF_NB >= n:
            return potrf2(n, 0)
        j = 1
        while j <= n:
            jb = min(_POTRF_NB, n - j + 1)
            dsyrk(c_(b"U"), c_(b"T"), i_(jb), i_(j - 1), d_(-1.0), at_(0, j - 1),
                  i_(lda), d_(1.0), at_(j - 1, j - 1), i_(lda))  # fmt: skip
            info = potrf2(jb, j - 1)
            if info != 0:
                return info + j - 1
            if j + jb <= n:
                dgemm(c_(b"T"), c_(b"N"), i_(jb), i_(n - j - jb + 1), i_(j - 1),
                      d_(-1.0), at_(0, j - 1), i_(lda), at_(0, j + jb - 1), i_(lda),
                      d_(1.0), at_(j - 1, j + jb - 1), i_(lda))  # fmt: skip
                dtrsm(c_(b"L"), c_(b"U"), c_(b"T"), c_(b"N"), i_(jb),
                      i_(n - j - jb + 1), d_(1.0), at_(j - 1, j - 1), i_(lda),
                      at_(j - 1, j + jb - 1), i_(lda))  # fmt: skip
            j += _POTRF_NB
        return 0

    info = potrf()
    return np.ascontiguousarray(A.T), int(info)


def r_dpotrf(a: np.ndarray) -> tuple[np.ndarray, int]:
    """``F77_CALL(dpotrf)("U", ...)`` as R's C code calls it on a copy of the
    square ``a``: R's bundled LAPACK (the Rust port, or its twin). Returns
    ``(u, info)``: the factor in ``u``'s upper triangle, its lower triangle
    zero, and ``INFO`` (``k > 0`` when the leading minor of order ``k`` is not
    positive). DPOTRF reads only the upper triangle of ``a``."""
    a = np.asarray(a, dtype=float)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("the matrix must be square")
    if a.shape[0] == 0:
        return np.zeros((0, 0)), 0
    ut, info = (_r_dpotrf_rs or _dpotrf_twin)(np.ascontiguousarray(np.triu(a).T))
    return np.triu(np.asarray(ut).T), int(info)


def r_chol(
    x: np.ndarray, pivot: bool = False, tol: float = -1.0, *, r_layout: bool = True
):
    """R ``chol(x, pivot, tol)`` (``La_chol``): on a copy of ``x`` with its
    lower triangle zeroed, LAPACK ``dpotrf('U')`` (an error unless positive
    definite) or, for ``pivot``, ``dpstrf('U')`` with ``tol``, after which
    the upper triangle past the rank is zeroed. Returns the upper factor;
    with ``pivot`` also the 1-based pivots and the rank (R warns, and its
    callers here silence it, when the rank is short). ``r_layout=False``
    places the copy as mgcv's C callers' ``calloc`` buffers lie (the
    ``mgcv_chol`` call), leaving the zeroing to the caller."""
    a = np.asarray(x, dtype=float)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("'a' must be a square matrix")
    n = a.shape[0]
    if n == 0:
        raise ValueError("'a' must have dims > 0")
    u = np.triu(a)
    if not pivot:
        ut, info = (_r_dpotrf_rs or _dpotrf_twin)(np.ascontiguousarray(u.T))
        R = np.array(np.asarray(ut).T)
        if info > 0:
            raise ValueError(f"the leading minor of order {info} is not positive")
        return R
    ut, piv, rank, _info = (_r_dpstrf_rs or _rlapack.r_dpstrf)(
        np.ascontiguousarray(u.T), float(tol), bool(r_layout)
    )
    R = np.array(np.asarray(ut).T)
    piv = np.asarray(piv, dtype=np.int64)
    rank = int(rank)
    if r_layout:
        for j in range(rank, n):
            R[rank : j + 1, j] = 0.0
    return R, piv, rank

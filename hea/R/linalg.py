"""R's least-squares QR kernel — a mechanical port of the LINPACK routines R
calls from ``lm.fit`` / ``lm.wfit`` via ``Cdqrls`` (``stats/src/lm.c``):

  * ``dqrdc2`` — R's *modification* of LINPACK ``dqrdc`` (``dqrdc2.f``):
    Householder QR with a limited column-pivoting strategy that defers
    near-dependent columns to the right (so sequential 1-df effects are well
    defined) and reports the rank.
  * ``dqrsl``  — LINPACK ``dqrsl`` (``dqrsl.f``): applies the factored Q
    to compute ``Qᵀy`` (effects), the coefficients ``b`` and residuals ``rsd``.
  * ``dqrls``  — the ``dqrdc2`` + ``dqrsl`` wrapper (``dqrls.f``).
  * ``Cdqrls`` — the ``lm.c`` entry returning R's ``$qr/$coefficients/$residuals/
    $effects/$rank/$pivot/$qraux/$tol/$pivoted``.
  * ``kappa``  — base R's ``kappa.default`` at its defaults: ``dqrdc2`` then
    LINPACK ``dtrco`` on the triangular factor.

This is the **pure-Python spec + oracle** for the Rust port (``hea/_rs`` →
``dqrls``); it mirrors the Fortran line-for-line (pivot order, rank rule, the
1e-6 norm-recompute branch) so Rust ≡ Python ≡ live R is checkable. Ported
against the real sources, not reverse-engineered. ``pivot`` is returned 1-based
(R parity).
"""

from __future__ import annotations

import math

import numpy as np

from .._dispatch import rs_fn
from .._rfma import _rfma, _rfma_vec

__all__ = ["Cdqrls", "dqrdc2", "dqrls", "dqrls_rank", "dqrsl", "kappa", "r_vector_like"]

_rs_dqrls = rs_fn("dqrls")
_rs_dqrls_rank = rs_fn("dqrls_rank")


def r_vector_like(shape, order: str = "F") -> np.ndarray:
    """A zeroed double array of ``shape`` whose data sits where R puts the
    data of a double vector of that total length: 8 bytes past a 16-byte
    boundary for lengths 2 to 16 (R's small-vector pools); for longer vectors
    48 bytes, R's vector header, past the start of a malloc block, which macOS
    malloc puts on a 512-byte boundary once the block exceeds 1008 bytes. The
    vendor BLAS rounds by its operands' addresses (``ddot`` by its second
    operand's mod 16, and on vectors of a thousand elements by their
    addresses mod 256), so a port of R code that hands R vectors to the BLAS
    lays its copies out the same way."""
    shape = (shape,) if np.isscalar(shape) else tuple(shape)
    size = int(np.prod(shape)) if shape else 1
    if 2 <= size <= 16:
        want, mod = 8, 16
    elif size <= 1:
        want, mod = 0, 16
    else:
        want, mod = 48, 512
    buf = np.zeros(size + mod // 8)
    skip = ((want - buf.ctypes.data) % mod) // 8
    return buf[skip : skip + size].reshape(shape, order=order)


def _daxpy_inplace(daxpy, t, x, y) -> None:
    """BLAS ``daxpy`` updating ``y`` where it lies, as the Fortran's call
    does."""
    z = daxpy(x, y, a=t)
    if not np.shares_memory(z, y):
        y[...] = z


def dqrls_rank(x: np.ndarray, tol: float = 1e-7):
    """``(rank, pivot)`` from R's ``dqrdc2`` only — for alias/rank detection,
    where the coefficients/effects/QR aren't needed: ``qr(x, tol,
    LAPACK = FALSE)``'s ``rank`` and ``pivot``. The Rust port when it is
    built (no big-array marshalling), :func:`dqrdc2` otherwise. ``pivot``
    is 1-based."""
    x = np.asarray(x, dtype=float)
    if _rs_dqrls_rank is not None:
        rank, pivot = _rs_dqrls_rank(np.asfortranarray(x, dtype=float), tol)
        return int(rank), np.asarray(pivot)
    _, _, jpvt, k = dqrdc2(x, tol)
    return int(k), np.asarray(jpvt)


def dqrdc2(x: np.ndarray, tol: float = 1e-7):
    """Mechanical port of R's ``dqrdc2.f`` (LINPACK ``dqrdc`` with R's
    limited column pivoting). ``x`` is ``(n, p)`` (a copy is overwritten).
    Returns ``(qr, qraux, jpvt, rank)``: ``qr`` holds R in its upper triangle
    and the Householder vectors below; ``qraux`` the reflector scalars;
    ``jpvt`` the 1-based pivot (column j of the output is column ``jpvt[j]``
    of the input); ``rank`` the number of independent columns.

    The column norms, dot products and updates are the BLAS calls the
    Fortran makes (``dnrm2``, ``ddot``, ``daxpy``), to the symbols R calls
    (:mod:`hea._rblas`); ``dscal`` by ``1/nrmxl`` is the
    elementwise product it computes; the norm downdate ``1 - (|x_lj|/
    qraux_j)**2`` is a single fused ``fmsub`` in R's arm64 build. Columns are
    kept contiguous, as in R's column-major storage."""
    from .._rblas import daxpy, ddot, dnrm2

    x = np.asarray(x, dtype=float)
    qr = r_vector_like(x.shape)
    qr[...] = x
    n, p = qr.shape
    qraux = np.zeros(p)
    work = np.zeros((p, 2))
    jpvt = np.arange(1, p + 1)  # 1-based column indices (R 'pivot')

    if n > 0:
        for j in range(p):
            qraux[j] = dnrm2(qr[:, j])
            work[j, 0] = qraux[j]
            work[j, 1] = qraux[j] if qraux[j] != 0.0 else 1.0

    lup = min(n, p)
    k = p + 1  # Fortran 'k' (1-based rank boundary)
    for l in range(1, lup + 1):
        l0 = l - 1
        while not (l >= k or qraux[l0] >= work[l0, 1] * tol):
            tcol = qr[:, l0].copy()
            qr[:, l0 : p - 1] = qr[:, l0 + 1 : p]
            qr[:, p - 1] = tcol
            isv, tsv = jpvt[l0], qraux[l0]
            tt_sv, ttt_sv = work[l0, 0], work[l0, 1]
            jpvt[l0 : p - 1] = jpvt[l0 + 1 : p]
            qraux[l0 : p - 1] = qraux[l0 + 1 : p]
            work[l0 : p - 1, 0] = work[l0 + 1 : p, 0]
            work[l0 : p - 1, 1] = work[l0 + 1 : p, 1]
            jpvt[p - 1], qraux[p - 1] = isv, tsv
            work[p - 1, 0], work[p - 1, 1] = tt_sv, ttt_sv
            k -= 1
        if l != n:
            nrmxl = dnrm2(qr[l0:n, l0])
            if nrmxl != 0.0:
                if qr[l0, l0] != 0.0:
                    nrmxl = math.copysign(nrmxl, qr[l0, l0])
                qr[l0:n, l0] = qr[l0:n, l0] * (1.0 / nrmxl)
                qr[l0, l0] = 1.0 + qr[l0, l0]
                xl = qr[l0:n, l0]
                for j in range(l, p):  # Fortran j = l+1..p
                    t = -ddot(xl, qr[l0:n, j]) / qr[l0, l0]
                    _daxpy_inplace(daxpy, t, xl, qr[l0:n, j])
                    if qraux[j] != 0.0:
                        q = abs(qr[l0, j]) / qraux[j]
                        tt = _rfma(-q, q, 1.0)  # 1 - q**2, one fmsub in R's arm64 build
                        tt = max(tt, 0.0)
                        if abs(tt) >= 1e-6:
                            qraux[j] = qraux[j] * math.sqrt(tt)
                        else:
                            qraux[j] = dnrm2(qr[l0 + 1 : n, j])
                            work[j, 0] = qraux[j]
                qraux[l0] = qr[l0, l0]
                qr[l0, l0] = -nrmxl
    k = min(k - 1, n)
    return np.ascontiguousarray(qr), qraux, jpvt, k


def _kappa_tri(z, exact: bool = False, norm=None, uplo: str = "U") -> float:
    """R's ``.kappa_tri`` (kappa.R) with ``LINPACK = TRUE``: 0 for an empty
    ``z``. ``exact``: the 2-norm ratio of the largest to the smallest
    singular value (``Inf`` when the largest is 0), or for another
    ``norm`` ``norm(z) * norm(solve(z))``. Otherwise ``1/dtrco(z, job)``
    for the triangle ``uplo`` (``job = 1`` for ``"U"``): ``norm`` the
    1-norm, the infinity norm (``"I"``, on ``t(z)``) or, with R's warnings,
    the 1-norm in place of ``"2"`` or of any other."""
    import warnings

    from .._rlinalg import r_norm, r_solve, r_svd
    from ._linpack import _dtrco

    z = np.asarray(z, dtype=float)
    if 0 in z.shape:
        return 0.0
    if exact:
        if norm is None or norm == "2":
            sv = np.asarray(r_svd(z, 0, 0)["d"], dtype=float)
            with np.errstate(divide="ignore", invalid="ignore"):
                return float(sv[0] / sv[-1]) if sv[0] else math.inf
        return r_norm(z, norm) * r_norm(r_solve(z), norm)
    p = z.shape[0]
    if p != z.shape[1]:
        raise ValueError("triangular matrix should be square")
    if norm is None:
        norm = "1"
    elif norm == "2":
        warnings.warn("using 1-norm approximation for approximate 2-norm", stacklevel=3)
        norm = "1"
    elif str(norm).upper() not in ("1", "O", "I"):
        warnings.warn(f'norm="{norm}" not available here; using norm="1"', stacklevel=3)
        norm = "1"
    if norm == "I":
        z = z.T
    rcond = _dtrco(z, p, 1 if uplo == "U" else 0)
    return math.inf if rcond == 0.0 else 1.0 / rcond


def kappa_qr(q: dict, exact: bool = False, norm=None) -> float:
    """R's ``kappa.qr``: :func:`_kappa_tri` of the leading square block of
    the triangle of ``q$qr`` (R's ``qr`` list), the part below the diagonal
    set to 0."""
    qr = np.asarray(q["qr"], dtype=float)
    n, p = qr.shape
    R = qr[:p, :] if n > p else (qr[:, :n] if n < p else qr)
    return _kappa_tri(np.triu(R), exact=exact, norm=norm)


def kappa(
    z,
    exact: bool = False,
    norm=None,
    method: str = "qr",
    triangular: bool = False,
    uplo: str = "U",
) -> float:
    """R ``kappa.default(z, exact, norm, method, triangular, uplo)``: 0 for
    an empty matrix. ``exact``: the 2-norm condition number from the
    singular values, or ``norm(z) * norm(solve(z))`` for another ``norm``.
    Otherwise, by default, :func:`kappa_qr` of R's LINPACK ``qr``
    (``dqrdc2``, ``tol = 1e-7``) of ``z``, or of ``t(z)`` when ``z`` is
    wide: ``1/dtrco(R, job = 1)``, the reciprocal of LINPACK's 1-norm
    reciprocal-condition estimate, ``Inf`` for an exactly singular factor.
    ``method = "direct"`` on a square ``z``: :func:`_kappa_tri` when
    ``triangular``, else ``1/La_dgecon(z, norm)``, the LAPACK estimate
    in the 1-norm or the infinity norm from the LU factors (``Inf`` when a
    pivot is zero)."""
    from .._rlinalg import r_norm, r_solve, r_svd
    from .._rlinalg import r_qr as _r_qr
    from ._shared import match_arg

    z = np.asarray(z, dtype=float)
    if z.ndim < 2:
        z = z.reshape(-1, 1)
    if 0 in z.shape:
        return 0.0
    if exact:
        if norm is None or norm == "2":
            sv = np.asarray(r_svd(z, 0, 0)["d"], dtype=float)
            with np.errstate(divide="ignore", invalid="ignore"):
                return float(sv[0] / sv[-1]) if sv[0] else math.inf
        return r_norm(z, norm) * r_norm(r_solve(z), norm)
    method = match_arg(method, ["qr", "direct"])
    if method == "qr" or z.shape[0] != z.shape[1]:
        return kappa_qr(_r_qr(z.T if z.shape[0] < z.shape[1] else z, 1e-7), norm=norm)
    if triangular:
        return _kappa_tri(z, norm=norm, uplo=uplo)
    rcond = _la_dgecon(z, "1" if norm is None else norm)
    return math.inf if rcond == 0.0 else 1.0 / rcond


def _la_rcond_type(typstr) -> str:
    """Lapack.c's ``La_rcond_type``: ``"O"`` for ``"1"``/``"O"``, ``"I"``
    for ``"I"`` (either case), else R's error."""
    s = str(typstr)
    if len(s) != 1:
        raise ValueError(
            f"argument type[1]='{s}' must be a character string of string length 1"
        )
    t = s.upper()
    if t == "1":
        return "O"
    if t not in ("O", "I"):
        raise ValueError(f"argument type[1]='{s}' must be one of '1','O', or 'I'")
    return t


def _la_dgecon(z, norm) -> float:
    """Lapack.c's ``La_dgecon`` (R's ``rcond`` of a square matrix):
    ``dlange(norm, A)``, the LU factors of ``duplicate(A)`` by ``dgetrf``
    (``rcond = 0`` when a pivot is exactly zero), then ``dgecon(norm)``."""
    from .. import _rlapack
    from .._rlinalg import _dgesv_twin, _r_dgecon_rs, _r_dgesv_rs, r_norm

    z = np.asarray(z, dtype=float)
    t = _la_rcond_type(norm)
    n = z.shape[1]
    anorm = r_norm(z, t)
    _xt, lut, _ipiv, info = (_r_dgesv_rs or _dgesv_twin)(
        np.ascontiguousarray(z.T), np.zeros((0, n))
    )
    if info < 0:
        raise ValueError(f"error code {info} from Lapack routine 'dgetrf()'")
    if info > 0:
        return 0.0
    rcond, info = (_r_dgecon_rs or _rlapack.r_dgecon)(
        np.ascontiguousarray(np.asarray(lut)[:, :n]), anorm, t, True
    )
    if info:
        raise ValueError(f"error code {info} from Lapack routine 'dgecon()'")
    return rcond


def _job_flags(job: int):
    return (
        job // 10000 != 0,  # cqy
        job % 10000 != 0,  # cqty
        (job % 1000) // 100 != 0,  # cb
        (job % 100) // 10 != 0,  # cr
        job % 10 != 0,  # cxb
    )


def dqrsl(
    qr: np.ndarray,
    n: int,
    k: int,
    qraux: np.ndarray,
    y: np.ndarray,
    job: int,
    *,
    qy: np.ndarray | None = None,
    qty: np.ndarray | None = None,
    b: np.ndarray | None = None,
    rsd: np.ndarray | None = None,
    xb: np.ndarray | None = None,
):
    """Mechanical port of ``dqrsl.f`` — apply the ``dqrdc2`` factorization.
    Returns ``(qy, qty, b, rsd, xb, info)``; only the parts selected by ``job``
    (decimal ``abcde``: a=qy, b/c/d/e⇒qty, c=b, d=rsd, e=xb) are meaningful.
    Each reflector is applied with the Fortran's BLAS ``ddot`` and ``daxpy``
    (R's symbols, :mod:`hea._rblas`), on a copy of ``qr`` laid out as R's. Output
    vectors passed in (views into the caller's R-laid-out argument copies,
    as ``dqrqy``/``dqrqty``/``dqrcf`` pass columns) are written in place;
    the rest are new vectors laid out as R's."""
    from .._rblas import daxpy, ddot

    qr_in = np.asarray(qr, dtype=float)
    qr = r_vector_like(qr_in.shape)
    qr[...] = qr_in
    cqy, cqty, cb, cr, cxb = _job_flags(job)
    info = 0
    y = np.asarray(y, dtype=float).reshape(-1)
    qy = r_vector_like(n) if qy is None else qy
    qty = r_vector_like(n) if qty is None else qty
    b = r_vector_like(k) if b is None else b
    rsd = r_vector_like(n) if rsd is None else rsd
    xb = r_vector_like(n) if xb is None else xb
    ju = min(k, n - 1)

    if ju == 0:  # special action when n == 1
        if cqy:
            qy[0] = y[0]
        if cqty:
            qty[0] = y[0]
        if cxb:
            xb[0] = y[0]
        if cb:
            if qr[0, 0] == 0.0:
                info = 1
            else:
                b[0] = y[0] / qr[0, 0]
        if cr:
            rsd[0] = 0.0
        return qy, qty, b, rsd, xb, info

    if cqy:
        qy[:] = y
    if cqty:
        qty[:] = y
    if cqy:  # compute Q·y (descending j)
        for jj in range(1, ju + 1):
            j0 = (ju - jj + 1) - 1
            if qraux[j0] != 0.0:
                temp = qr[j0, j0]
                qr[j0, j0] = qraux[j0]
                t = -ddot(qr[j0:n, j0], qy[j0:n]) / qr[j0, j0]
                _daxpy_inplace(daxpy, t, qr[j0:n, j0], qy[j0:n])
                qr[j0, j0] = temp
    if cqty:  # compute Qᵀ·y (ascending j)
        for j in range(1, ju + 1):
            j0 = j - 1
            if qraux[j0] != 0.0:
                temp = qr[j0, j0]
                qr[j0, j0] = qraux[j0]
                t = -ddot(qr[j0:n, j0], qty[j0:n]) / qr[j0, j0]
                _daxpy_inplace(daxpy, t, qr[j0:n, j0], qty[j0:n])
                qr[j0, j0] = temp

    if cb:
        b[:k] = qty[:k]
    if cxb:
        xb[:k] = qty[:k]
    if cr and k < n:
        rsd[k:n] = qty[k:n]
    if cxb and k < n:
        xb[k:n] = 0.0
    if cr:
        rsd[:k] = 0.0

    if cb:  # back-substitute for b
        for jj in range(1, k + 1):
            j = k - jj + 1
            j0 = j - 1
            if qr[j0, j0] == 0.0:
                info = j
                break
            b[j0] = b[j0] / qr[j0, j0]
            if j != 1:
                t = -b[j0]
                _daxpy_inplace(daxpy, t, qr[:j0, j0], b[:j0])

    if cr or cxb:  # compute rsd / xb (descending)
        for jj in range(1, ju + 1):
            j0 = (ju - jj + 1) - 1
            if qraux[j0] != 0.0:
                temp = qr[j0, j0]
                qr[j0, j0] = qraux[j0]
                if cr:
                    t = -ddot(qr[j0:n, j0], rsd[j0:n]) / qr[j0, j0]
                    _daxpy_inplace(daxpy, t, qr[j0:n, j0], rsd[j0:n])
                if cxb:
                    t = -ddot(qr[j0:n, j0], xb[j0:n]) / qr[j0, j0]
                    _daxpy_inplace(daxpy, t, qr[j0:n, j0], xb[j0:n])
                qr[j0, j0] = temp
    return qy, qty, b, rsd, xb, info


def lminfl(
    qr: np.ndarray, qraux: np.ndarray, k: int, resid: np.ndarray, tol: float
) -> tuple[np.ndarray, np.ndarray]:
    """R's ``influence`` (stats ``influence.c``) over ``lminfl.f``: ``(hat,
    sigma)`` for the residual vector or ``n x q`` matrix ``resid``. The hat
    diagonal sums the squares of the first ``k`` columns of ``Q``, each from
    ``dqrsl`` (job 10000) on a unit vector in the first column of ``sigma``;
    entries at or above ``1 - tol`` become 1. ``sigma[i, j]`` is ``sqrt((sum
    - r_ij^2/(1 - h_i))/(n - k - 1))``, or ``sqrt(sum/(n - k - 1))`` where
    ``h_i`` is 1, with ``sum`` the sum of squares of residual column ``j``;
    ``sigma`` has ``resid``'s shape. R's arm64 build fuses ``hat + s*s`` and
    ``sum + r*r`` (one ``fmadd`` each) and loops in order."""
    qr = np.asarray(qr, dtype=float)
    resid = np.asarray(resid, dtype=float)
    n = qr.shape[0]
    R = resid.reshape(n, 1) if resid.ndim == 1 else resid
    q = R.shape[1]
    hat = np.zeros(n)
    sigma = r_vector_like((n, max(q, 1)))
    col = sigma[:, 0]
    for j in range(k):
        col[:] = 0.0
        col[j] = 1.0
        dqrsl(qr, n, k, qraux, col, 10000, qy=col)
        hat = _rfma_vec(col, col, hat)
    hat[hat >= 1.0 - tol] = 1.0
    denom = np.float64(n - k - 1)
    for j in range(q):
        r = R[:, j]
        ssq = 0.0
        for v in r:
            ssq = _rfma(float(v), float(v), ssq)
        ssq = np.float64(ssq)
        with np.errstate(divide="ignore", invalid="ignore"):
            sigma[:, j] = np.where(
                hat < 1.0,
                np.sqrt((ssq - r * r / (1.0 - hat)) / denom),
                np.sqrt(ssq / denom),
            )
    hat[hat > 1.0 - tol] = 1.0
    return hat, (np.array(sigma[:, 0]) if resid.ndim == 1 else np.array(sigma[:, :q]))


def dqrls(x: np.ndarray, y: np.ndarray, tol: float = 1e-7):
    """Mechanical port of ``dqrls.f``: ``dqrdc2`` on ``x``, then ``dqrsl``
    (job 1110) on each column of the ``n x ny`` response ``y`` (a vector of
    length ``n * ny``, column-major, or a matrix), writing column ``jj`` of
    Cdqrls's ``coefficients`` (``p x ny``) and of its ``residuals`` and
    ``effects`` (copies of ``y``), each one allocation laid out as R's.
    Returns ``(qr, coef, residuals, effects, rank, jpvt, qraux)`` with a
    column per response, or vectors for a vector ``y`` of length ``n``;
    ``coef`` is in *pivoted* order with its rows past the rank zero, and
    ``effects`` is ``Qᵀy``."""
    x = np.asarray(x, dtype=float)
    n, p = x.shape
    yin = np.asarray(y, dtype=float)
    Y = yin.reshape(n, -1, order="F") if n else yin.reshape(0, 0)
    ny = Y.shape[1]
    qr, qraux, jpvt, k = dqrdc2(x, tol)
    coef = r_vector_like((p, ny))
    rsd = r_vector_like((n, ny))
    rsd[...] = Y
    qty = r_vector_like((n, ny))
    qty[...] = Y
    if k > 0:
        for jj in range(ny):
            dqrsl(
                qr,
                n,
                k,
                qraux,
                Y[:, jj],
                1110,
                qty=qty[:, jj],
                b=coef[:, jj],
                rsd=rsd[:, jj],
            )
    if yin.ndim == 1 and ny == 1:
        return qr, coef[:, 0], rsd[:, 0], qty[:, 0], k, jpvt, qraux
    return qr, coef, rsd, qty, k, jpvt, qraux


def Cdqrls(x: np.ndarray, y: np.ndarray, tol: float = 1e-7) -> dict:
    """Port of ``Cdqrls`` (``stats/src/lm.c``) — the entry ``lm.fit`` and
    ``lsfit`` call. ``y`` is a vector or an ``n x ny`` matrix, solved in one
    ``dqrls`` call. Returns R's list as a dict: ``qr`` (compact factor),
    ``coefficients`` (pivoted, unused→0; ``p x ny`` when ``ny > 1``),
    ``residuals`` and ``effects`` (``Qᵀy``) shaped like ``y``, ``rank``,
    ``pivot`` (1-based), ``qraux``, ``tol``, ``pivoted``."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 2:
        raise ValueError("'x' is not a matrix")
    n, p = x.shape
    y = np.asarray(y, dtype=float)
    yflat = y.reshape(-1, order="F")
    ny = yflat.shape[0] // n if n else 0
    if n and yflat.shape[0] % n != 0:
        raise ValueError("dimensions of 'x' and 'y' do not match")
    if not np.all(np.isfinite(x)):
        raise ValueError("NA/NaN/Inf in 'x'")
    if not np.all(np.isfinite(y)):
        raise ValueError("NA/NaN/Inf in 'y'")
    if _rs_dqrls is not None:  # Rust active path (pure-Py = oracle)
        qr, coef, rsd, qty, k, jpvt, qraux = _rs_dqrls(
            np.asfortranarray(x, dtype=float), np.ascontiguousarray(yflat), tol
        )
        k = int(k)
    else:
        qr, coef, rsd, qty, k, jpvt, qraux = dqrls(x.copy(), yflat, tol)
    # Cdqrls: coefficients is p x ny when ny > 1, residuals and effects
    # are copies of y and keep its shape
    coef = (
        np.asarray(coef).reshape(p, -1, order="F")
        if ny > 1
        else np.asarray(coef).reshape(-1)
    )
    rsd = np.asarray(rsd).reshape(y.shape, order="F")
    qty = np.asarray(qty).reshape(y.shape, order="F")
    pivoted = not np.array_equal(jpvt, np.arange(1, p + 1))
    return {
        "qr": qr,
        "coefficients": coef,
        "residuals": rsd,
        "effects": qty,
        "rank": int(k),
        "pivot": jpvt,
        "qraux": qraux,
        "tol": float(tol),
        "pivoted": bool(pivoted),
    }

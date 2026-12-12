"""Python twins of the R LAPACK ports in ``hea._rs`` (``rust/src/lapack``).

R's bundled LAPACK 3.12.1 (``src/modules/lapack/dlapack.f``) routine by
routine, statement by statement, as the Rust ports write it: each product
gfortran contracts into a multiply-add is one :func:`hea._rfma._rfma`, every
other operation rounds where the Fortran does, and the BLAS calls go to the
library R links, through :func:`hea._rblas.blas_fn`, at the addresses the
Fortran hands it (the vendor BLAS rounds by its operands' addresses).

An array argument is an :class:`F` (or :class:`I` for integers): a flat
buffer and the index of its first element, read and written 1-based in
column-major order (``a.m(lda, i, j)``), so that a sub-array argument such
as ``A(J, J)`` keeps its Fortran meaning. Scalars are numpy doubles, whose
arithmetic is the IEEE arithmetic of Python's floats except that a division
by zero gives an infinity or NaN, as in the compiled code; the entry points
silence numpy's warnings about them, as C is silent.
"""

from __future__ import annotations

import ctypes
import functools
import math

import numpy as np

from ._rfma import _rfma

_f = np.float64

# DLAMCH('E'), ('S'), ('P'), ('O').
EPS = _f(2.0**-53)
SAFMIN = _f(2.2250738585072014e-308)
PREC = _f(2.0**-52)
HUGEVAL = _f(1.7976931348623157e308)

_VP = ctypes.c_void_p


class F:
    """A Fortran ``DOUBLE PRECISION`` array argument: element ``i`` of the
    1-based vector is ``buf[off + i - 1]``."""

    __slots__ = ("b", "o")

    def __init__(self, buf: np.ndarray, off: int = 0):
        self.b = buf
        self.o = off

    def __call__(self, i: int):
        return self.b[self.o + i - 1]

    def set(self, i: int, v) -> None:
        self.b[self.o + i - 1] = v

    def m(self, ld: int, i: int, j: int):
        return self.b[self.o + i - 1 + (j - 1) * ld]

    def setm(self, ld: int, i: int, j: int, v) -> None:
        self.b[self.o + i - 1 + (j - 1) * ld] = v

    def p(self, i: int):
        """``X(I)`` passed as an array: the array from element ``i``."""
        return type(self)(self.b, self.o + i - 1)

    def pm(self, ld: int, i: int, j: int):
        """``A(I, J)`` passed as an array."""
        return type(self)(self.b, self.o + i - 1 + (j - 1) * ld)

    @property
    def ptr(self) -> ctypes.c_void_p:
        return ctypes.c_void_p(self.b.ctypes.data + self.b.itemsize * self.o)


class I(F):
    """A Fortran ``INTEGER`` array argument."""

    __slots__ = ()

    def __call__(self, i: int) -> int:
        return int(self.b[self.o + i - 1])

    def m(self, ld: int, i: int, j: int) -> int:
        return int(self.b[self.o + i - 1 + (j - 1) * ld])


def buf_at(n: int, want: int, modulus: int) -> np.ndarray:
    """``n`` zeros ``want`` bytes past a ``modulus``-byte boundary (the
    Rust's ``RVec::at_mod``)."""
    buf = np.zeros(n + modulus // 8)
    skip = ((want - buf.ctypes.data) % modulus) // 8
    return buf[skip : skip + n]


def aligned(n: int) -> np.ndarray:
    """``n`` zeros on a 16-byte boundary, where C's ``calloc`` puts them
    (``RVec::zeros_aligned``)."""
    return buf_at(n, 0, 16)


def r_vec(n: int) -> np.ndarray:
    """``n`` zeros where R puts a double vector of that length
    (``RVec::zeros``, :func:`hea.R.linalg.r_vector_like`)."""
    if 2 <= n <= 16:
        return buf_at(n, 8, 16)
    if n <= 1:
        return buf_at(n, 0, 16)
    return buf_at(n, 48, 512)


def ivec(n: int) -> np.ndarray:
    return np.zeros(max(n, 1), dtype=np.int32)


def fmax(a: float, b: float) -> float:
    """Rust's ``f64::max`` as arm64 executes it (``fmaxnm``): the other
    operand when one is NaN, and +0 over -0."""
    if math.isnan(a):
        return _f(b)
    if math.isnan(b):
        return _f(a)
    if a == b:
        return _f(b if math.copysign(1.0, a) < 0 else a)
    return _f(max(b, a))


def fmin(a: float, b: float) -> float:
    """Rust's ``f64::min`` as arm64 executes it (``fminnm``): the other
    operand when one is NaN, and -0 over +0."""
    if math.isnan(a):
        return _f(b)
    if math.isnan(b):
        return _f(a)
    if a == b:
        return _f(a if math.copysign(1.0, a) < 0 else b)
    return _f(min(b, a))


def fma(a, b, c):
    """``a*b + c`` as gfortran contracts it (:func:`hea._rfma._rfma`)."""
    return _f(_rfma(float(a), float(b), float(c)))


def sqrt(x):
    """``f64::sqrt``: NaN below zero, as C's ``sqrt``."""
    return _f(math.sqrt(x) if x >= 0.0 or math.isnan(x) else math.nan)


def sign(a, b):
    """Fortran's ``SIGN(A, B)``: ``|A|`` with the sign of ``B`` (a negative
    zero ``B`` counts as negative)."""
    return _f(math.copysign(abs(a), b))


def lsame(a: bytes, b: bytes) -> bool:
    return a.upper() == b.upper()


# ---------------------------------------------------------------------------
# BLAS, issued with LAPACK's own arguments (rust/src/lapack/blas.rs).


@functools.cache
def _fn(name: str, restype, nargs: int):
    from ._rblas import blas_fn

    return blas_fn(name, restype, *[_VP] * nargs)


def _i(v):
    return ctypes.byref(ctypes.c_int(int(v)))


def _d(v):
    return ctypes.byref(ctypes.c_double(float(v)))


def _c(ch: bytes):
    return ctypes.c_char_p(ch)


def dcopy(n, x: F, incx, y: F, incy) -> None:
    _fn("dcopy", None, 5)(_i(n), x.ptr, _i(incx), y.ptr, _i(incy))


def dscal(n, a, x: F, incx) -> None:
    _fn("dscal", None, 4)(_i(n), _d(a), x.ptr, _i(incx))


def dswap(n, x: F, incx, y: F, incy) -> None:
    _fn("dswap", None, 5)(_i(n), x.ptr, _i(incx), y.ptr, _i(incy))


def drot(n, x: F, incx, y: F, incy, c, s) -> None:
    _fn("drot", None, 7)(_i(n), x.ptr, _i(incx), y.ptr, _i(incy), _d(c), _d(s))


def idamax(n, x: F, incx) -> int:
    return int(_fn("idamax", ctypes.c_int, 3)(_i(n), x.ptr, _i(incx)))


def dnrm2(n, x: F, incx):
    return _f(_fn("dnrm2", ctypes.c_double, 3)(_i(n), x.ptr, _i(incx)))


def dasum(n, x: F, incx):
    return _f(_fn("dasum", ctypes.c_double, 3)(_i(n), x.ptr, _i(incx)))


def ddot(n, x: F, incx, y: F, incy):
    return _f(_fn("ddot", ctypes.c_double, 5)(_i(n), x.ptr, _i(incx), y.ptr, _i(incy)))


def daxpy(n, a, x: F, incx, y: F, incy) -> None:
    _fn("daxpy", None, 6)(_i(n), _d(a), x.ptr, _i(incx), y.ptr, _i(incy))


def dgemm(ta, tb, m, n, k, alpha, a: F, lda, b: F, ldb, beta, c: F, ldc) -> None:
    _fn("dgemm", None, 13)(_c(ta), _c(tb), _i(m), _i(n), _i(k), _d(alpha),
                           a.ptr, _i(lda), b.ptr, _i(ldb), _d(beta), c.ptr,
                           _i(ldc))  # fmt: skip


def dgemv(trans, m, n, alpha, a: F, lda, x: F, incx, beta, y: F, incy) -> None:
    _fn("dgemv", None, 11)(_c(trans), _i(m), _i(n), _d(alpha), a.ptr, _i(lda),
                           x.ptr, _i(incx), _d(beta), y.ptr, _i(incy))  # fmt: skip


def dger(m, n, alpha, x: F, incx, y: F, incy, a: F, lda) -> None:
    _fn("dger", None, 9)(_i(m), _i(n), _d(alpha), x.ptr, _i(incx), y.ptr,
                         _i(incy), a.ptr, _i(lda))  # fmt: skip


def dsymv(uplo, n, alpha, a: F, lda, x: F, incx, beta, y: F, incy) -> None:
    _fn("dsymv", None, 10)(_c(uplo), _i(n), _d(alpha), a.ptr, _i(lda), x.ptr,
                           _i(incx), _d(beta), y.ptr, _i(incy))  # fmt: skip


def dsyr2(uplo, n, alpha, x: F, incx, y: F, incy, a: F, lda) -> None:
    _fn("dsyr2", None, 9)(_c(uplo), _i(n), _d(alpha), x.ptr, _i(incx), y.ptr,
                          _i(incy), a.ptr, _i(lda))  # fmt: skip


def dsyrk(uplo, trans, n, k, alpha, a: F, lda, beta, c: F, ldc) -> None:
    _fn("dsyrk", None, 10)(_c(uplo), _c(trans), _i(n), _i(k), _d(alpha), a.ptr,
                           _i(lda), _d(beta), c.ptr, _i(ldc))  # fmt: skip


def dsyr2k(uplo, trans, n, k, alpha, a: F, lda, b: F, ldb, beta, c: F, ldc) -> None:
    _fn("dsyr2k", None, 12)(_c(uplo), _c(trans), _i(n), _i(k), _d(alpha), a.ptr,
                            _i(lda), b.ptr, _i(ldb), _d(beta), c.ptr,
                            _i(ldc))  # fmt: skip


def dtrmv(uplo, trans, diag, n, a: F, lda, x: F, incx) -> None:
    _fn("dtrmv", None, 8)(_c(uplo), _c(trans), _c(diag), _i(n), a.ptr, _i(lda),
                          x.ptr, _i(incx))  # fmt: skip


def dtrsv(uplo, trans, diag, n, a: F, lda, x: F, incx) -> None:
    _fn("dtrsv", None, 8)(_c(uplo), _c(trans), _c(diag), _i(n), a.ptr, _i(lda),
                          x.ptr, _i(incx))  # fmt: skip


def dtrmm(side, uplo, ta, diag, m, n, alpha, a: F, lda, b: F, ldb) -> None:
    _fn("dtrmm", None, 11)(_c(side), _c(uplo), _c(ta), _c(diag), _i(m), _i(n),
                           _d(alpha), a.ptr, _i(lda), b.ptr, _i(ldb))  # fmt: skip


def dtrsm(side, uplo, ta, diag, m, n, alpha, a: F, lda, b: F, ldb) -> None:
    _fn("dtrsm", None, 11)(_c(side), _c(uplo), _c(ta), _c(diag), _i(m), _i(n),
                           _d(alpha), a.ptr, _i(lda), b.ptr, _i(ldb))  # fmt: skip


# ---------------------------------------------------------------------------
# chol.rs: DPSTRF / DPSTF2 and DPOTRI ('U').

_POTRF_NB = 64
_TRTRI_NB = 64
_LAUUM_NB = 64


def _maxloc(work: F, lo: int, hi: int) -> int:
    """gfortran's ``MAXLOC(WORK(lo:hi), 1)``: the 1-based position of the
    first maximum, NaNs passed over unless every element is NaN."""
    best = 0
    val = math.nan
    for i in range(lo, hi + 1):
        w = work(i)
        if not math.isnan(w) and (math.isnan(val) or w > val):
            val = w
            best = i - lo + 1
    return 1 if best == 0 else best


def _pstrf_start(n, a: F, lda, piv: I, tol):
    for i in range(1, n + 1):
        piv.set(i, i)
    pvt = 1
    ajj = a.m(lda, pvt, pvt)
    for i in range(2, n + 1):
        if a.m(lda, i, i) > ajj:
            pvt = i
            ajj = a.m(lda, pvt, pvt)
    if ajj <= 0.0 or math.isnan(ajj):
        return None
    dstop = n * EPS * ajj if tol < 0.0 else tol
    return dstop, pvt, ajj


def _pstrf_pivot(n, a: F, lda, piv: I, work: F, j, dstop, first):
    pvt, ajj = first
    if j > 1:
        itemp = _maxloc(work, n + j, 2 * n)
        pvt = itemp + j - 1
        ajj = work(n + pvt)
        if ajj <= dstop or math.isnan(ajj):
            a.setm(lda, j, j, ajj)
            return None
    if j != pvt:
        a.setm(lda, pvt, pvt, a.m(lda, j, j))
        dswap(j - 1, a.pm(lda, 1, j), 1, a.pm(lda, 1, pvt), 1)
        if pvt < n:
            dswap(n - pvt, a.pm(lda, j, pvt + 1), lda, a.pm(lda, pvt, pvt + 1), lda)
        dswap(pvt - j - 1, a.pm(lda, j, j + 1), lda, a.pm(lda, j + 1, pvt), 1)
        dtemp = work(j)
        work.set(j, work(pvt))
        work.set(pvt, dtemp)
        itemp = piv(pvt)
        piv.set(pvt, piv(j))
        piv.set(j, itemp)
    return ajj


def dpstf2_u(n, a: F, lda, piv: I, tol, work: F) -> tuple[int, int]:
    """``DPSTF2`` with ``UPLO = 'U'``. Returns ``(RANK, INFO)``."""
    if n == 0:
        return 0, 0
    start = _pstrf_start(n, a, lda, piv, tol)
    if start is None:
        return 0, 1
    dstop, pvt0, ajj0 = start
    for i in range(1, n + 1):
        work.set(i, 0.0)
    for j in range(1, n + 1):
        for i in range(j, n + 1):
            if j > 1:
                x = a.m(lda, j - 1, i)
                work.set(i, fma(x, x, work(i)))
            work.set(n + i, a.m(lda, i, i) - work(i))
        ajj = _pstrf_pivot(n, a, lda, piv, work, j, dstop, (pvt0, ajj0))
        if ajj is None:
            return j - 1, 1
        ajj = math.sqrt(ajj)
        a.setm(lda, j, j, ajj)
        if j < n:
            dgemv(b"T", j - 1, n - j, -1.0, a.pm(lda, 1, j + 1), lda,
                  a.pm(lda, 1, j), 1, 1.0, a.pm(lda, j, j + 1), lda)  # fmt: skip
            dscal(n - j, 1.0 / ajj, a.pm(lda, j, j + 1), lda)
    return n, 0


def dpstrf_u(n, a: F, lda, piv: I, tol, work: F) -> tuple[int, int]:
    """``DPSTRF`` with ``UPLO = 'U'``: blocked, ``DPSTF2`` when the block
    size is at least ``n``. Returns ``(RANK, INFO)``."""
    if n == 0:
        return 0, 0
    nb = _POTRF_NB
    if nb <= 1 or nb >= n:
        return dpstf2_u(n, a, lda, piv, tol, work)
    start = _pstrf_start(n, a, lda, piv, tol)
    if start is None:
        return 0, 1
    dstop, pvt0, ajj0 = start
    k = 1
    while k <= n:
        jb = min(nb, n - k + 1)
        for i in range(k, n + 1):
            work.set(i, 0.0)
        j = k
        while j <= k + jb - 1:
            for i in range(j, n + 1):
                if j > k:
                    x = a.m(lda, j - 1, i)
                    work.set(i, fma(x, x, work(i)))
                work.set(n + i, a.m(lda, i, i) - work(i))
            ajj = _pstrf_pivot(n, a, lda, piv, work, j, dstop, (pvt0, ajj0))
            if ajj is None:
                return j - 1, 1
            ajj = math.sqrt(ajj)
            a.setm(lda, j, j, ajj)
            if j < n:
                dgemv(b"T", j - k, n - j, -1.0, a.pm(lda, k, j + 1), lda,
                      a.pm(lda, k, j), 1, 1.0, a.pm(lda, j, j + 1), lda)  # fmt: skip
                dscal(n - j, 1.0 / ajj, a.pm(lda, j, j + 1), lda)
            j += 1
        if k + jb <= n:
            dsyrk(b"U", b"T", n - j + 1, jb, -1.0, a.pm(lda, k, j), lda, 1.0,
                  a.pm(lda, j, j), lda)  # fmt: skip
        k += nb
    return n, 0


def dtrti2_u(n, a: F, lda) -> None:
    """``DTRTI2`` with ``UPLO = 'U'``, ``DIAG = 'N'``."""
    for j in range(1, n + 1):
        a.setm(lda, j, j, 1.0 / a.m(lda, j, j))
        ajj = -a.m(lda, j, j)
        dtrmv(b"U", b"N", b"N", j - 1, a, lda, a.pm(lda, 1, j), 1)
        dscal(j - 1, ajj, a.pm(lda, 1, j), 1)


def dtrtri_u(n, a: F, lda) -> int:
    """``DTRTRI`` with ``UPLO = 'U'``, ``DIAG = 'N'``. Returns ``INFO``."""
    if n == 0:
        return 0
    for info in range(1, n + 1):
        if a.m(lda, info, info) == 0.0:
            return info
    nb = _TRTRI_NB
    if nb <= 1 or nb >= n:
        dtrti2_u(n, a, lda)
        return 0
    j = 1
    while j <= n:
        jb = min(nb, n - j + 1)
        dtrmm(b"L", b"U", b"N", b"N", j - 1, jb, 1.0, a, lda, a.pm(lda, 1, j), lda)
        dtrsm(b"R", b"U", b"N", b"N", j - 1, jb, -1.0, a.pm(lda, j, j), lda,
              a.pm(lda, 1, j), lda)  # fmt: skip
        dtrti2_u(jb, a.pm(lda, j, j), lda)
        j += nb
    return 0


def dlauu2_u(n, a: F, lda) -> None:
    """``DLAUU2`` with ``UPLO = 'U'``: ``U U'`` in the upper triangle."""
    for i in range(1, n + 1):
        aii = a.m(lda, i, i)
        if i < n:
            a.setm(lda, i, i, ddot(n - i + 1, a.pm(lda, i, i), lda,
                                   a.pm(lda, i, i), lda))  # fmt: skip
            dgemv(b"N", i - 1, n - i, 1.0, a.pm(lda, 1, i + 1), lda,
                  a.pm(lda, i, i + 1), lda, aii, a.pm(lda, 1, i), 1)  # fmt: skip
        else:
            dscal(i, aii, a.pm(lda, 1, i), 1)


def dlauum_u(n, a: F, lda) -> None:
    """``DLAUUM`` with ``UPLO = 'U'``: blocked, ``DLAUU2`` when the block
    size is at least ``n``."""
    if n == 0:
        return
    nb = _LAUUM_NB
    if nb <= 1 or nb >= n:
        dlauu2_u(n, a, lda)
        return
    i = 1
    while i <= n:
        ib = min(nb, n - i + 1)
        dtrmm(b"R", b"U", b"T", b"N", i - 1, ib, 1.0, a.pm(lda, i, i), lda,
              a.pm(lda, 1, i), lda)  # fmt: skip
        dlauu2_u(ib, a.pm(lda, i, i), lda)
        if i + ib <= n:
            dgemm(b"N", b"T", i - 1, ib, n - i - ib + 1, 1.0, a.pm(lda, 1, i + ib),
                  lda, a.pm(lda, i, i + ib), lda, 1.0, a.pm(lda, 1, i),
                  lda)  # fmt: skip
            dsyrk(b"U", b"N", ib, n - i - ib + 1, 1.0, a.pm(lda, i, i + ib), lda,
                  1.0, a.pm(lda, i, i), lda)  # fmt: skip
        i += nb


def dpotri_u(n, a: F, lda) -> int:
    """``DPOTRI`` with ``UPLO = 'U'``: ``(U'U)^-1`` from ``U``, in the upper
    triangle. Returns ``INFO``."""
    info = dtrtri_u(n, a, lda)
    if info > 0:
        return info
    dlauum_u(n, a, lda)
    return 0


# ---------------------------------------------------------------------------
# auxiliary.rs, sytrd.rs (DLARFG), ormtr.rs (DORMQR 'L'), gesdd.rs (DGEQRF),
# qr.rs (DGEQP3).


def dlapy2(x: float, y: float) -> float:
    """``DLAPY2``: ``sqrt(x**2 + y**2)`` without unnecessary overflow."""
    x_is_nan = math.isnan(x)
    y_is_nan = math.isnan(y)
    r = 0.0
    if x_is_nan:
        r = x
    if y_is_nan:
        r = y
    if not (x_is_nan or y_is_nan):
        xabs = abs(x)
        yabs = abs(y)
        w = fmax(xabs, yabs)
        z = fmin(xabs, yabs)
        if z == 0.0 or w > HUGEVAL:
            r = w
        else:
            q = z / w
            r = w * sqrt(fma(q, q, 1.0))
    return r


def dlarfg(n, alpha: F, x: F, incx) -> float:
    """``DLARFG``: the reflector ``H = I - tau v v'`` with ``H [alpha; x] =
    [beta; 0]``; ``v = [1; x]`` overwrites ``x`` and ``beta`` ``alpha(1)``.
    Returns ``tau``."""
    if n <= 1:
        return 0.0
    xnorm = dnrm2(n - 1, x, incx)
    if xnorm == 0.0:
        return 0.0
    beta = -sign(dlapy2(alpha(1), xnorm), alpha(1))
    safmin = SAFMIN / EPS
    knt = 0
    if abs(beta) < safmin:
        rsafmn = 1.0 / safmin
        while True:
            knt += 1
            dscal(n - 1, rsafmn, x, incx)
            beta *= rsafmn
            alpha.set(1, alpha(1) * rsafmn)
            if not (abs(beta) < safmin and knt < 20):
                break
        xnorm = dnrm2(n - 1, x, incx)
        beta = -sign(dlapy2(alpha(1), xnorm), alpha(1))
    tau = (beta - alpha(1)) / beta
    dscal(n - 1, 1.0 / (alpha(1) - beta), x, incx)
    for _ in range(knt):
        beta *= safmin
    alpha.set(1, beta)
    return tau


_ORMQR_NB = 32
_ORMQR_NBMIN = 2
_NBMAX = 64
_LDT = _NBMAX + 1
_TSIZE = _LDT * _NBMAX


def _iladlc(m, n, a: F, lda) -> int:
    """``ILADLC``: the last non-zero column of ``a``."""
    if n == 0:
        return n
    if a.m(lda, 1, n) != 0.0 or a.m(lda, m, n) != 0.0:
        return n
    c = n
    while c >= 1:
        for i in range(1, m + 1):
            if a.m(lda, i, c) != 0.0:
                return c
        c -= 1
    return 0


def _iladlr(m, n, a: F, lda) -> int:
    """``ILADLR``: the last non-zero row of ``a``."""
    if m == 0:
        return m
    if a.m(lda, m, 1) != 0.0 or a.m(lda, m, n) != 0.0:
        return m
    r = 0
    for j in range(1, n + 1):
        i = m
        while i >= 1 and a.m(lda, i, j) == 0.0:
            i -= 1
        r = max(r, i)
    return r


def dlarf1f_left(m, n, v: F, incv, tau, c: F, ldc, work: F) -> None:
    """``DLARF1F`` with ``SIDE = 'L'``: ``C := H C``, ``v(1)`` taken as 1."""
    lastv = 1
    lastc = 0
    if tau != 0.0:
        lastv = m
        i = 1 + (lastv - 1) * incv if incv > 0 else 1
        while lastv > 1 and v(i) == 0.0:
            lastv -= 1
            i -= incv
        lastc = _iladlc(lastv, n, c, ldc)
    if lastc == 0:
        return
    if lastv == 1:
        dscal(lastc, 1.0 - tau, c, ldc)
    else:
        dgemv(b"T", lastv - 1, lastc, 1.0, c.pm(ldc, 2, 1), ldc, v.p(1 + incv),
              incv, 0.0, work, 1)  # fmt: skip
        daxpy(lastc, 1.0, c, ldc, work, 1)
        daxpy(lastc, -tau, work, 1, c, ldc)
        dger(lastv - 1, lastc, -tau, v.p(1 + incv), incv, work, 1, c.pm(ldc, 2, 1),
             ldc)  # fmt: skip


def _dorm2r_l(trans, m, n, k, a: F, lda, tau: F, c: F, ldc, work: F) -> None:
    if m == 0 or n == 0 or k == 0:
        return
    ni = n
    jc = 1
    i1, i3 = (1, 1) if trans == b"T" else (k, -1)
    i = i1
    while 1 <= i <= k:
        mi = m - i + 1
        ic = i
        dlarf1f_left(mi, ni, a.pm(lda, i, i), 1, tau(i), c.pm(ldc, ic, jc), ldc,
                     work)  # fmt: skip
        i += i3


def dlarft_fc(n, k, v: F, ldv, tau: F, t: F, ldt) -> None:
    """``DLARFT`` with ``DIRECT = 'F'``, ``STOREV = 'C'``, LAPACK 3.12's
    recursive form."""
    if n == 0 or k == 0:
        return
    if n == 1 or k == 1:
        t.setm(ldt, 1, 1, tau(1))
        return
    ll = k // 2
    dlarft_fc(n, ll, v, ldv, tau, t, ldt)
    dlarft_fc(n - ll, k - ll, v.pm(ldv, ll + 1, ll + 1), ldv, tau.p(ll + 1),
              t.pm(ldt, ll + 1, ll + 1), ldt)  # fmt: skip
    for j in range(1, ll + 1):
        for i in range(1, k - ll + 1):
            t.setm(ldt, j, ll + i, v.m(ldv, ll + i, j))
    dtrmm(b"R", b"L", b"N", b"U", ll, k - ll, 1.0, v.pm(ldv, ll + 1, ll + 1), ldv,
          t.pm(ldt, 1, ll + 1), ldt)  # fmt: skip
    dgemm(b"T", b"N", ll, k - ll, n - k, 1.0, v.pm(ldv, k + 1, 1), ldv,
          v.pm(ldv, k + 1, ll + 1), ldv, 1.0, t.pm(ldt, 1, ll + 1), ldt)  # fmt: skip
    dtrmm(b"L", b"U", b"N", b"N", ll, k - ll, -1.0, t, ldt, t.pm(ldt, 1, ll + 1),
          ldt)  # fmt: skip
    dtrmm(b"R", b"U", b"N", b"N", ll, k - ll, 1.0, t.pm(ldt, ll + 1, ll + 1), ldt,
          t.pm(ldt, 1, ll + 1), ldt)  # fmt: skip


def dlarfb_lfc(trans, m, n, k, v: F, ldv, t: F, ldt, c: F, ldc, work: F,
               ldwork) -> None:  # fmt: skip
    """``DLARFB`` with ``SIDE = 'L'``, ``DIRECT = 'F'``, ``STOREV = 'C'``."""
    if m <= 0 or n <= 0:
        return
    transt = b"T" if trans == b"N" else b"N"
    for j in range(1, k + 1):
        dcopy(n, c.pm(ldc, j, 1), ldc, work.pm(ldwork, 1, j), 1)
    dtrmm(b"R", b"L", b"N", b"U", n, k, 1.0, v, ldv, work, ldwork)
    if m > k:
        dgemm(b"T", b"N", n, k, m - k, 1.0, c.pm(ldc, k + 1, 1), ldc,
              v.pm(ldv, k + 1, 1), ldv, 1.0, work, ldwork)  # fmt: skip
    dtrmm(b"R", b"U", transt, b"N", n, k, 1.0, t, ldt, work, ldwork)
    if m > k:
        dgemm(b"N", b"T", m - k, n, k, -1.0, v.pm(ldv, k + 1, 1), ldv, work,
              ldwork, 1.0, c.pm(ldc, k + 1, 1), ldc)  # fmt: skip
    dtrmm(b"R", b"L", b"T", b"U", n, k, 1.0, v, ldv, work, ldwork)
    for j in range(1, k + 1):
        for i in range(1, n + 1):
            c.setm(ldc, j, i, c.m(ldc, j, i) - work.m(ldwork, i, j))


def dormqr_l_lwork(n) -> int:
    return max(n, 1) * min(_NBMAX, _ORMQR_NB) + _TSIZE


def dormqr_l(trans, m, n, k, a: F, lda, tau: F, c: F, ldc, work: F, lwork) -> None:
    """``DORMQR`` with ``SIDE = 'L'``: ``C := Q C`` (``trans = b"N"``) or
    ``C := Q' C`` (``b"T"``), blocked unless the workspace is short."""
    nw = max(n, 1)
    nb = min(_NBMAX, _ORMQR_NB)
    lwkopt = nw * nb + _TSIZE
    if m == 0 or n == 0 or k == 0:
        return
    nbmin = 2
    ldwork = nw
    if nb > 1 and nb < k and lwork < lwkopt:
        nb = (lwork - _TSIZE) // ldwork
        nbmin = max(2, _ORMQR_NBMIN)
    if nb < nbmin or nb >= k:
        _dorm2r_l(trans, m, n, k, a, lda, tau, c, ldc, work)
        return
    iwt = 1 + nw * nb
    if trans == b"T":
        i1, i3 = 1, nb
    else:
        i1, i3 = ((k - 1) // nb) * nb + 1, -nb
    ni = n
    jc = 1
    i = i1
    while 1 <= i <= k:
        ib = min(nb, k - i + 1)
        dlarft_fc(m - i + 1, ib, a.pm(lda, i, i), lda, tau.p(i), work.p(iwt), _LDT)
        mi = m - i + 1
        ic = i
        dlarfb_lfc(trans, mi, ni, ib, a.pm(lda, i, i), lda, work.p(iwt), _LDT,
                   c.pm(ldc, ic, jc), ldc, work, ldwork)  # fmt: skip
        i += i3


_GEQRF_NB = 32
_GEQRF_NBMIN = 2
_GEQRF_NX = 128


def _dgeqr2(m, n, a: F, lda, tau: F, work: F) -> None:
    k = min(m, n)
    for i in range(1, k + 1):
        tau.set(i, dlarfg(m - i + 1, a.pm(lda, i, i), a.pm(lda, min(i + 1, m), i), 1))
        if i < n:
            dlarf1f_left(m - i + 1, n - i, a.pm(lda, i, i), 1, tau(i),
                         a.pm(lda, i, i + 1), lda, work)  # fmt: skip


def dgeqrf(m, n, a: F, lda, tau: F, work: F, lwork) -> None:
    """``DGEQRF``: panels of ``NB`` columns while more than ``NX``
    remain."""
    k = min(m, n)
    if k == 0:
        return
    nb = _GEQRF_NB
    nbmin = 2
    nx = 0
    ldwork = n
    if nb > 1 and nb < k:
        nx = max(0, _GEQRF_NX)
        if nx < k:
            ldwork = n
            iws = ldwork * nb
            if lwork < iws:
                nb = lwork // ldwork
                nbmin = max(2, _GEQRF_NBMIN)
    i = 1
    if nb >= nbmin and nb < k and nx < k:
        while i <= k - nx:
            ib = min(k - i + 1, nb)
            _dgeqr2(m - i + 1, ib, a.pm(lda, i, i), lda, tau.p(i), work)
            if i + ib <= n:
                dlarft_fc(m - i + 1, ib, a.pm(lda, i, i), lda, tau.p(i), work,
                          ldwork)  # fmt: skip
                dlarfb_lfc(b"T", m - i + 1, n - i - ib + 1, ib, a.pm(lda, i, i), lda,
                           work, ldwork, a.pm(lda, i, i + ib), lda,
                           work.p(ib + 1), ldwork)  # fmt: skip
            i += nb
    if i <= k:
        _dgeqr2(m - i + 1, n - i + 1, a.pm(lda, i, i), lda, tau.p(i), work)


def dgeqp3_lwork(m, n) -> int:
    return 1 if min(m, n) == 0 else 2 * n + (n + 1) * _GEQRF_NB


def _dlaqp2(m, n, offset, a: F, lda, jpvt: I, tau: F, vn1: F, vn2: F,
            work: F) -> None:  # fmt: skip
    mn = min(m - offset, n)
    tol3z = math.sqrt(EPS)
    for i in range(1, mn + 1):
        offpi = offset + i
        pvt = (i - 1) + idamax(n - i + 1, vn1.p(i), 1)
        if pvt != i:
            dswap(m, a.pm(lda, 1, pvt), 1, a.pm(lda, 1, i), 1)
            itemp = jpvt(pvt)
            jpvt.set(pvt, jpvt(i))
            jpvt.set(i, itemp)
            vn1.set(pvt, vn1(i))
            vn2.set(pvt, vn2(i))
        if offpi < m:
            tau.set(i, dlarfg(m - offpi + 1, a.pm(lda, offpi, i),
                              a.pm(lda, offpi + 1, i), 1))  # fmt: skip
        else:
            tau.set(i, dlarfg(1, a.pm(lda, m, i), a.pm(lda, m, i), 1))
        if i < n:
            dlarf1f_left(m - offpi + 1, n - i, a.pm(lda, offpi, i), 1, tau(i),
                         a.pm(lda, offpi, i + 1), lda, work)  # fmt: skip
        for j in range(i + 1, n + 1):
            if vn1(j) != 0.0:
                q = abs(a.m(lda, offpi, j)) / vn1(j)
                temp = fmax(fma(-q, q, 1.0), 0.0)
                r = vn1(j) / vn2(j)
                temp2 = temp * (r * r)
                if temp2 <= tol3z:
                    if offpi < m:
                        vn1.set(j, dnrm2(m - offpi, a.pm(lda, offpi + 1, j), 1))
                        vn2.set(j, vn1(j))
                    else:
                        vn1.set(j, 0.0)
                        vn2.set(j, 0.0)
                else:
                    vn1.set(j, vn1(j) * sqrt(temp))


def _dlaqps(m, n, offset, nb, a: F, lda, jpvt: I, tau: F, vn1: F, vn2: F,
            auxv: F, f: F, ldf) -> int:  # fmt: skip
    lastrk = min(m, n + offset)
    lsticc = 0
    k = 0
    tol3z = math.sqrt(EPS)
    while k < nb and lsticc == 0:
        k += 1
        rk = offset + k
        pvt = (k - 1) + idamax(n - k + 1, vn1.p(k), 1)
        if pvt != k:
            dswap(m, a.pm(lda, 1, pvt), 1, a.pm(lda, 1, k), 1)
            dswap(k - 1, f.pm(ldf, pvt, 1), ldf, f.pm(ldf, k, 1), ldf)
            itemp = jpvt(pvt)
            jpvt.set(pvt, jpvt(k))
            jpvt.set(k, itemp)
            vn1.set(pvt, vn1(k))
            vn2.set(pvt, vn2(k))
        if k > 1:
            dgemv(b"N", m - rk + 1, k - 1, -1.0, a.pm(lda, rk, 1), lda,
                  f.pm(ldf, k, 1), ldf, 1.0, a.pm(lda, rk, k), 1)  # fmt: skip
        if rk < m:
            tau.set(k, dlarfg(m - rk + 1, a.pm(lda, rk, k), a.pm(lda, rk + 1, k), 1))
        else:
            tau.set(k, dlarfg(1, a.pm(lda, rk, k), a.pm(lda, rk, k), 1))
        akk = a.m(lda, rk, k)
        a.setm(lda, rk, k, 1.0)
        if k < n:
            dgemv(b"T", m - rk + 1, n - k, tau(k), a.pm(lda, rk, k + 1), lda,
                  a.pm(lda, rk, k), 1, 0.0, f.pm(ldf, k + 1, k), 1)  # fmt: skip
        for j in range(1, k + 1):
            f.setm(ldf, j, k, 0.0)
        if k > 1:
            dgemv(b"T", m - rk + 1, k - 1, -tau(k), a.pm(lda, rk, 1), lda,
                  a.pm(lda, rk, k), 1, 0.0, auxv, 1)  # fmt: skip
            dgemv(b"N", n, k - 1, 1.0, f, ldf, auxv, 1, 1.0, f.pm(ldf, 1, k), 1)
        if k < n:
            dgemv(b"N", n - k, k, -1.0, f.pm(ldf, k + 1, 1), ldf, a.pm(lda, rk, 1),
                  lda, 1.0, a.pm(lda, rk, k + 1), lda)  # fmt: skip
        if rk < lastrk:
            for j in range(k + 1, n + 1):
                if vn1(j) != 0.0:
                    t = abs(a.m(lda, rk, j)) / vn1(j)
                    temp = fmax(0.0, (1.0 + t) * (1.0 - t))
                    r = vn1(j) / vn2(j)
                    temp2 = temp * (r * r)
                    if temp2 <= tol3z:
                        vn2.set(j, float(lsticc))
                        lsticc = j
                    else:
                        vn1.set(j, vn1(j) * sqrt(temp))
        a.setm(lda, rk, k, akk)
    kb = k
    rk = offset + kb
    if kb < min(n, m - offset):
        dgemm(b"N", b"T", m - rk, n - kb, kb, -1.0, a.pm(lda, rk + 1, 1), lda,
              f.pm(ldf, kb + 1, 1), ldf, 1.0, a.pm(lda, rk + 1, kb + 1),
              lda)  # fmt: skip
    while lsticc > 0:
        itemp = math.floor(vn2(lsticc) + 0.5)
        vn1.set(lsticc, dnrm2(m - rk, a.pm(lda, rk + 1, lsticc), 1))
        vn2.set(lsticc, vn1(lsticc))
        lsticc = itemp
    return kb


def _dgeqp3_free_cols(m, n, a: F, lda, jpvt: I, tau: F, work: F, lwork,
                      nfxd) -> None:  # fmt: skip
    minmn = min(m, n)
    if nfxd >= minmn:
        return
    sm = m - nfxd
    sn = n - nfxd
    sminmn = minmn - nfxd
    nb = _GEQRF_NB
    nbmin = 2
    nx = 0
    if nb > 1 and nb < sminmn:
        nx = max(0, _GEQRF_NX)
        if nx < sminmn:
            minws = 2 * sn + (sn + 1) * nb
            if lwork < minws:
                nb = (lwork - 2 * sn) // (sn + 1)
                nbmin = max(2, _GEQRF_NBMIN)
    for j in range(nfxd + 1, n + 1):
        work.set(j, dnrm2(sm, a.pm(lda, nfxd + 1, j), 1))
        work.set(n + j, work(j))
    j = nfxd + 1
    if nb >= nbmin and nb < sminmn and nx < sminmn:
        topbmn = minmn - nx
        while j <= topbmn:
            jb = min(nb, topbmn - j + 1)
            fjb = _dlaqps(m, n - j + 1, j - 1, jb, a.pm(lda, 1, j), lda, jpvt.p(j),
                          tau.p(j), work.p(j), work.p(n + j), work.p(2 * n + 1),
                          work.p(2 * n + jb + 1), n - j + 1)  # fmt: skip
            j += fjb
    if j <= minmn:
        _dlaqp2(m, n - j + 1, j - 1, a.pm(lda, 1, j), lda, jpvt.p(j), tau.p(j),
                work.p(j), work.p(n + j), work.p(2 * n + 1))  # fmt: skip


def dgeqp3_free(m, n, a: F, lda, jpvt: I, tau: F, work: F, lwork) -> None:
    """``DGEQP3`` with every column free, as ``La_qr`` calls it."""
    for j in range(1, n + 1):
        jpvt.set(j, j)
    _dgeqp3_free_cols(m, n, a, lda, jpvt, tau, work, lwork, 0)


def dgeqp3(m, n, a: F, lda, jpvt: I, tau: F, work: F, lwork) -> None:
    """``DGEQP3`` as LAPACK defines it: a column whose ``jpvt`` entry is
    non-zero on entry is fixed, moved to the front and factored unpivoted
    (``DGEQRF``, the rest updated by ``DORMQR('L', 'T')``)."""
    nfxd = 1
    for j in range(1, n + 1):
        if jpvt(j) != 0:
            if j != nfxd:
                dswap(m, a.pm(lda, 1, j), 1, a.pm(lda, 1, nfxd), 1)
                jpvt.set(j, jpvt(nfxd))
                jpvt.set(nfxd, j)
            else:
                jpvt.set(j, j)
            nfxd += 1
        else:
            jpvt.set(j, j)
    nfxd -= 1
    if nfxd > 0:
        na = min(m, nfxd)
        dgeqrf(m, na, a, lda, tau, work, lwork)
        if na < n:
            dormqr_l(b"T", m, n - na, na, a, lda, tau, a.pm(lda, 1, na + 1), lda,
                     work, lwork)  # fmt: skip
    _dgeqp3_free_cols(m, n, a, lda, jpvt, tau, work, lwork, nfxd)


# ---------------------------------------------------------------------------
# auxiliary.rs: the 2-by-2 eigenproblems, rotations, scaling, copies, sorts.


def dlae2(a, b, c):
    """``DLAE2``: eigenvalues of ``[[a, b], [b, c]]``, ``rt1`` of larger
    magnitude."""
    sm = a + c
    df = a - c
    adf = abs(df)
    tb = b + b
    ab = abs(tb)
    acmx, acmn = (a, c) if abs(a) > abs(c) else (c, a)
    if adf > ab:
        q = ab / adf
        rt = adf * sqrt(fma(q, q, 1.0))
    elif adf < ab:
        q = adf / ab
        rt = ab * sqrt(fma(q, q, 1.0))
    else:
        rt = ab * sqrt(_f(2.0))
    if sm < 0.0:
        rt1 = 0.5 * (sm - rt)
        rt2 = fma(acmx / rt1, acmn, -((b / rt1) * b))
    elif sm > 0.0:
        rt1 = 0.5 * (sm + rt)
        rt2 = fma(acmx / rt1, acmn, -((b / rt1) * b))
    else:
        rt1 = 0.5 * rt
        rt2 = -0.5 * rt
    return rt1, rt2


def dlaev2(a, b, c):
    """``DLAEV2``: eigendecomposition of ``[[a, b], [b, c]]``; returns
    ``(rt1, rt2, cs1, sn1)``."""
    sm = a + c
    df = a - c
    adf = abs(df)
    tb = b + b
    ab = abs(tb)
    acmx, acmn = (a, c) if abs(a) > abs(c) else (c, a)
    if adf > ab:
        q = ab / adf
        rt = adf * sqrt(fma(q, q, 1.0))
    elif adf < ab:
        q = adf / ab
        rt = ab * sqrt(fma(q, q, 1.0))
    else:
        rt = ab * sqrt(_f(2.0))
    if sm < 0.0:
        rt1 = 0.5 * (sm - rt)
        sgn1 = -1
        rt2 = fma(acmx / rt1, acmn, -((b / rt1) * b))
    elif sm > 0.0:
        rt1 = 0.5 * (sm + rt)
        sgn1 = 1
        rt2 = fma(acmx / rt1, acmn, -((b / rt1) * b))
    else:
        rt1 = 0.5 * rt
        rt2 = -0.5 * rt
        sgn1 = 1
    if df >= 0.0:
        cs, sgn2 = df + rt, 1
    else:
        cs, sgn2 = df - rt, -1
    acs = abs(cs)
    if acs > ab:
        ct = -tb / cs
        sn1 = 1.0 / sqrt(fma(ct, ct, 1.0))
        cs1 = ct * sn1
    elif ab == 0.0:
        cs1 = _f(1.0)
        sn1 = _f(0.0)
    else:
        tn = -cs / tb
        cs1 = 1.0 / sqrt(fma(tn, tn, 1.0))
        sn1 = tn * cs1
    if sgn1 == sgn2:
        tn = cs1
        cs1 = -sn1
        sn1 = tn
    return rt1, rt2, cs1, sn1


def dlartg(f, g):
    """``DLARTG`` (LAPACK 3.12's ``la_xlartg``): ``(c, s, r)`` with
    ``[c s; -s c] [f; g] = [r; 0]``."""
    safmax = 1.0 / SAFMIN
    rtmin = sqrt(SAFMIN)
    rtmax = sqrt(safmax / 2.0)
    f1 = abs(f)
    g1 = abs(g)
    if g == 0.0:
        return _f(1.0), _f(0.0), f
    if f == 0.0:
        return _f(0.0), sign(1.0, g), g1
    if f1 > rtmin and f1 < rtmax and g1 > rtmin and g1 < rtmax:
        d = sqrt(fma(f, f, g * g))
        c = f1 / d
        r = sign(d, f)
        s = g / r
        return c, s, r
    u = fmin(safmax, fmax(fmax(SAFMIN, f1), g1))
    fs = f / u
    gs = g / u
    d = sqrt(fma(fs, fs, gs * gs))
    c = abs(fs) / d
    r = sign(d, f)
    s = gs / r
    return c, s, r * u


def dlascl_g(cfrom, cto, m, n, a: F, lda) -> None:
    """``DLASCL`` for ``TYPE = 'G'``: ``a`` times ``cto/cfrom`` in steps
    that cannot over- or underflow."""
    if n == 0 or m == 0:
        return
    smlnum = SAFMIN
    bignum = 1.0 / smlnum
    cfromc = _f(cfrom)
    ctoc = _f(cto)
    while True:
        cfrom1 = cfromc * smlnum
        if cfrom1 == cfromc:
            mul = ctoc / cfromc
            done = True
        else:
            cto1 = ctoc / bignum
            if cto1 == ctoc:
                mul = ctoc
                done = True
                cfromc = _f(1.0)
            elif abs(cfrom1) > abs(ctoc) and ctoc != 0.0:
                mul = smlnum
                done = False
                cfromc = cfrom1
            elif abs(cto1) > abs(cfromc):
                mul = bignum
                done = False
                ctoc = cto1
            else:
                mul = ctoc / cfromc
                done = True
                if mul == 1.0:
                    return
        for j in range(1, n + 1):
            for i in range(1, m + 1):
                a.setm(lda, i, j, a.m(lda, i, j) * mul)
        if done:
            return


def dlaset(uplo, m, n, alpha, beta, a: F, lda) -> None:
    """``DLASET``: the ``uplo`` part's off-diagonal entries ``alpha``, the
    diagonal ``beta``."""
    if lsame(uplo, b"U"):
        for j in range(2, n + 1):
            for i in range(1, min(j - 1, m) + 1):
                a.setm(lda, i, j, alpha)
    elif lsame(uplo, b"L"):
        for j in range(1, min(m, n) + 1):
            for i in range(j + 1, m + 1):
                a.setm(lda, i, j, alpha)
    else:
        for j in range(1, n + 1):
            for i in range(1, m + 1):
                a.setm(lda, i, j, alpha)
    for i in range(1, min(m, n) + 1):
        a.setm(lda, i, i, beta)


def dlacpy(uplo, m, n, a: F, lda, b: F, ldb) -> None:
    """``DLACPY``: the ``uplo`` part of ``a`` into ``b``."""
    if lsame(uplo, b"U"):
        for j in range(1, n + 1):
            for i in range(1, min(j, m) + 1):
                b.setm(ldb, i, j, a.m(lda, i, j))
    elif lsame(uplo, b"L"):
        for j in range(1, n + 1):
            for i in range(j, m + 1):
                b.setm(ldb, i, j, a.m(lda, i, j))
    else:
        for j in range(1, n + 1):
            for i in range(1, m + 1):
                b.setm(ldb, i, j, a.m(lda, i, j))


def dlanst_m(n, d: F, e: F):
    """``DLANST('M')``: the largest absolute entry of the tridiagonal
    ``(d, e)``."""
    if n <= 0:
        return _f(0.0)
    anorm = abs(d(n))
    for i in range(1, n):
        s = abs(d(i))
        if anorm < s or math.isnan(s):
            anorm = s
        s = abs(e(i))
        if anorm < s or math.isnan(s):
            anorm = s
    return anorm


def dlasrt(id_, n, d: F) -> None:
    """``DLASRT``: ``d`` sorted increasingly (``b"I"``) or decreasingly
    (``b"D"``), LAPACK's quicksort with insertion sort below 20 entries."""
    select = 20
    if lsame(id_, b"D"):
        dir_ = 0
    elif lsame(id_, b"I"):
        dir_ = 1
    else:
        dir_ = -1
    if dir_ == -1 or n <= 1:
        return
    stack = [[0, 0] for _ in range(32)]
    stkpnt = 1
    stack[0][0] = 1
    stack[0][1] = n
    while True:
        start = stack[stkpnt - 1][0]
        endd = stack[stkpnt - 1][1]
        stkpnt -= 1
        if endd - start <= select and endd - start > 0:
            for i in range(start + 1, endd + 1):
                j = i
                while j >= start + 1:
                    if (d(j) > d(j - 1)) if dir_ == 0 else (d(j) < d(j - 1)):
                        dmnmx = d(j)
                        d.set(j, d(j - 1))
                        d.set(j - 1, dmnmx)
                    else:
                        break
                    j -= 1
        elif endd - start > select:
            d1 = d(start)
            d2 = d(endd)
            i = (start + endd) // 2
            d3 = d(i)
            if d1 < d2:
                if d3 < d1:
                    dmnmx = d1
                elif d3 < d2:
                    dmnmx = d3
                else:
                    dmnmx = d2
            elif d3 < d2:
                dmnmx = d2
            elif d3 < d1:
                dmnmx = d3
            else:
                dmnmx = d1
            i = start - 1
            j = endd + 1
            while True:
                j -= 1
                if dir_ == 0:
                    while d(j) < dmnmx:
                        j -= 1
                else:
                    while d(j) > dmnmx:
                        j -= 1
                i += 1
                if dir_ == 0:
                    while d(i) > dmnmx:
                        i += 1
                else:
                    while d(i) < dmnmx:
                        i += 1
                if i < j:
                    tmp = d(i)
                    d.set(i, d(j))
                    d.set(j, tmp)
                else:
                    break
            stkpnt += 1
            if j - start > endd - j - 1:
                first, second = [start, j], [j + 1, endd]
            else:
                first, second = [j + 1, endd], [start, j]
            stack[stkpnt - 1] = first
            stkpnt += 1
            stack[stkpnt - 1] = second
        if stkpnt <= 0:
            return


def dlamrg(n1, n2, a: F, dtrd1, dtrd2, index: I) -> None:
    """``DLAMRG``: the permutation merging two sorted runs of ``a`` into one
    ascending list."""
    n1sv = n1
    n2sv = n2
    ind1 = 1 if dtrd1 > 0 else n1
    ind2 = 1 + n1 if dtrd2 > 0 else n1 + n2
    i = 1
    while n1sv > 0 and n2sv > 0:
        if a(ind1) <= a(ind2):
            index.set(i, ind1)
            i += 1
            ind1 += dtrd1
            n1sv -= 1
        else:
            index.set(i, ind2)
            i += 1
            ind2 += dtrd2
            n2sv -= 1
    if n1sv == 0:
        for _ in range(n2sv):
            index.set(i, ind2)
            i += 1
            ind2 += dtrd2
    else:
        for _ in range(n1sv):
            index.set(i, ind1)
            i += 1
            ind1 += dtrd1


def dlasr(side, pivot, direct, m, n, c: F, s: F, a: F, lda) -> None:
    """``DLASR``: the plane rotations ``(c(k), s(k))`` applied to ``a`` from
    the left or right, pivot ``'V'``, ``'T'`` or ``'B'``, forward or
    backward."""
    if m == 0 or n == 0:
        return
    fwd = lsame(direct, b"F")

    def span(dim):
        first, last = (2, dim) if lsame(pivot, b"T") else (1, dim - 1)
        return (first, 1, last + 1) if fwd else (last, -1, first - 1)

    if lsame(side, b"L"):
        j, step, stop = span(m)
        while j != stop:
            if lsame(pivot, b"V"):
                ctemp, stemp = c(j), s(j)
                if ctemp != 1.0 or stemp != 0.0:
                    for i in range(1, n + 1):
                        temp = a.m(lda, j + 1, i)
                        aji = a.m(lda, j, i)
                        a.setm(lda, j + 1, i, fma(ctemp, temp, -(stemp * aji)))
                        a.setm(lda, j, i, fma(stemp, temp, ctemp * aji))
            elif lsame(pivot, b"T"):
                ctemp, stemp = c(j - 1), s(j - 1)
                if ctemp != 1.0 or stemp != 0.0:
                    for i in range(1, n + 1):
                        temp = a.m(lda, j, i)
                        a1i = a.m(lda, 1, i)
                        a.setm(lda, j, i, fma(ctemp, temp, -(stemp * a1i)))
                        a.setm(lda, 1, i, fma(stemp, temp, ctemp * a1i))
            elif lsame(pivot, b"B"):
                ctemp, stemp = c(j), s(j)
                if ctemp != 1.0 or stemp != 0.0:
                    for i in range(1, n + 1):
                        temp = a.m(lda, j, i)
                        ami = a.m(lda, m, i)
                        a.setm(lda, j, i, fma(ami, stemp, ctemp * temp))
                        a.setm(lda, m, i, fma(ami, ctemp, -(stemp * temp)))
            j += step
    elif lsame(side, b"R"):
        j, step, stop = span(n)
        while j != stop:
            if lsame(pivot, b"V"):
                ctemp, stemp = c(j), s(j)
                if ctemp != 1.0 or stemp != 0.0:
                    for i in range(1, m + 1):
                        temp = a.m(lda, i, j + 1)
                        aij = a.m(lda, i, j)
                        a.setm(lda, i, j + 1, fma(ctemp, temp, -(stemp * aij)))
                        a.setm(lda, i, j, fma(stemp, temp, ctemp * aij))
            elif lsame(pivot, b"T"):
                ctemp, stemp = c(j - 1), s(j - 1)
                if ctemp != 1.0 or stemp != 0.0:
                    for i in range(1, m + 1):
                        temp = a.m(lda, i, j)
                        ai1 = a.m(lda, i, 1)
                        a.setm(lda, i, j, fma(ctemp, temp, -(stemp * ai1)))
                        a.setm(lda, i, 1, fma(stemp, temp, ctemp * ai1))
            elif lsame(pivot, b"B"):
                ctemp, stemp = c(j), s(j)
                if ctemp != 1.0 or stemp != 0.0:
                    for i in range(1, m + 1):
                        temp = a.m(lda, i, j)
                        ain = a.m(lda, i, n)
                        a.setm(lda, i, j, fma(ain, stemp, ctemp * temp))
                        a.setm(lda, i, n, fma(ain, ctemp, -(stemp * temp)))
            j += step


# ---------------------------------------------------------------------------
# steqr.rs: DSTEQR and DSTERF.

_MAXIT = 30


def _sort_pairs(n, d: F, z: F, ldz) -> None:
    """The selection sort ``DSTEQR`` and ``DSTEDC`` end with, to minimize
    swaps of eigenvectors."""
    for ii in range(2, n + 1):
        i = ii - 1
        k = i
        p = d(i)
        for j in range(ii, n + 1):
            if d(j) < p:
                k = j
                p = d(j)
        if k != i:
            d.set(k, d(i))
            d.set(i, p)
            dswap(n, z.pm(ldz, 1, i), 1, z.pm(ldz, 1, k), 1)


def dsteqr(compz, n, d: F, e: F, z: F, ldz, work: F) -> int:
    """``DSTEQR``: eigenvalues of the tridiagonal ``(d, e)`` into ``d``
    (ascending) and, for ``compz`` ``'V'`` or ``'I'``, the eigenvectors into
    ``z``. Returns ``INFO``."""
    info = 0
    if lsame(compz, b"N"):
        icompz = 0
    elif lsame(compz, b"V"):
        icompz = 1
    elif lsame(compz, b"I"):
        icompz = 2
    else:
        icompz = -1
    if icompz < 0:
        return -1
    if n < 0:
        return -2
    if ldz < 1 or (icompz > 0 and ldz < max(n, 1)):
        return -6
    if n == 0:
        return 0
    if n == 1:
        if icompz == 2:
            z.setm(ldz, 1, 1, 1.0)
        return 0
    eps = EPS
    eps2 = eps * eps
    safmin = SAFMIN
    safmax = 1.0 / safmin
    ssfmax = sqrt(safmax) / 3.0
    ssfmin = sqrt(safmin) / eps2
    if icompz == 2:
        dlaset(b"F", n, n, 0.0, 1.0, z, ldz)
    nmaxit = n * _MAXIT
    jtot = 0
    l1 = 1
    nm1 = n - 1
    while True:
        if l1 > n:
            break
        if l1 > 1:
            e.set(l1 - 1, 0.0)
        m = n
        if l1 <= nm1:
            mm = l1
            while mm <= nm1:
                tst = abs(e(mm))
                if tst == 0.0:
                    m = mm
                    break
                if tst <= (sqrt(abs(d(mm))) * sqrt(abs(d(mm + 1)))) * eps:
                    e.set(mm, 0.0)
                    m = mm
                    break
                mm += 1
        l = l1
        lsv = l
        lend = m
        lendsv = lend
        l1 = m + 1
        if lend == l:
            continue
        anorm = dlanst_m(lend - l + 1, d.p(l), e.p(l))
        iscale = 0
        if anorm == 0.0:
            continue
        if anorm > ssfmax:
            iscale = 1
            dlascl_g(anorm, ssfmax, lend - l + 1, 1, d.p(l), n)
            dlascl_g(anorm, ssfmax, lend - l, 1, e.p(l), n)
        elif anorm < ssfmin:
            iscale = 2
            dlascl_g(anorm, ssfmin, lend - l + 1, 1, d.p(l), n)
            dlascl_g(anorm, ssfmin, lend - l, 1, e.p(l), n)
        if abs(d(lend)) < abs(d(l)):
            lend = lsv
            l = lendsv
        if lend > l:
            while True:
                m = lend
                if l != lend:
                    lendm1 = lend - 1
                    mm = l
                    while mm <= lendm1:
                        tst = abs(e(mm)) * abs(e(mm))
                        if tst <= fma(eps2 * abs(d(mm)), abs(d(mm + 1)), safmin):
                            m = mm
                            break
                        mm += 1
                if m < lend:
                    e.set(m, 0.0)
                p = d(l)
                if m == l:
                    d.set(l, p)
                    l += 1
                    if l <= lend:
                        continue
                    break
                if m == l + 1:
                    if icompz > 0:
                        rt1, rt2, c, s = dlaev2(d(l), e(l), d(l + 1))
                        work.set(l, c)
                        work.set(n - 1 + l, s)
                        dlasr(b"R", b"V", b"B", n, 2, work.p(l), work.p(n - 1 + l),
                              z.pm(ldz, 1, l), ldz)  # fmt: skip
                    else:
                        rt1, rt2 = dlae2(d(l), e(l), d(l + 1))
                    d.set(l, rt1)
                    d.set(l + 1, rt2)
                    e.set(l, 0.0)
                    l += 2
                    if l <= lend:
                        continue
                    break
                if jtot == nmaxit:
                    break
                jtot += 1
                g = (d(l + 1) - p) / (2.0 * e(l))
                r = dlapy2(g, _f(1.0))
                g = d(m) - p + (e(l) / (g + sign(r, g)))
                s = _f(1.0)
                c = _f(1.0)
                p = _f(0.0)
                i = m - 1
                while i >= l:
                    f = s * e(i)
                    b = c * e(i)
                    c, s, r = dlartg(g, f)
                    if i != m - 1:
                        e.set(i + 1, r)
                    g = d(i + 1) - p
                    r = fma(d(i) - g, s, 2.0 * c * b)
                    p = s * r
                    d.set(i + 1, g + p)
                    g = fma(c, r, -b)
                    if icompz > 0:
                        work.set(i, c)
                        work.set(n - 1 + i, -s)
                    i -= 1
                if icompz > 0:
                    mm = m - l + 1
                    dlasr(b"R", b"V", b"B", n, mm, work.p(l), work.p(n - 1 + l),
                          z.pm(ldz, 1, l), ldz)  # fmt: skip
                d.set(l, d(l) - p)
                e.set(l, g)
        else:
            while True:
                m = lend
                if l != lend:
                    lendp1 = lend + 1
                    mm = l
                    while mm >= lendp1:
                        tst = abs(e(mm - 1)) * abs(e(mm - 1))
                        if tst <= fma(eps2 * abs(d(mm)), abs(d(mm - 1)), safmin):
                            m = mm
                            break
                        mm -= 1
                if m > lend:
                    e.set(m - 1, 0.0)
                p = d(l)
                if m == l:
                    d.set(l, p)
                    l -= 1
                    if l >= lend:
                        continue
                    break
                if m == l - 1:
                    if icompz > 0:
                        rt1, rt2, c, s = dlaev2(d(l - 1), e(l - 1), d(l))
                        work.set(m, c)
                        work.set(n - 1 + m, s)
                        dlasr(b"R", b"V", b"F", n, 2, work.p(m), work.p(n - 1 + m),
                              z.pm(ldz, 1, l - 1), ldz)  # fmt: skip
                    else:
                        rt1, rt2 = dlae2(d(l - 1), e(l - 1), d(l))
                    d.set(l - 1, rt1)
                    d.set(l, rt2)
                    e.set(l - 1, 0.0)
                    l -= 2
                    if l >= lend:
                        continue
                    break
                if jtot == nmaxit:
                    break
                jtot += 1
                g = (d(l - 1) - p) / (2.0 * e(l - 1))
                r = dlapy2(g, _f(1.0))
                g = d(m) - p + (e(l - 1) / (g + sign(r, g)))
                s = _f(1.0)
                c = _f(1.0)
                p = _f(0.0)
                lm1 = l - 1
                for i in range(m, lm1 + 1):
                    f = s * e(i)
                    b = c * e(i)
                    c, s, r = dlartg(g, f)
                    if i != m:
                        e.set(i - 1, r)
                    g = d(i) - p
                    r = fma(d(i + 1) - g, s, 2.0 * c * b)
                    p = s * r
                    d.set(i, g + p)
                    g = fma(c, r, -b)
                    if icompz > 0:
                        work.set(i, c)
                        work.set(n - 1 + i, s)
                if icompz > 0:
                    mm = l - m + 1
                    dlasr(b"R", b"V", b"F", n, mm, work.p(m), work.p(n - 1 + m),
                          z.pm(ldz, 1, m), ldz)  # fmt: skip
                d.set(l, d(l) - p)
                e.set(lm1, g)
        if iscale == 1:
            dlascl_g(ssfmax, anorm, lendsv - lsv + 1, 1, d.p(lsv), n)
            dlascl_g(ssfmax, anorm, lendsv - lsv, 1, e.p(lsv), n)
        elif iscale == 2:
            dlascl_g(ssfmin, anorm, lendsv - lsv + 1, 1, d.p(lsv), n)
            dlascl_g(ssfmin, anorm, lendsv - lsv, 1, e.p(lsv), n)
        if jtot < nmaxit:
            continue
        for i in range(1, n):
            if e(i) != 0.0:
                info += 1
        return info
    if icompz == 0:
        dlasrt(b"I", n, d)
    else:
        _sort_pairs(n, d, z, ldz)
    return info


def dsterf(n, d: F, e: F) -> int:
    """``DSTERF``: the eigenvalues of the tridiagonal ``(d, e)`` into ``d``
    (ascending), by the root-free QL/QR variant. Returns ``INFO``."""
    info = 0
    if n < 0:
        return -1
    if n <= 1:
        return 0
    eps = EPS
    eps2 = eps * eps
    safmin = SAFMIN
    safmax = 1.0 / safmin
    ssfmax = sqrt(safmax) / 3.0
    ssfmin = sqrt(safmin) / eps2
    nmaxit = n * _MAXIT
    jtot = 0
    l1 = 1
    while True:
        if l1 > n:
            break
        if l1 > 1:
            e.set(l1 - 1, 0.0)
        m = n
        mm = l1
        while mm <= n - 1:
            if abs(e(mm)) <= (sqrt(abs(d(mm))) * sqrt(abs(d(mm + 1)))) * eps:
                e.set(mm, 0.0)
                m = mm
                break
            mm += 1
        l = l1
        lsv = l
        lend = m
        lendsv = lend
        l1 = m + 1
        if lend == l:
            continue
        anorm = dlanst_m(lend - l + 1, d.p(l), e.p(l))
        iscale = 0
        if anorm == 0.0:
            continue
        if anorm > ssfmax:
            iscale = 1
            dlascl_g(anorm, ssfmax, lend - l + 1, 1, d.p(l), n)
            dlascl_g(anorm, ssfmax, lend - l, 1, e.p(l), n)
        elif anorm < ssfmin:
            iscale = 2
            dlascl_g(anorm, ssfmin, lend - l + 1, 1, d.p(l), n)
            dlascl_g(anorm, ssfmin, lend - l, 1, e.p(l), n)
        for i in range(l, lend):
            e.set(i, e(i) * e(i))
        if abs(d(lend)) < abs(d(l)):
            lend = lsv
            l = lendsv
        if lend >= l:
            while True:
                m = lend
                if l != lend:
                    mm = l
                    while mm <= lend - 1:
                        if abs(e(mm)) <= eps2 * abs(d(mm) * d(mm + 1)):
                            m = mm
                            break
                        mm += 1
                if m < lend:
                    e.set(m, 0.0)
                p = d(l)
                if m == l:
                    d.set(l, p)
                    l += 1
                    if l <= lend:
                        continue
                    break
                if m == l + 1:
                    rte = sqrt(e(l))
                    rt1, rt2 = dlae2(d(l), rte, d(l + 1))
                    d.set(l, rt1)
                    d.set(l + 1, rt2)
                    e.set(l, 0.0)
                    l += 2
                    if l <= lend:
                        continue
                    break
                if jtot == nmaxit:
                    break
                jtot += 1
                rte = sqrt(e(l))
                sigma = (d(l + 1) - p) / (2.0 * rte)
                r = dlapy2(sigma, _f(1.0))
                sigma = p - (rte / (sigma + sign(r, sigma)))
                c = _f(1.0)
                s = _f(0.0)
                gamma = d(m) - sigma
                p = gamma * gamma
                i = m - 1
                while i >= l:
                    bb = e(i)
                    r = p + bb
                    if i != m - 1:
                        e.set(i + 1, s * r)
                    oldc = c
                    c = p / r
                    s = bb / r
                    oldgam = gamma
                    alpha = d(i)
                    gamma = fma(c, alpha - sigma, -(s * oldgam))
                    d.set(i + 1, oldgam + (alpha - gamma))
                    p = (gamma * gamma) / c if c != 0.0 else oldc * bb
                    i -= 1
                e.set(l, s * p)
                d.set(l, sigma + gamma)
        else:
            while True:
                m = lend
                mm = l
                while mm >= lend + 1:
                    if abs(e(mm - 1)) <= eps2 * abs(d(mm) * d(mm - 1)):
                        m = mm
                        break
                    mm -= 1
                if m > lend:
                    e.set(m - 1, 0.0)
                p = d(l)
                if m == l:
                    d.set(l, p)
                    l -= 1
                    if l >= lend:
                        continue
                    break
                if m == l - 1:
                    rte = sqrt(e(l - 1))
                    rt1, rt2 = dlae2(d(l), rte, d(l - 1))
                    d.set(l, rt1)
                    d.set(l - 1, rt2)
                    e.set(l - 1, 0.0)
                    l -= 2
                    if l >= lend:
                        continue
                    break
                if jtot == nmaxit:
                    break
                jtot += 1
                rte = sqrt(e(l - 1))
                sigma = (d(l - 1) - p) / (2.0 * rte)
                r = dlapy2(sigma, _f(1.0))
                sigma = p - (rte / (sigma + sign(r, sigma)))
                c = _f(1.0)
                s = _f(0.0)
                gamma = d(m) - sigma
                p = gamma * gamma
                for i in range(m, l):
                    bb = e(i)
                    r = p + bb
                    if i != m:
                        e.set(i - 1, s * r)
                    oldc = c
                    c = p / r
                    s = bb / r
                    oldgam = gamma
                    alpha = d(i + 1)
                    gamma = fma(c, alpha - sigma, -(s * oldgam))
                    d.set(i, oldgam + (alpha - gamma))
                    p = (gamma * gamma) / c if c != 0.0 else oldc * bb
                e.set(l - 1, s * p)
                d.set(l, sigma + gamma)
        if iscale == 1:
            dlascl_g(ssfmax, anorm, lendsv - lsv + 1, 1, d.p(lsv), n)
        if iscale == 2:
            dlascl_g(ssfmin, anorm, lendsv - lsv + 1, 1, d.p(lsv), n)
        if jtot < nmaxit:
            continue
        for i in range(1, n):
            if e(i) != 0.0:
                info += 1
        return info
    dlasrt(b"I", n, d)
    return info


# ---------------------------------------------------------------------------
# stedc.rs: DSTEDC by Cuppen's divide and conquer (DLAED0-DLAED6).

_SMLSIZ = 25
_MAXIT4 = 30
_MAXIT6 = 40


def dstedc(compz, n, d: F, e: F, z: F, ldz, work: F, iwork: I) -> int:
    """``DSTEDC`` for ``compz`` ``'N'`` or ``'I'``: the eigenvalues of the
    tridiagonal ``(d, e)`` into ``d`` (ascending) and, for ``'I'``, its
    eigenvectors into ``z``. Returns ``INFO``."""
    if lsame(compz, b"N"):
        icompz = 0
    elif lsame(compz, b"I"):
        icompz = 2
    else:
        icompz = -1
    if icompz < 0:
        return -1
    if n < 0:
        return -2
    if ldz < 1 or (icompz > 0 and ldz < max(n, 1)):
        return -6
    if n == 0:
        return 0
    if n == 1:
        if icompz != 0:
            z.setm(ldz, 1, 1, 1.0)
        return 0
    if icompz == 0:
        return dsterf(n, d, e)
    if n <= _SMLSIZ:
        return dsteqr(compz, n, d, e, z, ldz, work)
    storez = 1
    dlaset(b"F", n, n, 0.0, 1.0, z, ldz)
    orgnrm = dlanst_m(n, d, e)
    if orgnrm == 0.0:
        return 0
    eps = EPS
    start = 1
    while start <= n:
        finish = start
        while finish < n:
            tiny = eps * sqrt(abs(d(finish))) * sqrt(abs(d(finish + 1)))
            if abs(e(finish)) > tiny:
                finish += 1
            else:
                break
        m = finish - start + 1
        if m == 1:
            start = finish + 1
            continue
        if m > _SMLSIZ:
            orgnrm = dlanst_m(m, d.p(start), e.p(start))
            dlascl_g(orgnrm, 1.0, m, 1, d.p(start), m)
            dlascl_g(orgnrm, 1.0, m - 1, 1, e.p(start), m - 1)
            strtrw = start
            info = _dlaed0(n, m, d.p(start), e.p(start), z.pm(ldz, strtrw, start),
                           ldz, work.p(storez), iwork)  # fmt: skip
            if info != 0:
                return (
                    (info // (m + 1) + start - 1) * (n + 1) + info % (m + 1) + start - 1
                )
            dlascl_g(1.0, orgnrm, m, 1, d.p(start), m)
        else:
            info = dsteqr(b"I", m, d.p(start), e.p(start), z.pm(ldz, start, start),
                          ldz, work)  # fmt: skip
            if info != 0:
                return start * (n + 1) + finish
        start = finish + 1
    _sort_pairs(n, d, z, ldz)
    return 0


def dstedc_lwork(n) -> tuple[int, int]:
    """``(LWORK, LIWORK)`` that ``DSTEDC('I', N, ...)`` asks for."""
    if n <= 1:
        return 1, 1
    if n <= _SMLSIZ:
        return 2 * (n - 1), 1
    return 1 + 4 * n + n * n, 3 + 5 * n


def _dlaed0(_qsiz, n, d: F, e: F, q: F, ldq, work: F, iwork: I) -> int:
    if n == 0:
        return 0
    smlsiz = _SMLSIZ
    iwork.set(1, n)
    subpbs = 1
    while iwork(subpbs) > smlsiz:
        j = subpbs
        while j >= 1:
            iwork.set(2 * j, (iwork(j) + 1) // 2)
            iwork.set(2 * j - 1, iwork(j) // 2)
            j -= 1
        subpbs *= 2
    for j in range(2, subpbs + 1):
        iwork.set(j, iwork(j) + iwork(j - 1))
    spm1 = subpbs - 1
    for i in range(1, spm1 + 1):
        submat = iwork(i) + 1
        smm1 = submat - 1
        d.set(smm1, d(smm1) - abs(e(smm1)))
        d.set(submat, d(submat) - abs(e(smm1)))
    indxq = 4 * n + 3
    for i in range(spm1 + 1):
        if i == 0:
            submat = 1
            matsiz = iwork(1)
        else:
            submat = iwork(i) + 1
            matsiz = iwork(i + 1) - iwork(i)
        info = dsteqr(b"I", matsiz, d.p(submat), e.p(submat),
                      q.pm(ldq, submat, submat), ldq, work)  # fmt: skip
        if info != 0:
            return submat * (n + 1) + submat + matsiz - 1
        k = 1
        for j in range(submat, iwork(i + 1) + 1):
            iwork.set(indxq + j, k)
            k += 1
    while subpbs > 1:
        spm2 = subpbs - 2
        i = 0
        while i <= spm2:
            if i == 0:
                submat = 1
                matsiz = iwork(2)
                msd2 = iwork(1)
            else:
                submat = iwork(i) + 1
                matsiz = iwork(i + 2) - iwork(i)
                msd2 = matsiz // 2
            info = _dlaed1(matsiz, d.p(submat), q.pm(ldq, submat, submat), ldq,
                           iwork.p(indxq + submat), e(submat + msd2 - 1), msd2, work,
                           iwork.p(subpbs + 1))  # fmt: skip
            if info != 0:
                return submat * (n + 1) + submat + matsiz - 1
            iwork.set(i // 2 + 1, iwork(i + 2))
            i += 2
        subpbs //= 2
    for i in range(1, n + 1):
        j = iwork(indxq + i)
        work.set(i, d(j))
        dcopy(n, q.pm(ldq, 1, j), 1, work.p(n * i + 1), 1)
    dcopy(n, work, 1, d, 1)
    dlacpy(b"A", n, n, work.p(n + 1), n, q, ldq)
    return 0


def _dlaed1(n, d: F, q: F, ldq, indxq: I, rho, cutpnt, work: F, iwork: I) -> int:
    if n == 0:
        return 0
    iz = 1
    idlmda = iz + n
    iw = idlmda + n
    iq2 = iw + n
    indx = 1
    indxc = indx + n
    coltyp = indxc + n
    indxp = coltyp + n
    dcopy(cutpnt, q.pm(ldq, cutpnt, 1), ldq, work.p(iz), 1)
    zpp1 = cutpnt + 1
    dcopy(n - cutpnt, q.pm(ldq, zpp1, zpp1), ldq, work.p(iz + cutpnt), 1)
    info, k, rho = _dlaed2(n, cutpnt, d, q, ldq, indxq, rho, work.p(iz),
                           work.p(idlmda), work.p(iw), work.p(iq2), iwork.p(indx),
                           iwork.p(indxc), iwork.p(indxp),
                           iwork.p(coltyp))  # fmt: skip
    if info != 0:
        return info
    if k != 0:
        is_ = (
            (iwork(coltyp) + iwork(coltyp + 1)) * cutpnt
            + (iwork(coltyp + 1) + iwork(coltyp + 2)) * (n - cutpnt)
            + iq2
        )
        info = _dlaed3(k, n, cutpnt, d, q, ldq, rho, work.p(idlmda), work.p(iq2),
                       iwork.p(indxc), iwork.p(coltyp), work.p(iw),
                       work.p(is_))  # fmt: skip
        if info != 0:
            return info
        dlamrg(k, n - k, d, 1, -1, indxq)
    else:
        for i in range(1, n + 1):
            indxq.set(i, i)
    return 0


def _dlaed2(n, n1, d: F, q: F, ldq, indxq: I, rho, z: F, dlambda: F, w: F, q2: F,
            indx: I, indxc: I, indxp: I, coltyp: I):  # fmt: skip
    """``DLAED2``. Returns ``(INFO, K, RHO)``."""
    k = 0
    if n == 0:
        return 0, k, rho
    ctot = [0, 0, 0, 0]
    psm = [0, 0, 0, 0]
    n2 = n - n1
    n1p1 = n1 + 1
    if rho < 0.0:
        dscal(n2, -1.0, z.p(n1p1), 1)
    t = 1.0 / sqrt(_f(2.0))
    dscal(n, t, z, 1)
    rho = abs(2.0 * rho)
    for i in range(n1p1, n + 1):
        indxq.set(i, indxq(i) + n1)
    for i in range(1, n + 1):
        dlambda.set(i, d(indxq(i)))
    dlamrg(n1, n2, dlambda, 1, 1, indxc)
    for i in range(1, n + 1):
        indx.set(i, indxq(indxc(i)))
    imax = idamax(n, z, 1)
    jmax = idamax(n, d, 1)
    eps = EPS
    tol = 8.0 * eps * fmax(abs(d(jmax)), abs(z(imax)))
    if rho * abs(z(imax)) <= tol:
        k = 0
        iq2 = 1
        for j in range(1, n + 1):
            i = indx(j)
            dcopy(n, q.pm(ldq, 1, i), 1, q2.p(iq2), 1)
            dlambda.set(j, d(i))
            iq2 += n
        dlacpy(b"A", n, n, q2, n, q, ldq)
        dcopy(n, dlambda, 1, d, 1)
        return 0, k, rho
    for i in range(1, n1 + 1):
        coltyp.set(i, 1)
    for i in range(n1p1, n + 1):
        coltyp.set(i, 3)
    k = 0
    k2 = n + 1
    pj = 0
    j = 1
    found = False
    while j <= n:
        nj = indx(j)
        if rho * abs(z(nj)) <= tol:
            k2 -= 1
            coltyp.set(nj, 4)
            indxp.set(k2, nj)
            if j == n:
                break
        else:
            pj = nj
            found = True
            break
        j += 1
    if found:
        while True:
            j += 1
            if j > n:
                break
            nj = indx(j)
            if rho * abs(z(nj)) <= tol:
                k2 -= 1
                coltyp.set(nj, 4)
                indxp.set(k2, nj)
            else:
                s = z(pj)
                c = z(nj)
                tau = dlapy2(c, s)
                t = d(nj) - d(pj)
                c = c / tau
                s = -s / tau
                if abs(t * c * s) <= tol:
                    z.set(nj, tau)
                    z.set(pj, 0.0)
                    if coltyp(nj) != coltyp(pj):
                        coltyp.set(nj, 2)
                    coltyp.set(pj, 4)
                    drot(n, q.pm(ldq, 1, pj), 1, q.pm(ldq, 1, nj), 1, c, s)
                    c2 = c * c
                    s2 = s * s
                    t = fma(d(pj), c2, d(nj) * s2)
                    d.set(nj, fma(d(pj), s2, d(nj) * c2))
                    d.set(pj, t)
                    k2 -= 1
                    i = 1
                    while True:
                        if k2 + i <= n:
                            if d(pj) < d(indxp(k2 + i)):
                                indxp.set(k2 + i - 1, indxp(k2 + i))
                                indxp.set(k2 + i, pj)
                                i += 1
                                continue
                            indxp.set(k2 + i - 1, pj)
                        else:
                            indxp.set(k2 + i - 1, pj)
                        break
                    pj = nj
                else:
                    k += 1
                    dlambda.set(k, d(pj))
                    w.set(k, z(pj))
                    indxp.set(k, pj)
                    pj = nj
        k += 1
        dlambda.set(k, d(pj))
        w.set(k, z(pj))
        indxp.set(k, pj)
    for jj in range(1, n + 1):
        ctot[coltyp(jj) - 1] += 1
    psm[0] = 1
    psm[1] = 1 + ctot[0]
    psm[2] = psm[1] + ctot[1]
    psm[3] = psm[2] + ctot[2]
    k = n - ctot[3]
    for jj in range(1, n + 1):
        js = indxp(jj)
        ct = coltyp(js)
        indx.set(psm[ct - 1], js)
        indxc.set(psm[ct - 1], jj)
        psm[ct - 1] += 1
    i = 1
    iq1 = 1
    iq2 = 1 + (ctot[0] + ctot[1]) * n1
    for _ in range(ctot[0]):
        js = indx(i)
        dcopy(n1, q.pm(ldq, 1, js), 1, q2.p(iq1), 1)
        z.set(i, d(js))
        i += 1
        iq1 += n1
    for _ in range(ctot[1]):
        js = indx(i)
        dcopy(n1, q.pm(ldq, 1, js), 1, q2.p(iq1), 1)
        dcopy(n2, q.pm(ldq, n1 + 1, js), 1, q2.p(iq2), 1)
        z.set(i, d(js))
        i += 1
        iq1 += n1
        iq2 += n2
    for _ in range(ctot[2]):
        js = indx(i)
        dcopy(n2, q.pm(ldq, n1 + 1, js), 1, q2.p(iq2), 1)
        z.set(i, d(js))
        i += 1
        iq2 += n2
    iq1 = iq2
    for _ in range(ctot[3]):
        js = indx(i)
        dcopy(n, q.pm(ldq, 1, js), 1, q2.p(iq2), 1)
        iq2 += n
        z.set(i, d(js))
        i += 1
    if k < n:
        dlacpy(b"A", n, ctot[3], q2.p(iq1), n, q.pm(ldq, 1, k + 1), ldq)
        dcopy(n - k, z.p(k + 1), 1, d.p(k + 1), 1)
    for jj in range(1, 5):
        coltyp.set(jj, ctot[jj - 1])
    return 0, k, rho


def _dlaed3(k, n, n1, d: F, q: F, ldq, rho, dlambda: F, q2: F, indx: I, ctot: I,
            w: F, s: F) -> int:  # fmt: skip
    if k == 0:
        return 0
    for j in range(1, k + 1):
        info, dlam = dlaed4(k, j, dlambda, w, q.pm(ldq, 1, j), rho)
        if dlam is not None:
            d.set(j, dlam)
        if info != 0:
            return info
    if k == 1:
        pass
    elif k == 2:
        for j in range(1, k + 1):
            w.set(1, q.m(ldq, 1, j))
            w.set(2, q.m(ldq, 2, j))
            ii = indx(1)
            q.setm(ldq, 1, j, w(ii))
            ii = indx(2)
            q.setm(ldq, 2, j, w(ii))
    else:
        dcopy(k, w, 1, s, 1)
        dcopy(k, q, ldq + 1, w, 1)
        for j in range(1, k + 1):
            for i in range(1, j):
                w.set(i, w(i) * (q.m(ldq, i, j) / (dlambda(i) - dlambda(j))))
            for i in range(j + 1, k + 1):
                w.set(i, w(i) * (q.m(ldq, i, j) / (dlambda(i) - dlambda(j))))
        for i in range(1, k + 1):
            w.set(i, sign(sqrt(-w(i)), s(i)))
        for j in range(1, k + 1):
            for i in range(1, k + 1):
                s.set(i, w(i) / q.m(ldq, i, j))
            temp = dnrm2(k, s, 1)
            for i in range(1, k + 1):
                ii = indx(i)
                q.setm(ldq, i, j, s(ii) / temp)
    n2 = n - n1
    n12 = ctot(1) + ctot(2)
    n23 = ctot(2) + ctot(3)
    dlacpy(b"A", n23, k, q.pm(ldq, ctot(1) + 1, 1), ldq, s, n23)
    iq2 = n1 * n12 + 1
    if n23 != 0:
        dgemm(b"N", b"N", n2, k, n23, 1.0, q2.p(iq2), n2, s, n23, 0.0,
              q.pm(ldq, n1 + 1, 1), ldq)  # fmt: skip
    else:
        dlaset(b"A", n2, k, 0.0, 0.0, q.pm(ldq, n1 + 1, 1), ldq)
    dlacpy(b"A", n12, k, q, ldq, s, n12)
    if n12 != 0:
        dgemm(b"N", b"N", n1, k, n12, 1.0, q2, n1, s, n12, 0.0, q, ldq)
    else:
        dlaset(b"A", n1, k, 0.0, 0.0, q.pm(ldq, 1, 1), ldq)
    return 0


def _psi_dpsi(z: F, delta: F, hi):
    """The forward sums over ``1..hi`` ``DLAED4`` repeats: ``(psi, dpsi,
    |erretm|)``."""
    dpsi = _f(0.0)
    psi = _f(0.0)
    erretm = _f(0.0)
    for j in range(1, hi + 1):
        temp = z(j) / delta(j)
        psi = fma(z(j), temp, psi)
        dpsi = fma(temp, temp, dpsi)
        erretm += psi
    return psi, dpsi, abs(erretm)


def _phi_dphi(z: F, delta: F, n, lo, erretm):
    """The backward sums over ``n..lo`` ``DLAED4`` repeats, adding to
    ``erretm``: ``(phi, dphi, erretm)``."""
    dphi = _f(0.0)
    phi = _f(0.0)
    j = n
    while j >= lo:
        temp = z(j) / delta(j)
        phi = fma(z(j), temp, phi)
        dphi = fma(temp, temp, dphi)
        erretm += phi
        j -= 1
    return phi, dphi, erretm


def dlaed4(n, i, d: F, z: F, delta: F, rho):
    """``DLAED4``: the ``i``-th root of the secular equation, with
    ``delta(j) = d(j) - lambda`` (or the eigenvector for ``n <= 2``).
    Returns ``(INFO, lambda)``, ``lambda`` None where the Fortran leaves
    ``DLAM`` unset."""
    if n == 1:
        dlam = fma(z(1), rho * z(1), d(1))
        delta.set(1, 1.0)
        return 0, dlam
    if n == 2:
        return 0, _dlaed5(i, d, z, delta, rho)
    eps = EPS
    rhoinv = 1.0 / rho
    info = 0
    if i == n:
        ii = n - 1
        niter = 1
        midpt = rho / 2.0
        for j in range(1, n + 1):
            delta.set(j, (d(j) - d(i)) - midpt)
        psi = _f(0.0)
        for j in range(1, n - 1):
            psi += z(j) * z(j) / delta(j)
        c = rhoinv + psi
        w = c + z(ii) * z(ii) / delta(ii) + z(n) * z(n) / delta(n)
        if w <= 0.0:
            temp = z(n - 1) * z(n - 1) / (d(n) - d(n - 1) + rho) + z(n) * z(n) / rho
            if c <= temp:
                tau = rho
            else:
                dl = d(n) - d(n - 1)
                znsq = z(n) * z(n)
                a = fma(-c, dl, z(n - 1) * z(n - 1)) + znsq
                b = znsq * dl
                sq = sqrt(fma(a, a, c * (b * 4.0)))
                if a < 0.0:
                    tau = (2.0 * b) / (sq - a)
                else:
                    tau = (a + sq) / (2.0 * c)
            dltlb = midpt
            dltub = rho
        else:
            dl = d(n) - d(n - 1)
            znsq = z(n) * z(n)
            a = fma(-c, dl, z(n - 1) * z(n - 1)) + znsq
            b = znsq * dl
            sq = sqrt(fma(a, a, c * (b * 4.0)))
            if a < 0.0:
                tau = (2.0 * b) / (sq - a)
            else:
                tau = (a + sq) / (2.0 * c)
            dltlb = _f(0.0)
            dltub = midpt
        for j in range(1, n + 1):
            delta.set(j, (d(j) - d(i)) - tau)
        psi, dpsi, erretm = _psi_dpsi(z, delta, ii)
        temp = z(n) / delta(n)
        phi = z(n) * temp
        dphi = temp * temp
        erretm = fma(
            abs(tau), dpsi + dphi, (fma(-phi - psi, 8.0, erretm) - phi) + rhoinv
        )
        w = (rhoinv + phi) + psi
        if abs(w) <= eps * erretm:
            return info, d(i) + tau
        if w <= 0.0:
            dltlb = fmax(dltlb, tau)
        else:
            dltub = fmin(dltub, tau)
        niter += 1
        c = fma(-dphi, delta(n), fma(-delta(n - 1), dpsi, w))
        dd = delta(n - 1) * delta(n)
        a = fma(-(dpsi + dphi), dd, w * (delta(n - 1) + delta(n)))
        b = dd * w
        if c < 0.0:
            c = abs(c)
        if c == 0.0:
            eta = -w / (dpsi + dphi)
        elif a >= 0.0:
            eta = (a + sqrt(abs(fma(a, a, -(c * (b * 4.0)))))) / (2.0 * c)
        else:
            eta = (2.0 * b) / (a - sqrt(abs(fma(a, a, -(c * (b * 4.0))))))
        if w * eta > 0.0:
            eta = -w / (dpsi + dphi)
        temp = tau + eta
        if temp > dltub or temp < dltlb:
            eta = (dltub - tau) / 2.0 if w < 0.0 else (dltlb - tau) / 2.0
        for j in range(1, n + 1):
            delta.set(j, delta(j) - eta)
        tau += eta
        psi, dpsi, erretm = _psi_dpsi(z, delta, ii)
        temp = z(n) / delta(n)
        phi = z(n) * temp
        dphi = temp * temp
        erretm = fma(
            abs(tau), dpsi + dphi, (fma(-phi - psi, 8.0, erretm) - phi) + rhoinv
        )
        w = (rhoinv + phi) + psi
        for _niter in range(niter + 1, _MAXIT4 + 1):
            if abs(w) <= eps * erretm:
                return info, d(i) + tau
            if w <= 0.0:
                dltlb = fmax(dltlb, tau)
            else:
                dltub = fmin(dltub, tau)
            c = fma(-dphi, delta(n), fma(-delta(n - 1), dpsi, w))
            dd = delta(n - 1) * delta(n)
            a = fma(delta(n - 1) + delta(n), w, -(dd * (dpsi + dphi)))
            b = dd * w
            if a >= 0.0:
                eta = (a + sqrt(abs(fma(a, a, -(c * (b * 4.0)))))) / (2.0 * c)
            else:
                eta = (2.0 * b) / (a - sqrt(abs(fma(a, a, -(c * (b * 4.0))))))
            if w * eta > 0.0:
                eta = -w / (dpsi + dphi)
            temp = tau + eta
            if temp > dltub or temp < dltlb:
                eta = (dltub - tau) / 2.0 if w < 0.0 else (dltlb - tau) / 2.0
            for j in range(1, n + 1):
                delta.set(j, delta(j) - eta)
            tau += eta
            psi, dpsi, erretm = _psi_dpsi(z, delta, ii)
            zn = z(n)
            temp = zn / delta(n)
            dphi = temp * temp
            erretm = fma(abs(tau), dphi + dpsi,
                         fma(-zn, temp, fma(fma(-zn, temp, -psi), 8.0, erretm))
                         + rhoinv)  # fmt: skip
            w = fma(zn, temp, rhoinv) + psi
        return 1, d(i) + tau

    niter = 1
    ip1 = i + 1
    dl = d(ip1) - d(i)
    midpt = dl / 2.0
    for j in range(1, n + 1):
        delta.set(j, (d(j) - d(i)) - midpt)
    psi = _f(0.0)
    for j in range(1, i):
        psi += z(j) * z(j) / delta(j)
    phi = _f(0.0)
    j = n
    while j >= i + 2:
        phi += z(j) * z(j) / delta(j)
        j -= 1
    c = rhoinv + psi + phi
    zisq = z(i) * z(i)
    zip1sq = z(ip1) * z(ip1)
    w = c + zisq / delta(i) + zip1sq / delta(ip1)
    cdel = c * dl
    if w > 0.0:
        orgati = True
        a = cdel + zisq + zip1sq
        b = zisq * dl
        sq = sqrt(abs(fma(a, a, -(c * (b * 4.0)))))
        if a > 0.0:
            tau = (2.0 * b) / (a + sq)
        else:
            tau = (a - sq) / (2.0 * c)
        dltlb = _f(0.0)
        dltub = midpt
    else:
        orgati = False
        a = cdel - zisq - zip1sq
        b = zip1sq * dl
        sq = sqrt(abs(fma(a, a, c * (b * 4.0))))
        if a < 0.0:
            tau = (2.0 * b) / (a - sq)
        else:
            tau = -(a + sq) / (2.0 * c)
        dltlb = -midpt
        dltub = _f(0.0)
    if orgati:
        for j in range(1, n + 1):
            delta.set(j, (d(j) - d(i)) - tau)
    else:
        for j in range(1, n + 1):
            delta.set(j, (d(j) - d(ip1)) - tau)
    ii = i if orgati else i + 1
    iim1 = ii - 1
    iip1 = ii + 1
    psi, dpsi, erretm = _psi_dpsi(z, delta, iim1)
    phi, dphi, erretm = _phi_dphi(z, delta, n, iip1, erretm)
    w = rhoinv + phi + psi
    swtch3 = False
    if orgati:
        if w < 0.0:
            swtch3 = True
    elif w > 0.0:
        swtch3 = True
    if ii == 1 or ii == n:
        swtch3 = False
    temp = z(ii) / delta(ii)
    dw = fma(temp, temp, dpsi + dphi)
    temp = z(ii) * temp
    w += temp
    erretm = fma(abs(tau), dw,
                 fma(abs(temp), 3.0, 2.0 * rhoinv + fma(phi - psi, 8.0, erretm)))  # fmt: skip
    if abs(w) <= eps * erretm:
        return info, (d(i) + tau if orgati else d(ip1) + tau)
    if w <= 0.0:
        dltlb = fmax(dltlb, tau)
    else:
        dltub = fmin(dltub, tau)
    niter += 1
    eta = _f(0.0)
    zz = [_f(0.0)] * 3
    if not swtch3:
        if orgati:
            q_ = z(i) / delta(i)
            c = fma(-(d(i) - d(ip1)), q_ * q_, fma(-dw, delta(ip1), w))
        else:
            q_ = z(ip1) / delta(ip1)
            c = fma(-(d(ip1) - d(i)), q_ * q_, fma(-dw, delta(i), w))
        dd = delta(i) * delta(ip1)
        a = fma(delta(i) + delta(ip1), w, -(dd * dw))
        b = dd * w
        if c == 0.0:
            if a == 0.0:
                if orgati:
                    a = fma(delta(ip1) * delta(ip1), dpsi + dphi, zisq)
                else:
                    a = fma(delta(i) * delta(i), dpsi + dphi, zip1sq)
            eta = b / a
        elif a <= 0.0:
            eta = (a - sqrt(abs(fma(a, a, -(c * (b * 4.0)))))) / (2.0 * c)
        else:
            eta = (2.0 * b) / (a + sqrt(abs(fma(a, a, -(c * (b * 4.0))))))
    else:
        temp = rhoinv + psi + phi
        if orgati:
            temp1 = z(iim1) / delta(iim1)
            temp1 = temp1 * temp1
            c = fma(-(d(iim1) - d(iip1)), temp1, fma(-delta(iip1), dpsi + dphi, temp))
            zz[0] = z(iim1) * z(iim1)
            zz[2] = delta(iip1) * delta(iip1) * ((dpsi - temp1) + dphi)
        else:
            temp1 = z(iip1) / delta(iip1)
            temp1 = temp1 * temp1
            c = fma(-(d(iip1) - d(iim1)), temp1, fma(-delta(iim1), dpsi + dphi, temp))
            zz[0] = delta(iim1) * delta(iim1) * (dpsi + (dphi - temp1))
            zz[2] = z(iip1) * z(iip1)
        zz[1] = z(ii) * z(ii)
        info, eta = _dlaed6(niter, orgati, c, delta.p(iim1), zz, w)
        if info != 0:
            return info, None
    if w * eta >= 0.0:
        eta = -w / dw
    temp = tau + eta
    if temp > dltub or temp < dltlb:
        eta = (dltub - tau) / 2.0 if w < 0.0 else (dltlb - tau) / 2.0
    prew = w
    for j in range(1, n + 1):
        delta.set(j, delta(j) - eta)
    psi, dpsi, erretm = _psi_dpsi(z, delta, iim1)
    phi, dphi, erretm = _phi_dphi(z, delta, n, iip1, erretm)
    temp = z(ii) / delta(ii)
    dw = fma(temp, temp, dpsi + dphi)
    temp = z(ii) * temp
    w = rhoinv + phi + psi + temp
    erretm = fma(abs(tau + eta), dw,
                 fma(abs(temp), 3.0, fma(phi - psi, 8.0, erretm) + 2.0 * rhoinv))  # fmt: skip
    swtch = False
    if orgati:
        if -w > abs(prew) / 10.0:
            swtch = True
    elif w > abs(prew) / 10.0:
        swtch = True
    tau += eta
    for kniter in range(niter + 1, _MAXIT4 + 1):
        if abs(w) <= eps * erretm:
            return info, (d(i) + tau if orgati else d(ip1) + tau)
        if w <= 0.0:
            dltlb = fmax(dltlb, tau)
        else:
            dltub = fmin(dltub, tau)
        if not swtch3:
            if not swtch:
                if orgati:
                    q_ = z(i) / delta(i)
                    c = fma(-(d(i) - d(ip1)), q_ * q_, fma(-dw, delta(ip1), w))
                else:
                    q_ = z(ip1) / delta(ip1)
                    c = fma(-(d(ip1) - d(i)), q_ * q_, fma(-dw, delta(i), w))
            else:
                temp = z(ii) / delta(ii)
                if orgati:
                    dpsi += temp * temp
                else:
                    dphi += temp * temp
                c = fma(-dphi, delta(ip1), fma(-dpsi, delta(i), w))
            dd = delta(i) * delta(ip1)
            a = fma(delta(i) + delta(ip1), w, -(dd * dw))
            b = dd * w
            if c == 0.0:
                if a == 0.0:
                    if not swtch:
                        if orgati:
                            a = fma(z(i), z(i), delta(ip1) * delta(ip1) * (dpsi + dphi))
                        else:
                            a = fma(z(ip1), z(ip1), delta(i) * delta(i) * (dpsi + dphi))
                    else:
                        a = fma(
                            delta(i) * delta(i), dpsi, delta(ip1) * delta(ip1) * dphi
                        )
                eta = b / a
            elif a <= 0.0:
                eta = (a - sqrt(abs(fma(a, a, -(c * (b * 4.0)))))) / (2.0 * c)
            else:
                eta = (2.0 * b) / (a + sqrt(abs(fma(a, a, -(c * (b * 4.0))))))
        else:
            temp = rhoinv + psi + phi
            if swtch:
                c = fma(-dphi, delta(iip1), fma(-dpsi, delta(iim1), temp))
                zz[0] = delta(iim1) * delta(iim1) * dpsi
                zz[2] = delta(iip1) * delta(iip1) * dphi
            elif orgati:
                temp1 = z(iim1) / delta(iim1)
                temp1 = temp1 * temp1
                c = fma(-(d(iim1) - d(iip1)), temp1,
                        fma(-delta(iip1), dpsi + dphi, temp))  # fmt: skip
                zz[0] = z(iim1) * z(iim1)
                zz[2] = delta(iip1) * delta(iip1) * ((dpsi - temp1) + dphi)
            else:
                temp1 = z(iip1) / delta(iip1)
                temp1 = temp1 * temp1
                c = fma(-(d(iip1) - d(iim1)), temp1,
                        fma(-delta(iim1), dpsi + dphi, temp))  # fmt: skip
                zz[0] = delta(iim1) * delta(iim1) * (dpsi + (dphi - temp1))
                zz[2] = z(iip1) * z(iip1)
            info, eta = _dlaed6(kniter, orgati, c, delta.p(iim1), zz, w)
            if info != 0:
                return info, None
        if w * eta >= 0.0:
            eta = -w / dw
        temp = tau + eta
        if temp > dltub or temp < dltlb:
            eta = (dltub - tau) / 2.0 if w < 0.0 else (dltlb - tau) / 2.0
        for j in range(1, n + 1):
            delta.set(j, delta(j) - eta)
        tau += eta
        prew = w
        psi, dpsi, erretm = _psi_dpsi(z, delta, iim1)
        phi, dphi, erretm = _phi_dphi(z, delta, n, iip1, erretm)
        temp = z(ii) / delta(ii)
        dw = fma(temp, temp, dpsi + dphi)
        temp = z(ii) * temp
        w = rhoinv + phi + psi + temp
        erretm = fma(abs(tau), dw,
                     fma(abs(temp), 3.0, fma(phi - psi, 8.0, erretm) + 2.0 * rhoinv))  # fmt: skip
        if w * prew > 0.0 and abs(w) > abs(prew) / 10.0:
            swtch = not swtch
    return 1, (d(i) + tau if orgati else d(ip1) + tau)


def _dlaed5(i, d: F, z: F, delta: F, rho):
    """``DLAED5``: the ``i``-th eigenvalue (and normalized ``delta``) of the
    2-by-2 rank-one update ``diag(d) + rho z z'``."""
    dl = d(2) - d(1)
    z1sq = z(1) * z(1)
    z2sq = z(2) * z(2)
    rz = rho * (z1sq + z2sq)
    if i == 1:
        w = 1.0 + 2.0 * rho * (z2sq - z1sq) / dl
        if w > 0.0:
            b = dl + rz
            c = rho * z(1) * z(1) * dl
            tau = 2.0 * c / (b + sqrt(abs(fma(b, b, -(c * 4.0)))))
            dlam = d(1) + tau
            delta.set(1, -z(1) / tau)
            delta.set(2, z(2) / (dl - tau))
        else:
            b = -dl + rz
            c = rho * z(2) * z(2) * dl
            if b > 0.0:
                tau = -2.0 * c / (b + sqrt(fma(b, b, c * 4.0)))
            else:
                tau = (b - sqrt(fma(b, b, c * 4.0))) / 2.0
            dlam = d(2) + tau
            delta.set(1, -z(1) / (dl + tau))
            delta.set(2, -z(2) / tau)
    else:
        b = -dl + rz
        c = rho * z(2) * z(2) * dl
        if b > 0.0:
            tau = (b + sqrt(fma(b, b, c * 4.0))) / 2.0
        else:
            tau = 2.0 * c / (-b + sqrt(fma(b, b, c * 4.0)))
        dlam = d(2) + tau
        delta.set(1, -z(1) / (dl + tau))
        delta.set(2, -z(2) / tau)
    temp = sqrt(fma(delta(1), delta(1), delta(2) * delta(2)))
    delta.set(1, delta(1) / temp)
    delta.set(2, delta(2) / temp)
    return dlam


def _dlaed6(kniter, orgati, rho, d: F, z, finit):
    """``DLAED6``: one root of the three-pole secular equation. ``z`` is a
    list of three. Returns ``(INFO, TAU)``."""
    info = 0
    lbd, ubd = (d(2), d(3)) if orgati else (d(1), d(2))
    if finit < 0.0:
        lbd = _f(0.0)
    else:
        ubd = _f(0.0)
    niter = 1
    tau = _f(0.0)
    z1, z2, z3 = z[0], z[1], z[2]
    if kniter == 2:
        if orgati:
            c = rho + z1 / fma(-(d(3) - d(2)), 0.5, d(1) - d(2))
            a = fma(d(3) + d(2), c, z2) + z3
            b = fma(z3, d(2), fma(c * d(2), d(3), z2 * d(3)))
        else:
            c = rho + z3 / fma(-(d(1) - d(2)), 0.5, d(3) - d(2))
            a = fma(d(1) + d(2), c, z1) + z2
            b = fma(z2, d(1), fma(d(1) * c, d(2), z1 * d(2)))
        temp = fmax(fmax(abs(a), abs(b)), abs(c))
        a = a / temp
        b = b / temp
        c = c / temp
        if c == 0.0:
            tau = b / a
        elif a <= 0.0:
            tau = (a - sqrt(abs(fma(a, a, -(c * (b * 4.0)))))) / (2.0 * c)
        else:
            tau = 2.0 * b / (a + sqrt(abs(fma(a, a, -(c * (b * 4.0))))))
        if tau < lbd or tau > ubd:
            tau = (lbd + ubd) / 2.0
        if d(1) == tau or d(2) == tau or d(3) == tau:
            tau = _f(0.0)
        else:
            t = tau
            temp = (
                finit
                + t * z1 / (d(1) * (d(1) - t))
                + t * z2 / (d(2) * (d(2) - t))
                + t * z3 / (d(3) * (d(3) - t))
            )
            if temp <= 0.0:
                lbd = t
            else:
                ubd = t
            if abs(finit) <= abs(temp):
                tau = _f(0.0)
    eps = EPS
    small1 = _f(math.ldexp(1.0, int((math.log(SAFMIN) / math.log(2.0)) / 3.0)))
    sminv1 = 1.0 / small1
    small2 = small1 * small1
    sminv2 = sminv1 * sminv1
    if orgati:
        temp = fmin(abs(d(2) - tau), abs(d(3) - tau))
    else:
        temp = fmin(abs(d(1) - tau), abs(d(2) - tau))
    scale = False
    sclinv = _f(0.0)
    if temp <= small1:
        scale = True
        if temp <= small2:
            sclfac = sminv2
            sclinv = small2
        else:
            sclfac = sminv1
            sclinv = small1
        dscale = [d(k + 1) * sclfac for k in range(3)]
        zscale = [z[k] * sclfac for k in range(3)]
        tau *= sclfac
        lbd *= sclfac
        ubd *= sclfac
    else:
        dscale = [d(k + 1) for k in range(3)]
        zscale = [z[k] for k in range(3)]
    fc = _f(0.0)
    df = _f(0.0)
    ddf = _f(0.0)
    for k in range(3):
        temp = 1.0 / (dscale[k] - tau)
        temp1 = zscale[k] * temp
        temp2 = temp1 * temp
        fc += temp1 / dscale[k]
        df += temp2
        ddf = fma(temp, temp2, ddf)
    f = fma(fc, tau, finit)
    done = abs(f) <= 0.0
    if not done:
        if f <= 0.0:
            lbd = tau
        else:
            ubd = tau
        converged = False
        for _niter in range(niter + 1, _MAXIT6 + 1):
            if orgati:
                temp1, temp2 = dscale[1] - tau, dscale[2] - tau
            else:
                temp1, temp2 = dscale[0] - tau, dscale[1] - tau
            t12 = temp1 * temp2
            a = fma(temp1 + temp2, f, -(t12 * df))
            b = t12 * f
            c = fma(t12, ddf, fma(-(temp1 + temp2), df, f))
            temp = fmax(fmax(abs(a), abs(b)), abs(c))
            a = a / temp
            b = b / temp
            c = c / temp
            if c == 0.0:
                eta = b / a
            elif a <= 0.0:
                eta = (a - sqrt(abs(fma(a, a, -(c * (b * 4.0)))))) / (2.0 * c)
            else:
                eta = 2.0 * b / (a + sqrt(abs(fma(a, a, -(c * (b * 4.0))))))
            if f * eta >= 0.0:
                eta = -f / df
            tau += eta
            if tau < lbd or tau > ubd:
                tau = (lbd + ubd) / 2.0
            fc = _f(0.0)
            erretm = _f(0.0)
            df = _f(0.0)
            ddf = _f(0.0)
            hit_pole = False
            for k in range(3):
                if dscale[k] - tau != 0.0:
                    temp = 1.0 / (dscale[k] - tau)
                    temp1 = zscale[k] * temp
                    temp2 = temp1 * temp
                    temp4 = temp1 / dscale[k]
                    fc += temp4
                    erretm += abs(temp4)
                    df += temp2
                    ddf = fma(temp, temp2, ddf)
                else:
                    hit_pole = True
                    break
            if hit_pole:
                converged = True
                break
            f = fma(fc, tau, finit)
            erretm = fma(fma(erretm, abs(tau), abs(finit)), 8.0, df * abs(tau))
            if abs(f) <= 4.0 * eps * erretm or (ubd - lbd) <= 4.0 * eps * abs(tau):
                converged = True
                break
            if f <= 0.0:
                lbd = tau
            else:
                ubd = tau
        if not converged:
            info = 1
    if scale:
        tau *= sclinv
    return info, tau


# ---------------------------------------------------------------------------
# stemr.rs: DSTEMR for RANGE = 'A' (DLARRR, DLARRA, DLARRC, DLARRK, DLARRE,
# DLARRJ, DLARNV).


def _as_i32(x) -> int:
    """Rust's ``f64 as i32``: toward zero, saturating, NaN to 0."""
    if math.isnan(x):
        return 0
    if x >= 2147483647.0:
        return 2147483647
    if x <= -2147483648.0:
        return -2147483648
    return int(x)


def _dlarrr(n, d: F, e: F) -> int:
    relcond = 0.999
    if n <= 0:
        return 0
    smlnum = SAFMIN / PREC
    rmin = sqrt(smlnum)
    yesrel = True
    offdig = _f(0.0)
    tmp = sqrt(abs(d(1)))
    if tmp < rmin:
        yesrel = False
    if yesrel:
        for i in range(2, n + 1):
            tmp2 = sqrt(abs(d(i)))
            if tmp2 < rmin:
                yesrel = False
            if not yesrel:
                break
            offdig2 = abs(e(i - 1)) / (tmp * tmp2)
            if offdig + offdig2 >= relcond:
                yesrel = False
            if not yesrel:
                break
            tmp = tmp2
            offdig = offdig2
    return 0 if yesrel else 1


def _dlarra(n, d: F, e: F, e2: F, spltol, tnrm, isplit: I) -> int:
    nsplit = 1
    if n <= 0:
        return nsplit
    if spltol < 0.0:
        tmp1 = abs(spltol) * tnrm
        for i in range(1, n):
            if abs(e(i)) <= tmp1:
                e.set(i, 0.0)
                e2.set(i, 0.0)
                isplit.set(nsplit, i)
                nsplit += 1
    else:
        for i in range(1, n):
            if abs(e(i)) <= spltol * sqrt(abs(d(i))) * sqrt(abs(d(i + 1))):
                e.set(i, 0.0)
                e2.set(i, 0.0)
                isplit.set(nsplit, i)
                nsplit += 1
    isplit.set(nsplit, n)
    return nsplit


def _dlarrc(jobt, n, vl, vu, d: F, e: F):
    """``DLARRC``: ``(eigcnt, lcnt, rcnt)``."""
    lcnt = 0
    rcnt = 0
    if n <= 0:
        return 0, 0, 0
    if jobt in (b"T", b"t"):
        lpivot = d(1) - vl
        rpivot = d(1) - vu
        if lpivot <= 0.0:
            lcnt += 1
        if rpivot <= 0.0:
            rcnt += 1
        for i in range(1, n):
            tmp = e(i) * e(i)
            lpivot = (d(i + 1) - vl) - tmp / lpivot
            rpivot = (d(i + 1) - vu) - tmp / rpivot
            if lpivot <= 0.0:
                lcnt += 1
            if rpivot <= 0.0:
                rcnt += 1
    else:
        sl = -vl
        su = -vu
        for i in range(1, n):
            lpivot = d(i) + sl
            rpivot = d(i) + su
            if lpivot <= 0.0:
                lcnt += 1
            if rpivot <= 0.0:
                rcnt += 1
            tmp = e(i) * d(i) * e(i)
            tmp2 = tmp / lpivot
            sl = tmp - vl if tmp2 == 0.0 else fma(sl, tmp2, -vl)
            tmp2 = tmp / rpivot
            su = tmp - vu if tmp2 == 0.0 else fma(su, tmp2, -vu)
        lpivot = d(n) + sl
        rpivot = d(n) + su
        if lpivot <= 0.0:
            lcnt += 1
        if rpivot <= 0.0:
            rcnt += 1
    return rcnt - lcnt, lcnt, rcnt


def _dlarrk(n, iw, gl, gu, d: F, e2: F, pivmin, reltol):
    """``DLARRK``: ``(w, werr, info)``."""
    fudge = 2.0
    if n <= 0:
        return _f(0.0), _f(0.0), 0
    eps = PREC
    tnorm = fmax(abs(gl), abs(gu))
    rtoli = reltol
    atoli = fudge * 2.0 * pivmin
    itmax = _as_i32((math.log(tnorm + pivmin) - math.log(pivmin)) / math.log(2.0)) + 2
    info = -1
    t = (fudge * tnorm) * eps
    left = fma(-t, float(n), gl) - atoli
    right = atoli + fma(t, float(n), gu)
    it = 0
    while True:
        tmp1 = abs(right - left)
        tmp2 = fmax(abs(right), abs(left))
        if tmp1 < fmax(fmax(atoli, pivmin), rtoli * tmp2):
            info = 0
            break
        if it > itmax:
            break
        it += 1
        mid = 0.5 * (left + right)
        negcnt = 0
        tmp1 = d(1) - mid
        if abs(tmp1) < pivmin:
            tmp1 = -pivmin
        if tmp1 <= 0.0:
            negcnt += 1
        for i in range(2, n + 1):
            tmp1 = d(i) - e2(i - 1) / tmp1 - mid
            if abs(tmp1) < pivmin:
                tmp1 = -pivmin
            if tmp1 <= 0.0:
                negcnt += 1
        if negcnt >= iw:
            right = mid
        else:
            left = mid
    return 0.5 * (left + right), 0.5 * abs(right - left), info


_MM = (
    (494, 322, 2508, 2549),
    (2637, 789, 3754, 1145),
    (255, 1440, 1766, 2253),
    (2008, 752, 3572, 305),
    (1253, 2859, 2893, 3301),
    (3344, 123, 307, 1065),
    (4084, 1848, 1297, 3133),
    (1739, 643, 3966, 2913),
    (3143, 2405, 758, 3285),
    (3468, 2638, 2598, 1241),
    (688, 2344, 3406, 1197),
    (1657, 46, 2922, 3729),
    (1238, 3814, 1038, 2501),
    (3166, 913, 2934, 1673),
    (1292, 3649, 2091, 541),
    (3422, 339, 2451, 2753),
    (1270, 3808, 1580, 949),
    (2016, 822, 1958, 2361),
    (154, 2832, 2055, 1165),
    (2862, 3078, 1507, 4081),
    (697, 3633, 1078, 2725),
    (1706, 2970, 3273, 3305),
    (491, 637, 17, 3069),
    (931, 2249, 854, 3617),
    (1444, 2081, 2916, 3733),
    (444, 4019, 3971, 409),
    (3577, 1478, 2889, 2157),
    (3944, 242, 3831, 1361),
    (2184, 481, 2621, 3973),
    (1661, 2075, 1541, 1865),
    (3482, 4058, 893, 2525),
    (657, 622, 736, 1409),
    (3023, 3376, 3992, 3445),
    (3618, 812, 787, 3577),
    (1267, 234, 2125, 77),
    (1828, 641, 2364, 3761),
    (164, 4005, 2460, 2149),
    (3798, 1122, 257, 1449),
    (3087, 3135, 1574, 3005),
    (2400, 2640, 3912, 225),
    (2870, 2302, 1216, 85),
    (3876, 40, 3248, 3673),
    (1905, 1832, 3401, 3117),
    (1593, 2247, 2124, 3089),
    (1797, 2034, 2762, 1349),
    (1234, 2637, 149, 2057),
    (3460, 1287, 2245, 413),
    (328, 1691, 166, 65),
    (2861, 496, 466, 1845),
    (1950, 1597, 4018, 697),
    (617, 2394, 1399, 3085),
    (2070, 2584, 190, 3441),
    (3331, 1843, 2879, 1573),
    (769, 336, 153, 3689),
    (1558, 1472, 2320, 2941),
    (2412, 2407, 18, 929),
    (2800, 433, 712, 533),
    (189, 2096, 2159, 2841),
    (287, 1761, 2318, 4077),
    (2045, 2810, 2091, 721),
    (1227, 566, 3443, 2821),
    (2838, 442, 1510, 2249),
    (209, 41, 449, 2397),
    (2770, 1238, 1956, 2817),
    (3654, 1086, 2201, 245),
    (3993, 603, 3137, 1913),
    (192, 840, 3399, 1997),
    (2253, 3168, 1321, 3121),
    (3491, 1499, 2271, 997),
    (2889, 1084, 3667, 1833),
    (2857, 3438, 2703, 2877),
    (2094, 2408, 629, 1633),
    (1818, 1589, 2365, 981),
    (688, 2391, 2431, 2009),
    (1407, 288, 1113, 941),
    (634, 26, 3922, 2449),
    (3231, 512, 2554, 197),
    (815, 1456, 184, 2441),
    (3524, 171, 2099, 285),
    (1914, 1677, 3228, 1473),
    (516, 2657, 4012, 2741),
    (164, 2270, 1921, 3129),
    (303, 2587, 3452, 909),
    (2144, 2961, 3901, 2801),
    (3480, 1970, 572, 421),
    (119, 1817, 3309, 4073),
    (3357, 676, 3171, 2813),
    (837, 1410, 817, 2337),
    (2826, 3723, 3039, 1429),
    (2332, 2803, 1696, 1177),
    (2089, 3185, 1256, 1901),
    (3780, 184, 3715, 81),
    (1700, 663, 2077, 1669),
    (3712, 499, 3019, 2633),
    (150, 3784, 1497, 2269),
    (2000, 1631, 1101, 129),
    (3375, 1925, 717, 1141),
    (1621, 3912, 51, 249),
    (3090, 1398, 981, 3917),
    (3765, 1349, 1978, 2481),
    (1149, 1441, 1813, 3941),
    (3146, 2224, 3881, 2217),
    (33, 2411, 76, 2749),
    (3082, 1907, 3846, 3041),
    (2741, 3192, 3694, 1877),
    (359, 2786, 1682, 345),
    (3316, 382, 124, 2861),
    (1749, 37, 1660, 1809),
    (185, 759, 3997, 3141),
    (2784, 2948, 479, 2825),
    (2202, 1862, 1141, 157),
    (2199, 3802, 886, 2881),
    (1364, 2423, 3514, 3637),
    (1244, 2051, 1301, 1465),
    (2020, 2295, 3604, 2829),
    (3160, 1332, 1888, 2161),
    (2785, 1832, 1836, 3365),
    (2772, 2405, 1990, 361),
    (1217, 3638, 2058, 2685),
    (1822, 3661, 692, 3745),
    (1245, 327, 1194, 2325),
    (2252, 3660, 20, 3609),
    (3904, 716, 3285, 3821),
    (2774, 1842, 2046, 3537),
    (997, 3987, 2107, 517),
    (2573, 1368, 3508, 3017),
    (1148, 1848, 3525, 2141),
    (545, 2366, 3801, 1537),
)


def _dlaruv(iseed: list, n, x: F) -> None:
    """``DLARUV``: ``n <= 128`` uniform (0, 1) numbers from the 48-bit
    multiplicative congruential generator, ``iseed`` advanced in place."""
    ipw2 = 4096
    r = 1.0 / ipw2
    if n < 1:
        return
    i1, i2, i3, i4 = iseed
    it1 = it2 = it3 = it4 = 0
    for i in range(1, min(n, 128) + 1):
        mm = _MM[i - 1]
        while True:
            it4 = i4 * mm[3]
            it3 = it4 // ipw2
            it4 -= ipw2 * it3
            it3 = it3 + i3 * mm[3] + i4 * mm[2]
            it2 = it3 // ipw2
            it3 -= ipw2 * it2
            it2 = it2 + i2 * mm[3] + i3 * mm[2] + i4 * mm[1]
            it1 = it2 // ipw2
            it2 -= ipw2 * it1
            it1 = it1 + i1 * mm[3] + i2 * mm[2] + i3 * mm[1] + i4 * mm[0]
            it1 %= ipw2
            t = fma(float(it4), r, float(it3))
            t = fma(t, r, float(it2))
            x.set(i, fma(t, r, float(it1)) * r)
            if x(i) == 1.0:
                i1 += 2
                i2 += 2
                i3 += 2
                i4 += 2
                continue
            break
    iseed[:] = [it1, it2, it3, it4]


def dlarnv2(iseed: list, n, x: F) -> None:
    """``DLARNV`` with ``IDIST = 2``: ``n`` uniform (-1, 1) numbers."""
    lv = 128
    u = np.zeros(lv)
    iv = 1
    while iv <= n:
        il = min(lv // 2, n - iv + 1)
        _dlaruv(iseed, il, F(u))
        for i in range(1, il + 1):
            x.set(iv + i - 1, fma(u[i - 1], 2.0, -1.0))
        iv += lv // 2


def _dlarre_all(n, d: F, e: F, e2: F, spltol, isplit: I, w: F, werr: F, wgap: F,
                iblock: I, indexw: I, gers: F, work: F) -> dict:  # fmt: skip
    """``DLARRE`` for ``RANGE = 'A'``: returns ``vl``, ``vu``, ``nsplit``,
    ``m``, ``pivmin`` and ``info``."""
    hndrd = 100.0
    pert = 8.0
    fourth = 0.25
    maxgrowth = 64.0
    fudge = 2.0
    maxtry = 6
    out = {
        "vl": _f(0.0),
        "vu": _f(0.0),
        "nsplit": 0,
        "m": 0,
        "pivmin": _f(0.0),
        "info": 0,
    }
    if n <= 0:
        return out
    safmin = SAFMIN
    eps = PREC
    rtl = sqrt(eps)
    if n == 1:
        out["m"] = 1
        w.set(1, d(1))
        werr.set(1, 0.0)
        wgap.set(1, 0.0)
        iblock.set(1, 1)
        indexw.set(1, 1)
        gers.set(1, d(1))
        gers.set(2, d(1))
        e.set(1, 0.0)
        return out
    gl = d(1)
    gu = d(1)
    eold = _f(0.0)
    emax = _f(0.0)
    e.set(n, 0.0)
    for i in range(1, n + 1):
        werr.set(i, 0.0)
        wgap.set(i, 0.0)
        eabs = abs(e(i))
        if eabs >= emax:  # noqa: PLR1730 - a NaN keeps emax, as max() would not
            emax = eabs
        tmp1 = eabs + eold
        gers.set(2 * i - 1, d(i) - tmp1)
        gl = fmin(gl, gers(2 * i - 1))
        gers.set(2 * i, d(i) + tmp1)
        gu = fmax(gu, gers(2 * i))
        eold = eabs
    pivmin = safmin * fmax(1.0, emax * emax)
    out["pivmin"] = pivmin
    spdiam = gu - gl
    nsplit = _dlarra(n, d, e, e2, spltol, spdiam, isplit)
    out["nsplit"] = nsplit
    vl = gl
    vu = gu
    out["vl"] = vl
    out["vu"] = vu
    m = 0
    ibegin = 1
    wbegin = 1
    for jblk in range(1, nsplit + 1):
        iend = isplit(jblk)
        in_ = iend - ibegin + 1
        if in_ == 1:
            m += 1
            w.set(m, d(ibegin))
            werr.set(m, 0.0)
            wgap.set(m, 0.0)
            iblock.set(m, jblk)
            indexw.set(m, 1)
            wbegin += 1
            e.set(iend, 0.0)
            ibegin = iend + 1
            continue
        e.set(iend, 0.0)
        gl = d(ibegin)
        gu = d(ibegin)
        for i in range(ibegin, iend + 1):
            gl = fmin(gers(2 * i - 1), gl)
            gu = fmax(gers(2 * i), gu)
        tmp, tmp1, iinfo = _dlarrk(
            in_, 1, gl, gu, d.p(ibegin), e2.p(ibegin), pivmin, rtl
        )
        if iinfo != 0:
            out["info"] = -1
            return out
        x = tmp - tmp1
        isleft = fmax(fma(-(eps * hndrd), abs(x), x), gl)
        tmp, tmp1, iinfo = _dlarrk(
            in_, in_, gl, gu, d.p(ibegin), e2.p(ibegin), pivmin, rtl
        )
        if iinfo != 0:
            out["info"] = -1
            return out
        x = tmp + tmp1
        isrght = fmin(fma(abs(x), eps * hndrd, x), gu)
        spdiam = isrght - isleft
        usedqd = True
        indl = 1
        indu = in_
        mb = in_
        wend = wbegin + mb - 1
        s1 = fma(spdiam, fourth, isleft)
        s2 = fma(-spdiam, fourth, isrght)
        cnt1 = cnt2 = 0
        if mb > 1:
            _cnt, cnt1, cnt2 = _dlarrc(b"T", in_, s1, s2, d.p(ibegin), e.p(ibegin))
        if mb == 1:
            sigma = gl
            sgndef = 1.0
        elif cnt1 - indl >= indu - cnt2:
            sigma = fmax(isleft, gl)
            sgndef = 1.0
        else:
            sigma = fmin(isrght, gu)
            sgndef = -1.0
        tau = fma(spdiam * eps, float(n), 2.0 * pivmin)
        tau = fmax(tau, 2.0 * eps * abs(sigma))
        found = False
        for idum in range(1, maxtry + 1):
            dpivot = d(ibegin) - sigma
            work.set(1, dpivot)
            dmax = abs(work(1))
            j = ibegin
            for i in range(1, in_):
                work.set(2 * in_ + i, 1.0 / work(i))
                tmp = e(j) * work(2 * in_ + i)
                work.set(in_ + i, tmp)
                dpivot = fma(-e(j), tmp, d(j + 1) - sigma)
                work.set(i + 1, dpivot)
                dmax = fmax(dmax, abs(dpivot))
                j += 1
            norep = dmax > maxgrowth * spdiam
            if usedqd and not norep:
                for i in range(1, in_ + 1):
                    if sgndef * work(i) < 0.0:
                        norep = True
            if norep:
                if idum == maxtry - 1:
                    if sgndef == 1.0:
                        sigma = gl - fudge * spdiam * eps * n - fudge * 2.0 * pivmin
                    else:
                        sigma = gu + fudge * spdiam * eps * n + fudge * 2.0 * pivmin
                else:
                    sigma = fma(-sgndef, tau, sigma)
                    tau *= 2.0
            else:
                found = True
                break
        if not found:
            out["info"] = 2
            return out
        e.set(iend, sigma)
        dcopy(in_, work, 1, d.p(ibegin), 1)
        dcopy(in_ - 1, work.p(in_ + 1), 1, e.p(ibegin), 1)
        if mb > 1:
            iseed = [1, 1, 1, 1]
            dlarnv2(iseed, 2 * in_ - 1, work)
            for i in range(1, in_):
                d.set(ibegin + i - 1, d(ibegin + i - 1) * fma(eps * pert, work(i), 1.0))
                e.set(
                    ibegin + i - 1,
                    e(ibegin + i - 1) * fma(eps * pert, work(in_ + i), 1.0),
                )
            d.set(iend, d(iend) * fma(eps * 4.0, work(in_), 1.0))
        rtol = _f(math.log(float(in_))) * 4.0 * eps
        j = ibegin
        for i in range(1, in_):
            work.set(2 * i - 1, abs(d(j)))
            work.set(2 * i, e(j) * e(j) * work(2 * i - 1))
            j += 1
        work.set(2 * in_ - 1, abs(d(iend)))
        work.set(2 * in_, 0.0)
        iinfo = dlasq2(in_, work)
        if iinfo != 0:
            out["info"] = -5
            return out
        for i in range(1, in_ + 1):
            if work(i) < 0.0:
                out["info"] = -6
                return out
        if sgndef > 0.0:
            for i in range(indl, indu + 1):
                m += 1
                w.set(m, work(in_ - i + 1))
                iblock.set(m, jblk)
                indexw.set(m, i)
        else:
            for i in range(indl, indu + 1):
                m += 1
                w.set(m, -work(i))
                iblock.set(m, jblk)
                indexw.set(m, i)
        for i in range(m - mb + 1, m + 1):
            werr.set(i, rtol * abs(w(i)))
        for i in range(m - mb + 1, m):
            wgap.set(i, fmax(0.0, w(i + 1) - werr(i + 1) - (w(i) + werr(i))))
        wgap.set(m, fmax(0.0, (vu - sigma) - (w(m) + werr(m))))
        ibegin = iend + 1
        wbegin = wend + 1
    out["m"] = m
    return out


def _sturm_neg(n, d: F, e2: F, s) -> int:
    """``DLARRJ``'s count of negative pivots of ``T - s I``."""
    cnt = 0
    dplus = d(1) - s
    if dplus < 0.0:
        cnt += 1
    for j in range(2, n + 1):
        dplus = d(j) - s - e2(j - 1) / dplus
        if dplus < 0.0:
            cnt += 1
    return cnt


def _dlarrj(n, d: F, e2: F, ifirst, ilast, rtol, offset, w: F, werr: F, work: F,
            iwork: I, pivmin, spdiam) -> None:  # fmt: skip
    if n <= 0:
        return
    maxitr = _as_i32((math.log(spdiam + pivmin) - math.log(pivmin)) / math.log(2.0)) + 2
    i1 = ifirst
    i2 = ilast
    nint = 0
    prev = 0
    for i in range(i1, i2 + 1):
        k = 2 * i
        ii = i - offset
        left = w(ii) - werr(ii)
        mid = w(ii)
        right = w(ii) + werr(ii)
        width = right - mid
        tmp = fmax(abs(left), abs(right))
        if width < rtol * tmp:
            iwork.set(k - 1, -1)
            if i == i1 and i < i2:
                i1 = i + 1
            if prev >= i1 and i <= i2:
                iwork.set(2 * prev - 1, i + 1)
        else:
            prev = i
            fac = _f(1.0)
            while True:
                cnt = _sturm_neg(n, d, e2, left)
                if cnt > i - 1:
                    left = fma(-werr(ii), fac, left)
                    fac *= 2.0
                else:
                    break
            fac = _f(1.0)
            while True:
                cnt = _sturm_neg(n, d, e2, right)
                if cnt < i:
                    right = fma(werr(ii), fac, right)
                    fac *= 2.0
                else:
                    break
            nint += 1
            iwork.set(k - 1, i + 1)
            iwork.set(k, cnt)
        work.set(k - 1, left)
        work.set(k, right)
    savi1 = i1
    it = 0
    while True:
        prev = i1 - 1
        i = i1
        olnint = nint
        for _p in range(olnint):
            k = 2 * i
            nxt = iwork(k - 1)
            left = work(k - 1)
            right = work(k)
            mid = 0.5 * (left + right)
            width = right - mid
            tmp = fmax(abs(left), abs(right))
            if width < rtol * tmp or it == maxitr:
                nint -= 1
                iwork.set(k - 1, 0)
                if i1 == i:
                    i1 = nxt
                elif prev >= i1:
                    iwork.set(2 * prev - 1, nxt)
                i = nxt
                continue
            prev = i
            cnt = _sturm_neg(n, d, e2, mid)
            if cnt <= i - 1:
                work.set(k - 1, mid)
            else:
                work.set(k, mid)
            i = nxt
        it += 1
        if not (nint > 0 and it <= maxitr):
            break
    for i in range(savi1, ilast + 1):
        k = 2 * i
        ii = i - offset
        if iwork(k - 1) == 0:
            w.set(ii, 0.5 * (work(k - 1) + work(k)))
            werr.set(ii, work(k) - w(ii))


def _set_isuppz(isuppz: I, m, cs, sn) -> None:
    if sn != 0.0:
        if cs != 0.0:
            isuppz.set(2 * m - 1, 1)
            isuppz.set(2 * m, 2)
        else:
            isuppz.set(2 * m - 1, 1)
            isuppz.set(2 * m, 1)
    else:
        isuppz.set(2 * m - 1, 2)
        isuppz.set(2 * m, 2)


def dstemr_all(wantz, n, d: F, e: F, w: F, z: F, ldz, isuppz: I, tryrac: list,
               work: F, iwork: I):  # fmt: skip
    """``DSTEMR`` with ``RANGE = 'A'``. ``tryrac`` is a one-element list,
    updated as LAPACK updates it. Returns ``(M, INFO)``."""
    minrgp = 1.0e-3
    m = 0
    if n == 0:
        return 0, 0
    safmin = SAFMIN
    eps = PREC
    smlnum = safmin / eps
    bignum = 1.0 / smlnum
    rmin = sqrt(smlnum)
    rmax = fmin(sqrt(bignum), 1.0 / sqrt(sqrt(safmin)))
    if n == 1:
        w.set(1, d(1))
        if wantz:
            z.setm(ldz, 1, 1, 1.0)
            isuppz.set(1, 1)
            isuppz.set(2, 1)
        return 1, 0
    nsplit = 0
    if n == 2:
        if not wantz:
            r1, r2 = dlae2(d(1), e(1), d(2))
            cs = sn = _f(0.0)
        else:
            r1, r2, cs, sn = dlaev2(d(1), e(1), d(2))
        laeswap = False
        if r1 < r2:
            e.set(2, r1)
            r1 = r2
            r2 = e(2)
            laeswap = True
        m += 1
        w.set(m, r2)
        if wantz:
            if laeswap:
                z.setm(ldz, 1, m, cs)
                z.setm(ldz, 2, m, sn)
            else:
                z.setm(ldz, 1, m, -sn)
                z.setm(ldz, 2, m, cs)
            _set_isuppz(isuppz, m, cs, sn)
        m += 1
        w.set(m, r1)
        if wantz:
            if laeswap:
                z.setm(ldz, 1, m, -sn)
                z.setm(ldz, 2, m, cs)
            else:
                z.setm(ldz, 1, m, cs)
                z.setm(ldz, 2, m, sn)
            _set_isuppz(isuppz, m, cs, sn)
    else:
        indgrs = 1
        inderr = 2 * n + 1
        indgp = 3 * n + 1
        indd = 4 * n + 1
        inde2 = 5 * n + 1
        indwrk = 6 * n + 1
        iinspl = 1
        iindbl = n + 1
        iindw = 2 * n + 1
        iindwk = 3 * n + 1
        scale = _f(1.0)
        tnrm = dlanst_m(n, d, e)
        if tnrm > 0.0 and tnrm < rmin:
            scale = rmin / tnrm
        elif tnrm > rmax:
            scale = rmax / tnrm
        if scale != 1.0:
            dscal(n, scale, d, 1)
            dscal(n - 1, scale, e, 1)
            tnrm *= scale
        iinfo = _dlarrr(n, d, e) if tryrac[0] else -1
        if iinfo == 0:
            thresh = eps
        else:
            thresh = -eps
            tryrac[0] = False
        if tryrac[0]:
            dcopy(n, d, 1, work.p(indd), 1)
        for j in range(1, n):
            work.set(inde2 + j - 1, e(j) * e(j))
        if not wantz:
            rtol1 = rtol2 = 4.0 * eps
        else:
            rtol1 = sqrt(eps)
            rtol2 = fmax(sqrt(eps) * 5.0e-3, 4.0 * eps)
        rr = _dlarre_all(n, d, e, work.p(inde2), thresh, iwork.p(iinspl), w,
                         work.p(inderr), work.p(indgp), iwork.p(iindbl),
                         iwork.p(iindw), work.p(indgrs), work.p(indwrk))  # fmt: skip
        if rr["info"] != 0:
            return rr["m"], 10 + abs(rr["info"])
        m = rr["m"]
        nsplit = rr["nsplit"]
        pivmin = rr["pivmin"]
        wl, wu = rr["vl"], rr["vu"]
        if wantz:
            iinfo = dlarrv(n, wl, wu, d, e, pivmin, iwork.p(iinspl), m, 1, m, minrgp,
                           rtol1, rtol2, w, work.p(inderr), work.p(indgp),
                           iwork.p(iindbl), iwork.p(iindw), work.p(indgrs), z, ldz,
                           isuppz, work.p(indwrk), iwork.p(iindwk))  # fmt: skip
            if iinfo != 0:
                return m, 20 + abs(iinfo)
        else:
            for j in range(1, m + 1):
                itmp = iwork(iindbl + j - 1)
                w.set(j, w(j) + e(iwork(iinspl + itmp - 1)))
        if tryrac[0]:
            ibegin = 1
            wbegin = 1
            for jblk in range(1, iwork(iindbl + m - 1) + 1):
                iend = iwork(iinspl + jblk - 1)
                in_ = iend - ibegin + 1
                wend = wbegin - 1
                while wend < m and iwork(iindbl + wend) == jblk:
                    wend += 1
                if wend < wbegin:
                    ibegin = iend + 1
                    continue
                offset = iwork(iindw + wbegin - 1) - 1
                ifirst = iwork(iindw + wbegin - 1)
                ilast = iwork(iindw + wend - 1)
                _dlarrj(in_, work.p(indd + ibegin - 1), work.p(inde2 + ibegin - 1),
                        ifirst, ilast, 4.0 * eps, offset, w.p(wbegin),
                        work.p(inderr + wbegin - 1), work.p(indwrk), iwork.p(iindwk),
                        pivmin, tnrm)  # fmt: skip
                ibegin = iend + 1
                wbegin = wend + 1
        if scale != 1.0:
            dscal(m, 1.0 / scale, w, 1)
    if nsplit > 1 or n == 2:
        if not wantz:
            dlasrt(b"I", m, w)
        else:
            for j in range(1, m):
                i = 0
                tmp = w(j)
                for jj in range(j + 1, m + 1):
                    if w(jj) < tmp:
                        i = jj
                        tmp = w(jj)
                if i != 0:
                    w.set(i, w(j))
                    w.set(j, tmp)
                    dswap(n, z.pm(ldz, 1, i), 1, z.pm(ldz, 1, j), 1)
                    itmp = isuppz(2 * i - 1)
                    isuppz.set(2 * i - 1, isuppz(2 * j - 1))
                    isuppz.set(2 * j - 1, itmp)
                    itmp = isuppz(2 * i)
                    isuppz.set(2 * i, isuppz(2 * j))
                    isuppz.set(2 * j, itmp)
    return m, 0


# ---------------------------------------------------------------------------
# larrv.rs: DLARRV (DLANEG, DLARRB, DLAR1V, DLARRF).


def _dlaneg(n, d: F, lld: F, sigma, _pivmin, r) -> int:
    """``DLANEG``: the Sturm count of ``L D L' - sigma I`` twisted at
    ``r``."""
    blklen = 128
    negcnt = 0
    t = -sigma
    bj = 1
    while bj <= r - 1:
        neg1 = 0
        bsav = t
        hi = min(bj + blklen - 1, r - 1)
        for j in range(bj, hi + 1):
            dplus = d(j) + t
            if dplus < 0.0:
                neg1 += 1
            tmp = t / dplus
            t = fma(tmp, lld(j), -sigma)
        if math.isnan(t):
            neg1 = 0
            t = bsav
            for j in range(bj, hi + 1):
                dplus = d(j) + t
                if dplus < 0.0:
                    neg1 += 1
                tmp = t / dplus
                if math.isnan(tmp):
                    tmp = _f(1.0)
                t = fma(tmp, lld(j), -sigma)
        negcnt += neg1
        bj += blklen
    p = d(n) - sigma
    bj = n - 1
    while bj >= r:
        neg2 = 0
        bsav = p
        lo = max(bj - blklen + 1, r)
        j = bj
        while j >= lo:
            dminus = lld(j) + p
            if dminus < 0.0:
                neg2 += 1
            tmp = p / dminus
            p = fma(tmp, d(j), -sigma)
            j -= 1
        if math.isnan(p):
            neg2 = 0
            p = bsav
            j = bj
            while j >= lo:
                dminus = lld(j) + p
                if dminus < 0.0:
                    neg2 += 1
                tmp = p / dminus
                if math.isnan(tmp):
                    tmp = _f(1.0)
                p = fma(tmp, d(j), -sigma)
                j -= 1
        negcnt += neg2
        bj -= blklen
    gamma = (t + sigma) + p
    if gamma < 0.0:
        negcnt += 1
    return negcnt


def _dlarrb(n, d: F, lld: F, ifirst, ilast, rtol1, rtol2, offset, w: F, wgap: F,
            werr: F, work: F, iwork: I, pivmin, spdiam, twist) -> int:  # fmt: skip
    if n <= 0:
        return 0
    maxitr = _as_i32((math.log(spdiam + pivmin) - math.log(pivmin)) / math.log(2.0)) + 2
    mnwdth = 2.0 * pivmin
    r = twist
    if r < 1 or r > n:
        r = n
    i1 = ifirst
    nint = 0
    prev = 0
    rgap = wgap(i1 - offset)
    for i in range(i1, ilast + 1):
        k = 2 * i
        ii = i - offset
        left = w(ii) - werr(ii)
        right = w(ii) + werr(ii)
        lgap = rgap
        rgap = wgap(ii)
        gap = fmin(lgap, rgap)
        back = werr(ii)
        while True:
            negcnt = _dlaneg(n, d, lld, left, pivmin, r)
            if negcnt > i - 1:
                left -= back
                back *= 2.0
            else:
                break
        back = werr(ii)
        while True:
            nc = _dlaneg(n, d, lld, right, pivmin, r)
            if nc < i:
                right += back
                back *= 2.0
            else:
                negcnt = nc
                break
        width = 0.5 * abs(left - right)
        tmp = fmax(abs(left), abs(right))
        cvrgd = fmax(rtol1 * gap, rtol2 * tmp)
        if width <= cvrgd or width <= mnwdth:
            iwork.set(k - 1, -1)
            if i == i1 and i < ilast:
                i1 = i + 1
            if prev >= i1 and i <= ilast:
                iwork.set(2 * prev - 1, i + 1)
        else:
            prev = i
            nint += 1
            iwork.set(k - 1, i + 1)
            iwork.set(k, negcnt)
        work.set(k - 1, left)
        work.set(k, right)
    it = 0
    while True:
        prev = i1 - 1
        i = i1
        olnint = nint
        for _ip in range(olnint):
            k = 2 * i
            ii = i - offset
            rgap = wgap(ii)
            lgap = rgap
            if ii > 1:
                lgap = wgap(ii - 1)
            gap = fmin(lgap, rgap)
            nxt = iwork(k - 1)
            left = work(k - 1)
            right = work(k)
            mid = 0.5 * (left + right)
            width = right - mid
            tmp = fmax(abs(left), abs(right))
            cvrgd = fmax(rtol1 * gap, rtol2 * tmp)
            if width <= cvrgd or width <= mnwdth or it == maxitr:
                nint -= 1
                iwork.set(k - 1, 0)
                if i1 == i:
                    i1 = nxt
                elif prev >= i1:
                    iwork.set(2 * prev - 1, nxt)
                i = nxt
                continue
            prev = i
            negcnt = _dlaneg(n, d, lld, mid, pivmin, r)
            if negcnt <= i - 1:
                work.set(k - 1, mid)
            else:
                work.set(k, mid)
            i = nxt
        it += 1
        if not (nint > 0 and it <= maxitr):
            break
    for i in range(ifirst, ilast + 1):
        k = 2 * i
        ii = i - offset
        if iwork(k - 1) == 0:
            w.set(ii, 0.5 * (work(k - 1) + work(k)))
            werr.set(ii, work(k) - w(ii))
    for i in range(ifirst + 1, ilast + 1):
        ii = i - offset
        wgap.set(ii - 1, fmax(0.0, w(ii) - werr(ii) - w(ii - 1) - werr(ii - 1)))
    return 0


def _dlar1v(n, b1, bn, lam, d: F, l: F, ld: F, lld: F, pivmin, gaptol, z: F,
            wantnc, r_in, isuppz: I, work: F):  # fmt: skip
    """``DLAR1V``: returns ``(negcnt, r, nrminv, resid, rqcorr)``."""
    eps = PREC
    r1, r2 = (b1, bn) if r_in == 0 else (r_in, r_in)
    indlpl = 0
    indumn = n
    inds = 2 * n + 1
    indp = 3 * n + 1
    if b1 == 1:
        work.set(inds, 0.0)
    else:
        work.set(inds + b1 - 1, lld(b1 - 1))
    neg1 = 0
    s = work(inds + b1 - 1) - lam
    for i in range(b1, r1):
        dplus = d(i) + s
        work.set(indlpl + i, ld(i) / dplus)
        if dplus < 0.0:
            neg1 += 1
        work.set(inds + i, s * work(indlpl + i) * l(i))
        s = work(inds + i) - lam
    sawnan1 = math.isnan(s)
    if not sawnan1:
        for i in range(r1, r2):
            dplus = d(i) + s
            work.set(indlpl + i, ld(i) / dplus)
            work.set(inds + i, s * work(indlpl + i) * l(i))
            s = work(inds + i) - lam
        sawnan1 = math.isnan(s)
    if sawnan1:
        neg1 = 0
        s = work(inds + b1 - 1) - lam
        for i in range(b1, r1):
            dplus = d(i) + s
            if abs(dplus) < pivmin:
                dplus = -pivmin
            work.set(indlpl + i, ld(i) / dplus)
            if dplus < 0.0:
                neg1 += 1
            work.set(inds + i, s * work(indlpl + i) * l(i))
            if work(indlpl + i) == 0.0:
                work.set(inds + i, lld(i))
            s = work(inds + i) - lam
        for i in range(r1, r2):
            dplus = d(i) + s
            if abs(dplus) < pivmin:
                dplus = -pivmin
            work.set(indlpl + i, ld(i) / dplus)
            work.set(inds + i, s * work(indlpl + i) * l(i))
            if work(indlpl + i) == 0.0:
                work.set(inds + i, lld(i))
            s = work(inds + i) - lam
    neg2 = 0
    work.set(indp + bn - 1, d(bn) - lam)
    i = bn - 1
    while i >= r1:
        dminus = lld(i) + work(indp + i)
        tmp = d(i) / dminus
        if dminus < 0.0:
            neg2 += 1
        work.set(indumn + i, l(i) * tmp)
        work.set(indp + i - 1, fma(work(indp + i), tmp, -lam))
        i -= 1
    sawnan2 = math.isnan(work(indp + r1 - 1))
    if sawnan2:
        neg2 = 0
        i = bn - 1
        while i >= r1:
            dminus = lld(i) + work(indp + i)
            if abs(dminus) < pivmin:
                dminus = -pivmin
            tmp = d(i) / dminus
            if dminus < 0.0:
                neg2 += 1
            work.set(indumn + i, l(i) * tmp)
            work.set(indp + i - 1, fma(work(indp + i), tmp, -lam))
            if tmp == 0.0:
                work.set(indp + i - 1, d(i) - lam)
            i -= 1
    mingma = work(inds + r1 - 1) + work(indp + r1 - 1)
    if mingma < 0.0:
        neg1 += 1
    negcnt = neg1 + neg2 if wantnc else -1
    if abs(mingma) == 0.0:
        mingma = eps * work(inds + r1 - 1)
    r = r1
    for i in range(r1, r2):
        tmp = work(inds + i) + work(indp + i)
        if tmp == 0.0:
            tmp = eps * work(inds + i)
        if abs(tmp) <= abs(mingma):
            mingma = tmp
            r = i + 1
    isuppz.set(1, b1)
    isuppz.set(2, bn)
    z.set(r, 1.0)
    ztz = _f(1.0)
    i = r - 1
    while i >= b1:
        if not sawnan1 and not sawnan2:
            z.set(i, -(work(indlpl + i) * z(i + 1)))
        elif z(i + 1) == 0.0:
            z.set(i, -(ld(i + 1) / ld(i)) * z(i + 2))
        else:
            z.set(i, -(work(indlpl + i) * z(i + 1)))
        if (abs(z(i)) + abs(z(i + 1))) * abs(ld(i)) < gaptol:
            z.set(i, 0.0)
            isuppz.set(1, i + 1)
            break
        ztz = fma(z(i), z(i), ztz)
        i -= 1
    for i in range(r, bn):
        if not sawnan1 and not sawnan2:
            z.set(i + 1, -(work(indumn + i) * z(i)))
        elif z(i) == 0.0:
            z.set(i + 1, -(ld(i - 1) / ld(i)) * z(i - 1))
        else:
            z.set(i + 1, -(work(indumn + i) * z(i)))
        if (abs(z(i)) + abs(z(i + 1))) * abs(ld(i)) < gaptol:
            z.set(i + 1, 0.0)
            isuppz.set(2, i)
            break
        ztz = fma(z(i + 1), z(i + 1), ztz)
    tmp = 1.0 / ztz
    nrminv = sqrt(tmp)
    resid = abs(mingma) * nrminv
    rqcorr = mingma * tmp
    return negcnt, r, nrminv, resid, rqcorr


def _dlarrf(n, d: F, l: F, ld: F, clstrt, clend, w: F, wgap: F, werr: F, spdiam,
            clgapl, clgapr, pivmin, dplus: F, lplus: F, work: F):  # fmt: skip
    """``DLARRF``: returns ``(sigma, INFO)``."""
    quart = 0.25
    maxgrowth1 = 8.0
    maxgrowth2 = 8.0
    ktrymax = 1
    sleft, sright = 1, 2
    if n <= 0:
        return _f(0.0), 0
    fact = float(1 << ktrymax)
    eps = PREC
    forcer = False
    sigma = _f(0.0)
    nofail = False
    clwdth = abs(w(clend) - w(clstrt)) + werr(clend) + werr(clstrt)
    avgap = clwdth / float(clend - clstrt)
    mingap = fmin(clgapl, clgapr)
    lsigma = fmin(w(clstrt), w(clend)) - werr(clstrt)
    rsigma = fmax(w(clstrt), w(clend)) + werr(clend)
    lsigma = fma(-(abs(lsigma) * 4.0), eps, lsigma)
    rsigma = fma(abs(rsigma) * 4.0, eps, rsigma)
    ldmax = fma(mingap, quart, 2.0 * pivmin)
    rdmax = fma(mingap, quart, 2.0 * pivmin)
    ldelta = fmax(avgap, wgap(clstrt)) / fact
    rdelta = fmax(avgap, wgap(clend - 1)) / fact
    smlgrowth = 1.0 / SAFMIN
    fail = float(n - 1) * mingap / (spdiam * eps)
    fail2 = float(n - 1) * mingap / (spdiam * sqrt(eps))
    bestshift = lsigma
    ktry = 0
    growthbound = maxgrowth1 * spdiam
    indx = 0
    while True:
        sawnan1 = False
        sawnan2 = False
        ldelta = fmin(ldmax, ldelta)
        rdelta = fmin(rdmax, rdelta)
        s = -lsigma
        dplus.set(1, d(1) + s)
        if abs(dplus(1)) < pivmin:
            dplus.set(1, -pivmin)
            sawnan1 = True
        max1 = abs(dplus(1))
        for i in range(1, n):
            lplus.set(i, ld(i) / dplus(i))
            s = fma(l(i), lplus(i) * s, -lsigma)
            dplus.set(i + 1, d(i + 1) + s)
            if abs(dplus(i + 1)) < pivmin:
                dplus.set(i + 1, -pivmin)
                sawnan1 = True
            max1 = fmax(max1, abs(dplus(i + 1)))
        sawnan1 = sawnan1 or math.isnan(max1)
        if forcer or (max1 <= growthbound and not sawnan1):
            sigma = lsigma
            shift = sleft
            break
        s = -rsigma
        work.set(1, d(1) + s)
        if abs(work(1)) < pivmin:
            work.set(1, -pivmin)
            sawnan2 = True
        max2 = abs(work(1))
        for i in range(1, n):
            work.set(n + i, ld(i) / work(i))
            s = fma(l(i), work(n + i) * s, -rsigma)
            work.set(i + 1, d(i + 1) + s)
            if abs(work(i + 1)) < pivmin:
                work.set(i + 1, -pivmin)
                sawnan2 = True
            max2 = fmax(max2, abs(work(i + 1)))
        sawnan2 = sawnan2 or math.isnan(max2)
        if forcer or (max2 <= growthbound and not sawnan2):
            sigma = rsigma
            shift = sright
            break
        goto50 = False
        if sawnan1 and sawnan2:
            goto50 = True
        else:
            if not sawnan1:
                indx = 1
                if max1 <= smlgrowth:
                    smlgrowth = max1
                    bestshift = lsigma
            if not sawnan2:
                if sawnan1 or max2 <= max1:
                    indx = 2
                if max2 <= smlgrowth:
                    smlgrowth = max2
                    bestshift = rsigma
        if not goto50:
            dorrr1 = (
                clwdth < mingap / 128.0
                and fmin(max1, max2) < fail2
                and not sawnan1
                and not sawnan2
            )
            if dorrr1:
                if indx == 1:
                    tmp = abs(dplus(n))
                    znm2 = _f(1.0)
                    prod = _f(1.0)
                    oldp = _f(1.0)
                    i = n - 1
                    while i >= 1:
                        if prod <= eps:
                            prod = (
                                (dplus(i + 1) * work(n + i + 1))
                                / (dplus(i) * work(n + i))
                            ) * oldp
                        else:
                            prod *= abs(work(n + i))
                        oldp = prod
                        znm2 = fma(prod, prod, znm2)
                        tmp = fmax(tmp, abs(dplus(i) * prod))
                        i -= 1
                    rrr1 = tmp / (spdiam * sqrt(znm2))
                    if rrr1 <= maxgrowth2:
                        sigma = lsigma
                        shift = sleft
                        break
                elif indx == 2:
                    tmp = abs(work(n))
                    znm2 = _f(1.0)
                    prod = _f(1.0)
                    oldp = _f(1.0)
                    i = n - 1
                    while i >= 1:
                        if prod <= eps:
                            prod = (
                                (work(i + 1) * lplus(i + 1)) / (work(i) * lplus(i))
                            ) * oldp
                        else:
                            prod *= abs(lplus(i))
                        oldp = prod
                        znm2 = fma(prod, prod, znm2)
                        tmp = fmax(tmp, abs(work(i) * prod))
                        i -= 1
                    rrr2 = tmp / (spdiam * sqrt(znm2))
                    if rrr2 <= maxgrowth2:
                        sigma = rsigma
                        shift = sright
                        break
        if ktry < ktrymax:
            lsigma = fmax(lsigma - ldelta, lsigma - ldmax)
            rsigma = fmin(rsigma + rdelta, rsigma + rdmax)
            ldelta *= 2.0
            rdelta *= 2.0
            ktry += 1
            continue
        if smlgrowth < fail or nofail:
            lsigma = bestshift
            rsigma = bestshift
            forcer = True
            continue
        return sigma, 1
    if shift == sright:
        dcopy(n, work, 1, dplus, 1)
        dcopy(n - 1, work.p(n + 1), 1, lplus, 1)
    return sigma, 0


def dlarrv(n, vl, _vu, d: F, l: F, pivmin, isplit: I, m, dol, dou, minrgp,
           rtol1_in, rtol2_in, w: F, werr: F, wgap: F, iblock: I, indexw: I,
           gers: F, z: F, ldz, isuppz: I, work: F, iwork: I) -> int:  # fmt: skip
    """``DLARRV``: the eigenvectors of every eigenvalue ``DLARRE`` found,
    into ``z`` with their supports in ``isuppz``. Returns ``INFO``."""
    maxitr = 10
    if n <= 0 or m <= 0:
        return 0
    indld = n + 1
    indlld = 2 * n + 1
    indwrk = 3 * n + 1
    for i in range(1, 12 * n + 1):
        work.set(i, 0.0)
    iindr = 0
    iindc1 = n
    iindc2 = 2 * n
    iindwk = 3 * n + 1
    for i in range(1, 7 * n + 1):
        iwork.set(i, 0)
    zusedl = 1
    if dol > 1:
        zusedl = dol - 1
    zusedu = m
    if dou < m:
        zusedu = dou + 1
    zusedw = zusedu - zusedl + 1
    dlaset(b"F", n, zusedw, 0.0, 0.0, z.pm(ldz, 1, zusedl), ldz)
    eps = PREC
    rqtol = 2.0 * eps
    tryrqc = True
    if dol == 1 and dou == m:
        rtol1, rtol2 = rtol1_in, rtol2_in
    else:
        rtol1 = rtol2 = 4.0 * eps
    ibegin = 1
    wbegin = 1
    for jblk in range(1, iblock(m) + 1):
        iend = isplit(jblk)
        sigma = l(iend)
        wend = wbegin - 1
        while wend < m and iblock(wend + 1) == jblk:
            wend += 1
        if wend < wbegin:
            ibegin = iend + 1
            continue
        if wend < dol or wbegin > dou:
            ibegin = iend + 1
            wbegin = wend + 1
            continue
        gl = gers(2 * ibegin - 1)
        gu = gers(2 * ibegin)
        for i in range(ibegin + 1, iend + 1):
            gl = fmin(gers(2 * i - 1), gl)
            gu = fmax(gers(2 * i), gu)
        spdiam = gu - gl
        oldien = ibegin - 1
        in_ = iend - ibegin + 1
        im = wend - wbegin + 1
        if ibegin == iend:
            z.setm(ldz, ibegin, wbegin, 1.0)
            isuppz.set(2 * wbegin - 1, ibegin)
            isuppz.set(2 * wbegin, ibegin)
            w.set(wbegin, w(wbegin) + sigma)
            work.set(wbegin, w(wbegin))
            ibegin = iend + 1
            wbegin += 1
            continue
        dcopy(im, w.p(wbegin), 1, work.p(wbegin), 1)
        for i in range(1, im + 1):
            w.set(wbegin + i - 1, w(wbegin + i - 1) + sigma)
        ndepth = 0
        parity = 1
        nclus = 1
        iwork.set(iindc1 + 1, 1)
        iwork.set(iindc1 + 2, im)
        idone = 0
        while idone < im:
            if ndepth > m:
                return -2
            oldncl = nclus
            nclus = 0
            parity = 1 - parity
            oldcls, newcls = (iindc1, iindc2) if parity == 0 else (iindc2, iindc1)
            for i in range(1, oldncl + 1):
                j0 = oldcls + 2 * i
                oldfst = iwork(j0 - 1)
                oldlst = iwork(j0)
                if ndepth > 0:
                    if dol == 1 and dou == m:
                        j = wbegin + oldfst - 1
                    elif wbegin + oldfst - 1 < dol:
                        j = dol - 1
                    elif wbegin + oldfst - 1 > dou:
                        j = dou
                    else:
                        j = wbegin + oldfst - 1
                    dcopy(in_, z.pm(ldz, ibegin, j), 1, d.p(ibegin), 1)
                    dcopy(in_ - 1, z.pm(ldz, ibegin, j + 1), 1, l.p(ibegin), 1)
                    sigma = z.m(ldz, iend, j + 1)
                    dlaset(b"F", in_, 2, 0.0, 0.0, z.pm(ldz, ibegin, j), ldz)
                for j in range(ibegin, iend):
                    tmp = d(j) * l(j)
                    work.set(indld - 1 + j, tmp)
                    work.set(indlld - 1 + j, tmp * l(j))
                if ndepth > 0:
                    p = indexw(wbegin - 1 + oldfst)
                    q = indexw(wbegin - 1 + oldlst)
                    offset = indexw(wbegin) - 1
                    iinfo = _dlarrb(in_, d.p(ibegin), work.p(indlld + ibegin - 1), p, q,
                                    rtol1, rtol2, offset, work.p(wbegin), wgap.p(wbegin),
                                    werr.p(wbegin), work.p(indwrk), iwork.p(iindwk),
                                    pivmin, spdiam, in_)  # fmt: skip
                    if iinfo != 0:
                        return -1
                    if oldfst > 1:
                        a = wbegin + oldfst - 1
                        wgap.set(a - 1, fmax(wgap(a - 1),
                                             w(a) - werr(a) - w(a - 1) - werr(a - 1)))  # fmt: skip
                    if wbegin + oldlst - 1 < wend:
                        a = wbegin + oldlst - 1
                        wgap.set(
                            a, fmax(wgap(a), w(a + 1) - werr(a + 1) - w(a) - werr(a))
                        )
                    for j in range(oldfst, oldlst + 1):
                        w.set(wbegin + j - 1, work(wbegin + j - 1) + sigma)
                newfst = oldfst
                for j in range(oldfst, oldlst + 1):
                    if j != oldlst and not (
                        wgap(wbegin + j - 1) >= minrgp * abs(work(wbegin + j - 1))
                    ):
                        continue
                    newlst = j
                    newsiz = newlst - newfst + 1
                    if dol == 1 and dou == m:
                        newftt = wbegin + newfst - 1
                    elif wbegin + newfst - 1 < dol:
                        newftt = dol - 1
                    elif wbegin + newfst - 1 > dou:
                        newftt = dou
                    else:
                        newftt = wbegin + newfst - 1
                    if newsiz > 1:
                        if newfst == 1:
                            lgap = fmax(0.0, w(wbegin) - werr(wbegin) - vl)
                        else:
                            lgap = wgap(wbegin + newfst - 2)
                        rgap = wgap(wbegin + newlst - 1)
                        for k in (1, 2):
                            p = indexw(wbegin - 1 + (newfst if k == 1 else newlst))
                            offset = indexw(wbegin) - 1
                            _dlarrb(in_, d.p(ibegin), work.p(indlld + ibegin - 1), p, p,
                                    rqtol, rqtol, offset, work.p(wbegin), wgap.p(wbegin),
                                    werr.p(wbegin), work.p(indwrk), iwork.p(iindwk),
                                    pivmin, spdiam, in_)  # fmt: skip
                        if wbegin + newlst - 1 < dol or wbegin + newfst - 1 > dou:
                            idone += newlst - newfst + 1
                            newfst = j + 1
                            continue
                        tau, iinfo = _dlarrf(in_, d.p(ibegin), l.p(ibegin),
                                             work.p(indld + ibegin - 1), newfst, newlst,
                                             work.p(wbegin), wgap.p(wbegin),
                                             werr.p(wbegin), spdiam, lgap, rgap, pivmin,
                                             z.pm(ldz, ibegin, newftt),
                                             z.pm(ldz, ibegin, newftt + 1),
                                             work.p(indwrk))  # fmt: skip
                        if iinfo != 0:
                            return -2
                        z.setm(ldz, iend, newftt + 1, sigma + tau)
                        for k in range(newfst, newlst + 1):
                            wk_old = work(wbegin + k - 1)
                            work.set(wbegin + k - 1, wk_old - tau)
                            fudge = fma(3.0 * eps, abs(wk_old),
                                        4.0 * eps * abs(work(wbegin + k - 1)))  # fmt: skip
                            werr.set(wbegin + k - 1, werr(wbegin + k - 1) + fudge)
                        nclus += 1
                        k = newcls + 2 * nclus
                        iwork.set(k - 1, newfst)
                        iwork.set(k, newlst)
                    else:
                        it = 0
                        tol = 4.0 * _f(math.log(float(in_))) * eps
                        k = newfst
                        windex = wbegin + k - 1
                        windmn = max(windex - 1, 1)
                        windpl = min(windex + 1, m)
                        lam = work(windex)
                        eskip = windex < dol or windex > dou
                        savgap = _f(0.0)
                        if not eskip:
                            left = work(windex) - werr(windex)
                            right = work(windex) + werr(windex)
                            indeig = indexw(windex)
                            if k == 1:
                                lgap = eps * fmax(abs(left), abs(right))
                            else:
                                lgap = wgap(windmn)
                            if k == im:
                                rgap = eps * fmax(abs(left), abs(right))
                            else:
                                rgap = wgap(windex)
                            gap = fmin(lgap, rgap)
                            gaptol = _f(0.0) if k in (1, im) else gap * eps
                            isupmn = in_
                            isupmx = 1
                            savgap = wgap(windex)
                            wgap.set(windex, gap)
                            usedbs = False
                            usedrq = False
                            needbs = not tryrqc
                            bstres = _f(0.0)
                            bstw = _f(0.0)
                            while True:
                                if needbs:
                                    usedbs = True
                                    itmp1 = iwork(iindr + windex)
                                    offset = indexw(wbegin) - 1
                                    iinfo = _dlarrb(in_, d.p(ibegin),
                                                    work.p(indlld + ibegin - 1), indeig,
                                                    indeig, 0.0, 2.0 * eps, offset,
                                                    work.p(wbegin), wgap.p(wbegin),
                                                    werr.p(wbegin), work.p(indwrk),
                                                    iwork.p(iindwk), pivmin, spdiam,
                                                    itmp1)  # fmt: skip
                                    if iinfo != 0:
                                        return -3
                                    lam = work(windex)
                                    iwork.set(iindr + windex, 0)
                                res = _dlar1v(in_, 1, in_, lam, d.p(ibegin), l.p(ibegin),
                                              work.p(indld + ibegin - 1),
                                              work.p(indlld + ibegin - 1), pivmin, gaptol,
                                              z.pm(ldz, ibegin, windex), not usedbs,
                                              iwork(iindr + windex),
                                              isuppz.p(2 * windex - 1),
                                              work.p(indwrk))  # fmt: skip
                                negcnt, r, _nrminv, resid, rqcorr = res
                                iwork.set(iindr + windex, r)
                                if it == 0 or resid < bstres:
                                    bstres = resid
                                    bstw = lam
                                isupmn = min(isupmn, isuppz(2 * windex - 1))
                                isupmx = max(isupmx, isuppz(2 * windex))
                                it += 1
                                if (
                                    resid > tol * gap
                                    and abs(rqcorr) > rqtol * abs(lam)
                                    and not usedbs
                                ):
                                    sgndef = -1.0 if indeig <= negcnt else 1.0
                                    if (
                                        rqcorr * sgndef >= 0.0
                                        and lam + rqcorr <= right
                                        and lam + rqcorr >= left
                                    ):
                                        usedrq = True
                                        if sgndef == 1.0:
                                            left = lam
                                        else:
                                            right = lam
                                        work.set(windex, 0.5 * (right + left))
                                        lam = lam + rqcorr
                                        werr.set(windex, 0.5 * (right - left))
                                    else:
                                        needbs = True
                                    if right - left < rqtol * abs(lam):
                                        usedbs = True
                                        continue
                                    if it < maxitr:
                                        continue
                                    if it == maxitr:
                                        needbs = True
                                        continue
                                    return 5
                                if usedrq and usedbs and bstres <= resid:
                                    lam = bstw
                                    res = _dlar1v(in_, 1, in_, lam, d.p(ibegin),
                                                  l.p(ibegin), work.p(indld + ibegin - 1),
                                                  work.p(indlld + ibegin - 1), pivmin,
                                                  gaptol, z.pm(ldz, ibegin, windex),
                                                  not usedbs, iwork(iindr + windex),
                                                  isuppz.p(2 * windex - 1),
                                                  work.p(indwrk))  # fmt: skip
                                    iwork.set(iindr + windex, res[1])
                                work.set(windex, lam)
                                break
                            isuppz.set(2 * windex - 1, isuppz(2 * windex - 1) + oldien)
                            isuppz.set(2 * windex, isuppz(2 * windex) + oldien)
                            zfrom = isuppz(2 * windex - 1)
                            zto = isuppz(2 * windex)
                            isupmn += oldien
                            isupmx += oldien
                            if isupmn < zfrom:
                                for ii in range(isupmn, zfrom):
                                    z.setm(ldz, ii, windex, 0.0)
                            if isupmx > zto:
                                for ii in range(zto + 1, isupmx + 1):
                                    z.setm(ldz, ii, windex, 0.0)
                            dscal(zto - zfrom + 1, res[2], z.pm(ldz, zfrom, windex), 1)
                        w.set(windex, lam + sigma)
                        if not eskip:
                            if k > 1:
                                wgap.set(windmn, fmax(wgap(windmn),
                                                      w(windex) - werr(windex) - w(windmn)
                                                      - werr(windmn)))  # fmt: skip
                            if windex < wend:
                                wgap.set(windex, fmax(savgap,
                                                      w(windpl) - werr(windpl) - w(windex)
                                                      - werr(windex)))  # fmt: skip
                        idone += 1
                    newfst = j + 1
            ndepth += 1
        ibegin = iend + 1
        wbegin = wend + 1
    return 0


# ---------------------------------------------------------------------------
# lasq.rs: DLASQ2-DLASQ6, the dqds eigenvalues DLARRE takes.


class _Dqds:
    """The state ``DLASQ3`` threads through its calls."""

    __slots__ = (
        "desig",
        "dmin",
        "dmin1",
        "dmin2",
        "dn",
        "dn1",
        "dn2",
        "g",
        "i0",
        "iter",
        "n0",
        "ndiv",
        "nfail",
        "pp",
        "qmax",
        "sigma",
        "tau",
        "ttype",
    )  # fmt: skip

    def __init__(self, i0, n0, pp, qmax):
        self.i0, self.n0, self.pp = i0, n0, pp
        self.dmin = self.sigma = self.desig = _f(0.0)
        self.qmax = qmax
        self.nfail = 0
        self.iter = 2
        self.ndiv = 2 * (n0 - i0)
        self.ttype = 0
        self.dmin1 = self.dmin2 = self.dn = self.dn1 = self.dn2 = _f(0.0)
        self.g = self.tau = _f(0.0)


def _swap(z: F, a, b) -> None:
    t = z(a)
    z.set(a, z(b))
    z.set(b, t)


def _flip4(z: F, i0, n0) -> None:
    """Reverses the qd array ``i0..n0`` (all four interleaved entries)."""
    ipn4 = 4 * (i0 + n0)
    i4 = 4 * i0
    while i4 <= 2 * (i0 + n0 - 1):
        _swap(z, i4 - 3, ipn4 - i4 - 3)
        _swap(z, i4 - 2, ipn4 - i4 - 2)
        _swap(z, i4 - 1, ipn4 - i4 - 5)
        _swap(z, i4, ipn4 - i4 - 4)
        i4 += 4


def dlasq2(n, z: F) -> int:
    """``DLASQ2``: the eigenvalues of the qd array ``z``, in decreasing
    order in ``z(1..n)``. Returns ``INFO``."""
    cbias = 1.50
    hundrd = 100.0
    eps = PREC
    safmin = SAFMIN
    tol = eps * hundrd
    tol2 = tol * tol
    if n < 0:
        return -1
    if n == 0:
        return 0
    if n == 1:
        return -201 if z(1) < 0.0 else 0
    if n == 2:
        if z(1) < 0.0:
            return -201
        if z(2) < 0.0:
            return -202
        if z(3) < 0.0:
            return -203
        if z(3) > z(1):
            _swap(z, 1, 3)
        z.set(5, z(1) + z(2) + z(3))
        if z(2) > z(3) * tol2:
            t = 0.5 * ((z(1) - z(3)) + z(2))
            s = z(3) * (z(2) / t)
            if s <= t:
                s = z(3) * (z(2) / (t * (1.0 + sqrt(1.0 + s / t))))
            else:
                s = z(3) * (z(2) / fma(sqrt(t), sqrt(t + s), t))
            t = z(1) + (s + z(2))
            z.set(3, z(3) * (z(1) / t))
            z.set(1, t)
        z.set(2, z(3))
        z.set(6, z(2) + z(1))
        return 0
    z.set(2 * n, 0.0)
    emin = z(2)
    qmax = _f(0.0)
    d = _f(0.0)
    e = _f(0.0)
    k = 1
    while k <= 2 * (n - 1):
        if z(k) < 0.0:
            return -(200 + k)
        if z(k + 1) < 0.0:
            return -(200 + k + 1)
        d += z(k)
        e += z(k + 1)
        qmax = fmax(qmax, z(k))
        emin = fmin(emin, z(k + 1))
        k += 2
    if z(2 * n - 1) < 0.0:
        return -(200 + 2 * n - 1)
    d += z(2 * n - 1)
    qmax = fmax(qmax, z(2 * n - 1))
    if e == 0.0:
        for k in range(2, n + 1):
            z.set(k, z(2 * k - 1))
        dlasrt(b"D", n, z)
        z.set(2 * n - 1, d)
        return 0
    trace = d + e
    if trace == 0.0:
        z.set(2 * n - 1, 0.0)
        return 0
    k = 2 * n
    while k >= 2:
        z.set(2 * k, 0.0)
        z.set(2 * k - 1, z(k))
        z.set(2 * k - 2, 0.0)
        z.set(2 * k - 3, z(k - 1))
        k -= 2
    i0 = 1
    n0 = n
    if cbias * z(4 * i0 - 3) < z(4 * n0 - 3):
        ipn4 = 4 * (i0 + n0)
        i4 = 4 * i0
        while i4 <= 2 * (i0 + n0 - 1):
            _swap(z, i4 - 3, ipn4 - i4 - 3)
            _swap(z, i4 - 1, ipn4 - i4 - 5)
            i4 += 4
    pp = 0
    for _k in range(2):
        d = z(4 * n0 + pp - 3)
        i4 = 4 * (n0 - 1) + pp
        while i4 >= 4 * i0 + pp:
            if z(i4 - 1) <= tol2 * d:
                z.set(i4 - 1, -0.0)
                d = z(i4 - 3)
            else:
                d = z(i4 - 3) * (d / (d + z(i4 - 1)))
            i4 -= 4
        emin = z(4 * i0 + pp + 1)
        d = z(4 * i0 + pp - 3)
        i4 = 4 * i0 + pp
        while i4 <= 4 * (n0 - 1) + pp:
            z.set(i4 - 2 * pp - 2, d + z(i4 - 1))
            if z(i4 - 1) <= tol2 * d:
                z.set(i4 - 1, -0.0)
                z.set(i4 - 2 * pp - 2, d)
                z.set(i4 - 2 * pp, 0.0)
                d = z(i4 + 1)
            elif safmin * z(i4 + 1) < z(i4 - 2 * pp - 2) and safmin * z(
                i4 - 2 * pp - 2
            ) < z(i4 + 1):
                temp = z(i4 + 1) / z(i4 - 2 * pp - 2)
                z.set(i4 - 2 * pp, z(i4 - 1) * temp)
                d *= temp
            else:
                z.set(i4 - 2 * pp, z(i4 + 1) * (z(i4 - 1) / z(i4 - 2 * pp - 2)))
                d = z(i4 + 1) * (d / z(i4 - 2 * pp - 2))
            emin = fmin(emin, z(i4 - 2 * pp))
            i4 += 4
        z.set(4 * n0 - pp - 2, d)
        qmax = z(4 * i0 - pp - 2)
        i4 = 4 * i0 - pp + 2
        while i4 <= 4 * n0 - pp - 2:
            qmax = fmax(qmax, z(i4))
            i4 += 4
        pp = 1 - pp
    st = _Dqds(i0, n0, pp, qmax)
    converged = False
    for _iwhila in range(n + 1):
        if st.n0 < 1:
            converged = True
            break
        st.desig = _f(0.0)
        st.sigma = _f(0.0) if st.n0 == n else -z(4 * st.n0 - 1)
        if st.sigma < 0.0:
            return 1
        emax = _f(0.0)
        emin = abs(z(4 * st.n0 - 5)) if st.n0 > st.i0 else _f(0.0)
        qmin = z(4 * st.n0 - 3)
        st.qmax = qmin
        i4 = 4 * st.n0
        split = False
        while i4 >= 8:
            if z(i4 - 5) <= 0.0:
                split = True
                break
            if qmin >= 4.0 * emax:
                qmin = fmin(qmin, z(i4 - 3))
                emax = fmax(emax, z(i4 - 5))
            st.qmax = fmax(st.qmax, z(i4 - 7) + z(i4 - 5))
            emin = fmin(emin, z(i4 - 5))
            i4 -= 4
        if not split:
            i4 = 4
        st.i0 = i4 // 4
        st.pp = 0
        if st.n0 - st.i0 > 1:
            dee = z(4 * st.i0 - 3)
            deemin = dee
            kmin = st.i0
            i4 = 4 * st.i0 + 1
            while i4 <= 4 * st.n0 - 3:
                dee = z(i4) * (dee / (dee + z(i4 - 2)))
                if dee <= deemin:
                    deemin = dee
                    kmin = (i4 + 3) // 4
                i4 += 4
            if (kmin - st.i0) * 2 < st.n0 - kmin and deemin <= 0.5 * z(4 * st.n0 - 3):
                st.pp = 2
                _flip4(z, st.i0, st.n0)
        st.dmin = -fmax(0.0, fma(-(2.0 * sqrt(qmin)), sqrt(emax), qmin))
        nbig = 100 * (st.n0 - st.i0 + 1)
        inner_done = False
        for _iwhilb in range(nbig):
            if st.i0 > st.n0:
                inner_done = True
                break
            _dlasq3(st, z)
            st.pp = 1 - st.pp
            if (
                st.pp == 0
                and st.n0 - st.i0 >= 3
                and (
                    z(4 * st.n0) <= tol2 * st.qmax
                    or z(4 * st.n0 - 1) <= tol2 * st.sigma
                )
            ):
                splt = st.i0 - 1
                st.qmax = z(4 * st.i0 - 3)
                emin = z(4 * st.i0 - 1)
                oldemn = z(4 * st.i0)
                i4 = 4 * st.i0
                while i4 <= 4 * (st.n0 - 3):
                    if z(i4) <= tol2 * z(i4 - 3) or z(i4 - 1) <= tol2 * st.sigma:
                        z.set(i4 - 1, -st.sigma)
                        splt = i4 // 4
                        st.qmax = _f(0.0)
                        emin = z(i4 + 3)
                        oldemn = z(i4 + 4)
                    else:
                        st.qmax = fmax(st.qmax, z(i4 + 1))
                        emin = fmin(emin, z(i4 - 1))
                        oldemn = fmin(oldemn, z(i4))
                    i4 += 4
                z.set(4 * st.n0 - 1, emin)
                z.set(4 * st.n0, oldemn)
                st.i0 = splt + 1
        if not inner_done:
            i1 = st.i0
            while True:
                tempq = z(4 * st.i0 - 3)
                z.set(4 * st.i0 - 3, z(4 * st.i0 - 3) + st.sigma)
                for k in range(st.i0 + 1, st.n0 + 1):
                    tempe = z(4 * k - 5)
                    z.set(4 * k - 5, z(4 * k - 5) * (tempq / z(4 * k - 7)))
                    tempq = z(4 * k - 3)
                    z.set(4 * k - 3, z(4 * k - 3) + st.sigma + tempe - z(4 * k - 5))
                if i1 > 1:
                    n1 = i1 - 1
                    while i1 >= 2 and z(4 * i1 - 5) >= 0.0:
                        i1 -= 1
                    st.sigma = -z(4 * n1 - 1)
                    continue
                break
            for k in range(1, n + 1):
                z.set(2 * k - 1, z(4 * k - 3))
                z.set(2 * k, z(4 * k - 1) if k < st.n0 else 0.0)
            return 2
    if not converged:
        return 3
    for k in range(2, n + 1):
        z.set(k, z(4 * k - 3))
    dlasrt(b"D", n, z)
    e = _f(0.0)
    k = n
    while k >= 1:
        e += z(k)
        k -= 1
    z.set(2 * n + 1, trace)
    z.set(2 * n + 2, e)
    z.set(2 * n + 3, float(st.iter))
    z.set(2 * n + 4, float(st.ndiv) / float(n * n))
    z.set(2 * n + 5, hundrd * float(st.nfail) / float(st.iter))
    return 0


def _dlasq3(st: _Dqds, z: F) -> None:
    cbias = 1.50
    qurtr = 0.250
    hundrd = 100.0
    n0in = st.n0
    eps = PREC
    tol = eps * hundrd
    tol2 = tol * tol
    while True:
        if st.n0 < st.i0:
            return
        nn = 4 * st.n0 + st.pp
        two_deflate = False
        if st.n0 != st.i0:
            if st.n0 == st.i0 + 1:
                two_deflate = True
            elif z(nn - 5) > tol2 * (st.sigma + z(nn - 3)) and z(
                nn - 2 * st.pp - 4
            ) > tol2 * z(nn - 7):
                if z(nn - 9) > tol2 * st.sigma and z(nn - 2 * st.pp - 8) > tol2 * z(
                    nn - 11
                ):
                    break
                two_deflate = True
        if not two_deflate:
            z.set(4 * st.n0 - 3, z(4 * st.n0 + st.pp - 3) + st.sigma)
            st.n0 -= 1
            continue
        if z(nn - 3) > z(nn - 7):
            _swap(z, nn - 3, nn - 7)
        t = 0.5 * ((z(nn - 7) - z(nn - 3)) + z(nn - 5))
        if z(nn - 5) > z(nn - 3) * tol2 and t != 0.0:
            s = z(nn - 3) * (z(nn - 5) / t)
            if s <= t:
                s = z(nn - 3) * (z(nn - 5) / (t * (1.0 + sqrt(1.0 + s / t))))
            else:
                s = z(nn - 3) * (z(nn - 5) / fma(sqrt(t), sqrt(t + s), t))
            t = z(nn - 7) + (s + z(nn - 5))
            z.set(nn - 3, z(nn - 3) * (z(nn - 7) / t))
            z.set(nn - 7, t)
        z.set(4 * st.n0 - 7, z(nn - 7) + st.sigma)
        z.set(4 * st.n0 - 3, z(nn - 3) + st.sigma)
        st.n0 -= 2
    if st.pp == 2:
        st.pp = 0
    if (st.dmin <= 0.0 or st.n0 < n0in) and cbias * z(4 * st.i0 + st.pp - 3) < z(
        4 * st.n0 + st.pp - 3
    ):
        _flip4(z, st.i0, st.n0)
        if st.n0 - st.i0 <= 4:
            z.set(4 * st.n0 + st.pp - 1, z(4 * st.i0 + st.pp - 1))
            z.set(4 * st.n0 - st.pp, z(4 * st.i0 - st.pp))
        st.dmin2 = fmin(st.dmin2, z(4 * st.n0 + st.pp - 1))
        z.set(4 * st.n0 + st.pp - 1, fmin(fmin(z(4 * st.n0 + st.pp - 1),
                                               z(4 * st.i0 + st.pp - 1)),
                                          z(4 * st.i0 + st.pp + 3)))  # fmt: skip
        z.set(4 * st.n0 - st.pp, fmin(fmin(z(4 * st.n0 - st.pp), z(4 * st.i0 - st.pp)),
                                      z(4 * st.i0 - st.pp + 4)))  # fmt: skip
        st.qmax = fmax(
            fmax(st.qmax, z(4 * st.i0 + st.pp - 3)), z(4 * st.i0 + st.pp + 1)
        )
        st.dmin = _f(-0.0)
    _dlasq4(st, z, n0in)
    while True:
        _dlasq5(st, z, eps)
        st.ndiv += st.n0 - st.i0 + 2
        st.iter += 1
        if st.dmin >= 0.0 and st.dmin1 >= 0.0:
            break
        if (
            st.dmin < 0.0
            and st.dmin1 > 0.0
            and z(4 * (st.n0 - 1) - st.pp) < tol * (st.sigma + st.dn1)
            and abs(st.dn) < tol * st.sigma
        ):
            z.set(4 * (st.n0 - 1) - st.pp + 2, 0.0)
            st.dmin = _f(0.0)
            break
        if st.dmin < 0.0:
            st.nfail += 1
            if st.ttype < -22:
                st.tau = _f(0.0)
            elif st.dmin1 > 0.0:
                st.tau = (st.tau + st.dmin) * fma(-eps, 2.0, 1.0)
                st.ttype -= 11
            else:
                st.tau *= qurtr
                st.ttype -= 12
            continue
        if math.isnan(st.dmin):
            if st.tau == 0.0:
                _dlasq6_risky(st, z)
                break
            st.tau = _f(0.0)
            continue
        _dlasq6_risky(st, z)
        break
    if st.tau < st.sigma:
        st.desig += st.tau
        t = st.sigma + st.desig
        st.desig -= t - st.sigma
        st.sigma = t
    else:
        t = st.sigma + st.tau
        st.desig = st.sigma - (t - st.tau) + st.desig
        st.sigma = t


def _dlasq6_risky(st: _Dqds, z: F) -> None:
    _dlasq6(st, z)
    st.ndiv += st.n0 - st.i0 + 2
    st.iter += 1
    st.tau = _f(0.0)


def _dlasq4(st: _Dqds, z: F, n0in) -> None:
    cnst1 = 0.5630
    cnst2 = 1.010
    cnst3 = 1.050
    qurtr = 0.250
    third = 0.3330
    hundrd = 100.0
    i0, n0, pp = st.i0, st.n0, st.pp
    dmin, dmin1, dmin2, dn, dn1, dn2 = (
        st.dmin,
        st.dmin1,
        st.dmin2,
        st.dn,
        st.dn1,
        st.dn2,
    )
    if dmin <= 0.0:
        st.tau = -dmin
        st.ttype = -1
        return
    nn = 4 * n0 + pp
    s = _f(0.0)
    if n0in == n0:
        if dmin == dn or dmin == dn1:
            b1 = sqrt(z(nn - 3)) * sqrt(z(nn - 5))
            b2 = sqrt(z(nn - 7)) * sqrt(z(nn - 9))
            a2 = z(nn - 7) + z(nn - 5)
            if dmin == dn and dmin1 == dn1:
                gap2 = fma(-dmin2, qurtr, dmin2 - a2)
                if gap2 > 0.0 and gap2 > b2:
                    gap1 = fma(-(b2 / gap2), b2, a2 - dn)
                else:
                    gap1 = a2 - dn - (b1 + b2)
                if gap1 > 0.0 and gap1 > b1:
                    s = fmax(fma(-(b1 / gap1), b1, dn), 0.5 * dmin)
                    st.ttype = -2
                else:
                    s = _f(0.0)
                    if dn > b1:
                        s = dn - b1
                    if a2 > (b1 + b2):
                        s = fmin(s, a2 - (b1 + b2))
                    s = fmax(s, third * dmin)
                    st.ttype = -3
            else:
                st.ttype = -4
                s = qurtr * dmin
                if dmin == dn:
                    gam = dn
                    a2 = _f(0.0)
                    if z(nn - 5) > z(nn - 7):
                        return
                    b2 = z(nn - 5) / z(nn - 7)
                    np_ = nn - 9
                else:
                    npp = nn - 2 * pp
                    gam = dn1
                    if z(npp - 4) > z(npp - 2):
                        return
                    a2 = z(npp - 4) / z(npp - 2)
                    if z(nn - 9) > z(nn - 11):
                        return
                    b2 = z(nn - 9) / z(nn - 11)
                    np_ = nn - 13
                a2 += b2
                i4 = np_
                while i4 >= 4 * i0 - 1 + pp:
                    if b2 == 0.0:
                        break
                    b1 = b2
                    if z(i4) > z(i4 - 2):
                        return
                    b2 *= z(i4) / z(i4 - 2)
                    a2 += b2
                    if hundrd * fmax(b2, b1) < a2 or cnst1 < a2:
                        break
                    i4 -= 4
                a2 *= cnst3
                if a2 < cnst1:
                    s = gam * (1.0 - sqrt(a2)) / (1.0 + a2)
        elif dmin == dn2:
            st.ttype = -5
            s = qurtr * dmin
            np_ = nn - 2 * pp
            b1 = z(np_ - 2)
            b2 = z(np_ - 6)
            gam = dn2
            if z(np_ - 8) > b2 or z(np_ - 4) > b1:
                return
            a2 = (z(np_ - 8) / b2) * (1.0 + z(np_ - 4) / b1)
            if n0 - i0 > 2:
                b2 = z(nn - 13) / z(nn - 15)
                a2 += b2
                i4 = nn - 17
                while i4 >= 4 * i0 - 1 + pp:
                    if b2 == 0.0:
                        break
                    b1 = b2
                    if z(i4) > z(i4 - 2):
                        return
                    b2 *= z(i4) / z(i4 - 2)
                    a2 += b2
                    if hundrd * fmax(b2, b1) < a2 or cnst1 < a2:
                        break
                    i4 -= 4
                a2 *= cnst3
            if a2 < cnst1:
                s = gam * (1.0 - sqrt(a2)) / (1.0 + a2)
        else:
            if st.ttype == -6:
                st.g = fma(1.0 - st.g, third, st.g)
            elif st.ttype == -18:
                st.g = _f(qurtr * third)
            else:
                st.g = _f(qurtr)
            s = st.g * dmin
            st.ttype = -6
    elif n0in == n0 + 1:
        if dmin1 == dn1 and dmin2 == dn2:
            st.ttype = -7
            s = third * dmin1
            if z(nn - 5) > z(nn - 7):
                return
            b1 = z(nn - 5) / z(nn - 7)
            b2 = b1
            if b2 != 0.0:
                i4 = 4 * n0 - 9 + pp
                while i4 >= 4 * i0 - 1 + pp:
                    a2 = b1
                    if z(i4) > z(i4 - 2):
                        return
                    b1 *= z(i4) / z(i4 - 2)
                    b2 += b1
                    if hundrd * fmax(b1, a2) < b2:
                        break
                    i4 -= 4
            b2 = sqrt(cnst3 * b2)
            a2 = dmin1 / fma(b2, b2, 1.0)
            gap2 = fma(dmin2, 0.5, -a2)
            if gap2 > 0.0 and gap2 > b2 * a2:
                s = fmax(s, a2 * fma(-((a2 * cnst2) * (b2 / gap2)), b2, 1.0))
            else:
                s = fmax(s, a2 * fma(-b2, cnst2, 1.0))
                st.ttype = -8
        else:
            s = qurtr * dmin1
            if dmin1 == dn1:
                s = 0.5 * dmin1
            st.ttype = -9
    elif n0in == n0 + 2:
        if dmin2 == dn2 and 2.0 * z(nn - 5) < z(nn - 7):
            st.ttype = -10
            s = third * dmin2
            if z(nn - 5) > z(nn - 7):
                return
            b1 = z(nn - 5) / z(nn - 7)
            b2 = b1
            if b2 != 0.0:
                i4 = 4 * n0 - 9 + pp
                while i4 >= 4 * i0 - 1 + pp:
                    if z(i4) > z(i4 - 2):
                        return
                    b1 *= z(i4) / z(i4 - 2)
                    b2 += b1
                    if hundrd * b1 < b2:
                        break
                    i4 -= 4
            b2 = sqrt(cnst3 * b2)
            a2 = dmin2 / fma(b2, b2, 1.0)
            gap2 = fma(-sqrt(z(nn - 11)), sqrt(z(nn - 9)), z(nn - 7) + z(nn - 9)) - a2
            if gap2 > 0.0 and gap2 > b2 * a2:
                s = fmax(s, a2 * fma(-((a2 * cnst2) * (b2 / gap2)), b2, 1.0))
            else:
                s = fmax(s, a2 * fma(-b2, cnst2, 1.0))
        else:
            s = qurtr * dmin2
            st.ttype = -11
    elif n0in > n0 + 2:
        s = _f(0.0)
        st.ttype = -12
    st.tau = s


def _dlasq5(st: _Dqds, z: F, eps) -> None:
    """``DLASQ5`` with ``IEEE = .TRUE.``, which ``DLASQ2`` always passes."""
    i0, n0, pp = st.i0, st.n0, st.pp
    if (n0 - i0 - 1) <= 0:
        return
    tau = st.tau
    sigma = st.sigma
    dthresh = eps * (sigma + tau)
    if tau < dthresh * 0.5:
        tau = _f(0.0)
    st.tau = tau
    zero_small = tau == 0.0
    j4 = 4 * i0 + pp - 3
    emin = z(j4 + 4)
    d = z(j4) - tau
    st.dmin = d
    st.dmin1 = -z(j4)
    j4 = 4 * i0
    if pp == 0:
        while j4 <= 4 * (n0 - 3):
            z.set(j4 - 2, d + z(j4 - 1))
            temp = z(j4 + 1) / z(j4 - 2)
            d = fma(d, temp, -tau)
            if zero_small and d < dthresh:
                d = _f(0.0)
            st.dmin = fmin(st.dmin, d)
            z.set(j4, z(j4 - 1) * temp)
            emin = fmin(z(j4), emin)
            j4 += 4
    else:
        while j4 <= 4 * (n0 - 3):
            z.set(j4 - 3, d + z(j4))
            temp = z(j4 + 2) / z(j4 - 3)
            d = fma(d, temp, -tau)
            if zero_small and d < dthresh:
                d = _f(0.0)
            st.dmin = fmin(st.dmin, d)
            z.set(j4 - 1, z(j4) * temp)
            emin = fmin(z(j4 - 1), emin)
            j4 += 4
    st.dn2 = d
    st.dmin2 = st.dmin
    j4 = 4 * (n0 - 2) - pp
    j4p2 = j4 + 2 * pp - 1
    z.set(j4 - 2, st.dn2 + z(j4p2))
    z.set(j4, z(j4p2 + 2) * (z(j4p2) / z(j4 - 2)))
    st.dn1 = fma(z(j4p2 + 2), st.dn2 / z(j4 - 2), -tau)
    st.dmin = fmin(st.dmin, st.dn1)
    st.dmin1 = st.dmin
    j4 += 4
    j4p2 = j4 + 2 * pp - 1
    z.set(j4 - 2, st.dn1 + z(j4p2))
    z.set(j4, z(j4p2 + 2) * (z(j4p2) / z(j4 - 2)))
    st.dn = fma(z(j4p2 + 2), st.dn1 / z(j4 - 2), -tau)
    st.dmin = fmin(st.dmin, st.dn)
    z.set(j4 + 2, st.dn)
    z.set(4 * n0 - pp, emin)


def _dlasq6(st: _Dqds, z: F) -> None:
    i0, n0, pp = st.i0, st.n0, st.pp
    if (n0 - i0 - 1) <= 0:
        return
    safmin = SAFMIN
    j4 = 4 * i0 + pp - 3
    emin = z(j4 + 4)
    d = z(j4)
    dmin = d
    j4 = 4 * i0
    while j4 <= 4 * (n0 - 3):
        a, b, c = (j4 - 2, j4 - 1, j4 + 1) if pp == 0 else (j4 - 3, j4, j4 + 2)
        out = j4 if pp == 0 else j4 - 1
        z.set(a, d + z(b))
        if z(a) == 0.0:
            z.set(out, 0.0)
            d = z(c)
            dmin = d
            emin = _f(0.0)
        elif safmin * z(c) < z(a) and safmin * z(a) < z(c):
            temp = z(c) / z(a)
            z.set(out, z(b) * temp)
            d *= temp
        else:
            z.set(out, z(c) * (z(b) / z(a)))
            d = z(c) * (d / z(a))
        dmin = fmin(dmin, d)
        emin = fmin(emin, z(out))
        j4 += 4
    dnm2 = d
    dmin2 = dmin
    j4 = 4 * (n0 - 2) - pp
    j4p2 = j4 + 2 * pp - 1
    z.set(j4 - 2, dnm2 + z(j4p2))
    if z(j4 - 2) == 0.0:
        z.set(j4, 0.0)
        dnm1 = z(j4p2 + 2)
        dmin = dnm1
        emin = _f(0.0)
    elif safmin * z(j4p2 + 2) < z(j4 - 2) and safmin * z(j4 - 2) < z(j4p2 + 2):
        temp = z(j4p2 + 2) / z(j4 - 2)
        z.set(j4, z(j4p2) * temp)
        dnm1 = dnm2 * temp
    else:
        z.set(j4, z(j4p2 + 2) * (z(j4p2) / z(j4 - 2)))
        dnm1 = z(j4p2 + 2) * (dnm2 / z(j4 - 2))
    dmin = fmin(dmin, dnm1)
    dmin1 = dmin
    j4 += 4
    j4p2 = j4 + 2 * pp - 1
    z.set(j4 - 2, dnm1 + z(j4p2))
    if z(j4 - 2) == 0.0:
        z.set(j4, 0.0)
        dn = z(j4p2 + 2)
        dmin = dn
        emin = _f(0.0)
    elif safmin * z(j4p2 + 2) < z(j4 - 2) and safmin * z(j4 - 2) < z(j4p2 + 2):
        temp = z(j4p2 + 2) / z(j4 - 2)
        z.set(j4, z(j4p2) * temp)
        dn = dnm1 * temp
    else:
        z.set(j4, z(j4p2 + 2) * (z(j4p2) / z(j4 - 2)))
        dn = z(j4p2 + 2) * (dnm1 / z(j4 - 2))
    dmin = fmin(dmin, dn)
    z.set(j4 + 2, dn)
    z.set(4 * n0 - pp, emin)
    st.dmin, st.dmin1, st.dmin2 = dmin, dmin1, dmin2
    st.dn, st.dn1, st.dn2 = dn, dnm1, dnm2


# ---------------------------------------------------------------------------
# stebz.rs: DSTEBZ ('A'), DLAEBZ, DLAGTF, DLAGTS (JOB = -1) and DSTEIN, the
# bisection and inverse iteration DSYEVR falls back to.


def _dlaebz(ijob, nitmax, n, mmax, minp, abstol, reltol, pivmin, d: F, e2: F, ab: F,
            c: F, mout: list, nab: I) -> int:  # fmt: skip
    """``DLAEBZ`` with ``NBMIN = 0`` for ``IJOB = 1`` (Sturm counts at the
    ends of the intervals) and ``IJOB = 2`` (bisection); ``mout[0]`` is
    ``MOUT``. Returns ``INFO``."""
    if ijob == 1:
        mout[0] = 0
        for ji in range(1, minp + 1):
            for jp in (1, 2):
                tmp1 = d(1) - ab.m(mmax, ji, jp)
                if abs(tmp1) < pivmin:
                    tmp1 = -pivmin
                nab.setm(mmax, ji, jp, 0)
                if tmp1 <= 0.0:
                    nab.setm(mmax, ji, jp, 1)
                for j in range(2, n + 1):
                    tmp1 = d(j) - e2(j - 1) / tmp1 - ab.m(mmax, ji, jp)
                    if abs(tmp1) < pivmin:
                        tmp1 = -pivmin
                    if tmp1 <= 0.0:
                        nab.setm(mmax, ji, jp, nab.m(mmax, ji, jp) + 1)
            mout[0] += nab.m(mmax, ji, 2) - nab.m(mmax, ji, 1)
        return 0
    kf = 1
    kl = minp
    for ji in range(1, minp + 1):
        c.set(ji, 0.5 * (ab.m(mmax, ji, 1) + ab.m(mmax, ji, 2)))
    for _jit in range(1, nitmax + 1):
        klnew = kl
        for ji in range(kf, kl + 1):
            tmp1 = c(ji)
            tmp2 = d(1) - tmp1
            itmp1 = 0
            if tmp2 <= pivmin:
                itmp1 = 1
                tmp2 = fmin(tmp2, -pivmin)
            for j in range(2, n + 1):
                tmp2 = d(j) - e2(j - 1) / tmp2 - tmp1
                if tmp2 <= pivmin:
                    itmp1 += 1
                    tmp2 = fmin(tmp2, -pivmin)
            itmp1 = min(nab.m(mmax, ji, 2), max(nab.m(mmax, ji, 1), itmp1))
            if itmp1 == nab.m(mmax, ji, 2):
                ab.setm(mmax, ji, 2, tmp1)
            elif itmp1 == nab.m(mmax, ji, 1):
                ab.setm(mmax, ji, 1, tmp1)
            elif klnew < mmax:
                klnew += 1
                ab.setm(mmax, klnew, 2, ab.m(mmax, ji, 2))
                nab.setm(mmax, klnew, 2, nab.m(mmax, ji, 2))
                ab.setm(mmax, klnew, 1, tmp1)
                nab.setm(mmax, klnew, 1, itmp1)
                ab.setm(mmax, ji, 2, tmp1)
                nab.setm(mmax, ji, 2, itmp1)
            else:
                return mmax + 1
        kl = klnew
        kfnew = kf
        for ji in range(kf, kl + 1):
            tmp1 = abs(ab.m(mmax, ji, 2) - ab.m(mmax, ji, 1))
            tmp2 = fmax(abs(ab.m(mmax, ji, 2)), abs(ab.m(mmax, ji, 1)))
            if (tmp1 < fmax(fmax(abstol, pivmin), reltol * tmp2)
                    or nab.m(mmax, ji, 1) >= nab.m(mmax, ji, 2)):  # fmt: skip
                if ji > kfnew:
                    tmp1 = ab.m(mmax, ji, 1)
                    tmp2 = ab.m(mmax, ji, 2)
                    itmp1 = nab.m(mmax, ji, 1)
                    itmp2 = nab.m(mmax, ji, 2)
                    ab.setm(mmax, ji, 1, ab.m(mmax, kfnew, 1))
                    ab.setm(mmax, ji, 2, ab.m(mmax, kfnew, 2))
                    nab.setm(mmax, ji, 1, nab.m(mmax, kfnew, 1))
                    nab.setm(mmax, ji, 2, nab.m(mmax, kfnew, 2))
                    ab.setm(mmax, kfnew, 1, tmp1)
                    ab.setm(mmax, kfnew, 2, tmp2)
                    nab.setm(mmax, kfnew, 1, itmp1)
                    nab.setm(mmax, kfnew, 2, itmp2)
                kfnew += 1
        kf = kfnew
        for ji in range(kf, kl + 1):
            c.set(ji, 0.5 * (ab.m(mmax, ji, 1) + ab.m(mmax, ji, 2)))
        if kf > kl:
            break
    mout[0] = kl
    return max(kl + 1 - kf, 0)


def dstebz_all(order_b, n, abstol, d: F, e: F, w: F, iblock: I, isplit: I, work: F,
               iwork: I):  # fmt: skip
    """``DSTEBZ('A', 'B' or 'E')``: every eigenvalue by bisection. Returns
    ``(M, NSPLIT, INFO)``."""
    ncnvrg = False
    if n == 0:
        return 0, 0, 0
    safemn = SAFMIN
    ulp = PREC
    rtoli = ulp * 2.0
    if n == 1:
        isplit.set(1, 1)
        w.set(1, d(1))
        iblock.set(1, 1)
        return 1, 1, 0
    nsplit = 1
    work.set(n, 0.0)
    pivmin = _f(1.0)
    for j in range(2, n + 1):
        tmp1 = e(j - 1) * e(j - 1)
        if fma(abs(d(j) * d(j - 1)), ulp * ulp, safemn) > tmp1:
            isplit.set(nsplit, j - 1)
            nsplit += 1
            work.set(j - 1, 0.0)
        else:
            work.set(j - 1, tmp1)
            pivmin = fmax(pivmin, tmp1)
    isplit.set(nsplit, n)
    pivmin = pivmin * safemn
    m = 0
    iend = 0
    iout = [0]
    im = [0]
    for jb in range(1, nsplit + 1):
        ioff = iend
        ibegin = ioff + 1
        iend = isplit(jb)
        in_ = iend - ioff
        if in_ == 1:
            m += 1
            w.set(m, d(ibegin))
            iblock.set(m, jb)
            continue
        gu = d(ibegin)
        gl = d(ibegin)
        tmp1 = _f(0.0)
        for j in range(ibegin, iend):
            tmp2 = abs(e(j))
            gu = fmax(gu, d(j) + tmp1 + tmp2)
            gl = fmin(gl, d(j) - tmp1 - tmp2)
            tmp1 = tmp2
        gu = fmax(gu, d(iend) + tmp1)
        gl = fmin(gl, d(iend) - tmp1)
        bnorm = fmax(abs(gl), abs(gu))
        spread = bnorm * 2.1 * ulp
        fin = _f(in_)
        gl = fma(-pivmin, 2.1, fma(-spread, fin, gl))
        gu = fma(pivmin, 2.1, fma(spread, fin, gu))
        atoli = ulp * fmax(abs(gl), abs(gu)) if abstol <= 0.0 else _f(abstol)
        work.set(n + 1, gl)
        work.set(n + in_ + 1, gu)
        _dlaebz(1, 0, in_, in_, 1, atoli, rtoli, pivmin, d.p(ibegin), work.p(ibegin),
                work.p(n + 1), work.p(n + 2 * in_ + 1), im, iwork)  # fmt: skip
        iwoff = m - iwork(1)
        itmax = (
            _as_i32((math.log(gu - gl + pivmin) - math.log(pivmin)) / math.log(2.0)) + 2
        )
        iinfo = _dlaebz(2, itmax, in_, in_, 1, atoli, rtoli, pivmin, d.p(ibegin),
                        work.p(ibegin), work.p(n + 1), work.p(n + 2 * in_ + 1), iout,
                        iwork)  # fmt: skip
        for j in range(1, iout[0] + 1):
            tmp1 = 0.5 * (work(j + n) + work(j + in_ + n))
            if j > iout[0] - iinfo:
                ncnvrg = True
                ib = -jb
            else:
                ib = jb
            for je in range(iwork(j) + 1 + iwoff, iwork(j + in_) + iwoff + 1):
                w.set(je, tmp1)
                iblock.set(je, ib)
        m += im[0]
    if not order_b and nsplit > 1:
        for je in range(1, m):
            ie = 0
            tmp1 = w(je)
            for j in range(je + 1, m + 1):
                if w(j) < tmp1:
                    ie = j
                    tmp1 = w(j)
            if ie != 0:
                itmp1 = iblock(ie)
                w.set(ie, w(je))
                iblock.set(ie, iblock(je))
                w.set(je, tmp1)
                iblock.set(je, itmp1)
    return m, nsplit, 1 if ncnvrg else 0


def _dlagtf(n, a: F, lam, b: F, c: F, tol, d: F, in_: I) -> None:
    """``DLAGTF``: ``T - lam I = P L U`` in place."""
    if n == 0:
        return
    a.set(1, a(1) - lam)
    in_.set(n, 0)
    if n == 1:
        if a(1) == 0.0:
            in_.set(1, 1)
        return
    tl = fmax(tol, EPS)
    scale1 = abs(a(1)) + abs(b(1))
    for k in range(1, n):
        a.set(k + 1, a(k + 1) - lam)
        scale2 = abs(c(k)) + abs(a(k + 1))
        if k < n - 1:
            scale2 = scale2 + abs(b(k + 1))
        piv1 = _f(0.0) if a(k) == 0.0 else abs(a(k)) / scale1
        if c(k) == 0.0:
            in_.set(k, 0)
            piv2 = _f(0.0)
            scale1 = scale2
            if k < n - 1:
                d.set(k, 0.0)
        else:
            piv2 = abs(c(k)) / scale2
            if piv2 <= piv1:
                in_.set(k, 0)
                scale1 = scale2
                c.set(k, c(k) / a(k))
                a.set(k + 1, fma(-c(k), b(k), a(k + 1)))
                if k < n - 1:
                    d.set(k, 0.0)
            else:
                in_.set(k, 1)
                mult = a(k) / c(k)
                a.set(k, c(k))
                temp = a(k + 1)
                a.set(k + 1, fma(-mult, temp, b(k)))
                if k < n - 1:
                    d.set(k, b(k + 1))
                    b.set(k + 1, -mult * d(k))
                b.set(k, temp)
                c.set(k, mult)
        if fmax(piv1, piv2) <= tl and in_(n) == 0:
            in_.set(n, k)
    if abs(a(n)) <= scale1 * tl and in_(n) == 0:
        in_.set(n, n)


def _dlagts_m1(n, a: F, b: F, c: F, d: F, in_: I, y: F, tol: list) -> None:
    """``DLAGTS(-1)``: solve with :func:`_dlagtf`'s factors, perturbing
    tiny pivots; ``tol[0]`` is ``TOL``, set on entry when ``<= 0``."""
    if n == 0:
        return
    sfmin = SAFMIN
    bignum = 1.0 / sfmin
    if tol[0] <= 0.0:
        t = abs(a(1))
        if n > 1:
            t = fmax(fmax(t, abs(a(2))), abs(b(1)))
        for k in range(3, n + 1):
            t = fmax(fmax(fmax(t, abs(a(k))), abs(b(k - 1))), abs(d(k - 2)))
        t = t * EPS
        if t == 0.0:
            t = EPS
        tol[0] = t
    for k in range(2, n + 1):
        if in_(k - 1) == 0:
            y.set(k, fma(-c(k - 1), y(k - 1), y(k)))
        else:
            temp = y(k - 1)
            y.set(k - 1, y(k))
            y.set(k, fma(-c(k - 1), y(k - 1), temp))
    for k in range(n, 0, -1):
        if k <= n - 2:
            temp = fma(-d(k), y(k + 2), fma(-b(k), y(k + 1), y(k)))
        elif k == n - 1:
            temp = fma(-b(k), y(k + 1), y(k))
        else:
            temp = y(k)
        ak = a(k)
        pert = sign(tol[0], ak)
        while True:
            absak = abs(ak)
            if absak < 1.0:
                if absak < sfmin:
                    if absak == 0.0 or abs(temp) * sfmin > absak:
                        ak = ak + pert
                        pert = pert * 2.0
                        continue
                    temp = temp * bignum
                    ak = ak * bignum
                elif abs(temp) > absak * bignum:
                    ak = ak + pert
                    pert = pert * 2.0
                    continue
            break
        y.set(k, temp / ak)


def dstein(n, d: F, e: F, m, w: F, iblock: I, isplit: I, z: F, ldz, work: F,
           iwork: I, ifail: I) -> int:  # fmt: skip
    """``DSTEIN``: inverse iteration for the eigenvectors of the ``m``
    eigenvalues :func:`dstebz_all` returned in block order. Returns
    ``INFO``; ``-5``/``-6`` for the argument errors ``XERBLA`` reports."""
    maxits = 5
    extra = 2
    info = 0
    for i in range(1, m + 1):
        ifail.set(i, 0)
    for j in range(2, m + 1):
        if iblock(j) < iblock(j - 1):
            return -6
        if iblock(j) == iblock(j - 1) and w(j) < w(j - 1):
            return -5
    if n == 0 or m == 0:
        return 0
    if n == 1:
        z.setm(ldz, 1, 1, 1.0)
        return 0
    eps = PREC
    iseed = [1, 1, 1, 1]
    indrv1 = 0
    indrv2 = indrv1 + n
    indrv3 = indrv2 + n
    indrv4 = indrv3 + n
    indrv5 = indrv4 + n
    j1 = 1
    xjm = _f(0.0)
    onenrm = _f(0.0)
    ortol = _f(0.0)
    dtpcrt = _f(0.0)
    gpind = 0
    for nblk in range(1, iblock(m) + 1):
        b1 = 1 if nblk == 1 else isplit(nblk - 1) + 1
        bn = isplit(nblk)
        blksiz = bn - b1 + 1
        if blksiz != 1:
            gpind = j1
            onenrm = abs(d(b1)) + abs(e(b1))
            onenrm = fmax(onenrm, abs(d(bn)) + abs(e(bn - 1)))
            for i in range(b1 + 1, bn):
                onenrm = fmax(onenrm, abs(d(i)) + abs(e(i - 1)) + abs(e(i)))
            ortol = 1.0e-3 * onenrm
            dtpcrt = sqrt(1.0e-1 / _f(blksiz))
        jblk = 0
        for j in range(j1, m + 1):
            if iblock(j) != nblk:
                j1 = j
                break
            jblk += 1
            xj = w(j)
            if blksiz == 1:
                work.set(indrv1 + 1, 1.0)
            else:
                if jblk > 1:
                    eps1 = abs(eps * xj)
                    pertol = 10.0 * eps1
                    sep = xj - xjm
                    if sep < pertol:
                        xj = xjm + pertol
                its = 0
                nrmchk = 0
                dlarnv2(iseed, blksiz, work.p(indrv1 + 1))
                dcopy(blksiz, d.p(b1), 1, work.p(indrv4 + 1), 1)
                dcopy(blksiz - 1, e.p(b1), 1, work.p(indrv2 + 2), 1)
                dcopy(blksiz - 1, e.p(b1), 1, work.p(indrv3 + 1), 1)
                tol = [_f(0.0)]
                _dlagtf(blksiz, work.p(indrv4 + 1), xj, work.p(indrv2 + 2),
                        work.p(indrv3 + 1), tol[0], work.p(indrv5 + 1), iwork)  # fmt: skip
                converged = False
                while True:
                    its += 1
                    if its > maxits:
                        break
                    jmax = idamax(blksiz, work.p(indrv1 + 1), 1)
                    scl = (_f(blksiz) * onenrm * fmax(eps, abs(work(indrv4 + blksiz)))
                           / abs(work(indrv1 + jmax)))  # fmt: skip
                    dscal(blksiz, scl, work.p(indrv1 + 1), 1)
                    _dlagts_m1(blksiz, work.p(indrv4 + 1), work.p(indrv2 + 2),
                               work.p(indrv3 + 1), work.p(indrv5 + 1), iwork,
                               work.p(indrv1 + 1), tol)  # fmt: skip
                    if jblk != 1:
                        if abs(xj - xjm) > ortol:
                            gpind = j
                        if gpind != j:
                            for i in range(gpind, j):
                                ztr = -ddot(blksiz, work.p(indrv1 + 1), 1,
                                            z.pm(ldz, b1, i), 1)  # fmt: skip
                                daxpy(blksiz, ztr, z.pm(ldz, b1, i), 1,
                                      work.p(indrv1 + 1), 1)  # fmt: skip
                    jmax = idamax(blksiz, work.p(indrv1 + 1), 1)
                    nrm = abs(work(indrv1 + jmax))
                    if nrm < dtpcrt:
                        continue
                    nrmchk += 1
                    if nrmchk < extra + 1:
                        continue
                    converged = True
                    break
                if not converged:
                    info += 1
                    ifail.set(info, j)
                scl = 1.0 / dnrm2(blksiz, work.p(indrv1 + 1), 1)
                jmax = idamax(blksiz, work.p(indrv1 + 1), 1)
                if work(indrv1 + jmax) < 0.0:
                    scl = -scl
                dscal(blksiz, scl, work.p(indrv1 + 1), 1)
            for i in range(1, n + 1):
                z.setm(ldz, i, j, 0.0)
            for i in range(1, blksiz + 1):
                z.setm(ldz, b1 + i - 1, j, work(indrv1 + i))
            xjm = xj
    return info


# ---------------------------------------------------------------------------
# sytrd.rs, ormtr.rs, syevr.rs: DSYTRD and DORMTR ('L'), DSYEVR ('A', 'L').

_SYTRD_NB = 32
_SYTRD_NBMIN = 2
_SYTRD_NX = 32
_SYEVR_NB = 32


def dlansy_m_lower(n, a: F, lda):
    """``DLANSY('M', 'L')``: the largest absolute entry of the lower
    triangle (a NaN entry is returned as the norm)."""
    value = _f(0.0)
    for j in range(1, n + 1):
        for i in range(j, n + 1):
            s = abs(a.m(lda, i, j))
            if value < s or math.isnan(s):
                value = s
    return value


def dsytd2_lower(n, a: F, lda, d: F, e: F, tau: F) -> None:
    """``DSYTD2`` with ``UPLO = 'L'``."""
    if n <= 0:
        return
    for i in range(1, n):
        taui = dlarfg(n - i, a.pm(lda, i + 1, i), a.pm(lda, min(i + 2, n), i), 1)
        e.set(i, a.m(lda, i + 1, i))
        if taui != 0.0:
            a.setm(lda, i + 1, i, 1.0)
            dsymv(b"L", n - i, taui, a.pm(lda, i + 1, i + 1), lda, a.pm(lda, i + 1, i), 1,
                  0.0, tau.p(i), 1)  # fmt: skip
            alpha = -0.5 * taui * ddot(n - i, tau.p(i), 1, a.pm(lda, i + 1, i), 1)
            daxpy(n - i, alpha, a.pm(lda, i + 1, i), 1, tau.p(i), 1)
            dsyr2(b"L", n - i, -1.0, a.pm(lda, i + 1, i), 1, tau.p(i), 1,
                  a.pm(lda, i + 1, i + 1), lda)  # fmt: skip
            a.setm(lda, i + 1, i, e(i))
        d.set(i, a.m(lda, i, i))
        tau.set(i, taui)
    d.set(n, a.m(lda, n, n))


def _dlatrd_lower(n, nb, a: F, lda, e: F, tau: F, w: F, ldw) -> None:
    if n <= 0:
        return
    for i in range(1, nb + 1):
        dgemv(b"N", n - i + 1, i - 1, -1.0, a.pm(lda, i, 1), lda, w.pm(ldw, i, 1), ldw,
              1.0, a.pm(lda, i, i), 1)  # fmt: skip
        dgemv(b"N", n - i + 1, i - 1, -1.0, w.pm(ldw, i, 1), ldw, a.pm(lda, i, 1), lda,
              1.0, a.pm(lda, i, i), 1)  # fmt: skip
        if i < n:
            tau.set(
                i, dlarfg(n - i, a.pm(lda, i + 1, i), a.pm(lda, min(i + 2, n), i), 1)
            )
            e.set(i, a.m(lda, i + 1, i))
            a.setm(lda, i + 1, i, 1.0)
            dsymv(b"L", n - i, 1.0, a.pm(lda, i + 1, i + 1), lda, a.pm(lda, i + 1, i), 1,
                  0.0, w.pm(ldw, i + 1, i), 1)  # fmt: skip
            dgemv(b"T", n - i, i - 1, 1.0, w.pm(ldw, i + 1, 1), ldw, a.pm(lda, i + 1, i),
                  1, 0.0, w.pm(ldw, 1, i), 1)  # fmt: skip
            dgemv(b"N", n - i, i - 1, -1.0, a.pm(lda, i + 1, 1), lda, w.pm(ldw, 1, i), 1,
                  1.0, w.pm(ldw, i + 1, i), 1)  # fmt: skip
            dgemv(b"T", n - i, i - 1, 1.0, a.pm(lda, i + 1, 1), lda, a.pm(lda, i + 1, i),
                  1, 0.0, w.pm(ldw, 1, i), 1)  # fmt: skip
            dgemv(b"N", n - i, i - 1, -1.0, w.pm(ldw, i + 1, 1), ldw, w.pm(ldw, 1, i), 1,
                  1.0, w.pm(ldw, i + 1, i), 1)  # fmt: skip
            dscal(n - i, tau(i), w.pm(ldw, i + 1, i), 1)
            alpha = (
                -0.5
                * tau(i)
                * ddot(n - i, w.pm(ldw, i + 1, i), 1, a.pm(lda, i + 1, i), 1)
            )
            daxpy(n - i, alpha, a.pm(lda, i + 1, i), 1, w.pm(ldw, i + 1, i), 1)


def dsytrd_lower(n, a: F, lda, d: F, e: F, tau: F, work: F, lwork) -> None:
    """``DSYTRD`` with ``UPLO = 'L'``: ``DLATRD`` panels of ``NB`` columns
    (cut to ``lwork / n`` when the workspace is short), the last block by
    ``DSYTD2``."""
    if n == 0:
        return
    nb = _SYTRD_NB
    nx = n
    ldwork = 1
    if nb > 1 and nb < n:
        nx = max(nb, _SYTRD_NX)
        if nx < n:
            ldwork = n
            if lwork < ldwork * nb:
                nb = max(lwork // ldwork, 1)
                if nb < _SYTRD_NBMIN:
                    nx = n
        else:
            nx = n
    else:
        nb = 1
    i = 1
    while i <= n - nx:
        _dlatrd_lower(
            n - i + 1, nb, a.pm(lda, i, i), lda, e.p(i), tau.p(i), work, ldwork
        )
        dsyr2k(b"L", b"N", n - i - nb + 1, nb, -1.0, a.pm(lda, i + nb, i), lda,
               work.p(nb + 1), ldwork, 1.0, a.pm(lda, i + nb, i + nb), lda)  # fmt: skip
        for j in range(i, i + nb):
            a.setm(lda, j + 1, j, e(j))
            d.set(j, a.m(lda, j, j))
        i += nb
    dsytd2_lower(n - i + 1, a.pm(lda, i, i), lda, d.p(i), e.p(i), tau.p(i))


def dormtr_lln(m, n, a: F, lda, tau: F, c: F, ldc, work: F, lwork) -> None:
    """``DORMTR('L', 'L', 'N')``: ``C := Q C`` for the ``Q`` of ``DSYTRD`` on
    the lower triangle."""
    nq = m
    if m == 0 or n == 0 or nq == 1:
        return
    dormqr_l(b"N", m - 1, n, nq - 1, a.pm(lda, 2, 1), lda, tau, c.pm(ldc, 2, 1), ldc,
             work, lwork)  # fmt: skip


def dsyevr_lwork(n) -> tuple[int, int]:
    """``(LWORK, LIWORK)`` that ``DSYEVR``'s workspace query returns."""
    lwmin = max(26 * n, 1)
    liwmin = max(10 * n, 1)
    return max((_SYEVR_NB + 1) * n, lwmin), liwmin


def dsyevr_all_lower(wantz, n, a: F, lda, w: F, z: F, ldz, isuppz: I, work: F, lwork,
                     iwork: I):  # fmt: skip
    """``DSYEVR('V' or 'N', 'A', 'L')`` with ``abstol = 0``, falling back
    to :func:`dstebz_all` and :func:`dstein` when ``DSTEMR`` or ``DSTERF``
    fails. Returns ``(M, INFO)``."""
    m = 0
    if n == 0:
        return 0, 0
    if n == 1:
        w.set(1, a.m(lda, 1, 1))
        if wantz:
            z.setm(ldz, 1, 1, 1.0)
            isuppz.set(1, 1)
            isuppz.set(2, 1)
        return 1, 0
    safmin = SAFMIN
    eps = PREC
    smlnum = safmin / eps
    bignum = 1.0 / smlnum
    rmin = sqrt(smlnum)
    rmax = fmin(sqrt(bignum), 1.0 / sqrt(sqrt(safmin)))
    iscale = 0
    sigma = _f(0.0)
    anrm = dlansy_m_lower(n, a, lda)
    if anrm > 0.0 and anrm < rmin:
        iscale = 1
        sigma = rmin / anrm
    elif anrm > rmax:
        iscale = 1
        sigma = rmax / anrm
    if iscale == 1:
        for j in range(1, n + 1):
            dscal(n - j + 1, sigma, a.pm(lda, j, j), 1)
    indtau = 1
    indd = indtau + n
    inde = indd + n
    inddd = inde + n
    indee = inddd + n
    indwk = indee + n
    llwork = lwork - indwk + 1
    dsytrd_lower(n, a, lda, work.p(indd), work.p(inde), work.p(indtau), work.p(indwk),
                 llwork)  # fmt: skip
    if not wantz:
        dcopy(n, work.p(indd), 1, w, 1)
        dcopy(n - 1, work.p(inde), 1, work.p(indee), 1)
        info = dsterf(n, w, work.p(indee))
    else:
        dcopy(n - 1, work.p(inde), 1, work.p(indee), 1)
        dcopy(n, work.p(indd), 1, work.p(inddd), 1)
        tryrac = [0.0 <= 2.0 * n * eps]
        m, info = dstemr_all(True, n, work.p(inddd), work.p(indee), w, z, ldz, isuppz,
                             tryrac, work.p(indwk), iwork)  # fmt: skip
        if info == 0:
            indwkn = inde
            dormtr_lln(n, m, a, lda, work.p(indtau), z, ldz, work.p(indwkn),
                       lwork - indwkn + 1)  # fmt: skip
    if info == 0:
        m = n
    else:
        indibl = 1
        indisp = indibl + n
        indifl = indisp + n
        indiwo = indifl + n
        m, _nsplit, info = dstebz_all(wantz, n, 0.0, work.p(indd), work.p(inde), w,
                                      iwork.p(indibl), iwork.p(indisp), work.p(indwk),
                                      iwork.p(indiwo))  # fmt: skip
        if wantz:
            info = dstein(n, work.p(indd), work.p(inde), m, w, iwork.p(indibl),
                          iwork.p(indisp), z, ldz, work.p(indwk), iwork.p(indiwo),
                          iwork.p(indifl))  # fmt: skip
            if info < 0:
                return m, info
            indwkn = inde
            dormtr_lln(n, m, a, lda, work.p(indtau), z, ldz, work.p(indwkn),
                       lwork - indwkn + 1)  # fmt: skip
    if iscale == 1:
        imax = m if info == 0 else info - 1
        dscal(imax, 1.0 / sigma, w, 1)
    if wantz:
        for j in range(1, m):
            i = 0
            tmp1 = w(j)
            for jj in range(j + 1, m + 1):
                if w(jj) < tmp1:
                    i = jj
                    tmp1 = w(jj)
            if i != 0:
                w.set(i, w(j))
                w.set(j, tmp1)
                dswap(n, z.pm(ldz, 1, i), 1, z.pm(ldz, 1, j), 1)
    return m, info


# ---------------------------------------------------------------------------
# gesdd.rs: DGESDD and the reductions it drives (QR, LQ, DGEBRD, DORMBR,
# DORGBR).

_SVD_NB = 32
_SVD_NBMIN = 2
_SVD_NX = 128


def _dlarf1f_right(m, n, v: F, incv, tau, c: F, ldc, work: F) -> None:
    """``DLARF1F`` with ``SIDE = 'R'``: ``C := C H``, ``v(1)`` taken as 1."""
    lastv = 1
    lastc = 0
    if tau != 0.0:
        lastv = n
        i = 1 + (lastv - 1) * incv if incv > 0 else 1
        while lastv > 1 and v(i) == 0.0:
            lastv -= 1
            i -= incv
        lastc = _iladlr(m, lastv, c, ldc)
    if lastc == 0:
        return
    if lastv == 1:
        dscal(lastc, 1.0 - tau, c, 1)
    else:
        dgemv(b"N", lastc, lastv - 1, 1.0, c.pm(ldc, 1, 2), ldc, v.p(1 + incv), incv, 0.0,
              work, 1)  # fmt: skip
        daxpy(lastc, 1.0, c, 1, work, 1)
        daxpy(lastc, -tau, work, 1, c, 1)
        dger(lastc, lastv - 1, -tau, work, 1, v.p(1 + incv), incv, c.pm(ldc, 1, 2), ldc)


def _dlarft_fr(n, k, v: F, ldv, tau: F, t: F, ldt) -> None:
    """``DLARFT`` with ``DIRECT = 'F'``, ``STOREV = 'R'`` (recursive)."""
    if n == 0 or k == 0:
        return
    if n == 1 or k == 1:
        t.setm(ldt, 1, 1, tau(1))
        return
    l = k // 2
    _dlarft_fr(n, l, v, ldv, tau, t, ldt)
    _dlarft_fr(n - l, k - l, v.pm(ldv, l + 1, l + 1), ldv, tau.p(l + 1),
               t.pm(ldt, l + 1, l + 1), ldt)  # fmt: skip
    dlacpy(b"A", l, k - l, v.pm(ldv, 1, l + 1), ldv, t.pm(ldt, 1, l + 1), ldt)
    dtrmm(b"R", b"U", b"T", b"U", l, k - l, 1.0, v.pm(ldv, l + 1, l + 1), ldv,
          t.pm(ldt, 1, l + 1), ldt)  # fmt: skip
    dgemm(b"N", b"T", l, k - l, n - k, 1.0, v.pm(ldv, 1, k + 1), ldv,
          v.pm(ldv, l + 1, k + 1), ldv, 1.0, t.pm(ldt, 1, l + 1), ldt)  # fmt: skip
    dtrmm(b"L", b"U", b"N", b"N", l, k - l, -1.0, t, ldt, t.pm(ldt, 1, l + 1), ldt)
    dtrmm(b"R", b"U", b"N", b"N", l, k - l, 1.0, t.pm(ldt, l + 1, l + 1), ldt,
          t.pm(ldt, 1, l + 1), ldt)  # fmt: skip


def _dlarfb_rfr(trans, m, n, k, v: F, ldv, t: F, ldt, c: F, ldc, work: F,
                ldwork) -> None:  # fmt: skip
    """``DLARFB`` with ``SIDE = 'R'``, ``DIRECT = 'F'``, ``STOREV = 'R'``."""
    if m <= 0 or n <= 0:
        return
    for j in range(1, k + 1):
        dcopy(m, c.pm(ldc, 1, j), 1, work.pm(ldwork, 1, j), 1)
    dtrmm(b"R", b"U", b"T", b"U", m, k, 1.0, v, ldv, work, ldwork)
    if n > k:
        dgemm(b"N", b"T", m, k, n - k, 1.0, c.pm(ldc, 1, k + 1), ldc,
              v.pm(ldv, 1, k + 1), ldv, 1.0, work, ldwork)  # fmt: skip
    dtrmm(b"R", b"U", trans, b"N", m, k, 1.0, t, ldt, work, ldwork)
    if n > k:
        dgemm(b"N", b"N", m, n - k, k, -1.0, work, ldwork, v.pm(ldv, 1, k + 1), ldv,
              1.0, c.pm(ldc, 1, k + 1), ldc)  # fmt: skip
    dtrmm(b"R", b"U", b"N", b"U", m, k, 1.0, v, ldv, work, ldwork)
    for j in range(1, k + 1):
        for i in range(1, m + 1):
            c.setm(ldc, i, j, c.m(ldc, i, j) - work.m(ldwork, i, j))


def _dgeqrf_lwork(m, n) -> int:
    return 1 if min(m, n) == 0 else n * _SVD_NB


def _block_sizes(k, ld, lwork):
    """The ``NB``, ``NBMIN``, ``NX`` and ``LDWORK`` of the blocked QR/LQ
    routines (``DGEQRF``, ``DORGQR``, ``DGELQF``, ``DORGLQ``)."""
    nb = _SVD_NB
    nbmin = 2
    nx = 0
    ldwork = ld
    if nb > 1 and nb < k:
        nx = max(0, _SVD_NX)
        if nx < k:
            ldwork = ld
            if lwork < ldwork * nb:
                nb = lwork // ldwork
                nbmin = max(2, _SVD_NBMIN)
    return nb, nbmin, nx, ldwork


def _dorg2r(m, n, k, a: F, lda, tau: F, work: F) -> None:
    if n <= 0:
        return
    for j in range(k + 1, n + 1):
        for l in range(1, m + 1):
            a.setm(lda, l, j, 0.0)
        a.setm(lda, j, j, 1.0)
    i = k
    while i >= 1:
        if i < n:
            dlarf1f_left(m - i + 1, n - i, a.pm(lda, i, i), 1, tau(i), a.pm(lda, i, i + 1),
                         lda, work)  # fmt: skip
        if i < m:
            dscal(m - i, -tau(i), a.pm(lda, i + 1, i), 1)
        a.setm(lda, i, i, 1.0 - tau(i))
        for l in range(1, i):
            a.setm(lda, l, i, 0.0)
        i -= 1


def _dorgqr_lwork(n) -> int:
    return max(n, 1) * _SVD_NB


def _dorgqr(m, n, k, a: F, lda, tau: F, work: F, lwork) -> None:
    if n <= 0:
        return
    nb, nbmin, nx, ldwork = _block_sizes(k, n, lwork)
    if nb >= nbmin and nb < k and nx < k:
        ki = ((k - nx - 1) // nb) * nb
        kk = min(k, ki + nb)
        for j in range(kk + 1, n + 1):
            for i in range(1, kk + 1):
                a.setm(lda, i, j, 0.0)
    else:
        ki = 0
        kk = 0
    if kk < n:
        _dorg2r(
            m - kk, n - kk, k - kk, a.pm(lda, kk + 1, kk + 1), lda, tau.p(kk + 1), work
        )
    if kk > 0:
        i = ki + 1
        while i >= 1:
            ib = min(nb, k - i + 1)
            if i + ib <= n:
                dlarft_fc(m - i + 1, ib, a.pm(lda, i, i), lda, tau.p(i), work, ldwork)
                dlarfb_lfc(b"N", m - i + 1, n - i - ib + 1, ib, a.pm(lda, i, i), lda, work,
                           ldwork, a.pm(lda, i, i + ib), lda, work.p(ib + 1),
                           ldwork)  # fmt: skip
            _dorg2r(m - i + 1, ib, ib, a.pm(lda, i, i), lda, tau.p(i), work)
            for j in range(i, i + ib):
                for l in range(1, i):
                    a.setm(lda, l, j, 0.0)
            i -= nb


def _dgelq2(m, n, a: F, lda, tau: F, work: F) -> None:
    k = min(m, n)
    for i in range(1, k + 1):
        tau.set(i, dlarfg(n - i + 1, a.pm(lda, i, i), a.pm(lda, i, min(i + 1, n)), lda))
        if i < m:
            _dlarf1f_right(m - i, n - i + 1, a.pm(lda, i, i), lda, tau(i),
                           a.pm(lda, i + 1, i), lda, work)  # fmt: skip


def _dgelqf_lwork(m, n) -> int:
    return 1 if min(m, n) == 0 else m * _SVD_NB


def _dgelqf(m, n, a: F, lda, tau: F, work: F, lwork) -> None:
    k = min(m, n)
    if k == 0:
        return
    nb, nbmin, nx, ldwork = _block_sizes(k, m, lwork)
    i = 1
    if nb >= nbmin and nb < k and nx < k:
        while i <= k - nx:
            ib = min(k - i + 1, nb)
            _dgelq2(ib, n - i + 1, a.pm(lda, i, i), lda, tau.p(i), work)
            if i + ib <= m:
                _dlarft_fr(n - i + 1, ib, a.pm(lda, i, i), lda, tau.p(i), work, ldwork)
                _dlarfb_rfr(b"N", m - i - ib + 1, n - i + 1, ib, a.pm(lda, i, i), lda,
                            work, ldwork, a.pm(lda, i + ib, i), lda, work.p(ib + 1),
                            ldwork)  # fmt: skip
            i += nb
    if i <= k:
        _dgelq2(m - i + 1, n - i + 1, a.pm(lda, i, i), lda, tau.p(i), work)


def _dorgl2(m, n, k, a: F, lda, tau: F, work: F) -> None:
    if m <= 0:
        return
    if k < m:
        for j in range(1, n + 1):
            for l in range(k + 1, m + 1):
                a.setm(lda, l, j, 0.0)
            if j > k and j <= m:
                a.setm(lda, j, j, 1.0)
    i = k
    while i >= 1:
        if i < n:
            if i < m:
                _dlarf1f_right(m - i, n - i + 1, a.pm(lda, i, i), lda, tau(i),
                               a.pm(lda, i + 1, i), lda, work)  # fmt: skip
            dscal(n - i, -tau(i), a.pm(lda, i, i + 1), lda)
        a.setm(lda, i, i, 1.0 - tau(i))
        for l in range(1, i):
            a.setm(lda, i, l, 0.0)
        i -= 1


def _dorglq_lwork(m) -> int:
    return max(m, 1) * _SVD_NB


def _dorglq(m, n, k, a: F, lda, tau: F, work: F, lwork) -> None:
    if m <= 0:
        return
    nb, nbmin, nx, ldwork = _block_sizes(k, m, lwork)
    if nb >= nbmin and nb < k and nx < k:
        ki = ((k - nx - 1) // nb) * nb
        kk = min(k, ki + nb)
        for j in range(1, kk + 1):
            for i in range(kk + 1, m + 1):
                a.setm(lda, i, j, 0.0)
    else:
        ki = 0
        kk = 0
    if kk < m:
        _dorgl2(
            m - kk, n - kk, k - kk, a.pm(lda, kk + 1, kk + 1), lda, tau.p(kk + 1), work
        )
    if kk > 0:
        i = ki + 1
        while i >= 1:
            ib = min(nb, k - i + 1)
            if i + ib <= m:
                _dlarft_fr(n - i + 1, ib, a.pm(lda, i, i), lda, tau.p(i), work, ldwork)
                _dlarfb_rfr(b"T", m - i - ib + 1, n - i + 1, ib, a.pm(lda, i, i), lda,
                            work, ldwork, a.pm(lda, i + ib, i), lda, work.p(ib + 1),
                            ldwork)  # fmt: skip
            _dorgl2(ib, n - i + 1, ib, a.pm(lda, i, i), lda, tau.p(i), work)
            for j in range(1, i):
                for l in range(i, i + ib):
                    a.setm(lda, l, j, 0.0)
            i -= nb


def _dorml2_r(trans, m, n, k, a: F, lda, tau: F, c: F, ldc, work: F) -> None:
    if m == 0 or n == 0 or k == 0:
        return
    notran = lsame(trans, b"N")
    i1, i3 = (1, 1) if not notran else (k, -1)
    i = i1
    while 1 <= i <= k:
        _dlarf1f_right(m, n - i + 1, a.pm(lda, i, i), lda, tau(i), c.pm(ldc, 1, i), ldc,
                       work)  # fmt: skip
        i += i3


def _dormlq_r(trans, m, n, k, a: F, lda, tau: F, c: F, ldc, work: F, lwork) -> None:
    notran = lsame(trans, b"N")
    nq = n
    nw = max(m, 1)
    nb = min(_NBMAX, _SVD_NB)
    lwkopt = nw * nb + _TSIZE
    if m == 0 or n == 0 or k == 0:
        return
    nbmin = 2
    ldwork = nw
    if nb > 1 and nb < k and lwork < lwkopt:
        nb = (lwork - _TSIZE) // ldwork
        nbmin = max(2, _SVD_NBMIN)
    if nb < nbmin or nb >= k:
        _dorml2_r(trans, m, n, k, a, lda, tau, c, ldc, work)
        return
    iwt = 1 + nw * nb
    i1, i3 = (1, nb) if not notran else (((k - 1) // nb) * nb + 1, -nb)
    transt = b"T" if notran else b"N"
    i = i1
    while 1 <= i <= k:
        ib = min(nb, k - i + 1)
        _dlarft_fr(nq - i + 1, ib, a.pm(lda, i, i), lda, tau.p(i), work.p(iwt), _LDT)
        _dlarfb_rfr(transt, m, n - i + 1, ib, a.pm(lda, i, i), lda, work.p(iwt), _LDT,
                    c.pm(ldc, 1, i), ldc, work, ldwork)  # fmt: skip
        i += i3


def _dormbr_lwork(side, m, n) -> int:
    nw = max(n, 1) if side == b"L" else max(m, 1)
    return nw * _SVD_NB


def _dormbr(vect, trans, m, n, k, a: F, lda, tau: F, c: F, ldc, work: F, lwork) -> None:
    """``DORMBR`` with ``VECT = 'Q'``, ``SIDE = 'L'`` or ``VECT = 'P'``,
    ``SIDE = 'R'``, the two forms ``DGESDD`` uses."""
    if m == 0 or n == 0:
        return
    if vect == b"Q":
        nq = m
        if nq >= k:
            dormqr_l(trans, m, n, k, a, lda, tau, c, ldc, work, lwork)
        elif nq > 1:
            dormqr_l(trans, m - 1, n, nq - 1, a.pm(lda, 2, 1), lda, tau, c.pm(ldc, 2, 1),
                     ldc, work, lwork)  # fmt: skip
    else:
        nq = n
        transt = b"T" if lsame(trans, b"N") else b"N"
        if nq > k:
            _dormlq_r(transt, m, n, k, a, lda, tau, c, ldc, work, lwork)
        elif nq > 1:
            _dormlq_r(transt, m, n - 1, nq - 1, a.pm(lda, 1, 2), lda, tau, c.pm(ldc, 1, 2),
                      ldc, work, lwork)  # fmt: skip


def _dorgbr(vect, m, n, k, a: F, lda, tau: F, work: F, lwork) -> None:
    if m == 0 or n == 0:
        return
    if vect == b"Q":
        if m >= k:
            _dorgqr(m, n, k, a, lda, tau, work, lwork)
        else:
            j = m
            while j >= 2:
                a.setm(lda, 1, j, 0.0)
                for i in range(j + 1, m + 1):
                    a.setm(lda, i, j, a.m(lda, i, j - 1))
                j -= 1
            a.setm(lda, 1, 1, 1.0)
            for i in range(2, m + 1):
                a.setm(lda, i, 1, 0.0)
            if m > 1:
                _dorgqr(m - 1, m - 1, m - 1, a.pm(lda, 2, 2), lda, tau, work, lwork)
    elif k < n:
        _dorglq(m, n, k, a, lda, tau, work, lwork)
    else:
        a.setm(lda, 1, 1, 1.0)
        for i in range(2, n + 1):
            a.setm(lda, i, 1, 0.0)
        for j in range(2, n + 1):
            i = j - 1
            while i >= 2:
                a.setm(lda, i, j, a.m(lda, i - 1, j))
                i -= 1
            a.setm(lda, 1, j, 0.0)
        if n > 1:
            _dorglq(n - 1, n - 1, n - 1, a.pm(lda, 2, 2), lda, tau, work, lwork)


def _dgebd2(m, n, a: F, lda, d: F, e: F, tauq: F, taup: F, work: F) -> None:
    """``DGEBD2``: unblocked bidiagonal reduction, upper for ``m >= n``."""
    if m >= n:
        for i in range(1, n + 1):
            tauq.set(
                i, dlarfg(m - i + 1, a.pm(lda, i, i), a.pm(lda, min(i + 1, m), i), 1)
            )
            d.set(i, a.m(lda, i, i))
            if i < n:
                dlarf1f_left(m - i + 1, n - i, a.pm(lda, i, i), 1, tauq(i),
                             a.pm(lda, i, i + 1), lda, work)  # fmt: skip
            if i < n:
                taup.set(i, dlarfg(n - i, a.pm(lda, i, i + 1), a.pm(lda, i, min(i + 2, n)),
                                   lda))  # fmt: skip
                e.set(i, a.m(lda, i, i + 1))
                _dlarf1f_right(m - i, n - i, a.pm(lda, i, i + 1), lda, taup(i),
                               a.pm(lda, i + 1, i + 1), lda, work)  # fmt: skip
            else:
                taup.set(i, 0.0)
    else:
        for i in range(1, m + 1):
            taup.set(
                i, dlarfg(n - i + 1, a.pm(lda, i, i), a.pm(lda, i, min(i + 1, n)), lda)
            )
            d.set(i, a.m(lda, i, i))
            if i < m:
                _dlarf1f_right(m - i, n - i + 1, a.pm(lda, i, i), lda, taup(i),
                               a.pm(lda, i + 1, i), lda, work)  # fmt: skip
            if i < m:
                tauq.set(
                    i,
                    dlarfg(m - i, a.pm(lda, i + 1, i), a.pm(lda, min(i + 2, m), i), 1),
                )
                e.set(i, a.m(lda, i + 1, i))
                dlarf1f_left(m - i, n - i, a.pm(lda, i + 1, i), 1, tauq(i),
                             a.pm(lda, i + 1, i + 1), lda, work)  # fmt: skip
            else:
                tauq.set(i, 0.0)


def _dlabrd(m, n, nb, a: F, lda, d: F, e: F, tauq: F, taup: F, x: F, ldx, y: F,
            ldy) -> None:  # fmt: skip
    """``DLABRD``: the first ``nb`` rows and columns reduced, with the ``X``
    and ``Y`` that update the rest."""
    if m <= 0 or n <= 0:
        return
    if m >= n:
        for i in range(1, nb + 1):
            dgemv(b"N", m - i + 1, i - 1, -1.0, a.pm(lda, i, 1), lda, y.pm(ldy, i, 1), ldy,
                  1.0, a.pm(lda, i, i), 1)  # fmt: skip
            dgemv(b"N", m - i + 1, i - 1, -1.0, x.pm(ldx, i, 1), ldx, a.pm(lda, 1, i), 1,
                  1.0, a.pm(lda, i, i), 1)  # fmt: skip
            tauq.set(
                i, dlarfg(m - i + 1, a.pm(lda, i, i), a.pm(lda, min(i + 1, m), i), 1)
            )
            d.set(i, a.m(lda, i, i))
            if i < n:
                a.setm(lda, i, i, 1.0)
                dgemv(b"T", m - i + 1, n - i, 1.0, a.pm(lda, i, i + 1), lda,
                      a.pm(lda, i, i), 1, 0.0, y.pm(ldy, i + 1, i), 1)  # fmt: skip
                dgemv(b"T", m - i + 1, i - 1, 1.0, a.pm(lda, i, 1), lda, a.pm(lda, i, i), 1,
                      0.0, y.pm(ldy, 1, i), 1)  # fmt: skip
                dgemv(b"N", n - i, i - 1, -1.0, y.pm(ldy, i + 1, 1), ldy, y.pm(ldy, 1, i), 1,
                      1.0, y.pm(ldy, i + 1, i), 1)  # fmt: skip
                dgemv(b"T", m - i + 1, i - 1, 1.0, x.pm(ldx, i, 1), ldx, a.pm(lda, i, i), 1,
                      0.0, y.pm(ldy, 1, i), 1)  # fmt: skip
                dgemv(b"T", i - 1, n - i, -1.0, a.pm(lda, 1, i + 1), lda, y.pm(ldy, 1, i), 1,
                      1.0, y.pm(ldy, i + 1, i), 1)  # fmt: skip
                dscal(n - i, tauq(i), y.pm(ldy, i + 1, i), 1)
                dgemv(b"N", n - i, i, -1.0, y.pm(ldy, i + 1, 1), ldy, a.pm(lda, i, 1), lda,
                      1.0, a.pm(lda, i, i + 1), lda)  # fmt: skip
                dgemv(b"T", i - 1, n - i, -1.0, a.pm(lda, 1, i + 1), lda, x.pm(ldx, i, 1),
                      ldx, 1.0, a.pm(lda, i, i + 1), lda)  # fmt: skip
                taup.set(i, dlarfg(n - i, a.pm(lda, i, i + 1), a.pm(lda, i, min(i + 2, n)),
                                   lda))  # fmt: skip
                e.set(i, a.m(lda, i, i + 1))
                a.setm(lda, i, i + 1, 1.0)
                dgemv(b"N", m - i, n - i, 1.0, a.pm(lda, i + 1, i + 1), lda,
                      a.pm(lda, i, i + 1), lda, 0.0, x.pm(ldx, i + 1, i), 1)  # fmt: skip
                dgemv(b"T", n - i, i, 1.0, y.pm(ldy, i + 1, 1), ldy, a.pm(lda, i, i + 1), lda,
                      0.0, x.pm(ldx, 1, i), 1)  # fmt: skip
                dgemv(b"N", m - i, i, -1.0, a.pm(lda, i + 1, 1), lda, x.pm(ldx, 1, i), 1, 1.0,
                      x.pm(ldx, i + 1, i), 1)  # fmt: skip
                dgemv(b"N", i - 1, n - i, 1.0, a.pm(lda, 1, i + 1), lda, a.pm(lda, i, i + 1),
                      lda, 0.0, x.pm(ldx, 1, i), 1)  # fmt: skip
                dgemv(b"N", m - i, i - 1, -1.0, x.pm(ldx, i + 1, 1), ldx, x.pm(ldx, 1, i), 1,
                      1.0, x.pm(ldx, i + 1, i), 1)  # fmt: skip
                dscal(m - i, taup(i), x.pm(ldx, i + 1, i), 1)
    else:
        for i in range(1, nb + 1):
            dgemv(b"N", n - i + 1, i - 1, -1.0, y.pm(ldy, i, 1), ldy, a.pm(lda, i, 1), lda,
                  1.0, a.pm(lda, i, i), lda)  # fmt: skip
            dgemv(b"T", i - 1, n - i + 1, -1.0, a.pm(lda, 1, i), lda, x.pm(ldx, i, 1), ldx,
                  1.0, a.pm(lda, i, i), lda)  # fmt: skip
            taup.set(
                i, dlarfg(n - i + 1, a.pm(lda, i, i), a.pm(lda, i, min(i + 1, n)), lda)
            )
            d.set(i, a.m(lda, i, i))
            if i < m:
                a.setm(lda, i, i, 1.0)
                dgemv(b"N", m - i, n - i + 1, 1.0, a.pm(lda, i + 1, i), lda,
                      a.pm(lda, i, i), lda, 0.0, x.pm(ldx, i + 1, i), 1)  # fmt: skip
                dgemv(b"T", n - i + 1, i - 1, 1.0, y.pm(ldy, i, 1), ldy, a.pm(lda, i, i), lda,
                      0.0, x.pm(ldx, 1, i), 1)  # fmt: skip
                dgemv(b"N", m - i, i - 1, -1.0, a.pm(lda, i + 1, 1), lda, x.pm(ldx, 1, i), 1,
                      1.0, x.pm(ldx, i + 1, i), 1)  # fmt: skip
                dgemv(b"N", i - 1, n - i + 1, 1.0, a.pm(lda, 1, i), lda, a.pm(lda, i, i), lda,
                      0.0, x.pm(ldx, 1, i), 1)  # fmt: skip
                dgemv(b"N", m - i, i - 1, -1.0, x.pm(ldx, i + 1, 1), ldx, x.pm(ldx, 1, i), 1,
                      1.0, x.pm(ldx, i + 1, i), 1)  # fmt: skip
                dscal(m - i, taup(i), x.pm(ldx, i + 1, i), 1)
                dgemv(b"N", m - i, i - 1, -1.0, a.pm(lda, i + 1, 1), lda, y.pm(ldy, i, 1), ldy,
                      1.0, a.pm(lda, i + 1, i), 1)  # fmt: skip
                dgemv(b"N", m - i, i, -1.0, x.pm(ldx, i + 1, 1), ldx, a.pm(lda, 1, i), 1, 1.0,
                      a.pm(lda, i + 1, i), 1)  # fmt: skip
                tauq.set(
                    i,
                    dlarfg(m - i, a.pm(lda, i + 1, i), a.pm(lda, min(i + 2, m), i), 1),
                )
                e.set(i, a.m(lda, i + 1, i))
                a.setm(lda, i + 1, i, 1.0)
                dgemv(b"T", m - i, n - i, 1.0, a.pm(lda, i + 1, i + 1), lda,
                      a.pm(lda, i + 1, i), 1, 0.0, y.pm(ldy, i + 1, i), 1)  # fmt: skip
                dgemv(b"T", m - i, i - 1, 1.0, a.pm(lda, i + 1, 1), lda, a.pm(lda, i + 1, i), 1,
                      0.0, y.pm(ldy, 1, i), 1)  # fmt: skip
                dgemv(b"N", n - i, i - 1, -1.0, y.pm(ldy, i + 1, 1), ldy, y.pm(ldy, 1, i), 1,
                      1.0, y.pm(ldy, i + 1, i), 1)  # fmt: skip
                dgemv(b"T", m - i, i, 1.0, x.pm(ldx, i + 1, 1), ldx, a.pm(lda, i + 1, i), 1,
                      0.0, y.pm(ldy, 1, i), 1)  # fmt: skip
                dgemv(b"T", i, n - i, -1.0, a.pm(lda, 1, i + 1), lda, y.pm(ldy, 1, i), 1, 1.0,
                      y.pm(ldy, i + 1, i), 1)  # fmt: skip
                dscal(n - i, tauq(i), y.pm(ldy, i + 1, i), 1)


def _dgebrd_lwork(m, n) -> int:
    return 1 if min(m, n) == 0 else (m + n) * max(_SVD_NB, 1)


def dgebrd(m, n, a: F, lda, d: F, e: F, tauq: F, taup: F, work: F, lwork) -> None:
    """``DGEBRD``: ``DLABRD`` panels of ``NB`` while more than ``NX`` rows
    and columns remain, then ``DGEBD2``."""
    minmn = min(m, n)
    if minmn == 0:
        return
    nb = max(_SVD_NB, 1)
    lwkopt = (m + n) * nb
    ldwrkx = m
    ldwrky = n
    if nb > 1 and nb < minmn:
        nx = max(nb, _SVD_NX)
        if nx < minmn and lwork < lwkopt:
            if lwork >= (m + n) * _SVD_NBMIN:
                nb = lwork // (m + n)
            else:
                nb = 1
                nx = minmn
    else:
        nx = minmn
    i = 1
    while i <= minmn - nx:
        _dlabrd(m - i + 1, n - i + 1, nb, a.pm(lda, i, i), lda, d.p(i), e.p(i), tauq.p(i),
                taup.p(i), work, ldwrkx, work.p(ldwrkx * nb + 1), ldwrky)  # fmt: skip
        dgemm(b"N", b"T", m - i - nb + 1, n - i - nb + 1, nb, -1.0, a.pm(lda, i + nb, i), lda,
              work.p(ldwrkx * nb + nb + 1), ldwrky, 1.0, a.pm(lda, i + nb, i + nb),
              lda)  # fmt: skip
        dgemm(b"N", b"N", m - i - nb + 1, n - i - nb + 1, nb, -1.0, work.p(nb + 1), ldwrkx,
              a.pm(lda, i, i + nb), lda, 1.0, a.pm(lda, i + nb, i + nb), lda)  # fmt: skip
        if m >= n:
            for j in range(i, i + nb):
                a.setm(lda, j, j, d(j))
                a.setm(lda, j, j + 1, e(j))
        else:
            for j in range(i, i + nb):
                a.setm(lda, j, j, d(j))
                a.setm(lda, j + 1, j, e(j))
        i += nb
    _dgebd2(m - i + 1, n - i + 1, a.pm(lda, i, i), lda, d.p(i), e.p(i), tauq.p(i), taup.p(i),
            work)  # fmt: skip


def _dlange_m(m, n, a: F, lda):
    """``DLANGE('M', ...)``: the largest absolute entry (a NaN entry is
    returned as the norm)."""
    if min(m, n) == 0:
        return _f(0.0)
    value = _f(0.0)
    for j in range(1, n + 1):
        for i in range(1, m + 1):
            temp = abs(a.m(lda, i, j))
            if value < temp or math.isnan(temp):
                value = temp
    return value


def dgesdd_lwork(jobz, m, n) -> int:
    """``DGESDD``'s ``lwork = -1`` query (``MAXWRK``)."""
    minmn = min(m, n)
    wntqa = lsame(jobz, b"A")
    wntqs = lsame(jobz, b"S")
    wntqo = lsame(jobz, b"O")
    wntqn = lsame(jobz, b"N")
    minwrk = 1
    maxwrk = 1
    mnthr = int(minmn * 11.0 / 6.0)
    if m >= n and minmn > 0:
        bdspac = 7 * n if wntqn else 3 * n * n + 4 * n
        lwork_dgebrd_mn = _dgebrd_lwork(m, n)
        lwork_dgebrd_nn = _dgebrd_lwork(n, n)
        lwork_dgeqrf_mn = _dgeqrf_lwork(m, n)
        lwork_dorgqr_mm = _dorgqr_lwork(m)
        lwork_dorgqr_mn = _dorgqr_lwork(n)
        lwork_dormbr_prt_nn = _dormbr_lwork(b"R", n, n)
        lwork_dormbr_qln_nn = _dormbr_lwork(b"L", n, n)
        lwork_dormbr_qln_mn = _dormbr_lwork(b"L", m, n)
        lwork_dormbr_qln_mm = _dormbr_lwork(b"L", m, m)
        if m >= mnthr:
            if wntqn:
                wrkbl = n + lwork_dgeqrf_mn
                wrkbl = max(wrkbl, 3 * n + lwork_dgebrd_nn)
                maxwrk = max(wrkbl, bdspac + n)
                minwrk = bdspac + n
            else:
                wrkbl = n + lwork_dgeqrf_mn
                wrkbl = max(wrkbl, n + (lwork_dorgqr_mm if wntqa else lwork_dorgqr_mn))
                wrkbl = max(wrkbl, 3 * n + lwork_dgebrd_nn)
                wrkbl = max(wrkbl, 3 * n + lwork_dormbr_qln_nn)
                wrkbl = max(wrkbl, 3 * n + lwork_dormbr_prt_nn)
                wrkbl = max(wrkbl, 3 * n + bdspac)
                if wntqo:
                    maxwrk = wrkbl + 2 * n * n
                    minwrk = bdspac + 2 * n * n + 3 * n
                elif wntqs:
                    maxwrk = wrkbl + n * n
                    minwrk = bdspac + n * n + 3 * n
                elif wntqa:
                    maxwrk = wrkbl + n * n
                    minwrk = n * n + max(3 * n + bdspac, n + m)
        else:
            wrkbl = 3 * n + lwork_dgebrd_mn
            if wntqn:
                maxwrk = max(wrkbl, 3 * n + bdspac)
                minwrk = 3 * n + max(m, bdspac)
            elif wntqo:
                wrkbl = max(wrkbl, 3 * n + lwork_dormbr_prt_nn)
                wrkbl = max(wrkbl, 3 * n + lwork_dormbr_qln_mn)
                wrkbl = max(wrkbl, 3 * n + bdspac)
                maxwrk = wrkbl + m * n
                minwrk = 3 * n + max(m, n * n + bdspac)
            elif wntqs:
                wrkbl = max(wrkbl, 3 * n + lwork_dormbr_qln_mn)
                wrkbl = max(wrkbl, 3 * n + lwork_dormbr_prt_nn)
                maxwrk = max(wrkbl, 3 * n + bdspac)
                minwrk = 3 * n + max(m, bdspac)
            elif wntqa:
                wrkbl = max(wrkbl, 3 * n + lwork_dormbr_qln_mm)
                wrkbl = max(wrkbl, 3 * n + lwork_dormbr_prt_nn)
                maxwrk = max(wrkbl, 3 * n + bdspac)
                minwrk = 3 * n + max(m, bdspac)
    elif minmn > 0:
        bdspac = 7 * m if wntqn else 3 * m * m + 4 * m
        lwork_dgebrd_mn = _dgebrd_lwork(m, n)
        lwork_dgebrd_mm = _dgebrd_lwork(m, m)
        lwork_dgelqf_mn = _dgelqf_lwork(m, n)
        lwork_dorglq_nn = _dorglq_lwork(n)
        lwork_dorglq_mn = _dorglq_lwork(m)
        lwork_dormbr_prt_mm = _dormbr_lwork(b"R", m, m)
        lwork_dormbr_prt_mn = _dormbr_lwork(b"R", m, n)
        lwork_dormbr_prt_nn = _dormbr_lwork(b"R", n, n)
        lwork_dormbr_qln_mm = _dormbr_lwork(b"L", m, m)
        if n >= mnthr:
            if wntqn:
                wrkbl = m + lwork_dgelqf_mn
                wrkbl = max(wrkbl, 3 * m + lwork_dgebrd_mm)
                maxwrk = max(wrkbl, bdspac + m)
                minwrk = bdspac + m
            else:
                wrkbl = m + lwork_dgelqf_mn
                wrkbl = max(wrkbl, m + (lwork_dorglq_nn if wntqa else lwork_dorglq_mn))
                wrkbl = max(wrkbl, 3 * m + lwork_dgebrd_mm)
                wrkbl = max(wrkbl, 3 * m + lwork_dormbr_qln_mm)
                wrkbl = max(wrkbl, 3 * m + lwork_dormbr_prt_mm)
                wrkbl = max(wrkbl, 3 * m + bdspac)
                if wntqo:
                    maxwrk = wrkbl + 2 * m * m
                    minwrk = bdspac + 2 * m * m + 3 * m
                elif wntqs:
                    maxwrk = wrkbl + m * m
                    minwrk = bdspac + m * m + 3 * m
                elif wntqa:
                    maxwrk = wrkbl + m * m
                    minwrk = m * m + max(3 * m + bdspac, m + n)
        else:
            wrkbl = 3 * m + lwork_dgebrd_mn
            if wntqn:
                maxwrk = max(wrkbl, 3 * m + bdspac)
                minwrk = 3 * m + max(n, bdspac)
            elif wntqo:
                wrkbl = max(wrkbl, 3 * m + lwork_dormbr_qln_mm)
                wrkbl = max(wrkbl, 3 * m + lwork_dormbr_prt_mn)
                wrkbl = max(wrkbl, 3 * m + bdspac)
                maxwrk = wrkbl + m * n
                minwrk = 3 * m + max(n, m * m + bdspac)
            elif wntqs:
                wrkbl = max(wrkbl, 3 * m + lwork_dormbr_qln_mm)
                wrkbl = max(wrkbl, 3 * m + lwork_dormbr_prt_mn)
                maxwrk = max(wrkbl, 3 * m + bdspac)
                minwrk = 3 * m + max(n, bdspac)
            elif wntqa:
                wrkbl = max(wrkbl, 3 * m + lwork_dormbr_qln_mm)
                wrkbl = max(wrkbl, 3 * m + lwork_dormbr_prt_nn)
                maxwrk = max(wrkbl, 3 * m + bdspac)
                minwrk = 3 * m + max(n, bdspac)
    return max(maxwrk, minwrk)


def dgesdd(jobz, m, n, a: F, lda, s: F, u: F, ldu, vt: F, ldvt, work: F, lwork,
           iwork: I) -> int:  # fmt: skip
    """``DGESDD``: the SVD of the ``m``-by-``n`` ``a`` by divide and
    conquer, ``jobz`` ``'A'``, ``'S'``, ``'O'`` or ``'N'``. Returns ``INFO``."""
    minmn = min(m, n)
    wntqa = lsame(jobz, b"A")
    wntqs = lsame(jobz, b"S")
    wntqas = wntqa or wntqs
    wntqo = lsame(jobz, b"O")
    wntqn = lsame(jobz, b"N")
    if not (wntqa or wntqs or wntqo or wntqn):
        return -1
    if m < 0:
        return -2
    if n < 0:
        return -3
    if lda < max(1, m):
        return -5
    if ldu < 1 or (wntqas and ldu < m) or (wntqo and m < n and ldu < m):
        return -8
    if (ldvt < 1 or (wntqa and ldvt < n) or (wntqs and ldvt < minmn)
            or (wntqo and m >= n and ldvt < n)):  # fmt: skip
        return -10
    if m == 0 or n == 0:
        return 0
    mnthr = int(minmn * 11.0 / 6.0)
    if m >= n:
        bdspac = 7 * n if wntqn else 3 * n * n + 4 * n
    else:
        bdspac = 7 * m if wntqn else 3 * m * m + 4 * m
    eps = PREC
    smlnum = sqrt(SAFMIN) / eps
    bignum = 1.0 / smlnum
    anrm = _dlange_m(m, n, a, lda)
    if math.isnan(anrm):
        return -4
    iscl = 0
    if anrm > 0.0 and anrm < smlnum:
        iscl = 1
        dlascl_g(anrm, smlnum, m, n, a, lda)
    elif anrm > bignum:
        iscl = 1
        dlascl_g(anrm, bignum, m, n, a, lda)
    dum = F(np.zeros(1))
    info = 0
    w = work
    if m >= n:
        if m >= mnthr:
            if wntqn:
                itau = 1
                nwork = itau + n
                dgeqrf(m, n, a, lda, w.p(itau), w.p(nwork), lwork - nwork + 1)
                dlaset(b"L", n - 1, n - 1, 0.0, 0.0, a.pm(lda, 2, 1), lda)
                ie = 1
                itauq = ie + n
                itaup = itauq + n
                nwork = itaup + n
                dgebrd(n, n, a, lda, s, w.p(ie), w.p(itauq), w.p(itaup), w.p(nwork),
                       lwork - nwork + 1)  # fmt: skip
                nwork = ie + n
                info = dbdsdc(
                    b"U", b"N", n, s, w.p(ie), dum, 1, dum, 1, w.p(nwork), iwork
                )
            elif wntqo:
                ir = 1
                if lwork >= lda * n + n * n + 3 * n + bdspac:
                    ldwrkr = lda
                else:
                    ldwrkr = (lwork - n * n - 3 * n - bdspac) // n
                itau = ir + ldwrkr * n
                nwork = itau + n
                dgeqrf(m, n, a, lda, w.p(itau), w.p(nwork), lwork - nwork + 1)
                dlacpy(b"U", n, n, a, lda, w.p(ir), ldwrkr)
                dlaset(b"L", n - 1, n - 1, 0.0, 0.0, w.p(ir + 1), ldwrkr)
                _dorgqr(m, n, n, a, lda, w.p(itau), w.p(nwork), lwork - nwork + 1)
                ie = itau
                itauq = ie + n
                itaup = itauq + n
                nwork = itaup + n
                dgebrd(n, n, w.p(ir), ldwrkr, s, w.p(ie), w.p(itauq), w.p(itaup), w.p(nwork),
                       lwork - nwork + 1)  # fmt: skip
                iu = nwork
                nwork = iu + n * n
                info = dbdsdc(b"U", b"I", n, s, w.p(ie), w.p(iu), n, vt, ldvt, w.p(nwork),
                              iwork)  # fmt: skip
                _dormbr(b"Q", b"N", n, n, n, w.p(ir), ldwrkr, w.p(itauq), w.p(iu), n,
                        w.p(nwork), lwork - nwork + 1)  # fmt: skip
                _dormbr(b"P", b"T", n, n, n, w.p(ir), ldwrkr, w.p(itaup), vt, ldvt,
                        w.p(nwork), lwork - nwork + 1)  # fmt: skip
                i = 1
                while i <= m:
                    chunk = min(m - i + 1, ldwrkr)
                    dgemm(b"N", b"N", chunk, n, n, 1.0, a.pm(lda, i, 1), lda, w.p(iu), n, 0.0,
                          w.p(ir), ldwrkr)  # fmt: skip
                    dlacpy(b"F", chunk, n, w.p(ir), ldwrkr, a.pm(lda, i, 1), lda)
                    i += ldwrkr
            elif wntqs:
                ir = 1
                ldwrkr = n
                itau = ir + ldwrkr * n
                nwork = itau + n
                dgeqrf(m, n, a, lda, w.p(itau), w.p(nwork), lwork - nwork + 1)
                dlacpy(b"U", n, n, a, lda, w.p(ir), ldwrkr)
                dlaset(b"L", n - 1, n - 1, 0.0, 0.0, w.p(ir + 1), ldwrkr)
                _dorgqr(m, n, n, a, lda, w.p(itau), w.p(nwork), lwork - nwork + 1)
                ie = itau
                itauq = ie + n
                itaup = itauq + n
                nwork = itaup + n
                dgebrd(n, n, w.p(ir), ldwrkr, s, w.p(ie), w.p(itauq), w.p(itaup), w.p(nwork),
                       lwork - nwork + 1)  # fmt: skip
                info = dbdsdc(
                    b"U", b"I", n, s, w.p(ie), u, ldu, vt, ldvt, w.p(nwork), iwork
                )
                _dormbr(b"Q", b"N", n, n, n, w.p(ir), ldwrkr, w.p(itauq), u, ldu, w.p(nwork),
                        lwork - nwork + 1)  # fmt: skip
                _dormbr(b"P", b"T", n, n, n, w.p(ir), ldwrkr, w.p(itaup), vt, ldvt,
                        w.p(nwork), lwork - nwork + 1)  # fmt: skip
                dlacpy(b"F", n, n, u, ldu, w.p(ir), ldwrkr)
                dgemm(b"N", b"N", m, n, n, 1.0, a, lda, w.p(ir), ldwrkr, 0.0, u, ldu)
            elif wntqa:
                iu = 1
                ldwrku = n
                itau = iu + ldwrku * n
                nwork = itau + n
                dgeqrf(m, n, a, lda, w.p(itau), w.p(nwork), lwork - nwork + 1)
                dlacpy(b"L", m, n, a, lda, u, ldu)
                _dorgqr(m, m, n, u, ldu, w.p(itau), w.p(nwork), lwork - nwork + 1)
                dlaset(b"L", n - 1, n - 1, 0.0, 0.0, a.pm(lda, 2, 1), lda)
                ie = itau
                itauq = ie + n
                itaup = itauq + n
                nwork = itaup + n
                dgebrd(n, n, a, lda, s, w.p(ie), w.p(itauq), w.p(itaup), w.p(nwork),
                       lwork - nwork + 1)  # fmt: skip
                info = dbdsdc(b"U", b"I", n, s, w.p(ie), w.p(iu), n, vt, ldvt, w.p(nwork),
                              iwork)  # fmt: skip
                _dormbr(b"Q", b"N", n, n, n, a, lda, w.p(itauq), w.p(iu), ldwrku, w.p(nwork),
                        lwork - nwork + 1)  # fmt: skip
                _dormbr(b"P", b"T", n, n, n, a, lda, w.p(itaup), vt, ldvt, w.p(nwork),
                        lwork - nwork + 1)  # fmt: skip
                dgemm(b"N", b"N", m, n, n, 1.0, u, ldu, w.p(iu), ldwrku, 0.0, a, lda)
                dlacpy(b"F", m, n, a, lda, u, ldu)
        else:
            ie = 1
            itauq = ie + n
            itaup = itauq + n
            nwork = itaup + n
            dgebrd(m, n, a, lda, s, w.p(ie), w.p(itauq), w.p(itaup), w.p(nwork),
                   lwork - nwork + 1)  # fmt: skip
            if wntqn:
                info = dbdsdc(
                    b"U", b"N", n, s, w.p(ie), dum, 1, dum, 1, w.p(nwork), iwork
                )
            elif wntqo:
                iu = nwork
                ir = 0
                ldwrkr = 0
                if lwork >= m * n + 3 * n + bdspac:
                    ldwrku = m
                    nwork = iu + ldwrku * n
                    dlaset(b"F", m, n, 0.0, 0.0, w.p(iu), ldwrku)
                else:
                    ldwrku = n
                    nwork = iu + ldwrku * n
                    ir = nwork
                    ldwrkr = (lwork - n * n - 3 * n) // n
                nwork = iu + ldwrku * n
                info = dbdsdc(b"U", b"I", n, s, w.p(ie), w.p(iu), ldwrku, vt, ldvt,
                              w.p(nwork), iwork)  # fmt: skip
                _dormbr(b"P", b"T", n, n, n, a, lda, w.p(itaup), vt, ldvt, w.p(nwork),
                        lwork - nwork + 1)  # fmt: skip
                if lwork >= m * n + 3 * n + bdspac:
                    _dormbr(b"Q", b"N", m, n, n, a, lda, w.p(itauq), w.p(iu), ldwrku,
                            w.p(nwork), lwork - nwork + 1)  # fmt: skip
                    dlacpy(b"F", m, n, w.p(iu), ldwrku, a, lda)
                else:
                    _dorgbr(
                        b"Q", m, n, n, a, lda, w.p(itauq), w.p(nwork), lwork - nwork + 1
                    )
                    i = 1
                    while i <= m:
                        chunk = min(m - i + 1, ldwrkr)
                        dgemm(b"N", b"N", chunk, n, n, 1.0, a.pm(lda, i, 1), lda, w.p(iu),
                              ldwrku, 0.0, w.p(ir), ldwrkr)  # fmt: skip
                        dlacpy(b"F", chunk, n, w.p(ir), ldwrkr, a.pm(lda, i, 1), lda)
                        i += ldwrkr
            elif wntqs:
                dlaset(b"F", m, n, 0.0, 0.0, u, ldu)
                info = dbdsdc(
                    b"U", b"I", n, s, w.p(ie), u, ldu, vt, ldvt, w.p(nwork), iwork
                )
                _dormbr(b"Q", b"N", m, n, n, a, lda, w.p(itauq), u, ldu, w.p(nwork),
                        lwork - nwork + 1)  # fmt: skip
                _dormbr(b"P", b"T", n, n, n, a, lda, w.p(itaup), vt, ldvt, w.p(nwork),
                        lwork - nwork + 1)  # fmt: skip
            elif wntqa:
                dlaset(b"F", m, m, 0.0, 0.0, u, ldu)
                info = dbdsdc(
                    b"U", b"I", n, s, w.p(ie), u, ldu, vt, ldvt, w.p(nwork), iwork
                )
                if m > n:
                    dlaset(b"F", m - n, m - n, 0.0, 1.0, u.pm(ldu, n + 1, n + 1), ldu)
                _dormbr(b"Q", b"N", m, m, n, a, lda, w.p(itauq), u, ldu, w.p(nwork),
                        lwork - nwork + 1)  # fmt: skip
                _dormbr(b"P", b"T", n, n, m, a, lda, w.p(itaup), vt, ldvt, w.p(nwork),
                        lwork - nwork + 1)  # fmt: skip
    elif n >= mnthr:
        if wntqn:
            itau = 1
            nwork = itau + m
            _dgelqf(m, n, a, lda, w.p(itau), w.p(nwork), lwork - nwork + 1)
            dlaset(b"U", m - 1, m - 1, 0.0, 0.0, a.pm(lda, 1, 2), lda)
            ie = 1
            itauq = ie + m
            itaup = itauq + m
            nwork = itaup + m
            dgebrd(m, m, a, lda, s, w.p(ie), w.p(itauq), w.p(itaup), w.p(nwork),
                   lwork - nwork + 1)  # fmt: skip
            nwork = ie + m
            info = dbdsdc(b"U", b"N", m, s, w.p(ie), dum, 1, dum, 1, w.p(nwork), iwork)
        elif wntqo:
            ivt = 1
            il = ivt + m * m
            ldwrkl = m
            chunk = (
                n if lwork >= m * n + m * m + 3 * m + bdspac else (lwork - m * m) // m
            )
            itau = il + ldwrkl * m
            nwork = itau + m
            _dgelqf(m, n, a, lda, w.p(itau), w.p(nwork), lwork - nwork + 1)
            dlacpy(b"L", m, m, a, lda, w.p(il), ldwrkl)
            dlaset(b"U", m - 1, m - 1, 0.0, 0.0, w.p(il + ldwrkl), ldwrkl)
            _dorglq(m, n, m, a, lda, w.p(itau), w.p(nwork), lwork - nwork + 1)
            ie = itau
            itauq = ie + m
            itaup = itauq + m
            nwork = itaup + m
            dgebrd(m, m, w.p(il), ldwrkl, s, w.p(ie), w.p(itauq), w.p(itaup), w.p(nwork),
                   lwork - nwork + 1)  # fmt: skip
            info = dbdsdc(
                b"U", b"I", m, s, w.p(ie), u, ldu, w.p(ivt), m, w.p(nwork), iwork
            )
            _dormbr(b"Q", b"N", m, m, m, w.p(il), ldwrkl, w.p(itauq), u, ldu, w.p(nwork),
                    lwork - nwork + 1)  # fmt: skip
            _dormbr(b"P", b"T", m, m, m, w.p(il), ldwrkl, w.p(itaup), w.p(ivt), m,
                    w.p(nwork), lwork - nwork + 1)  # fmt: skip
            i = 1
            while i <= n:
                blk = min(n - i + 1, chunk)
                dgemm(b"N", b"N", m, blk, m, 1.0, w.p(ivt), m, a.pm(lda, 1, i), lda, 0.0,
                      w.p(il), ldwrkl)  # fmt: skip
                dlacpy(b"F", m, blk, w.p(il), ldwrkl, a.pm(lda, 1, i), lda)
                i += chunk
        elif wntqs:
            il = 1
            ldwrkl = m
            itau = il + ldwrkl * m
            nwork = itau + m
            _dgelqf(m, n, a, lda, w.p(itau), w.p(nwork), lwork - nwork + 1)
            dlacpy(b"L", m, m, a, lda, w.p(il), ldwrkl)
            dlaset(b"U", m - 1, m - 1, 0.0, 0.0, w.p(il + ldwrkl), ldwrkl)
            _dorglq(m, n, m, a, lda, w.p(itau), w.p(nwork), lwork - nwork + 1)
            ie = itau
            itauq = ie + m
            itaup = itauq + m
            nwork = itaup + m
            dgebrd(m, m, w.p(il), ldwrkl, s, w.p(ie), w.p(itauq), w.p(itaup), w.p(nwork),
                   lwork - nwork + 1)  # fmt: skip
            info = dbdsdc(
                b"U", b"I", m, s, w.p(ie), u, ldu, vt, ldvt, w.p(nwork), iwork
            )
            _dormbr(b"Q", b"N", m, m, m, w.p(il), ldwrkl, w.p(itauq), u, ldu, w.p(nwork),
                    lwork - nwork + 1)  # fmt: skip
            _dormbr(b"P", b"T", m, m, m, w.p(il), ldwrkl, w.p(itaup), vt, ldvt, w.p(nwork),
                    lwork - nwork + 1)  # fmt: skip
            dlacpy(b"F", m, m, vt, ldvt, w.p(il), ldwrkl)
            dgemm(b"N", b"N", m, n, m, 1.0, w.p(il), ldwrkl, a, lda, 0.0, vt, ldvt)
        elif wntqa:
            ivt = 1
            ldwkvt = m
            itau = ivt + ldwkvt * m
            nwork = itau + m
            _dgelqf(m, n, a, lda, w.p(itau), w.p(nwork), lwork - nwork + 1)
            dlacpy(b"U", m, n, a, lda, vt, ldvt)
            _dorglq(n, n, m, vt, ldvt, w.p(itau), w.p(nwork), lwork - nwork + 1)
            dlaset(b"U", m - 1, m - 1, 0.0, 0.0, a.pm(lda, 1, 2), lda)
            ie = itau
            itauq = ie + m
            itaup = itauq + m
            nwork = itaup + m
            dgebrd(m, m, a, lda, s, w.p(ie), w.p(itauq), w.p(itaup), w.p(nwork),
                   lwork - nwork + 1)  # fmt: skip
            info = dbdsdc(b"U", b"I", m, s, w.p(ie), u, ldu, w.p(ivt), ldwkvt, w.p(nwork),
                          iwork)  # fmt: skip
            _dormbr(b"Q", b"N", m, m, m, a, lda, w.p(itauq), u, ldu, w.p(nwork),
                    lwork - nwork + 1)  # fmt: skip
            _dormbr(b"P", b"T", m, m, m, a, lda, w.p(itaup), w.p(ivt), ldwkvt, w.p(nwork),
                    lwork - nwork + 1)  # fmt: skip
            dgemm(b"N", b"N", m, n, m, 1.0, w.p(ivt), ldwkvt, vt, ldvt, 0.0, a, lda)
            dlacpy(b"F", m, n, a, lda, vt, ldvt)
    else:
        ie = 1
        itauq = ie + m
        itaup = itauq + m
        nwork = itaup + m
        dgebrd(m, n, a, lda, s, w.p(ie), w.p(itauq), w.p(itaup), w.p(nwork),
               lwork - nwork + 1)  # fmt: skip
        if wntqn:
            info = dbdsdc(b"L", b"N", m, s, w.p(ie), dum, 1, dum, 1, w.p(nwork), iwork)
        elif wntqo:
            ldwkvt = m
            ivt = nwork
            il = 0
            chunk = 0
            if lwork >= m * n + 3 * m + bdspac:
                dlaset(b"F", m, n, 0.0, 0.0, w.p(ivt), ldwkvt)
                nwork = ivt + ldwkvt * n
            else:
                nwork = ivt + ldwkvt * m
                il = nwork
                chunk = (lwork - m * m - 3 * m) // m
            info = dbdsdc(b"L", b"I", m, s, w.p(ie), u, ldu, w.p(ivt), ldwkvt, w.p(nwork),
                          iwork)  # fmt: skip
            _dormbr(b"Q", b"N", m, m, n, a, lda, w.p(itauq), u, ldu, w.p(nwork),
                    lwork - nwork + 1)  # fmt: skip
            if lwork >= m * n + 3 * m + bdspac:
                _dormbr(b"P", b"T", m, n, m, a, lda, w.p(itaup), w.p(ivt), ldwkvt, w.p(nwork),
                        lwork - nwork + 1)  # fmt: skip
                dlacpy(b"F", m, n, w.p(ivt), ldwkvt, a, lda)
            else:
                _dorgbr(
                    b"P", m, n, m, a, lda, w.p(itaup), w.p(nwork), lwork - nwork + 1
                )
                i = 1
                while i <= n:
                    blk = min(n - i + 1, chunk)
                    dgemm(b"N", b"N", m, blk, m, 1.0, w.p(ivt), ldwkvt, a.pm(lda, 1, i), lda,
                          0.0, w.p(il), m)  # fmt: skip
                    dlacpy(b"F", m, blk, w.p(il), m, a.pm(lda, 1, i), lda)
                    i += chunk
        elif wntqs:
            dlaset(b"F", m, n, 0.0, 0.0, vt, ldvt)
            info = dbdsdc(
                b"L", b"I", m, s, w.p(ie), u, ldu, vt, ldvt, w.p(nwork), iwork
            )
            _dormbr(b"Q", b"N", m, m, n, a, lda, w.p(itauq), u, ldu, w.p(nwork),
                    lwork - nwork + 1)  # fmt: skip
            _dormbr(b"P", b"T", m, n, m, a, lda, w.p(itaup), vt, ldvt, w.p(nwork),
                    lwork - nwork + 1)  # fmt: skip
        elif wntqa:
            dlaset(b"F", n, n, 0.0, 0.0, vt, ldvt)
            info = dbdsdc(
                b"L", b"I", m, s, w.p(ie), u, ldu, vt, ldvt, w.p(nwork), iwork
            )
            if n > m:
                dlaset(b"F", n - m, n - m, 0.0, 1.0, vt.pm(ldvt, m + 1, m + 1), ldvt)
            _dormbr(b"Q", b"N", m, m, n, a, lda, w.p(itauq), u, ldu, w.p(nwork),
                    lwork - nwork + 1)  # fmt: skip
            _dormbr(b"P", b"T", n, n, m, a, lda, w.p(itaup), vt, ldvt, w.p(nwork),
                    lwork - nwork + 1)  # fmt: skip
    if iscl == 1:
        if anrm > bignum:
            dlascl_g(bignum, anrm, minmn, 1, s, minmn)
        if anrm < smlnum:
            dlascl_g(smlnum, anrm, minmn, 1, s, minmn)
    return info


# ---------------------------------------------------------------------------
# bdsqr.rs: DBDSQR, its kernels DLAS2 and DLASV2, DLASQ1 and DLASDQ.


def dlas2(f, g, h):
    """``DLAS2``: ``(ssmin, ssmax)`` of the upper triangular ``[f g; 0 h]``."""
    fa = abs(f)
    ga = abs(g)
    ha = abs(h)
    fhmn = fmin(fa, ha)
    fhmx = fmax(fa, ha)
    if fhmn == 0.0:
        if fhmx == 0.0:
            ssmax = ga
        else:
            q = fmin(fhmx, ga) / fmax(fhmx, ga)
            ssmax = fmax(fhmx, ga) * sqrt(fma(q, q, 1.0))
        return _f(0.0), ssmax
    if ga < fhmx:
        as_ = 1.0 + fhmn / fhmx
        at = (fhmx - fhmn) / fhmx
        q = ga / fhmx
        c = 2.0 / (sqrt(fma(q, q, as_ * as_)) + sqrt(fma(q, q, at * at)))
        return fhmn * c, fhmx / c
    au = fhmx / ga
    if au == 0.0:
        return (fhmn * fhmx) / ga, ga
    as_ = 1.0 + fhmn / fhmx
    at = (fhmx - fhmn) / fhmx
    p = au * as_
    t = au * at
    c = 1.0 / (sqrt(fma(p, p, 1.0)) + sqrt(fma(t, t, 1.0)))
    s = (fhmn * c) * au
    return s + s, ga / (c + c)


def dlasv2(f, g, h):
    """``DLASV2``: the SVD of the upper triangular ``[f g; 0 h]``, returned
    as ``(ssmin, ssmax, snr, csr, snl, csl)``."""
    ft = _f(f)
    fa = abs(ft)
    ht = _f(h)
    ha = abs(ht)
    pmax = 1
    swap = ha > fa
    if swap:
        pmax = 3
        ft, ht = ht, ft
        fa, ha = ha, fa
    gt = _f(g)
    ga = abs(gt)
    ssmin = ssmax = clt = crt = slt = srt = _f(0.0)
    if ga == 0.0:
        ssmin = ha
        ssmax = fa
        clt = _f(1.0)
        crt = _f(1.0)
        slt = _f(0.0)
        srt = _f(0.0)
    else:
        gasmal = True
        if ga > fa:
            pmax = 2
            if (fa / ga) < EPS:
                gasmal = False
                ssmax = ga
                ssmin = fa / (ga / ha) if ha > 1.0 else (fa / ga) * ha
                clt = _f(1.0)
                slt = ht / gt
                srt = _f(1.0)
                crt = ft / gt
        if gasmal:
            d = fa - ha
            l = _f(1.0) if d == fa else d / fa
            m = gt / ft
            t = 2.0 - l
            mm = m * m
            s = sqrt(fma(t, t, mm))
            r = abs(m) if l == 0.0 else sqrt(fma(l, l, mm))
            a = 0.5 * (s + r)
            ssmin = ha / a
            ssmax = fa * a
            if mm == 0.0:
                if l == 0.0:
                    t = sign(2.0, ft) * sign(1.0, gt)
                else:
                    t = gt / sign(d, ft) + m / t
            else:
                t = (m / (s + t) + m / (r + l)) * (1.0 + a)
            l = sqrt(fma(t, t, 4.0))
            crt = 2.0 / l
            srt = t / l
            clt = fma(srt, m, crt) / a
            slt = (ht / ft) * srt / a
    if swap:
        csl, snl, csr, snr = srt, crt, slt, clt
    else:
        csl, snl, csr, snr = clt, slt, crt, srt
    if pmax == 1:
        tsign = sign(1.0, csr) * sign(1.0, csl) * sign(1.0, f)
    elif pmax == 2:
        tsign = sign(1.0, snr) * sign(1.0, csl) * sign(1.0, g)
    else:
        tsign = sign(1.0, snr) * sign(1.0, snl) * sign(1.0, h)
    ssmax = sign(ssmax, tsign)
    ssmin = sign(ssmin, tsign * sign(1.0, f) * sign(1.0, h))
    return ssmin, ssmax, snr, csr, snl, csl


def dlasq1(n, d: F, e: F, work: F) -> int:
    """``DLASQ1``: the singular values of a bidiagonal by dqds, decreasing
    in ``d``. Returns ``INFO``."""
    if n < 0:
        return -1
    if n == 0:
        return 0
    if n == 1:
        d.set(1, abs(d(1)))
        return 0
    if n == 2:
        sigmn, sigmx = dlas2(d(1), e(1), d(2))
        d.set(1, sigmx)
        d.set(2, sigmn)
        return 0
    sigmx = _f(0.0)
    for i in range(1, n):
        d.set(i, abs(d(i)))
        sigmx = fmax(sigmx, abs(e(i)))
    d.set(n, abs(d(n)))
    if sigmx == 0.0:
        dlasrt(b"D", n, d)
        return 0
    for i in range(1, n + 1):
        sigmx = fmax(sigmx, d(i))
    scale = sqrt(PREC / SAFMIN)
    dcopy(n, d, 1, work, 2)
    dcopy(n - 1, e, 1, work.p(2), 2)
    dlascl_g(sigmx, scale, 2 * n - 1, 1, work, 2 * n - 1)
    for i in range(1, 2 * n):
        work.set(i, work(i) * work(i))
    work.set(2 * n, 0.0)
    info = dlasq2(n, work)
    if info == 0:
        for i in range(1, n + 1):
            d.set(i, sqrt(work(i)))
        dlascl_g(scale, sigmx, n, 1, d, n)
    elif info == 2:
        for i in range(1, n + 1):
            d.set(i, sqrt(work(2 * i - 1)))
            e.set(i, sqrt(work(2 * i)))
        dlascl_g(scale, sigmx, n, 1, d, n)
        dlascl_g(scale, sigmx, n, 1, e, n)
    return info


def _bdsqr_apply(direct, m, ll, n, ncvt, nru, ncc, vt: F, ldvt, u: F, ldu, c: F, ldc,
                 cv: F, sv: F, cu: F, su: F) -> None:  # fmt: skip
    """The rotations of one ``DBDSQR`` sweep: ``(cv, sv)`` on the rows of
    ``VT``, ``(cu, su)`` on the columns of ``U`` and the rows of ``C``."""
    if ncvt > 0:
        dlasr(b"L", b"V", direct, m - ll + 1, ncvt, cv, sv, vt.pm(ldvt, ll, 1), ldvt)
    if nru > 0:
        dlasr(b"R", b"V", direct, nru, m - ll + 1, cu, su, u.pm(ldu, 1, ll), ldu)
    if ncc > 0:
        dlasr(b"L", b"V", direct, m - ll + 1, ncc, cu, su, c.pm(ldc, ll, 1), ldc)


def dbdsqr(uplo, n, ncvt, nru, ncc, d: F, e: F, vt: F, ldvt, u: F, ldu, c: F, ldc,
           work: F) -> int:  # fmt: skip
    """``DBDSQR``: the SVD ``B = Q S P'`` of a bidiagonal by implicit QR;
    ``VT := P' VT``, ``U := U Q``, ``C := Q' C``. Returns ``INFO``."""
    hndrth = 0.01
    maxitr = 6
    lower = lsame(uplo, b"L")
    if not lsame(uplo, b"U") and not lower:
        return -1
    if n < 0:
        return -2
    if ncvt < 0:
        return -3
    if nru < 0:
        return -4
    if ncc < 0:
        return -5
    if (ncvt == 0 and ldvt < 1) or (ncvt > 0 and ldvt < max(1, n)):
        return -9
    if ldu < max(1, nru):
        return -11
    if (ncc == 0 and ldc < 1) or (ncc > 0 and ldc < max(1, n)):
        return -13
    if n == 0:
        return 0
    if n > 1:
        rotate = ncvt > 0 or nru > 0 or ncc > 0
        if not rotate:
            info = dlasq1(n, d, e, work)
            if info != 2:
                return info
        nm1 = n - 1
        nm12 = nm1 + nm1
        nm13 = nm12 + nm1
        idir = 0
        eps = EPS
        unfl = SAFMIN
        if lower:
            for i in range(1, n):
                cs, sn, r = dlartg(d(i), e(i))
                d.set(i, r)
                e.set(i, sn * d(i + 1))
                d.set(i + 1, cs * d(i + 1))
                work.set(i, cs)
                work.set(nm1 + i, sn)
            if nru > 0:
                dlasr(b"R", b"V", b"F", nru, n, work, work.p(n), u, ldu)
            if ncc > 0:
                dlasr(b"L", b"V", b"F", n, ncc, work, work.p(n), c, ldc)
        tolmul = fmax(10.0, fmin(100.0, _f(math.pow(eps, -0.125))))
        tol = tolmul * eps
        smax = _f(0.0)
        for i in range(1, n + 1):
            smax = fmax(smax, abs(d(i)))
        for i in range(1, n):
            smax = fmax(smax, abs(e(i)))
        smin = _f(0.0)
        nf = _f(n)
        if tol >= 0.0:
            sminoa = abs(d(1))
            if sminoa != 0.0:
                mu = sminoa
                for i in range(2, n + 1):
                    mu = abs(d(i)) * (mu / (mu + abs(e(i - 1))))
                    sminoa = fmin(sminoa, mu)
                    if sminoa == 0.0:
                        break
            sminoa = sminoa / sqrt(nf)
            thresh = fmax(tol * sminoa, _f(maxitr) * (nf * (nf * unfl)))
        else:
            thresh = fmax(abs(tol) * smax, _f(maxitr) * (nf * (nf * unfl)))
        maxitdivn = maxitr * n
        iterdivn = 0
        it = -1
        oldll = -1
        oldm = -1
        m = n
        converged = False
        while True:
            if m <= 1:
                converged = True
                break
            if it >= n:
                it -= n
                iterdivn += 1
                if iterdivn >= maxitdivn:
                    break
            if tol < 0.0 and abs(d(m)) <= thresh:
                d.set(m, 0.0)
            smax = abs(d(m))
            ll = 0
            split = False
            for lll in range(1, m):
                ll = m - lll
                abss = abs(d(ll))
                abse = abs(e(ll))
                if tol < 0.0 and abss <= thresh:
                    d.set(ll, 0.0)
                if abse <= thresh:
                    split = True
                    break
                smax = fmax(fmax(smax, abss), abse)
            if split:
                e.set(ll, 0.0)
                if ll == m - 1:
                    m -= 1
                    continue
            else:
                ll = 0
            ll += 1
            if ll == m - 1:
                sigmn, sigmx, sinr, cosr, sinl, cosl = dlasv2(d(m - 1), e(m - 1), d(m))
                d.set(m - 1, sigmx)
                e.set(m - 1, 0.0)
                d.set(m, sigmn)
                if ncvt > 0:
                    drot(
                        ncvt,
                        vt.pm(ldvt, m - 1, 1),
                        ldvt,
                        vt.pm(ldvt, m, 1),
                        ldvt,
                        cosr,
                        sinr,
                    )
                if nru > 0:
                    drot(nru, u.pm(ldu, 1, m - 1), 1, u.pm(ldu, 1, m), 1, cosl, sinl)
                if ncc > 0:
                    drot(
                        ncc, c.pm(ldc, m - 1, 1), ldc, c.pm(ldc, m, 1), ldc, cosl, sinl
                    )
                m -= 2
                continue
            if ll > oldm or m < oldll:
                idir = 1 if abs(d(ll)) >= abs(d(m)) else 2
            restart = False
            if idir == 1:
                if abs(e(m - 1)) <= abs(tol) * abs(d(m)) or (
                    tol < 0.0 and abs(e(m - 1)) <= thresh
                ):
                    e.set(m - 1, 0.0)
                    continue
                if tol >= 0.0:
                    mu = abs(d(ll))
                    smin = mu
                    for lll in range(ll, m):
                        if abs(e(lll)) <= tol * mu:
                            e.set(lll, 0.0)
                            restart = True
                            break
                        mu = abs(d(lll + 1)) * (mu / (mu + abs(e(lll))))
                        smin = fmin(smin, mu)
            else:
                if abs(e(ll)) <= abs(tol) * abs(d(ll)) or (
                    tol < 0.0 and abs(e(ll)) <= thresh
                ):
                    e.set(ll, 0.0)
                    continue
                if tol >= 0.0:
                    mu = abs(d(m))
                    smin = mu
                    lll = m - 1
                    while lll >= ll:
                        if abs(e(lll)) <= tol * mu:
                            e.set(lll, 0.0)
                            restart = True
                            break
                        mu = abs(d(lll)) * (mu / (mu + abs(e(lll))))
                        smin = fmin(smin, mu)
                        lll -= 1
            if restart:
                continue
            oldll = ll
            oldm = m
            if tol >= 0.0 and nf * tol * (smin / smax) <= fmax(eps, hndrth * tol):
                shift = _f(0.0)
            else:
                if idir == 1:
                    sll = abs(d(ll))
                    shift = dlas2(d(m - 1), e(m - 1), d(m))[0]
                else:
                    sll = abs(d(m))
                    shift = dlas2(d(ll), e(ll), d(ll + 1))[0]
                if sll > 0.0:
                    q = shift / sll
                    if q * q < eps:
                        shift = _f(0.0)
            it = it + m - ll
            if shift == 0.0:
                if idir == 1:
                    cs = _f(1.0)
                    oldcs = _f(1.0)
                    oldsn = _f(0.0)
                    for i in range(ll, m):
                        cs, sn, r = dlartg(d(i) * cs, e(i))
                        if i > ll:
                            e.set(i - 1, oldsn * r)
                        oldcs, oldsn, di = dlartg(oldcs * r, d(i + 1) * sn)
                        d.set(i, di)
                        work.set(i - ll + 1, cs)
                        work.set(i - ll + 1 + nm1, sn)
                        work.set(i - ll + 1 + nm12, oldcs)
                        work.set(i - ll + 1 + nm13, oldsn)
                    h = d(m) * cs
                    d.set(m, h * oldcs)
                    e.set(m - 1, h * oldsn)
                    _bdsqr_apply(b"F", m, ll, n, ncvt, nru, ncc, vt, ldvt, u, ldu, c, ldc,
                                 work, work.p(n), work.p(nm12 + 1), work.p(nm13 + 1))  # fmt: skip
                    if abs(e(m - 1)) <= thresh:
                        e.set(m - 1, 0.0)
                else:
                    cs = _f(1.0)
                    oldcs = _f(1.0)
                    oldsn = _f(0.0)
                    i = m
                    while i >= ll + 1:
                        cs, sn, r = dlartg(d(i) * cs, e(i - 1))
                        if i < m:
                            e.set(i, oldsn * r)
                        oldcs, oldsn, di = dlartg(oldcs * r, d(i - 1) * sn)
                        d.set(i, di)
                        work.set(i - ll, cs)
                        work.set(i - ll + nm1, -sn)
                        work.set(i - ll + nm12, oldcs)
                        work.set(i - ll + nm13, -oldsn)
                        i -= 1
                    h = d(ll) * cs
                    d.set(ll, h * oldcs)
                    e.set(ll, h * oldsn)
                    _bdsqr_apply(b"B", m, ll, n, ncvt, nru, ncc, vt, ldvt, u, ldu, c, ldc,
                                 work.p(nm12 + 1), work.p(nm13 + 1), work, work.p(n))  # fmt: skip
                    if abs(e(ll)) <= thresh:
                        e.set(ll, 0.0)
            elif idir == 1:
                f = (abs(d(ll)) - shift) * (sign(1.0, d(ll)) + shift / d(ll))
                g = e(ll)
                for i in range(ll, m):
                    cosr, sinr, r = dlartg(f, g)
                    if i > ll:
                        e.set(i - 1, r)
                    di = d(i)
                    ei = e(i)
                    f = fma(cosr, di, sinr * ei)
                    e.set(i, fma(cosr, ei, -(sinr * di)))
                    g = sinr * d(i + 1)
                    d.set(i + 1, cosr * d(i + 1))
                    cosl, sinl, r = dlartg(f, g)
                    d.set(i, r)
                    ei = e(i)
                    di1 = d(i + 1)
                    f = fma(cosl, ei, sinl * di1)
                    d.set(i + 1, fma(cosl, di1, -(sinl * ei)))
                    if i < m - 1:
                        g = sinl * e(i + 1)
                        e.set(i + 1, cosl * e(i + 1))
                    work.set(i - ll + 1, cosr)
                    work.set(i - ll + 1 + nm1, sinr)
                    work.set(i - ll + 1 + nm12, cosl)
                    work.set(i - ll + 1 + nm13, sinl)
                e.set(m - 1, f)
                _bdsqr_apply(b"F", m, ll, n, ncvt, nru, ncc, vt, ldvt, u, ldu, c, ldc,
                             work, work.p(n), work.p(nm12 + 1), work.p(nm13 + 1))  # fmt: skip
                if abs(e(m - 1)) <= thresh:
                    e.set(m - 1, 0.0)
            else:
                f = (abs(d(m)) - shift) * (sign(1.0, d(m)) + shift / d(m))
                g = e(m - 1)
                i = m
                while i >= ll + 1:
                    cosr, sinr, r = dlartg(f, g)
                    if i < m:
                        e.set(i, r)
                    di = d(i)
                    ei1 = e(i - 1)
                    f = fma(cosr, di, sinr * ei1)
                    e.set(i - 1, fma(cosr, ei1, -(sinr * di)))
                    g = sinr * d(i - 1)
                    d.set(i - 1, cosr * d(i - 1))
                    cosl, sinl, r = dlartg(f, g)
                    d.set(i, r)
                    ei1 = e(i - 1)
                    di1 = d(i - 1)
                    f = fma(cosl, ei1, sinl * di1)
                    d.set(i - 1, fma(cosl, di1, -(sinl * ei1)))
                    if i > ll + 1:
                        g = sinl * e(i - 2)
                        e.set(i - 2, cosl * e(i - 2))
                    work.set(i - ll, cosr)
                    work.set(i - ll + nm1, -sinr)
                    work.set(i - ll + nm12, cosl)
                    work.set(i - ll + nm13, -sinl)
                    i -= 1
                e.set(ll, f)
                if abs(e(ll)) <= thresh:
                    e.set(ll, 0.0)
                _bdsqr_apply(b"B", m, ll, n, ncvt, nru, ncc, vt, ldvt, u, ldu, c, ldc,
                             work.p(nm12 + 1), work.p(nm13 + 1), work, work.p(n))  # fmt: skip
        if not converged:
            info = 0
            for i in range(1, n):
                if e(i) != 0.0:
                    info += 1
            return info
    for i in range(1, n + 1):
        if d(i) == 0.0:
            d.set(i, 0.0)
        if d(i) < 0.0:
            d.set(i, -d(i))
            if ncvt > 0:
                dscal(ncvt, -1.0, vt.pm(ldvt, i, 1), ldvt)
    for i in range(1, n):
        isub = 1
        smin = d(1)
        for j in range(2, n + 2 - i):
            if d(j) <= smin:
                isub = j
                smin = d(j)
        if isub != n + 1 - i:
            d.set(isub, d(n + 1 - i))
            d.set(n + 1 - i, smin)
            if ncvt > 0:
                dswap(ncvt, vt.pm(ldvt, isub, 1), ldvt, vt.pm(ldvt, n + 1 - i, 1), ldvt)
            if nru > 0:
                dswap(nru, u.pm(ldu, 1, isub), 1, u.pm(ldu, 1, n + 1 - i), 1)
            if ncc > 0:
                dswap(ncc, c.pm(ldc, isub, 1), ldc, c.pm(ldc, n + 1 - i, 1), ldc)
    return 0


def dlasdq(uplo, sqre, n, ncvt, nru, ncc, d: F, e: F, vt: F, ldvt, u: F, ldu, c: F, ldc,
           work: F) -> int:  # fmt: skip
    """``DLASDQ``: the SVD of an upper or lower bidiagonal, square or with
    one extra column or row (``sqre = 1``); singular values ascending in
    ``d``. Returns ``INFO``."""
    iuplo = 0
    if lsame(uplo, b"U"):
        iuplo = 1
    if lsame(uplo, b"L"):
        iuplo = 2
    if iuplo == 0:
        return -1
    if not 0 <= sqre <= 1:
        return -2
    if n < 0:
        return -3
    if ncvt < 0:
        return -4
    if nru < 0:
        return -5
    if ncc < 0:
        return -6
    if (ncvt == 0 and ldvt < 1) or (ncvt > 0 and ldvt < max(1, n)):
        return -10
    if ldu < max(1, nru):
        return -12
    if (ncc == 0 and ldc < 1) or (ncc > 0 and ldc < max(1, n)):
        return -14
    if n == 0:
        return 0
    rotate = ncvt > 0 or nru > 0 or ncc > 0
    np1 = n + 1
    sqre1 = sqre
    if iuplo == 1 and sqre1 == 1:
        for i in range(1, n):
            cs, sn, r = dlartg(d(i), e(i))
            d.set(i, r)
            e.set(i, sn * d(i + 1))
            d.set(i + 1, cs * d(i + 1))
            if rotate:
                work.set(i, cs)
                work.set(n + i, sn)
        cs, sn, r = dlartg(d(n), e(n))
        d.set(n, r)
        e.set(n, 0.0)
        if rotate:
            work.set(n, cs)
            work.set(n + n, sn)
        iuplo = 2
        sqre1 = 0
        if ncvt > 0:
            dlasr(b"L", b"V", b"F", np1, ncvt, work, work.p(np1), vt, ldvt)
    if iuplo == 2:
        for i in range(1, n):
            cs, sn, r = dlartg(d(i), e(i))
            d.set(i, r)
            e.set(i, sn * d(i + 1))
            d.set(i + 1, cs * d(i + 1))
            if rotate:
                work.set(i, cs)
                work.set(n + i, sn)
        if sqre1 == 1:
            cs, sn, r = dlartg(d(n), e(n))
            d.set(n, r)
            if rotate:
                work.set(n, cs)
                work.set(n + n, sn)
        if nru > 0:
            dlasr(
                b"R",
                b"V",
                b"F",
                nru,
                n if sqre1 == 0 else np1,
                work,
                work.p(np1),
                u,
                ldu,
            )
        if ncc > 0:
            dlasr(
                b"L",
                b"V",
                b"F",
                n if sqre1 == 0 else np1,
                ncc,
                work,
                work.p(np1),
                c,
                ldc,
            )
    info = dbdsqr(b"U", n, ncvt, nru, ncc, d, e, vt, ldvt, u, ldu, c, ldc, work)
    for i in range(1, n + 1):
        isub = i
        smin = d(i)
        for j in range(i + 1, n + 1):
            if d(j) < smin:
                isub = j
                smin = d(j)
        if isub != i:
            d.set(isub, d(i))
            d.set(i, smin)
            if ncvt > 0:
                dswap(ncvt, vt.pm(ldvt, isub, 1), ldvt, vt.pm(ldvt, i, 1), ldvt)
            if nru > 0:
                dswap(nru, u.pm(ldu, 1, isub), 1, u.pm(ldu, 1, i), 1)
            if ncc > 0:
                dswap(ncc, c.pm(ldc, isub, 1), ldc, c.pm(ldc, i, 1), ldc)
    return info


# ---------------------------------------------------------------------------
# lasd.rs: DBDSDC, DLASD0-DLASD5 and DLASDT.

_LASD_SMLSIZ = 25
_LASD_MAXIT = 400


def _dlasd5(i, d: F, z: F, delta: F, rho, work: F):
    """``DLASD5``: the ``i``-th root of the 2-by-2 secular equation.
    Returns ``dsigma``."""
    d1 = d(1)
    d2 = d(2)
    z1 = z(1)
    z2 = z(2)
    dl = d2 - d1
    delsq = dl * (d2 + d1)
    rzz = rho * (z1 * z1 + z2 * z2)
    if i == 1:
        w = (
            1.0
            + 4.0 * rho * (z2 * z2 / fma(d2, 3.0, d1) - z1 * z1 / fma(d1, 3.0, d2)) / dl
        )
        if w > 0.0:
            b = delsq + rzz
            c = rho * z1 * z1 * delsq
            tau = 2.0 * c / (b + sqrt(abs(fma(b, b, -(c * 4.0)))))
            tau = tau / (d1 + sqrt(fma(d1, d1, tau)))
            delta.set(1, -tau)
            delta.set(2, dl - tau)
            work.set(1, fma(d1, 2.0, tau))
            work.set(2, (d1 + tau) + d2)
            return d1 + tau
        b = -delsq + rzz
        c = rho * z2 * z2 * delsq
        sq = sqrt(fma(b, b, c * 4.0))
        tau = -2.0 * c / (b + sq) if b > 0.0 else (b - sq) / 2.0
        tau = tau / (d2 + sqrt(abs(fma(d2, d2, tau))))
    else:
        b = -delsq + rzz
        c = rho * z2 * z2 * delsq
        sq = sqrt(fma(b, b, c * 4.0))
        tau = (b + sq) / 2.0 if b > 0.0 else 2.0 * c / (-b + sq)
        tau = tau / (d2 + sqrt(fma(d2, d2, tau)))
    delta.set(1, -(dl + tau))
    delta.set(2, -tau)
    work.set(1, d1 + tau + d2)
    work.set(2, fma(d2, 2.0, tau))
    return d2 + tau


def _sec_term(z: F, work: F, delta: F, j, s, ds, erretm):
    """One term of a secular sum: ``z(j) / (work(j) delta(j))`` into ``s``
    and its square into ``ds``, each in one rounding, then ``erretm + s``."""
    temp = z(j) / (work(j) * delta(j))
    s = fma(z(j), temp, s)
    return s, fma(temp, temp, ds), erretm + s


def _sec_sums(n, iim1, iip1, z: F, work: F, delta: F):
    """``(psi, dpsi, phi, dphi, erretm)`` over the poles below ``iim1 + 1``
    and above ``iip1 - 1``."""
    psi = dpsi = erretm = _f(0.0)
    for j in range(1, iim1 + 1):
        psi, dpsi, erretm = _sec_term(z, work, delta, j, psi, dpsi, erretm)
    erretm = abs(erretm)
    phi = dphi = _f(0.0)
    j = n
    while j >= iip1:
        phi, dphi, erretm = _sec_term(z, work, delta, j, phi, dphi, erretm)
        j -= 1
    return psi, dpsi, phi, dphi, erretm


def dlasd4(n, i, d: F, z: F, delta: F, rho, work: F):
    """``DLASD4``: the ``i``-th updated singular value of the secular
    equation for ascending ``d >= 0``, with ``delta(j) = d(j) - sigma`` and
    ``work(j) = d(j) + sigma``. Returns ``(INFO, sigma)``."""
    rho = _f(rho)
    if n == 1:
        sigma = sqrt(fma(d(1), d(1), rho * z(1) * z(1)))
        delta.set(1, 1.0)
        work.set(1, 1.0)
        return 0, sigma
    if n == 2:
        return 0, _dlasd5(i, d, z, delta, rho, work)
    eps = EPS
    rhoinv = 1.0 / rho
    info = 0
    if i == n:
        ii = n - 1
        niter = 1
        dn = d(n)
        dn2 = dn * dn
        temp = rho / 2.0
        temp1 = temp / (dn + sqrt(dn2 + temp))
        for j in range(1, n + 1):
            work.set(j, d(j) + dn + temp1)
            delta.set(j, (d(j) - dn) - temp1)
        psi = _f(0.0)
        for j in range(1, n - 1):
            psi = psi + z(j) * z(j) / (delta(j) * work(j))
        c = rhoinv + psi
        w = (c + z(ii) * z(ii) / (delta(ii) * work(ii))
             + z(n) * z(n) / (delta(n) * work(n)))  # fmt: skip

        def quad(c):
            delsq = (dn - d(n - 1)) * (dn + d(n - 1))
            a = fma(-c, delsq, z(n - 1) * z(n - 1)) + z(n) * z(n)
            b = z(n) * z(n) * delsq
            sq = sqrt(fma(a, a, c * (b * 4.0)))
            return 2.0 * b / (sq - a) if a < 0.0 else (a + sq) / (2.0 * c)

        if w <= 0.0:
            temp1 = sqrt(dn2 + rho)
            temp = (z(n - 1) * z(n - 1)
                    / ((d(n - 1) + temp1) * (dn - d(n - 1) + rho / (dn + temp1)))
                    + z(n) * z(n) / rho)  # fmt: skip
            if c <= temp:
                tau = rho
            else:
                tau2 = quad(c)
                tau = tau2 / (dn + sqrt(dn2 + tau2))
        else:
            tau2 = quad(c)
            tau = tau2 / (dn + sqrt(dn2 + tau2))
        sigma = dn + tau
        for j in range(1, n + 1):
            delta.set(j, (d(j) - dn) - tau)
            work.set(j, d(j) + dn + tau)

        def evaln():
            psi, dpsi, _phi, _dphi, erretm = _sec_sums(ii, ii, ii + 1, z, work, delta)
            t = zn / (work(n) * delta(n))
            erretm = fma(-zn, t, fma(fma(-zn, t, -psi), 8.0, erretm)) + rhoinv
            return dpsi, t * t, erretm, fma(zn, t, rhoinv) + psi

        zn = z(n)
        psi, dpsi, _phi, _dphi, erretm = _sec_sums(ii, ii, ii + 1, z, work, delta)
        t = zn / (delta(n) * work(n))
        dphi = t * t
        erretm = fma(-zn, t, fma(fma(-zn, t, -psi), 8.0, erretm)) + rhoinv
        w = fma(zn, t, rhoinv) + psi
        if abs(w) <= eps * erretm:
            return info, sigma
        niter += 1
        dtnsq1 = work(n - 1) * delta(n - 1)
        dtnsq = work(n) * delta(n)
        c = fma(-dphi, dtnsq, fma(-dtnsq1, dpsi, w))
        a = fma(-(dtnsq1 * dtnsq), dpsi + dphi, (dtnsq + dtnsq1) * w)
        b = dtnsq * dtnsq1 * w
        if c < 0.0:
            c = abs(c)
        ssq = sigma * sigma
        if c == 0.0:
            eta = rho - ssq
        else:
            sq = sqrt(abs(fma(a, a, -(c * (b * 4.0)))))
            eta = (a + sq) / (2.0 * c) if a >= 0.0 else 2.0 * b / (a - sq)
        if w * eta > 0.0:
            eta = -w / (dpsi + dphi)
        temp = eta - dtnsq
        if temp > rho:
            eta = rho + dtnsq
        eta = eta / (sigma + sqrt(eta + ssq))
        tau = tau + eta
        sigma = sigma + eta
        for j in range(1, n + 1):
            delta.set(j, delta(j) - eta)
            work.set(j, work(j) + eta)
        dpsi, dphi, erretm, w = evaln()
        for _niter in range(niter + 1, _LASD_MAXIT + 1):
            if abs(w) <= eps * erretm:
                return info, sigma
            dtnsq1 = work(n - 1) * delta(n - 1)
            dtnsq = work(n) * delta(n)
            c = fma(-dtnsq, dphi, fma(-dtnsq1, dpsi, w))
            p = dtnsq1 * dtnsq
            a = fma(dtnsq + dtnsq1, w, -(p * (dpsi + dphi)))
            b = p * w
            sq = sqrt(abs(fma(a, a, -(c * (b * 4.0)))))
            eta = (a + sq) / (2.0 * c) if a >= 0.0 else 2.0 * b / (a - sq)
            if w * eta > 0.0:
                eta = -w / (dpsi + dphi)
            temp = eta - dtnsq
            if temp <= 0.0:
                eta = eta / 2.0
            eta = eta / (sigma + sqrt(fma(sigma, sigma, eta)))
            tau = tau + eta
            sigma = sigma + eta
            for j in range(1, n + 1):
                delta.set(j, delta(j) - eta)
                work.set(j, work(j) + eta)
            dpsi, dphi, erretm, w = evaln()
        return 1, sigma

    niter = 1
    ip1 = i + 1
    di = d(i)
    dip1 = d(ip1)
    delsq = (dip1 - di) * (dip1 + di)
    delsq2 = delsq / 2.0
    di2 = di * di
    dip12 = dip1 * dip1
    zi2 = z(i) * z(i)
    zip12 = z(ip1) * z(ip1)
    sq2 = sqrt((di2 + dip12) / 2.0)
    temp = delsq2 / (di + sq2)
    for j in range(1, n + 1):
        work.set(j, d(j) + di + temp)
        delta.set(j, (d(j) - di) - temp)
    psi = _f(0.0)
    for j in range(1, i):
        psi = psi + z(j) * z(j) / (work(j) * delta(j))
    phi = _f(0.0)
    j = n
    while j >= i + 2:
        phi = phi + z(j) * z(j) / (work(j) * delta(j))
        j -= 1
    c = rhoinv + psi + phi
    w = (c + z(i) * z(i) / (work(i) * delta(i))
         + z(ip1) * z(ip1) / (work(ip1) * delta(ip1)))  # fmt: skip
    geomavg = False
    cdelsq = c * delsq
    if w > 0.0:
        orgati = True
        ii = i
        sglb = _f(0.0)
        sgub = delsq2 / (di + sq2)
        a = (cdelsq + zi2) + zip12
        b = zi2 * delsq
        sq = sqrt(abs(fma(a, a, -(c * (b * 4.0)))))
        tau2 = 2.0 * b / (a + sq) if a > 0.0 else (a - sq) / (2.0 * c)
        tau = tau2 / (di + sqrt(di2 + tau2))
        temp = sqrt(eps)
        if di <= temp * dip1 and abs(z(i)) <= temp and di > 0.0:
            tau = fmin(10.0 * di, sgub)
            geomavg = True
    else:
        orgati = False
        ii = ip1
        sglb = -delsq2 / (d(ii) + sq2)
        sgub = _f(0.0)
        a = (cdelsq - zi2) - zip12
        b = zip12 * delsq
        sq = sqrt(abs(fma(a, a, c * (b * 4.0))))
        tau2 = 2.0 * b / (a - sq) if a < 0.0 else -(a + sq) / (2.0 * c)
        tau = tau2 / (dip1 + sqrt(abs(dip12 + tau2)))
    dii = d(ii)
    sigma = dii + tau
    for j in range(1, n + 1):
        work.set(j, d(j) + dii + tau)
        delta.set(j, (d(j) - dii) - tau)
    iim1 = ii - 1
    iip1 = ii + 1
    psi, dpsi, phi, dphi, erretm = _sec_sums(n, iim1, iip1, z, work, delta)
    w = rhoinv + phi + psi
    swtch3 = False
    if orgati:
        if w < 0.0:
            swtch3 = True
    elif w > 0.0:
        swtch3 = True
    if ii == 1 or ii == n:
        swtch3 = False
    zii = z(ii)
    t = zii / (work(ii) * delta(ii))
    dw = fma(t, t, dpsi + dphi)
    t2 = zii * t
    w = w + t2
    erretm = fma(abs(t2), 3.0, fma(phi - psi, 8.0, erretm) + 2.0 * rhoinv)
    if abs(w) <= eps * erretm:
        return info, sigma
    if w <= 0.0:
        sglb = fmax(sglb, tau)
    else:
        sgub = fmin(sgub, tau)
    niter += 1
    eta = _f(0.0)
    zz = [_f(0.0)] * 3
    if not swtch3:
        dtipsq = work(ip1) * delta(ip1)
        dtisq = work(i) * delta(i)
        if orgati:
            q = z(i) / dtisq
            c = fma(delsq, q * q, fma(-dw, dtipsq, w))
        else:
            q = z(ip1) / dtipsq
            c = fma(-delsq, q * q, fma(-dw, dtisq, w))
        p = dtipsq * dtisq
        a = fma(w, dtipsq + dtisq, -(p * dw))
        b = p * w
        if c == 0.0:
            if a == 0.0:
                if orgati:
                    a = fma(dtipsq * dtipsq, dpsi + dphi, zi2)
                else:
                    a = fma(dtisq * dtisq, dpsi + dphi, zip12)
            eta = b / a
        else:
            sq = sqrt(abs(fma(a, a, -(c * (b * 4.0)))))
            eta = (a - sq) / (2.0 * c) if a <= 0.0 else 2.0 * b / (a + sq)
    else:
        dtiim = work(iim1) * delta(iim1)
        dtiip = work(iip1) * delta(iip1)
        temp = rhoinv + psi + phi
        diim1 = d(iim1)
        diip1 = d(iip1)
        if orgati:
            temp1 = z(iim1) / dtiim
            temp1 = temp1 * temp1
            c = fma(-((diim1 - diip1) * (diim1 + diip1)), temp1,
                    fma(-dtiip, dpsi + dphi, temp))  # fmt: skip
            zz[0] = z(iim1) * z(iim1)
            if dpsi < temp1:
                zz[2] = dtiip * dtiip * dphi
            else:
                zz[2] = dtiip * dtiip * ((dpsi - temp1) + dphi)
        else:
            temp1 = z(iip1) / dtiip
            temp1 = temp1 * temp1
            c = fma(-((diip1 - diim1) * (diim1 + diip1)), temp1,
                    fma(-dtiim, dpsi + dphi, temp))  # fmt: skip
            if dphi < temp1:
                zz[0] = dtiim * dtiim * dpsi
            else:
                zz[0] = dtiim * dtiim * (dpsi + (dphi - temp1))
            zz[2] = z(iip1) * z(iip1)
        zz[1] = zii * zii
        dd = F(np.array([dtiim, delta(ii) * work(ii), dtiip]))
        info, eta = _dlaed6(niter, orgati, c, dd, zz, w)
        if info != 0:
            swtch3 = False
            info = 0
            dtipsq = work(ip1) * delta(ip1)
            dtisq = work(i) * delta(i)
            if orgati:
                q = z(i) / dtisq
                c = fma(delsq, q * q, fma(-dw, dtipsq, w))
            else:
                q = z(ip1) / dtipsq
                c = fma(-delsq, q * q, fma(-dw, dtisq, w))
            p = dtipsq * dtisq
            a = fma(w, dtipsq + dtisq, -(p * dw))
            b = p * w
            if c == 0.0:
                if a == 0.0:
                    if orgati:
                        a = fma(z(i), z(i), dtipsq * dtipsq * (dpsi + dphi))
                    else:
                        a = fma(z(ip1), z(ip1), dtisq * dtisq * (dpsi + dphi))
                eta = b / a
            else:
                sq = sqrt(abs(fma(a, a, -(c * (b * 4.0)))))
                eta = (a - sq) / (2.0 * c) if a <= 0.0 else 2.0 * b / (a + sq)

    def bracket(eta, w, tau, sglb, sgub):
        if w * eta >= 0.0:
            eta = -w / dw
        eta = eta / (sigma + sqrt(fma(sigma, sigma, eta)))
        temp = tau + eta
        if temp > sgub or temp < sglb:
            eta = (sgub - tau) / 2.0 if w < 0.0 else (sglb - tau) / 2.0
            if geomavg:
                if w < 0.0:
                    if tau > 0.0:
                        eta = sqrt(sgub * tau) - tau
                elif sglb > 0.0:
                    eta = sqrt(sglb * tau) - tau
        return eta

    def evali():
        psi, dpsi, phi, dphi, erretm = _sec_sums(n, iim1, iip1, z, work, delta)
        tau2 = work(ii) * delta(ii)
        t = zii / tau2
        dw = fma(t, t, dpsi + dphi)
        t2 = zii * t
        w = rhoinv + phi + psi + t2
        erretm = fma(abs(t2), 3.0, 2.0 * rhoinv + fma(phi - psi, 8.0, erretm))
        return psi, dpsi, phi, dphi, erretm, dw, w

    eta = bracket(eta, w, tau, sglb, sgub)
    prew = w
    tau = tau + eta
    sigma = sigma + eta
    for j in range(1, n + 1):
        work.set(j, work(j) + eta)
        delta.set(j, delta(j) - eta)
    psi, dpsi, phi, dphi, erretm, dw, w = evali()
    swtch = False
    if orgati:
        if -w > abs(prew) / 10.0:
            swtch = True
    elif w > abs(prew) / 10.0:
        swtch = True

    def two_pole(dpsi, dphi):
        dtipsq = work(ip1) * delta(ip1)
        dtisq = work(i) * delta(i)
        if not swtch:
            if orgati:
                q = z(i) / dtisq
                c = fma(delsq, q * q, fma(-dtipsq, dw, w))
            else:
                q = z(ip1) / dtipsq
                c = fma(-delsq, q * q, fma(-dtisq, dw, w))
        else:
            t = zii / (work(ii) * delta(ii))
            tt = t * t
            if orgati:
                dpsi = dpsi + tt
            else:
                dphi = dphi + tt
            c = fma(-dphi, dtipsq, fma(-dpsi, dtisq, w))
        p = dtipsq * dtisq
        a = fma(dtipsq + dtisq, w, -(p * dw))
        b = p * w
        if c == 0.0:
            if a == 0.0:
                if not swtch:
                    if orgati:
                        a = fma(z(i), z(i), dtipsq * dtipsq * (dpsi + dphi))
                    else:
                        a = fma(z(ip1), z(ip1), dtisq * dtisq * (dpsi + dphi))
                else:
                    a = fma(dtisq * dtisq, dpsi, dtipsq * dtipsq * dphi)
            return b / a, dpsi, dphi
        sq = sqrt(abs(fma(a, a, -(c * (b * 4.0)))))
        eta = (a - sq) / (2.0 * c) if a <= 0.0 else 2.0 * b / (a + sq)
        return eta, dpsi, dphi

    for kniter in range(niter + 1, _LASD_MAXIT + 1):
        if abs(w) <= eps * erretm:
            return info, sigma
        if w <= 0.0:
            sglb = fmax(sglb, tau)
        else:
            sgub = fmin(sgub, tau)
        if not swtch3:
            eta, dpsi, dphi = two_pole(dpsi, dphi)
        else:
            dtiim = work(iim1) * delta(iim1)
            dtiip = work(iip1) * delta(iip1)
            temp = rhoinv + psi + phi
            if swtch:
                c = fma(-dtiip, dphi, fma(-dtiim, dpsi, temp))
                zz[0] = dtiim * dtiim * dpsi
                zz[2] = dtiip * dtiip * dphi
            elif orgati:
                temp1 = z(iim1) / dtiim
                temp1 = temp1 * temp1
                diim1 = d(iim1)
                diip1 = d(iip1)
                c = fma(-((diim1 - diip1) * (diim1 + diip1)), temp1,
                        fma(-dtiip, dpsi + dphi, temp))  # fmt: skip
                zz[0] = z(iim1) * z(iim1)
                if dpsi < temp1:
                    zz[2] = dtiip * dtiip * dphi
                else:
                    zz[2] = dtiip * dtiip * ((dpsi - temp1) + dphi)
            else:
                temp1 = z(iip1) / dtiip
                temp1 = temp1 * temp1
                diim1 = d(iim1)
                diip1 = d(iip1)
                c = fma(-((diip1 - diim1) * (diim1 + diip1)), temp1,
                        fma(-dtiim, dpsi + dphi, temp))  # fmt: skip
                if dphi < temp1:
                    zz[0] = dtiim * dtiim * dpsi
                else:
                    zz[0] = dtiim * dtiim * (dpsi + (dphi - temp1))
                zz[2] = z(iip1) * z(iip1)
            dd = F(np.array([dtiim, delta(ii) * work(ii), dtiip]))
            info, eta = _dlaed6(kniter, orgati, c, dd, zz, w)
            if info != 0:
                swtch3 = False
                info = 0
                eta, dpsi, dphi = two_pole(dpsi, dphi)
        eta = bracket(eta, w, tau, sglb, sgub)
        prew = w
        tau = tau + eta
        sigma = sigma + eta
        for j in range(1, n + 1):
            work.set(j, work(j) + eta)
            delta.set(j, delta(j) - eta)
        psi, dpsi, phi, dphi, erretm, dw, w = evali()
        if w * prew > 0.0 and abs(w) > abs(prew) / 10.0:
            swtch = not swtch
    return 1, sigma


def dlasdt(n, inode: I, ndiml: I, ndimr: I, msub):
    """``DLASDT``: the computation tree on ``n`` rows with leaves of at most
    ``msub`` rows. Returns ``(lvl, nd)``."""
    maxn = max(1, n)
    temp = math.log(_f(maxn) / _f(msub + 1)) / math.log(2.0)
    lvl = _as_i32(temp) + 1
    i = n // 2
    inode.set(1, i + 1)
    ndiml.set(1, i)
    ndimr.set(1, n - i - 1)
    il = 0
    ir = 1
    llst = 1
    for _nlvl in range(1, lvl):
        for i in range(llst):
            il += 2
            ir += 2
            ncrnt = llst + i
            ndiml.set(il, ndiml(ncrnt) // 2)
            ndimr.set(il, ndiml(ncrnt) - ndiml(il) - 1)
            inode.set(il, inode(ncrnt) - ndimr(il) - 1)
            ndiml.set(ir, ndimr(ncrnt) // 2)
            ndimr.set(ir, ndimr(ncrnt) - ndiml(ir) - 1)
            inode.set(ir, inode(ncrnt) + ndiml(ir) + 1)
        llst *= 2
    return lvl, llst * 2 - 1


def _dlasd2(nl, nr, sqre, d: F, z: F, alpha, beta, u: F, ldu, vt: F, ldvt, dsigma: F,
            u2: F, ldu2, vt2: F, ldvt2, idxp: I, idx: I, idxc: I, idxq: I,
            coltyp: I) -> int:  # fmt: skip
    """``DLASD2``: merges and deflates the two sets of singular values of
    ``DLASD1``; returns the size ``k`` of the secular equation."""
    n = nl + nr + 1
    m = n + sqre
    nlp1 = nl + 1
    nlp2 = nl + 2
    z1 = alpha * vt.m(ldvt, nlp1, nlp1)
    z.set(1, z1)
    i = nl
    while i >= 1:
        z.set(i + 1, alpha * vt.m(ldvt, i, nlp1))
        d.set(i + 1, d(i))
        idxq.set(i + 1, idxq(i) + 1)
        i -= 1
    for i in range(nlp2, m + 1):
        z.set(i, beta * vt.m(ldvt, i, nlp2))
    for i in range(2, nlp1 + 1):
        coltyp.set(i, 1)
    for i in range(nlp2, n + 1):
        coltyp.set(i, 2)
    for i in range(nlp2, n + 1):
        idxq.set(i, idxq(i) + nlp1)
    for i in range(2, n + 1):
        q = idxq(i)
        dsigma.set(i, d(q))
        u2.setm(ldu2, i, 1, z(q))
        idxc.set(i, coltyp(q))
    dlamrg(nl, nr, dsigma.p(2), 1, 1, idx.p(2))
    for i in range(2, n + 1):
        idxi = 1 + idx(i)
        d.set(i, dsigma(idxi))
        z.set(i, u2.m(ldu2, idxi, 1))
        coltyp.set(i, idxc(idxi))
    eps = EPS
    tol = fmax(abs(alpha), abs(beta))
    tol = 8.0 * eps * fmax(abs(d(n)), tol)
    k = 1
    k2 = n + 1
    jprev = 0
    all_deflated = False
    for j in range(2, n + 1):
        if abs(z(j)) <= tol:
            k2 -= 1
            idxp.set(k2, j)
            coltyp.set(j, 4)
            if j == n:
                all_deflated = True
                break
        else:
            jprev = j
            break
    if not all_deflated:
        j = jprev
        while True:
            j += 1
            if j > n:
                break
            if abs(z(j)) <= tol:
                k2 -= 1
                idxp.set(k2, j)
                coltyp.set(j, 4)
            elif abs(d(j) - d(jprev)) <= tol:
                s = z(jprev)
                c = z(j)
                tau = dlapy2(c, s)
                c = c / tau
                s = -s / tau
                z.set(j, tau)
                z.set(jprev, 0.0)
                idxjp = idxq(idx(jprev) + 1)
                idxj = idxq(idx(j) + 1)
                if idxjp <= nlp1:
                    idxjp -= 1
                if idxj <= nlp1:
                    idxj -= 1
                drot(n, u.pm(ldu, 1, idxjp), 1, u.pm(ldu, 1, idxj), 1, c, s)
                drot(m, vt.pm(ldvt, idxjp, 1), ldvt, vt.pm(ldvt, idxj, 1), ldvt, c, s)
                if coltyp(j) != coltyp(jprev):
                    coltyp.set(j, 3)
                coltyp.set(jprev, 4)
                k2 -= 1
                idxp.set(k2, jprev)
                jprev = j
            else:
                k += 1
                u2.setm(ldu2, k, 1, z(jprev))
                dsigma.set(k, d(jprev))
                idxp.set(k, jprev)
                jprev = j
        k += 1
        u2.setm(ldu2, k, 1, z(jprev))
        dsigma.set(k, d(jprev))
        idxp.set(k, jprev)
    ctot = [0, 0, 0, 0]
    for j in range(2, n + 1):
        ctot[coltyp(j) - 1] += 1
    psm = [2, 2 + ctot[0], 0, 0]
    psm[2] = psm[1] + ctot[1]
    psm[3] = psm[2] + ctot[2]
    for j in range(2, n + 1):
        jp = idxp(j)
        ct = coltyp(jp)
        idxc.set(psm[ct - 1], j)
        psm[ct - 1] += 1
    for j in range(2, n + 1):
        jp = idxp(j)
        dsigma.set(j, d(jp))
        idxj = idxq(idx(idxp(idxc(j))) + 1)
        if idxj <= nlp1:
            idxj -= 1
        dcopy(n, u.pm(ldu, 1, idxj), 1, u2.pm(ldu2, 1, j), 1)
        dcopy(m, vt.pm(ldvt, idxj, 1), ldvt, vt2.pm(ldvt2, j, 1), ldvt2)
    dsigma.set(1, 0.0)
    hlftol = tol / 2.0
    if abs(dsigma(2)) <= hlftol:
        dsigma.set(2, hlftol)
    c = _f(0.0)
    s = _f(0.0)
    if m > n:
        z.set(1, dlapy2(z1, z(m)))
        if z(1) <= tol:
            c = _f(1.0)
            s = _f(0.0)
            z.set(1, tol)
        else:
            c = z1 / z(1)
            s = z(m) / z(1)
    elif abs(z1) <= tol:
        z.set(1, tol)
    else:
        z.set(1, z1)
    dcopy(k - 1, u2.pm(ldu2, 2, 1), 1, z.p(2), 1)
    dlaset(b"A", n, 1, 0.0, 0.0, u2, ldu2)
    u2.setm(ldu2, nlp1, 1, 1.0)
    if m > n:
        for i in range(1, nlp1 + 1):
            vt.setm(ldvt, m, i, -s * vt.m(ldvt, nlp1, i))
            vt2.setm(ldvt2, 1, i, c * vt.m(ldvt, nlp1, i))
        for i in range(nlp2, m + 1):
            vt2.setm(ldvt2, 1, i, s * vt.m(ldvt, m, i))
            vt.setm(ldvt, m, i, c * vt.m(ldvt, m, i))
    else:
        dcopy(m, vt.pm(ldvt, nlp1, 1), ldvt, vt2, ldvt2)
    if m > n:
        dcopy(m, vt.pm(ldvt, m, 1), ldvt, vt2.pm(ldvt2, m, 1), ldvt2)
    if n > k:
        dcopy(n - k, dsigma.p(k + 1), 1, d.p(k + 1), 1)
        dlacpy(b"A", n, n - k, u2.pm(ldu2, 1, k + 1), ldu2, u.pm(ldu, 1, k + 1), ldu)
        dlacpy(
            b"A", n - k, m, vt2.pm(ldvt2, k + 1, 1), ldvt2, vt.pm(ldvt, k + 1, 1), ldvt
        )
    for j in range(1, 5):
        coltyp.set(j, ctot[j - 1])
    return k


def _dlasd3(nl, nr, sqre, k, d: F, q: F, ldq, dsigma: F, u: F, ldu, u2: F, ldu2, vt: F,
            ldvt, vt2: F, ldvt2, idxc: I, ctot: I, z: F) -> int:  # fmt: skip
    """``DLASD3``: the singular values of the secular equation of the
    merge and the updated singular vectors. Returns ``INFO``."""
    n = nl + nr + 1
    m = n + sqre
    nlp1 = nl + 1
    nlp2 = nl + 2
    if k == 1:
        d.set(1, abs(z(1)))
        dcopy(m, vt2, ldvt2, vt, ldvt)
        if z(1) > 0.0:
            dcopy(n, u2, 1, u, 1)
        else:
            for i in range(1, n + 1):
                u.setm(ldu, i, 1, -u2.m(ldu2, i, 1))
        return 0
    dcopy(k, z, 1, q, 1)
    rho = dnrm2(k, z, 1)
    dlascl_g(rho, 1.0, k, 1, z, k)
    rho = rho * rho
    for j in range(1, k + 1):
        info, sig = dlasd4(k, j, dsigma, z, u.pm(ldu, 1, j), rho, vt.pm(ldvt, 1, j))
        d.set(j, sig)
        if info != 0:
            return info
    for i in range(1, k + 1):
        z.set(i, u.m(ldu, i, k) * vt.m(ldvt, i, k))
        for j in range(1, i):
            z.set(i, z(i) * (u.m(ldu, i, j) * vt.m(ldvt, i, j)
                             / (dsigma(i) - dsigma(j)) / (dsigma(i) + dsigma(j))))  # fmt: skip
        for j in range(i, k):
            z.set(i, z(i) * (u.m(ldu, i, j) * vt.m(ldvt, i, j)
                             / (dsigma(i) - dsigma(j + 1))
                             / (dsigma(i) + dsigma(j + 1))))  # fmt: skip
        z.set(i, sign(sqrt(abs(z(i))), q.m(ldq, i, 1)))
    for i in range(1, k + 1):
        vt.setm(ldvt, 1, i, z(1) / u.m(ldu, 1, i) / vt.m(ldvt, 1, i))
        u.setm(ldu, 1, i, -1.0)
        for j in range(2, k + 1):
            vt.setm(ldvt, j, i, z(j) / u.m(ldu, j, i) / vt.m(ldvt, j, i))
            u.setm(ldu, j, i, dsigma(j) * vt.m(ldvt, j, i))
        temp = dnrm2(k, u.pm(ldu, 1, i), 1)
        q.setm(ldq, 1, i, u.m(ldu, 1, i) / temp)
        for j in range(2, k + 1):
            q.setm(ldq, j, i, u.m(ldu, idxc(j), i) / temp)
    if k == 2:
        dgemm(b"N", b"N", n, k, k, 1.0, u2, ldu2, q, ldq, 0.0, u, ldu)
    else:
        ct1 = ctot(1)
        ct2 = ctot(2)
        ct3 = ctot(3)
        if ct1 > 0:
            dgemm(b"N", b"N", nl, k, ct1, 1.0, u2.pm(ldu2, 1, 2), ldu2, q.pm(ldq, 2, 1), ldq,
                  0.0, u, ldu)  # fmt: skip
            if ct3 > 0:
                ktemp = 2 + ct1 + ct2
                dgemm(b"N", b"N", nl, k, ct3, 1.0, u2.pm(ldu2, 1, ktemp), ldu2,
                      q.pm(ldq, ktemp, 1), ldq, 1.0, u, ldu)  # fmt: skip
        elif ct3 > 0:
            ktemp = 2 + ct1 + ct2
            dgemm(b"N", b"N", nl, k, ct3, 1.0, u2.pm(ldu2, 1, ktemp), ldu2,
                  q.pm(ldq, ktemp, 1), ldq, 0.0, u, ldu)  # fmt: skip
        else:
            dlacpy(b"F", nl, k, u2, ldu2, u, ldu)
        dcopy(k, q, ldq, u.pm(ldu, nlp1, 1), ldu)
        ktemp = 2 + ct1
        ctemp = ct2 + ct3
        dgemm(b"N", b"N", nr, k, ctemp, 1.0, u2.pm(ldu2, nlp2, ktemp), ldu2,
              q.pm(ldq, ktemp, 1), ldq, 0.0, u.pm(ldu, nlp2, 1), ldu)  # fmt: skip
    for i in range(1, k + 1):
        temp = dnrm2(k, vt.pm(ldvt, 1, i), 1)
        q.setm(ldq, i, 1, vt.m(ldvt, 1, i) / temp)
        for j in range(2, k + 1):
            q.setm(ldq, i, j, vt.m(ldvt, idxc(j), i) / temp)
    if k == 2:
        dgemm(b"N", b"N", k, m, k, 1.0, q, ldq, vt2, ldvt2, 0.0, vt, ldvt)
        return 0
    ct1 = ctot(1)
    ct2 = ctot(2)
    ct3 = ctot(3)
    ktemp = 1 + ct1
    dgemm(b"N", b"N", k, nlp1, ktemp, 1.0, q, ldq, vt2, ldvt2, 0.0, vt, ldvt)
    ktemp = 2 + ct1 + ct2
    if ktemp <= ldvt2:
        dgemm(b"N", b"N", k, nlp1, ct3, 1.0, q.pm(ldq, 1, ktemp), ldq,
              vt2.pm(ldvt2, ktemp, 1), ldvt2, 1.0, vt, ldvt)  # fmt: skip
    ktemp = ct1 + 1
    nrp1 = nr + sqre
    if ktemp > 1:
        for i in range(1, k + 1):
            q.setm(ldq, i, ktemp, q.m(ldq, i, 1))
        for i in range(nlp2, m + 1):
            vt2.setm(ldvt2, ktemp, i, vt2.m(ldvt2, 1, i))
    ctemp = 1 + ct2 + ct3
    dgemm(b"N", b"N", k, nrp1, ctemp, 1.0, q.pm(ldq, 1, ktemp), ldq,
          vt2.pm(ldvt2, ktemp, nlp2), ldvt2, 0.0, vt.pm(ldvt, 1, nlp2), ldvt)  # fmt: skip
    return 0


def _dlasd1(nl, nr, sqre, d: F, alpha, beta, u: F, ldu, vt: F, ldvt, idxq: I, iwork: I,
            work: F) -> int:  # fmt: skip
    """``DLASD1``: the SVD of ``[D1 alpha 0; 0 beta D2]`` from those of its
    halves. Returns ``INFO``."""
    n = nl + nr + 1
    m = n + sqre
    ldu2 = n
    ldvt2 = m
    iz = 1
    isigma = iz + m
    iu2 = isigma + n
    ivt2 = iu2 + ldu2 * n
    iq = ivt2 + ldvt2 * m
    idx = 1
    idxc = idx + n
    coltyp = idxc + n
    idxp = coltyp + n
    orgnrm = fmax(abs(alpha), abs(beta))
    d.set(nl + 1, 0.0)
    for i in range(1, n + 1):
        orgnrm = max(orgnrm, abs(d(i)))
    dlascl_g(orgnrm, 1.0, n, 1, d, n)
    alpha = alpha / orgnrm
    beta = beta / orgnrm
    k = _dlasd2(nl, nr, sqre, d, work.p(iz), alpha, beta, u, ldu, vt, ldvt, work.p(isigma),
                work.p(iu2), ldu2, work.p(ivt2), ldvt2, iwork.p(idxp), iwork.p(idx),
                iwork.p(idxc), idxq, iwork.p(coltyp))  # fmt: skip
    ldq = k
    info = _dlasd3(nl, nr, sqre, k, d, work.p(iq), ldq, work.p(isigma), u, ldu, work.p(iu2),
                   ldu2, vt, ldvt, work.p(ivt2), ldvt2, iwork.p(idxc), iwork.p(coltyp),
                   work.p(iz))  # fmt: skip
    if info != 0:
        return info
    dlascl_g(1.0, orgnrm, n, 1, d, n)
    dlamrg(k, n - k, d, 1, -1, idxq)
    return 0


def _dlasd0(n, sqre, d: F, e: F, u: F, ldu, vt: F, ldvt, smlsiz, iwork: I,
            work: F) -> int:  # fmt: skip
    """``DLASD0``: the SVD of the ``n``-by-``(n + sqre)`` upper bidiagonal
    by divide and conquer. Returns ``INFO``."""
    if n < 0:
        return -1
    if not 0 <= sqre <= 1:
        return -2
    m = n + sqre
    if ldu < n:
        return -6
    if ldvt < m:
        return -8
    if smlsiz < 3:
        return -9
    if n <= smlsiz:
        return dlasdq(b"U", sqre, n, m, n, 0, d, e, vt, ldvt, u, ldu, u, ldu, work)
    inode = 1
    ndiml = inode + n
    ndimr = ndiml + n
    idxq = ndimr + n
    iwk = idxq + n
    nlvl, nd = dlasdt(n, iwork.p(inode), iwork.p(ndiml), iwork.p(ndimr), smlsiz)
    ndb1 = (nd + 1) // 2
    ncc = 0
    for i in range(ndb1, nd + 1):
        i1 = i - 1
        ic = iwork(inode + i1)
        nl = iwork(ndiml + i1)
        nlp1 = nl + 1
        nr = iwork(ndimr + i1)
        nlf = ic - nl
        nrf = ic + 1
        sqrei = 1
        info = dlasdq(b"U", sqrei, nl, nlp1, nl, ncc, d.p(nlf), e.p(nlf),
                      vt.pm(ldvt, nlf, nlf), ldvt, u.pm(ldu, nlf, nlf), ldu,
                      u.pm(ldu, nlf, nlf), ldu, work)  # fmt: skip
        if info != 0:
            return info
        itemp = idxq + nlf - 2
        for j in range(1, nl + 1):
            iwork.set(itemp + j, j)
        sqrei = sqre if i == nd else 1
        nrp1 = nr + sqrei
        info = dlasdq(b"U", sqrei, nr, nrp1, nr, ncc, d.p(nrf), e.p(nrf),
                      vt.pm(ldvt, nrf, nrf), ldvt, u.pm(ldu, nrf, nrf), ldu,
                      u.pm(ldu, nrf, nrf), ldu, work)  # fmt: skip
        if info != 0:
            return info
        itemp = idxq + ic
        for j in range(1, nr + 1):
            iwork.set(itemp + j - 1, j)
    lvl = nlvl
    while lvl >= 1:
        if lvl == 1:
            lf, ll = 1, 1
        else:
            lf = 1 << (lvl - 1)
            ll = 2 * lf - 1
        for i in range(lf, ll + 1):
            im1 = i - 1
            ic = iwork(inode + im1)
            nl = iwork(ndiml + im1)
            nr = iwork(ndimr + im1)
            nlf = ic - nl
            sqrei = sqre if sqre == 0 and i == ll else 1
            idxqc = idxq + nlf - 1
            alpha = d(ic)
            beta = e(ic)
            info = _dlasd1(nl, nr, sqrei, d.p(nlf), alpha, beta, u.pm(ldu, nlf, nlf), ldu,
                           vt.pm(ldvt, nlf, nlf), ldvt, iwork.p(idxqc), iwork.p(iwk),
                           work)  # fmt: skip
            if info != 0:
                return info
        lvl -= 1
    return 0


def dbdsdc(
    uplo, compq, n, d: F, e: F, u: F, ldu, vt: F, ldvt, work: F, iwork: I
) -> int:
    """``DBDSDC`` for ``COMPQ = 'N'`` or ``'I'``: the SVD of a bidiagonal,
    singular values decreasing. Returns ``INFO``."""
    iuplo = 0
    if lsame(uplo, b"U"):
        iuplo = 1
    if lsame(uplo, b"L"):
        iuplo = 2
    if lsame(compq, b"N"):
        icompq = 0
    elif lsame(compq, b"I"):
        icompq = 2
    else:
        icompq = -1
    if iuplo == 0:
        return -1
    if icompq < 0:
        return -2
    if n < 0:
        return -3
    if ldu < 1 or (icompq == 2 and ldu < n):
        return -7
    if ldvt < 1 or (icompq == 2 and ldvt < n):
        return -9
    if n == 0:
        return 0
    smlsiz = _LASD_SMLSIZ
    if n == 1:
        if icompq == 2:
            u.setm(ldu, 1, 1, sign(1.0, d(1)))
            vt.setm(ldvt, 1, 1, 1.0)
        d.set(1, abs(d(1)))
        return 0
    nm1 = n - 1
    wstart = 1
    if iuplo == 2:
        if icompq == 2:
            wstart = 2 * n - 1
        for i in range(1, n):
            cs, sn, r = dlartg(d(i), e(i))
            d.set(i, r)
            e.set(i, sn * d(i + 1))
            d.set(i + 1, cs * d(i + 1))
            if icompq == 2:
                work.set(i, cs)
                work.set(nm1 + i, -sn)
    if icompq == 0:
        info = dlasdq(b"U", 0, n, 0, 0, 0, d, e, vt, ldvt, u, ldu, u, ldu, work)
    elif n <= smlsiz:
        dlaset(b"A", n, n, 0.0, 1.0, u, ldu)
        dlaset(b"A", n, n, 0.0, 1.0, vt, ldvt)
        info = dlasdq(
            b"U", 0, n, n, n, 0, d, e, vt, ldvt, u, ldu, u, ldu, work.p(wstart)
        )
    else:
        dlaset(b"A", n, n, 0.0, 1.0, u, ldu)
        dlaset(b"A", n, n, 0.0, 1.0, vt, ldvt)
        orgnrm = dlanst_m(n, d, e)
        if orgnrm == 0.0:
            return 0
        dlascl_g(orgnrm, 1.0, n, 1, d, n)
        dlascl_g(orgnrm, 1.0, nm1, 1, e, nm1)
        eps = 0.9 * EPS
        for i in range(1, n + 1):
            if abs(d(i)) < eps:
                d.set(i, sign(eps, d(i)))
        start = 1
        sqre = 0
        for i in range(1, nm1 + 1):
            if abs(e(i)) < eps or i == nm1:
                if i < nm1:
                    nsize = i - start + 1
                elif abs(e(i)) >= eps:
                    nsize = n - start + 1
                else:
                    nsize = i - start + 1
                    u.setm(ldu, n, n, sign(1.0, d(n)))
                    vt.setm(ldvt, n, n, 1.0)
                    d.set(n, abs(d(n)))
                inf = _dlasd0(nsize, sqre, d.p(start), e.p(start), u.pm(ldu, start, start),
                              ldu, vt.pm(ldvt, start, start), ldvt, smlsiz, iwork,
                              work.p(wstart))  # fmt: skip
                if inf != 0:
                    return inf
                start = i + 1
        dlascl_g(1.0, orgnrm, n, 1, d, n)
        info = 0
    for ii in range(2, n + 1):
        i = ii - 1
        kk = i
        p = d(i)
        for j in range(ii, n + 1):
            if d(j) > p:
                kk = j
                p = d(j)
        if kk != i:
            d.set(kk, d(i))
            d.set(i, p)
            if icompq == 2:
                dswap(n, u.pm(ldu, 1, i), 1, u.pm(ldu, 1, kk), 1)
                dswap(n, vt.pm(ldvt, i, 1), ldvt, vt.pm(ldvt, kk, 1), ldvt)
    if iuplo == 2 and icompq == 2:
        dlasr(b"L", b"V", b"B", n, n, work, work.p(n), u, ldu)
    return info


# ---------------------------------------------------------------------------
# The entry points, as rust/src/lapack_py.rs lays their arguments out.


def _square(at, r_layout: bool) -> tuple[np.ndarray, int]:
    at = np.asarray(at, dtype=float)
    n = at.shape[0]
    if at.ndim != 2 or at.shape[1] != n:
        raise ValueError("the matrix must be square")
    a = r_vec(n * n) if r_layout else aligned(n * n)
    a[:] = at.reshape(-1)
    return a, n


def _rows(a: np.ndarray, n: int) -> np.ndarray:
    return np.ascontiguousarray(a[: n * n].reshape(n, n))


def r_dpstrf(at, tol: float, r_layout: bool):
    """The twin of ``hea._rs.r_dpstrf``: ``DPSTRF('U')`` with ``tol`` on a
    copy of the matrix whose columns ``at`` holds as rows, at R's vector
    layout (``r_layout``) or on a 16-byte boundary. Returns ``(ut, piv,
    rank, info)``."""
    a, n = _square(at, r_layout)
    piv = ivec(n)
    work = np.zeros(2 * max(n, 1))
    with np.errstate(all="ignore"):
        rank, info = dpstrf_u(n, F(a), max(n, 1), I(piv), _f(tol), F(work))
    return _rows(a, n), piv[:n].copy(), int(rank), int(info)


def r_dpotri(at):
    """The twin of ``hea._rs.r_dpotri``: ``DPOTRI('U')`` on a copy of the
    triangle whose columns ``at`` holds as rows, at R's vector layout, the
    result mirrored to the lower triangle. Returns ``(inverse, info)``."""
    a, n = _square(at, True)
    with np.errstate(all="ignore"):
        info = dpotri_u(n, F(a), max(n, 1))
    for j in range(n):
        for i in range(j + 1, n):
            a[i + j * n] = a[j + i * n]
    return _rows(a, n), int(info)


def _col_major(rows: np.ndarray, nrow: int, ld: int) -> np.ndarray:
    """The columns of ``rows`` (one matrix column per row) laid out
    column-major at leading dimension ``ld``, in a fresh allocation as the
    kernel's ``vec!``."""
    ncol = rows.shape[0]
    x = np.zeros(ld * max(ncol, 1))
    for j in range(ncol):
        x[j * ld : j * ld + nrow] = rows[j, :nrow]
    return x


def _geqp3_entry(at, jpvt_in):
    at = np.asarray(at, dtype=float)
    n, m = at.shape
    ld = max(m, 1)
    x = _col_major(at, m, ld)
    k = min(m, n)
    tau = np.zeros(max(k, 1))
    jpvt = ivec(n)
    if jpvt_in is not None:
        jpvt[:n] = jpvt_in
    lwork = dgeqp3_lwork(m, n)
    work = np.zeros(max(lwork, 1))
    with np.errstate(all="ignore"):
        (dgeqp3 if jpvt_in is not None else dgeqp3_free)(
            m, n, F(x), ld, I(jpvt), F(tau), F(work), lwork
        )
    return x[: ld * n].reshape(n, ld).copy(), tau[:k].copy(), jpvt[:n].copy()


def r_dgeqp3(at):
    """The twin of ``hea._rs.r_dgeqp3``: ``DGEQP3`` with every column free
    on the matrix whose columns ``at`` holds as rows, with the workspace
    its query returns. Returns ``(qrt, tau, jpvt)``."""
    return _geqp3_entry(at, None)


def r_dgeqp3_jpvt(at, jpvt_in):
    """The twin of ``hea._rs.r_dgeqp3_jpvt``: ``DGEQP3`` as defined, the
    columns whose ``jpvt_in`` entry is non-zero fixed. Returns ``(qrt, tau,
    jpvt)``."""
    jpvt_in = np.asarray(jpvt_in, dtype=np.int32)
    if jpvt_in.size != np.asarray(at).shape[0]:
        raise ValueError("r_dgeqp3_jpvt: jpvt needs one entry per column")
    return _geqp3_entry(at, jpvt_in)


def r_dormqr_l(qrt, tau, ct, trans: bool):
    """The twin of ``hea._rs.r_dormqr_l``: ``DORMQR('L', 'T' or 'N')`` with
    the workspace its query returns, ``C := Q' C`` or ``Q C`` for the ``Q``
    whose reflectors are the columns of ``qrt``'s rows; ``ct`` holds ``C``'s
    columns as rows, as does the result."""
    qrt = np.asarray(qrt, dtype=float)
    ct = np.asarray(ct, dtype=float)
    tau = np.array(tau, dtype=float).reshape(-1)
    m = qrt.shape[1]
    k = tau.size
    nrhs = ct.shape[0]
    if ct.shape[1] != m:
        raise ValueError(f"right-hand side should have {m} not {ct.shape[1]} rows")
    if k > qrt.shape[0] or k > m:
        raise ValueError("r_dormqr_l: more reflectors than columns or rows")
    ld = max(m, 1)
    a = _col_major(qrt, m, ld)
    c = _col_major(ct, m, ld)
    lwork = dormqr_l_lwork(nrhs)
    work = np.zeros(lwork)
    with np.errstate(all="ignore"):
        dormqr_l(b"T" if trans else b"N", m, nrhs, k, F(a), ld, F(tau), F(c), ld,
                 F(work), lwork)  # fmt: skip
    return c[: ld * nrhs].reshape(nrhs, ld).copy()


def r_dstedc(d, e):
    """The twin of ``hea._rs.r_dstedc``: ``DSTEDC('I')`` on the tridiagonal
    with diagonal ``d`` and off-diagonal ``e``. Returns ``(w, zt, info)``:
    the eigenvalues ascending and the eigenvectors as the rows of ``zt``."""
    dv = np.array(d, dtype=float).reshape(-1)
    n = dv.size
    e_in = np.asarray(e, dtype=float).reshape(-1)
    if n > 0 and e_in.size + 1 < n:
        raise ValueError("r_dstedc: e must hold n - 1 off-diagonal entries")
    ev = np.zeros(max(n, 1))
    ev[: max(n - 1, 0)] = e_in[: max(n - 1, 0)]
    ldz = max(n, 1)
    z = np.zeros(ldz * max(n, 1))
    lwork, liwork = dstedc_lwork(n)
    work = np.zeros(max(lwork, 1))
    iwork = np.zeros(max(liwork, 1), dtype=np.int32)
    with np.errstate(all="ignore"):
        info = dstedc(b"I", n, F(dv), F(ev), F(z), ldz, F(work), I(iwork))
    return dv, z[: n * n].reshape(n, n).copy(), int(info)


def r_dsyevr(a, only_values: bool):
    """The twin of ``hea._rs.r_dsyevr``: ``DSYEVR('V' or 'N', 'A', 'L')``
    with ``abstol = 0`` and the workspace its query returns, base R's
    ``La_rs``. Returns ``(w, zt, info)``: the eigenvalues ascending and,
    unless ``only_values``, the eigenvectors as the rows of ``zt``."""
    a = np.asarray(a, dtype=float)
    n = a.shape[0]
    if a.ndim != 2 or a.shape[1] != n:
        raise ValueError("r_dsyevr: the matrix must be square")
    ld = max(n, 1)
    x = np.zeros(ld * max(n, 1))
    for j in range(n):
        x[j * ld : j * ld + n] = a[:, j]
    lwork, liwork = dsyevr_lwork(n)
    w = np.zeros(max(n, 1))
    z = np.zeros(ld * max(n, 1))
    isuppz = np.zeros(2 * max(n, 1), dtype=np.int32)
    work = np.zeros(lwork)
    iwork = np.zeros(liwork, dtype=np.int32)
    with np.errstate(all="ignore"):
        _m, info = dsyevr_all_lower(not only_values, n, F(x), ld, F(w), F(z), ld,
                                    I(isuppz), F(work), lwork, I(iwork))  # fmt: skip
    zt = np.zeros((0, n)) if only_values else z[: n * n].reshape(n, n).copy()
    return w[:n].copy(), zt, int(info)


def _as_rows(buf: np.ndarray, ld: int, ncol: int, nrow: int) -> np.ndarray:
    """The first ``nrow`` entries of each of the ``ncol`` columns stored at
    leading dimension ``ld``, as the rows of an array."""
    out = np.empty((ncol, nrow))
    for j in range(ncol):
        out[j] = buf[j * ld : j * ld + nrow]
    return out


def r_dgesdd(at, jobz: str, calloc_work: bool):
    """``DGESDD`` with the workspace of its ``lwork = -1`` query, as base
    R's ``La_svd`` (every buffer an R vector) or mgcv's ``mgcv_svd_full``
    (``jobz = 'O'``, the workspace from ``calloc``) calls it. ``at`` holds
    the columns of the ``m``-by-``n`` ``x`` as its rows. Returns ``(s, ut,
    vtt, xt, info)``: the singular values, ``U`` and ``V'`` with their
    columns as rows, and ``x`` as ``DGESDD`` leaves it, columns as rows."""
    at = np.asarray(at, dtype=float)
    if jobz not in ("N", "S", "O", "A"):
        raise ValueError("jobz must be one of 'N', 'S', 'O', 'A'")
    n, m = at.shape
    mn = min(m, n)
    jb = jobz.encode()
    if jb == b"S":
        ldu, ucol, ldvt, vtcol = m, mn, mn, n
    elif jb == b"A":
        ldu, ucol, ldvt, vtcol = m, m, n, n
    elif jb == b"O":
        ldu, ucol, ldvt, vtcol = (m, 0, n, n) if m >= n else (m, m, 1, 0)
    else:
        ldu, ucol, ldvt, vtcol = 1, 0, 1, 0
    lda = max(m, 1)
    x = r_vec(lda * n)
    for j in range(n):
        x[j * lda : j * lda + m] = at[j]
    s = r_vec(mn)
    u = r_vec(max(max(ldu, 1) * ucol, 1))
    vt = r_vec(max(max(ldvt, 1) * vtcol, 1))
    lwork = max(dgesdd_lwork(jb, m, n), 1)
    work = aligned(lwork) if calloc_work else r_vec(lwork)
    iwork = np.zeros(8 * max(mn, 1), dtype=np.int32)
    with np.errstate(all="ignore"):
        info = dgesdd(jb, m, n, F(x), lda, F(s), F(u), max(ldu, 1), F(vt), max(ldvt, 1),
                      F(work), lwork, I(iwork))  # fmt: skip
    return (
        s.copy(),
        _as_rows(u, max(ldu, 1), ucol, m),
        _as_rows(vt, max(ldvt, 1), vtcol, ldvt),
        _as_rows(x, lda, n, m),
        int(info),
    )


# ---------------------------------------------------------------------------
# gecon.rs: DGECON with DLACN2, DLATRS and DRSCL.


def _dlange_m_col(m, a: F):
    """``DLANGE('M', M, 1, A, LDA, WORK)`` on one column."""
    value = _f(0.0)
    if m == 0:
        return value
    for i in range(1, m + 1):
        temp = abs(a(i))
        if value < temp or math.isnan(temp):
            value = temp
    return value


def drscl(n, sa, sx: F, incx) -> None:
    """``DRSCL``: ``x`` times ``1 / sa`` in steps that neither overflow nor
    underflow."""
    if n <= 0:
        return
    smlnum = SAFMIN
    bignum = _f(1.0) / smlnum
    cden = _f(sa)
    cnum = _f(1.0)
    while True:
        cden1 = cden * smlnum
        cnum1 = cnum / bignum
        if abs(cden1) > abs(cnum) and cnum != 0.0:
            mul = smlnum
            done = False
            cden = cden1
        elif abs(cnum1) > abs(cden):
            mul = bignum
            done = False
            cnum = cnum1
        else:
            mul = cnum / cden
            done = True
        dscal(n, mul, sx, incx)
        if done:
            return


def _nint_unit(x) -> int:
    return 1 if x > 0 else -1


def dlacn2(n, v: F, x: F, isgn: I, est: list, kase: list, isave: list) -> None:
    """``DLACN2``: one step of the 1-norm estimate (``est[0]``, ``kase[0]``
    and ``isave`` carry the Fortran's by-reference state)."""
    itmax = 5
    if kase[0] == 0:
        for i in range(1, n + 1):
            x.set(i, _f(1.0) / n)
        kase[0] = 1
        isave[0] = 1
        return
    label = {2: 40, 3: 70, 4: 110, 5: 140}.get(isave[0], 20)
    while True:
        if label == 20:
            if n == 1:
                v.set(1, x(1))
                est[0] = abs(v(1))
                label = 150
                continue
            est[0] = dasum(n, x, 1)
            for i in range(1, n + 1):
                x.set(i, 1.0 if x(i) >= 0.0 else -1.0)
                isgn.set(i, _nint_unit(x(i)))
            kase[0] = 2
            isave[0] = 2
            return
        if label == 40:
            isave[1] = idamax(n, x, 1)
            isave[2] = 2
            label = 50
            continue
        if label == 50:
            for i in range(1, n + 1):
                x.set(i, 0.0)
            x.set(isave[1], 1.0)
            kase[0] = 1
            isave[0] = 3
            return
        if label == 70:
            dcopy(n, x, 1, v, 1)
            estold = est[0]
            est[0] = dasum(n, v, 1)
            label = 120
            for i in range(1, n + 1):
                xs = 1.0 if x(i) >= 0.0 else -1.0
                if _nint_unit(xs) != isgn(i):
                    label = 90
                    break
            if label == 90:
                if est[0] <= estold:
                    label = 120
                    continue
                for i in range(1, n + 1):
                    x.set(i, 1.0 if x(i) >= 0.0 else -1.0)
                    isgn.set(i, _nint_unit(x(i)))
                kase[0] = 2
                isave[0] = 4
                return
            continue
        if label == 110:
            jlast = isave[1]
            isave[1] = idamax(n, x, 1)
            if x(jlast) != abs(x(isave[1])) and isave[2] < itmax:
                isave[2] += 1
                label = 50
                continue
            label = 120
            continue
        if label == 120:
            altsgn = _f(1.0)
            for i in range(1, n + 1):
                x.set(i, altsgn * (1.0 + _f(i - 1) / _f(n - 1)))
                altsgn = -altsgn
            kase[0] = 1
            isave[0] = 5
            return
        if label == 140:
            temp = 2.0 * (dasum(n, x, 1) / _f(3 * n))
            if temp > est[0]:
                dcopy(n, x, 1, v, 1)
                est[0] = temp
            label = 150
            continue
        kase[0] = 0
        return


def _trips(f, last, s) -> int:
    return max((last - f + s) // s if s > 0 else -((last - f + s) // -s), 0)


def dlatrs(uplo, trans, diag, normin, n, a: F, lda, x: F, scale: list, cnorm: F) -> int:
    """``DLATRS``: ``x := inv(op(A)) * s * x`` with ``s`` (``scale[0]``)
    chosen against overflow; ``cnorm`` the off-diagonal column norms,
    computed when ``normin`` is 'N'. Returns ``INFO``."""
    upper = lsame(uplo, b"U")
    notran = lsame(trans, b"N")
    nounit = lsame(diag, b"N")
    if not upper and not lsame(uplo, b"L"):
        return -1
    if not notran and not lsame(trans, b"T") and not lsame(trans, b"C"):
        return -2
    if not nounit and not lsame(diag, b"U"):
        return -3
    if not lsame(normin, b"Y") and not lsame(normin, b"N"):
        return -4
    if n < 0:
        return -5
    if lda < max(1, n):
        return -7
    scale[0] = _f(1.0)
    if n == 0:
        return 0
    smlnum = SAFMIN / PREC
    bignum = _f(1.0) / smlnum
    if lsame(normin, b"N"):
        if upper:
            for j in range(1, n + 1):
                cnorm.set(j, dasum(j - 1, a.pm(lda, 1, j), 1))
        else:
            for j in range(1, n):
                cnorm.set(j, dasum(n - j, a.pm(lda, j + 1, j), 1))
            cnorm.set(n, 0.0)
    imax = idamax(n, cnorm, 1)
    tmax = cnorm(imax)
    if tmax <= bignum:
        tscal = _f(1.0)
    elif tmax <= HUGEVAL:
        tscal = _f(1.0) / (smlnum * tmax)
        dscal(n, tscal, cnorm, 1)
    else:
        tmax = _f(0.0)
        if upper:
            for j in range(2, n + 1):
                tmax = fmax(_dlange_m_col(j - 1, a.pm(lda, 1, j)), tmax)
        else:
            for j in range(1, n):
                tmax = fmax(_dlange_m_col(n - j, a.pm(lda, j + 1, j)), tmax)
        if tmax <= HUGEVAL:
            tscal = _f(1.0) / (smlnum * tmax)
            for j in range(1, n + 1):
                if cnorm(j) <= HUGEVAL:
                    cnorm.set(j, cnorm(j) * tscal)
                else:
                    cnorm.set(j, 0.0)
                    rng = range(1, j) if upper else range(j + 1, n + 1)
                    for i in rng:
                        cnorm.set(j, fma(tscal, abs(a.m(lda, i, j)), cnorm(j)))
        else:
            dtrsv(uplo, trans, diag, n, a, lda, x, 1)
            return 0

    j = idamax(n, x, 1)
    xmax = abs(x(j))
    xbnd = xmax
    if notran:
        jfirst, jlast, jinc = (n, 1, -1) if upper else (1, n, 1)
    else:
        jfirst, jlast, jinc = (1, n, 1) if upper else (n, 1, -1)
    nt = _trips(jfirst, jlast, jinc)
    js = [jfirst + k * jinc for k in range(nt)]
    if tscal != 1.0:
        grow = _f(0.0)
    elif notran:
        if nounit:
            grow = _f(1.0) / fmax(xbnd, smlnum)
            xbnd = grow
            for j in js:
                if grow <= smlnum:
                    break
                tjj = abs(a.m(lda, j, j))
                xbnd = fmin(xbnd, fmin(_f(1.0), tjj) * grow)
                if tjj + cnorm(j) >= smlnum:
                    grow = grow * (tjj / (tjj + cnorm(j)))
                else:
                    grow = _f(0.0)
            else:
                grow = xbnd
        else:
            grow = fmin(_f(1.0), _f(1.0) / fmax(xbnd, smlnum))
            for j in js:
                if grow <= smlnum:
                    break
                grow = grow * (_f(1.0) / (1.0 + cnorm(j)))
    else:
        if nounit:
            grow = _f(1.0) / fmax(xbnd, smlnum)
            xbnd = grow
            for j in js:
                if grow <= smlnum:
                    break
                xj = 1.0 + cnorm(j)
                grow = fmin(grow, xbnd / xj)
                tjj = abs(a.m(lda, j, j))
                if xj > tjj:
                    xbnd = xbnd * (tjj / xj)
            else:
                grow = fmin(grow, xbnd)
        else:
            grow = fmin(_f(1.0), _f(1.0) / fmax(xbnd, smlnum))
            for j in js:
                if grow <= smlnum:
                    break
                xj = 1.0 + cnorm(j)
                grow = grow / xj

    if (grow * tscal) > smlnum:
        dtrsv(uplo, trans, diag, n, a, lda, x, 1)
    else:
        if xmax > bignum:
            scale[0] = bignum / xmax
            dscal(n, scale[0], x, 1)
            xmax = bignum
        tjjs = _f(0.0)
        if notran:
            for j in js:
                xj = abs(x(j))
                skip = False
                if nounit:
                    tjjs = a.m(lda, j, j) * tscal
                else:
                    tjjs = tscal
                    skip = tscal == 1.0
                if not skip:
                    tjj = abs(tjjs)
                    if tjj > smlnum:
                        if tjj < 1.0 and xj > tjj * bignum:
                            rec = _f(1.0) / xj
                            dscal(n, rec, x, 1)
                            scale[0] = scale[0] * rec
                            xmax = xmax * rec
                        x.set(j, x(j) / tjjs)
                        xj = abs(x(j))
                    elif tjj > 0.0:
                        if xj > tjj * bignum:
                            rec = (tjj * bignum) / xj
                            if cnorm(j) > 1.0:
                                rec = rec / cnorm(j)
                            dscal(n, rec, x, 1)
                            scale[0] = scale[0] * rec
                            xmax = xmax * rec
                        x.set(j, x(j) / tjjs)
                        xj = abs(x(j))
                    else:
                        for i in range(1, n + 1):
                            x.set(i, 0.0)
                        x.set(j, 1.0)
                        xj = _f(1.0)
                        scale[0] = _f(0.0)
                        xmax = _f(0.0)
                if xj > 1.0:
                    rec = _f(1.0) / xj
                    if cnorm(j) > (bignum - xmax) * rec:
                        rec = rec * 0.5
                        dscal(n, rec, x, 1)
                        scale[0] = scale[0] * rec
                elif xj * cnorm(j) > (bignum - xmax):
                    dscal(n, 0.5, x, 1)
                    scale[0] = scale[0] * 0.5
                if upper:
                    if j > 1:
                        daxpy(j - 1, -x(j) * tscal, a.pm(lda, 1, j), 1, x, 1)
                        i = idamax(j - 1, x, 1)
                        xmax = abs(x(i))
                elif j < n:
                    daxpy(n - j, -x(j) * tscal, a.pm(lda, j + 1, j), 1, x.p(j + 1), 1)
                    i = j + idamax(n - j, x.p(j + 1), 1)
                    xmax = abs(x(i))
        else:
            for j in js:
                xj = abs(x(j))
                uscal = tscal
                rec = _f(1.0) / fmax(xmax, _f(1.0))
                if cnorm(j) > (bignum - xj) * rec:
                    rec = rec * 0.5
                    tjjs = a.m(lda, j, j) * tscal if nounit else tscal
                    tjj = abs(tjjs)
                    if tjj > 1.0:
                        rec = fmin(_f(1.0), rec * tjj)
                        uscal = uscal / tjjs
                    if rec < 1.0:
                        dscal(n, rec, x, 1)
                        scale[0] = scale[0] * rec
                        xmax = xmax * rec
                sumj = _f(0.0)
                if uscal == 1.0:
                    if upper:
                        sumj = ddot(j - 1, a.pm(lda, 1, j), 1, x, 1)
                    elif j < n:
                        sumj = ddot(n - j, a.pm(lda, j + 1, j), 1, x.p(j + 1), 1)
                elif upper:
                    for i in range(1, j):
                        sumj = fma(a.m(lda, i, j) * uscal, x(i), sumj)
                elif j < n:
                    for i in range(j + 1, n + 1):
                        sumj = fma(a.m(lda, i, j) * uscal, x(i), sumj)
                if uscal == tscal:
                    x.set(j, x(j) - sumj)
                    xj = abs(x(j))
                    skip = False
                    if nounit:
                        tjjs = a.m(lda, j, j) * tscal
                    else:
                        tjjs = tscal
                        skip = tscal == 1.0
                    if not skip:
                        tjj = abs(tjjs)
                        if tjj > smlnum:
                            if tjj < 1.0 and xj > tjj * bignum:
                                rec = _f(1.0) / xj
                                dscal(n, rec, x, 1)
                                scale[0] = scale[0] * rec
                                xmax = xmax * rec
                            x.set(j, x(j) / tjjs)
                        elif tjj > 0.0:
                            if xj > tjj * bignum:
                                rec = (tjj * bignum) / xj
                                dscal(n, rec, x, 1)
                                scale[0] = scale[0] * rec
                                xmax = xmax * rec
                            x.set(j, x(j) / tjjs)
                        else:
                            for i in range(1, n + 1):
                                x.set(i, 0.0)
                            x.set(j, 1.0)
                            scale[0] = _f(0.0)
                            xmax = _f(0.0)
                else:
                    x.set(j, x(j) / tjjs - sumj)
                xmax = fmax(xmax, abs(x(j)))
        scale[0] = scale[0] / tscal
    if tscal != 1.0:
        dscal(n, _f(1.0) / tscal, cnorm, 1)
    return 0


def dgecon(norm, n, a: F, lda, anorm, rcond: list, work: F, iwork: I) -> int:
    """``DGECON``: the reciprocal condition number of ``A`` in the 1-norm
    or the infinity norm, from its LU factors and ``anorm``
    (``rcond[0]``). Returns ``INFO``."""
    onenrm = norm == b"1" or lsame(norm, b"O")
    anorm = _f(anorm)
    if not onenrm and not lsame(norm, b"I"):
        return -1
    if n < 0:
        return -2
    if lda < max(1, n):
        return -4
    if anorm < 0.0:
        return -5
    rcond[0] = _f(0.0)
    if n == 0:
        rcond[0] = _f(1.0)
        return 0
    if anorm == 0.0:
        return 0
    if math.isnan(anorm):
        rcond[0] = anorm
        return -5
    if anorm > HUGEVAL:
        return -5
    smlnum = SAFMIN
    info = 0
    ainvnm = [_f(0.0)]
    normin = b"N"
    kase1 = 1 if onenrm else 2
    kase = [0]
    isave = [0, 0, 0]
    sl = [_f(0.0)]
    su = [_f(0.0)]
    while True:
        dlacn2(n, work.p(n + 1), work, iwork, ainvnm, kase, isave)
        if kase[0] == 0:
            break
        if kase[0] == kase1:
            dlatrs(b"L", b"N", b"U", normin, n, a, lda, work, sl, work.p(2 * n + 1))
            info = dlatrs(
                b"U", b"N", b"N", normin, n, a, lda, work, su, work.p(3 * n + 1)
            )
        else:
            dlatrs(b"U", b"T", b"N", normin, n, a, lda, work, su, work.p(3 * n + 1))
            info = dlatrs(
                b"L", b"T", b"U", normin, n, a, lda, work, sl, work.p(2 * n + 1)
            )
        scale = sl[0] * su[0]
        normin = b"Y"
        if scale != 1.0:
            ix = idamax(n, work, 1)
            if scale < abs(work(ix)) * smlnum or scale == 0.0:
                return info
            drscl(n, scale, work, 1)
    if ainvnm[0] != 0.0:
        rcond[0] = (_f(1.0) / ainvnm[0]) / anorm
    else:
        return 1
    if math.isnan(rcond[0]) or rcond[0] > HUGEVAL:
        info = 1
    return info


def r_dgecon(lut, anorm, norm="1", duplicate=False):
    """``dgecon(norm)`` as ``La_solve`` calls it (the 1-norm, the factor
    where ``R_alloc`` puts it) or, with ``duplicate``, as ``La_dgecon``
    does (the factor in ``duplicate(A)``) (``rust/src/lapack_py.rs``
    ``r_dgecon``): the factor's columns are the rows of ``lut``; the ``4 n``
    workspace sits where ``R_alloc`` puts it. Returns ``(rcond, info)``."""
    lut = np.asarray(lut, dtype=float)
    n = lut.shape[0]
    a = r_vec(n * n if duplicate else n * n + 1)
    for j in range(n):
        a[j * n : j * n + n] = lut[j]
    work = r_vec(4 * n + 1)
    iwork = np.zeros(max(n, 1), dtype=np.int32)
    rcond = [_f(0.0)]
    with np.errstate(all="ignore"):
        info = dgecon(
            norm.encode(), n, F(a), max(n, 1), anorm, rcond, F(work), I(iwork)
        )
    return float(rcond[0]), int(info)


# ---------------------------------------------------------------------------
# hseqr.rs and geev.rs: DGEEV('N', 'N'), i.e. DGEBAL, DGEHRD and DHSEQR('E',
# 'N') (DLAHQR; DLAQR0 to DLAQR5 with DTREXC, DLAEXC and DLASY2).

_HQR_NMIN = 75
_HQR_NIBBLE = 14
_HQR_KNWSWP = 500
_HQR_KACMIN = 14
_HQR_K22MIN = 14
_HQR_NTINY = 15
_HQR_KEXNW = 5
_HQR_KEXSH = 6
_HQR_NL = 49
_GEHRD_NB = 32
_GEHRD_NBMIN = 2
_GEHRD_NX = 128
# DLANV2's SAFMN2: 2 to the power INT(LOG(SAFMIN / EPS) / LOG(2) / 2).
_SAFMN2 = _f(2.0) ** int(math.log(SAFMIN / PREC) / math.log(2.0) / 2.0)


def _idiv(a: int, b: int) -> int:
    """Fortran's integer division: the quotient truncated toward zero."""
    q = abs(a) // abs(b)
    return q if (a < 0) == (b < 0) else -q


def _iparmq_ns(nh: int) -> int:
    """``IPARMQ``'s ``NS`` for an active block of ``nh`` rows, the
    logarithm in ``REAL`` arithmetic."""
    ns = 2
    if nh >= 30:
        ns = 4
    if nh >= 60:
        ns = 10
    if nh >= 150:
        lg = np.float32(np.log(np.float32(nh))) / np.float32(np.log(np.float32(2.0)))
        ns = max(10, nh // math.floor(float(lg) + 0.5))
    if nh >= 590:
        ns = 64
    if nh >= 3000:
        ns = 128
    if nh >= 6000:
        ns = 256
    return max(2, ns - ns % 2)


def _iparmq_nw(nh: int) -> int:
    ns = _iparmq_ns(nh)
    return ns if nh <= _HQR_KNWSWP else 3 * ns // 2


def _iparmq_kacc22(nh: int) -> int:
    ns = _iparmq_ns(nh)
    k = 0
    if ns >= _HQR_KACMIN:
        k = 1
    if ns >= _HQR_K22MIN:
        k = 2
    return k


def dlanv2(a, b, c, d):
    """``DLANV2``: the Schur factorization of the real 2-by-2 nonsymmetric
    matrix ``[a b; c d]`` in standardized form. Returns ``(a, b, c, d,
    rt1r, rt1i, rt2r, rt2i, cs, sn)``."""
    multpl = 4.0
    eps = PREC
    safmn2 = _SAFMN2
    safmx2 = 1.0 / safmn2
    a, b, c, d = _f(a), _f(b), _f(c), _f(d)
    if c == 0.0:
        cs = _f(1.0)
        sn = _f(0.0)
    elif b == 0.0:
        # Swap rows and columns
        cs = _f(0.0)
        sn = _f(1.0)
        a, d = d, a
        b = -c
        c = _f(0.0)
    elif (a - d) == 0.0 and sign(1.0, b) != sign(1.0, c):
        cs = _f(1.0)
        sn = _f(0.0)
    else:
        temp = a - d
        p = 0.5 * temp
        bcmax = fmax(abs(b), abs(c))
        bcmis = fmin(abs(b), abs(c)) * sign(1.0, b) * sign(1.0, c)
        scale = fmax(abs(p), bcmax)
        z = fma(p / scale, p, (bcmax / scale) * bcmis)
        if z >= multpl * eps:
            # Real eigenvalues. Compute A and D.
            z = p + sign(sqrt(scale) * sqrt(z), p)
            a = d + z
            d = fma(-(bcmax / z), bcmis, d)
            tau = dlapy2(c, z)
            cs = z / tau
            sn = c / tau
            b = b - c
            c = _f(0.0)
        else:
            # Complex eigenvalues, or real (almost) equal eigenvalues.
            count = 0
            sigma = b + c
            while True:
                count += 1
                scale = fmax(abs(temp), abs(sigma))
                if scale >= safmx2:
                    sigma = sigma * safmn2
                    temp = temp * safmn2
                    if count <= 20:
                        continue
                if scale <= safmn2:
                    sigma = sigma * safmx2
                    temp = temp * safmx2
                    if count <= 20:
                        continue
                break
            p = 0.5 * temp
            tau = dlapy2(sigma, temp)
            cs = sqrt(0.5 * (1.0 + abs(sigma) / tau))
            sn = -(p / (tau * cs)) * sign(1.0, sigma)
            aa = fma(cs, a, sn * b)
            bb = fma(cs, b, -(sn * a))
            cc = fma(cs, c, sn * d)
            dd = fma(cs, d, -(sn * c))
            a = fma(cs, aa, sn * cc)
            b = (bb * cs) + (dd * sn)
            c = -(aa * sn) + (cc * cs)
            d = fma(cs, dd, -(sn * bb))
            temp = 0.5 * (a + d)
            a = temp
            d = temp
            if c != 0.0:
                if b != 0.0:
                    if sign(1.0, b) == sign(1.0, c):
                        # Real eigenvalues: reduce to upper triangular form
                        sab = sqrt(abs(b))
                        sac = sqrt(abs(c))
                        p = sign(sab * sac, c)
                        tau = 1.0 / sqrt(abs(b + c))
                        a = temp + p
                        d = temp - p
                        b = b - c
                        c = _f(0.0)
                        cs1 = sab * tau
                        sn1 = sac * tau
                        temp = fma(cs, cs1, -(sn * sn1))
                        sn = fma(cs, sn1, sn * cs1)
                        cs = temp
                else:
                    b = -c
                    c = _f(0.0)
                    temp = cs
                    cs = -sn
                    sn = temp
    rt1r = a
    rt2r = d
    if c == 0.0:
        rt1i = _f(0.0)
        rt2i = _f(0.0)
    else:
        rt1i = sqrt(abs(b)) * sqrt(abs(c))
        rt2i = -rt1i
    return a, b, c, d, rt1r, rt1i, rt2r, rt2i, cs, sn


def _dlanv2_block(t: F, ldt, j):
    """``DLANV2`` on the diagonal block ``T(j:j+1, j:j+1)``, overwritten.
    Returns ``(rt1r, rt1i, rt2r, rt2i, cs, sn)``."""
    a, b, c, d, rt1r, rt1i, rt2r, rt2i, cs, sn = dlanv2(
        t.m(ldt, j, j), t.m(ldt, j, j + 1), t.m(ldt, j + 1, j), t.m(ldt, j + 1, j + 1)
    )
    t.setm(ldt, j, j, a)
    t.setm(ldt, j, j + 1, b)
    t.setm(ldt, j + 1, j, c)
    t.setm(ldt, j + 1, j + 1, d)
    return rt1r, rt1i, rt2r, rt2i, cs, sn


def _dlarfg_s(n, alpha, x: F, incx):
    """``DLARFG`` with a scalar ``alpha``. Returns ``(beta, tau)``."""
    a = F(np.array([alpha], dtype=float))
    tau = dlarfg(n, a, x, incx)
    return a(1), tau


def dlahqr(wantt, wantz, n, ilo, ihi, h: F, ldh, wr: F, wi: F, iloz, ihiz, z: F,
           ldz) -> int:  # fmt: skip
    """``DLAHQR``: the eigenvalues of rows and columns ``ilo..ihi`` of the
    Hessenberg ``h`` by the double-shift QR algorithm, into ``wr``, ``wi``.
    Returns ``INFO``: 0, or the ``i`` above which the eigenvalues converged
    when it ran out of iterations."""
    dat1 = 3.0 / 4.0
    dat2 = -0.4375
    kexsh = 10
    v = F(aligned(3))
    if n == 0:
        return 0
    if ilo == ihi:
        wr.set(ilo, h.m(ldh, ilo, ilo))
        wi.set(ilo, 0.0)
        return 0
    # ==== clear out the trash ====
    for j in range(ilo, ihi - 2):
        h.setm(ldh, j + 2, j, 0.0)
        h.setm(ldh, j + 3, j, 0.0)
    if ilo <= ihi - 2:
        h.setm(ldh, ihi, ihi - 2, 0.0)
    nh = ihi - ilo + 1
    nz = ihiz - iloz + 1
    ulp = PREC
    smlnum = SAFMIN * (_f(nh) / ulp)
    i1 = 0
    i2 = 0
    if wantt:
        i1 = 1
        i2 = n
    itmax = 30 * max(10, nh)
    kdefl = 0
    i = ihi
    while True:
        l = ilo
        if i < ilo:
            return 0
        its = 0
        while its <= itmax:
            # Look for a single small subdiagonal element.
            k = i
            while k >= l + 1:
                if abs(h.m(ldh, k, k - 1)) <= smlnum:
                    break
                tst = abs(h.m(ldh, k - 1, k - 1)) + abs(h.m(ldh, k, k))
                if tst == 0.0:
                    if k - 2 >= ilo:
                        tst = tst + abs(h.m(ldh, k - 1, k - 2))
                    if k + 1 <= ihi:
                        tst = tst + abs(h.m(ldh, k + 1, k))
                # Ahues & Kressner's conservative small subdiagonal
                # deflation criterion.
                if abs(h.m(ldh, k, k - 1)) <= ulp * tst:
                    ab = fmax(abs(h.m(ldh, k, k - 1)), abs(h.m(ldh, k - 1, k)))
                    ba = fmin(abs(h.m(ldh, k, k - 1)), abs(h.m(ldh, k - 1, k)))
                    aa = fmax(
                        abs(h.m(ldh, k, k)),
                        abs(h.m(ldh, k - 1, k - 1) - h.m(ldh, k, k)),
                    )
                    bb = fmin(
                        abs(h.m(ldh, k, k)),
                        abs(h.m(ldh, k - 1, k - 1) - h.m(ldh, k, k)),
                    )
                    s = aa + ab
                    if ba * (ab / s) <= fmax(smlnum, ulp * (bb * (aa / s))):
                        break
                k -= 1
            l = k
            if l > ilo:
                # H(L,L-1) is negligible
                h.setm(ldh, l, l - 1, 0.0)
            # Exit from loop if a submatrix of order 1 or 2 has split off.
            if l >= i - 1:
                break
            kdefl += 1
            if not wantt:
                i1 = l
                i2 = i
            if kdefl % (2 * kexsh) == 0:
                # Exceptional shift.
                s = abs(h.m(ldh, i, i - 1)) + abs(h.m(ldh, i - 1, i - 2))
                h11 = fma(s, dat1, h.m(ldh, i, i))
                h12 = dat2 * s
                h21 = s
                h22 = h11
            elif kdefl % kexsh == 0:
                # Exceptional shift.
                s = abs(h.m(ldh, l + 1, l)) + abs(h.m(ldh, l + 2, l + 1))
                h11 = fma(s, dat1, h.m(ldh, l, l))
                h12 = dat2 * s
                h21 = s
                h22 = h11
            else:
                # Francis' double shift (the 2nd degree generalized
                # Rayleigh quotient)
                h11 = h.m(ldh, i - 1, i - 1)
                h21 = h.m(ldh, i, i - 1)
                h12 = h.m(ldh, i - 1, i)
                h22 = h.m(ldh, i, i)
            s = abs(h11) + abs(h12) + abs(h21) + abs(h22)
            if s == 0.0:
                rt1r = rt1i = rt2r = rt2i = _f(0.0)
            else:
                h11 = h11 / s
                h21 = h21 / s
                h12 = h12 / s
                h22 = h22 / s
                tr = (h11 + h22) / 2.0
                det = fma(h11 - tr, h22 - tr, -(h21 * h12))
                rtdisc = sqrt(abs(det))
                if det >= 0.0:
                    # ==== complex conjugate shifts ====
                    rt1r = tr * s
                    rt2r = rt1r
                    rt1i = rtdisc * s
                    rt2i = -rt1i
                else:
                    # ==== real shifts (use only one of them)  ====
                    r1 = tr + rtdisc
                    r2 = tr - rtdisc
                    if abs(r1 - h22) <= abs(r2 - h22):
                        rt1r = r1 * s
                        rt2r = rt1r
                    else:
                        rt2r = r2 * s
                        rt1r = rt2r
                    rt1i = rt2i = _f(0.0)
            # Look for two consecutive small subdiagonal elements.
            mm = i - 2
            while True:
                h21s0 = h.m(ldh, mm + 1, mm)
                hmm = h.m(ldh, mm, mm)
                s = abs(hmm - rt2r) + abs(rt2i) + abs(h21s0)
                h21s = h.m(ldh, mm + 1, mm) / s
                v.set(1, fma(-(rt2i / s), rt1i,
                             fma(h.m(ldh, mm, mm + 1), h21s,
                                 (hmm - rt1r) * ((hmm - rt2r) / s))))  # fmt: skip
                v.set(2, h21s * (hmm + h.m(ldh, mm + 1, mm + 1) - rt1r - rt2r))
                v.set(3, h21s * h.m(ldh, mm + 2, mm + 1))
                s = abs(v(1)) + abs(v(2)) + abs(v(3))
                v.set(1, v(1) / s)
                v.set(2, v(2) / s)
                v.set(3, v(3) / s)
                if mm == l:
                    break
                h00 = abs(h.m(ldh, mm, mm - 1)) * (abs(v(2)) + abs(v(3)))
                h01 = ulp * abs(v(1)) * (abs(h.m(ldh, mm - 1, mm - 1)) + abs(hmm)
                                         + abs(h.m(ldh, mm + 1, mm + 1)))  # fmt: skip
                if h00 <= h01:
                    break
                mm -= 1
            # Double-shift QR step
            for k in range(mm, i):
                nr = min(3, i - k + 1)
                if k > mm:
                    dcopy(nr, h.pm(ldh, k, k - 1), 1, v, 1)
                t1 = dlarfg(nr, v, v.p(2), 1)
                if k > mm:
                    h.setm(ldh, k, k - 1, v(1))
                    h.setm(ldh, k + 1, k - 1, 0.0)
                    if k < i - 1:
                        h.setm(ldh, k + 2, k - 1, 0.0)
                elif mm > l:
                    # H(K,K-1) times (1 - T1) rather than negated, which
                    # goes wrong when V(2) and V(3) underflow.
                    h.setm(ldh, k, k - 1, h.m(ldh, k, k - 1) * (1.0 - t1))
                v2 = v(2)
                t2 = t1 * v2
                if nr == 3:
                    v3 = v(3)
                    t3 = t1 * v3
                    for j in range(k, i2 + 1):
                        sm = fma(h.m(ldh, k + 2, j), v3,
                                 fma(h.m(ldh, k + 1, j), v2, h.m(ldh, k, j)))  # fmt: skip
                        h.setm(ldh, k, j, fma(-t1, sm, h.m(ldh, k, j)))
                        h.setm(ldh, k + 1, j, fma(-sm, t2, h.m(ldh, k + 1, j)))
                        h.setm(ldh, k + 2, j, fma(-t3, sm, h.m(ldh, k + 2, j)))
                    for j in range(i1, min(k + 3, i) + 1):
                        sm = fma(h.m(ldh, j, k + 2), v3,
                                 fma(h.m(ldh, j, k + 1), v2, h.m(ldh, j, k)))  # fmt: skip
                        h.setm(ldh, j, k, fma(-t1, sm, h.m(ldh, j, k)))
                        h.setm(ldh, j, k + 1, fma(-sm, t2, h.m(ldh, j, k + 1)))
                        h.setm(ldh, j, k + 2, fma(-t3, sm, h.m(ldh, j, k + 2)))
                    if wantz:
                        for j in range(iloz, ihiz + 1):
                            sm = fma(z.m(ldz, j, k + 2), v3,
                                     fma(z.m(ldz, j, k + 1), v2, z.m(ldz, j, k)))  # fmt: skip
                            z.setm(ldz, j, k, fma(-t1, sm, z.m(ldz, j, k)))
                            z.setm(ldz, j, k + 1, fma(-sm, t2, z.m(ldz, j, k + 1)))
                            z.setm(ldz, j, k + 2, fma(-t3, sm, z.m(ldz, j, k + 2)))
                elif nr == 2:
                    for j in range(k, i2 + 1):
                        sm = fma(h.m(ldh, k + 1, j), v2, h.m(ldh, k, j))
                        h.setm(ldh, k, j, fma(-t1, sm, h.m(ldh, k, j)))
                        h.setm(ldh, k + 1, j, fma(-sm, t2, h.m(ldh, k + 1, j)))
                    for j in range(i1, i + 1):
                        sm = fma(h.m(ldh, j, k + 1), v2, h.m(ldh, j, k))
                        h.setm(ldh, j, k, fma(-t1, sm, h.m(ldh, j, k)))
                        h.setm(ldh, j, k + 1, fma(-sm, t2, h.m(ldh, j, k + 1)))
                    if wantz:
                        for j in range(iloz, ihiz + 1):
                            sm = fma(z.m(ldz, j, k + 1), v2, z.m(ldz, j, k))
                            z.setm(ldz, j, k, fma(-t1, sm, z.m(ldz, j, k)))
                            z.setm(ldz, j, k + 1, fma(-sm, t2, z.m(ldz, j, k + 1)))
            its += 1
        if l < i - 1:
            # Failure to converge in remaining number of iterations
            return i
        if l == i:
            # H(I,I-1) is negligible: one eigenvalue has converged.
            wr.set(i, h.m(ldh, i, i))
            wi.set(i, 0.0)
        elif l == i - 1:
            # H(I-1,I-2) is negligible: a pair of eigenvalues have
            # converged; transform the 2-by-2 submatrix to standard Schur
            # form and store the eigenvalues.
            rt1r, rt1i, rt2r, rt2i, cs, sn = _dlanv2_block(h, ldh, i - 1)
            wr.set(i - 1, rt1r)
            wi.set(i - 1, rt1i)
            wr.set(i, rt2r)
            wi.set(i, rt2i)
            if wantt:
                if i2 > i:
                    drot(
                        i2 - i,
                        h.pm(ldh, i - 1, i + 1),
                        ldh,
                        h.pm(ldh, i, i + 1),
                        ldh,
                        cs,
                        sn,
                    )
                drot(i - i1 - 1, h.pm(ldh, i1, i - 1), 1, h.pm(ldh, i1, i), 1, cs, sn)
            if wantz:
                drot(nz, z.pm(ldz, iloz, i - 1), 1, z.pm(ldz, iloz, i), 1, cs, sn)
        kdefl = 0
        i = l - 1


def _dlaqr1(n, h: F, ldh, sr1, si1, sr2, si2, v: F) -> None:
    """``DLAQR1``: a scalar multiple of the first column of ``(H - (sr1 +
    i si1) I)(H - (sr2 + i si2) I)`` for the 2-by-2 or 3-by-3 ``h``."""
    if n != 2 and n != 3:
        return
    if n == 2:
        s = abs(h.m(ldh, 1, 1) - sr2) + abs(si2) + abs(h.m(ldh, 2, 1))
        if s == 0.0:
            v.set(1, 0.0)
            v.set(2, 0.0)
        else:
            h21s = h.m(ldh, 2, 1) / s
            v.set(1, fma(-si1, si2 / s,
                         fma(h.m(ldh, 1, 2), h21s,
                             (h.m(ldh, 1, 1) - sr1) * ((h.m(ldh, 1, 1) - sr2) / s))))  # fmt: skip
            v.set(2, h21s * (h.m(ldh, 1, 1) + h.m(ldh, 2, 2) - sr1 - sr2))
    else:
        s = (
            abs(h.m(ldh, 1, 1) - sr2)
            + abs(si2)
            + abs(h.m(ldh, 2, 1))
            + abs(h.m(ldh, 3, 1))
        )
        if s == 0.0:
            v.set(1, 0.0)
            v.set(2, 0.0)
            v.set(3, 0.0)
        else:
            h21s = h.m(ldh, 2, 1) / s
            h31s = h.m(ldh, 3, 1) / s
            v.set(1, fma(h.m(ldh, 1, 3), h31s,
                         fma(h.m(ldh, 1, 2), h21s,
                             fma(h.m(ldh, 1, 1) - sr1, (h.m(ldh, 1, 1) - sr2) / s,
                                 -(si1 * (si2 / s))))))  # fmt: skip
            v.set(2, fma(h.m(ldh, 1, 1) + h.m(ldh, 2, 2) - sr1 - sr2, h21s,
                         h.m(ldh, 2, 3) * h31s))  # fmt: skip
            v.set(3, fma(h.m(ldh, 1, 1) + h.m(ldh, 3, 3) - sr1 - sr2, h31s,
                         h21s * h.m(ldh, 3, 2)))  # fmt: skip


def _dlaqr5_deflate(h: F, ldh, k, ktop, kbot, smlnum, ulp) -> None:
    """``DLAQR5``'s test after a reflection at row ``k``: ``H(K+1,K)`` set
    to zero when both the traditional criterion and Ahues & Kressner's hold."""
    if h.m(ldh, k + 1, k) == 0.0:
        return
    tst1 = abs(h.m(ldh, k, k)) + abs(h.m(ldh, k + 1, k + 1))
    if tst1 == 0.0:
        if k >= ktop + 1:
            tst1 = tst1 + abs(h.m(ldh, k, k - 1))
        if k >= ktop + 2:
            tst1 = tst1 + abs(h.m(ldh, k, k - 2))
        if k >= ktop + 3:
            tst1 = tst1 + abs(h.m(ldh, k, k - 3))
        if k <= kbot - 2:
            tst1 = tst1 + abs(h.m(ldh, k + 2, k + 1))
        if k <= kbot - 3:
            tst1 = tst1 + abs(h.m(ldh, k + 3, k + 1))
        if k <= kbot - 4:
            tst1 = tst1 + abs(h.m(ldh, k + 4, k + 1))
    if abs(h.m(ldh, k + 1, k)) <= fmax(smlnum, ulp * tst1):
        h12 = fmax(abs(h.m(ldh, k + 1, k)), abs(h.m(ldh, k, k + 1)))
        h21 = fmin(abs(h.m(ldh, k + 1, k)), abs(h.m(ldh, k, k + 1)))
        h11 = fmax(
            abs(h.m(ldh, k + 1, k + 1)), abs(h.m(ldh, k, k) - h.m(ldh, k + 1, k + 1))
        )
        h22 = fmin(
            abs(h.m(ldh, k + 1, k + 1)), abs(h.m(ldh, k, k) - h.m(ldh, k + 1, k + 1))
        )
        scl = h11 + h12
        tst2 = h22 * (h11 / scl)
        if tst2 == 0.0 or h21 * (h12 / scl) <= fmax(smlnum, ulp * tst2):
            h.setm(ldh, k + 1, k, 0.0)


def _refl3(t1, t2, t3, v2, v3, x0: F, x1: F, x2: F, idx) -> None:
    """One ``DLAQR5`` 3-reflector update of the entries ``x0(idx)``,
    ``x1(idx)``, ``x2(idx)``."""
    refsum = fma(v3, x2(idx), fma(v2, x1(idx), x0(idx)))
    x0.set(idx, fma(-t1, refsum, x0(idx)))
    x1.set(idx, fma(-t2, refsum, x1(idx)))
    x2.set(idx, fma(-t3, refsum, x2(idx)))


def _dlaqr5(wantt, wantz, kacc22, n, ktop, kbot, nshfts, sr: F, si: F, h: F, ldh, iloz,
            ihiz, z: F, ldz, v: F, ldv, u: F, ldu, nv, wv: F, ldwv, nh, wh: F,
            ldwh) -> None:  # fmt: skip
    """``DLAQR5``: one small-bulge multishift QR sweep over rows and columns
    ``ktop..kbot`` of ``h`` with the ``nshfts`` shifts ``(sr, si)``."""
    vt = F(aligned(3))
    if nshfts < 2:
        return
    if ktop >= kbot:
        return
    # Shuffle shifts into pairs of real shifts and pairs of complex
    # conjugate shifts.
    i = 1
    while i <= nshfts - 2:
        if si(i) != -si(i + 1):
            swap = sr(i)
            sr.set(i, sr(i + 1))
            sr.set(i + 1, sr(i + 2))
            sr.set(i + 2, swap)
            swap = si(i)
            si.set(i, si(i + 1))
            si.set(i + 1, si(i + 2))
            si.set(i + 2, swap)
        i += 2
    ns = nshfts - nshfts % 2
    ulp = PREC
    smlnum = SAFMIN * (_f(n) / ulp)
    accum = kacc22 == 1 or kacc22 == 2
    if ktop + 2 <= kbot:
        h.setm(ldh, ktop + 2, ktop, 0.0)
    nbmps = ns // 2
    kdu = 4 * nbmps
    incol = ktop - 2 * nbmps + 1
    while incol <= kbot - 2:
        if accum:
            jtop = max(ktop, incol)
        elif wantt:
            jtop = 1
        else:
            jtop = ktop
        ndcol = incol + kdu
        if accum:
            dlaset(b"A", kdu, kdu, 0.0, 1.0, u, ldu)
        for krcol in range(incol, min(incol + 2 * nbmps - 1, kbot - 2) + 1):
            mtop = max(1, _idiv(ktop - krcol, 2) + 1)
            mbot = min(nbmps, _idiv(kbot - krcol - 1, 2))
            m22 = mbot + 1
            bmp22 = (mbot < nbmps) and (krcol + 2 * (m22 - 1)) == (kbot - 2)
            if bmp22:
                # Special case: 2-by-2 reflection at bottom treated
                # separately
                k = krcol + 2 * (m22 - 1)
                if k == ktop - 1:
                    _dlaqr1(2, h.pm(ldh, k + 1, k + 1), ldh, sr(2 * m22 - 1), si(2 * m22 - 1),
                            sr(2 * m22), si(2 * m22), v.pm(ldv, 1, m22))  # fmt: skip
                    _beta, tau = _dlarfg_s(2, v.m(ldv, 1, m22), v.pm(ldv, 2, m22), 1)
                    v.setm(ldv, 1, m22, tau)
                else:
                    beta = h.m(ldh, k + 1, k)
                    v.setm(ldv, 2, m22, h.m(ldh, k + 2, k))
                    beta, tau = _dlarfg_s(2, beta, v.pm(ldv, 2, m22), 1)
                    v.setm(ldv, 1, m22, tau)
                    h.setm(ldh, k + 1, k, beta)
                    h.setm(ldh, k + 2, k, 0.0)
                # Update from the right within the computational window.
                t1 = v.m(ldv, 1, m22)
                t2 = t1 * v.m(ldv, 2, m22)
                for j in range(jtop, min(kbot, k + 3) + 1):
                    refsum = fma(
                        v.m(ldv, 2, m22), h.m(ldh, j, k + 2), h.m(ldh, j, k + 1)
                    )
                    h.setm(ldh, j, k + 1, fma(-t1, refsum, h.m(ldh, j, k + 1)))
                    h.setm(ldh, j, k + 2, fma(-t2, refsum, h.m(ldh, j, k + 2)))
                # Update from the left within the computational window.
                if accum:
                    jbot = min(ndcol, kbot)
                elif wantt:
                    jbot = n
                else:
                    jbot = kbot
                t1 = v.m(ldv, 1, m22)
                t2 = t1 * v.m(ldv, 2, m22)
                for j in range(k + 1, jbot + 1):
                    refsum = fma(
                        v.m(ldv, 2, m22), h.m(ldh, k + 2, j), h.m(ldh, k + 1, j)
                    )
                    h.setm(ldh, k + 1, j, fma(-t1, refsum, h.m(ldh, k + 1, j)))
                    h.setm(ldh, k + 2, j, fma(-t2, refsum, h.m(ldh, k + 2, j)))
                if k >= ktop:
                    _dlaqr5_deflate(h, ldh, k, ktop, kbot, smlnum, ulp)
                # Accumulate orthogonal transformations.
                if accum:
                    kms = k - incol
                    t1 = v.m(ldv, 1, m22)
                    t2 = t1 * v.m(ldv, 2, m22)
                    for j in range(max(1, ktop - incol), kdu + 1):
                        refsum = fma(
                            v.m(ldv, 2, m22), u.m(ldu, j, kms + 2), u.m(ldu, j, kms + 1)
                        )
                        u.setm(ldu, j, kms + 1, fma(-t1, refsum, u.m(ldu, j, kms + 1)))
                        u.setm(ldu, j, kms + 2, fma(-t2, refsum, u.m(ldu, j, kms + 2)))
                elif wantz:
                    t1 = v.m(ldv, 1, m22)
                    t2 = t1 * v.m(ldv, 2, m22)
                    for j in range(iloz, ihiz + 1):
                        refsum = fma(
                            v.m(ldv, 2, m22), z.m(ldz, j, k + 2), z.m(ldz, j, k + 1)
                        )
                        z.setm(ldz, j, k + 1, fma(-t1, refsum, z.m(ldz, j, k + 1)))
                        z.setm(ldz, j, k + 2, fma(-t2, refsum, z.m(ldz, j, k + 2)))
            # Normal case: Chain of 3-by-3 reflections
            for mm in range(mbot, mtop - 1, -1):
                k = krcol + 2 * (mm - 1)
                if k == ktop - 1:
                    _dlaqr1(3, h.pm(ldh, ktop, ktop), ldh, sr(2 * mm - 1), si(2 * mm - 1),
                            sr(2 * mm), si(2 * mm), v.pm(ldv, 1, mm))  # fmt: skip
                    _alpha, tau = _dlarfg_s(3, v.m(ldv, 1, mm), v.pm(ldv, 2, mm), 1)
                    v.setm(ldv, 1, mm, tau)
                else:
                    # Delayed transformation of the row below the Mth
                    # bulge, whose first two elements are zero.
                    t1 = v.m(ldv, 1, mm)
                    t2 = t1 * v.m(ldv, 2, mm)
                    t3 = t1 * v.m(ldv, 3, mm)
                    refsum = v.m(ldv, 3, mm) * h.m(ldh, k + 3, k + 2)
                    h.setm(ldh, k + 3, k, -refsum * t1)
                    h.setm(ldh, k + 3, k + 1, -refsum * t2)
                    h.setm(ldh, k + 3, k + 2, fma(-t3, refsum, h.m(ldh, k + 3, k + 2)))
                    # Reflection to move the Mth bulge one step.
                    beta = h.m(ldh, k + 1, k)
                    v.setm(ldv, 2, mm, h.m(ldh, k + 2, k))
                    v.setm(ldv, 3, mm, h.m(ldh, k + 3, k))
                    beta, tau = _dlarfg_s(3, beta, v.pm(ldv, 2, mm), 1)
                    v.setm(ldv, 1, mm, tau)
                    # A bulge may collapse because of vigilant deflation or
                    # destructive underflow; in the underflow case, try the
                    # two-small-subdiagonals trick to reinflate it.
                    if (h.m(ldh, k + 3, k) != 0.0 or h.m(ldh, k + 3, k + 1) != 0.0
                            or h.m(ldh, k + 3, k + 2) == 0.0):  # fmt: skip
                        # Typical case: not collapsed (yet).
                        h.setm(ldh, k + 1, k, beta)
                        h.setm(ldh, k + 2, k, 0.0)
                        h.setm(ldh, k + 3, k, 0.0)
                    else:
                        # Atypical case: collapsed. Reintroduce the bulge
                        # ignoring H(K+1,K) and H(K+2,K), unless the fill
                        # from the new reflector is too large.
                        _dlaqr1(3, h.pm(ldh, k + 1, k + 1), ldh, sr(2 * mm - 1), si(2 * mm - 1),
                                sr(2 * mm), si(2 * mm), vt)  # fmt: skip
                        _alpha, tau = _dlarfg_s(3, vt(1), vt.p(2), 1)
                        vt.set(1, tau)
                        t1 = vt(1)
                        t2 = t1 * vt(2)
                        t3 = t1 * vt(3)
                        refsum = fma(vt(2), h.m(ldh, k + 2, k), h.m(ldh, k + 1, k))
                        if (abs(fma(-t2, refsum, h.m(ldh, k + 2, k))) + abs(refsum * t3)
                                > ulp * (abs(h.m(ldh, k, k)) + abs(h.m(ldh, k + 1, k + 1))
                                         + abs(h.m(ldh, k + 2, k + 2)))):  # fmt: skip
                            # Starting a new bulge here would create
                            # non-negligible fill: keep the reflector
                            # computed above, with trepidation.
                            h.setm(ldh, k + 1, k, beta)
                            h.setm(ldh, k + 2, k, 0.0)
                            h.setm(ldh, k + 3, k, 0.0)
                        else:
                            # Only negligible fill: replace the reflector
                            # computed above with the new one.
                            h.setm(ldh, k + 1, k, fma(-t1, refsum, h.m(ldh, k + 1, k)))
                            h.setm(ldh, k + 2, k, 0.0)
                            h.setm(ldh, k + 3, k, 0.0)
                            v.setm(ldv, 1, mm, vt(1))
                            v.setm(ldv, 2, mm, vt(2))
                            v.setm(ldv, 3, mm, vt(3))
                # Apply reflection from the right and the first column of
                # update from the left.
                t1 = v.m(ldv, 1, mm)
                t2 = t1 * v.m(ldv, 2, mm)
                t3 = t1 * v.m(ldv, 3, mm)
                v2 = v.m(ldv, 2, mm)
                v3 = v.m(ldv, 3, mm)
                for j in range(jtop, min(kbot, k + 3) + 1):
                    _refl3(t1, t2, t3, v2, v3, h.pm(ldh, j, k + 1), h.pm(ldh, j, k + 2),
                           h.pm(ldh, j, k + 3), 1)  # fmt: skip
                # Update from left for subsequent column.
                _refl3(t1, t2, t3, v2, v3, h.pm(ldh, k + 1, k + 1), h.pm(ldh, k + 2, k + 1),
                       h.pm(ldh, k + 3, k + 1), 1)  # fmt: skip
                if k >= ktop:
                    _dlaqr5_deflate(h, ldh, k, ktop, kbot, smlnum, ulp)
            # Multiply H by reflections from the left
            if accum:
                jbot = min(ndcol, kbot)
            elif wantt:
                jbot = n
            else:
                jbot = kbot
            for mm in range(mbot, mtop - 1, -1):
                k = krcol + 2 * (mm - 1)
                t1 = v.m(ldv, 1, mm)
                t2 = t1 * v.m(ldv, 2, mm)
                t3 = t1 * v.m(ldv, 3, mm)
                v2 = v.m(ldv, 2, mm)
                v3 = v.m(ldv, 3, mm)
                for j in range(max(ktop, krcol + 2 * mm), jbot + 1):
                    _refl3(t1, t2, t3, v2, v3, h.pm(ldh, k + 1, j), h.pm(ldh, k + 2, j),
                           h.pm(ldh, k + 3, j), 1)  # fmt: skip
            # Accumulate orthogonal transformations.
            if accum:
                for mm in range(mbot, mtop - 1, -1):
                    k = krcol + 2 * (mm - 1)
                    kms = k - incol
                    i2 = max(1, ktop - incol)
                    i2 = max(i2, kms - (krcol - incol) + 1)
                    i4 = min(kdu, krcol + 2 * (mbot - 1) - incol + 5)
                    t1 = v.m(ldv, 1, mm)
                    t2 = t1 * v.m(ldv, 2, mm)
                    t3 = t1 * v.m(ldv, 3, mm)
                    v2 = v.m(ldv, 2, mm)
                    v3 = v.m(ldv, 3, mm)
                    for j in range(i2, i4 + 1):
                        _refl3(t1, t2, t3, v2, v3, u.pm(ldu, j, kms + 1), u.pm(ldu, j, kms + 2),
                               u.pm(ldu, j, kms + 3), 1)  # fmt: skip
            elif wantz:
                for mm in range(mbot, mtop - 1, -1):
                    k = krcol + 2 * (mm - 1)
                    t1 = v.m(ldv, 1, mm)
                    t2 = t1 * v.m(ldv, 2, mm)
                    t3 = t1 * v.m(ldv, 3, mm)
                    v2 = v.m(ldv, 2, mm)
                    v3 = v.m(ldv, 3, mm)
                    for j in range(iloz, ihiz + 1):
                        _refl3(t1, t2, t3, v2, v3, z.pm(ldz, j, k + 1), z.pm(ldz, j, k + 2),
                               z.pm(ldz, j, k + 3), 1)  # fmt: skip
        # Use U (if accumulated) to update far-from-diagonal entries in H,
        # and Z if required.
        if accum:
            if wantt:
                jtop = 1
                jbot = n
            else:
                jtop = ktop
                jbot = kbot
            k1 = max(1, ktop - incol)
            nu = (kdu - max(0, ndcol - kbot)) - k1 + 1
            # Horizontal Multiply
            jcol = min(ndcol, kbot) + 1
            while jcol <= jbot:
                jlen = min(nh, jbot - jcol + 1)
                dgemm(b"C", b"N", nu, jlen, nu, 1.0, u.pm(ldu, k1, k1), ldu,
                      h.pm(ldh, incol + k1, jcol), ldh, 0.0, wh, ldwh)  # fmt: skip
                dlacpy(b"A", nu, jlen, wh, ldwh, h.pm(ldh, incol + k1, jcol), ldh)
                jcol += nh
            # Vertical multiply
            jrow = jtop
            while jrow <= max(ktop, incol) - 1:
                jlen = min(nv, max(ktop, incol) - jrow)
                dgemm(b"N", b"N", jlen, nu, nu, 1.0, h.pm(ldh, jrow, incol + k1), ldh,
                      u.pm(ldu, k1, k1), ldu, 0.0, wv, ldwv)  # fmt: skip
                dlacpy(b"A", jlen, nu, wv, ldwv, h.pm(ldh, jrow, incol + k1), ldh)
                jrow += nv
            # Z multiply (also vertical)
            if wantz:
                jrow = iloz
                while jrow <= ihiz:
                    jlen = min(nv, ihiz - jrow + 1)
                    dgemm(b"N", b"N", jlen, nu, nu, 1.0, z.pm(ldz, jrow, incol + k1), ldz,
                          u.pm(ldu, k1, k1), ldu, 0.0, wv, ldwv)  # fmt: skip
                    dlacpy(b"A", jlen, nu, wv, ldwv, z.pm(ldz, jrow, incol + k1), ldz)
                    jrow += nv
        incol += 2 * nbmps


def _dlarfx_l3(n, v: F, tau, c: F, ldc) -> None:
    """``DLARFX('L')`` with a reflector of order 3: ``C := H C``."""
    if tau == 0.0:
        return
    v1 = v(1)
    t1 = tau * v1
    v2 = v(2)
    t2 = tau * v2
    v3 = v(3)
    t3 = tau * v3
    for j in range(1, n + 1):
        sm = fma(c.m(ldc, 3, j), v3, fma(c.m(ldc, 1, j), v1, c.m(ldc, 2, j) * v2))
        c.setm(ldc, 1, j, fma(-t1, sm, c.m(ldc, 1, j)))
        c.setm(ldc, 2, j, fma(-t2, sm, c.m(ldc, 2, j)))
        c.setm(ldc, 3, j, fma(-t3, sm, c.m(ldc, 3, j)))


def _dlarfx_r3(m, v: F, tau, c: F, ldc) -> None:
    """``DLARFX('R')`` with a reflector of order 3: ``C := C H``."""
    if tau == 0.0:
        return
    v1 = v(1)
    t1 = tau * v1
    v2 = v(2)
    t2 = tau * v2
    v3 = v(3)
    t3 = tau * v3
    for j in range(1, m + 1):
        sm = fma(c.m(ldc, j, 3), v3, fma(c.m(ldc, j, 1), v1, c.m(ldc, j, 2) * v2))
        c.setm(ldc, j, 1, fma(-t1, sm, c.m(ldc, j, 1)))
        c.setm(ldc, j, 2, fma(-t2, sm, c.m(ldc, j, 2)))
        c.setm(ldc, j, 3, fma(-t3, sm, c.m(ldc, j, 3)))


_LOCU12 = (3, 4, 1, 2)
_LOCL21 = (2, 1, 4, 3)
_LOCU22 = (4, 3, 2, 1)
_XSWPIV = (False, False, True, True)
_BSWPIV = (False, True, False, True)


def _dlasy2(ltranl, ltranr, isgn, n1, n2, tl: F, ldtl, tr: F, ldtr, b: F, ldb, x: F,
            ldx):  # fmt: skip
    """``DLASY2``: the ``n1``-by-``n2`` ``X`` of ``op(TL) X + isgn X op(TR)
    = scale B``. Returns ``(scale, xnorm, INFO)``."""
    info = 0
    if n1 == 0 or n2 == 0:
        return _f(0.0), _f(0.0), info
    eps = PREC
    smlnum = SAFMIN / eps
    sgn = _f(isgn)
    k = n1 + n1 + n2 - 2
    tmp = F(aligned(4))
    btmp = F(aligned(4))
    if k == 1:
        # 1 by 1: TL11*X + SGN*X*TR11 = B11
        tau1 = fma(sgn, tr.m(ldtr, 1, 1), tl.m(ldtl, 1, 1))
        bet = abs(tau1)
        if bet <= smlnum:
            tau1 = smlnum
            bet = smlnum
            info = 1
        sc = _f(1.0)
        gam = abs(b.m(ldb, 1, 1))
        if smlnum * gam > bet:
            sc = 1.0 / gam
        x.setm(ldx, 1, 1, (b.m(ldb, 1, 1) * sc) / tau1)
        return sc, abs(x.m(ldx, 1, 1)), info
    if k in (2, 3):
        if k == 2:
            # 1 by 2
            smin = fmax(eps * fmax(fmax(fmax(fmax(abs(tl.m(ldtl, 1, 1)), abs(tr.m(ldtr, 1, 1))),
                                             abs(tr.m(ldtr, 1, 2))), abs(tr.m(ldtr, 2, 1))),
                                   abs(tr.m(ldtr, 2, 2))), smlnum)  # fmt: skip
            tmp.set(1, fma(sgn, tr.m(ldtr, 1, 1), tl.m(ldtl, 1, 1)))
            tmp.set(4, fma(tr.m(ldtr, 2, 2), sgn, tl.m(ldtl, 1, 1)))
            if ltranr:
                tmp.set(2, sgn * tr.m(ldtr, 2, 1))
                tmp.set(3, sgn * tr.m(ldtr, 1, 2))
            else:
                tmp.set(2, sgn * tr.m(ldtr, 1, 2))
                tmp.set(3, sgn * tr.m(ldtr, 2, 1))
            btmp.set(1, b.m(ldb, 1, 1))
            btmp.set(2, b.m(ldb, 1, 2))
        else:
            # 2 by 1
            smin = fmax(eps * fmax(fmax(fmax(fmax(abs(tr.m(ldtr, 1, 1)), abs(tl.m(ldtl, 1, 1))),
                                             abs(tl.m(ldtl, 1, 2))), abs(tl.m(ldtl, 2, 1))),
                                   abs(tl.m(ldtl, 2, 2))), smlnum)  # fmt: skip
            tmp.set(1, fma(sgn, tr.m(ldtr, 1, 1), tl.m(ldtl, 1, 1)))
            tmp.set(4, fma(sgn, tr.m(ldtr, 1, 1), tl.m(ldtl, 2, 2)))
            if ltranl:
                tmp.set(2, tl.m(ldtl, 1, 2))
                tmp.set(3, tl.m(ldtl, 2, 1))
            else:
                tmp.set(2, tl.m(ldtl, 2, 1))
                tmp.set(3, tl.m(ldtl, 1, 2))
            btmp.set(1, b.m(ldb, 1, 1))
            btmp.set(2, b.m(ldb, 2, 1))
        # Solve 2 by 2 system using complete pivoting; pivots near SMIN.
        ipiv = idamax(4, tmp, 1)
        u11 = tmp(ipiv)
        if abs(u11) <= smin:
            info = 1
            u11 = smin
        u12 = tmp(_LOCU12[ipiv - 1])
        l21 = tmp(_LOCL21[ipiv - 1]) / u11
        u22 = fma(-u12, l21, tmp(_LOCU22[ipiv - 1]))
        xswap = _XSWPIV[ipiv - 1]
        bswap = _BSWPIV[ipiv - 1]
        if abs(u22) <= smin:
            info = 1
            u22 = smin
        if bswap:
            temp = btmp(2)
            btmp.set(2, fma(-l21, temp, btmp(1)))
            btmp.set(1, temp)
        else:
            btmp.set(2, fma(-l21, btmp(1), btmp(2)))
        sc = _f(1.0)
        if (2.0 * smlnum) * abs(btmp(2)) > abs(u22) or (2.0 * smlnum) * abs(
            btmp(1)
        ) > abs(u11):
            sc = 0.5 / fmax(abs(btmp(1)), abs(btmp(2)))
            btmp.set(1, btmp(1) * sc)
            btmp.set(2, btmp(2) * sc)
        x22 = btmp(2) / u22
        x21 = fma(-(u12 / u11), x22, btmp(1) / u11)
        if xswap:
            x21, x22 = x22, x21
        x.setm(ldx, 1, 1, x21)
        if n1 == 1:
            x.setm(ldx, 1, 2, x22)
            xnorm = abs(x.m(ldx, 1, 1)) + abs(x.m(ldx, 1, 2))
        else:
            x.setm(ldx, 2, 1, x22)
            xnorm = fmax(abs(x.m(ldx, 1, 1)), abs(x.m(ldx, 2, 1)))
        return sc, xnorm, info
    # 2 by 2: the equivalent 4 by 4 system by complete pivoting, pivots
    # near SMIN.
    t16 = F(aligned(16))
    jpiv = [0, 0, 0, 0]
    smin = fmax(fmax(fmax(abs(tr.m(ldtr, 1, 1)), abs(tr.m(ldtr, 1, 2))), abs(tr.m(ldtr, 2, 1))),
                abs(tr.m(ldtr, 2, 2)))  # fmt: skip
    smin = fmax(fmax(fmax(fmax(smin, abs(tl.m(ldtl, 1, 1))), abs(tl.m(ldtl, 1, 2))),
                     abs(tl.m(ldtl, 2, 1))), abs(tl.m(ldtl, 2, 2)))  # fmt: skip
    smin = fmax(eps * smin, smlnum)
    btmp.set(1, 0.0)
    dcopy(16, btmp, 0, t16, 1)
    t16.setm(4, 1, 1, fma(tr.m(ldtr, 1, 1), sgn, tl.m(ldtl, 1, 1)))
    t16.setm(4, 2, 2, fma(tr.m(ldtr, 1, 1), sgn, tl.m(ldtl, 2, 2)))
    t16.setm(4, 3, 3, fma(tr.m(ldtr, 2, 2), sgn, tl.m(ldtl, 1, 1)))
    t16.setm(4, 4, 4, fma(tr.m(ldtr, 2, 2), sgn, tl.m(ldtl, 2, 2)))
    if ltranl:
        t16.setm(4, 1, 2, tl.m(ldtl, 2, 1))
        t16.setm(4, 2, 1, tl.m(ldtl, 1, 2))
        t16.setm(4, 3, 4, tl.m(ldtl, 2, 1))
        t16.setm(4, 4, 3, tl.m(ldtl, 1, 2))
    else:
        t16.setm(4, 1, 2, tl.m(ldtl, 1, 2))
        t16.setm(4, 2, 1, tl.m(ldtl, 2, 1))
        t16.setm(4, 3, 4, tl.m(ldtl, 1, 2))
        t16.setm(4, 4, 3, tl.m(ldtl, 2, 1))
    if ltranr:
        t16.setm(4, 1, 3, sgn * tr.m(ldtr, 1, 2))
        t16.setm(4, 2, 4, sgn * tr.m(ldtr, 1, 2))
        t16.setm(4, 3, 1, sgn * tr.m(ldtr, 2, 1))
        t16.setm(4, 4, 2, sgn * tr.m(ldtr, 2, 1))
    else:
        t16.setm(4, 1, 3, sgn * tr.m(ldtr, 2, 1))
        t16.setm(4, 2, 4, sgn * tr.m(ldtr, 2, 1))
        t16.setm(4, 3, 1, sgn * tr.m(ldtr, 1, 2))
        t16.setm(4, 4, 2, sgn * tr.m(ldtr, 1, 2))
    btmp.set(1, b.m(ldb, 1, 1))
    btmp.set(2, b.m(ldb, 2, 1))
    btmp.set(3, b.m(ldb, 1, 2))
    btmp.set(4, b.m(ldb, 2, 2))
    # Perform elimination. IPSV and JPSV keep their values from one
    # elimination step to the next when no entry compares >= XMAX (all
    # NaN); before the first step they start at 1.
    ipsv = 1
    jpsv = 1
    for i in range(1, 4):
        xmax = _f(0.0)
        for ip in range(i, 5):
            for jp in range(i, 5):
                if abs(t16.m(4, ip, jp)) >= xmax:
                    xmax = abs(t16.m(4, ip, jp))
                    ipsv = ip
                    jpsv = jp
        if ipsv != i:
            dswap(4, t16.pm(4, ipsv, 1), 4, t16.pm(4, i, 1), 4)
            temp = btmp(i)
            btmp.set(i, btmp(ipsv))
            btmp.set(ipsv, temp)
        if jpsv != i:
            dswap(4, t16.pm(4, 1, jpsv), 1, t16.pm(4, 1, i), 1)
        jpiv[i - 1] = jpsv
        if abs(t16.m(4, i, i)) < smin:
            info = 1
            t16.setm(4, i, i, smin)
        for j in range(i + 1, 5):
            t16.setm(4, j, i, t16.m(4, j, i) / t16.m(4, i, i))
            btmp.set(j, fma(-t16.m(4, j, i), btmp(i), btmp(j)))
            for kk in range(i + 1, 5):
                t16.setm(
                    4, j, kk, fma(-t16.m(4, j, i), t16.m(4, i, kk), t16.m(4, j, kk))
                )
    if abs(t16.m(4, 4, 4)) < smin:
        info = 1
        t16.setm(4, 4, 4, smin)
    sc = _f(1.0)
    if ((8.0 * smlnum) * abs(btmp(1)) > abs(t16.m(4, 1, 1))
            or (8.0 * smlnum) * abs(btmp(2)) > abs(t16.m(4, 2, 2))
            or (8.0 * smlnum) * abs(btmp(3)) > abs(t16.m(4, 3, 3))
            or (8.0 * smlnum) * abs(btmp(4)) > abs(t16.m(4, 4, 4))):  # fmt: skip
        sc = (1.0 / 8.0) / fmax(fmax(fmax(abs(btmp(1)), abs(btmp(2))), abs(btmp(3))),
                                abs(btmp(4)))  # fmt: skip
        btmp.set(1, btmp(1) * sc)
        btmp.set(2, btmp(2) * sc)
        btmp.set(3, btmp(3) * sc)
        btmp.set(4, btmp(4) * sc)
    for i in range(1, 5):
        kk = 5 - i
        temp = 1.0 / t16.m(4, kk, kk)
        tmp.set(kk, btmp(kk) * temp)
        for j in range(kk + 1, 5):
            tmp.set(kk, fma(-(temp * t16.m(4, kk, j)), tmp(j), tmp(kk)))
    for i in range(1, 4):
        jp = jpiv[4 - i - 1]
        if jp != 4 - i:
            temp = tmp(4 - i)
            tmp.set(4 - i, tmp(jp))
            tmp.set(jp, temp)
    x.setm(ldx, 1, 1, tmp(1))
    x.setm(ldx, 2, 1, tmp(2))
    x.setm(ldx, 1, 2, tmp(3))
    x.setm(ldx, 2, 2, tmp(4))
    xnorm = fmax(abs(tmp(1)) + abs(tmp(3)), abs(tmp(2)) + abs(tmp(4)))
    return sc, xnorm, info


def _dlaexc(wantq, n, t: F, ldt, q: F, ldq, j1, n1, n2) -> int:
    """``DLAEXC``: swaps the adjacent diagonal blocks of orders ``n1`` and
    ``n2`` starting at row ``j1`` of the quasi-triangular ``t``. Returns
    ``INFO``: 1 when the swap was rejected."""
    ldd = 4
    ldx = 2
    d = F(aligned(16))
    x = F(aligned(4))
    u = F(aligned(3))
    u1 = F(aligned(3))
    u2 = F(aligned(3))
    if n == 0 or n1 == 0 or n2 == 0:
        return 0
    if j1 + n1 > n:
        return 0
    j2 = j1 + 1
    j3 = j1 + 2
    j4 = j1 + 3
    if n1 == 1 and n2 == 1:
        # Swap two 1-by-1 blocks.
        t11 = t.m(ldt, j1, j1)
        t22 = t.m(ldt, j2, j2)
        cs, sn, _temp = dlartg(t.m(ldt, j1, j2), t22 - t11)
        if j3 <= n:
            drot(n - j1 - 1, t.pm(ldt, j1, j3), ldt, t.pm(ldt, j2, j3), ldt, cs, sn)
        drot(j1 - 1, t.pm(ldt, 1, j1), 1, t.pm(ldt, 1, j2), 1, cs, sn)
        t.setm(ldt, j1, j1, t22)
        t.setm(ldt, j2, j2, t11)
        if wantq:
            drot(n, q.pm(ldq, 1, j1), 1, q.pm(ldq, 1, j2), 1, cs, sn)
        return 0
    # Swapping involves at least one 2-by-2 block: copy the diagonal block
    # of order N1+N2 to the local array D and compute its norm.
    nd = n1 + n2
    dlacpy(b"F", nd, nd, t.pm(ldt, j1, j1), ldt, d, ldd)
    dnorm = _dlange_m(nd, nd, d, ldd)
    eps = PREC
    smlnum = SAFMIN / eps
    thresh = fmax(10.0 * eps * dnorm, smlnum)
    # Solve T11*X - X*T22 = scale*T12 for X.
    scale, _xnorm, _ierr = _dlasy2(False, False, -1, n1, n2, d, ldd,
                                   d.pm(ldd, n1 + 1, n1 + 1), ldd, d.pm(ldd, 1, n1 + 1),
                                   ldd, x, ldx)  # fmt: skip
    kase = n1 + n1 + n2 - 3
    if kase == 1:
        # N1 = 1, N2 = 2: reflector H with (scale, X11, X12) H = (0, 0, *)
        u.set(1, scale)
        u.set(2, x.m(ldx, 1, 1))
        u.set(3, x.m(ldx, 1, 2))
        tau = dlarfg(3, u.p(3), u, 1)
        u.set(3, 1.0)
        t11 = t.m(ldt, j1, j1)
        # Perform swap provisionally on diagonal block in D.
        _dlarfx_l3(3, u, tau, d, ldd)
        _dlarfx_r3(3, u, tau, d, ldd)
        if (
            fmax(
                fmax(abs(d.m(ldd, 3, 1)), abs(d.m(ldd, 3, 2))),
                abs(d.m(ldd, 3, 3) - t11),
            )
            > thresh
        ):
            return 1
        # Accept swap: apply transformation to the entire matrix T.
        _dlarfx_l3(n - j1 + 1, u, tau, t.pm(ldt, j1, j1), ldt)
        _dlarfx_r3(j2, u, tau, t.pm(ldt, 1, j1), ldt)
        t.setm(ldt, j3, j1, 0.0)
        t.setm(ldt, j3, j2, 0.0)
        t.setm(ldt, j3, j3, t11)
        if wantq:
            _dlarfx_r3(n, u, tau, q.pm(ldq, 1, j1), ldq)
    elif kase == 2:
        # N1 = 2, N2 = 1: reflector H with H (-X11, -X21, scale)' = (*, 0, 0)'
        u.set(1, -x.m(ldx, 1, 1))
        u.set(2, -x.m(ldx, 2, 1))
        u.set(3, scale)
        tau = dlarfg(3, u, u.p(2), 1)
        u.set(1, 1.0)
        t33 = t.m(ldt, j3, j3)
        _dlarfx_l3(3, u, tau, d, ldd)
        _dlarfx_r3(3, u, tau, d, ldd)
        if (
            fmax(
                fmax(abs(d.m(ldd, 2, 1)), abs(d.m(ldd, 3, 1))),
                abs(d.m(ldd, 1, 1) - t33),
            )
            > thresh
        ):
            return 1
        _dlarfx_r3(j3, u, tau, t.pm(ldt, 1, j1), ldt)
        _dlarfx_l3(n - j1, u, tau, t.pm(ldt, j1, j2), ldt)
        t.setm(ldt, j1, j1, t33)
        t.setm(ldt, j2, j1, 0.0)
        t.setm(ldt, j3, j1, 0.0)
        if wantq:
            _dlarfx_r3(n, u, tau, q.pm(ldq, 1, j1), ldq)
    else:
        # N1 = 2, N2 = 2: reflectors H(1), H(2) with
        # H(2) H(1) [-X; scale I] = [*; 0].
        u1.set(1, -x.m(ldx, 1, 1))
        u1.set(2, -x.m(ldx, 2, 1))
        u1.set(3, scale)
        tau1 = dlarfg(3, u1, u1.p(2), 1)
        u1.set(1, 1.0)
        # TEMP = -TAU1*(X(1,2) + U1(2)*X(2,2)); -TEMP is TAU1 times the
        # fused sum.
        neg_temp = fma(x.m(ldx, 2, 2), u1(2), x.m(ldx, 1, 2)) * tau1
        u2.set(1, fma(neg_temp, u1(2), -x.m(ldx, 2, 2)))
        u2.set(2, neg_temp * u1(3))
        u2.set(3, scale)
        tau2 = dlarfg(3, u2, u2.p(2), 1)
        u2.set(1, 1.0)
        _dlarfx_l3(4, u1, tau1, d, ldd)
        _dlarfx_r3(4, u1, tau1, d, ldd)
        _dlarfx_l3(4, u2, tau2, d.pm(ldd, 2, 1), ldd)
        _dlarfx_r3(4, u2, tau2, d.pm(ldd, 1, 2), ldd)
        if fmax(fmax(fmax(abs(d.m(ldd, 3, 1)), abs(d.m(ldd, 3, 2))), abs(d.m(ldd, 4, 1))),
                abs(d.m(ldd, 4, 2))) > thresh:  # fmt: skip
            return 1
        _dlarfx_l3(n - j1 + 1, u1, tau1, t.pm(ldt, j1, j1), ldt)
        _dlarfx_r3(j4, u1, tau1, t.pm(ldt, 1, j1), ldt)
        _dlarfx_l3(n - j1 + 1, u2, tau2, t.pm(ldt, j2, j1), ldt)
        _dlarfx_r3(j4, u2, tau2, t.pm(ldt, 1, j2), ldt)
        t.setm(ldt, j3, j1, 0.0)
        t.setm(ldt, j3, j2, 0.0)
        t.setm(ldt, j4, j1, 0.0)
        t.setm(ldt, j4, j2, 0.0)
        if wantq:
            _dlarfx_r3(n, u1, tau1, q.pm(ldq, 1, j1), ldq)
            _dlarfx_r3(n, u2, tau2, q.pm(ldq, 1, j2), ldq)
    if n2 == 2:
        # Standardize new 2-by-2 block T11
        _rt1r, _rt1i, _rt2r, _rt2i, cs, sn = _dlanv2_block(t, ldt, j1)
        drot(n - j1 - 1, t.pm(ldt, j1, j1 + 2), ldt, t.pm(ldt, j2, j1 + 2), ldt, cs, sn)
        drot(j1 - 1, t.pm(ldt, 1, j1), 1, t.pm(ldt, 1, j2), 1, cs, sn)
        if wantq:
            drot(n, q.pm(ldq, 1, j1), 1, q.pm(ldq, 1, j2), 1, cs, sn)
    if n1 == 2:
        # Standardize new 2-by-2 block T22
        j3 = j1 + n2
        j4 = j3 + 1
        _rt1r, _rt1i, _rt2r, _rt2i, cs, sn = _dlanv2_block(t, ldt, j3)
        if j3 + 2 <= n:
            drot(
                n - j3 - 1,
                t.pm(ldt, j3, j3 + 2),
                ldt,
                t.pm(ldt, j4, j3 + 2),
                ldt,
                cs,
                sn,
            )
        drot(j3 - 1, t.pm(ldt, 1, j3), 1, t.pm(ldt, 1, j4), 1, cs, sn)
        if wantq:
            drot(n, q.pm(ldq, 1, j3), 1, q.pm(ldq, 1, j4), 1, cs, sn)
    return 0


def _dtrexc(wantq, n, t: F, ldt, q: F, ldq, ifst, ilst):
    """``DTREXC``: moves the diagonal block of the quasi-triangular ``t``
    at row ``ifst`` to row ``ilst`` by adjacent swaps. Returns ``(ifst,
    ilst, INFO)`` as the Fortran leaves them."""
    info = 0
    if n <= 1:
        return ifst, ilst, info
    if ifst > 1 and t.m(ldt, ifst, ifst - 1) != 0.0:
        ifst -= 1
    nbf = 1
    if ifst < n and t.m(ldt, ifst + 1, ifst) != 0.0:
        nbf = 2
    if ilst > 1 and t.m(ldt, ilst, ilst - 1) != 0.0:
        ilst -= 1
    nbl = 1
    if ilst < n and t.m(ldt, ilst + 1, ilst) != 0.0:
        nbl = 2
    if ifst == ilst:
        return ifst, ilst, info
    if ifst < ilst:
        if nbf == 2 and nbl == 1:
            ilst -= 1
        if nbf == 1 and nbl == 2:
            ilst += 1
        here = ifst
        while True:
            # Swap block with next one below
            if nbf == 1 or nbf == 2:
                nbnext = 1
                if here + nbf + 1 <= n and t.m(ldt, here + nbf + 1, here + nbf) != 0.0:
                    nbnext = 2
                info = _dlaexc(wantq, n, t, ldt, q, ldq, here, nbf, nbnext)
                if info != 0:
                    return ifst, here, info
                here += nbnext
                # Test if 2 by 2 block breaks into two 1 by 1 blocks
                if nbf == 2 and t.m(ldt, here + 1, here) == 0.0:
                    nbf = 3
            else:
                # Two 1 by 1 blocks, each swapped individually
                nbnext = 1
                if here + 3 <= n and t.m(ldt, here + 3, here + 2) != 0.0:
                    nbnext = 2
                info = _dlaexc(wantq, n, t, ldt, q, ldq, here + 1, 1, nbnext)
                if info != 0:
                    return ifst, here, info
                if nbnext == 1:
                    info = _dlaexc(wantq, n, t, ldt, q, ldq, here, 1, nbnext)
                    here += 1
                else:
                    # Recompute NBNEXT in case 2 by 2 split
                    if t.m(ldt, here + 2, here + 1) == 0.0:
                        nbnext = 1
                    if nbnext == 2:
                        info = _dlaexc(wantq, n, t, ldt, q, ldq, here, 1, nbnext)
                        if info != 0:
                            return ifst, here, info
                        here += 2
                    else:
                        info = _dlaexc(wantq, n, t, ldt, q, ldq, here, 1, 1)
                        info = _dlaexc(wantq, n, t, ldt, q, ldq, here + 1, 1, 1)
                        here += 2
            if here >= ilst:
                break
    else:
        here = ifst
        while True:
            # Swap block with next one above
            if nbf == 1 or nbf == 2:
                nbnext = 1
                if here >= 3 and t.m(ldt, here - 1, here - 2) != 0.0:
                    nbnext = 2
                info = _dlaexc(wantq, n, t, ldt, q, ldq, here - nbnext, nbnext, nbf)
                if info != 0:
                    return ifst, here, info
                here -= nbnext
                if nbf == 2 and t.m(ldt, here + 1, here) == 0.0:
                    nbf = 3
            else:
                nbnext = 1
                if here >= 3 and t.m(ldt, here - 1, here - 2) != 0.0:
                    nbnext = 2
                info = _dlaexc(wantq, n, t, ldt, q, ldq, here - nbnext, nbnext, 1)
                if info != 0:
                    return ifst, here, info
                if nbnext == 1:
                    info = _dlaexc(wantq, n, t, ldt, q, ldq, here, nbnext, 1)
                    here -= 1
                else:
                    if t.m(ldt, here, here - 1) == 0.0:
                        nbnext = 1
                    if nbnext == 2:
                        info = _dlaexc(wantq, n, t, ldt, q, ldq, here - 1, 2, 1)
                        if info != 0:
                            return ifst, here, info
                        here -= 2
                    else:
                        info = _dlaexc(wantq, n, t, ldt, q, ldq, here, 1, 1)
                        info = _dlaexc(wantq, n, t, ldt, q, ldq, here - 1, 1, 1)
                        here -= 2
            if here <= ilst:
                break
    return ifst, here, info


def _dlaqr23(aqr3, wantt, wantz, n, ktop, kbot, nw, h: F, ldh, iloz, ihiz, z: F, ldz,
             sr: F, si: F, v: F, ldv, nh, t: F, ldt, nv, wv: F, ldwv, work: F, lwork):  # fmt: skip
    """``DLAQR3`` (``aqr3``) or ``DLAQR2``: aggressive early deflation on
    the trailing ``nw``-by-``nw`` window of the active block. Returns
    ``(ns, nd)``; with ``lwork = -1`` only the workspace query runs, into
    ``work(1)``."""
    jw = min(nw, kbot - ktop + 1)
    if jw <= 2:
        lwkopt = 1
    else:
        dgehrd(jw, 1, jw - 1, t, ldt, work, work, -1)
        lwk1 = int(work(1))
        work.set(1, _f(_dormhr_rn_lwork(jw)))
        lwk2 = int(work(1))
        if aqr3:
            dlaqr04(
                False, True, True, jw, 1, jw, t, ldt, sr, si, 1, jw, v, ldv, work, -1
            )
            lwk3 = int(work(1))
            lwkopt = max(jw + max(lwk1, lwk2), lwk3)
        else:
            lwkopt = jw + max(lwk1, lwk2)
    if lwork == -1:
        work.set(1, _f(lwkopt))
        return 0, 0
    ns = 0
    nd = 0
    work.set(1, 1.0)
    if ktop > kbot:
        return ns, nd
    if nw < 1:
        return ns, nd
    ulp = PREC
    smlnum = SAFMIN * (_f(n) / ulp)
    # Setup deflation window
    jw = min(nw, kbot - ktop + 1)
    kwtop = kbot - jw + 1
    s = _f(0.0) if kwtop == ktop else h.m(ldh, kwtop, kwtop - 1)
    if kbot == kwtop:
        # 1-by-1 deflation window: not much to do
        sr.set(kwtop, h.m(ldh, kwtop, kwtop))
        si.set(kwtop, 0.0)
        ns = 1
        nd = 0
        if abs(s) <= fmax(smlnum, ulp * abs(h.m(ldh, kwtop, kwtop))):
            ns = 0
            nd = 1
            if kwtop > ktop:
                h.setm(ldh, kwtop, kwtop - 1, 0.0)
        work.set(1, 1.0)
        return ns, nd
    # Convert to spike-triangular form, continuing with the part of the
    # window that converged (INFQR) after a rare QR failure.
    dlacpy(b"U", jw, jw, h.pm(ldh, kwtop, kwtop), ldh, t, ldt)
    dcopy(jw - 1, h.pm(ldh, kwtop + 1, kwtop), ldh + 1, t.pm(ldt, 2, 1), ldt + 1)
    dlaset(b"A", jw, jw, 0.0, 1.0, v, ldv)
    if aqr3 and jw > _HQR_NMIN:
        infqr = dlaqr04(False, True, True, jw, 1, jw, t, ldt, sr.p(kwtop), si.p(kwtop), 1, jw,
                        v, ldv, work, lwork)  # fmt: skip
    else:
        infqr = dlahqr(
            True, True, jw, 1, jw, t, ldt, sr.p(kwtop), si.p(kwtop), 1, jw, v, ldv
        )
    # DTREXC needs a clean margin near the diagonal
    for j in range(1, jw - 2):
        t.setm(ldt, j + 2, j, 0.0)
        t.setm(ldt, j + 3, j, 0.0)
    if jw > 2:
        t.setm(ldt, jw, jw - 2, 0.0)
    # Deflation check
    ns = jw
    ilst = infqr + 1
    info = 0
    while ilst <= ns:
        bulge = False if ns == 1 else t.m(ldt, ns, ns - 1) != 0.0
        if not bulge:
            # Real eigenvalue
            tipmag = abs(t.m(ldt, ns, ns))
            if tipmag == 0.0:
                tipmag = abs(s)
            if abs(s * v.m(ldv, 1, ns)) <= fmax(smlnum, ulp * tipmag):
                ns -= 1
            else:
                # Undeflatable: move it up out of the way.
                _ifst, ilst, info = _dtrexc(True, jw, t, ldt, v, ldv, ns, ilst)
                ilst += 1
        else:
            # Complex conjugate pair
            tipmag = fma(sqrt(abs(t.m(ldt, ns, ns - 1))), sqrt(abs(t.m(ldt, ns - 1, ns))),
                         abs(t.m(ldt, ns, ns)))  # fmt: skip
            if tipmag == 0.0:
                tipmag = abs(s)
            if fmax(abs(s * v.m(ldv, 1, ns)), abs(s * v.m(ldv, 1, ns - 1))) <= fmax(
                smlnum, ulp * tipmag
            ):
                ns -= 2
            else:
                # Undeflatable: move them up out of the way.
                _ifst, ilst, info = _dtrexc(True, jw, t, ldt, v, ldv, ns, ilst)
                ilst += 2
    # Return to Hessenberg form
    if ns == 0:
        s = _f(0.0)
    if ns < jw:
        # Bubble sort of the diagonal blocks of T, which improves accuracy
        # for graded matrices and deals well with exchange failures.
        sorted_ = False
        i = ns + 1
        while not sorted_:
            sorted_ = True
            kend = i - 1
            i = infqr + 1
            k = i + 1 if (i == ns or t.m(ldt, i + 1, i) == 0.0) else i + 2
            while k <= kend:
                if k == i + 1:
                    evi = abs(t.m(ldt, i, i))
                else:
                    evi = fma(sqrt(abs(t.m(ldt, i + 1, i))), sqrt(abs(t.m(ldt, i, i + 1))),
                              abs(t.m(ldt, i, i)))  # fmt: skip
                if k == kend or t.m(ldt, k + 1, k) == 0.0:
                    evk = abs(t.m(ldt, k, k))
                else:
                    evk = fma(sqrt(abs(t.m(ldt, k + 1, k))), sqrt(abs(t.m(ldt, k, k + 1))),
                              abs(t.m(ldt, k, k)))  # fmt: skip
                if evi >= evk:
                    i = k
                else:
                    sorted_ = False
                    _ifst, ilst2, info = _dtrexc(True, jw, t, ldt, v, ldv, i, k)
                    i = ilst2 if info == 0 else k
                k = i + 1 if (i == kend or t.m(ldt, i + 1, i) == 0.0) else i + 2
    # Restore shift/eigenvalue array from T
    i = jw
    while i >= infqr + 1:
        if i == infqr + 1 or t.m(ldt, i, i - 1) == 0.0:
            sr.set(kwtop + i - 1, t.m(ldt, i, i))
            si.set(kwtop + i - 1, 0.0)
            i -= 1
        else:
            _a, _b, _c, _d, rt1r, rt1i, rt2r, rt2i, _cs, _sn = dlanv2(
                t.m(ldt, i - 1, i - 1),
                t.m(ldt, i - 1, i),
                t.m(ldt, i, i - 1),
                t.m(ldt, i, i),
            )
            sr.set(kwtop + i - 2, rt1r)
            si.set(kwtop + i - 2, rt1i)
            sr.set(kwtop + i - 1, rt2r)
            si.set(kwtop + i - 1, rt2i)
            i -= 2
    if ns < jw or s == 0.0:
        if ns > 1 and s != 0.0:
            # Reflect spike back into lower triangle
            dcopy(ns, v, ldv, work, 1)
            _beta, tau = _dlarfg_s(ns, work(1), work.p(2), 1)
            dlaset(b"L", jw - 2, jw - 2, 0.0, 0.0, t.pm(ldt, 3, 1), ldt)
            dlarf1f_left(ns, jw, work, 1, tau, t, ldt, work.p(jw + 1))
            _dlarf1f_right(ns, ns, work, 1, tau, t, ldt, work.p(jw + 1))
            _dlarf1f_right(jw, ns, work, 1, tau, v, ldv, work.p(jw + 1))
            dgehrd(jw, 1, ns, t, ldt, work, work.p(jw + 1), lwork - jw)
        # Copy updated reduced window into place
        if kwtop > 1:
            h.setm(ldh, kwtop, kwtop - 1, s * v.m(ldv, 1, 1))
        dlacpy(b"U", jw, jw, t, ldt, h.pm(ldh, kwtop, kwtop), ldh)
        dcopy(jw - 1, t.pm(ldt, 2, 1), ldt + 1, h.pm(ldh, kwtop + 1, kwtop), ldh + 1)
        # Accumulate orthogonal matrix in order update H and Z, if
        # requested.
        if ns > 1 and s != 0.0:
            _dormhr_rn(jw, ns, 1, ns, t, ldt, work, v, ldv, work.p(jw + 1), lwork - jw)
        # Update vertical slab in H
        ltop = 1 if wantt else ktop
        krow = ltop
        while krow <= kwtop - 1:
            kln = min(nv, kwtop - krow)
            dgemm(b"N", b"N", kln, jw, jw, 1.0, h.pm(ldh, krow, kwtop), ldh, v, ldv, 0.0, wv,
                  ldwv)  # fmt: skip
            dlacpy(b"A", kln, jw, wv, ldwv, h.pm(ldh, krow, kwtop), ldh)
            krow += nv
        # Update horizontal slab in H
        if wantt:
            kcol = kbot + 1
            while kcol <= n:
                kln = min(nh, n - kcol + 1)
                dgemm(b"C", b"N", jw, kln, jw, 1.0, v, ldv, h.pm(ldh, kwtop, kcol), ldh, 0.0,
                      t, ldt)  # fmt: skip
                dlacpy(b"A", jw, kln, t, ldt, h.pm(ldh, kwtop, kcol), ldh)
                kcol += nh
        # Update vertical slab in Z
        if wantz:
            krow = iloz
            while krow <= ihiz:
                kln = min(nv, ihiz - krow + 1)
                dgemm(b"N", b"N", kln, jw, jw, 1.0, z.pm(ldz, krow, kwtop), ldz, v, ldv, 0.0,
                      wv, ldwv)  # fmt: skip
                dlacpy(b"A", kln, jw, wv, ldwv, z.pm(ldz, krow, kwtop), ldz)
                krow += nv
    nd = jw - ns
    ns -= infqr
    work.set(1, _f(lwkopt))
    return ns, nd


def dlaqr04(aqr0, wantt, wantz, n, ilo, ihi, h: F, ldh, wr: F, wi: F, iloz, ihiz, z: F, ldz,
            work: F, lwork) -> int:  # fmt: skip
    """``DLAQR0`` (``aqr0``) or ``DLAQR4``: the eigenvalues of rows and
    columns ``ilo..ihi`` of the Hessenberg ``h`` by small-bulge multishift
    QR with aggressive early deflation. With ``lwork = -1`` only the
    workspace query runs, into ``work(1)``. Returns ``INFO``."""
    wilk1 = 0.75
    wilk2 = -0.4375
    zdum = F(np.zeros(1))
    info = 0
    if n == 0:
        work.set(1, 1.0)
        return info
    if n <= _HQR_NTINY:
        # Tiny matrices must use DLAHQR.
        lwkopt = 1
        if lwork != -1:
            info = dlahqr(wantt, wantz, n, ilo, ihi, h, ldh, wr, wi, iloz, ihiz, z, ldz)
        work.set(1, _f(lwkopt))
        return info
    # NWR = recommended deflation window size.
    nwr = _iparmq_nw(ihi - ilo + 1)
    nwr = max(2, nwr)
    nwr = min(ihi - ilo + 1, (n - 1) // 3, nwr)
    # NSR = recommended number of simultaneous shifts.
    nsr = _iparmq_ns(ihi - ilo + 1)
    nsr = min(nsr, (n - 3) // 6, ihi - ilo)
    nsr = max(2, nsr - nsr % 2)
    # Workspace query call to DLAQR3
    _dlaqr23(aqr0, wantt, wantz, n, ilo, ihi, nwr + 1, h, ldh, iloz, ihiz, z, ldz, wr, wi, h,
             ldh, n, h, ldh, n, h, ldh, work, -1)  # fmt: skip
    # Optimal workspace = MAX(DLAQR5, DLAQR3)
    lwkopt = max(3 * nsr // 2, int(work(1)))
    if lwork == -1:
        work.set(1, _f(lwkopt))
        return info
    nmin = max(_HQR_NTINY, _HQR_NMIN)
    nibble = max(0, _HQR_NIBBLE)
    kacc22 = min(max(0, _iparmq_kacc22(ihi - ilo + 1)), 2)
    # NWMAX = the largest possible deflation window for which there is
    # sufficient workspace.
    nwmax = min((n - 1) // 3, lwork // 2)
    nw = nwmax
    # NSMAX = the largest number of simultaneous shifts for which there is
    # sufficient workspace.
    nsmax = min((n - 3) // 6, 2 * lwork // 3)
    nsmax -= nsmax % 2
    ndfl = 1
    itmax = max(30, 2 * _HQR_KEXSH) * max(10, ihi - ilo + 1)
    kbot = ihi
    ndec = -1
    done = False
    ls = 0
    ld = 0
    for _it in range(1, itmax + 1):
        # Done when KBOT falls below ILO
        if kbot < ilo:
            done = True
            break
        # Locate active block
        k = kbot
        while k >= ilo + 1:
            if h.m(ldh, k, k - 1) == 0.0:
                break
            k -= 1
        if k < ilo + 1:
            k = ilo
        ktop = k
        # Select deflation window size: nibble the whole active block if
        # possible and advisable, else MIN(NWR,NWMAX) or MIN(NWR+1,NWMAX)
        # by the smaller subdiagonal entry; after KEXNW iterations without
        # a deflation, grow the window to the maximum and then shrink it.
        nh = kbot - ktop + 1
        nwupbd = min(nh, nwmax)
        if ndfl < _HQR_KEXNW:
            nw = min(nwupbd, nwr)
        else:
            nw = min(nwupbd, 2 * nw)
        if nw < nwmax:
            if nw >= nh - 1:
                nw = nh
            else:
                kwtop = kbot - nw + 1
                if abs(h.m(ldh, kwtop, kwtop - 1)) > abs(
                    h.m(ldh, kwtop - 1, kwtop - 2)
                ):
                    nw += 1
        if ndfl < _HQR_KEXNW:
            ndec = -1
        elif ndec >= 0 or nw >= nwupbd:
            ndec += 1
            if nw - ndec < 2:
                ndec = 0
            nw -= ndec
        # Aggressive early deflation, the workspace under the subdiagonal
        # split into V (lower left), a horizontal and a vertical array.
        kv = n - nw + 1
        kt = nw + 1
        nho = (n - nw - 1) - kt + 1
        kwv = nw + 2
        nve = (n - nw) - kwv + 1
        ls, ld = _dlaqr23(aqr0, wantt, wantz, n, ktop, kbot, nw, h, ldh, iloz, ihiz, z, ldz,
                          wr, wi, h.pm(ldh, kv, 1), ldh, nho, h.pm(ldh, kv, kt), ldh, nve,
                          h.pm(ldh, kwv, 1), ldh, work, lwork)  # fmt: skip
        # Adjust KBOT accounting for new deflations.
        kbot -= ld
        # KS points to the shifts.
        ks = kbot - ls + 1
        # Skip the QR sweep when many eigenvalues have just deflated or
        # the remaining active block is small.
        if (ld == 0) or (
            (100 * ld <= nw * nibble) and (kbot - ktop + 1 > min(nmin, nwmax))
        ):
            # NS = nominal number of simultaneous shifts.
            ns = min(nsmax, nsr, max(2, kbot - ktop))
            ns -= ns % 2
            if ndfl % _HQR_KEXSH == 0:
                # Exceptional shifts.
                ks = kbot - ns + 1
                i = kbot
                while i >= max(ks + 1, ktop + 2):
                    ss = abs(h.m(ldh, i, i - 1)) + abs(h.m(ldh, i - 1, i - 2))
                    aa = fma(ss, wilk1, h.m(ldh, i, i))
                    bb = ss
                    cc = wilk2 * ss
                    dd = aa
                    _a, _b, _c, _d, rt1r, rt1i, rt2r, rt2i, _cs, _sn = dlanv2(
                        aa, bb, cc, dd
                    )
                    wr.set(i - 1, rt1r)
                    wi.set(i - 1, rt1i)
                    wr.set(i, rt2r)
                    wi.set(i, rt2i)
                    i -= 2
                if ks == ktop:
                    wr.set(ks + 1, h.m(ldh, ks + 1, ks + 1))
                    wi.set(ks + 1, 0.0)
                    wr.set(ks, wr(ks + 1))
                    wi.set(ks, wi(ks + 1))
            else:
                # Got NS/2 or fewer shifts? Use DLAQR4 or DLAHQR on a
                # trailing principal submatrix to get more.
                if kbot - ks + 1 <= ns // 2:
                    ks = kbot - ns + 1
                    kt = n - ns + 1
                    dlacpy(b"A", ns, ns, h.pm(ldh, ks, ks), ldh, h.pm(ldh, kt, 1), ldh)
                    if aqr0 and ns > nmin:
                        inf = dlaqr04(False, False, False, ns, 1, ns, h.pm(ldh, kt, 1), ldh,
                                      wr.p(ks), wi.p(ks), 1, 1, zdum, 1, work, lwork)  # fmt: skip
                    else:
                        inf = dlahqr(False, False, ns, 1, ns, h.pm(ldh, kt, 1), ldh, wr.p(ks),
                                     wi.p(ks), 1, 1, zdum, 1)  # fmt: skip
                    ks += inf
                    # In case of a rare QR failure use eigenvalues of the
                    # trailing 2-by-2 principal submatrix.
                    if ks >= kbot:
                        _a, _b, _c, _d, rt1r, rt1i, rt2r, rt2i, _cs, _sn = dlanv2(
                            h.m(ldh, kbot - 1, kbot - 1), h.m(ldh, kbot - 1, kbot),
                            h.m(ldh, kbot, kbot - 1), h.m(ldh, kbot, kbot)
                        )  # fmt: skip
                        wr.set(kbot - 1, rt1r)
                        wi.set(kbot - 1, rt1i)
                        wr.set(kbot, rt2r)
                        wi.set(kbot, rt2i)
                        ks = kbot - 1
                if kbot - ks + 1 > ns:
                    # Sort the shifts; bubble sort keeps complex conjugate
                    # pairs together.
                    sorted_ = False
                    k = kbot
                    while k >= ks + 1:
                        if sorted_:
                            break
                        sorted_ = True
                        for i in range(ks, k):
                            if abs(wr(i)) + abs(wi(i)) < abs(wr(i + 1)) + abs(
                                wi(i + 1)
                            ):
                                sorted_ = False
                                swap = wr(i)
                                wr.set(i, wr(i + 1))
                                wr.set(i + 1, swap)
                                swap = wi(i)
                                wi.set(i, wi(i + 1))
                                wi.set(i + 1, swap)
                        k -= 1
                # Shuffle shifts into pairs of real shifts and pairs of
                # complex conjugate shifts.
                i = kbot
                while i >= ks + 2:
                    if wi(i) != -wi(i - 1):
                        swap = wr(i)
                        wr.set(i, wr(i - 1))
                        wr.set(i - 1, wr(i - 2))
                        wr.set(i - 2, swap)
                        swap = wi(i)
                        wi.set(i, wi(i - 1))
                        wi.set(i - 1, wi(i - 2))
                        wi.set(i - 2, swap)
                    i -= 2
            # If there are only two shifts and both are real, then use only
            # one.
            if kbot - ks + 1 == 2 and wi(kbot) == 0.0:
                if abs(wr(kbot) - h.m(ldh, kbot, kbot)) < abs(
                    wr(kbot - 1) - h.m(ldh, kbot, kbot)
                ):
                    wr.set(kbot - 1, wr(kbot))
                else:
                    wr.set(kbot, wr(kbot - 1))
            # Use up to NS of the smallest magnitude shifts.
            ns = min(ns, kbot - ks + 1)
            ns -= ns % 2
            ks = kbot - ns + 1
            # Small-bulge multi-shift QR sweep, the workspace under the
            # subdiagonal split into U (lower left), WH and WV.
            kdu = 2 * ns
            ku = n - kdu + 1
            kwh = kdu + 1
            nho = (n - kdu + 1 - 4) - (kdu + 1) + 1
            kwv = kdu + 4
            nve = n - kdu - kwv + 1
            _dlaqr5(wantt, wantz, kacc22, n, ktop, kbot, ns, wr.p(ks), wi.p(ks), h, ldh, iloz,
                    ihiz, z, ldz, work, 3, h.pm(ldh, ku, 1), ldh, nve, h.pm(ldh, kwv, 1), ldh,
                    nho, h.pm(ldh, ku, kwh), ldh)  # fmt: skip
        # Note progress (or the lack of it).
        if ld > 0:
            ndfl = 1
        else:
            ndfl += 1
    if not done:
        # Iteration limit exceeded.
        info = kbot
    work.set(1, _f(lwkopt))
    return info


def dhseqr_en(n, ilo, ihi, h: F, ldh, wr: F, wi: F, work: F, lwork) -> int:
    """``DHSEQR('E', 'N', ...)``: the eigenvalues of the Hessenberg ``h``
    (triangular outside rows and columns ``ilo..ihi``). With ``lwork =
    -1`` only the workspace query runs, into ``work(1)``. Returns
    ``INFO``."""
    wantt = False
    wantz = False
    z = F(np.zeros(1))
    ldz = 1
    work.set(1, _f(max(1, n)))
    info = 0
    if n == 0:
        return info
    if lwork == -1:
        info = dlaqr04(True, wantt, wantz, n, ilo, ihi, h, ldh, wr, wi, ilo, ihi, z, ldz,
                       work, lwork)  # fmt: skip
        work.set(1, fmax(_f(max(1, n)), work(1)))
        return info
    # copy eigenvalues isolated by DGEBAL
    for i in range(1, ilo):
        wr.set(i, h.m(ldh, i, i))
        wi.set(i, 0.0)
    for i in range(ihi + 1, n + 1):
        wr.set(i, h.m(ldh, i, i))
        wi.set(i, 0.0)
    if ilo == ihi:
        wr.set(ilo, h.m(ldh, ilo, ilo))
        wi.set(ilo, 0.0)
        return info
    nmin = max(_HQR_NTINY, _HQR_NMIN)
    if n > nmin:
        info = dlaqr04(True, wantt, wantz, n, ilo, ihi, h, ldh, wr, wi, ilo, ihi, z, ldz,
                       work, lwork)  # fmt: skip
    else:
        info = dlahqr(wantt, wantz, n, ilo, ihi, h, ldh, wr, wi, ilo, ihi, z, ldz)
        if info > 0:
            # A rare DLAHQR failure: DLAQR0 sometimes succeeds.
            kbot = info
            if n >= _HQR_NL:
                info = dlaqr04(True, wantt, wantz, n, ilo, kbot, h, ldh, wr, wi, ilo, ihi, z,
                               ldz, work, lwork)  # fmt: skip
            else:
                # Tiny matrices are copied into a larger array first.
                hl = F(aligned(_HQR_NL * _HQR_NL))
                workl = F(aligned(_HQR_NL))
                dlacpy(b"A", n, n, h, ldh, hl, _HQR_NL)
                hl.setm(_HQR_NL, n + 1, n, 0.0)
                dlaset(
                    b"A",
                    _HQR_NL,
                    _HQR_NL - n,
                    0.0,
                    0.0,
                    hl.pm(_HQR_NL, 1, n + 1),
                    _HQR_NL,
                )
                info = dlaqr04(True, wantt, wantz, _HQR_NL, ilo, kbot, hl, _HQR_NL, wr, wi, ilo,
                               ihi, z, ldz, workl, _HQR_NL)  # fmt: skip
                if wantt or info != 0:
                    dlacpy(b"A", n, n, hl, _HQR_NL, h, ldh)
    if (wantt or info != 0) and n > 2:
        dlaset(b"L", n - 2, n - 2, 0.0, 0.0, h.pm(ldh, 3, 1), ldh)
    work.set(1, fmax(_f(max(1, n)), work(1)))
    return info


def _dormhr_rn_lwork(m) -> int:
    return max(m, 1) * _ORMQR_NB


def _dorm2r_rn(m, n, k, a: F, lda, tau: F, c: F, ldc, work: F) -> None:
    """``DORM2R`` with ``SIDE = 'R'``, ``TRANS = 'N'``: ``C := C Q``."""
    if m == 0 or n == 0 or k == 0:
        return
    for i in range(1, k + 1):
        _dlarf1f_right(
            m, n - i + 1, a.pm(lda, i, i), 1, tau(i), c.pm(ldc, 1, i), ldc, work
        )


def _dlarfb_rnfc(m, n, k, v: F, ldv, t: F, ldt, c: F, ldc, work: F, ldwork) -> None:
    """``DLARFB`` with ``SIDE = 'R'``, ``TRANS = 'N'``, ``DIRECT = 'F'``,
    ``STOREV = 'C'``: ``C := C H``."""
    if m <= 0 or n <= 0:
        return
    for j in range(1, k + 1):
        dcopy(m, c.pm(ldc, 1, j), 1, work.pm(ldwork, 1, j), 1)
    dtrmm(b"R", b"L", b"N", b"U", m, k, 1.0, v, ldv, work, ldwork)
    if n > k:
        dgemm(b"N", b"N", m, k, n - k, 1.0, c.pm(ldc, 1, k + 1), ldc, v.pm(ldv, k + 1, 1), ldv,
              1.0, work, ldwork)  # fmt: skip
    dtrmm(b"R", b"U", b"N", b"N", m, k, 1.0, t, ldt, work, ldwork)
    if n > k:
        dgemm(b"N", b"T", m, n - k, k, -1.0, work, ldwork, v.pm(ldv, k + 1, 1), ldv, 1.0,
              c.pm(ldc, 1, k + 1), ldc)  # fmt: skip
    dtrmm(b"R", b"L", b"T", b"U", m, k, 1.0, v, ldv, work, ldwork)
    for j in range(1, k + 1):
        for i in range(1, m + 1):
            c.setm(ldc, i, j, c.m(ldc, i, j) - work.m(ldwork, i, j))


def _dormqr_rn(m, n, k, a: F, lda, tau: F, c: F, ldc, work: F, lwork) -> None:
    """``DORMQR`` with ``SIDE = 'R'``, ``TRANS = 'N'``: ``C := C Q``,
    blocked unless the workspace is short."""
    nw = max(1, m)
    nb = min(_NBMAX, _ORMQR_NB)
    lwkopt = nw * nb + _TSIZE
    if m == 0 or n == 0 or k == 0:
        return
    nbmin = 2
    ldwork = nw
    if nb > 1 and nb < k and lwork < lwkopt:
        nb = _idiv(lwork - _TSIZE, ldwork)
        nbmin = max(2, _ORMQR_NBMIN)
    if nb < nbmin or nb >= k:
        _dorm2r_rn(m, n, k, a, lda, tau, c, ldc, work)
        return
    iwt = 1 + nw * nb
    i = 1
    while i <= k:
        ib = min(nb, k - i + 1)
        dlarft_fc(n - i + 1, ib, a.pm(lda, i, i), lda, tau.p(i), work.p(iwt), _LDT)
        _dlarfb_rnfc(m, n - i + 1, ib, a.pm(lda, i, i), lda, work.p(iwt), _LDT,
                     c.pm(ldc, 1, i), ldc, work, ldwork)  # fmt: skip
        i += nb


def _dormhr_rn(m, n, ilo, ihi, a: F, lda, tau: F, c: F, ldc, work: F, lwork) -> None:
    """``DORMHR`` with ``SIDE = 'R'``, ``TRANS = 'N'``: ``C := C Q`` for the
    ``Q`` of ``DGEHRD``."""
    nh = ihi - ilo
    if m == 0 or n == 0 or nh == 0:
        return
    _dormqr_rn(m, nh, nh, a.pm(lda, ilo + 1, ilo), lda, tau.p(ilo), c.pm(ldc, 1, ilo + 1), ldc,
               work, lwork)  # fmt: skip


def _dgebal_b(n, a: F, lda, scale: F):
    """``DGEBAL('B')``: permutes and scales ``a`` to isolate eigenvalues and
    balance the row and column norms. Returns ``(ilo, ihi, INFO)``; ``INFO``
    is -3 when a norm is NaN."""
    sclfac = 2.0
    factor = 0.95
    if n == 0:
        return 1, 0, 0
    k = 1
    l = n
    # Search for rows isolating an eigenvalue and push them down.
    noconv = True
    while noconv:
        noconv = False
        ltrip = l
        for i in range(ltrip, 0, -1):
            canswap = True
            for j in range(1, l + 1):
                if i != j and a.m(lda, i, j) != 0.0:
                    canswap = False
                    break
            if canswap:
                scale.set(l, _f(i))
                if i != l:
                    dswap(l, a.pm(lda, 1, i), 1, a.pm(lda, 1, l), 1)
                    dswap(n - k + 1, a.pm(lda, i, k), lda, a.pm(lda, l, k), lda)
                noconv = True
                if l == 1:
                    return 1, 1, 0
                l -= 1
    # Search for columns isolating an eigenvalue and push them left.
    noconv = True
    while noconv:
        noconv = False
        kstart, ltrip = k, l
        for j in range(kstart, ltrip + 1):
            canswap = True
            for i in range(k, l + 1):
                if i != j and a.m(lda, i, j) != 0.0:
                    canswap = False
                    break
            if canswap:
                scale.set(k, _f(j))
                if j != k:
                    dswap(l, a.pm(lda, 1, j), 1, a.pm(lda, 1, k), 1)
                    dswap(n - k + 1, a.pm(lda, j, k), lda, a.pm(lda, k, k), lda)
                noconv = True
                k += 1
    for i in range(k, l + 1):
        scale.set(i, 1.0)
    # Balance the submatrix in rows K to L.
    sfmin1 = SAFMIN / PREC
    sfmax1 = 1.0 / sfmin1
    sfmin2 = sfmin1 * sclfac
    sfmax2 = 1.0 / sfmin2
    noconv = True
    while noconv:
        noconv = False
        for i in range(k, l + 1):
            c = dnrm2(l - k + 1, a.pm(lda, k, i), 1)
            r = dnrm2(l - k + 1, a.pm(lda, i, k), lda)
            ica = idamax(l, a.pm(lda, 1, i), 1)
            ca = abs(a.m(lda, ica, i))
            ira = idamax(n - k + 1, a.pm(lda, i, k), lda)
            ra = abs(a.m(lda, i, ira + k - 1))
            # Guard against zero C or R due to underflow.
            if c == 0.0 or r == 0.0:
                continue
            # Exit if NaN to avoid infinite loop
            if math.isnan(c + ca + r + ra):
                return k, l, -3
            g = r / sclfac
            f = _f(1.0)
            s = c + r
            while (
                c < g
                and fmax(fmax(f, c), ca) < sfmax2
                and fmin(fmin(r, g), ra) > sfmin2
            ):
                f = f * sclfac
                c = c * sclfac
                ca = ca * sclfac
                r = r / sclfac
                g = g / sclfac
                ra = ra / sclfac
            g = c / sclfac
            while (
                g >= r
                and fmax(r, ra) < sfmax2
                and fmin(fmin(fmin(f, c), g), ca) > sfmin2
            ):
                f = f / sclfac
                c = c / sclfac
                g = g / sclfac
                ca = ca / sclfac
                r = r * sclfac
                ra = ra * sclfac
            # Now balance.
            if (c + r) >= factor * s:
                continue
            if f < 1.0 and scale(i) < 1.0 and f * scale(i) <= sfmin1:
                continue
            if f > 1.0 and scale(i) > 1.0 and scale(i) >= sfmax1 / f:
                continue
            g = 1.0 / f
            scale.set(i, scale(i) * f)
            noconv = True
            dscal(n - k + 1, g, a.pm(lda, i, k), lda)
            dscal(l, f, a.pm(lda, 1, i), 1)
    return k, l, 0


def _dgehd2(n, ilo, ihi, a: F, lda, tau: F, work: F) -> None:
    """``DGEHD2``: unblocked reduction to upper Hessenberg form."""
    for i in range(ilo, ihi):
        tau.set(i, dlarfg(ihi - i, a.pm(lda, i + 1, i), a.pm(lda, min(i + 2, n), i), 1))
        _dlarf1f_right(ihi, ihi - i, a.pm(lda, i + 1, i), 1, tau(i), a.pm(lda, 1, i + 1), lda,
                       work)  # fmt: skip
        dlarf1f_left(ihi - i, n - i, a.pm(lda, i + 1, i), 1, tau(i), a.pm(lda, i + 1, i + 1),
                     lda, work)  # fmt: skip


def _dlahr2(n, k, nb, a: F, lda, tau: F, t: F, ldt, y: F, ldy) -> None:
    """``DLAHR2``: reduces the first ``nb`` columns of ``a`` below the
    ``k``-th subdiagonal, returning ``T`` and ``Y = A V T``."""
    if n <= 1:
        return
    ei = _f(0.0)
    for i in range(1, nb + 1):
        if i > 1:
            # Update A(K+1:N,I): the I-th column of A - Y * V**T, then
            # I - V * T**T * V**T from the left with the last column of T
            # as workspace.
            dgemv(b"N", n - k, i - 1, -1.0, y.pm(ldy, k + 1, 1), ldy, a.pm(lda, k + i - 1, 1), lda,
                  1.0, a.pm(lda, k + 1, i), 1)  # fmt: skip
            dcopy(i - 1, a.pm(lda, k + 1, i), 1, t.pm(ldt, 1, nb), 1)
            dtrmv(
                b"L", b"T", b"U", i - 1, a.pm(lda, k + 1, 1), lda, t.pm(ldt, 1, nb), 1
            )
            dgemv(b"T", n - k - i + 1, i - 1, 1.0, a.pm(lda, k + i, 1), lda, a.pm(lda, k + i, i),
                  1, 1.0, t.pm(ldt, 1, nb), 1)  # fmt: skip
            dtrmv(b"U", b"T", b"N", i - 1, t, ldt, t.pm(ldt, 1, nb), 1)
            dgemv(b"N", n - k - i + 1, i - 1, -1.0, a.pm(lda, k + i, 1), lda, t.pm(ldt, 1, nb), 1,
                  1.0, a.pm(lda, k + i, i), 1)  # fmt: skip
            dtrmv(
                b"L", b"N", b"U", i - 1, a.pm(lda, k + 1, 1), lda, t.pm(ldt, 1, nb), 1
            )
            daxpy(i - 1, -1.0, t.pm(ldt, 1, nb), 1, a.pm(lda, k + 1, i), 1)
            a.setm(lda, k + i - 1, i - 1, ei)
        # Generate the elementary reflector H(I) to annihilate A(K+I+1:N,I)
        tau.set(
            i,
            dlarfg(
                n - k - i + 1, a.pm(lda, k + i, i), a.pm(lda, min(k + i + 1, n), i), 1
            ),
        )
        ei = a.m(lda, k + i, i)
        a.setm(lda, k + i, i, 1.0)
        # Compute Y(K+1:N,I)
        dgemv(b"N", n - k, n - k - i + 1, 1.0, a.pm(lda, k + 1, i + 1), lda, a.pm(lda, k + i, i),
              1, 0.0, y.pm(ldy, k + 1, i), 1)  # fmt: skip
        dgemv(b"T", n - k - i + 1, i - 1, 1.0, a.pm(lda, k + i, 1), lda, a.pm(lda, k + i, i), 1,
              0.0, t.pm(ldt, 1, i), 1)  # fmt: skip
        dgemv(b"N", n - k, i - 1, -1.0, y.pm(ldy, k + 1, 1), ldy, t.pm(ldt, 1, i), 1, 1.0,
              y.pm(ldy, k + 1, i), 1)  # fmt: skip
        dscal(n - k, tau(i), y.pm(ldy, k + 1, i), 1)
        # Compute T(1:I,I)
        dscal(i - 1, -tau(i), t.pm(ldt, 1, i), 1)
        dtrmv(b"U", b"N", b"N", i - 1, t, ldt, t.pm(ldt, 1, i), 1)
        t.setm(ldt, i, i, tau(i))
    a.setm(lda, k + nb, nb, ei)
    # Compute Y(1:K,1:NB)
    dlacpy(b"A", k, nb, a.pm(lda, 1, 2), lda, y, ldy)
    dtrmm(b"R", b"L", b"N", b"U", k, nb, 1.0, a.pm(lda, k + 1, 1), lda, y, ldy)
    if n > k + nb:
        dgemm(b"N", b"N", k, nb, n - k - nb, 1.0, a.pm(lda, 1, 2 + nb), lda,
              a.pm(lda, k + 1 + nb, 1), lda, 1.0, y, ldy)  # fmt: skip
    dtrmm(b"R", b"U", b"N", b"N", k, nb, 1.0, t, ldt, y, ldy)


def dgehrd(n, ilo, ihi, a: F, lda, tau: F, work: F, lwork) -> None:
    """``DGEHRD``: reduction of rows and columns ``ilo..ihi`` of ``a`` to
    upper Hessenberg form, blocked by ``DLAHR2`` past ``NX`` columns when
    the workspace allows. With ``lwork = -1`` only the workspace query
    runs, into ``work(1)``."""
    nh = ihi - ilo + 1
    lwkopt = 1 if nh <= 1 else n * min(_NBMAX, _GEHRD_NB) + _TSIZE
    work.set(1, _f(lwkopt))
    if lwork == -1:
        return
    for i in range(1, ilo):
        tau.set(i, 0.0)
    for i in range(max(1, ihi), n):
        tau.set(i, 0.0)
    if nh <= 1:
        work.set(1, 1.0)
        return
    nb = min(_NBMAX, _GEHRD_NB)
    nbmin = 2
    nx = 0
    if nb > 1 and nb < nh:
        nx = max(nb, _GEHRD_NX)
        if nx < nh and lwork < lwkopt:
            nbmin = max(2, _GEHRD_NBMIN)
            if lwork >= n * nbmin + _TSIZE:
                nb = _idiv(lwork - _TSIZE, n)
            else:
                nb = 1
    ldwork = n
    if nb < nbmin or nb >= nh:
        i = ilo
    else:
        iwt = 1 + n * nb
        i = ilo
        while i <= ihi - 1 - nx:
            ib = min(nb, ihi - i)
            _dlahr2(
                ihi,
                i,
                ib,
                a.pm(lda, 1, i),
                lda,
                tau.p(i),
                work.p(iwt),
                _LDT,
                work,
                ldwork,
            )
            ei = a.m(lda, i + ib, i + ib - 1)
            a.setm(lda, i + ib, i + ib - 1, 1.0)
            dgemm(b"N", b"T", ihi, ihi - i - ib + 1, ib, -1.0, work, ldwork,
                  a.pm(lda, i + ib, i), lda, 1.0, a.pm(lda, 1, i + ib), lda)  # fmt: skip
            a.setm(lda, i + ib, i + ib - 1, ei)
            dtrmm(
                b"R",
                b"L",
                b"T",
                b"U",
                i,
                ib - 1,
                1.0,
                a.pm(lda, i + 1, i),
                lda,
                work,
                ldwork,
            )
            for j in range(ib - 1):
                daxpy(i, -1.0, work.p(ldwork * j + 1), 1, a.pm(lda, 1, i + j + 1), 1)
            dlarfb_lfc(b"T", ihi - i, n - i - ib + 1, ib, a.pm(lda, i + 1, i), lda,
                       work.p(iwt), _LDT, a.pm(lda, i + 1, i + ib), lda, work, ldwork)  # fmt: skip
            i += nb
    _dgehd2(n, i, ihi, a, lda, tau, work)
    work.set(1, _f(lwkopt))


def dgeev_nn(n, a: F, lda, wr: F, wi: F, work: F, lwork) -> int:
    """``DGEEV('N', 'N', ...)``: the eigenvalues of ``a`` (overwritten)
    into ``wr``, ``wi``. With ``lwork = -1`` only the workspace query runs,
    into ``work(1)``. Returns ``INFO``: 0; ``i > 0`` when the QR algorithm
    failed and only ``wr(i+1:n)``, ``wi(i+1:n)`` converged; -3 when
    ``DGEBAL`` met a NaN norm."""
    if n == 0:
        work.set(1, 1.0)
        return 0
    maxwrk = 2 * n + n * _GEHRD_NB
    minwrk = 3 * n
    dhseqr_en(n, 1, n, a, lda, wr, wi, work, -1)
    hswork = int(work(1))
    maxwrk = max(maxwrk, n + 1, n + hswork)
    maxwrk = max(maxwrk, minwrk)
    work.set(1, _f(maxwrk))
    if lwork == -1:
        return 0
    eps = PREC
    smlnum = sqrt(SAFMIN) / eps
    bignum = 1.0 / smlnum
    # Scale A if max element outside range [SMLNUM,BIGNUM]
    anrm = _dlange_m(n, n, a, lda)
    scalea = False
    cscale = _f(0.0)
    if anrm > 0.0 and anrm < smlnum:
        scalea = True
        cscale = smlnum
    elif anrm > bignum:
        scalea = True
        cscale = bignum
    if scalea:
        dlascl_g(anrm, cscale, n, n, a, lda)
    # Balance the matrix
    ibal = 1
    ilo, ihi, ierr = _dgebal_b(n, a, lda, work.p(ibal))
    if ierr != 0:
        return ierr
    # Reduce to upper Hessenberg form
    itau = ibal + n
    iwrk = itau + n
    dgehrd(n, ilo, ihi, a, lda, work.p(itau), work.p(iwrk), lwork - iwrk + 1)
    # Compute eigenvalues only
    iwrk = itau
    info = dhseqr_en(n, ilo, ihi, a, lda, wr, wi, work.p(iwrk), lwork - iwrk + 1)
    # Undo scaling if necessary
    if scalea:
        dlascl_g(cscale, anrm, n - info, 1, wr.p(info + 1), max(n - info, 1))
        dlascl_g(cscale, anrm, n - info, 1, wi.p(info + 1), max(n - info, 1))
        if info > 0:
            dlascl_g(cscale, anrm, ilo - 1, 1, wr, n)
            dlascl_g(cscale, anrm, ilo - 1, 1, wi, n)
    return info


def r_dgeev_nn(at):
    """The twin of ``hea._rs.r_dgeev_nn``: ``DGEEV('N', 'N')`` with the
    workspace its query returns, as ``La_rg`` calls it: the copy of the
    matrix, ``wR``, ``wI`` and the workspace where ``R_alloc`` puts them.
    ``at`` holds the columns of the matrix as its rows. Returns ``(wr, wi,
    info)``."""
    at = np.asarray(at, dtype=float)
    n = at.shape[0]
    if at.ndim != 2 or at.shape[1] != n:
        raise ValueError("r_dgeev_nn: the matrix must be square")
    x = r_vec(n * n + 1)
    for j in range(n):
        x[j * n : j * n + n] = at[j]
    wr = r_vec(n + 1)
    wi = r_vec(n + 1)
    ld = max(n, 1)
    tmp = np.zeros(1)
    with np.errstate(all="ignore"):
        info = dgeev_nn(n, F(x), ld, F(wr), F(wi), F(tmp), -1)
        if info == 0:
            lwork = int(tmp[0])
            work = r_vec(max(lwork, 0) + 1)
            info = dgeev_nn(n, F(x), ld, F(wr), F(wi), F(work), lwork)
    return wr[:n].copy(), wi[:n].copy(), int(info)

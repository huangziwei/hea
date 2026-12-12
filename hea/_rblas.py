"""The BLAS routines R calls, reached the way R's build reaches them.

R calls the Fortran BLAS (``F77_CALL(dgemm)`` and the rest) of the library
it links. Where that is Apple's Accelerate (``hea._dispatch.ACCELERATE``),
R's vecLib BLAS forwards to Accelerate's Fortran interface, the ``name_``
symbols, which the Rust extension links too. SciPy's Accelerate build calls
a second interface of the same library, and the two round some products
differently: ``dgemm`` over a long inner dimension, in every transposition.
Elsewhere both names reach the one BLAS SciPy is built against, through the
pointers SciPy's ``cython_blas`` exports.

The functions below take the arguments of ``scipy.linalg.blas``'s wrappers
of the same name, for the subset the ports use, with the same copy rules: a
matrix operand that is not Fortran-contiguous float64 and a vector operand
that is not contiguous float64 are copied, an output (``c``, ``y``, ``b``,
``x``) is a copy of the one passed unless it is ``daxpy``'s ``y``, which is
updated in place when it is a writeable contiguous float64 array. An
operand that is not copied is handed to the BLAS where it lies, since
Accelerate's ``ddot`` rounds by its operands' addresses.

A leaf module: it imports nothing from hea but :mod:`hea._dispatch`.
"""

from __future__ import annotations

import ctypes

import numpy as np

from ._dispatch import ACCELERATE

__all__ = [
    "blas_fn",
    "daxpy",
    "ddot",
    "dgemm",
    "dgemv",
    "dnrm2",
    "dsymv",
    "dsyrk",
    "dtrmm",
    "dtrmv",
    "dtrsm",
]

_P = ctypes.c_void_p
_ACCELERATE_PATH = "/System/Library/Frameworks/Accelerate.framework/Accelerate"


def blas_fn(name: str, restype, *argtypes):
    """The BLAS routine ``name`` as R calls it, as a ctypes function taking
    Fortran's by-reference arguments: Accelerate's ``name_`` where the BLAS
    is Accelerate, else the pointer in SciPy's ``cython_blas`` capsule."""
    if ACCELERATE:
        fn = getattr(ctypes.CDLL(_ACCELERATE_PATH), name + "_")
        fn.restype = restype
        fn.argtypes = list(argtypes)
        return fn
    from scipy.linalg import cython_blas

    cap = cython_blas.__pyx_capi__[name]
    get_name = ctypes.pythonapi.PyCapsule_GetName
    get_name.restype = ctypes.c_char_p
    get_name.argtypes = [ctypes.py_object]
    get_ptr = ctypes.pythonapi.PyCapsule_GetPointer
    get_ptr.restype = ctypes.c_void_p
    get_ptr.argtypes = [ctypes.py_object, ctypes.c_char_p]
    return ctypes.CFUNCTYPE(restype, *argtypes)(get_ptr(cap, get_name(cap)))


_dgemm = blas_fn("dgemm", None, _P, _P, _P, _P, _P, _P, _P, _P, _P, _P, _P, _P, _P)
_dgemv = blas_fn("dgemv", None, _P, _P, _P, _P, _P, _P, _P, _P, _P, _P, _P)
_dsyrk = blas_fn("dsyrk", None, _P, _P, _P, _P, _P, _P, _P, _P, _P, _P)
_dsymv = blas_fn("dsymv", None, _P, _P, _P, _P, _P, _P, _P, _P, _P, _P)
_dtrsm = blas_fn("dtrsm", None, _P, _P, _P, _P, _P, _P, _P, _P, _P, _P, _P)
_dtrmm = blas_fn("dtrmm", None, _P, _P, _P, _P, _P, _P, _P, _P, _P, _P, _P)
_dtrmv = blas_fn("dtrmv", None, _P, _P, _P, _P, _P, _P, _P, _P)
_ddot = blas_fn("ddot", ctypes.c_double, _P, _P, _P, _P, _P)
_daxpy = blas_fn("daxpy", None, _P, _P, _P, _P, _P, _P)
_dnrm2 = blas_fn("dnrm2", ctypes.c_double, _P, _P, _P)

_ONE = ctypes.c_int(1)


def _i(v: int):
    return ctypes.byref(ctypes.c_int(int(v)))


def _d(v: float):
    return ctypes.byref(ctypes.c_double(float(v)))


def _ch(flag: bool, yes: bytes, no: bytes):
    return ctypes.c_char_p(yes if flag else no)


def _mat(a) -> np.ndarray:
    """``a`` as a Fortran-contiguous float64 matrix, copied only if it is
    not one already."""
    a = np.asarray(a, dtype=np.float64, order="F")
    if a.ndim != 2:
        raise ValueError("the BLAS matrix operand must be 2-D")
    return a


def _vec(x) -> np.ndarray:
    """``x`` as a contiguous float64 vector, copied only if it is not one
    already."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1:
        x = x.ravel()
    return np.ascontiguousarray(x)


def _out_mat(c, shape) -> np.ndarray:
    if c is None:
        return np.zeros(shape, order="F")
    out = np.array(c, dtype=np.float64, order="F", copy=True)
    if out.shape != shape:
        raise ValueError(f"c has shape {out.shape}, expected {shape}")
    return out


def _out_vec(y, n: int) -> np.ndarray:
    if y is None:
        return np.zeros(n)
    out = np.array(y, dtype=np.float64, copy=True).ravel()
    if out.size != n:
        raise ValueError(f"y has length {out.size}, expected {n}")
    return out


def _ptr(a: np.ndarray):
    return ctypes.c_void_p(a.ctypes.data)


def _ld(a: np.ndarray) -> int:
    return max(1, a.shape[0])


def dgemm(alpha, a, b, beta=0.0, c=None, trans_a=0, trans_b=0):
    """``alpha*op(a) @ op(b) + beta*c``."""
    a = _mat(a)
    b = _mat(b)
    m, k = (a.shape[1], a.shape[0]) if trans_a else a.shape
    kb, n = (b.shape[1], b.shape[0]) if trans_b else b.shape
    if k != kb:
        raise ValueError("dgemm: inner dimensions differ")
    out = _out_mat(c, (m, n))
    if m == 0 or n == 0:
        return out
    _dgemm(
        _ch(trans_a, b"T", b"N"),
        _ch(trans_b, b"T", b"N"),
        _i(m),
        _i(n),
        _i(k),
        _d(alpha),
        _ptr(a),
        _i(_ld(a)),
        _ptr(b),
        _i(_ld(b)),
        _d(beta),
        _ptr(out),
        _i(max(1, m)),
    )
    return out


def dgemv(alpha, a, x, beta=0.0, y=None, trans=0):
    """``alpha*op(a) @ x + beta*y``."""
    a = _mat(a)
    x = _vec(x)
    m, n = a.shape
    nx, ny = (m, n) if trans else (n, m)
    if x.size != nx:
        raise ValueError("dgemv: x has the wrong length")
    out = _out_vec(y, ny)
    if ny == 0:
        return out
    _dgemv(
        _ch(trans, b"T", b"N"),
        _i(m),
        _i(n),
        _d(alpha),
        _ptr(a),
        _i(_ld(a)),
        _ptr(x),
        ctypes.byref(_ONE),
        _d(beta),
        _ptr(out),
        ctypes.byref(_ONE),
    )
    return out


def dsyrk(alpha, a, beta=0.0, c=None, trans=0, lower=0):
    """``alpha*a @ a.T + beta*c`` (``trans=0``) or ``alpha*a.T @ a +
    beta*c`` (``trans=1``) in one triangle of ``c``; the other triangle is
    ``c``'s as passed (zero when ``c`` is not)."""
    a = _mat(a)
    n, k = (a.shape[1], a.shape[0]) if trans else a.shape
    out = _out_mat(c, (n, n))
    if n == 0:
        return out
    _dsyrk(
        _ch(lower, b"L", b"U"),
        _ch(trans, b"T", b"N"),
        _i(n),
        _i(k),
        _d(alpha),
        _ptr(a),
        _i(_ld(a)),
        _d(beta),
        _ptr(out),
        _i(n),
    )
    return out


def dsymv(alpha, a, x, beta=0.0, y=None, lower=0):
    """``alpha*a @ x + beta*y`` for symmetric ``a`` stored in one
    triangle."""
    a = _mat(a)
    x = _vec(x)
    n = a.shape[0]
    out = _out_vec(y, n)
    if n == 0:
        return out
    _dsymv(
        _ch(lower, b"L", b"U"),
        _i(n),
        _d(alpha),
        _ptr(a),
        _i(_ld(a)),
        _ptr(x),
        ctypes.byref(_ONE),
        _d(beta),
        _ptr(out),
        ctypes.byref(_ONE),
    )
    return out


def _tr3(fn, alpha, a, b, side, lower, trans_a, diag):
    a = _mat(a)
    out = _out_mat(b, np.shape(b))
    m, n = out.shape
    if m == 0 or n == 0:
        return out
    fn(
        _ch(side, b"R", b"L"),
        _ch(lower, b"L", b"U"),
        _ch(trans_a, b"T", b"N"),
        _ch(diag, b"U", b"N"),
        _i(m),
        _i(n),
        _d(alpha),
        _ptr(a),
        _i(_ld(a)),
        _ptr(out),
        _i(m),
    )
    return out


def dtrsm(alpha, a, b, side=0, lower=0, trans_a=0, diag=0):
    """``x`` with ``op(a) @ x = alpha*b`` (``side=0``) or ``x @ op(a) =
    alpha*b`` (``side=1``), ``a`` triangular."""
    return _tr3(_dtrsm, alpha, a, b, side, lower, trans_a, diag)


def dtrmm(alpha, a, b, side=0, lower=0, trans_a=0, diag=0):
    """``alpha*op(a) @ b`` (``side=0``) or ``alpha*b @ op(a)``
    (``side=1``), ``a`` triangular."""
    return _tr3(_dtrmm, alpha, a, b, side, lower, trans_a, diag)


def dtrmv(a, x, lower=0, trans=0, diag=0):
    """``op(a) @ x``, ``a`` triangular."""
    a = _mat(a)
    out = _out_vec(x, a.shape[0])
    n = out.size
    if n == 0:
        return out
    _dtrmv(
        _ch(lower, b"L", b"U"),
        _ch(trans, b"T", b"N"),
        _ch(diag, b"U", b"N"),
        _i(n),
        _ptr(a),
        _i(_ld(a)),
        _ptr(out),
        ctypes.byref(_ONE),
    )
    return out


def ddot(x, y) -> float:
    """``sum(x*y)`` as the BLAS forms it."""
    x = _vec(x)
    y = _vec(y)
    if x.size != y.size:
        raise ValueError("ddot: x and y differ in length")
    return float(
        _ddot(_i(x.size), _ptr(x), ctypes.byref(_ONE), _ptr(y), ctypes.byref(_ONE))
    )


def daxpy(x, y, a=1.0):
    """``y + a*x``, written into ``y`` when ``y`` is a writeable contiguous
    float64 vector and into a copy of it otherwise; returns the array
    written."""
    x = _vec(x)
    if (
        isinstance(y, np.ndarray)
        and y.dtype == np.float64
        and y.ndim == 1
        and y.flags.c_contiguous
        and y.flags.writeable
    ):
        out = y
    else:
        out = np.array(y, dtype=np.float64, copy=True).ravel()
    if x.size != out.size:
        raise ValueError("daxpy: x and y differ in length")
    if out.size:
        _daxpy(
            _i(out.size),
            _d(a),
            _ptr(x),
            ctypes.byref(_ONE),
            _ptr(out),
            ctypes.byref(_ONE),
        )
    return out


def dnrm2(x) -> float:
    """The Euclidean norm of ``x`` as the BLAS forms it."""
    x = _vec(x)
    return float(_dnrm2(_i(x.size), _ptr(x), ctypes.byref(_ONE)))

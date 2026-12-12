"""R's one-argument math functions as R code calls them.

R evaluates ``exp``, ``cos``, ``sin`` and their kin through ``math1_ari``
(arithmetic.c:1211-1249): an argument equal to a fixed point returns the
function's exact value there (``exp(0)`` is 1, ``sin(-0)`` is +0), and near
zero a wrapper returns the first terms of the Taylor series instead of
calling the C library (arithmetic.c:1300-1371). ``cos`` is ``1 - x*x*0.5``
for ``|x| < (12 eps)^(1/4)``, about 2.3e-4; ``exp`` is ``1 + x`` for ``|x|
<= sqrt(eps)``; ``sin``, ``tan``, ``asin``, ``atan``, ``expm1`` and
``log1p`` are ``x`` below their own bounds. The library rounds the full
series, which can land one ulp away, so a port of R code that calls these
uses the functions here. C code (nmath, mgcv's C) calls the library itself,
and its ports call numpy's.

An array goes to the extension's ``r_math1_vec``, one pass of the C
library's functions in parallel over long vectors; a scalar to Python's
``math`` (the C library), with C's infinities and NaNs where ``math``
raises. Both return what numpy's ufunc would: an array for an array, a
``numpy.float64`` for a scalar. Like the compiled code, neither warns. The
numpy copy (``HEA_NO_RS``) masks the library's values with the wrapper's.
"""

from __future__ import annotations

import math

import numpy as np

from ._dispatch import rs_fn
from ._libm import libm_tanh

_r_math1_rs = rs_fn("r_math1_vec")

_EPS = float(np.finfo(float).eps)
_COS_SMALL = math.sqrt(math.sqrt(12.0 * _EPS))
_SIN_SMALL = math.sqrt(3.0 * _EPS)
_TAN_SMALL = math.sqrt(1.5 * _EPS)
_EXP_SMALL = math.sqrt(_EPS)


def _x(t):
    return t


def _exp_near(t):
    return 1.0 + t


def _cos_near(t):
    return 1.0 - t * t * 0.5


# (numpy's function, math's, the fixed point, its value there, the wrapper's
# bound (negative: compared strictly, as ``Rcos`` does), the wrapper's value
# inside it), numbered as the extension numbers them.
_OPS = (
    (np.exp, math.exp, 0.0, 1.0, _EXP_SMALL, _exp_near),
    (np.expm1, math.expm1, 0.0, 0.0, _EPS, _x),
    (np.log1p, math.log1p, 0.0, 0.0, _EPS, _x),
    (np.cos, math.cos, 0.0, 1.0, -_COS_SMALL, _cos_near),
    (np.sin, math.sin, 0.0, 0.0, _SIN_SMALL, _x),
    (np.tan, math.tan, 0.0, 0.0, _TAN_SMALL, _x),
    (np.arccos, math.acos, 1.0, 0.0, None, None),
    (np.arcsin, math.asin, 0.0, 0.0, _SIN_SMALL, _x),
    (np.arctan, math.atan, 0.0, 0.0, _TAN_SMALL, _x),
    (np.cosh, math.cosh, 0.0, 1.0, None, None),
    (np.sinh, math.sinh, 0.0, 0.0, None, None),
    (libm_tanh, math.tanh, 0.0, 0.0, None, None),
    (np.arccosh, math.acosh, 1.0, 0.0, None, None),
    (np.arcsinh, math.asinh, 0.0, 0.0, None, None),
    (np.arctanh, math.atanh, 0.0, 0.0, None, None),
)


def _scalar(op: int, v: float) -> float:
    """``math1_ari``'s element through ``math``, whose functions are the C
    library's; where ``math`` raises (overflow, a domain error) the value is
    the C library's infinity or NaN, which numpy's function returns."""
    f, g, arg, res, small, near = _OPS[op]
    if v == arg:
        return res
    if small is not None and (abs(v) < -small if small < 0 else abs(v) <= small):
        return near(v)
    try:
        return g(v)
    except (OverflowError, ValueError):
        with np.errstate(all="ignore"):
            return float(f(np.float64(v)))


def _ari(op: int, x: np.ndarray) -> np.ndarray:
    """``math1_ari`` over an array in numpy: the library's values, then the
    fixed point's and the wrapper's where they apply, an incoming NaN kept."""
    f, _, arg, res, small, near = _OPS[op]
    with np.errstate(all="ignore"):
        out = np.asarray(f(x), dtype=float).copy()
        if small is not None:
            ax = np.abs(x)
            sel = ax < -small if small < 0 else ax <= small
            if sel.any():
                out[sel] = near(x[sel])
    out[x == arg] = res
    nan = np.isnan(x)
    if nan.any():
        out[nan] = x[nan]
    return out


_F8 = np.dtype(np.float64)


def _math1(op: int, x):
    if type(x) is np.ndarray and x.dtype is _F8 and x.ndim:
        a = x
    elif isinstance(x, float):
        return np.float64(_scalar(op, x))
    else:
        a = np.asarray(x, dtype=float)
        if a.ndim == 0:
            return np.float64(_scalar(op, float(a)))
    if _r_math1_rs is not None:
        return _r_math1_rs(a, op)
    return _ari(op, a)


def r_exp(x):
    """R's ``exp`` (``Rexp``, arithmetic.c:1300-1306)."""
    return _math1(0, x)


def r_expm1(x):
    """R's ``expm1`` (``Rexpm1``, arithmetic.c:1314-1320)."""
    return _math1(1, x)


def r_log1p(x):
    """R's ``log1p`` (``Rlog1p``, arithmetic.c:1322-1327)."""
    return _math1(2, x)


def r_cos(x):
    """R's ``cos`` (``Rcos``, arithmetic.c:1345-1354): ``1 - x*x*0.5``
    below ``(12 eps)^(1/4)``."""
    return _math1(3, x)


def r_sin(x):
    """R's ``sin`` (``Rsin``, arithmetic.c:1329-1334)."""
    return _math1(4, x)


def r_tan(x):
    """R's ``tan`` (``Rtan``, arithmetic.c:1336-1343)."""
    return _math1(5, x)


def r_acos(x):
    """R's ``acos``: 0 at 1, else the library (arithmetic.c:1412)."""
    return _math1(6, x)


def r_asin(x):
    """R's ``asin`` (``Rasin``, arithmetic.c:1356-1361)."""
    return _math1(7, x)


def r_atan(x):
    """R's ``atan`` (``Ratan``, arithmetic.c:1363-1368)."""
    return _math1(8, x)


def r_cosh(x):
    """R's ``cosh``: 1 at 0, else the library (arithmetic.c:1416)."""
    return _math1(9, x)


def r_sinh(x):
    """R's ``sinh``: +0 at 0, else the library (arithmetic.c:1417)."""
    return _math1(10, x)


def r_tanh(x):
    """R's ``tanh``: +0 at 0, else the library's (arithmetic.c:1418), which
    numpy's own kernel is not (:func:`hea._libm.libm_tanh`)."""
    return _math1(11, x)


def r_acosh(x):
    """R's ``acosh``: 0 at 1, else the library (arithmetic.c:1419)."""
    return _math1(12, x)


def r_asinh(x):
    """R's ``asinh``: +0 at 0, else the library (arithmetic.c:1420)."""
    return _math1(13, x)


def r_atanh(x):
    """R's ``atanh``: +0 at 0, else the library (arithmetic.c:1421)."""
    return _math1(14, x)

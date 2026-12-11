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
with small arguments uses the functions here. C code (nmath, mgcv's C)
calls the library itself, and its ports call numpy's.
"""

from __future__ import annotations

import math

import numpy as np

from ._libm import libm_tanh

_EPS = float(np.finfo(float).eps)
_COS_SMALL = math.sqrt(math.sqrt(12.0 * _EPS))
_SIN_SMALL = math.sqrt(3.0 * _EPS)
_TAN_SMALL = math.sqrt(1.5 * _EPS)
_EXP_SMALL = math.sqrt(_EPS)


def _ari(x, f, arg: float, res: float, small: float | None, near) -> np.ndarray:
    """``math1_ari(x, f, arg, res)`` with the wrapper ``f``: ``res`` where
    ``x == arg``, ``near(x)`` where ``|x|`` is within ``small`` (strictly
    below it when ``small`` is negative, as ``Rcos`` compares), else the
    library function. A NaN argument comes back as itself."""
    x = np.asarray(x, dtype=float)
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


def r_exp(x) -> np.ndarray:
    """R's ``exp`` (``Rexp``, arithmetic.c:1300-1306)."""
    return _ari(x, np.exp, 0.0, 1.0, _EXP_SMALL, lambda t: 1.0 + t)


def r_expm1(x) -> np.ndarray:
    """R's ``expm1`` (``Rexpm1``, arithmetic.c:1314-1320)."""
    return _ari(x, np.expm1, 0.0, 0.0, _EPS, lambda t: t)


def r_log1p(x) -> np.ndarray:
    """R's ``log1p`` (``Rlog1p``, arithmetic.c:1322-1327)."""
    return _ari(x, np.log1p, 0.0, 0.0, _EPS, lambda t: t)


def r_cos(x) -> np.ndarray:
    """R's ``cos`` (``Rcos``, arithmetic.c:1345-1354): ``1 - x*x*0.5``
    below ``(12 eps)^(1/4)``."""
    return _ari(x, np.cos, 0.0, 1.0, -_COS_SMALL, lambda t: 1.0 - t * t * 0.5)


def r_sin(x) -> np.ndarray:
    """R's ``sin`` (``Rsin``, arithmetic.c:1329-1334)."""
    return _ari(x, np.sin, 0.0, 0.0, _SIN_SMALL, lambda t: t)


def r_tan(x) -> np.ndarray:
    """R's ``tan`` (``Rtan``, arithmetic.c:1336-1343)."""
    return _ari(x, np.tan, 0.0, 0.0, _TAN_SMALL, lambda t: t)


def r_asin(x) -> np.ndarray:
    """R's ``asin`` (``Rasin``, arithmetic.c:1356-1361)."""
    return _ari(x, np.arcsin, 0.0, 0.0, _SIN_SMALL, lambda t: t)


def r_atan(x) -> np.ndarray:
    """R's ``atan`` (``Ratan``, arithmetic.c:1363-1368)."""
    return _ari(x, np.arctan, 0.0, 0.0, _TAN_SMALL, lambda t: t)


def r_acos(x) -> np.ndarray:
    """R's ``acos``: 0 at 1, else the library (arithmetic.c:1412)."""
    return _ari(x, np.arccos, 1.0, 0.0, None, None)


def r_cosh(x) -> np.ndarray:
    """R's ``cosh``: 1 at 0, else the library (arithmetic.c:1416)."""
    return _ari(x, np.cosh, 0.0, 1.0, None, None)


def r_sinh(x) -> np.ndarray:
    """R's ``sinh``: +0 at 0, else the library (arithmetic.c:1417)."""
    return _ari(x, np.sinh, 0.0, 0.0, None, None)


def r_tanh(x) -> np.ndarray:
    """R's ``tanh``: +0 at 0, else the library's (arithmetic.c:1418), which
    numpy's own kernel is not (:func:`hea._libm.libm_tanh`)."""
    return _ari(x, libm_tanh, 0.0, 0.0, None, None)


def r_acosh(x) -> np.ndarray:
    """R's ``acosh``: 0 at 1, else the library (arithmetic.c:1419)."""
    return _ari(x, np.arccosh, 1.0, 0.0, None, None)


def r_asinh(x) -> np.ndarray:
    """R's ``asinh``: +0 at 0, else the library (arithmetic.c:1420)."""
    return _ari(x, np.arcsinh, 0.0, 0.0, None, None)


def r_atanh(x) -> np.ndarray:
    """R's ``atanh``: +0 at 0, else the library (arithmetic.c:1421)."""
    return _ari(x, np.arctanh, 0.0, 0.0, None, None)

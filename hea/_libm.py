"""libm functions that R's compiled C calls directly and Python's ``math``
module does not provide as libm: ``lgamma`` (``math.lgamma`` is CPython's own
approximation, which differs from libm in the last bits). And libm maps over
arrays where numpy's function is a kernel of its own: ``tanh``. And C's IEEE
results where Python's float arithmetic raises instead: ``c_exp`` (overflow),
``c_log1p`` (at and below -1) and ``c_div`` (a zero divisor).

``lgamma_r`` is the reentrant form; it returns the same value as ``lgamma``
without writing the global ``signgam``.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import math

import numpy as np

from ._dispatch import rs_fn

_tanh_vec_rs = rs_fn("tanh_vec")

_libm = ctypes.CDLL(ctypes.util.find_library("m") or None)
_lgamma_r = _libm.lgamma_r
_lgamma_r.restype = ctypes.c_double
_lgamma_r.argtypes = [ctypes.c_double, ctypes.POINTER(ctypes.c_int)]


def libm_lgamma(x: float) -> float:
    """libm ``lgamma(x)``."""
    sign = ctypes.c_int(0)
    return _lgamma_r(float(x), ctypes.byref(sign))


def libm_tanh(x):
    """libm ``tanh`` element by element, as R's ``tanh`` computes it. numpy's
    ``tanh`` is its own vector kernel and differs from libm in the last bit
    for about a fifth of arguments. The extension's ``tanh_vec`` maps it when
    built; ``math.tanh`` is libm's ``tanh``."""
    x = np.asarray(x, dtype=float)
    if _tanh_vec_rs is not None and x.ndim:
        return np.asarray(_tanh_vec_rs(x.reshape(-1))).reshape(x.shape)
    return np.array([math.tanh(v) for v in x.reshape(-1)]).reshape(x.shape)


def c_exp(x: float) -> float:
    """libm ``exp(x)``, +Inf where ``math.exp`` raises on overflow."""
    try:
        return math.exp(x)
    except OverflowError:
        return math.inf


def c_log1p(x: float) -> float:
    """libm ``log1p(x)``: -Inf at -1 and NaN below, where ``math.log1p``
    raises."""
    try:
        return math.log1p(x)
    except ValueError:
        return -math.inf if x == -1.0 else math.nan


def c_div(a: float, b: float) -> float:
    """C's ``a / b`` on doubles: a signed infinity, or NaN for ``0/0`` and
    ``NaN/0``, where Python raises on a zero divisor."""
    try:
        return a / b
    except ZeroDivisionError:
        if math.isnan(a) or a == 0.0:
            return math.nan
        return math.copysign(math.inf, a) * math.copysign(1.0, b)

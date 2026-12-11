"""R's elementwise double primitives that are not plain IEEE arithmetic or
their numpy namesakes: ``x ^ y`` (``R_POW`` / ``R_pow``) and ``x %% y``
(``myfmod``) from src/main/arithmetic.c, and ``pmax`` (``do_pmin``) from
src/main/summary.c.

``R_pow`` is not libm ``pow``: ``y == 2`` is ``x*x`` for every ``x``, and for
``-11 <= x <= 11`` the exponents 3 and 4 are the sequential products
``x*x*x`` and ``x*x*x*x``. Those round differently from ``pow`` in the last
bit, and numpy's ``**`` makes neither split. ``x == 1`` or ``y == 0`` give 1
and ``x == 0`` is handled before ``pow`` is called; everything else finite is
``pow``. ``_rpow`` applies this elementwise for a scalar exponent and
``_rpow_ew`` for an exponent array.

``myfmod`` is not ``fmod`` or numpy's ``mod``: it reduces ``x1 - floor(q)*x2``
and then once more by ``floor(tmp/x2)``, and on arm64 each of those is one
fused multiply-subtract. ``_r_mod`` applies it elementwise.

``pmax(x, y)`` keeps ``x`` unless ``y`` is greater or NaN, so a zero keeps
the sign of ``x`` (``pmax(-0, 0)`` is ``-0``) where ``np.maximum`` gives
``+0``. ``r_pmax`` applies it elementwise.

``x / y`` is IEEE division in R; Python's float ``/`` raises at a zero
divisor, so ``_r_div`` gives R's quotient of two Python floats.

A leaf module, so :mod:`hea.formula` and :mod:`hea.family` can both use it.
"""

from __future__ import annotations

import math
import warnings

import numpy as np

from ._dispatch import rs_fn
from ._rfma import _rfma, _rfma_vec

_r_pow_vec_rs = rs_fn("r_pow_vec")
_r_pow_vv_rs = rs_fn("r_pow_vv")


def _rpow_int(x, k):
    """R's ``x ^ k`` for ``k`` in 2, 3, 4: ``x*x`` for every ``x`` at
    ``k == 2``; for 3 and 4 the sequential product where
    ``-11 <= x <= 11`` and libm ``pow`` elsewhere, and ``R_pow``'s ``+0``
    for a zero base, which it tests first (so ``(-0)^3`` is ``+0``). The
    extension's ``r_pow_vec`` maps ``R_pow`` itself when built."""
    x = np.asarray(x, dtype=float)
    if k == 2:
        return x * x
    if _r_pow_vec_rs is not None and x.ndim:
        return np.asarray(_r_pow_vec_rs(x.reshape(-1), float(k))).reshape(x.shape)
    seq = x * x * x if k == 3 else x * x * x * x
    if k == 3:
        seq = np.where(x == 0.0, 0.0, seq)
    fast = (x >= -11.0) & (x <= 11.0)
    if np.all(fast):
        return seq

    def _pow1(v):
        try:
            return math.pow(v, float(k))
        except OverflowError:
            return math.copysign(math.inf, v) if k % 2 else math.inf

    out = np.where(fast, seq, 0.0).reshape(-1)
    xf = x.reshape(-1)
    for i in np.flatnonzero(~fast.reshape(-1)):
        out[i] = _pow1(float(xf[i]))
    return out.reshape(x.shape)


def _r_pow_scalar(x, p):
    """Scalar ``R_pow(x, p)``: the ``x == 1`` / ``p == 0`` / ``x == 0``
    cases ahead of libm ``pow``, which overflows to a signed infinity and
    returns NaN for a negative base with a fractional exponent, as C does."""
    if p == 2.0:
        return x * x
    if x == 1.0 or p == 0.0:
        return 1.0
    if x == 0.0:
        if p > 0.0:
            return 0.0
        if p < 0.0:
            return math.inf
        return p  # NaN
    if -11.0 <= x <= 11.0 and p == 3.0:
        return x * x * x
    if -11.0 <= x <= 11.0 and p == 4.0:
        return x * x * x * x
    if math.isfinite(x) and math.isfinite(p):
        try:
            return math.pow(x, p)
        except OverflowError:
            return math.inf if (x > 0 or p % 2 == 0) else -math.inf
        except ValueError:
            return math.nan
    if math.isnan(x) or math.isnan(p):
        return x + p
    if not math.isfinite(x):
        if x > 0:
            return 0.0 if p < 0 else math.inf
        if math.isfinite(p) and p == math.floor(p):
            return 0.0 if p < 0 else (x if math.fmod(p, 2.0) != 0 else -x)
    if not math.isfinite(p) and x >= 0:
        if p > 0:
            return math.inf if x >= 1 else 0.0
        return math.inf if x < 1 else 0.0
    return math.nan


def _r_pow_di(x: float, n: int) -> float:
    """R's ``R_pow_di(x, n)`` (arithmetic.c): ``x^n`` for an integer ``n``
    by repeated squaring, not libm ``pow`` (the two differ by up to
    hundreds of ulp); a non-finite ``x`` goes to ``R_POW(x, n)``, which
    makes ``(-Inf)^n`` ``+0`` for a negative ``n``."""
    xn = 1.0
    if math.isnan(x):
        return x
    if n != 0:
        if not math.isfinite(x):
            return _r_pow_scalar(x, float(n))
        is_neg = n < 0
        if is_neg:
            n = -n
        while True:
            if n & 1:
                xn *= x
            n >>= 1
            if n:
                x *= x
            else:
                break
        if is_neg:
            xn = 1.0 / xn
    return xn


def _rpow(x, p):
    """R's elementwise ``x ^ p`` for a scalar ``p``. Finite bases go to
    libm ``pow`` in one vectorized call (numpy's ``power`` is ``pow`` per
    element except at ``p = 0.5`` and ``p = -1``, where it takes ``sqrt``
    and the reciprocal, so those exponents go element by element, in the
    extension's ``r_pow_vec`` when it is built), with R's ``x == 1`` and
    ``x == 0`` cases applied first; any other element takes the scalar
    ``R_pow`` path."""
    p = float(p)
    if p in (2.0, 3.0, 4.0):
        return _rpow_int(x, int(p))
    x = np.asarray(x, dtype=float)
    if not math.isfinite(p) or p in (0.0, 0.5, -1.0):
        if _r_pow_vec_rs is not None:
            flat = np.ascontiguousarray(x).ravel()
            return np.asarray(_r_pow_vec_rs(flat, p)).reshape(x.shape)
        out = np.empty(x.shape)
        of = out.ravel()
        for i, v in enumerate(x.ravel()):
            of[i] = _r_pow_scalar(float(v), p)
        return out
    with np.errstate(all="ignore"):
        out = np.power(x, p)
    out = np.where(x == 1.0, 1.0, out)
    out = np.where(x == 0.0, 0.0 if p > 0.0 else math.inf, out)
    odd = ~np.isfinite(x)
    if odd.any():
        idx = np.flatnonzero(odd.ravel())
        of = out.reshape(-1)
        xf = x.reshape(-1)
        for i in idx:
            of[i] = _r_pow_scalar(float(xf[i]), p)
    return out


def _rpow_ew(x, p):
    """R's ``x ^ p`` with the exponent an array as well, the two broadcast
    against each other: ``R_POW`` element by element. A single exponent is
    :func:`_rpow`. Otherwise the exponent is materialized, since numpy's
    ``power`` is libm ``pow`` per element only for an exponent with a stride
    (a stride-0 one takes its ``sqrt``/``square``/``reciprocal`` paths).
    R's cases are then laid over ``pow`` in R's order: ``x*x`` at
    ``p == 2`` first, then 1 at ``x == 1`` or ``p == 0``, the zero base, and
    the sequential products at 3 and 4 for ``-11 <= x <= 11``. A pair with
    an infinite or NaN operand left after those takes the scalar ``R_pow``
    path. The extension's ``r_pow_vv`` maps ``R_pow`` itself when built."""
    if (
        _r_pow_vv_rs is not None
        and type(p) is np.ndarray
        and p.ndim == 1
        and p.dtype == np.float64
        and p.size > 1
    ):
        if type(x) is np.ndarray and x.shape == p.shape and x.dtype == np.float64:
            return _r_pow_vv_rs(x, p)
        if type(x) is float:
            return _r_pow_vv_rs(np.full(p.shape, x), p)
    x = np.asarray(x, dtype=float)
    p = np.asarray(p, dtype=float)
    shape = np.broadcast_shapes(x.shape, p.shape)
    if p.size == 1:
        out = _rpow(x, float(p.reshape(-1)[0]))
        return out if out.shape == shape else np.broadcast_to(out, shape).copy()
    if _r_pow_vv_rs is not None:
        xf = np.ascontiguousarray(np.broadcast_to(x, shape)).reshape(-1)
        pf = np.ascontiguousarray(np.broadcast_to(p, shape)).reshape(-1)
        return np.asarray(_r_pow_vv_rs(xf, pf)).reshape(shape)
    xb = np.broadcast_to(x, shape)
    pb = np.array(np.broadcast_to(p, shape))
    with np.errstate(all="ignore"):
        out = np.power(xb, pb)
        small = (xb >= -11.0) & (xb <= 11.0) & (xb != 0.0)
        p3 = small & (pb == 3.0)
        if p3.any():
            out = np.where(p3, xb * xb * xb, out)
        p4 = small & (pb == 4.0)
        if p4.any():
            out = np.where(p4, xb * xb * xb * xb, out)
        zero = xb == 0.0
        if zero.any():
            out = np.where(
                zero, np.where(pb > 0.0, 0.0, np.where(pb < 0.0, math.inf, pb)), out
            )
        one = (xb == 1.0) | (pb == 0.0)
        if one.any():
            out = np.where(one, 1.0, out)
        two = pb == 2.0
        if two.any():
            out = np.where(two, xb * xb, out)
    odd = ~(np.isfinite(xb) & np.isfinite(pb)) & ~zero & ~one & ~two
    if odd.any():
        of = out.reshape(-1)
        xf = xb.reshape(-1)
        pf = pb.reshape(-1)
        for i in np.flatnonzero(odd.reshape(-1)):
            of[i] = _r_pow_scalar(float(xf[i]), float(pf[i]))
    return out


_C_EPS = float(np.finfo(float).eps)


def _r_mod(x1, x2):
    """R's ``x1 %% x2`` on doubles (``myfmod``), elementwise: NaN for
    ``x2 == 0``; for ``|x2| > 1/eps`` and finite ``|x1| <= |x2|`` the exact
    result by sign; otherwise ``tmp = x1 - floor(q)*x2`` with ``q = x1/x2``,
    then ``tmp - floor(tmp/x2)*x2``, warning as R does when ``q`` is too large
    for the result to be accurate."""
    x1, x2 = np.broadcast_arrays(
        np.asarray(x1, dtype=float), np.asarray(x2, dtype=float)
    )
    shape = x1.shape
    x1 = x1.ravel()
    x2 = x2.ravel()
    out = np.empty(x1.shape)
    zero = x2 == 0.0
    big = (
        ~zero & (np.abs(x2) * _C_EPS > 1) & np.isfinite(x1) & (np.abs(x1) <= np.abs(x2))
    )
    if big.any():
        a, b = x1[big], x2[big]
        differ = ((a < 0) & (b > 0)) | ((b < 0) & (a > 0))
        out[big] = np.where(np.abs(a) == np.abs(b), 0.0, np.where(differ, a + b, a))
    gen = ~zero & ~big
    if gen.any():
        a, b = x1[gen], x2[gen]
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            q = a / b
            if np.any(np.isfinite(q) & (np.abs(q) * _C_EPS > 1)):
                warnings.warn(
                    "probable complete loss of accuracy in modulus", stacklevel=2
                )
            tmp = _rfma_vec(-np.floor(q), b, a)
            out[gen] = _rfma_vec(-np.floor(tmp / b), b, tmp)
    out[zero] = np.nan
    return out.reshape(shape)


def _r_div(a: float, b: float) -> float:
    """R's ``a / b`` on two doubles: a zero divisor gives a signed infinity,
    or NaN for ``0/0`` and a NaN dividend."""
    if b == 0.0:
        if a == 0.0 or math.isnan(a):
            return math.nan
        return math.copysign(math.inf, a) * math.copysign(1.0, b)
    return a / b


def _r_mod_scalar(x1: float, x2: float) -> float:
    """:func:`_r_mod` for two doubles, without numpy's per-call cost."""
    if x2 == 0.0:
        return math.nan
    if abs(x2) * _C_EPS > 1 and math.isfinite(x1) and abs(x1) <= abs(x2):
        if abs(x1) == abs(x2):
            return 0.0
        return x1 + x2 if (x1 < 0 < x2) or (x2 < 0 < x1) else x1
    q = x1 / x2
    if math.isfinite(q) and abs(q) * _C_EPS > 1:
        warnings.warn("probable complete loss of accuracy in modulus", stacklevel=2)
    tmp = _rfma(-float(np.floor(q)), x2, x1)
    return _rfma(-float(np.floor(tmp / x2)), x2, tmp)


def r_pmax(x, y) -> np.ndarray:
    """``pmax(x, y)`` with ``na.rm = FALSE`` (summary.c ``do_pmin``): ``y``
    where it is NaN or greater than a non-NaN ``x``, else ``x``."""
    xb, yb = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    take = np.isnan(yb) | (~np.isnan(xb) & (yb > xb))
    return np.where(take, yb, xb)

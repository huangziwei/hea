"""R's elementwise math (vectorized scalar functions) plus the base
character-vector constants ``LETTERS`` / ``letters`` / ``pi``.

Every function dispatches on input type via :func:`_elementwise`: polars
``Expr`` / ``Series`` get the matching polars method, scalars / lists /
ndarrays go through numpy — preserving R's "math functions vectorize over
containers" semantics. ``exp``, ``expm1``, ``log1p`` and the trigonometric
functions are R's (``math1_ari`` and its wrappers, :mod:`hea._rmath1`) for
every input: a polars column goes through them as an array, its nulls kept.

``abs`` and ``round`` are defined here as module attributes but **not**
exported through ``from hea.R import *`` (they collide with Python
builtins; the translator routes R's ``abs()`` / ``round()`` to the
builtin via its ``FUNCTION_TABLE`` for surface compatibility). Use the
fully-qualified ``hea.R.abs`` / ``hea.R.round`` when you need them.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from .._rmath1 import (
    r_acos,
    r_asin,
    r_atan,
    r_cos,
    r_exp,
    r_expm1,
    r_log1p,
    r_sin,
    r_tan,
)

pi = float(np.pi)

LETTERS: list[str] = [chr(ord("A") + i) for i in range(26)]
letters: list[str] = [chr(ord("a") + i) for i in range(26)]


def _elementwise(x, fn_expr, fn_np):
    """Dispatch math by input type."""
    if isinstance(x, (pl.Expr, pl.Series)):
        return fn_expr(x)
    return fn_np(x)


def _math1_series(s: pl.Series, fn) -> pl.Series:
    f = s.cast(pl.Float64)
    out = pl.Series(s.name, fn(f.to_numpy()), dtype=pl.Float64)
    if f.null_count():
        out = out.scatter(np.flatnonzero(f.is_null().to_numpy()), None)
    return out


def _math1(x, fn):
    """R's one-argument function ``fn`` over ``x``; a polars column as an
    array of doubles, NA (null) where it was."""
    if isinstance(x, pl.Expr):
        return x.map_batches(lambda s: _math1_series(s, fn), return_dtype=pl.Float64)
    if isinstance(x, pl.Series):
        return _math1_series(x, fn)
    return fn(x)


def sqrt(x):
    """R: elementwise square root."""
    return _elementwise(x, lambda v: v.sqrt(), np.sqrt)


def exp(x):
    """R: elementwise e^x."""
    return _math1(x, r_exp)


def log(x, base=None):
    """R: elementwise log, natural by default; with ``base`` (recycled
    against ``x``) arithmetic.h's ``logbase``: ``log10`` for base 10,
    ``log2`` for base 2, otherwise ``R_log(x) / R_log(base)``."""
    if base is None:
        return _elementwise(x, lambda v: v.log(), np.log)
    if isinstance(x, (pl.Expr, pl.Series)):
        return x.log10() if base == 10 else x.log(base)
    xa = np.asarray(x, dtype=float)
    ba = np.asarray(base, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(
            ba == 10.0,
            np.log10(xa),
            np.where(ba == 2.0, np.log2(xa), np.log(xa) / np.log(ba)),
        )
    return out if out.ndim else float(out)


def log2(x):
    """R: elementwise base-2 log."""
    if isinstance(x, (pl.Expr, pl.Series)):
        return x.log(2.0)
    return np.log2(x)


def log10(x):
    """R: elementwise base-10 log."""
    return _elementwise(x, lambda v: v.log10(), np.log10)


def log1p(x):
    """R: ``log(1 + x)``, accurate for small ``x``."""
    return _math1(x, r_log1p)


def expm1(x):
    """R: ``exp(x) - 1``, accurate for small ``x``."""
    return _math1(x, r_expm1)


def abs(x):
    """R: elementwise absolute value. Shadows the builtin; intentional."""
    return _elementwise(x, lambda v: v.abs(), np.abs)


def sign(x):
    """R: elementwise sign (-1, 0, 1)."""
    return _elementwise(x, lambda v: v.sign(), np.sign)


def sin(x):
    return _math1(x, r_sin)


def cos(x):
    return _math1(x, r_cos)


def tan(x):
    return _math1(x, r_tan)


def asin(x):
    return _math1(x, r_asin)


def acos(x):
    return _math1(x, r_acos)


def atan(x):
    return _math1(x, r_atan)


def atan2(y, x):
    """R: two-argument arctangent."""
    if isinstance(y, (pl.Expr, pl.Series)) or isinstance(x, (pl.Expr, pl.Series)):
        return pl.arctan2(y, x)
    return np.arctan2(y, x)


def floor(x):
    return _elementwise(x, lambda v: v.floor(), np.floor)


def ceiling(x):
    """R: ``ceiling`` (note: R uses ``ceiling`` not ``ceil``)."""
    return _elementwise(x, lambda v: v.ceil(), np.ceil)


def round(x, digits=0):
    """R: ``round(x, digits)``, as :func:`hea.R.R_round` computes it.
    Shadows builtin."""
    from .matrix import R_round

    return R_round(x, digits)


def trunc(x):
    """R: truncate toward zero."""
    if isinstance(x, pl.Expr):
        return pl.when(x >= 0).then(x.floor()).otherwise(x.ceil())
    return np.trunc(x)

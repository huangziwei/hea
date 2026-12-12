"""Evaluate an ``hea.formula`` AST node against a polars frame + env.

Faraway's book uses formulas with arbitrary expression LHS/RHS:
``residuals(lmod) ~ year``, ``log(NOx) ~ E``, ``tail(r,n-1) ~ head(r,n-1)``.
``hea.formula.parse`` already produces the AST; this module turns each
side into a numpy array.

The evaluator looks up names against (in order):
1. polars columns of ``data``
2. the user-supplied ``env`` mapping (caller's locals/globals when
   ``plot()`` builds it via frame inspection)
3. ``DEFAULT_ENV`` — math functions and ``residuals``/``fitted``/``coef``
   that work on hea fit objects.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from .._rbase import r_max, r_min, r_sum
from .._rmath1 import r_cos, r_exp, r_sin, r_tan
from .._rpow import _r_mod, _rpow_ew
from ..formula import (
    BinOp,
    Call,
    Dot,
    Literal,
    Name,
    Paren,
    Subscript,
    UnaryOp,
)


def _residuals(model):
    if hasattr(model, "_residuals_arr"):
        return model._residuals_arr
    if hasattr(model, "residuals"):
        r = model.residuals
        return (
            r["residuals"].to_numpy() if isinstance(r, pl.DataFrame) else np.asarray(r)
        )
    raise TypeError(f"residuals(): can't extract from {type(model).__name__}")


def _fitted(model):
    if hasattr(model, "yhat"):
        return model.yhat["fit"].to_numpy()
    if hasattr(model, "fitted_values"):
        return np.asarray(model.fitted_values)
    raise TypeError(f"fitted(): can't extract from {type(model).__name__}")


def _coef(model):
    if hasattr(model, "_bhat_arr"):
        return model._bhat_arr
    if hasattr(model, "bhat"):
        b = model.bhat
        return b.to_numpy().ravel() if isinstance(b, pl.DataFrame) else np.asarray(b)
    raise TypeError(f"coef(): can't extract from {type(model).__name__}")


def _factor(series, levels=None, ordered=False):
    """``hea.R.factor`` for the formula-eval env. ``ordered`` marks only
    the value returned, as R's ``factor(x, ordered = TRUE)`` leaves ``x``
    as it is; the session's ordered-column names are not changed."""
    from ..R import factor as _f

    if not isinstance(series, pl.Series):
        series = pl.Series(values=series)
    out = _f(series, levels=levels)
    if ordered:
        out._hea_ordered = True
    return out


def _round(x, digits=0):
    """Lazy bridge to ``hea.R.round`` (R's ``round``) for the formula-eval
    env."""
    from ..R import round as _r

    return _r(_arr(x), digits)


def _r_c(*args):
    """base's ``c`` of atomic vectors: their values in one vector of the
    highest of their types (logical < integer < double < character), each
    as ``as.character`` writes it when that is character; NULL for none."""
    from ..R.coerce import _character_values

    parts = []
    for a in args:
        if a is None:
            continue
        v = a.to_numpy() if isinstance(a, pl.Series) else a
        parts.append(np.atleast_1d(np.asarray(v)))
    if not parts:
        return None
    kinds = {p.dtype.kind for p in parts}
    if kinds & {"U", "S", "O"}:
        return np.array(
            [s for a in args if a is not None for s in _character_values(a)],
            dtype=object,
        )
    if "f" in kinds:
        return np.concatenate([p.astype(float) for p in parts])
    if kinds & {"i", "u"}:
        return np.concatenate([p.astype(np.int64) for p in parts])
    return np.concatenate(parts)


def _r_base(name: str):
    """hea.R's ``name``, looked up when called."""

    def call(*args, **kwargs):
        import importlib

        return getattr(importlib.import_module("hea.R"), name)(
            *(_arr(a) for a in args), **kwargs
        )

    return call


def _r_mean(x, na_rm=False):
    """base's ``mean`` (hea.R's, which accumulates as R does)."""
    from ..R import mean

    return mean(_arr(x), na_rm=na_rm)


DEFAULT_ENV: dict = {
    "residuals": _residuals,
    "fitted": _fitted,
    "coef": _coef,
    "predict": lambda m: _fitted(m),
    "factor": _factor,
    "log": _r_base("log"),
    "log2": np.log2,
    "log10": np.log10,
    "exp": r_exp,
    "sqrt": np.sqrt,
    "abs": np.abs,
    "round": _round,
    "floor": np.floor,
    "ceiling": np.ceil,
    "trunc": np.trunc,
    "sin": r_sin,
    "cos": r_cos,
    "tan": r_tan,
    "head": lambda x, n=6: np.asarray(_r_base("head")(x, int(n))),
    "tail": lambda x, n=6: np.asarray(_r_base("tail")(x, int(n))),
    "sort": _r_base("sort"),
    "unique": _r_base("unique"),
    "rev": lambda x: np.asarray(x)[::-1],
    "c": _r_c,
    # base R's, missing values kept (``na.rm = FALSE``)
    "max": r_max,
    "min": r_min,
    "sum": r_sum,
    "mean": lambda x, na_rm=False: _r_mean(x, na_rm=na_rm),
    "length": lambda x: len(_arr(x)),
}


def _arr(x):
    """Coerce a polars Series, list, or scalar to a numpy array (or scalar)."""
    if isinstance(x, pl.Series):
        return x.to_numpy()
    if isinstance(x, (int, float, str, bool, np.generic)):
        return x
    return np.asarray(x)


_COMPARE = {
    "==": np.equal,
    "!=": np.not_equal,
    "<": np.less,
    ">": np.greater,
    "<=": np.less_equal,
    ">=": np.greater_equal,
}


def _is_na(v) -> np.ndarray:
    """R's ``is.na`` of an operand: NaN, or ``None`` (a polars null)."""
    a = np.asarray(v)
    if a.dtype.kind == "f":
        return np.isnan(a)
    if a.dtype.kind == "O":
        return np.array(
            [x is None or (isinstance(x, float) and np.isnan(x)) for x in a.ravel()],
            dtype=bool,
        ).reshape(a.shape)
    return np.zeros(a.shape, dtype=bool)


def _logical(values, na) -> pl.Series:
    """A logical vector: ``values`` with NA (a polars null) where ``na``."""
    values = np.atleast_1d(np.asarray(values, dtype=bool))
    na = np.broadcast_to(np.atleast_1d(na), values.shape)
    out = pl.Series(values)
    if na.any():
        out = out.set(pl.Series(na), None)
    return out


def _truth(v) -> tuple[np.ndarray, np.ndarray]:
    """A logical operand as ``(value, is NA)``: a number is true where it is
    not 0."""
    na = _is_na(v)
    a = np.asarray(v)
    if a.dtype.kind == "O":
        a = np.array([False if m else bool(x) for x, m in zip(a.ravel(), na.ravel())])
        a = a.reshape(na.shape)
    with np.errstate(invalid="ignore"):
        return np.where(na, False, a != 0), na


def _compare(op: str, L, R) -> pl.Series:
    """R's comparison ``L op R``: NA where either side is NA; a number
    compared with text compared as its text."""
    na = _is_na(L) | _is_na(R)
    la, ra = np.asarray(L), np.asarray(R)
    l_text, r_text = la.dtype.kind in "OUS", ra.dtype.kind in "OUS"
    if l_text != r_text:
        la, ra = la.astype(str), ra.astype(str)
    with np.errstate(invalid="ignore"):
        if la.dtype.kind == "O" or ra.dtype.kind == "O":
            res = np.array(
                [
                    False if m else bool(_COMPARE[op](a, b))
                    for a, b, m in zip(
                        np.broadcast_to(la, na.shape).ravel(),
                        np.broadcast_to(ra, na.shape).ravel(),
                        na.ravel(),
                    )
                ]
            ).reshape(na.shape)
        else:
            res = _COMPARE[op](la, ra)
    return _logical(res, na)


def eval_node(node, data: pl.DataFrame | None, env: dict):
    """Walk an ``hea.formula`` AST node and return a numpy array (or scalar)."""
    if isinstance(node, Name):
        if data is not None and node.ident in data.columns:
            return data[node.ident]  # keep as polars Series so dtype check works
        if node.ident in env:
            return env[node.ident]
        err = NameError(f"object '{node.ident}' not found")
        # R's evaluation error has no call
        err.r_call = None
        raise err

    if isinstance(node, Dot):
        # outside a model formula ``.`` is an ordinary symbol
        return eval_node(Name("."), data, env)

    if isinstance(node, Literal):
        if node.kind == "num":
            v = node.value
            return float(v) if "." in str(v) or "e" in str(v).lower() else int(v)
        return node.value  # string literal

    if isinstance(node, Paren):
        return eval_node(node.expr, data, env)

    if isinstance(node, BinOp):
        L = _arr(eval_node(node.left, data, env))
        R = _arr(eval_node(node.right, data, env))
        op = node.op
        if op == "+":
            return L + R
        if op == "-":
            return L - R
        if op == "*":
            return L * R
        if op == "/":
            return L / R
        if op == "^":
            return _rpow_ew(L, R)
        if op in _COMPARE:
            return _compare(op, L, R)
        if op in ("&", "|"):
            (lv, ln), (rv, rn) = _truth(L), _truth(R)
            if op == "&":
                # FALSE wins over NA
                known_false = (~lv & ~ln) | (~rv & ~rn)
                return _logical(lv & rv, (ln | rn) & ~known_false)
            known_true = (lv & ~ln) | (rv & ~rn)
            return _logical(lv | rv, (ln | rn) & ~known_true)
        if op == "%%":
            return _r_mod(np.asarray(L, dtype=float), np.asarray(R, dtype=float))
        raise ValueError(f"unsupported binary op {op!r} in expression")

    if isinstance(node, UnaryOp):
        v = _arr(eval_node(node.operand, data, env))
        if node.op == "-":
            return -v
        if node.op == "+":
            return v
        if node.op == "!":
            tv, na = _truth(v)
            return _logical(~tv, na)
        raise ValueError(f"unsupported unary op {node.op!r}")

    if isinstance(node, Call):
        f = env.get(node.fn)
        if f is None:
            raise NameError(f"function {node.fn!r} not in the plot default env")
        args = [eval_node(a, data, env) for a in node.args]
        kwargs = {k: eval_node(v, data, env) for k, v in (node.kwargs or {}).items()}
        return f(*args, **kwargs)

    if isinstance(node, Subscript):
        target = _arr(eval_node(node.obj, data, env))
        idx = [eval_node(a, data, env) for a in node.idx]
        if len(idx) == 1:
            return target[_arr(idx[0])]
        return target[tuple(_arr(i) for i in idx)]

    raise TypeError(f"unhandled formula node type: {type(node).__name__}")


def eval_side(node, data: pl.DataFrame | None, env: dict | None = None):
    """Evaluate one side of a formula. Returns ``(values, label)``.

    ``values`` is a polars Series (when the result is a raw column — preserves
    dtype for downstream dispatch) or a numpy array (for any computed expression).
    ``label`` is a string suitable for an axis label, derived via
    ``hea.formula.deparse``.
    """
    from ..formula import deparse

    full_env = {**DEFAULT_ENV, **(env or {})}
    out = eval_node(node, data, full_env)
    label = deparse(node)
    if isinstance(out, pl.Series):
        return out, label
    return np.asarray(out), label

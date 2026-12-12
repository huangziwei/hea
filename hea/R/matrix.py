"""R's base matrix / frame utilities: row/col sums and means, ``apply``,
``rbind`` / ``cbind`` / ``sweep`` / ``expand.grid`` / ``matrix`` / ``rep``,
plus the renamed ``R_range`` / ``R_round`` (Python-builtin clashes).
"""

from __future__ import annotations

import itertools

import numpy as np
import polars as pl

from .._rsum import r_colsums, r_rowsums
from ._shared import NamedVector


def _to_2d(x) -> np.ndarray:
    """Promote DataFrame/list/array to a 2-D numpy array."""
    if isinstance(x, pl.DataFrame):
        return x.to_numpy()
    arr = np.asarray(x)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return arr


def rowSums(x, na_rm=False):
    """R: per-row sum, accumulated over the columns in order in ``LDOUBLE``
    (``do_colsum``). Returns a 1-D numpy array."""
    return r_rowsums(_to_2d(x).astype(float), na_rm=na_rm)


def colSums(x, na_rm=False):
    """R: per-column sum, accumulated over the rows in order in ``LDOUBLE``
    (``do_colsum``). Returns a 1-D numpy array."""
    return r_colsums(_to_2d(x).astype(float), na_rm=na_rm)


def rowMeans(x, na_rm=False):
    """R: per-row mean, ``rowSums`` divided by the number of columns (or of
    non-missing entries when ``na_rm``). Returns a 1-D numpy array."""
    return r_rowsums(_to_2d(x).astype(float), na_rm=na_rm, mean=True)


def colMeans(x, na_rm=False):
    """R: per-column mean, ``colSums`` divided by the number of rows (or of
    non-missing entries when ``na_rm``); no second correction pass, unlike
    ``mean``. Returns a 1-D numpy array."""
    return r_colsums(_to_2d(x).astype(float), na_rm=na_rm, mean=True)


def apply(X, MARGIN, FUN, *args, **kwargs):
    """R: ``apply(X, MARGIN, FUN, ...)``.

    MARGIN=1 → over rows, MARGIN=2 → over columns. Returns numpy array
    of FUN-results stacked; loses R's name attribute (Python has no
    named-vector primitive).
    """
    arr = _to_2d(X)
    results = []
    if MARGIN == 2:
        for j in range(arr.shape[1]):
            results.append(FUN(arr[:, j], *args, **kwargs))
    else:
        for i in range(arr.shape[0]):
            results.append(FUN(arr[i, :], *args, **kwargs))
    return np.asarray(results)


def rbind(*args):
    """R: row-bind. Concatenates 1-D vectors or 2-D arrays vertically."""
    if all(isinstance(a, pl.DataFrame) for a in args):
        return pl.concat(args, how="vertical")
    arrs = [np.atleast_2d(np.asarray(a)) for a in args]
    return np.vstack(arrs)


def cbind(*args):
    """R: column-bind. Concatenates vectors as columns of a matrix.

    Frames follow ``cbind.data.frame``, which delegates to R's
    ``data.frame()``: the result height is the tallest input, and a shorter
    block is recycled to it — ``rep(x, length.out = nr)``, i.e. tiled
    cyclically — but only when its height divides the tallest exactly.
    Anything else raises.
    """
    if all(isinstance(a, pl.DataFrame) for a in args):
        heights = [a.height for a in args]
        nr = max(heights) if heights else 0
        blocks = []
        for a in args:
            if a.height == nr:
                blocks.append(a)
            elif a.height > 0 and nr % a.height == 0:
                blocks.append(a[np.arange(nr) % a.height])
            else:
                uniq = list(dict.fromkeys(heights))
                raise ValueError(
                    "arguments imply differing number of rows: "
                    + ", ".join(str(h) for h in uniq)
                )
        return pl.concat(blocks, how="horizontal")
    arrs = []
    for a in args:
        arr = np.asarray(a)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        arrs.append(arr)
    max_rows = max(a.shape[0] for a in arrs)
    arrs = [
        np.broadcast_to(a, (max_rows, a.shape[1])) if a.shape[0] == 1 else a
        for a in arrs
    ]
    return np.hstack(arrs)


def sweep(x, MARGIN, STATS, FUN="-"):
    """R: sweep out a summary statistic along a margin.

    ``MARGIN=1`` sweeps along rows, ``MARGIN=2`` along columns. ``FUN``
    is the operator name (``"-"``, ``"+"``, ``"*"``, ``"/"``).
    """
    arr = _to_2d(x).astype(float)
    stats = np.asarray(STATS, dtype=float).ravel()
    if MARGIN == 2:
        op_arr = stats[np.newaxis, :]
    else:
        op_arr = stats[:, np.newaxis]
    ops = {"-": np.subtract, "+": np.add, "*": np.multiply, "/": np.divide}
    op = ops.get(FUN, FUN if callable(FUN) else ops["-"])
    return op(arr, op_arr)


def expand_grid(**kwargs):
    """R: ``expand.grid(...)``. Cartesian product of named inputs.

    Returns a polars DataFrame whose columns are the named args. R's
    column ordering: first arg varies fastest; we match that.
    """
    if not kwargs:
        return pl.DataFrame()
    keys = list(kwargs.keys())
    values = []
    for v in kwargs.values():
        if isinstance(v, (str, bytes)) or not hasattr(v, "__iter__"):
            values.append([v])
        else:
            values.append(list(v))
    rev_values = list(reversed(values))
    rows = list(itertools.product(*rev_values))
    rows = [tuple(reversed(r)) for r in rows]
    cols = {k: [r[i] for r in rows] for i, k in enumerate(keys)}
    return pl.DataFrame(cols)


def R_range(x, na_rm=False):
    """R: ``range(x)`` — ``[min(x), max(x)]``. Named ``R_range`` to avoid
    colliding with Python's builtin ``range``; the translator routes R's
    ``range()`` here via the FUNCTION_TABLE registry.
    """
    if isinstance(x, (pl.Expr, pl.Series)):
        return [x.min(), x.max()]
    arr = np.asarray(x, dtype=float)
    if na_rm:
        arr = arr[~np.isnan(arr)]
    return [float(arr.min()), float(arr.max())]


def _flatten_to_values(x) -> np.ndarray:
    """Flatten an R-shaped argument to a 1-D numpy array."""

    if isinstance(x, NamedVector):
        return x.values
    if isinstance(x, pl.Series):
        return x.to_numpy().ravel()
    if isinstance(x, np.ndarray):
        return x.ravel()
    if isinstance(x, (list, tuple)):
        parts: list[np.ndarray] = []
        for item in x:
            if isinstance(item, NamedVector):
                parts.append(item.values)
            elif isinstance(item, pl.Series):
                parts.append(item.to_numpy().ravel())
            elif isinstance(item, np.ndarray):
                parts.append(item.ravel())
            elif isinstance(item, (list, tuple)):
                parts.append(_flatten_to_values(item))
            else:
                parts.append(np.asarray([item]))
        return np.concatenate(parts) if parts else np.asarray([])
    return np.asarray([x])


def rep(x, times=1, each=1, length_out=None):
    """R: ``rep(x, times, each, length.out)`` — repeat values.

    Semantics:

    - ``each=N`` repeats each element ``N`` times in place
      (``rep(c(1,2), each=3) → c(1,1,1,2,2,2)``).
    - ``times=N`` repeats the (already-each-expanded) vector ``N`` times
      (``rep(c(1,2), 3) → c(1,2,1,2,1,2)``).
    - ``length.out`` truncates / cycles to that length, overriding
      ``times`` when set.

    Flattens any list-with-vector input (the translator emits R's
    ``c(scalar, vec)`` as a Python list, so ``rep([0, named_vec], …)``
    needs to be equivalent to R's ``rep(c(0, named_vec), …)``).
    """
    arr = _flatten_to_values(x)
    arr = np.repeat(arr, int(each))
    out = np.tile(arr, int(times))
    if length_out is not None:
        n = int(length_out)
        if n <= len(out):
            return out[:n]
        reps = -(-n // max(len(out), 1))
        return np.tile(out, reps)[:n]
    return out


def R_round(x, digits=0):
    """R: ``round(x, digits)`` — vectorized over containers.

    Named ``R_round`` to avoid colliding with Python's builtin ``round``;
    the translator routes R's ``round()`` here via FUNCTION_TABLE.
    Scalars, arrays, dicts (named vectors), Series and the float columns
    of a DataFrame take nmath's ``fround`` (:func:`hea.R.nmath.fround_vec`),
    R's algorithm bit for bit; a ``pl.Expr`` stays a native polars
    ``round`` so it runs inside the query engine. A vector ``digits`` is
    recycled against a vector ``x``, as R's ``do_Math2`` does.
    """
    from .nmath import fround, fround_vec

    if np.ndim(digits) and not isinstance(x, dict | pl.Expr | pl.Series | pl.DataFrame):
        xa = np.asarray(x, dtype=float).ravel()
        da = np.asarray(digits, dtype=float).ravel()
        n = max(xa.size, da.size) if xa.size and da.size else 0
        return np.array(
            [
                fround(u, v)
                for u, v in zip(np.resize(xa, n).tolist(), np.resize(da, n).tolist())
            ],
            dtype=float,
        )
    d = float(digits)
    if isinstance(x, dict):
        return {k: float(fround_vec(v, d)) for k, v in x.items()}
    if isinstance(x, pl.Expr):
        return x.round(int(d))
    if isinstance(x, pl.Series):
        return _round_series(x, d)
    if isinstance(x, pl.DataFrame):
        return x.with_columns(
            _round_series(x[c], d)
            for c in x.columns
            if x.schema[c] in (pl.Float64, pl.Float32)
        )
    arr = np.asarray(x, dtype=float)
    if arr.shape == ():
        return float(fround_vec(arr, d))
    return fround_vec(arr, d)


def _round_series(x: pl.Series, d: float) -> pl.Series:
    """``fround`` over a numeric Series, nulls kept."""
    from .nmath import fround_vec

    out = pl.Series(x.name, fround_vec(x.cast(pl.Float64).to_numpy(), d))
    if x.null_count():
        out = pl.select(
            pl.when(pl.lit(x.is_null())).then(None).otherwise(pl.lit(out))
        ).to_series()
    return out.alias(x.name)


def matrix(data, nrow=None, ncol=None, byrow=False):
    """R: ``matrix(data, nrow, ncol, byrow=FALSE)``.

    Reshapes ``data`` to (nrow × ncol). Either ``nrow`` or ``ncol`` may
    be inferred from the other. R fills column-major (``byrow=FALSE``);
    we match that default.

    ``None`` / ``NA`` data fills with ``float64`` NaN — R's ``matrix(NA,
    r, c)`` creates a numeric matrix that downstream assignments mutate
    in-place. Object dtype (what ``np.asarray(None)`` gives) would
    break later integer indexing.
    """
    if data is None:
        arr = np.array([np.nan], dtype=float)
    else:
        arr = np.asarray(data).ravel()
        if arr.dtype == object:
            try:
                arr = np.asarray(
                    [np.nan if v is None else v for v in arr.tolist()],
                    dtype=float,
                )
            except (TypeError, ValueError):
                pass  # leave as object; downstream may want strings/factors
    if nrow is None and ncol is None:
        return arr.reshape(-1, 1)
    if nrow is None:
        nrow = -(-arr.size // ncol)
    if ncol is None:
        ncol = -(-arr.size // nrow)
    if arr.size < nrow * ncol:
        reps = -(-(nrow * ncol) // arr.size)
        arr = np.tile(arr, reps)[: nrow * ncol]
    elif arr.size > nrow * ncol:
        arr = arr[: nrow * ncol]
    order = "C" if byrow else "F"
    return arr.reshape(nrow, ncol, order=order)

"""R-shaped summary reductions: ``mean`` / ``median`` / ``var`` / ``sd``,
``quantile`` / ``IQR``, ``cor`` / ``cov``; and ``ppoints``.

All default ``na_rm=True`` (diverges from R's ``na.rm=FALSE`` to match
polars' null-skip convention — hea's house default).
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl

from .._rformat import NA_REAL
from .._rquantile import r_median, r_quantile
from .._rsum import r_corcov, r_mean, r_var, r_var_complete


def mean(x, na_rm=True):
    """R: ``mean()`` — arithmetic mean.

    ``na_rm=True`` is hea's default — diverges from R's ``na.rm=FALSE``
    to match polars' null-skip convention (and what users almost always
    want). Pass ``na_rm=False`` to recover R's strict NA-in → NA-out
    behavior.

    Dispatches: ``pl.Expr`` → ``pl.Expr`` (scalar that broadcasts inside
    ``mutate``); ``pl.Series`` → Python scalar; list / ndarray → float.
    The eager paths compute R's ``real_mean`` (in-order sum, then a residual
    correction pass), so they agree with R to the last bit; the ``pl.Expr``
    path stays a native polars ``mean`` so it runs inside the query engine.
    """
    if isinstance(x, pl.Expr):
        if na_rm:
            return x.mean()
        return pl.when(x.is_null().any()).then(None).otherwise(x.mean())
    if isinstance(x, pl.Series):
        if not na_rm and x.null_count() > 0:
            return None
        if x.len() - x.null_count() == 0:
            return None
        return r_mean(x.drop_nulls().cast(pl.Float64).to_numpy())
    arr = np.asarray(x, dtype=float).ravel()
    if na_rm:
        arr = arr[~np.isnan(arr)]
    return r_mean(arr)


def median(x, na_rm=True):
    """R: ``median()`` — 50th percentile.

    ``na_rm=True`` default — see :func:`mean` for the rationale. Eager
    input takes stats' ``median.default`` (:func:`hea._rquantile.r_median`),
    so an even count averages the two middle values with R's two-pass
    ``mean``; a ``pl.Expr`` stays a polars ``median``.
    """
    if isinstance(x, pl.Expr):
        if na_rm:
            return x.median()
        return pl.when(x.is_null().any()).then(None).otherwise(x.median())
    if isinstance(x, pl.Series):
        if not na_rm and x.null_count() > 0:
            return None
        x = x.drop_nulls().cast(pl.Float64).to_numpy()
    return r_median(x, na_rm=na_rm)


def var(x, y=None, na_rm=True):
    """R: variance with N-1 denominator. ``var(x, y)`` returns covariance,
    and ``var`` of a matrix or data frame its covariance matrix.

    ``na_rm=True`` default — see :func:`mean` for the rationale.
    Dispatches like :func:`mean` for the unary form. The eager paths are
    stats' C ``cov`` (:func:`hea._rsum.r_corcov`): ``na_rm=False`` its
    ``"everything"`` path (NA when any entry is), ``na_rm=True`` its
    ``"na.or.complete"`` path, whose accumulation R's build compiles
    differently, so each agrees with R to the last bit; the ``pl.Expr`` path
    stays a native polars ``var``. The binary form delegates to :func:`cov`.
    """
    if y is not None:
        return cov(x, y, na_rm=na_rm)
    if isinstance(x, pl.Expr):
        if na_rm:
            return x.var(ddof=1)
        return pl.when(x.is_null().any()).then(None).otherwise(x.var(ddof=1))
    if isinstance(x, pl.Series):
        if not na_rm and x.null_count() > 0:
            return None
        if x.len() - x.null_count() < 2:
            return None
        x = x.drop_nulls().cast(pl.Float64).to_numpy()
    if isinstance(x, pl.DataFrame) or np.ndim(x) == 2:
        return cov(x, na_rm=na_rm)
    return _var_eager(x, na_rm)


def _var_eager(x, na_rm: bool) -> float:
    """``var(x, na.rm = na_rm)`` for a double vector, through the port of
    the C ``cov`` path R takes."""
    arr = np.asarray(x, dtype=float).ravel()
    if na_rm:
        return r_var_complete(arr)
    if np.isnan(arr).any():
        return float("nan")
    return r_var(arr)


def sd(x, na_rm=True):
    """R: standard deviation, N-1 denominator: ``sqrt(var(x, na.rm))``.

    ``na_rm=True`` default — see :func:`mean` for the rationale. The eager
    paths take :func:`var`'s ports of R's C ``cov``.
    """
    if isinstance(x, pl.Expr):
        if na_rm:
            return x.std(ddof=1)
        return pl.when(x.is_null().any()).then(None).otherwise(x.std(ddof=1))
    if isinstance(x, pl.Series):
        if not na_rm and x.null_count() > 0:
            return None
        if x.len() - x.null_count() < 2:
            return None
        x = x.drop_nulls().cast(pl.Float64).to_numpy()
    return math.sqrt(_var_eager(x, na_rm))


def IQR(x, na_rm=True, type=7):
    """R: ``IQR()`` — interquartile range, ``Q3 - Q1``.

    Mirrors ``stats::IQR(x, na.rm, type = 7)`` — but ``na_rm`` defaults
    to ``True`` (matches the rest of hea's R-shaped API; diverges from
    R's ``na.rm=FALSE``). Eager input takes R's ``quantile.default``
    (:func:`hea._rquantile.r_quantile`) for all nine types; a ``pl.Expr``
    stays a polars ``quantile``, which has R's type 7 only.

    Parameters
    ----------
    x : str | pl.Expr | pl.Series | list | tuple | ndarray
        Column name (resolved to ``pl.col(name)``), or any vector-shape
        input.
    na_rm : bool, default True
        Drop nulls / NaN before computing. Pass ``False`` for R's
        strict NA-in → null-out behavior (hea is more graceful than R,
        which raises in that case).
    type : int in 1..9, default 7
        R's quantile algorithm. ``type=7`` is the dplyr/R default.

    Returns
    -------
    pl.Expr (for Expr/str input — broadcast inside ``mutate``),
    Python float (for Series / list / ndarray; ``None`` for a Series
    with nulls and ``na_rm=False``, NaN for an array with NaN).
    """
    if not (1 <= int(type) <= 9):
        raise ValueError(f"IQR(type={type}): expected an integer in 1..9.")

    if isinstance(x, str):
        x = pl.col(x)

    if isinstance(x, pl.Expr):
        if int(type) != 7:
            raise NotImplementedError(
                f"IQR(Expr, type={type}): polars only supports linear "
                "interpolation (type=7) for Expr. Materialize the column "
                "(a Series or an array) for other types."
            )
        diff = x.quantile(0.75, interpolation="linear") - x.quantile(
            0.25, interpolation="linear"
        )
        if na_rm:
            return diff
        return pl.when(x.is_null().any()).then(None).otherwise(diff)

    if isinstance(x, pl.Series):
        if not na_rm and x.null_count() > 0:
            return None
        x = x.drop_nulls().cast(pl.Float64).to_numpy()

    arr = np.asarray(x, dtype=float).ravel()
    if na_rm:
        arr = arr[~np.isnan(arr)]
    elif np.isnan(arr).any():
        return float("nan")
    q1, q3 = r_quantile(arr, [0.25, 0.75], type=int(type))
    return float(q3 - q1)


def ppoints(n, a=None) -> np.ndarray:
    """R: ``ppoints(n, a = if (n <= 10) 3/8 else 1/2)``, the probabilities
    ``(1:n - a) / (n + 1 - 2a)`` at which ``qqnorm`` evaluates ``qnorm``;
    a vector ``n`` stands for its length."""
    if not np.isscalar(n):
        n = len(n)
    if a is None:
        a = 3 / 8 if n <= 10 else 1 / 2
    if n > 0:
        return (np.arange(1, int(n) + 1) - a) / (n + 1 - 2 * a)
    return np.array([], dtype=float)


def quantile(x, probs=(0, 0.25, 0.5, 0.75, 1.0), na_rm=True, type=7):
    """R: ``quantile(x, probs, type)``, ``names = FALSE``.

    ``na_rm=True`` default — see :func:`mean` for the rationale. Eager
    input takes R's ``quantile.default``
    (:func:`hea._rquantile.r_quantile`), every type; a ``pl.Expr`` stays a
    polars ``quantile`` (type 7 only, one scalar ``probs``) so it runs in
    the query engine. With ``na_rm=False`` a Series with nulls gives
    ``None`` and an array with NaN gives NaN, where R raises.
    """
    is_scalar = np.isscalar(probs)
    if isinstance(x, pl.Expr):
        if not is_scalar:
            raise TypeError(
                "quantile(): list-of-probs only supported for eager inputs; "
                "for Expr input, call quantile(col, p) with a scalar p"
            )
        if int(type) != 7:
            raise NotImplementedError(
                f"quantile(Expr, type={type}): polars only supports linear "
                "interpolation (type=7) for Expr. Materialize the column "
                "(a Series or an array) for other types."
            )
        q = x.quantile(probs, interpolation="linear")
        if na_rm:
            return q
        return pl.when(x.is_null().any()).then(None).otherwise(q)
    if isinstance(x, pl.Series):
        if not na_rm and x.null_count() > 0:
            return None
        x = x.drop_nulls().cast(pl.Float64).to_numpy()
    arr = np.asarray(x, dtype=float).ravel()
    if na_rm:
        arr = arr[~np.isnan(arr)]
    elif np.isnan(arr).any():
        q = np.full(np.size(probs), np.nan)
        return float(q[0]) if is_scalar else q
    q = r_quantile(arr, probs, type=int(type))
    return float(q[0]) if is_scalar else q


def cor(x, y=None, na_rm=True, use=None, method="pearson"):
    """R: ``cor(x, y, use, method)``. ``cor(matrix)`` or ``cor(x, y)``.

    ``use`` is R's (``"everything"``, ``"all.obs"``, ``"complete.obs"``,
    ``"na.or.complete"``, ``"pairwise.complete.obs"``, partially matched);
    left ``None`` it follows ``na_rm``, ``"na.or.complete"`` when true (the
    house default — see :func:`mean`) and ``"everything"`` when false.
    ``method`` is ``"pearson"``, ``"kendall"`` or ``"spearman"``, partially
    matched: the rank methods rank each column (``rank(na.last = "keep")``)
    on the rows ``use`` keeps, and Kendall's tau is cov.c's sign sums. The
    eager paths are stats' C ``cor`` (:func:`hea._rsum.r_corcov`), bit for
    bit: two vectors give a float, a matrix or data frame (or a matrix
    ``y``) the correlation matrix. Two ``pl.Expr`` dispatch to
    ``pl.corr``, Pearson only.
    """
    if isinstance(x, pl.Expr) or isinstance(y, pl.Expr):
        if _match_cor_method(method) != "pearson":
            raise NotImplementedError("cor(Expr): method must be 'pearson'")
        a = x if isinstance(x, pl.Expr) else pl.lit(pl.Series(x))
        b = y if isinstance(y, pl.Expr) else pl.lit(pl.Series(y))
        if na_rm:
            mask = ~(a.is_null() | b.is_null())
            a, b = a.filter(mask), b.filter(mask)
        return pl.corr(a, b, method="pearson")
    return _corcov(x, y, na_rm, use, cor=True, method=method)


def cov(x, y=None, na_rm=True, use=None, method="pearson"):
    """R: ``cov(x, y, use, method)``, the N-1 denominator. Eager-only —
    polars has no top-level covariance expression. For an Expr-context
    covariance use ``((x - x.mean()) * (y - y.mean())).sum() / (n - 1)``.

    ``use``, ``na_rm`` and ``method`` as in :func:`cor`, but a rank method
    refuses ``"pairwise.complete.obs"`` as R does; Kendall's is the sum of
    sign products over ordered pairs of rows. stats' C ``cov``
    (:func:`hea._rsum.r_corcov`), bit for bit.
    """
    return _corcov(x, y, na_rm, use, cor=False, method=method)


def _match_cor_method(method: str) -> str:
    """``match.arg(method)`` against R's ``c("pearson", "kendall",
    "spearman")``."""
    hits = [m for m in ("pearson", "kendall", "spearman") if m.startswith(method)]
    if not method or len(hits) != 1:
        raise ValueError("'arg' should be one of “pearson”, “kendall”, “spearman”")
    return hits[0]


def _rank_keep(v: np.ndarray) -> np.ndarray:
    """``rank(v, na.last = "keep")``: the average ranks of the values that
    are not NA, NA left in place."""
    from .htest import _avg_rank

    out = np.full(v.shape, np.nan)
    ok = ~np.isnan(v)
    out[ok] = _avg_rank(v[ok])
    return out


def _cor_rank(u: np.ndarray) -> np.ndarray:
    """``cor``'s ``Rank``: each column of a matrix ranked, but a one-row
    matrix is its ``row()``, ones."""
    if u.size == 0:
        return u
    if u.ndim == 2:
        if u.shape[0] > 1:
            return np.column_stack([_rank_keep(u[:, j]) for j in range(u.shape[1])])
        return np.ones(u.shape)
    return _rank_keep(u)


def _corcov(x, y, na_rm, use, *, cor: bool, method: str = "pearson"):
    """R's ``cor``/``cov`` wrapper: data frames as matrices, the refusal of
    a lone vector, the rank transform of a rank method on the rows ``use``
    keeps, then the C routine; a length-1 result as a float."""
    if use is None:
        use = "na.or.complete" if na_rm else "everything"
    from .._rsum import _COR_USES

    hits = [k for k, u in enumerate(_COR_USES) if u == use] or [
        k for k, u in enumerate(_COR_USES) if use and u.startswith(use)
    ]
    if len(hits) != 1:
        raise ValueError("invalid 'use' argument")
    na_method = hits[0] + 1
    method = _match_cor_method(method)
    xa = _as_numeric(x)
    ya = None if y is None else _as_numeric(y)
    if ya is None and xa.ndim != 2:
        raise ValueError("supply both 'x' and 'y' or a matrix-like 'x'")
    kendall = method == "kendall"
    if method == "pearson":
        out = r_corcov(xa, ya, use=use, cor=cor)
    elif na_method in (2, 5):
        if ya is None:
            xa = _cor_rank(xa[~np.isnan(xa).any(axis=1)])
        else:
            keep = ~np.isnan(xa.reshape(len(xa), -1)).any(axis=1)
            keep &= ~np.isnan(ya.reshape(len(ya), -1)).any(axis=1)
            xa, ya = _cor_rank(xa[keep]), _cor_rank(ya[keep])
        out = r_corcov(xa, ya, use=use, cor=cor, kendall=kendall)
    elif na_method != 3:
        xa = _cor_rank(xa)
        ya = None if ya is None else _cor_rank(ya)
        out = r_corcov(xa, ya, use=use, cor=cor, kendall=kendall)
    elif not cor:
        raise ValueError("cannot handle 'pairwise.complete.obs'")
    else:
        out = _cor_rank_pairwise(xa, ya, kendall)
    return float(out[0]) if out.ndim == 1 and out.size == 1 else out


def _cor_rank_pairwise(xa: np.ndarray, ya, kendall: bool) -> np.ndarray:
    """``cor``'s rank correlations with ``"pairwise.complete.obs"``: each
    pair of columns on its complete rows, ranked there, then C ``cor`` with
    ``"all.obs"``; NA where no row is complete. With ``y`` absent the lower
    triangle is filled and mirrored (``r + t(r) - diag(diag(r))``)."""

    def one(a, b):
        ok = ~(np.isnan(a) | np.isnan(b))
        if not ok.any():
            return NA_REAL
        return float(
            r_corcov(_rank_keep(a[ok]), _rank_keep(b[ok]), "all.obs", True, kendall)[0]
        )

    if ya is None:
        ncx = xa.shape[1]
        if ncx == 0:
            raise ValueError("'x' is empty")
        r = np.zeros((ncx, ncx))
        for i in range(ncx):
            for j in range(i + 1):
                r[i, j] = one(xa[:, i], xa[:, j])
        return r + r.T - np.diag(np.diag(r))
    if xa.size == 0 or ya.size == 0:
        raise ValueError("both 'x' and 'y' must be non-empty")
    matrix_result = xa.ndim == 2 or ya.ndim == 2
    X = xa if xa.ndim == 2 else xa.reshape(-1, 1)
    Y = ya if ya.ndim == 2 else ya.reshape(-1, 1)
    r = np.array(
        [[one(X[:, i], Y[:, j]) for j in range(Y.shape[1])] for i in range(X.shape[1])]
    ).reshape(X.shape[1], Y.shape[1])
    return r if matrix_result else r.ravel()


def _as_numeric(v) -> np.ndarray:
    """A vector, matrix, Series or DataFrame as a float array (nulls NaN)."""
    if isinstance(v, pl.DataFrame):
        return v.cast(pl.Float64).to_numpy()
    if isinstance(v, pl.Series):
        return v.cast(pl.Float64).to_numpy()
    return np.asarray(v, dtype=float)

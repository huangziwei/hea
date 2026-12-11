"""R's base vector helpers — sequence construction, sorting, set ops,
cumulative ops, binning.

* ``seq`` / ``seq_len`` / ``seq_along`` — sequence constructors (0-based;
  diverges from R for ``1:n`` muscle memory — use ``seq(1, n)`` for that).
* ``rev`` / ``sort`` / ``order`` — reverse, sort, permutation indices.
* ``which`` / ``which_max`` / ``which_min`` — boolean → indices (0-based).
* ``cumsum`` / ``cumprod`` / ``cummax`` / ``cummin`` / ``diff``.
* ``unique`` / ``duplicated`` / ``tabulate``.
* ``cut`` / ``findInterval`` — bin a numeric vector to a factor / index.
* ``approx`` / ``approxfun`` — linear and constant interpolation (stats).
* ``splinefun`` — cubic spline interpolation (stats).
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import polars as pl

from .._dispatch import rs_fn
from .._rformat import NA_REAL
from .._rpow import _r_div
from ._shared import _as_array, _pmatch, _rfma, _rfma_vec, match_arg


def seq(*args, from_=None, to=None, by=None, length_out=None, along_with=None):
    """R: ``seq()`` (``seq.default``), with R's arguments ``from``, ``to``,
    ``by``, ``length.out`` and ``along.with`` given in that order or by name
    (``from_`` for ``from``).

    The forms with one argument are 0-based to match Python indexing,
    unlike R's 1-based ones: ``seq(n)`` is ``0, 1, …, n-1`` (R's ``1:n``),
    ``seq(along_with=x)`` is ``0, …, len(x)-1`` and ``seq(length_out=n)``
    is ``0, …, n-1``. Every other form is R's: ``seq(from, to)`` is
    ``from:to``, inclusive, so ``seq(1, n)`` is ``1, …, n``; ``by`` steps
    from ``from``; ``length_out`` spaces the values evenly, starting from
    ``from`` (default 1) in steps of ``by`` (default 1) when ``to`` is not
    given and ending at ``to`` when ``from`` is not. A Python ``int`` is an
    R integer: integer arguments give an integer sequence where R's does."""
    vals = {
        "from_": from_,
        "to": to,
        "by": by,
        "length_out": length_out,
        "along_with": along_with,
    }
    if len(args) > len(vals):
        raise TypeError(f"seq() takes at most {len(vals)} positional arguments")
    for name, v in zip(vals, args):
        if vals[name] is not None:
            raise TypeError(f"seq(): {name} given both by position and by name")
        vals[name] = v
    from_, to, by, length_out, along_with = vals.values()
    miss_from, miss_to, miss_by = from_ is None, to is None, by is None
    one = sum(v is not None for v in vals.values()) == 1
    if one and not miss_from:
        if np.ndim(from_) == 0 and not isinstance(from_, str):
            if not math.isfinite(float(from_)):
                raise ValueError("'from' must be a finite number")
            return np.arange(int(from_))
        return np.arange(len(from_))
    intn1 = False
    if along_with is not None:
        length_out = len(along_with)
        if one:
            return np.arange(length_out)
        intn1 = True
    elif length_out is not None:
        if np.ndim(length_out):
            lo = list(np.asarray(length_out).ravel())
            if not lo:
                raise ValueError("'length.out' must be of length 1")
            warnings.warn(
                "first element used of 'length.out' argument", UserWarning, stacklevel=2
            )
            length_out = lo[0]
        intn1 = _is_logint(length_out)
        if not intn1:
            length_out = float(np.ceil(float(length_out)))
    from_ = 1.0 if miss_from else _seq_endpoint(from_, "from")
    to = 1.0 if miss_to else _seq_endpoint(to, "to")
    if length_out is None:
        if miss_by:
            return _seq_colon(from_, to)
        return _seq_by(from_, to, by)
    lout = length_out
    if not math.isfinite(float(lout)) or lout < 0:
        raise ValueError("'length.out' must be a non-negative number")
    if lout == 0:
        return np.array([], dtype=np.int64)
    if one:
        return np.arange(int(lout))
    if miss_by:
        if miss_to:
            to = float(from_) + (float(lout) - 1.0)
            intdel = intn1 and _is_logint(from_) and to <= _INT_MAX
            if intdel:
                to = int(to)
        else:
            intdel = _is_logint(to)
        if miss_from:
            from_ = float(to) - (float(lout) - 1.0)
            if intdel:
                intdel = intn1 and from_ >= -_INT_MAX
                if intdel:
                    from_ = int(from_)
        elif intdel:
            intdel = _is_logint(from_)
        n = int(lout)
        if n <= 2:
            return np.array([from_, to])[:n]
        if from_ == to:
            return np.full(n, from_)
        n1 = n - 1
        if intdel and intn1 and from_ % n1 == to % n1:
            step = to // n1 - from_ // n1
            return np.cumsum(np.r_[from_, np.full(n1, step)])
        return _seq_default_length_out(float(from_), float(to), n)
    n = int(lout)
    nby = np.size(by)
    naby = nby == 1 and not _is_logint(by) and math.isnan(float(by))
    intby = _is_logint(by)
    if miss_to:
        integer = intby and _is_logint(from_)
        if integer and nby and not naby:
            end = from_ + (float(lout) - 1.0) * by
            integer = -_INT_MAX <= end <= _INT_MAX
        if integer and n > 2 and nby == 1 and not naby:
            return np.cumsum(np.r_[from_, np.full(n - 1, by)])
        if intby and not integer:
            by = float(by)
        return from_ + np.arange(n) * by
    if miss_from:
        integer = intby and _is_logint(to)
        if integer and nby and not naby:
            from_ = to - (float(lout) - 1.0) * by
            integer = -_INT_MAX <= from_ <= _INT_MAX
        if integer and n > 2 and nby == 1 and not naby:
            return np.cumsum(np.r_[int(from_), np.full(n - 1, by)])
        if intby and not integer:
            by = float(by)
        return to - np.arange(n - 1, -1, -1) * by
    raise ValueError("too many arguments")


def _seq_endpoint(v, name: str):
    """``seq.default``'s check of ``from``/``to``: one value (text read as
    a number), finite; an integer stays an integer."""
    if np.ndim(v):
        if np.size(v) != 1:
            raise ValueError(f"'{name}' must be of length 1")
        v = np.asarray(v).ravel()[0]
        v = int(v) if _is_logint(v) else float(v)
    if isinstance(v, str):
        try:
            v = float(v)
        except ValueError:
            v = math.nan
    if not math.isfinite(float(v)):
        raise ValueError(f"'{name}' must be a finite number")
    return v


_FLT_EPSILON = 1.1920928955078125e-07
_DBL_EPSILON = 2.220446049250313e-16
_INT_MAX = 2147483647


def _is_logint(v) -> bool:
    return isinstance(v, (int, np.integer, np.bool_))


def _seq_colon(n1, n2) -> np.ndarray:
    """R's ``from:to`` (seq.c's ``seq_colon``): whole-number endpoints give
    the integer range; otherwise ``floor(|to - from| + 1 + FLT_EPSILON)``
    terms ``from ± i``, integer when ``from`` is a whole number."""
    n1 = float(n1)
    n2 = float(n2)
    if not (math.isfinite(n1) and math.isfinite(n2)):
        raise ValueError("NA/NaN argument")
    step = 1 if n1 <= n2 else -1
    if n1 == int(n1) and n2 == int(n2):
        return np.arange(int(n1), int(n2) + step, step)
    n = int(abs(n2 - n1) + 1 + _FLT_EPSILON)
    if n1 == int(n1) and abs(n1 + step * (n - 1)) <= _INT_MAX:
        return int(n1) + step * np.arange(n)
    return n1 + step * np.arange(n, dtype=float)


def _seq_by(frm, to, by) -> np.ndarray:
    """``seq.default(from, to, by)``: ``n = (to - from)/by`` terms past
    ``from`` (truncated after adding ``1e-10`` for doubles), ``from + i by``
    clamped to ``to`` so the last term cannot overshoot, and ``from`` alone
    when ``|to - from|`` is under ``100 eps`` of the larger endpoint."""
    if not math.isfinite(float(frm)):
        raise ValueError("'from' must be a finite number")
    if not math.isfinite(float(to)):
        raise ValueError("'to' must be a finite number")
    integer = _is_logint(frm) and _is_logint(to)
    dlt = to - (float(frm) if integer else frm)
    if dlt == 0 and to == 0:
        return np.array([to])
    if not _is_logint(by):
        integer = False
    elif not integer:
        by = float(by)
    finite_del = math.isfinite(float(dlt))
    if finite_del:
        n = _r_div(float(dlt), float(by))
    else:
        n = _r_div(float(to), float(by)) - _r_div(float(frm), float(by))
    if not math.isfinite(n):
        if not math.isnan(by) and by == 0 and dlt == 0:
            return np.array([frm])
        raise ValueError("invalid '(to - from)/by'")
    if n < 0:
        raise ValueError("wrong sign in 'by' argument")
    if n > _INT_MAX:
        raise ValueError("'by' argument is much too small")
    if finite_del and abs(dlt) / max(abs(to), abs(frm)) < 100 * _DBL_EPSILON:
        return np.array([frm])
    if integer:
        return int(frm) + np.arange(int(n) + 1) * int(by)
    n = int(n + 1e-10)
    i = np.arange(n + 1, dtype=float)
    if finite_del:
        x = float(frm) + i * float(by)
    else:
        x = (float(frm) / 4 + i * (float(by) / 4)) * 4
    return np.minimum(x, float(to)) if by > 0 else np.maximum(x, float(to))


def seq_len(n):
    """R: ``seq_len(n)`` → ``0, 1, …, n-1`` (0-based; differs from R's ``1:n``)."""
    return np.arange(int(n))


def seq_along(x):
    """R: ``seq_along(x)`` → ``0, 1, …, len(x)-1`` (0-based; differs from R)."""
    return np.arange(len(x))


def identity(x):
    """R: ``identity(x)``, ``x`` itself."""
    return x


def rev(x):
    """R: reverse element order."""
    if isinstance(x, pl.Expr):
        return x.reverse()
    if isinstance(x, (pl.Series, pl.DataFrame)):
        return x.reverse()
    if isinstance(x, list):
        return x[::-1]
    return np.asarray(x)[::-1]


def sort(x, decreasing=False):
    """R: ``sort(x, decreasing)``, missing values dropped (``na.last =
    NA``, the default)."""
    if isinstance(x, pl.Expr):
        return x.drop_nulls().sort(descending=decreasing)
    if isinstance(x, pl.Series):
        if x.dtype.is_float():
            x = x.drop_nans()
        return x.drop_nulls().sort(descending=decreasing)
    if isinstance(x, pl.DataFrame):
        raise TypeError("sort(DataFrame): pass a column name to .sort() instead")
    arr = np.asarray(x)
    if arr.dtype.kind == "f":
        arr = arr[~np.isnan(arr)]
    elif arr.dtype.kind == "O":
        arr = arr[np.array([v is not None for v in arr.tolist()], dtype=bool)]
    arr = np.sort(arr)
    return arr[::-1] if decreasing else arr


def order(*args, decreasing=False):
    """R: ``order()`` — permutation that sorts. Multi-key supported.

    Returns 0-based indices (Python convention; R returns 1-based).
    """
    if len(args) == 1:
        idx = np.argsort(np.asarray(args[0]), kind="stable")
    else:
        keys = [np.asarray(a) for a in args]
        idx = np.lexsort(list(reversed(keys)))
    return idx[::-1].copy() if decreasing else idx


def which(cond):
    """R: ``which()`` — indices where cond is True. 0-based."""
    return np.flatnonzero(np.asarray(cond))


def which_max(x):
    """R: ``which.max()`` — index of first max. 0-based.

    Dispatches: ``pl.Expr`` → scalar ``pl.Expr`` (broadcasts inside
    ``mutate``); ``pl.Series`` → Python int; list / ndarray → int.
    """
    if isinstance(x, pl.Expr):
        return x.arg_max()
    if isinstance(x, pl.Series):
        return x.arg_max()
    return int(np.argmax(np.asarray(x)))


def which_min(x):
    """R: ``which.min()`` — index of first min. 0-based. Dispatches like
    :func:`which_max`.
    """
    if isinstance(x, pl.Expr):
        return x.arg_min()
    if isinstance(x, pl.Series):
        return x.arg_min()
    return int(np.argmin(np.asarray(x)))


def cumsum(x):
    """R: ``cumsum()`` — cumulative sum.

    Dispatches like :func:`rank`: ``pl.Expr`` → ``pl.Expr`` (polars'
    ``cum_sum`` method, so it composes inside ``mutate``); ``pl.Series``
    → ``pl.Series``; list / tuple / ndarray → ``ndarray``, doubles summed
    as R sums them (from ``0.``, with R's NA/NaN rule).
    """
    if isinstance(x, pl.Expr):
        return x.cum_sum()
    if isinstance(x, pl.Series):
        return x.cum_sum()
    a = np.asarray(x)
    if a.dtype.kind == "f":
        from .._rsum import r_cumsum

        return r_cumsum(a.astype(float, copy=False))
    return np.cumsum(a)


def cumprod(x):
    """R: ``cumprod()`` — cumulative product. Dispatches like :func:`cumsum`."""
    if isinstance(x, pl.Expr):
        return x.cum_prod()
    if isinstance(x, pl.Series):
        return x.cum_prod()
    return np.cumprod(np.asarray(x))


def cummax(x):
    """R: ``cummax()`` — cumulative max. Dispatches like :func:`cumsum`."""
    if isinstance(x, pl.Expr):
        return x.cum_max()
    if isinstance(x, pl.Series):
        return x.cum_max()
    return np.maximum.accumulate(np.asarray(x))


def cummin(x):
    """R: ``cummin()`` — cumulative min. Dispatches like :func:`cumsum`."""
    if isinstance(x, pl.Expr):
        return x.cum_min()
    if isinstance(x, pl.Series):
        return x.cum_min()
    return np.minimum.accumulate(np.asarray(x))


def diff(x, lag=1, differences=1):
    """R: ``diff()`` — lagged and iterated differences."""
    arr = np.asarray(x)
    for _ in range(int(differences)):
        arr = arr[lag:] - arr[:-lag]
    return arr


def unique(x):
    """R: unique values, preserving order of first occurrence.

    Note: in an Expr context, the result has *shorter* length than the
    input — so it can't be used as a column inside ``mutate``. Use it
    inside ``summarize`` or assign to a separate frame instead.
    """
    if isinstance(x, pl.Expr):
        return x.unique(maintain_order=True)
    if isinstance(x, (pl.Series, pl.DataFrame)):
        return x.unique(maintain_order=True)
    arr = np.asarray(x)
    _, idx = np.unique(arr, return_index=True)
    return arr[np.sort(idx)]


def duplicated(x):
    """R: ``duplicated()`` — True for the 2nd+ occurrence of each value."""
    if isinstance(x, pl.Expr):
        return ~x.is_first_distinct()
    if isinstance(x, pl.Series):
        return ~x.is_first_distinct()
    arr = np.asarray(x)
    seen: set = set()
    out = np.zeros(arr.shape[0] if arr.ndim else 1, dtype=bool)
    for i, v in enumerate(arr.tolist() if arr.ndim else [arr.item()]):
        if v in seen:
            out[i] = True
        else:
            seen.add(v)
    return out


def tabulate(x, nbins=None):
    """R: ``tabulate()`` — counts of integer values in ``0..nbins-1``.

    0-based (Python convention; R / dplyr's ``tabulate()`` is 1-based):
    ``tabulate([0, 1, 1, 2])`` → ``[1, 2, 1]``.
    """
    arr = np.asarray(x, dtype=int)
    if nbins is None:
        nbins = int(arr.max()) + 1 if arr.size else 0
    if nbins == 0:
        return np.zeros(0, dtype=int)
    return np.bincount(arr, minlength=int(nbins))[: int(nbins)]


def cut(x, breaks, *, labels=None, right=True, include_lowest=False, dig_lab=3):
    """R: ``cut()`` (``cut.default``) — bin a numeric vector into intervals
    (a factor).

    Parameters
    ----------
    x : array-like
        Numeric vector to bin.
    breaks : int or array-like
        One value (a scalar or a vector of length one) is the number of
        intervals (two or more): ``seq.int`` over the range of ``x`` with
        the end breaks moved out by a thousandth of it (by a thousandth of
        ``|x|``, or of 1, when ``x`` is constant). Otherwise the cut points,
        sorted and required unique.
    labels : list, False, or None
        ``None`` (default): ``"(a,b]"`` / ``"[a,b)"`` labels from
        ``formatC(breaks, digits = d)`` for the first ``d`` from ``dig_lab``
        to 12 that tells adjacent breaks apart, else ``"Range_i"``. A list:
        custom labels (length must equal the number of intervals).
        ``False``: return integer codes instead of a factor (0-based,
        Python convention; ``NaN`` outside the breaks. R / dplyr's ``cut()``
        emits 1-based codes).
    right : bool, default True
        If True, bins are right-closed ``(a, b]`` (R's default). If False,
        left-closed ``[a, b)``.
    include_lowest : bool, default False
        If True, include the boundary value in the lowest bin (right=True)
        or in the highest bin (right=False), matching R's ``include.lowest``.
    dig_lab : int, default 3
        R's ``dig.lab``: the fewest significant digits the labels use.

    Returns
    -------
    pl.Series
        ``pl.Enum`` factor with the bin labels, or a numpy ``float64`` array
        of 0-based integer codes when ``labels=False``.
    """
    arr = np.asarray(x, dtype=float)
    if np.size(breaks) == 1:
        nbr = float(np.ravel(np.asarray(breaks, dtype=float))[0])
        if math.isnan(nbr) or nbr < 2:
            raise ValueError("invalid number of intervals")
        nb = int(nbr + 1)
        present = arr[~np.isnan(arr)]
        if present.size == 0:
            raise ValueError("cut(): no non-missing values to set breaks from")
        lo, hi = float(present.min()), float(present.max())
        dx = hi - lo
        if dx == 0:
            dx = abs(lo) if lo != 0 else 1.0
            breaks_arr = _seq_int_length_out(lo - dx / 1000, hi + dx / 1000, nb)
        else:
            breaks_arr = _seq_int_length_out(lo, hi, nb)
            breaks_arr[0] = lo - dx / 1000
            breaks_arr[-1] = hi + dx / 1000
    else:
        breaks_arr = np.asarray(breaks, dtype=float).ravel()
        breaks_arr = np.sort(breaks_arr[~np.isnan(breaks_arr)])
        nb = breaks_arr.size
    if np.unique(breaks_arr).size != nb:
        raise ValueError("'breaks' are not unique")
    n_bins = nb - 1
    if n_bins < 1:
        raise ValueError("cut(): need at least 2 break points")

    idx = np.digitize(arr, breaks_arr, right=right) - 1
    if include_lowest:
        if right:
            idx = np.where(arr == breaks_arr[0], 0, idx)
        else:
            idx = np.where(arr == breaks_arr[-1], n_bins - 1, idx)
    out_of_range = (idx < 0) | (idx >= n_bins) | np.isnan(arr)

    if labels is False:
        codes = idx.astype(float)
        codes[out_of_range] = np.nan
        return codes

    if labels is None:
        ok = False
        for dig in range(int(dig_lab), max(12, int(dig_lab)) + 1):
            ch = [_format_c_g(0.0 + b, dig) for b in breaks_arr.tolist()]
            ok = all(ch[i + 1] != ch[i] for i in range(n_bins))
            if ok:
                break
        if ok:
            lab_list = [
                f"({ch[i]},{ch[i + 1]}]" if right else f"[{ch[i]},{ch[i + 1]})"
                for i in range(n_bins)
            ]
            if include_lowest:
                if right:
                    lab_list[0] = "[" + lab_list[0][1:]
                else:
                    lab_list[-1] = lab_list[-1][:-1] + "]"
        else:
            lab_list = [f"Range_{i + 1}" for i in range(n_bins)]
    else:
        lab_list = [str(la) for la in labels]
        if len(lab_list) != n_bins:
            raise ValueError("number of intervals and length of 'labels' differ")

    result = [
        None if out_of_range[i] else lab_list[int(idx[i])] for i in range(len(arr))
    ]
    return pl.Series(result, dtype=pl.Utf8).cast(pl.Enum(lab_list))


def _format_c_g(v: float, digits: int) -> str:
    """``formatC(v, digits, width = 1)`` of a double: C's ``%.*g``, and
    ``as.character`` for a non-finite value."""
    if math.isnan(v):
        return "NaN"
    if math.isinf(v):
        return "Inf" if v > 0 else "-Inf"
    return f"{v:.{digits}g}"


def _seq_default_length_out(frm: float, to: float, n: int) -> np.ndarray:
    """``seq(from, to, length.out = n)`` of doubles (seq.R's
    ``seq.default``): ``c(from, from + seq_len(n - 2) * ((to - from)/(n -
    1)), to)``, each operation rounded on its own; ``from`` repeated when it
    equals ``to``; where ``to - from`` overflows, the same at a quarter of
    the size, scaled back; for ``n`` up to 2, ``c(from, to)[seq_len(n)]``."""
    if n > 2:
        if frm == to:
            return np.full(n, float(frm))
        n1 = n - 1
        i = np.arange(1, n - 1, dtype=float)
        dl = to - frm
        if math.isfinite(dl):
            return np.concatenate([[frm], frm + i * (dl / n1), [to]])
        f4, t4 = frm / 4, to / 4
        return np.concatenate([[f4], f4 + i * ((t4 - f4) / n1), [t4]]) * 4
    return np.array([frm, to], dtype=float)[:n]


def _length_out(n) -> int:
    """seq.c's ``length.out`` argument as ``do_seq`` reads it: a finite
    number above -0.5, rounded up."""
    rout = float(n)
    if not math.isfinite(rout):
        raise ValueError("'length.out' must be a finite number")
    if rout <= -0.5:
        raise ValueError("'length.out' must be a non-negative number")
    return math.ceil(rout)


def _seq_int_length_out(frm: float, to: float, lout: int) -> np.ndarray:
    """``seq.int(from, to, length.out = lout)`` of doubles (seq.c's
    ``do_seq``): the end points as given and ``from + i * by`` between, with
    ``by = (to - from) / (lout - 1)``; R's arm64 build fuses that
    multiply-add. Where ``to - from`` overflows, ``by`` is ``to/(lout - 1)
    - from/(lout - 1)`` and each value is computed at a quarter of its size
    and scaled back by 4."""
    if not math.isfinite(frm):
        raise ValueError("'from' must be a finite number")
    if not math.isfinite(to):
        raise ValueError("'to' must be a finite number")
    out = np.empty(lout)
    if lout > 0:
        out[0] = frm
    if lout > 1:
        out[-1] = to
    if lout > 2:
        nint = float(lout - 1)
        i = np.arange(1, lout - 1, dtype=float)
        rby = to - frm
        if math.isfinite(rby):
            out[1:-1] = _rfma_vec(i, rby / nint, frm)
        else:
            rby = to / nint - frm / nint
            out[1:-1] = np.ldexp(_rfma_vec(i, rby / 4.0, frm / 4.0), 2)
    return out


_DBL_MIN = 2.2250738585072014e-308
_DBL_MAX = 1.7976931348623157e308
# pretty.c's ``rounding_eps``
_PRETTY_EPS = 1e-10


def _r_pretty(
    lo: float,
    up: float,
    ndiv: int,
    min_n: int,
    shrink_sml: float,
    high_u_fact: tuple[float, float, float],
    eps_correction: int,
    return_bounds: bool,
) -> tuple[float, float, int, float]:
    """pretty.c's ``R_pretty``: the unit from ``{1, 2, 5, 10} * 10^k``
    nearest the cell ``(up - lo) / ndiv`` (biased by ``high_u_fact``
    ``= (h, h5, f_min)``), and ``(lo, up, ndiv, unit)``: the multiples of
    the unit covering ``[lo, up]`` (``ns * unit``, ``nu * unit``, or
    ``ns`` and ``nu`` themselves without ``return_bounds``) and their
    number of intervals, at least ``min_n``. R's arm64 build fuses
    ``1.5*h + .5`` and the two ``bound ± rounding_eps*unit`` thresholds;
    its ``pow(10, k)`` is ``__exp10(k)``, which on this libm equals
    ``pow`` at every integer ``k``."""
    h, h5, f_min = high_u_fact
    lo_, up_ = lo, up
    dx = up_ - lo_
    if dx == 0 and up_ == 0:
        cell = 1.0
        i_small = True
    else:
        cell = max(abs(lo_), abs(up_))
        U = 1 + (1 / (1 + h) if h5 >= _rfma(h, 1.5, 0.5) else 1.5 / (1 + h5))
        U *= max(1, ndiv) * _DBL_EPSILON
        i_small = dx < cell * U * 3
    if i_small:
        if cell > 10:
            cell = 9 + cell / 10
        cell *= shrink_sml
        if min_n > 1:
            cell /= min_n
    else:
        cell = dx
        if math.isfinite(dx):
            if ndiv > 1:
                cell /= ndiv
        elif ndiv < 2:
            warnings.warn(
                f"R_pretty(): infinite range; *ndiv={ndiv}, should have ndiv >= 2",
                UserWarning,
                stacklevel=3,
            )
        else:
            cell = up_ / ndiv - lo_ / ndiv
    subsmall = f_min * _DBL_MIN
    if subsmall == 0.0:
        subsmall = _DBL_MIN
    if cell < subsmall:
        if cell > 0:
            warnings.warn(
                f"R_pretty(): very small range 'cell'={cell:.3g}, "
                f"increased to {subsmall:g}",
                UserWarning,
                stacklevel=3,
            )
        cell = subsmall
    elif cell > _DBL_MAX / 1.25:
        warnings.warn(
            f"R_pretty(): very large range 'cell'={cell:.3g}, "
            f"decreased to {_DBL_MAX / 1.25:g}",
            UserWarning,
            stacklevel=3,
        )
        cell = _DBL_MAX / 1.25
    base = math.pow(10.0, math.floor(math.log10(cell)))
    unit = base
    U = 2 * base
    if U - cell < h * (cell - unit):
        unit = U
        U = 5 * base
        if U - cell < h5 * (cell - unit):
            unit = U
            U = 10 * base
            if U - cell < h * (cell - unit):
                unit = U
    ns = math.floor(lo_ / unit + _PRETTY_EPS)
    nu = math.ceil(up_ / unit - _PRETTY_EPS)
    ns, nu = float(ns), float(nu)
    if eps_correction and (eps_correction > 1 or not i_small):
        e = _DBL_EPSILON
        d_max = _DBL_MAX * (1.0 - math.ldexp(e, -1))
        if lo_ < 0.0:
            lo *= 1 + e
        elif lo_ > 0:
            lo *= 1 - e
        else:
            lo = -min(unit, _DBL_MIN)
        if up_ < 0.0:
            up *= 1 - e
        elif up_ > 0.0:
            if up_ < d_max:
                up *= 1 + e
        else:
            up = min(unit, _DBL_MIN)
    lo_eps = _rfma(unit, _PRETTY_EPS, lo)
    while ns * unit > lo_eps:
        ns -= 1
    while not math.isfinite(ns * unit):
        ns += 1
    up_eps = _rfma(unit, -_PRETTY_EPS, up)
    while nu * unit < up_eps:
        nu += 1
    while not math.isfinite(nu * unit):
        nu -= 1
    k = int(0.5 + nu - ns)
    if k < min_n:
        k = min_n - k
        if lo_ == 0.0 and ns == 0.0 and up_ != 0.0:
            nu += k
        elif up_ == 0.0 and nu == 0.0 and lo_ != 0.0:
            ns -= k
        elif ns >= 0.0:
            nu += k // 2
            ns -= k // 2 + k % 2
        else:
            ns -= k // 2
            nu += k // 2 + k % 2
        ndiv = min_n
    else:
        ndiv = k
    if return_bounds:
        lo = min(lo, ns * unit)
        up = max(up, nu * unit)
    else:
        lo, up = ns, nu
    return lo, up, ndiv, unit


def _as_r_integer(v, name: str) -> int:
    """``asInteger`` of a length-one argument for ``do_pretty``: a double
    truncated toward zero; NA, NaN or out of int range is "invalid
    'name' argument"."""
    v = float(np.asarray(v, dtype=float).ravel()[0])
    if math.isnan(v) or not -_INT_MAX <= v <= _INT_MAX:
        raise ValueError(f"invalid '{name}' argument")
    return int(v)


def pretty(
    x,
    n=5,
    min_n=None,
    shrink_sml=0.75,
    high_u_bias=1.5,
    u5_bias=None,
    eps_correct=0,
    f_min=2.0**-20,
    bounds=True,
) -> np.ndarray:
    """R's ``pretty(x, n)`` (pretty.R's ``pretty.default``): about ``n +
    1`` equally spaced round values covering the finite range of ``x``,
    ``R_pretty``'s unit times consecutive integers, made by ``seq.int(l,
    u, length.out = n + 1)``; without ``eps_correct`` a value within
    ``1e-14`` intervals of zero is zero. ``min_n`` defaults to ``n %/%
    3`` and ``u5_bias`` to ``.5 + 1.5*high_u_bias``. Empty when ``x`` has
    no finite value."""
    x = _as_array(x).ravel()
    x = x[np.isfinite(x)]
    if not x.size:
        return x
    if min_n is None:
        min_n = n // 3
    if u5_bias is None:
        u5_bias = 0.5 + 1.5 * high_u_bias
    lo, up = float(x.min()), float(x.max())
    n = _as_r_integer(n, "n")
    if n < 0:
        raise ValueError("invalid 'n' argument")
    min_n = _as_r_integer(min_n, "min.n")
    if min_n < 0 or min_n > n:
        raise ValueError("invalid 'min.n' argument")
    shrink_sml = float(shrink_sml)
    if not math.isfinite(shrink_sml) or shrink_sml <= 0.0:
        raise ValueError("invalid 'shrink.sml' argument")
    hi = (float(high_u_bias), float(u5_bias), float(f_min))
    if not math.isfinite(hi[0]) or hi[0] < 0.0:
        raise ValueError("invalid 'high.u.bias' argument")
    if not math.isfinite(hi[1]) or hi[1] < 0.0:
        raise ValueError("invalid 'u5.bias' argument")
    if not math.isfinite(hi[2]) or hi[2] <= 0.0:
        raise ValueError("invalid 'f.min' argument")
    eps = float(eps_correct)
    if math.isnan(eps) or int(eps) not in (0, 1, 2):
        raise ValueError("'eps.correct' must be 0, 1, or 2")
    eps = int(eps)
    if bounds is None:
        raise ValueError("'bounds' must be TRUE or FALSE")
    z_l, z_u, n, unit = _r_pretty(lo, up, n, min_n, shrink_sml, hi, eps, bool(bounds))
    if not bounds:
        z_l, z_u = z_l * unit, z_u * unit
    s = _seq_int_length_out(z_l, z_u, n + 1)
    if not eps and n:
        delta = max(z_l, z_u) / n - min(z_l, z_u) / n
        s[np.abs(s) < 1e-14 * delta] = 0.0
    return s


def findInterval(
    x,
    vec,
    *,
    rightmost_closed: bool = False,
    all_inside: bool = False,
    left_open: bool = False,
):
    """R: ``findInterval()`` (base findInt.R, appl/interv.c's
    ``findInterval2``) — for each x, the number of ``vec`` values at or
    below it (``left_open``: below it), i.e. the ``i`` with
    ``vec[i] <= x < vec[i+1]`` (``vec[i] < x <= vec[i+1]``), 0 and
    ``len(vec)`` past the ends.

    ``all_inside`` maps 0 to 1 and ``len(vec)`` to ``len(vec) - 1``;
    ``rightmost_closed`` maps an x equal to the last value to
    ``len(vec) - 1`` (with ``left_open``, an x equal to the first value to
    1). A missing x gives NA: the result is then a float array with NaN
    there, otherwise an integer array.

    ``vec`` must be sorted and free of NA only from two values up, as R's
    ``is.unsorted`` is FALSE for one; a lone NA compares false with every
    x, so every x is below it."""
    arr = np.asarray(x, dtype=float)
    vec_arr = np.asarray(vec, dtype=float).ravel()
    if vec_arr.size > 1 and (np.isnan(vec_arr).any() or (np.diff(vec_arr) < 0).any()):
        raise ValueError("'vec' must be sorted non-decreasingly and not contain NAs")
    n = vec_arr.size
    if n == 0:
        idx = np.zeros(arr.shape, dtype=np.int64)
    else:
        idx = np.searchsorted(vec_arr, arr, side="left" if left_open else "right")
        below, above = idx == 0, idx == n
        if all_inside:
            idx = np.where(below, 1, np.where(above, n - 1, idx))
        elif rightmost_closed:
            if left_open:
                idx = np.where(below & (arr == vec_arr[0]), 1, idx)
            else:
                idx = np.where(above & (arr == vec_arr[-1]), n - 1, idx)
    na = np.isnan(arr)
    if na.any():
        return np.where(na, np.nan, idx.astype(float))
    return idx


def _regularize_values(x, y, ties, warn_collapsing: bool = True, na_rm: bool = True):
    """``regularize.values`` (stats approx.R): the pairs with a missing
    coordinate dropped (``na_rm``), sorted by x unless already sorted or
    ``ties`` is ``"ordered"`` (or ``("ordered", fn)``), and each run of tied
    x collapsed to one value by ``ties`` (with R's warning when
    ``warn_collapsing``). Returns ``(x, y, kept_na, not_na)``."""
    import warnings

    from .._rsum import r_mean

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    kept_na = False
    ok = None
    na = np.isnan(x) | np.isnan(y)
    if na.any():
        ok = ~na
        if na_rm:
            x, y = x[ok], y[ok]
        else:
            kept_na = True
    if isinstance(ties, str) and ties == "ordered":
        return x, y, kept_na, ok if kept_na else None
    if isinstance(ties, str) and ties == "mean":
        ties = r_mean
    if callable(ties):
        ordered = False
    elif isinstance(ties, (list, tuple)) and len(ties) == 2 and callable(ties[1]):
        ordered = ties[0] == "ordered"
        ties = ties[1]
    else:
        raise ValueError(
            "'ties' is not \"ordered\", a function, or list(<string>, <function>)"
        )
    xs = x[ok] if kept_na else x
    if not ordered and np.any(xs[1:] < xs[:-1]):
        o = np.argsort(x, kind="stable")
        x, y = x[o], y[o]
    n = len(x)
    if kept_na or np.any(x[1:] < x[:-1]):
        # unique(x) and match(x, x): NaN is one value, -0 is 0
        first: dict = {}
        slot = np.empty(n, dtype=np.intp)
        for k, v in enumerate(x.tolist()):
            key = "NaN" if math.isnan(v) else (0.0 if v == 0 else v)
            slot[k] = first.setdefault(key, len(first))
        n_unique = len(first)
    else:
        step = np.concatenate([[0], (x[1:] != x[:-1]).astype(np.intp)])
        slot = np.cumsum(step)
        n_unique = int(slot[-1]) + 1 if n else 0
    if n_unique < n:
        if warn_collapsing:
            warnings.warn("collapsing to unique 'x' values", UserWarning, stacklevel=3)
        # tapply(y, match(x, x), ties): the groups in order of first
        # appearance, each group's y in its original order
        o = np.argsort(slot, kind="stable")
        counts = np.bincount(slot, minlength=n_unique)
        groups = np.split(y[o], np.cumsum(counts)[:-1])
        y = np.array([float(ties(grp)) for grp in groups])
        x = x[np.unique(slot, return_index=True)[1]]
        if kept_na:
            ok = ~np.isnan(x)
    return x, y, kept_na, ok if kept_na else None


def _approx_eval(x, y, v, method: int, yleft, yright, f) -> np.ndarray:
    """``R_approxfun`` (stats approx.c): each ``v`` located by ``approx1``'s
    bisection between the bracketing ``x`` (``yleft``/``yright`` outside
    them, a NaN ``v`` returned as is), then the bracket's y at an equal
    end, else linear (``method`` 1) or constant (2, weighted by ``f``)
    interpolation."""
    v = np.asarray(v, dtype=float)
    out = np.full(v.shape, np.nan)
    n = len(x)
    if n == 0:
        return out
    nan_v = np.isnan(v)
    out[nan_v] = v[nan_v]
    below = ~nan_v & (v < x[0])
    above = ~nan_v & ~below & (v > x[n - 1])
    out[below] = yleft
    out[above] = yright
    inside = ~nan_v & ~below & ~above
    vi = v[inside]
    if n == 1:
        i = j = np.zeros(len(vi), dtype=np.int64)
    elif np.all(x[1:] >= x[:-1]):
        # where x does not decrease, the bisection ends on the last index
        # with x[i] <= v, short of the last one
        i = np.clip(np.searchsorted(x, vi, side="right") - 1, 0, n - 2)
        j = i + 1
    else:
        i = np.zeros(len(vi), dtype=np.int64)
        j = np.full(len(vi), n - 1, dtype=np.int64)
        while True:
            open_ = i < j - 1
            if not open_.any():
                break
            ij = (i + j) // 2
            left = open_ & (vi < x[ij])
            right = open_ & ~(vi < x[ij])
            j = np.where(left, ij, j)
            i = np.where(right, ij, i)
    xi, xj, yi, yj = x[i], x[j], y[i], y[j]
    if method == 1:
        # one expression, which R's arm64 build contracts into a fused
        # multiply-add
        res = _rfma_vec(yj - yi, (vi - xi) / (xj - xi), yi)
    else:
        f1, f2 = 1 - f, f
        res = (yi * f1 if f1 != 0.0 else 0.0) + (yj * f2 if f2 != 0.0 else 0.0)
    res = np.where(vi == xi, yi, res)
    res = np.where(vi == xj, yj, res)
    out[inside] = res
    return out


def _approx_setup(x, y, method, yleft, yright, rule, f, ties, na_rm, warn):
    if y is None:
        y = np.asarray(x, dtype=float)
        x = np.arange(1, len(y) + 1, dtype=float)
    if method not in ("linear", "constant"):
        raise ValueError("invalid interpolation method")
    kind = 1 if method == "linear" else 2
    rule = (rule, rule) if np.isscalar(rule) else tuple(rule)
    x, y, kept_na, not_na = _regularize_values(x, y, ties, warn, na_rm)
    nx = len(x) if (na_rm or not kept_na) else int(not_na.sum())
    if nx <= 1:
        if kind == 1:
            raise ValueError("need at least two non-NA values to interpolate")
        if nx == 0:
            raise ValueError("zero non-NA points")
    if yleft is None:
        yleft = NA_REAL if rule[0] == 1 else y[0]
    if yright is None:
        yright = NA_REAL if rule[1] == 1 else y[-1]
    if kind == 2 and not (math.isfinite(f) and 0 <= f <= 1):
        raise ValueError("approx(): invalid f value")
    if na_rm:
        if np.isnan(x).any() or np.isnan(y).any():
            raise ValueError("approx(): attempted to interpolate NA values")
    elif np.isnan(x).any():
        raise ValueError("approx(x,y, .., na.rm=FALSE): NA values in x are not allowed")
    return x, y, kind, float(yleft), float(yright), nx, not_na


def approx(
    x,
    y=None,
    xout=None,
    method: str = "linear",
    n: int = 50,
    yleft=None,
    yright=None,
    rule=1,
    f: float = 0.0,
    ties="mean",
    na_rm: bool = True,
):
    """R: ``approx()`` — linear or constant interpolation of the points
    ``(x, y)`` at ``xout`` (``n`` equally spaced points over the x range
    by default). Returns ``{"x": xout, "y": yout}``."""
    x, y, kind, yleft, yright, nx, not_na = _approx_setup(
        x, y, method, yleft, yright, rule, f, ties, na_rm, ties == "mean"
    )
    if xout is None:
        if n <= 0:
            raise ValueError("'approx' requires n >= 1")
        xs = x if not_na is None else x[not_na]
        xout = _seq_int_length_out(float(xs[0]), float(xs[nx - 1]), _length_out(n))
    xout = np.asarray(xout, dtype=float)
    return {"x": xout, "y": _approx_eval(x, y, xout, kind, yleft, yright, f)}


def approxfun(
    x,
    y=None,
    method: str = "linear",
    yleft=None,
    yright=None,
    rule=1,
    f: float = 0.0,
    ties="mean",
    na_rm: bool = True,
):
    """R: ``approxfun()`` — the function interpolating ``(x, y)`` linearly
    or as a step, its input checked once."""
    x, y, kind, yleft, yright, _, _ = _approx_setup(
        x, y, method, yleft, yright, rule, f, ties, na_rm, ties == "mean"
    )

    def interpolate(v):
        return _approx_eval(x, y, v, kind, yleft, yright, f)

    return interpolate


_SPLINE_METHODS = ("fmm", "periodic", "natural", "monoH.FC", "hyman")
_spline_coef_rs = rs_fn("spline_coef")
_spline_eval_rs = rs_fn("spline_eval")
_mono_fc_mod_rs = rs_fn("mono_fc_mod")


def _natural_spline(n, x, y, b, c, d) -> None:
    """``natural_spline`` (stats splines.c): second derivative zero at both
    ends. Arrays are 1-based (index 0 unused) as in the C source, and the
    multiply-adds are fused as R's arm64 build contracts them."""
    if n < 2:
        return
    if n < 3:
        t = y[2] - y[1]
        b[1] = t / (x[2] - x[1])
        b[2] = b[1]
        c[1] = c[2] = d[1] = d[2] = 0.0
        return
    nm1 = n - 1
    d[1] = x[2] - x[1]
    c[2] = (y[2] - y[1]) / d[1]
    for i in range(2, n):
        d[i] = x[i + 1] - x[i]
        b[i] = 2.0 * (d[i - 1] + d[i])
        c[i + 1] = (y[i + 1] - y[i]) / d[i]
        c[i] = c[i + 1] - c[i]
    for i in range(3, n):
        t = d[i - 1] / b[i - 1]
        b[i] = _rfma(-t, d[i - 1], b[i])
        c[i] = _rfma(-t, c[i - 1], c[i])
    c[nm1] = c[nm1] / b[nm1]
    for i in range(n - 2, 1, -1):
        c[i] = _rfma(-d[i], c[i + 1], c[i]) / b[i]
    c[1] = c[n] = 0.0
    # the C loop above leaves i at 1, so its d[i] is d[1]
    b[1] = _rfma(-d[1], c[2], (y[2] - y[1]) / d[1])
    c[1] = 0.0
    d[1] = c[2] / d[1]
    b[n] = _rfma(d[nm1], c[nm1], (y[n] - y[nm1]) / d[nm1])
    for i in range(2, n):
        b[i] = _rfma(-d[i], _rfma(2.0, c[i], c[i + 1]), (y[i + 1] - y[i]) / d[i])
        d[i] = (c[i + 1] - c[i]) / d[i]
        c[i] = 3.0 * c[i]
    c[n] = 0.0
    d[n] = 0.0


def _fmm_spline(n, x, y, b, c, d) -> None:
    """``fmm_spline`` (stats splines.c, Forsythe, Malcolm and Moler): third
    derivatives at the ends matched to the cubics through the first and
    last four points. 1-based arrays, multiply-adds fused as R's arm64
    build contracts them."""
    if n < 2:
        return
    if n < 3:
        t = y[2] - y[1]
        b[1] = t / (x[2] - x[1])
        b[2] = b[1]
        c[1] = c[2] = d[1] = d[2] = 0.0
        return
    nm1 = n - 1
    d[1] = x[2] - x[1]
    c[2] = (y[2] - y[1]) / d[1]
    for i in range(2, n):
        d[i] = x[i + 1] - x[i]
        b[i] = 2.0 * (d[i - 1] + d[i])
        c[i + 1] = (y[i + 1] - y[i]) / d[i]
        c[i] = c[i + 1] - c[i]
    b[1] = -d[1]
    b[n] = -d[nm1]
    c[1] = c[n] = 0.0
    if n > 3:
        c[1] = c[3] / (x[4] - x[2]) - c[2] / (x[3] - x[1])
        c[n] = c[nm1] / (x[n] - x[n - 2]) - c[n - 2] / (x[nm1] - x[n - 3])
        c[1] = c[1] * d[1] * d[1] / (x[4] - x[1])
        c[n] = -c[n] * d[nm1] * d[nm1] / (x[n] - x[n - 3])
    for i in range(2, n + 1):
        t = d[i - 1] / b[i - 1]
        b[i] = _rfma(-t, d[i - 1], b[i])
        c[i] = _rfma(-t, c[i - 1], c[i])
    c[n] = c[n] / b[n]
    for i in range(nm1, 0, -1):
        c[i] = _rfma(-d[i], c[i + 1], c[i]) / b[i]
    b[n] = _rfma(d[n - 1], _rfma(2.0, c[n], c[n - 1]), (y[n] - y[n - 1]) / d[n - 1])
    for i in range(1, nm1 + 1):
        b[i] = _rfma(-d[i], _rfma(2.0, c[i], c[i + 1]), (y[i + 1] - y[i]) / d[i])
        d[i] = (c[i + 1] - c[i]) / d[i]
        c[i] = 3.0 * c[i]
    c[n] = 3.0 * c[n]
    d[n] = d[nm1]


def _periodic_spline(n, x, y, b, c, d) -> None:
    """``periodic_spline`` (stats splines.c): the spline and its
    derivatives equal at both ends, the cyclic tridiagonal system solved by
    Cholesky. 1-based arrays; ``b`` holds the diagonal and its factor,
    ``d`` the off-diagonal and ``c`` the right-hand side and solution as
    in the C source's macros. Multiply-adds fused as R's arm64 build
    contracts them."""
    e = [0.0] * (n + 1)
    if n < 2 or y[1] != y[n]:
        return
    if n == 2:
        b[1] = b[2] = c[1] = c[2] = d[1] = d[2] = 0.0
        return
    if n == 3:
        v = (
            -(y[1] - y[2])
            * (_rfma(-2.0, x[2], x[1]) + x[3])
            / (x[3] - x[2])
            / (x[2] - x[1])
        )
        b[1] = b[2] = b[3] = v
        c[1] = -3 * (y[1] - y[2]) / (x[3] - x[2]) / (x[2] - x[1])
        c[2] = -c[1]
        c[3] = c[1]
        d[1] = -2 * c[1] / 3 / (x[2] - x[1])
        d[2] = -d[1] * (x[2] - x[1]) / (x[3] - x[2])
        d[3] = d[1]
        return
    nm1 = n - 1
    d[1] = x[2] - x[1]
    d[nm1] = x[n] - x[nm1]
    b[1] = 2.0 * (d[1] + d[nm1])
    c[1] = (y[2] - y[1]) / d[1] - (y[n] - y[nm1]) / d[nm1]
    for i in range(2, n):
        d[i] = x[i + 1] - x[i]
        b[i] = 2.0 * (d[i] + d[i - 1])
        c[i] = (y[i + 1] - y[i]) / d[i] - (y[i] - y[i - 1]) / d[i - 1]
    b[1] = math.sqrt(b[1])
    e[1] = (x[n] - x[nm1]) / b[1]
    s = 0.0
    for i in range(1, nm1 - 1):
        d[i] = d[i] / b[i]
        if i != 1:
            e[i] = -e[i - 1] * d[i - 1] / b[i]
        b[i + 1] = math.sqrt(_rfma(-d[i], d[i], b[i + 1]))
        s = _rfma(e[i], e[i], s)
    d[nm1 - 1] = _rfma(-e[nm1 - 2], d[nm1 - 2], d[nm1 - 1]) / b[nm1 - 1]
    b[nm1] = math.sqrt(_rfma(-d[nm1 - 1], d[nm1 - 1], b[nm1]) - s)
    c[1] = c[1] / b[1]
    s = 0.0
    for i in range(2, nm1):
        c[i] = _rfma(-d[i - 1], c[i - 1], c[i]) / b[i]
        s = _rfma(e[i - 1], c[i - 1], s)
    c[nm1] = (_rfma(-d[nm1 - 1], c[nm1 - 1], c[nm1]) - s) / b[nm1]
    c[nm1] = c[nm1] / b[nm1]
    c[nm1 - 1] = _rfma(-d[nm1 - 1], c[nm1], c[nm1 - 1]) / b[nm1 - 1]
    for i in range(nm1 - 2, 0, -1):
        c[i] = _rfma(-e[i], c[nm1], _rfma(-d[i], c[i + 1], c[i])) / b[i]
    c[n] = c[1]
    for i in range(1, nm1 + 1):
        s = x[i + 1] - x[i]
        b[i] = _rfma(-s, _rfma(2.0, c[i], c[i + 1]), (y[i + 1] - y[i]) / s)
        d[i] = (c[i + 1] - c[i]) / s
        c[i] = 3.0 * c[i]
    b[n] = b[1]
    c[n] = c[1]
    d[n] = d[1]


def _spline_coef(method: int, x: np.ndarray, y: np.ndarray):
    """``SplineCoef`` (stats splines.c): the cubic coefficients ``b``,
    ``c``, ``d`` of each interval for method 1 (periodic), 2 (natural) or
    3 (fmm), zero where the C code returns early."""
    if _spline_coef_rs is not None:
        b, c, d = _spline_coef_rs(
            method,
            np.ascontiguousarray(x, dtype=float),
            np.ascontiguousarray(y, dtype=float),
        )
        return np.asarray(b), np.asarray(c), np.asarray(d)
    n = len(x)
    x1 = [0.0, *x.tolist()]
    y1 = [0.0, *y.tolist()]
    b = [0.0] * (n + 1)
    c = [0.0] * (n + 1)
    d = [0.0] * (n + 1)
    (_periodic_spline, _natural_spline, _fmm_spline)[method - 1](n, x1, y1, b, c, d)
    return np.array(b[1:]), np.array(c[1:]), np.array(d[1:])


def _spline_eval(method: int, u, x, y, b, c, d) -> np.ndarray:
    """``spline_eval`` (stats splines.c): ``y + dx (b + dx (c + dx d))`` on
    the interval holding each ``u`` (fused as R's arm64 build contracts
    it), a periodic ``u`` first wrapped into ``[x[0], x[n-1])`` by
    ``fmod``, a natural spline extrapolated linearly to the left.

    The C loop keeps the previous value's interval while ``u`` stays in
    ``[x[i], x[i+1]]``, so a ``u`` on a knot reached from the left is
    evaluated on the interval ending there, and a NaN keeps the interval
    it found."""
    u = np.asarray(u, dtype=float).ravel()
    if _spline_eval_rs is not None:
        return np.asarray(
            _spline_eval_rs(
                method,
                np.ascontiguousarray(u),
                *(np.ascontiguousarray(a) for a in (x, y, b, c, d)),
            )
        )
    n = len(x)
    if method == 1 and n > 1:
        dx = x[n - 1] - x[0]
        v = np.fmod(u - x[0], dx)
        v = np.where(v < 0.0, v + dx, v) + x[0]
    else:
        v = u.copy()
    i = np.clip(np.searchsorted(x, v, side="right") - 1, 0, n - 1)
    nan = np.isnan(v)
    hit = ~nan & (i >= 1) & (v == x[i])
    for l in np.flatnonzero(nan | hit):
        prev = i[l - 1] if l > 0 else 0
        if nan[l] or prev == i[l] - 1:
            i[l] = prev
    dx = v - x[i]
    tmp = d[i]
    if method == 2:
        tmp = np.where(v < x[0], 0.0, tmp)
    return _rfma_vec(dx, _rfma_vec(dx, _rfma_vec(dx, tmp, c[i]), b[i]), y[i])


def _mono_fc_mod(m: np.ndarray, s: np.ndarray) -> np.ndarray:
    """``monoFC_m`` (stats monoSpl.c): Fritsch and Carlson's (1980) slopes.
    Each interval ``k`` whose slopes ``m[k]``, ``m[k+1]`` (scaled by its
    divided difference ``s[k]``) lie outside the monotonicity region has
    both rescaled onto its circle of radius 3; a flat interval gets zero
    slopes. The intervals are taken left to right, so an interval sees the
    slope its left neighbour set. ``2*alpha + beta``, ``alpha + 2*beta``
    and ``alpha*alpha + beta*beta`` are fused as R's arm64 build contracts
    them."""
    n = len(m)
    if n < 2:
        raise ValueError("length(m) must be at least two")
    if _mono_fc_mod_rs is not None:
        return np.asarray(
            _mono_fc_mod_rs(
                np.ascontiguousarray(m, dtype=float),
                np.ascontiguousarray(s, dtype=float),
            )
        )
    out = [float(v) for v in m]
    for k in range(n - 1):
        sk = float(s[k])
        k1 = k + 1
        if sk == 0.0:
            out[k] = out[k1] = 0.0
            continue
        alpha = out[k] / sk
        beta = out[k1] / sk
        a2b3 = _rfma(alpha, 2.0, beta) - 3.0
        if a2b3 > 0.0:
            ab23 = _rfma(beta, 2.0, alpha) - 3.0
            if ab23 > 0.0 and alpha * (a2b3 + ab23) < a2b3 * a2b3:
                tau_s = 3.0 * sk / math.sqrt(_rfma(alpha, alpha, beta * beta))
                out[k] = tau_s * alpha
                out[k1] = tau_s * beta
    return np.array(out)


def _r_pmax2(a, b) -> np.ndarray:
    """R's ``pmax(a, b)``: ``b`` where it is NaN or above ``a``, else ``a``
    (a tie keeps ``a``, a NaN ``a`` stays)."""
    a, b = np.broadcast_arrays(np.asarray(a, dtype=float), np.asarray(b, dtype=float))
    return np.where(np.isnan(b) | (b > a), b, a)


def _r_pmin2(a, b) -> np.ndarray:
    """R's ``pmin(a, b)``: ``b`` where it is NaN or below ``a``, else ``a``."""
    a, b = np.broadcast_arrays(np.asarray(a, dtype=float), np.asarray(b, dtype=float))
    return np.where(np.isnan(b) | (b < a), b, a)


def _r_if_any(true: np.ndarray, na: np.ndarray) -> bool:
    """R's ``if (any(v))`` for a logical ``v``, TRUE at ``true`` and NA at
    ``na``: an NA with no TRUE is R's error."""
    if true.any():
        return True
    if na.any():
        raise ValueError("missing value where TRUE/FALSE needed")
    return False


def _r_all(true: np.ndarray, na: np.ndarray):
    """R's ``all(v)`` for a logical ``v``, TRUE at ``true`` and NA at
    ``na``: False if any is FALSE, else None (NA) if any is NA, else
    True."""
    if (~true & ~na).any():
        return False
    return None if na.any() else True


def _check_monotone(y: np.ndarray) -> None:
    """The hyman method's ``if (!(all(dy >= 0) || all(dy <= 0)))``, with
    R's NA logic: an NA condition is R's error."""
    with np.errstate(all="ignore"):
        dy = np.diff(y)
    na = np.isnan(dy)
    up, down = _r_all(dy >= 0, na), _r_all(dy <= 0, na)
    if up is not True and down is not True:
        if up is None or down is None:
            raise ValueError("missing value where TRUE/FALSE needed")
        raise ValueError("'y' must be increasing or decreasing")


def _hyman_filter(x: np.ndarray, y: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``hyman_filter`` (stats spline.R): Hyman's (1983) filter of the
    spline's knot slopes ``b``, each clipped to ``[0, 3 t]`` (``[-3 t, 0]``
    where the data fall) with ``t`` the smaller of the secant slopes on its
    two sides, so the spline is monotone where the data are. With one knot
    R reads ``t`` past its end, which gives NA."""
    n = len(x)
    b = np.array(b, dtype=float)
    if n < 2:
        b[:] = np.nan
        return b
    ss = np.diff(y) / np.diff(x)
    s0 = np.concatenate((ss[:1], ss))
    s1 = np.concatenate((ss, ss[-1:]))
    t1 = _r_pmin2(np.abs(s0), np.abs(s1))
    sig = b.copy()
    prod = s0 * s1
    na = np.isnan(prod)
    ind = ~na & (prod > 0)
    if na.any() and ind.sum() + na.sum() > 1:
        raise ValueError("NAs are not allowed in subscripted assignments")
    sig[ind] = s1[ind]
    if np.isnan(sig).any():
        raise ValueError("missing value where TRUE/FALSE needed")
    ind = sig >= 0
    if ind.any():
        b[ind] = _r_pmin2(_r_pmax2(0.0, b[ind]), 3 * t1[ind])
    ind = ~ind
    if ind.any():
        b[ind] = _r_pmax2(_r_pmin2(0.0, b[ind]), -3 * t1[ind])
    return b


def _spl_coef_conv(x: np.ndarray, y: np.ndarray, b: np.ndarray):
    """``spl_coef_conv`` (stats spline.R): the ``c`` and ``d`` of the
    cubic on each interval given its end values and the knot slopes ``b``,
    the last knot's copied from the interval before it. With one knot R
    leaves both empty and its evaluation reads past them; NaN here."""
    n = len(x)
    if n < 2:
        return np.full(n, np.nan), np.full(n, np.nan)
    h = np.diff(x)
    yy = -np.diff(y)
    b0 = b[:-1]
    b1 = b[1:]
    cc = -(3 * yy + (2 * b0 + b1) * h) / (h * h)
    c1 = (3 * yy[n - 2] + (b0[n - 2] + 2 * b1[n - 2]) * h[n - 2]) / (
        h[n - 2] * h[n - 2]
    )
    dd = (2 * yy / h + b0 + b1) / (h * h)
    return np.append(cc, c1), np.append(dd, dd[n - 2])


class _RVec:
    """A double vector under R's arithmetic (arithmetic.c's ``R_binary``):
    a zero-length operand gives a zero-length result, otherwise the shorter
    is recycled to the longer's length, with R's warning when that is not
    a multiple of it."""

    __slots__ = ("v",)
    __array_ufunc__ = None

    def __init__(self, v):
        self.v = np.atleast_1d(np.asarray(v, dtype=float)).ravel()

    def _op(self, other, f, reflected=False):
        a = self.v
        b = other.v if isinstance(other, _RVec) else _RVec(other).v
        if reflected:
            a, b = b, a
        if a.size == 0 or b.size == 0:
            return _RVec(np.zeros(0))
        n = max(a.size, b.size)
        if n % min(a.size, b.size):
            warnings.warn(
                "longer object length is not a multiple of shorter object length",
                UserWarning,
                stacklevel=4,
            )
        return _RVec(f(np.resize(a, n), np.resize(b, n)))

    def __add__(self, other):
        return self._op(other, np.add)

    def __radd__(self, other):
        return self._op(other, np.add, True)

    def __sub__(self, other):
        return self._op(other, np.subtract)

    def __rsub__(self, other):
        return self._op(other, np.subtract, True)

    def __mul__(self, other):
        return self._op(other, np.multiply)

    def __rmul__(self, other):
        return self._op(other, np.multiply, True)

    def __truediv__(self, other):
        return self._op(other, np.true_divide)

    def __rtruediv__(self, other):
        return self._op(other, np.true_divide, True)


def _r_take(a: np.ndarray, i) -> _RVec:
    """R's ``a[i]`` for non-negative 1-based indices (subscript.c's
    ``integerSubscript``, subset.c's ``ExtractSubset``): a zero dropped,
    an NA or one past the end giving NA."""
    i = np.atleast_1d(np.asarray(i, dtype=float))
    i = i[i != 0]
    out = np.full(i.size, np.nan)
    ok = ~np.isnan(i) & (i <= a.size)
    out[ok] = a[i[ok].astype(np.int64) - 1]
    return _RVec(out)


def _r_sub(v: np.ndarray, true: np.ndarray, na: np.ndarray) -> np.ndarray:
    """R's ``v[ind]`` for a logical ``ind``, TRUE at ``true`` and NA at
    ``na``: the selected elements in order, NA at each NA index."""
    sel = true | na
    return np.where(na[sel], np.nan, v[sel])


def _r_subassign(r: np.ndarray, true: np.ndarray, na: np.ndarray, value) -> None:
    """R's ``r[ind] <- value`` (subassign.c's ``VectorAssign``) for a
    logical ``ind``, TRUE at ``true`` and NA at ``na``: an NA index is an
    error when ``value`` has more than one element and skipped otherwise;
    an empty ``value`` is an error; ``value`` is recycled over the indices,
    with R's warning when their number is not a multiple of its length."""
    value = value.v if isinstance(value, _RVec) else _RVec(value).v
    sel = true | na
    if value.size > 1 and na.any():
        raise ValueError("NAs are not allowed in subscripted assignments")
    n = int(sel.sum())
    if n == 0:
        return
    if value.size == 0:
        raise ValueError("replacement has length zero")
    if n % value.size:
        warnings.warn(
            "number of items to replace is not a multiple of replacement length",
            UserWarning,
            stacklevel=4,
        )
    pos = np.flatnonzero(sel)
    keep = ~na[pos]
    r[pos[keep]] = np.resize(value, n)[keep]


def _splinefun_h0(x0: np.ndarray, y0: np.ndarray, m: np.ndarray, dx: np.ndarray):
    """``splinefunH0`` (stats splinefun.R): the cubic Hermite interpolant
    through ``(x0, y0)`` with slopes ``m``, as ``f(x, deriv=0,
    extrapol="linear")``. Outside the knots, and on the last one, it is the
    tangent line at the end knot (``extrapol="cubic"``: the end cubic).

    R's NA handling is kept: under linear extrapolation a missing ``x``
    raises R's errors wherever R's ``if (any(...))`` meets an NA or an NA
    index meets an assignment of more than one value. With fewer than two
    knots there is no interval, and R's code indexes past the ends of its
    vectors; those indices, the arithmetic on the vectors of unequal
    length that follows, and its warnings, are R's."""
    n = len(x0)

    def at(a, i):
        # R's a[i], 1-based; with two or more knots every index is in range
        if n >= 2:
            return a[np.asarray(i, dtype=np.int64) - 1]
        return _r_take(a, i)

    def interp(v, i, deriv):
        h = at(dx, i)
        y_i, y_i1, m_i, m_i1 = at(y0, i), at(y0, i + 1), at(m, i), at(m, i + 1)
        if deriv == 0:
            t = (v - at(x0, i)) / h
            t1 = t - 1
            h01 = t * t * (3 - 2 * t)
            h00 = 1 - h01
            tt1 = t * t1
            h10 = tt1 * t1
            h11 = tt1 * t
            return y_i * h00 + h * m_i * h10 + y_i1 * h01 + h * m_i1 * h11
        if deriv == 1:
            t = (v - at(x0, i)) / h
            t1 = t - 1
            h01 = -6 * t * t1
            h10 = (3 * t - 1) * t1
            h11 = (3 * t - 2) * t
            return (y_i1 - y_i) / h * h01 + m_i * h10 + m_i1 * h11
        if deriv == 2:
            t = (v - at(x0, i)) / h
            h01 = 6 * (1 - 2 * t)
            h10 = 2 * (3 * t - 2)
            h11 = 2 * (3 * t - 1)
            return ((y_i1 - y_i) / h * h01 + m_i * h10 + m_i1 * h11) / h
        return ((y_i1 - y_i) / h * -12 + m_i * 6 + m_i1 * 6) / h

    def spline(x, deriv=0, extrapol="linear"):
        extrapol = match_arg(extrapol, ("linear", "cubic"))
        deriv = int(deriv)
        if deriv < 0 or deriv > 3:
            raise ValueError("'deriv' must be between 0 and 3")
        v = np.asarray(x, dtype=float)
        with np.errstate(all="ignore"):
            r = hermite(v.ravel(), deriv, extrapol)
        if r.size != v.size:
            return r
        r = r.reshape(v.shape)
        return float(r) if r.shape == () else r

    def hermite(v, deriv, extrapol):
        i = np.asarray(findInterval(v, x0, all_inside=extrapol == "cubic"), dtype=float)
        na = np.isnan(i)
        i_l = ~na & (i == 0)
        i_r = ~na & (i == n)
        xtra = i_l | i_r
        if extrapol == "linear" and _r_if_any(xtra, na):
            r = v.copy()
            for side, j in ((i_l, 1), (i_r, n)):
                if not _r_if_any(side, na):
                    continue
                if deriv == 0:
                    value = at(y0, j) + at(m, j) * (_r_sub(v, side, na) - at(x0, j))
                else:
                    value = at(m, j) if deriv == 1 else 0.0
                _r_subassign(r, side, na, value)
            ini = ~xtra & ~na
            sel = ini | na
            value = np.full(int(sel.sum()), np.nan)
            inner = interp(v[ini], i[ini], deriv)
            value[ini[sel]] = inner.v if isinstance(inner, _RVec) else inner
            _r_subassign(r, ini, na, value)
            return r
        if n < 2:
            return interp(_RVec(v), i, deriv).v
        r = np.asarray(interp(v, np.where(na, 1, i), deriv), dtype=float)
        r[na] = np.nan
        return r

    return spline


def splinefun(x, y=None, method: str = "fmm", ties="mean"):
    """R: ``splinefun()`` — the function interpolating ``(x, y)`` by a
    cubic spline: ``"fmm"`` (Forsythe, Malcolm and Moler), ``"natural"``
    or ``"periodic"``, the coefficients computed once as stats'
    ``SplineCoef`` does. The returned ``f(v, deriv=0)`` gives the spline
    or its first, second or third derivative at ``v``.

    The monotone methods: ``"hyman"`` filters the fmm spline's knot slopes
    (Hyman 1983; ``y`` must be monotone), ``"monoH.FC"`` is the cubic
    Hermite interpolant with Fritsch and Carlson's (1980) slopes, its
    function ``f(v, deriv=0, extrapol="linear")`` extended linearly past
    the knots (``"cubic"``: by the end cubics)."""
    import warnings

    if y is None:
        y = np.asarray(x, dtype=float)
        x = np.arange(1, len(y) + 1, dtype=float)
    x, y, _, _ = _regularize_values(x, y, ties, ties == "mean")
    nx = len(x)
    if nx == 0:
        raise ValueError("zero non-NA points")
    method = match_arg(method, _SPLINE_METHODS)
    y = y.copy()
    if method == "periodic" and y[0] != y[nx - 1]:
        warnings.warn(
            "spline: first and last y values differ - using y[1L] for both",
            UserWarning,
            stacklevel=2,
        )
        y[nx - 1] = y[0]
    if method == "monoH.FC":
        dx = x[1:] - x[:-1]
        with np.errstate(all="ignore"):
            sx = (y[1:] - y[:-1]) / dx
            first = sx[:1] if sx.size else np.array([np.nan])
            m = np.concatenate((first, (sx[1:] + sx[:-1]) / 2, sx[-1:]))
        return _splinefun_h0(x, y, _mono_fc_mod(m, sx), dx)
    if method == "hyman":
        _check_monotone(y)
    i_meth = min(
        3, ("periodic", "natural", "fmm", "monoH.FC", "hyman").index(method) + 1
    )
    zb, zc, zd = _spline_coef(i_meth, x, y)
    if method == "hyman":
        with np.errstate(all="ignore"):
            zb = _hyman_filter(x, y, zb)
            zc, zd = _spl_coef_conv(x, y, zb)

    def spline(v, deriv=0):
        deriv = int(deriv)
        if deriv < 0 or deriv > 3:
            raise ValueError("'deriv' must be between 0 and 3")
        zy, b, c, d = y, zb, zc, zd
        if deriv > 0:
            z0 = np.zeros(nx)
            if deriv == 1:
                zy, b, c = zb, 2 * zc, 3 * zd
            elif deriv == 2:
                zy, b, c = 2 * zc, 6 * zd, z0
            else:
                zy, b, c = 6 * zd, z0, z0
            d = z0
        v = np.asarray(v, dtype=float)
        res = _spline_eval(i_meth, v, x, zy, b, c, d).reshape(v.shape)
        if deriv > 0 and i_meth == 2:
            ind = v <= x[0]
            if not ind.any() and np.isnan(v).any():
                raise ValueError("missing value where TRUE/FALSE needed")
            res[ind] = zy[0] if deriv == 1 else 0.0
        return float(res) if res.shape == () else res

    return spline


def spline(
    x,
    y=None,
    n=None,
    method: str = "fmm",
    xmin=None,
    xmax=None,
    xout=None,
    ties="mean",
):
    """R: ``spline()`` — the cubic spline through ``(x, y)`` evaluated at
    ``xout``, by default at ``n`` equally spaced points from ``xmin`` to
    ``xmax``; ``n``, ``xmin`` and ``xmax`` default to three times the
    number of distinct ``x`` and their range, after the ``ties`` collapsing
    and the missing pairs dropped, as R's lazy defaults see them. Returns
    ``{"x": xout, "y": values}``.

    ``method`` is partially matched among ``"periodic"``, ``"natural"``,
    ``"fmm"`` and ``"hyman"``, the splines of :func:`splinefun`."""
    meth = _pmatch(method, ("periodic", "natural", "fmm", "hyman"))
    if meth is None:
        raise ValueError("invalid interpolation method")
    meth += 1
    if y is None:
        y = np.asarray(x, dtype=float)
        x = np.arange(1, len(y) + 1, dtype=float)
    x, y, _, _ = _regularize_values(x, y, ties, ties == "mean")
    nx = len(x)
    if nx == 0:
        raise ValueError("zero non-NA points")
    y = y.copy()
    if meth == 1 and y[0] != y[nx - 1]:
        warnings.warn(
            "spline: first and last y values differ - using y[1] for both",
            UserWarning,
            stacklevel=2,
        )
        y[nx - 1] = y[0]
    if meth == 4:
        _check_monotone(y)
    if xout is None:
        n = 3 * nx if n is None else n
        frm = float(np.min(x)) if xmin is None else float(xmin)
        to = float(np.max(x)) if xmax is None else float(xmax)
        xout = _seq_int_length_out(frm, to, _length_out(n))
    else:
        xout = np.asarray(xout, dtype=float).ravel()
        n = xout.size
    if n <= 0:
        raise ValueError("'spline' requires n >= 1")
    zb, zc, zd = _spline_coef(min(3, meth), x, y)
    if meth == 4:
        with np.errstate(all="ignore"):
            zb = _hyman_filter(x, y, zb)
            zc, zd = _spl_coef_conv(x, y, zb)
    return {"x": xout, "y": _spline_eval(min(3, meth), xout, x, y, zb, zc, zd)}


def splinefunH(x, y, m):
    """R: ``splinefunH()`` — the cubic Hermite interpolant through
    ``(x, y)`` with slopes ``m`` at the knots, as ``f(v, deriv=0,
    extrapol="linear")``, the function :func:`splinefun`'s ``"monoH.FC"``
    returns. The knots are sorted if they are not, and must be distinct
    and not missing."""

    def numeric(a, name):
        arr = np.asarray(a)
        if arr.dtype.kind == "O":
            try:
                arr = arr.astype(float)
            except (TypeError, ValueError):
                pass
        if arr.dtype.kind not in "iuf":
            raise ValueError(f"is.numeric({name}) is not TRUE")
        return arr.astype(float).ravel()

    x, y, m = numeric(x, "x"), numeric(y, "y"), numeric(m, "m")
    n = x.size
    if y.size != n:
        raise ValueError("length(y) == n is not TRUE")
    if m.size != n:
        raise ValueError("length(m) == n is not TRUE")
    if n > 1:
        # is.unsorted() is NA when x has an NA
        if np.isnan(x).any():
            raise ValueError("missing value where TRUE/FALSE needed")
        if (x[1:] < x[:-1]).any():
            o = np.argsort(x, kind="stable")
            x, y, m = x[o], y[o], m[o]
    dx = x[1:] - x[:-1]
    if np.isnan(dx).any() or (dx == 0).any():
        raise ValueError("'x' must be *strictly* increasing (non - NA)")
    return _splinefun_h0(x, y, m, dx)
